"""Live demo table: P(1) as the FPGA measures it, next to Qiskit's prediction.

The monitor watches the frames that pass through ``SerialService``. It groups shots by the
pulse program that ran since the last RESET, classifies the returned I/Q the way the FPGA does,
and compares the fraction of ones with an ideal Qiskit circuit. It works with any controller on
the other end of the wire, because it needs nothing beyond the protocol traffic.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from typing import Callable, TextIO

from .emulator import LUT_SIZE, classify_iq, coupler_phase_per_sample
from .protocol import CHANNEL_COUPLER, Ack, IQData, Message, Pulse, Readout, Reset

FULL_GAIN = 32767
MIN_SHOTS = 1000  # spec section 07: judge distributions over at least 1000 shots ...
TOLERANCE = 0.05  # ... with an absolute probability error of at most 0.05

GATE_NAMES = {(0, 10): "X", (16, 10): "Y", (0, 5): "X/2", (16, 5): "Y/2", (32, 5): "-X/2", (48, 5): "-Y/2"}


@dataclass(frozen=True)
class Step:
    """One pulse of a program, without its event id. ``wait`` is the idle time before it, in ticks."""

    wait: int
    channel: int
    freq_word: int
    phase: int
    gain: int
    duration: int


def _step_name(s: Step) -> str:
    if s.channel == CHANNEL_COUPLER:
        return "CZ" if (s.gain, s.duration) == (FULL_GAIN, 10) else f"coupler(n={s.duration},g={s.gain})"
    if s.freq_word == 0 and s.gain == FULL_GAIN and (s.phase, s.duration) in GATE_NAMES:
        return GATE_NAMES[s.phase, s.duration]
    extra = (f",K={s.freq_word}" if s.freq_word else "") + (f",g={s.gain}" if s.gain != FULL_GAIN else "")
    return f"pulse(ph={s.phase},n={s.duration}{extra})"


def describe(steps: tuple[Step, ...], final_wait: int = 0, show_qubit: bool = False) -> str:
    """Readable program name, e.g. ``H H`` or ``X wait(500)``."""
    names: list[tuple[str, int]] = []
    for s in steps:
        if s.wait:
            names.append((f"wait({s.wait})", CHANNEL_COUPLER))
        name = _step_name(s)
        if name == "-Y/2" and not s.wait and names and names[-1] == ("X", s.channel):
            names[-1] = ("H", s.channel)  # the spec's H is X followed directly by -Y/2
        else:
            names.append((name, s.channel))
    if final_wait:
        names.append((f"wait({final_wait})", CHANNEL_COUPLER))
    if not names:
        return "idle"
    return " ".join(f"{n}:q{ch}" if show_qubit and ch != CHANNEL_COUPLER else n for n, ch in names)


def qiskit_p1(steps: tuple[Step, ...], qubit: int) -> float | None:
    """Ideal P(1) from Qiskit, or None if Qiskit is missing or a pulse is not a fixed-axis gate (K != 0)."""
    if any(s.freq_word for s in steps):
        return None
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
    except ImportError:
        return None
    qc = QuantumCircuit(2)
    for s in steps:
        angle = coupler_phase_per_sample(s.gain) * s.duration  # drive and coupler share the same Omega
        if s.channel == CHANNEL_COUPLER:
            qc.cp(-angle, 0, 1)
        else:
            qc.r(angle, 2 * math.pi * s.phase / LUT_SIZE, s.channel)
    return float(Statevector(qc).probabilities([qubit])[1])


@dataclass
class Row:
    name: str
    qubit: int
    ideal: float | None
    shots: int = 0
    ones: int = 0
    updated: int = 0

    @property
    def p1(self) -> float:
        return self.ones / self.shots

    @property
    def verdict(self) -> str:
        if self.ideal is None:
            return "-"
        if self.shots < MIN_SHOTS:
            return f"{self.shots}/{MIN_SHOTS} shots"
        return "ok" if abs(self.p1 - self.ideal) <= TOLERANCE else "OFF"


class ShotMonitor:
    """Feed it each request and its reply; ``table()`` renders the running statistics."""

    def __init__(
        self,
        out: TextIO | None = None,
        *,
        live: bool = False,
        interval: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.out = out if out is not None else sys.stdout
        self.live, self.interval, self._clock = live, interval, clock
        self._last_draw = -math.inf
        self.rows: dict = {}
        self._count = 0
        self._start_shot(known=False)

    def _start_shot(self, known: bool) -> None:
        self._known = known  # False until a RESET: we may have joined in the middle of a shot
        self._steps: list[Step] = []
        self._end = 0
        self._measured = False
        self._pulse_after_readout = False

    def observe(self, request: Message, reply: Message) -> None:
        if isinstance(request, Reset) and isinstance(reply, Ack):
            self._start_shot(known=True)
        elif isinstance(request, Pulse) and isinstance(reply, Ack):
            p = request
            self._pulse_after_readout |= self._measured
            self._steps.append(Step(p.tick - self._end, p.channel, p.freq_word, p.start_phase, p.amplitude, p.duration))
            self._end = p.tick + p.duration
        elif isinstance(request, Readout) and isinstance(reply, IQData):
            # A pulse after a readout acts on a collapsed state, which a plain circuit does not describe.
            if self._known and not self._pulse_after_readout:
                self._record(request, reply)
            self._measured = True
        if self.live and self._clock() - self._last_draw >= self.interval:
            self.draw()

    def _record(self, request: Readout, reply: IQData) -> None:
        steps, final_wait = tuple(self._steps), request.tick - self._end
        key = (steps, final_wait, request.channel)
        if key not in self.rows:
            two_qubits = request.channel != 0 or any(s.channel != 0 for s in steps)
            self.rows[key] = Row(
                describe(steps, final_wait, show_qubit=two_qubits), request.channel, qiskit_p1(steps, request.channel)
            )
        row = self.rows[key]
        self._count += 1
        row.shots += 1
        row.ones += classify_iq(reply.samples)
        row.updated = self._count

    def table(self, max_rows: int | None = None) -> str:
        """All programs in the order they first ran, or only the ``max_rows`` most recent ones."""
        rows = list(self.rows.values())
        if max_rows is not None and len(rows) > max_rows:
            cutoff = sorted(r.updated for r in rows)[-max_rows]
            rows = [r for r in rows if r.updated >= cutoff]
        lines = [f"{'Program':<32} {'Read':<4} {'Shots':>6} {'P(1)':>6} {'Qiskit':>7} {'Diff':>7}  Check"]
        for r in rows:
            name = r.name if len(r.name) <= 32 else r.name[:29] + "..."
            ideal = f"{r.ideal:7.3f} {r.p1 - r.ideal:+7.3f}" if r.ideal is not None else f"{'-':>7} {'-':>7}"
            lines.append(f"{name:<32} q{r.qubit:<3} {r.shots:>6} {r.p1:6.3f} {ideal}  {r.verdict}")
        return "\n".join(lines)

    def draw(self) -> None:
        """Redraw in place (ANSI: cursor home, then clear to the end of the screen)."""
        self._last_draw = self._clock()
        print(f"\x1b[H\x1b[JQCTRL-7020 live monitor (Ctrl+C to stop)\n\n{self.table(max_rows=20)}", file=self.out, flush=True)
