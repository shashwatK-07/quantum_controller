"""A software stand-in for the FPGA sequencer: builds request frames, waits for replies,
and classifies readout the way the FPGA's readout processor does (sum(I) >= 0 -> 1).

Used by the experiments (Rabi, T1, Ramsey, Bell), by tests, and to rehearse the demo
without the board. Two links send byte-identical traffic:

* ``LocalLink(emulator)``  - calls the emulator in-process (fast; used for plots)
* ``SerialLink(port)``     - a real COM port or pyserial URL, talking to ``qctrl-emulator``

Rehearsal without hardware, in two terminals::

    python -m emulator.mock_fpga --listen 5000          # plays the FPGA, waits for the emulator
    qctrl-emulator --port socket://127.0.0.1:5000 -v    # the emulator connects to it
"""

from __future__ import annotations

import argparse
import socket
import time
from dataclasses import dataclass, field

from .emulator import QubitEmulator, classify_iq
from .protocol import (
    Ack,
    Error,
    ErrorCode,
    Frame,
    FrameParser,
    IQData,
    Message,
    Pulse,
    Readout,
    Reset,
    decode_payload,
    encode_message,
)

FULL_GAIN = 32767
RESPONSE_TIMEOUT_S = 2.0


class ControllerError(RuntimeError):
    """The emulator answered with ERROR, or did not answer in time."""


# ---------------------------------------------------------------------- links


class LocalLink:
    """In-process link: frames go straight to ``emulator.handle_frame``."""

    def __init__(self, emulator: QubitEmulator) -> None:
        self.emulator = emulator
        self._parser = FrameParser()

    def transact(self, request: bytes) -> Frame:
        (frame,) = self._parser.feed(request)
        (reply,) = self._parser.feed(self.emulator.handle_frame(frame))
        return reply


class SerialLink:
    """Link over a pyserial port (or anything with read/write): one request outstanding."""

    def __init__(self, port, timeout: float = RESPONSE_TIMEOUT_S) -> None:
        self.port = port
        self.timeout = timeout
        self._parser = FrameParser()

    def transact(self, request: bytes) -> Frame:
        expected_seq = request[3]
        self.port.write(request)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            data = self.port.read(getattr(self.port, "in_waiting", 0) or 1)
            for item in self._parser.feed(data):
                if not isinstance(item, Frame):
                    raise ControllerError(f"corrupted reply: {item}")
                if item.seq == expected_seq:
                    return item
                # A late reply to a request we already gave up on: skip it.
        self._parser.reset()
        raise ControllerError(f"no reply within {self.timeout} s")


class _SocketPort:
    """Minimal read/write adapter over an accepted TCP socket (for --listen)."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        sock.settimeout(0.05)

    def write(self, data: bytes) -> int:
        self.sock.sendall(data)
        return len(data)

    def read(self, size: int = 1) -> bytes:
        try:
            return self.sock.recv(max(size, 4096))
        except TimeoutError:
            return b""

    def close(self) -> None:
        self.sock.close()


# ---------------------------------------------------------------- sequencer


@dataclass
class MockFPGA:
    """Sequencer state: logical time, event ids and SEQ numbers, like the RTL keeps them."""

    link: LocalLink | SerialLink
    readout_samples: int = 8
    tick: int = 0
    _event: int = 0
    _seq: int = 0
    last_iq: list[tuple[int, int]] = field(default_factory=list)

    def _send(self, msg: Message) -> Message:
        seq = self._seq
        self._seq = (self._seq + 1) % 256
        reply = self.link.transact(encode_message(msg, seq))
        if reply.seq != seq:
            raise ControllerError(f"reply SEQ {reply.seq} != request SEQ {seq}")
        answer = decode_payload(reply)
        if isinstance(answer, Error):
            raise ControllerError(f"emulator rejected {type(msg).__name__}: {ErrorCode(answer.error_code).name}")
        return answer

    def _next_event(self) -> int:
        self._event += 1
        return self._event

    def reset(self) -> None:
        answer = self._send(Reset(self._next_event()))
        assert isinstance(answer, Ack)
        self.tick = 0

    def sync(self, attempts: int = 3) -> None:
        """RESET until the emulator answers. Bytes sent while the other end is still opening
        its port can be discarded (pyserial clears its input buffer on open), so the first
        request may time out; the spec's remedy is to reset and start again."""
        for attempt in range(1, attempts + 1):
            try:
                self.reset()
                return
            except ControllerError:
                if attempt == attempts:
                    raise

    def pulse(self, phase: int, samples: int, gain: int = FULL_GAIN, freq_word: int = 0, channel: int = 0) -> None:
        self._send(Pulse(self._next_event(), self.tick, channel, freq_word, phase, gain, samples))
        self.tick += samples

    def wait(self, ticks: int) -> None:
        """Idle time: no message is sent; the next event simply carries a later tick."""
        self.tick += ticks

    def readout(self, channel: int = 0) -> int:
        answer = self._send(Readout(self._next_event(), self.tick, channel, self.readout_samples))
        assert isinstance(answer, IQData)
        self.last_iq = answer.samples
        return classify_iq(answer.samples)


# ------------------------------------------------------------------------ CLI


DEMO = {"X": [(0, 10)], "X/2": [(0, 5)], "H": [(0, 10), (48, 5)]}
# Spec section 07, in full: (phase index, samples) at full gain, K = 0.
ACCEPTANCE = {
    "idle": [],
    "X": [(0, 10)],
    "Y": [(16, 10)],
    "X/2": [(0, 5)],
    "X X": [(0, 10), (0, 10)],
    "H": [(0, 10), (48, 5)],
    "H H": [(0, 10), (48, 5)] * 2,
}


def _demo(fpga: MockFPGA, shots: int, programs: dict) -> None:
    """Run each program for ``shots`` shots and print its readout statistics."""
    for name, pulses in programs.items():
        ones = 0
        for _ in range(shots):
            fpga.reset()
            for phase, samples in pulses:
                fpga.pulse(phase, samples)
            ones += fpga.readout()
        print(f"{name:4s} P(1) = {ones / shots:.3f}  ({shots} shots)")


def _bell_demo(fpga: MockFPGA, shots: int) -> None:
    from .experiments import bell_experiment

    result = bell_experiment(fpga, shots)
    counts = "  ".join(f"{k}: {v}" for k, v in result.counts.items())
    print(f"Bell (q0 q1)  {counts}  -> qubits agree in {result.correlation:.1%} of {shots} shots")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Play the FPGA against a qubit emulator")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--port", help="serial port or pyserial URL of a running qctrl-emulator")
    where.add_argument("--listen", type=int, metavar="TCP_PORT", help="wait for qctrl-emulator to connect via socket://")
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--acceptance", action="store_true", help="run all acceptance programs of spec section 07, not just the demo gates")
    ap.add_argument("--bell", action="store_true", help="also prepare and read a Bell state (emulator needs --qubits 2)")
    args = ap.parse_args(argv)

    if args.port:
        from .serial_service import open_port

        port = open_port(args.port)
        link: LocalLink | SerialLink = SerialLink(port)
    elif args.listen:
        server = socket.create_server(("127.0.0.1", args.listen))
        print(f"Waiting for: qctrl-emulator --port socket://127.0.0.1:{args.listen}")
        sock, _ = server.accept()
        server.close()
        port = _SocketPort(sock)
        link = SerialLink(port)
    else:
        port = None
        link = LocalLink(QubitEmulator(n_qubits=2 if args.bell else 1))
        print("No --port/--listen given: using an in-process emulator.")

    try:
        fpga = MockFPGA(link)
        fpga.sync()
        _demo(fpga, args.shots, ACCEPTANCE if args.acceptance else DEMO)
        if args.bell:
            _bell_demo(fpga, args.shots)
    finally:
        if port is not None:
            port.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
