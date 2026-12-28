"""Pulse reconstruction (Q1.15 LUT), state evolution and noisy I/Q readout.

This module is the "quantum physics" half of QCTRL-7020. The FPGA sends pulse
*descriptors*; we rebuild the exact fixed-point samples it generates, evolve the
qubit(s) with them, and answer READOUT requests with noisy I/Q samples (never the
measured bit itself).

The state is a density matrix rho, so the model can include decoherence:
T1 (energy relaxation) and T2 (dephasing). With ``t1=t2=None`` (default) the
qubit is ideal, as in the V1 spec, and pure states stay pure.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache

import numpy as np

from .protocol import (
    CHANNEL_COUPLER,
    Ack,
    Error,
    ErrorCode,
    Frame,
    IQData,
    Message,
    MsgType,
    ProtocolError,
    Pulse,
    Readout,
    Reset,
    decode_payload,
    encode_message,
)

log = logging.getLogger("qctrl.emulator")

# ------------------------------------------------------------------ constants

LUT_SIZE = 64
QUARTER_TURN = LUT_SIZE // 4  # 16 entries = 90 degrees; turns sine into cosine
Q15_ONE = 32768  # Q1.15: real value = integer / 32768

SAMPLE_PERIOD_S = 20e-9  # 50 MHz sample clock
RABI_OMEGA = 2 * math.pi * 2.5e6  # rad/s of rotation at full (normalized) drive
# Rotation angle (about the drive axis) contributed by one full-scale sample, divided by 2:
# U = exp(-i * HALF_STEP * (I/32768 * X + Q/32768 * Y)).
HALF_STEP = RABI_OMEGA * SAMPLE_PERIOD_S / 2

READOUT_SIGMA = 0.15  # Gaussian noise per component, in normalized units
READOUT_CENTER_0 = (-0.4, -0.1)
READOUT_CENTER_1 = (+0.4, +0.1)

PAULI_Z = np.diag([1.0, -1.0]).astype(np.complex128)


# ------------------------------------------------- 1. pulse sample reconstruction


def _build_lut() -> np.ndarray:
    # LUT[a] = clip(round(32768*sin(2*pi*a/64)), -32768, 32767), exactly as in the spec.
    a = np.arange(LUT_SIZE)
    raw = np.round(32768 * np.sin(2 * np.pi * a / LUT_SIZE))
    return np.clip(raw, -32768, 32767).astype(np.int64)


LUT = _build_lut()


def pulse_samples(freq_word: int, start_phase: int, amplitude: int, duration: int) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild the FPGA's I and Q sample streams for one pulse, as int64 arrays.

    ``start_phase`` is the actual LUT address of the first active sample. The phase
    advances by ``freq_word`` entries per sample (K = 0 means a constant phase).
    The product ``amplitude * LUT[...]`` is a signed integer; ``>> 15`` is an
    arithmetic (floor) shift, matching hardware behaviour.
    """
    n = np.arange(duration, dtype=np.int64)
    addr = (start_phase + n * freq_word) % LUT_SIZE
    i = (amplitude * LUT[(addr + QUARTER_TURN) % LUT_SIZE]) >> 15
    q = (amplitude * LUT[addr]) >> 15
    return i, q


# ----------------------------------------------------------- 2. state evolution


def _rotation_terms(i: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample terms of U_k = [[c, -i*conj(w)], [-i*w, c]].

    Each sample is U = exp(-i*HALF_STEP*(vx*X + vy*Y)) with v = (I, Q)/32768.
    Because (v.sigma)^2 = |v|^2 * identity, this has the closed form
        U = cos(HALF_STEP*|v|) * 1  -  i * sin(HALF_STEP*|v|) * (v/|v|).sigma
    and (v/|v|).sigma = [[0, vx - i*vy], [vx + i*vy, 0]] / |v|. Exact, no truncation.
    """
    vx = i / Q15_ONE
    vy = q / Q15_ONE
    r = np.hypot(vx, vy)
    angle = HALF_STEP * r
    c = np.cos(angle)
    # sin(angle)/r is finite as r -> 0; a zero sample is the identity.
    sinc = np.where(r > 0, np.sin(angle) / np.where(r > 0, r, 1.0), 0.0)
    w = (vx + 1j * vy) * sinc  # sin(angle) * (vx + i*vy)/|v|
    return c, w


def evolve(state: np.ndarray, i: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Apply one rotation per (I, Q) sample to a 2-component state vector."""
    c, w = _rotation_terms(i, q)
    a, b = complex(state[0]), complex(state[1])
    for ck, wk in zip(c.tolist(), w.tolist()):
        a, b = ck * a - 1j * wk.conjugate() * b, ck * b - 1j * wk * a
    return np.array([a, b], dtype=np.complex128)


def pulse_unitary(i: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The whole pulse as one 2x2 unitary: its columns are the evolved basis states."""
    return np.column_stack([evolve(np.array([1, 0]), i, q), evolve(np.array([0, 1]), i, q)])


def sample_unitaries(i: np.ndarray, q: np.ndarray) -> np.ndarray:
    """One 2x2 unitary per sample, shape (N, 2, 2); used when decoherence acts between samples."""
    c, w = _rotation_terms(i, q)
    u = np.empty((len(c), 2, 2), dtype=np.complex128)
    u[:, 0, 0] = c
    u[:, 1, 1] = c
    u[:, 0, 1] = -1j * np.conj(w)
    u[:, 1, 0] = -1j * w
    return u


def coupler_phase_per_sample(amplitude: int) -> float:
    """Conditional phase on |11> from one coupler sample: H/hbar = Omega*(gain/32768)*|11><11|.

    Same Omega as the drive, so 10 samples at full gain give a phase of pi: a CZ gate.
    """
    return RABI_OMEGA * (amplitude / Q15_ONE) * SAMPLE_PERIOD_S


# ------------------------------------------------------------- 3. decoherence


def validate_coherence(t1: float | None, t2: float | None) -> None:
    if t1 is not None and t1 <= 0:
        raise ValueError(f"T1 must be positive, got {t1}")
    if t2 is not None and t2 <= 0:
        raise ValueError(f"T2 must be positive, got {t2}")
    if t1 is not None and t2 is not None and t2 > 2 * t1:
        raise ValueError(f"T2 ({t2}) cannot exceed 2*T1 ({2 * t1}): relaxation alone already dephases")


@lru_cache(maxsize=256)
def decay_kraus(t: float, t1: float | None, t2: float | None) -> tuple[np.ndarray, ...]:
    """Kraus operators for ``t`` seconds of T1 relaxation plus pure dephasing on one qubit.

    Amplitude damping (gamma = 1 - e^(-t/T1)) moves population 1 -> 0 and also shrinks
    the coherence by sqrt(1 - gamma) = e^(-t/2T1). Phase damping supplies the rest of the
    coherence loss, so in total P(1) decays as e^(-t/T1) and |rho01| as e^(-t/T2).
    """
    gamma = 0.0 if t1 is None else 1.0 - math.exp(-t / t1)
    amp = [
        np.array([[1, 0], [0, math.sqrt(1 - gamma)]], dtype=np.complex128),
        np.array([[0, math.sqrt(gamma)], [0, 0]], dtype=np.complex128),
    ]
    if t2 is None:
        return tuple(amp)
    # Coherence factor still needed after amplitude damping: e^(-t/T2) / e^(-t/2T1) = e^(-t/T_phi).
    extra = math.exp(-t / t2 + (0.0 if t1 is None else t / (2 * t1)))
    p = (1.0 - extra) / 2  # phase flip probability: coherence scales by (1 - 2p)
    phase = [math.sqrt(1 - p) * np.eye(2, dtype=np.complex128), math.sqrt(p) * PAULI_Z]
    return tuple(ph @ a for ph in phase for a in amp)


# --------------------------------------------------------------- 4. readout


def classify_iq(samples: list[tuple[int, int]]) -> int:
    """What the FPGA readout processor does at first: integrate I, call it 1 if sum(I) >= 0."""
    return 1 if sum(i for i, _ in samples) >= 0 else 0


# ------------------------------------------------------------------ emulator


class QubitEmulator:
    """Ideal or decohering qubit(s) driven by FPGA pulse descriptors.

    ``seed`` makes measurement outcomes and readout noise reproducible.
    ``t1`` / ``t2`` (seconds) enable decoherence; ``None`` means that process is absent.
    ``n_qubits`` sets the register size; qubit k is driven and read on channel k.
    Basis ordering follows Qiskit: qubit 0 is the least significant bit of the index.
    ``measurements`` logs every collapsed bit locally, for verification only.
    """

    def __init__(
        self, seed: int | None = None, *, n_qubits: int = 1, t1: float | None = None, t2: float | None = None
    ) -> None:
        if n_qubits not in (1, 2):
            raise ValueError("n_qubits must be 1 or 2")
        validate_coherence(t1, t2)
        self.n_qubits = n_qubits
        self.dim = 2**n_qubits
        self.t1, self.t2 = t1, t2
        self._rng = np.random.default_rng(seed)
        self._cache: dict = {}
        self.measurements: list[int] = []
        self.reset()

    # -- state access ---------------------------------------------------------

    @property
    def decoherence(self) -> bool:
        return self.t1 is not None or self.t2 is not None

    @property
    def state(self) -> np.ndarray:
        """The state vector, when the state is pure (global phase is arbitrary)."""
        if self.purity < 1 - 1e-9:
            raise ValueError(f"state is mixed (purity {self.purity:.6f}); use .rho")
        vals, vecs = np.linalg.eigh(self.rho)
        return vecs[:, np.argmax(vals)]

    @state.setter
    def state(self, psi) -> None:
        psi = np.asarray(psi, dtype=np.complex128)
        self.rho = np.outer(psi, psi.conj())

    @property
    def purity(self) -> float:
        """Tr(rho^2): 1 for a pure state, 1/dim for a completely mixed one."""
        return float(np.real(np.trace(self.rho @ self.rho)))

    def p1(self, qubit: int = 0) -> float:
        """Probability that ``qubit`` reads 1."""
        diag = np.real(np.diag(self.rho))
        return float(sum(diag[k] for k in range(self.dim) if (k >> qubit) & 1))

    @property
    def probability_one(self) -> float:
        return self.p1(0)

    # -- physics -----------------------------------------------------------------

    def reset(self) -> None:
        self.rho = np.zeros((self.dim, self.dim), dtype=np.complex128)
        self.rho[0, 0] = 1
        self.time = 0  # logical time, in FPGA clock ticks (1 tick = 1 sample = 20 ns)

    def _embed(self, op: np.ndarray, qubit: int) -> np.ndarray:
        """Lift a 2x2 operator on ``qubit`` to the full register (qubit 0 = rightmost factor)."""
        full = np.eye(1, dtype=np.complex128)
        for k in reversed(range(self.n_qubits)):
            full = np.kron(full, op if k == qubit else np.eye(2))
        return full

    # Channels are cached as matrices acting on vec(rho) (column-stacked), so a pulse or gap
    # that repeats every shot costs one small matrix-vector product after the first time.
    #   unitary:  vec(U rho U^+)        = kron(conj(U), U) @ vec(rho)
    #   Kraus:    vec(sum K rho K^+)    = sum kron(conj(K), K) @ vec(rho)
    _CACHE_LIMIT = 4096

    def _apply_superop(self, s: np.ndarray) -> None:
        d = self.dim
        self.rho = (s @ self.rho.reshape(-1, order="F")).reshape(d, d, order="F")

    def _cached(self, key, build):
        if key not in self._cache:
            if len(self._cache) >= self._CACHE_LIMIT:
                self._cache.clear()
            self._cache[key] = build()
        return self._cache[key]

    def _decay_superop(self, ticks: int) -> np.ndarray:
        """Relaxation/dephasing of every qubit for ``ticks`` samples, as one superoperator."""

        def build():
            kraus = decay_kraus(ticks * SAMPLE_PERIOD_S, self.t1, self.t2)
            s = np.eye(self.dim**2, dtype=np.complex128)
            for qubit in range(self.n_qubits):
                full = [self._embed(k, qubit) for k in kraus]
                s = sum(np.kron(k.conj(), k) for k in full) @ s
            return s

        return self._cached(("decay", ticks), build)

    def _pulse_channel(self, pulse: Pulse, qubit: int) -> np.ndarray:
        """Full-register unitary (ideal) or superoperator (with decoherence) for one pulse."""

        def build():
            if not self.decoherence:
                i, q = pulse_samples(pulse.freq_word, pulse.start_phase, pulse.amplitude, pulse.duration)
                return self._embed(pulse_unitary(i, q), qubit)
            # The LUT address repeats every 64/gcd(K, 64) samples (every sample for K = 0), so build
            # one period and raise it to a power. Stepping through a 65535-sample pulse one sample at
            # a time takes longer than the FPGA's 2 s response timeout.
            period = LUT_SIZE // math.gcd(pulse.freq_word, LUT_SIZE)
            repeats, tail = divmod(pulse.duration, period)
            i, q = pulse_samples(pulse.freq_word, pulse.start_phase, pulse.amplitude, min(pulse.duration, period))
            step_decay = self._decay_superop(1)
            s = np.eye(self.dim**2, dtype=np.complex128)
            s_tail = s
            for n, u in enumerate(sample_unitaries(i, q), start=1):  # rotate, then 20 ns of decay, per sample
                uf = self._embed(u, qubit)
                s = step_decay @ (np.kron(uf.conj(), uf) @ s)
                if n == tail:
                    s_tail = s
            return s_tail @ np.linalg.matrix_power(s, repeats)

        key = ("pulse", qubit, pulse.freq_word, pulse.start_phase, pulse.amplitude, pulse.duration)
        return self._cached(key, build)

    def _coupler_channel(self, pulse: Pulse) -> np.ndarray:
        """CZ-type coupler pulse: |11> picks up phase; every sample is identical."""

        def build():
            phi = coupler_phase_per_sample(pulse.amplitude)
            if not self.decoherence:
                return np.diag([1, 1, 1, np.exp(-1j * phi * pulse.duration)]).astype(np.complex128)
            step = np.diag([1, 1, 1, np.exp(-1j * phi)]).astype(np.complex128)
            one_sample = self._decay_superop(1) @ np.kron(step.conj(), step)  # rotate, then 20 ns decay
            return np.linalg.matrix_power(one_sample, pulse.duration)

        return self._cached(("coupler", pulse.amplitude, pulse.duration), build)

    def _advance_to(self, tick: int, what: str) -> None:
        if tick < self.time:
            raise ProtocolError(ErrorCode.INVALID_TIME, f"{what} tick {tick} is before logical time {self.time}")
        if self.decoherence and tick > self.time:  # idle gap: decay only
            self._apply_superop(self._decay_superop(tick - self.time))
        self.time = tick

    def _qubit_for(self, channel: int) -> int:
        if not 0 <= channel < self.n_qubits:
            raise ProtocolError(ErrorCode.INVALID_FIELD, f"channel {channel} has no qubit")
        return channel

    def apply_pulse(self, pulse: Pulse) -> None:
        if pulse.channel == CHANNEL_COUPLER:
            if self.n_qubits < 2:
                raise ProtocolError(ErrorCode.INVALID_FIELD, "coupler pulse needs a two-qubit emulator")
            self._advance_to(pulse.tick, "pulse")
            channel = self._coupler_channel(pulse)
        else:
            qubit = self._qubit_for(pulse.channel)
            self._advance_to(pulse.tick, "pulse")
            channel = self._pulse_channel(pulse, qubit)
        if self.decoherence:
            self._apply_superop(channel)
        else:
            self.rho = channel @ self.rho @ channel.conj().T
        self.time = pulse.tick + pulse.duration

    def measure(self, sample_count: int, tick: int, qubit: int = 0) -> list[tuple[int, int]]:
        """Sample a bit from P(1), collapse that qubit, return noisy I/Q (readout is instantaneous)."""
        self._advance_to(tick, "readout")
        p1 = min(max(self.p1(qubit), 0.0), 1.0)
        bit = int(self._rng.random() < p1)
        keep = np.array([((k >> qubit) & 1) == bit for k in range(self.dim)], dtype=float)
        projector = np.diag(keep)
        self.rho = projector @ self.rho @ projector
        self.rho /= np.real(np.trace(self.rho))
        self.measurements.append(bit)
        return self._iq_samples(bit, sample_count)

    def _iq_samples(self, bit: int, n: int) -> list[tuple[int, int]]:
        ci, cq = READOUT_CENTER_1 if bit else READOUT_CENTER_0
        raw = self._rng.normal(loc=(ci, cq), scale=READOUT_SIGMA, size=(n, 2))
        quantized = np.clip(np.round(raw * Q15_ONE), -32768, 32767).astype(int)
        return [(int(i), int(q)) for i, q in quantized]

    # -- message handling -----------------------------------------------------------

    def handle_message(self, msg: Message) -> Message:
        """Process one decoded request and return the response message.

        An unexpected exception becomes ERROR 4 (internal failure) with the state left as it
        was, so one bug cannot take the serial service down in the middle of a session.
        """
        before = self.rho, self.time
        try:
            if isinstance(msg, Pulse):
                self.apply_pulse(msg)
                return Ack(msg.event_id)
            if isinstance(msg, Reset):
                self.reset()
                return Ack(msg.event_id)
            if isinstance(msg, Readout):
                qubit = self._qubit_for(msg.channel)
                return IQData(msg.event_id, self.measure(msg.sample_count, msg.tick, qubit))
        except ProtocolError as err:
            return Error(msg.event_id, err.code)
        except Exception:
            log.exception("internal failure while handling %r", msg)
            self.rho, self.time = before
            return Error(msg.event_id, ErrorCode.INTERNAL)
        # ACK / ERROR / IQ_DATA are Python -> FPGA messages; receiving one is a protocol violation.
        return Error(getattr(msg, "event_id", 0), ErrorCode.INVALID_FIELD)

    def handle_frame(self, frame: Frame) -> bytes:
        """Decode a CRC-verified frame, process it, and return the encoded response frame.

        A malformed payload yields an ERROR frame without touching the quantum state.
        The request SEQ is echoed in every response. An ERROR frame from the FPGA gets no
        response (empty bytes): answering an error with an error could loop forever.
        """
        if frame.type == MsgType.ERROR:
            return b""
        try:
            msg = decode_payload(frame)
        except ProtocolError as err:
            return encode_message(Error(self._event_id_of(frame), err.code), frame.seq)
        return encode_message(self.handle_message(msg), frame.seq)

    @staticmethod
    def error_frame(err: ProtocolError) -> bytes:
        """ERROR frame for a rejected frame from the parser (e.g. CRC failure). Event id unknown -> 0."""
        return encode_message(Error(0, err.code), err.seq if err.seq is not None else 0)

    @staticmethod
    def _event_id_of(frame: Frame) -> int:
        # The first 4 payload bytes are the event id for every request type, when present.
        return int.from_bytes(frame.payload[:4], "little") if len(frame.payload) >= 4 else 0
