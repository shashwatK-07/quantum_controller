"""Pulse reconstruction (Q1.15 LUT), state evolution and noisy I/Q readout.

This module is the "quantum physics" half of QCTRL-7020. The FPGA sends pulse
*descriptors*; we rebuild the exact fixed-point samples it generates, evolve a
single ideal qubit with them, and answer READOUT requests with noisy I/Q samples
(never the measured bit itself).
"""

from __future__ import annotations

import math

import numpy as np

from .protocol import (
    Ack,
    Error,
    ErrorCode,
    Frame,
    IQData,
    Message,
    ProtocolError,
    Pulse,
    Readout,
    Reset,
    decode_payload,
    encode_message,
)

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
    arithmetic (floor) shift, matching hardware behaviour for negative values.
    """
    n = np.arange(duration, dtype=np.int64)
    addr = (start_phase + n * freq_word) % LUT_SIZE
    i = (amplitude * LUT[(addr + QUARTER_TURN) % LUT_SIZE]) >> 15
    q = (amplitude * LUT[addr]) >> 15
    return i, q


# ----------------------------------------------------------- 2. state evolution


def evolve(state: np.ndarray, i: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Apply one rotation per (I, Q) sample to a 2-component state vector.

    Each sample is U = exp(-i*HALF_STEP*(vx*X + vy*Y)) with v = (I, Q)/32768.
    Because (v.sigma)^2 = |v|^2 * identity, this has the closed form
        U = cos(HALF_STEP*|v|) * 1  -  i * sin(HALF_STEP*|v|) * (v/|v|).sigma
    and (v/|v|).sigma = [[0, vx - i*vy], [vx + i*vy, 0]] / |v|.
    The result is exact (no matrix-exponential truncation) and cheap to evaluate.
    """
    vx = i / Q15_ONE
    vy = q / Q15_ONE
    r = np.hypot(vx, vy)
    angle = HALF_STEP * r
    cos = np.cos(angle)
    # sin(angle)/r is finite as r -> 0 (it tends to HALF_STEP); a zero sample is the identity.
    sinc = np.where(r > 0, np.sin(angle) / np.where(r > 0, r, 1.0), 0.0)
    w = (vx + 1j * vy) * sinc  # sin(angle) * (vx + i*vy)/|v|

    a, b = complex(state[0]), complex(state[1])
    for c, wk in zip(cos.tolist(), w.tolist()):
        a, b = c * a - 1j * wk.conjugate() * b, c * b - 1j * wk * a
    return np.array([a, b], dtype=np.complex128)


# --------------------------------------------------------------- 3. readout


def classify_iq(samples: list[tuple[int, int]]) -> int:
    """What the FPGA readout processor does at first: integrate I, call it 1 if sum(I) >= 0."""
    return 1 if sum(i for i, _ in samples) >= 0 else 0


# ------------------------------------------------------------------ emulator


class QubitEmulator:
    """One ideal two-level qubit driven by FPGA pulse descriptors.

    ``seed`` makes measurement outcomes and readout noise reproducible.
    ``measurements`` logs every collapsed bit locally for verification only.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.state = np.array([1, 0], dtype=np.complex128)
        self.time = 0  # logical time, in FPGA clock ticks (1 tick = 1 sample = 20 ns)
        self.measurements: list[int] = []

    # -- physics -----------------------------------------------------------------

    def reset(self) -> None:
        self.state = np.array([1, 0], dtype=np.complex128)
        self.time = 0

    @property
    def probability_one(self) -> float:
        return float(abs(self.state[1]) ** 2)

    def apply_pulse(self, pulse: Pulse) -> None:
        if pulse.tick < self.time:
            raise ProtocolError(
                ErrorCode.INVALID_TIME, f"pulse tick {pulse.tick} is before logical time {self.time}"
            )
        i, q = pulse_samples(pulse.freq_word, pulse.start_phase, pulse.amplitude, pulse.duration)
        self.state = evolve(self.state, i, q)
        self.time = pulse.tick + pulse.duration  # gaps between pulses cause no evolution

    def measure(self, sample_count: int, tick: int) -> list[tuple[int, int]]:
        """Sample a bit from P(1), collapse the state, return noisy I/Q (readout is instantaneous)."""
        if tick < self.time:
            raise ProtocolError(ErrorCode.INVALID_TIME, f"readout tick {tick} is before logical time {self.time}")
        bit = int(self._rng.random() < self.probability_one)
        self.state = np.array([1 - bit, bit], dtype=np.complex128)
        self.time = tick
        self.measurements.append(bit)
        return self._iq_samples(bit, sample_count)

    def _iq_samples(self, bit: int, n: int) -> list[tuple[int, int]]:
        ci, cq = READOUT_CENTER_1 if bit else READOUT_CENTER_0
        raw = self._rng.normal(loc=(ci, cq), scale=READOUT_SIGMA, size=(n, 2))
        quantized = np.clip(np.round(raw * Q15_ONE), -32768, 32767).astype(int)
        return [(int(i), int(q)) for i, q in quantized]

    # -- message handling -----------------------------------------------------------

    def handle_message(self, msg: Message) -> Message:
        """Process one decoded request and return the response message."""
        try:
            if isinstance(msg, Pulse):
                self.apply_pulse(msg)
                return Ack(msg.event_id)
            if isinstance(msg, Reset):
                self.reset()
                return Ack(msg.event_id)
            if isinstance(msg, Readout):
                return IQData(msg.event_id, self.measure(msg.sample_count, msg.tick))
        except ProtocolError as err:
            return Error(msg.event_id, err.code)
        # ACK / ERROR / IQ_DATA are Python -> FPGA messages; receiving one is a protocol violation.
        return Error(getattr(msg, "event_id", 0), ErrorCode.INVALID_FIELD)

    def handle_frame(self, frame: Frame) -> bytes:
        """Decode a CRC-verified frame, process it, and return the encoded response frame.

        A malformed payload yields an ERROR frame without touching the quantum state.
        The request SEQ is echoed in every response.
        """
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
