"""UART frame encoding/decoding and CRC-16. Follows the Software Specification.

Frame layout (all multibyte fields little-endian)::

    SYNC(2: AA 55) | TYPE(1) | SEQ(1) | LEN(2) | PAYLOAD(LEN) | CRC(2)

CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, xorout 0) covers
TYPE through PAYLOAD and excludes SYNC and CRC itself.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Union

SYNC = b"\xAA\x55"
MAX_PAYLOAD = 1024
HEADER_LEN = 6  # SYNC(2) + TYPE(1) + SEQ(1) + LEN(2)
CRC_LEN = 2

# Field limits from spec sections 02 and 04.
MAX_FREQ_WORD = 31
MAX_PHASE_INDEX = 63
MIN_AMPLITUDE = 0  # gain is non-negative: the phase index already selects every rotation axis
MAX_AMPLITUDE = 32767
MAX_DURATION = 65535
MIN_SAMPLE_COUNT = 1
MAX_SAMPLE_COUNT = 64

# Channels. V1 uses only channel 0. The two-qubit extension (docs/Spec_Addendum_Two_Qubit.md)
# adds qubit 1 and a coupler. Whether a channel exists is the emulator's call: a single-qubit
# emulator still answers channel != 0 with INVALID_FIELD.
CHANNEL_QUBIT0 = 0
CHANNEL_QUBIT1 = 1
CHANNEL_COUPLER = 2  # CZ coupler: rectangular pulse, freq_word and start_phase must be 0
MAX_PULSE_CHANNEL = CHANNEL_COUPLER
MAX_READOUT_CHANNEL = CHANNEL_QUBIT1


class MsgType(IntEnum):
    PULSE = 0x10
    READOUT = 0x11
    IQ_DATA = 0x12
    RESET = 0x14
    ACK = 0x80
    ERROR = 0x81


class ErrorCode(IntEnum):
    CRC_FAILURE = 1
    INVALID_FIELD = 2  # invalid length / type / field value
    INVALID_TIME = 3  # invalid logical time (raised by the emulator, not here)
    INTERNAL = 4


class ProtocolError(Exception):
    """A frame or payload that violates the spec. Carries the wire error code."""

    def __init__(self, code: ErrorCode, message: str, seq: int | None = None):
        super().__init__(message)
        self.code = code
        self.seq = seq


# --------------------------------------------------------------------------- CRC


def crc16_ccitt_false_bitwise(data: bytes, init: int = 0xFFFF) -> int:
    """Reference implementation, one bit at a time (the way the RTL computes it)."""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


# _CRC_TABLE[b] is the effect of shifting byte b through the 8 bit-steps above, precomputed.
_CRC_TABLE = [crc16_ccitt_false_bitwise(bytes([b]), init=0) for b in range(256)]


def crc16_ccitt_false(data: bytes, init: int = 0xFFFF) -> int:
    """Table-driven CRC-16/CCITT-FALSE: one lookup per byte; identical to the bitwise version."""
    crc = init
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[(crc >> 8) ^ byte]
    return crc


# ------------------------------------------------------------------------ frames


@dataclass(frozen=True)
class Frame:
    type: int
    seq: int
    payload: bytes = b""


def encode_frame(msg_type: int, seq: int, payload: bytes = b"") -> bytes:
    if not 0 <= seq <= 255:
        raise ProtocolError(ErrorCode.INVALID_FIELD, f"seq {seq} out of range 0-255")
    if len(payload) > MAX_PAYLOAD:
        raise ProtocolError(ErrorCode.INVALID_FIELD, f"payload {len(payload)} B exceeds {MAX_PAYLOAD}")
    body = struct.pack("<BBH", int(msg_type), seq, len(payload)) + payload
    return SYNC + body + struct.pack("<H", crc16_ccitt_false(body))


class FrameParser:
    """Incremental parser for a byte stream that may split or garble frames.

    ``feed()`` returns a list whose items are either a ``Frame`` (CRC verified) or a
    ``ProtocolError`` describing a rejected frame (``.seq`` is set when it is known).
    Malformed input never raises; the parser resynchronizes on the next ``AA 55``.
    A frame cut short stays buffered until more bytes arrive; call ``reset()`` when
    the caller's 2 s response timeout expires.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def reset(self) -> None:
        self._buf.clear()

    @property
    def pending(self) -> int:
        """Number of buffered bytes not yet resolved into a frame."""
        return len(self._buf)

    def feed(self, data: bytes) -> list[Union[Frame, ProtocolError]]:
        self._buf.extend(data)
        out: list[Union[Frame, ProtocolError]] = []
        buf = self._buf

        while True:
            start = buf.find(SYNC)
            if start == -1:
                # Keep a trailing 0xAA: it may be the first half of a split SYNC.
                del buf[: len(buf) - 1 if buf.endswith(SYNC[:1]) else len(buf)]
                return out
            del buf[:start]  # discard garbage before SYNC

            if len(buf) < HEADER_LEN:
                return out
            msg_type, seq, length = struct.unpack_from("<BBH", buf, 2)

            if length > MAX_PAYLOAD:
                out.append(ProtocolError(ErrorCode.INVALID_FIELD, f"LEN {length} exceeds {MAX_PAYLOAD}", seq))
                del buf[:2]  # drop this SYNC and rescan
                continue

            total = HEADER_LEN + length + CRC_LEN
            if len(buf) < total:
                return out  # partial frame, wait for more bytes

            body = bytes(buf[2 : HEADER_LEN + length])
            (rx_crc,) = struct.unpack_from("<H", buf, HEADER_LEN + length)
            if crc16_ccitt_false(body) != rx_crc:
                out.append(ProtocolError(ErrorCode.CRC_FAILURE, "CRC mismatch", seq))
                # LEN itself may be corrupt, so rescan from just after SYNC rather than
                # skipping `total` bytes; a valid frame may sit inside this span.
                del buf[:2]
                continue

            out.append(Frame(msg_type, seq, bytes(buf[HEADER_LEN : HEADER_LEN + length])))
            del buf[:total]


# ---------------------------------------------------------------------- messages


@dataclass(frozen=True)
class Pulse:
    event_id: int
    tick: int
    channel: int
    freq_word: int
    start_phase: int
    amplitude: int
    duration: int


@dataclass(frozen=True)
class Readout:
    event_id: int
    tick: int
    channel: int
    sample_count: int


@dataclass(frozen=True)
class IQData:
    event_id: int
    samples: list[tuple[int, int]] = field(default_factory=list)  # (I, Q) as signed i16


@dataclass(frozen=True)
class Reset:
    event_id: int


@dataclass(frozen=True)
class Ack:
    event_id: int


@dataclass(frozen=True)
class Error:
    event_id: int  # 0 if unavailable
    error_code: int


Message = Union[Pulse, Readout, IQData, Reset, Ack, Error]

_PULSE = struct.Struct("<IQBBBhH")  # 19 B
_READOUT = struct.Struct("<IQBH")  # 15 B
_IQ_HEAD = struct.Struct("<IH")  # 6 B, then N * "<hh"
_EVENT = struct.Struct("<I")  # 4 B
_ERROR = struct.Struct("<IB")  # 5 B


def _check(cond: bool, msg: str, seq: int | None = None) -> None:
    if not cond:
        raise ProtocolError(ErrorCode.INVALID_FIELD, msg, seq)


def _check_i16(value: int, name: str) -> None:
    _check(-32768 <= value <= 32767, f"{name} {value} does not fit in i16")


def _validate_pulse(p: Pulse, seq: int | None = None) -> None:
    _check(0 <= p.channel <= MAX_PULSE_CHANNEL, f"pulse channel {p.channel} not in 0-{MAX_PULSE_CHANNEL}", seq)
    if p.channel == CHANNEL_COUPLER:
        # One encoding per pulse: the coupler pulse is unmodulated, so these fields must be 0.
        _check(p.freq_word == 0 and p.start_phase == 0, "coupler pulse needs freq_word = start_phase = 0", seq)
    _check(0 <= p.freq_word <= MAX_FREQ_WORD, f"freq_word {p.freq_word} not in 0-{MAX_FREQ_WORD}", seq)
    _check(0 <= p.start_phase <= MAX_PHASE_INDEX, f"start_phase {p.start_phase} not in 0-{MAX_PHASE_INDEX}", seq)
    _check(MIN_AMPLITUDE <= p.amplitude <= MAX_AMPLITUDE, f"amplitude {p.amplitude} not in {MIN_AMPLITUDE}-{MAX_AMPLITUDE}", seq)
    _check(1 <= p.duration <= MAX_DURATION, f"duration {p.duration} not in 1-{MAX_DURATION}", seq)


def _validate_readout(r: Readout, seq: int | None = None) -> None:
    _check(
        0 <= r.channel <= MAX_READOUT_CHANNEL, f"readout channel {r.channel} not in 0-{MAX_READOUT_CHANNEL}", seq
    )
    _check(
        MIN_SAMPLE_COUNT <= r.sample_count <= MAX_SAMPLE_COUNT,
        f"sample_count {r.sample_count} not in {MIN_SAMPLE_COUNT}-{MAX_SAMPLE_COUNT}",
        seq,
    )


def encode_payload(msg: Message) -> tuple[int, bytes]:
    """Return ``(message type, payload bytes)`` for a message, validating field ranges."""
    if isinstance(msg, Pulse):
        _validate_pulse(msg)
        return MsgType.PULSE, _PULSE.pack(
            msg.event_id, msg.tick, msg.channel, msg.freq_word, msg.start_phase, msg.amplitude, msg.duration
        )
    if isinstance(msg, Readout):
        _validate_readout(msg)
        return MsgType.READOUT, _READOUT.pack(msg.event_id, msg.tick, msg.channel, msg.sample_count)
    if isinstance(msg, IQData):
        n = len(msg.samples)
        _check(MIN_SAMPLE_COUNT <= n <= MAX_SAMPLE_COUNT, f"IQ sample count {n} not in 1-64")
        for i, q in msg.samples:
            _check_i16(i, "I")
            _check_i16(q, "Q")
        flat = [v for pair in msg.samples for v in pair]
        return MsgType.IQ_DATA, _IQ_HEAD.pack(msg.event_id, n) + struct.pack(f"<{2 * n}h", *flat)
    if isinstance(msg, Reset):
        return MsgType.RESET, _EVENT.pack(msg.event_id)
    if isinstance(msg, Ack):
        return MsgType.ACK, _EVENT.pack(msg.event_id)
    if isinstance(msg, Error):
        return MsgType.ERROR, _ERROR.pack(msg.event_id, msg.error_code)
    raise TypeError(f"not a protocol message: {msg!r}")


def encode_message(msg: Message, seq: int) -> bytes:
    msg_type, payload = encode_payload(msg)
    return encode_frame(msg_type, seq, payload)


def decode_payload(frame: Frame) -> Message:
    """Decode a CRC-verified frame into a message.

    Raises ``ProtocolError(INVALID_FIELD)`` (with the frame's seq) for an unknown type,
    wrong payload length, or an out-of-range field.
    """
    seq, p = frame.seq, frame.payload

    def expect(size: int, name: str) -> None:
        _check(len(p) == size, f"{name} payload must be {size} B, got {len(p)}", seq)

    try:
        mtype = MsgType(frame.type)
    except ValueError:
        raise ProtocolError(ErrorCode.INVALID_FIELD, f"unknown message type 0x{frame.type:02X}", seq) from None

    if mtype is MsgType.PULSE:
        expect(_PULSE.size, "PULSE")
        msg = Pulse(*_PULSE.unpack(p))
        _validate_pulse(msg, seq)
        return msg
    if mtype is MsgType.READOUT:
        expect(_READOUT.size, "READOUT")
        msg = Readout(*_READOUT.unpack(p))
        _validate_readout(msg, seq)
        return msg
    if mtype is MsgType.IQ_DATA:
        _check(len(p) >= _IQ_HEAD.size, "IQ_DATA payload too short", seq)
        event_id, n = _IQ_HEAD.unpack_from(p)
        _check(MIN_SAMPLE_COUNT <= n <= MAX_SAMPLE_COUNT, f"IQ sample_count {n} not in 1-64", seq)
        expect(_IQ_HEAD.size + 4 * n, "IQ_DATA")
        flat = struct.unpack_from(f"<{2 * n}h", p, _IQ_HEAD.size)
        return IQData(event_id, list(zip(flat[0::2], flat[1::2])))
    if mtype is MsgType.RESET:
        expect(_EVENT.size, "RESET")
        return Reset(*_EVENT.unpack(p))
    if mtype is MsgType.ACK:
        expect(_EVENT.size, "ACK")
        return Ack(*_EVENT.unpack(p))
    expect(_ERROR.size, "ERROR")
    return Error(*_ERROR.unpack(p))
