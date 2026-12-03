import random
import struct

import pytest

from emulator.protocol import (
    Ack,
    Error,
    ErrorCode,
    Frame,
    FrameParser,
    IQData,
    MsgType,
    Pulse,
    ProtocolError,
    Readout,
    Reset,
    crc16_ccitt_false,
    crc16_ccitt_false_bitwise,
    decode_payload,
    encode_frame,
    encode_message,
)

# Spec section 05: event 1, SEQ 1, tick 0, channel 0, freq 0, phase 0, gain 32767, duration 10.
SPEC_X_PULSE_FRAME = bytes.fromhex(
    "AA 55 10 01 13 00 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 FF 7F 0A 00 40 F5"
)
X_PULSE = Pulse(event_id=1, tick=0, channel=0, freq_word=0, start_phase=0, amplitude=32767, duration=10)


def parse_all(data: bytes):
    return FrameParser().feed(data)


# ---------------------------------------------------------------------- CRC / framing


def test_crc_standard_check_value():
    # Published check value for CRC-16/CCITT-FALSE.
    assert crc16_ccitt_false(b"123456789") == 0x29B1


def test_table_crc_matches_bitwise_reference():
    rng = random.Random(0)
    for n in [0, 1, 2, 27, 1030]:
        for _ in range(50):
            data = bytes(rng.randrange(256) for _ in range(n))
            assert crc16_ccitt_false(data) == crc16_ccitt_false_bitwise(data)


def test_spec_x_pulse_frame_is_byte_exact():
    assert encode_message(X_PULSE, seq=1) == SPEC_X_PULSE_FRAME


def test_spec_x_pulse_frame_decodes():
    (frame,) = parse_all(SPEC_X_PULSE_FRAME)
    assert isinstance(frame, Frame) and frame.type == MsgType.PULSE and frame.seq == 1
    assert decode_payload(frame) == X_PULSE


@pytest.mark.parametrize(
    "msg",
    [
        X_PULSE,
        Pulse(0xFFFFFFFF, 2**64 - 1, 0, 31, 63, 0, 65535),
        Readout(7, 1234, 0, 64),
        Reset(99),
        Ack(5),
        Error(0, ErrorCode.CRC_FAILURE),
        IQData(3, [(0, 0), (-32768, 32767), (-1, 1)]),
    ],
)
def test_message_roundtrip(msg):
    (frame,) = parse_all(encode_message(msg, seq=200))
    assert frame.seq == 200
    assert decode_payload(frame) == msg


def test_payload_sizes_match_spec():
    assert len(encode_message(X_PULSE, 0)) == 8 + 19
    assert len(encode_message(Readout(1, 0, 0, 1), 0)) == 8 + 15
    assert len(encode_message(Reset(1), 0)) == 8 + 4
    assert len(encode_message(Ack(1), 0)) == 8 + 4
    assert len(encode_message(Error(0, 1), 0)) == 8 + 5
    assert len(encode_message(IQData(1, [(1, 2)] * 10), 0)) == 8 + 6 + 4 * 10


def test_iq_data_is_interleaved_little_endian():
    frame = encode_message(IQData(1, [(1, -2), (3, 4)]), seq=0)
    payload = frame[6:-2]
    assert payload == bytes.fromhex("01000000 0200 0100 FEFF 0300 0400")


# --------------------------------------------------------------------- stream parsing


def test_byte_by_byte_feed_yields_one_frame():
    parser = FrameParser()
    results = []
    for b in SPEC_X_PULSE_FRAME:
        results += parser.feed(bytes([b]))
    assert [type(r) for r in results] == [Frame]
    assert results[0].payload == SPEC_X_PULSE_FRAME[6:-2]
    assert parser.pending == 0


def test_partial_frame_waits_and_produces_nothing():
    parser = FrameParser()
    assert parser.feed(SPEC_X_PULSE_FRAME[:-1]) == []
    assert parser.pending == len(SPEC_X_PULSE_FRAME) - 1
    (frame,) = parser.feed(SPEC_X_PULSE_FRAME[-1:])
    assert isinstance(frame, Frame)


def test_split_sync_bytes_across_feeds():
    parser = FrameParser()
    assert parser.feed(b"\x00\xAA") == []
    (frame,) = parser.feed(SPEC_X_PULSE_FRAME[1:])
    assert isinstance(frame, Frame)


def test_reset_discards_partial_frame():
    parser = FrameParser()
    parser.feed(SPEC_X_PULSE_FRAME[:10])
    parser.reset()
    assert parser.pending == 0
    (frame,) = parser.feed(SPEC_X_PULSE_FRAME)
    assert isinstance(frame, Frame)


def test_garbage_before_and_between_frames_is_skipped():
    stream = b"\x01\x02\xAA\x03" + SPEC_X_PULSE_FRAME + b"\xFF\xFF\x55" + encode_message(Reset(2), 2)
    frames = parse_all(stream)
    assert [type(f) for f in frames] == [Frame, Frame]
    assert [f.seq for f in frames] == [1, 2]


def test_back_to_back_frames():
    stream = encode_message(X_PULSE, 1) + encode_message(Readout(2, 10, 0, 8), 2) + encode_message(Reset(3), 3)
    assert [f.type for f in parse_all(stream)] == [MsgType.PULSE, MsgType.READOUT, MsgType.RESET]


# ------------------------------------------------------------------ malformed input


@pytest.mark.parametrize("index", [2, 3, 6, 15, len(SPEC_X_PULSE_FRAME) - 1])
def test_single_corrupted_byte_is_a_crc_failure(index):
    bad = bytearray(SPEC_X_PULSE_FRAME)
    bad[index] ^= 0x01
    results = parse_all(bytes(bad))
    errors = [r for r in results if isinstance(r, ProtocolError)]
    assert errors and errors[0].code == ErrorCode.CRC_FAILURE
    assert not any(isinstance(r, Frame) for r in results)


def test_crc_failure_reports_request_seq():
    bad = bytearray(SPEC_X_PULSE_FRAME)
    bad[-1] ^= 0xFF
    (err,) = parse_all(bytes(bad))
    assert err.code == ErrorCode.CRC_FAILURE and err.seq == 1


def test_parser_recovers_after_bad_crc():
    bad = bytearray(SPEC_X_PULSE_FRAME)
    bad[10] ^= 0xFF
    results = parse_all(bytes(bad) + encode_message(Reset(2), 2))
    assert isinstance(results[0], ProtocolError)
    assert isinstance(results[-1], Frame) and results[-1].seq == 2


def test_corrupt_len_does_not_swallow_following_valid_frame():
    bad = bytearray(SPEC_X_PULSE_FRAME)
    bad[4:6] = (500).to_bytes(2, "little")  # claims 500 B payload, frame is really 19 B
    follow = encode_message(Reset(2), 2)
    parser = FrameParser()
    results = parser.feed(bytes(bad) + follow + b"\x00" * 600)
    frames = [r for r in results if isinstance(r, Frame)]
    assert [f.seq for f in frames] == [2]


def test_len_over_1024_is_rejected_and_parser_recovers():
    oversized = b"\xAA\x55\x10\x04" + (1025).to_bytes(2, "little") + b"\x00" * 8
    results = parse_all(oversized + SPEC_X_PULSE_FRAME)
    assert isinstance(results[0], ProtocolError) and results[0].code == ErrorCode.INVALID_FIELD
    assert isinstance(results[-1], Frame)


def test_max_payload_1024_is_accepted():
    frame = encode_frame(MsgType.IQ_DATA, 0, b"\x00" * 1024)
    (parsed,) = parse_all(frame)
    assert isinstance(parsed, Frame) and len(parsed.payload) == 1024


def test_encode_rejects_oversized_payload_and_bad_seq():
    with pytest.raises(ProtocolError):
        encode_frame(MsgType.IQ_DATA, 0, b"\x00" * 1025)
    with pytest.raises(ProtocolError):
        encode_frame(MsgType.ACK, 256, b"")


def test_unknown_message_type_is_invalid_field():
    (frame,) = parse_all(encode_frame(0x55, 9, b""))
    with pytest.raises(ProtocolError) as exc:
        decode_payload(frame)
    assert exc.value.code == ErrorCode.INVALID_FIELD and exc.value.seq == 9


@pytest.mark.parametrize("length", [0, 18, 20])
def test_wrong_pulse_payload_length(length):
    (frame,) = parse_all(encode_frame(MsgType.PULSE, 4, b"\x00" * length))
    with pytest.raises(ProtocolError) as exc:
        decode_payload(frame)
    assert exc.value.code == ErrorCode.INVALID_FIELD and exc.value.seq == 4


def test_iq_data_length_mismatch_with_sample_count():
    payload = (1).to_bytes(4, "little") + (3).to_bytes(2, "little") + b"\x00" * 8  # says 3 pairs, has 2
    (frame,) = parse_all(encode_frame(MsgType.IQ_DATA, 0, payload))
    with pytest.raises(ProtocolError):
        decode_payload(frame)


@pytest.mark.parametrize(
    "overrides",
    [
        {"duration": 0},  # zero duration
        {"start_phase": 64},  # invalid phase
        {"freq_word": 32},
        {"channel": 3},  # no such channel (0, 1 = qubits, 2 = coupler)
        {"channel": 2, "start_phase": 16},  # coupler pulses are unmodulated: phase must be 0
        {"channel": 2, "freq_word": 1},
        {"amplitude": -1},  # negative gain is not allowed
        {"amplitude": 32768},  # on the wire this arrives as i16 -32768
    ],
)
def test_invalid_pulse_fields_rejected_on_encode_and_decode(overrides):
    fields = dict(event_id=1, tick=0, channel=0, freq_word=0, start_phase=0, amplitude=32767, duration=10)
    fields.update(overrides)
    with pytest.raises(ProtocolError):
        encode_message(Pulse(**fields), 0)

    # A peer could still put the bad value on the wire; the decoder must reject it too.
    # Amplitude is masked to its raw 16-bit pattern, so 32768 arrives as i16 -32768.
    payload = struct.pack(
        "<IQBBBHH",
        fields["event_id"],
        fields["tick"],
        fields["channel"],
        fields["freq_word"],
        fields["start_phase"],
        fields["amplitude"] & 0xFFFF,
        fields["duration"],
    )
    (frame,) = parse_all(encode_frame(MsgType.PULSE, 3, payload))
    with pytest.raises(ProtocolError) as exc:
        decode_payload(frame)
    assert exc.value.code == ErrorCode.INVALID_FIELD and exc.value.seq == 3


@pytest.mark.parametrize("amplitude", [0, 1, 32767])
def test_gain_bounds_are_accepted(amplitude):
    pulse = Pulse(1, 0, 0, 0, 0, amplitude, 10)
    (frame,) = parse_all(encode_message(pulse, 0))
    assert decode_payload(frame) == pulse


@pytest.mark.parametrize("channel", [0, 1, 2])
def test_pulse_channels_0_to_2_are_valid_on_the_wire(channel):
    pulse = Pulse(1, 0, channel, 0, 0, 32767, 10)
    (frame,) = parse_all(encode_message(pulse, 0))
    assert decode_payload(frame) == pulse


def test_readout_channel_2_is_invalid():
    with pytest.raises(ProtocolError):
        encode_message(Readout(1, 0, 2, 8), 0)  # the coupler cannot be read out


@pytest.mark.parametrize("count", [0, 65])
def test_readout_sample_count_bounds(count):
    with pytest.raises(ProtocolError):
        encode_message(Readout(1, 0, 0, count), 0)
