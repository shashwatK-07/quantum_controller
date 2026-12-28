"""The committed golden vectors: in step with the code, and correct when recomputed independently
(plain integer arithmetic from the spec's formulas, the way a testbench would read the files)."""

import math

import pytest

from emulator.emulator import QubitEmulator
from emulator.protocol import Error, ErrorCode, Frame, FrameParser, IQData, crc16_ccitt_false_bitwise, decode_payload
from emulator.vectors import VECTOR_DIR, build


def mem(name):
    """Read a file like $readmemh: drop // comments, one hex word per line."""
    return [line.split("//")[0].strip() for line in (VECTOR_DIR / name).read_text().splitlines()]


def s16(hex4):
    v = int(hex4, 16)
    return v - 65536 if v & 0x8000 else v


@pytest.mark.parametrize("name", build())
def test_committed_file_matches_the_code(name):
    assert (VECTOR_DIR / name).read_text() == build()[name], "run: python -m emulator.vectors"


def test_lut_matches_the_spec_formula():
    lut = [s16(w) for w in mem("sine_lut.mem")]
    assert lut == [max(-32768, min(32767, round(32768 * math.sin(2 * math.pi * a / 64)))) for a in range(64)]
    assert lut[16] == 32767 and lut[48] == -32768


def test_pulse_samples_recomputed_from_the_files_alone():
    lut = [s16(w) for w in mem("sine_lut.mem")]
    samples = iter(mem("pulse_iq.mem"))
    for case in mem("pulse_cases.mem"):
        k, phase, gain, duration = int(case[:2], 16), int(case[2:4], 16), s16(case[4:8]), int(case[8:12], 16)
        for n in range(duration):
            word = next(samples)
            addr = (phase + n * k) % 64
            assert (s16(word[:4]), s16(word[4:])) == (gain * lut[(addr + 16) % 64] // 32768, gain * lut[addr] // 32768)
    assert next(samples, None) is None


def test_readout_cases_recomputed_from_the_files_alone():
    samples = iter(mem("readout_iq.mem"))
    bits = []
    for case in mem("readout_cases.mem"):
        total = sum(s16(next(samples)[:4]) for _ in range(int(case[:2], 16)))
        assert -(2**21) <= total < 2**21
        bits.append(int(case[2:], 16))
        assert bits[-1] == (total >= 0)
    assert next(samples, None) is None and set(bits) == {0, 1}


def test_session_replays_against_the_emulator():
    def frames(name):
        items = FrameParser().feed(bytes.fromhex("".join(mem(name))))
        assert all(isinstance(f, Frame) for f in items)
        return items

    requests, replies = frames("session_fpga_tx.mem"), frames("session_fpga_rx.mem")
    assert len(requests) == len(replies) == 4
    emu = QubitEmulator(seed=0)
    for request, expected in zip(requests, replies):
        (actual,) = FrameParser().feed(emu.handle_frame(request))
        assert (actual.type, actual.seq, len(actual.payload)) == (expected.type, expected.seq, len(expected.payload))
        if not isinstance(decode_payload(expected), IQData):  # the noise differs; everything else is exact
            assert actual == expected
    assert emu.measurements == [1]
    assert decode_payload(replies[-1]) == Error(4, ErrorCode.INVALID_TIME)


def test_session_text_has_valid_crcs():
    lines = [ln for ln in (VECTOR_DIR / "session.txt").read_text().splitlines() if ln.startswith("    ")]
    assert len(lines) == 8
    for ln in lines:
        raw = bytes.fromhex(ln)
        assert crc16_ccitt_false_bitwise(raw[2:-2]) == int.from_bytes(raw[-2:], "little")
