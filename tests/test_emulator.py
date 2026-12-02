"""Emulator tests: pulse reconstruction, physics vs SciPy/Qiskit, the spec's acceptance table,
readout statistics and malformed-input handling. All traffic goes through real protocol frames,
as the FPGA would send it (no hardware needed)."""

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from emulator.emulator import (
    HALF_STEP,
    LUT,
    QubitEmulator,
    classify_iq,
    evolve,
    pulse_samples,
)
from emulator.protocol import (
    Ack,
    Error,
    ErrorCode,
    Frame,
    FrameParser,
    IQData,
    Pulse,
    Readout,
    Reset,
    decode_payload,
    encode_frame,
    encode_message,
)

GAIN = 32767
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)

# Spec section 07: (name, [(phase index, samples), ...], expected P(1))
ACCEPTANCE = [
    ("idle", [], 0.0),
    ("X", [(0, 10)], 1.0),
    ("Y", [(16, 10)], 1.0),
    ("X/2", [(0, 5)], 0.5),
    ("X then X", [(0, 10), (0, 10)], 0.0),
    ("H", [(0, 10), (48, 5)], 0.5),
    ("H then H", [(0, 10), (48, 5)] * 2, 0.0),
]
# The same circuits in Qiskit, as ideal gates (RX/RY(theta) = exp(-i*theta/2 * X/Y)).
QISKIT_STEP = {(0, 10): ("rx", math.pi), (16, 10): ("ry", math.pi), (0, 5): ("rx", math.pi / 2), (48, 5): ("ry", -math.pi / 2)}


def run(emu: QubitEmulator, pulses, start_tick=0):
    """Send pulses back to back through the frame interface; return the response messages."""
    tick, replies = start_tick, []
    for n, (phase, cycles) in enumerate(pulses):
        req = encode_message(Pulse(n + 1, tick, 0, 0, phase, GAIN, cycles), seq=n)
        (frame,) = FrameParser().feed(req)
        (reply,) = FrameParser().feed(emu.handle_frame(frame))
        replies.append(decode_payload(reply))
        tick += cycles
    return replies


def qiskit_state(pulses) -> np.ndarray:
    qc = QuantumCircuit(1)
    for step in pulses:
        gate, angle = QISKIT_STEP[step]
        getattr(qc, gate)(angle, 0)
    return Statevector.from_instruction(qc).data


def fidelity(a, b) -> float:
    return float(abs(np.vdot(a, b)) ** 2)  # |<a|b>|^2, insensitive to global phase


# ------------------------------------------------------- pulse reconstruction


def test_lut_matches_spec_formula():
    assert LUT[0] == 0 and LUT[32] == 0
    assert LUT[16] == 32767  # +32768 clipped to the Q1.15 maximum
    assert LUT[48] == -32768
    assert LUT.min() >= -32768 and LUT.max() <= 32767


def test_x_pulse_is_pure_i_drive():
    i, q = pulse_samples(0, 0, GAIN, 10)
    assert (q == 0).all()
    assert (i == (GAIN * 32767) >> 15).all() and i[0] == 32766


def test_phase_index_16_is_pure_q_and_48_is_negative_q():
    i, q = pulse_samples(0, 16, GAIN, 4)
    assert (i == 0).all() and (q == 32766).all()
    i, q = pulse_samples(0, 48, GAIN, 4)
    assert (i == 0).all() and (q == -GAIN).all()


def test_frequency_word_advances_lut_address_each_sample():
    i, q = pulse_samples(freq_word=4, start_phase=60, amplitude=GAIN, duration=3)
    addr = [60, 0, 4]  # (60 + n*4) % 64
    assert list(q) == [(GAIN * int(LUT[a])) >> 15 for a in addr]


def test_negative_gain_on_the_wire_is_rejected_with_error_2():
    # Phase already covers every axis (phase 32 is -X), so gain must be non-negative.
    import struct

    payload = struct.pack("<IQBBBhH", 8, 0, 0, 0, 0, -GAIN, 10)
    emu = QubitEmulator(seed=0)
    (frame,) = FrameParser().feed(encode_frame(0x10, 2, payload))
    (reply,) = FrameParser().feed(emu.handle_frame(frame))
    assert decode_payload(reply) == Error(8, ErrorCode.INVALID_FIELD)
    assert emu.probability_one == 0.0


def test_opposite_phase_gives_the_reverse_rotation():
    # What negative gain would have done: phase index 32 (180 deg) drives -X, i.e. RX(-pi).
    emu = QubitEmulator(seed=1)
    emu.handle_message(Pulse(1, 0, 0, 0, 32, GAIN, 10))
    assert emu.probability_one == pytest.approx(1.0, abs=1e-3)
    reference = QuantumCircuit(1)
    reference.rx(-math.pi, 0)
    assert fidelity(emu.state, Statevector.from_instruction(reference).data) > 0.999


# --------------------------------------------------------------- state evolution


def test_closed_form_matches_scipy_expm_per_sample():
    rng = np.random.default_rng(0)
    i = rng.integers(-32768, 32768, 200)
    q = rng.integers(-32768, 32768, 200)
    ref = np.array([1, 0], dtype=complex)
    for ik, qk in zip(i, q):
        h = (ik / 32768) * SX + (qk / 32768) * SY
        ref = expm(-1j * HALF_STEP * h) @ ref
    out = evolve(np.array([1, 0], dtype=complex), i, q)
    assert np.allclose(out, ref, atol=1e-12)


def test_evolution_preserves_norm():
    rng = np.random.default_rng(1)
    i, q = rng.integers(-32768, 32768, 5000), rng.integers(-32768, 32768, 5000)
    out = evolve(np.array([1, 0], dtype=complex), i, q)
    assert np.linalg.norm(out) == pytest.approx(1.0, abs=1e-9)


def test_zero_samples_do_nothing():
    start = np.array([0.6, 0.8j])
    assert np.allclose(evolve(start, np.zeros(10, int), np.zeros(10, int)), start)


@pytest.mark.parametrize("samples", range(0, 21))
def test_rabi_oscillation_p1_is_sin_squared(samples):
    # The textbook first experiment: P(1) = sin^2(Omega*t/2), here Omega*t/2 = pi*samples/20.
    emu = QubitEmulator(seed=0)
    if samples:
        emu.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, samples))
    assert emu.probability_one == pytest.approx(math.sin(math.pi * samples / 20) ** 2, abs=1e-3)


def test_nonzero_frequency_word_does_not_map_to_a_gate():
    # K=16 advances the drive phase by 16/64 of a turn (90 deg) per sample: +X, +Y, -X, -Y, ...
    # Over whole 4-sample cycles the drive averages out, so the qubit barely moves, whereas the
    # same-length K=0 pulse is a strong rotation (P(1) = sin^2(pi*8/20) ~ 0.90).
    swept, steady = QubitEmulator(seed=0), QubitEmulator(seed=0)
    swept.handle_message(Pulse(1, 0, 0, 16, 0, GAIN, 8))
    steady.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, 8))
    assert swept.probability_one < 0.01
    assert steady.probability_one > 0.9


# -------------------------------------------------- acceptance table vs Qiskit


@pytest.mark.parametrize("name,pulses,expected", ACCEPTANCE, ids=[a[0] for a in ACCEPTANCE])
def test_statevector_matches_qiskit(name, pulses, expected):
    emu = QubitEmulator(seed=0)
    assert all(isinstance(r, Ack) for r in run(emu, pulses))
    assert fidelity(emu.state, qiskit_state(pulses)) >= 0.999
    assert emu.probability_one == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("name,pulses,expected", ACCEPTANCE, ids=[a[0] for a in ACCEPTANCE])
def test_shot_statistics_over_1000_trials(name, pulses, expected):
    emu = QubitEmulator(seed=123)
    shots, ones = 1000, 0
    for _ in range(shots):
        (frame,) = FrameParser().feed(encode_message(Reset(1), 0))
        emu.handle_frame(frame)
        run(emu, pulses)
        (rd,) = FrameParser().feed(encode_message(Readout(99, emu.time, 0, 8), 7))
        (reply,) = FrameParser().feed(emu.handle_frame(rd))
        ones += classify_iq(decode_payload(reply).samples)  # what the FPGA would decide
    assert abs(ones / shots - expected) <= 0.05


# ---------------------------------------------------------------------- readout


def test_readout_returns_iq_samples_not_the_bit():
    emu = QubitEmulator(seed=5)
    reply = emu.handle_message(Readout(3, 0, 0, 16))
    assert isinstance(reply, IQData) and reply.event_id == 3 and len(reply.samples) == 16
    assert all(-32768 <= v <= 32767 for pair in reply.samples for v in pair)
    assert emu.measurements == [0]  # the bit is only logged locally


def test_measurement_collapses_the_state():
    emu = QubitEmulator(seed=2)
    emu.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, 5))  # equal superposition
    first = emu.measure(1, tick=5)
    assert abs(emu.state[emu.measurements[0]]) == 1.0
    for _ in range(20):
        emu.measure(1, tick=5)
    assert emu.measurements == [emu.measurements[0]] * 21  # repeated readout agrees


def test_readout_classification_accuracy_at_default_noise():
    emu = QubitEmulator(seed=7)
    trials = 4000
    for n_samples, floor in [(1, 0.99), (8, 0.999)]:  # worst-case single sample, then typical
        correct = 0
        for k in range(trials):
            bit = k % 2
            emu.state = np.array([1 - bit, bit], dtype=complex)
            emu.time = 0
            correct += classify_iq(emu.measure(n_samples, tick=0)) == bit
        assert correct / trials >= floor


def test_readout_noise_statistics():
    emu = QubitEmulator(seed=11)
    emu.state = np.array([0, 1], dtype=complex)
    samples = np.array(emu.measure(64, 0) * 1) / 32768
    for _ in range(50):
        emu.state = np.array([0, 1], dtype=complex)
        samples = np.vstack([samples, np.array(emu.measure(64, 0)) / 32768])
    assert samples[:, 0].mean() == pytest.approx(0.4, abs=0.01)
    assert samples[:, 1].mean() == pytest.approx(0.1, abs=0.01)
    assert samples.std(axis=0) == pytest.approx([0.15, 0.15], abs=0.01)


def test_same_seed_gives_identical_results():
    def trace(seed):
        emu = QubitEmulator(seed=seed)
        emu.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, 5))
        return emu.handle_message(Readout(2, 5, 0, 8)).samples

    assert trace(42) == trace(42)
    assert trace(42) != trace(43)


# ------------------------------------------------- frames, errors, logical time


def test_spec_example_frame_end_to_end():
    spec_frame = bytes.fromhex("AA 55 10 01 13 00 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 FF 7F 0A 00 40 F5")
    emu = QubitEmulator(seed=0)
    (frame,) = FrameParser().feed(spec_frame)
    (reply,) = FrameParser().feed(emu.handle_frame(frame))
    assert reply.seq == 1 and decode_payload(reply) == Ack(1)  # request SEQ echoed
    assert emu.probability_one == pytest.approx(1.0, abs=1e-3)


def test_reset_restores_ground_state_and_time():
    emu = QubitEmulator(seed=0)
    emu.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, 10))
    assert emu.handle_message(Reset(2)) == Ack(2)
    assert emu.probability_one == 0.0 and emu.time == 0


def test_pulse_before_previous_pulse_end_is_error_3_and_leaves_state_alone():
    emu = QubitEmulator(seed=0)
    emu.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, 10))
    before = emu.state.copy()
    reply = emu.handle_message(Pulse(2, 9, 0, 0, 0, GAIN, 10))  # previous pulse ends at tick 10
    assert reply == Error(2, ErrorCode.INVALID_TIME)
    assert np.array_equal(emu.state, before)


def test_gaps_between_pulses_cause_no_evolution():
    emu = QubitEmulator(seed=0)
    emu.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, 5))
    p_before = emu.probability_one
    emu.handle_message(Pulse(2, 1000, 0, 0, 0, GAIN, 5))  # long idle gap, then another X/2
    assert p_before == pytest.approx(0.5, abs=1e-3)
    assert emu.probability_one == pytest.approx(1.0, abs=1e-3)  # X/2 + X/2 = X, gap ignored


def test_readout_before_pulse_end_is_error_3():
    emu = QubitEmulator(seed=0)
    emu.handle_message(Pulse(1, 0, 0, 0, 0, GAIN, 10))
    assert emu.handle_message(Readout(2, 5, 0, 4)) == Error(2, ErrorCode.INVALID_TIME)
    assert emu.measurements == []


@pytest.mark.parametrize(
    "payload_overrides",
    [dict(duration=0), dict(start_phase=64), dict(channel=1), dict(freq_word=32)],
    ids=["zero-duration", "invalid-phase", "bad-channel", "bad-freq-word"],
)
def test_invalid_pulse_on_the_wire_gives_error_2_and_no_state_change(payload_overrides):
    import struct

    f = dict(event_id=77, tick=0, channel=0, freq_word=0, start_phase=0, amplitude=GAIN, duration=10)
    f.update(payload_overrides)
    payload = struct.pack("<IQBBBhH", *f.values())
    emu = QubitEmulator(seed=0)
    (frame,) = FrameParser().feed(encode_frame(0x10, 5, payload))
    (reply,) = FrameParser().feed(emu.handle_frame(frame))
    assert reply.seq == 5
    assert decode_payload(reply) == Error(77, ErrorCode.INVALID_FIELD)
    assert emu.probability_one == 0.0 and emu.time == 0


def test_unknown_or_wrong_direction_message_is_error_2():
    emu = QubitEmulator(seed=0)
    for bad in (encode_frame(0x55, 3, b"\x01\x00\x00\x00"), encode_message(Ack(9), 3)):
        (frame,) = FrameParser().feed(bad)
        (reply,) = FrameParser().feed(emu.handle_frame(frame))
        assert decode_payload(reply).error_code == ErrorCode.INVALID_FIELD


def test_crc_failure_gets_error_1_frame_and_state_is_untouched():
    emu = QubitEmulator(seed=0)
    bad = bytearray(encode_message(Pulse(1, 0, 0, 0, 0, GAIN, 10), 4))
    bad[10] ^= 0xFF
    (err,) = FrameParser().feed(bytes(bad))
    (reply,) = FrameParser().feed(emu.error_frame(err))
    assert reply.seq == 4 and decode_payload(reply) == Error(0, ErrorCode.CRC_FAILURE)
    assert emu.probability_one == 0.0


def test_partial_frame_then_remainder_is_processed_once():
    emu = QubitEmulator(seed=0)
    parser = FrameParser()
    raw = encode_message(Pulse(1, 0, 0, 0, 0, GAIN, 10), 1)
    assert parser.feed(raw[:12]) == []  # half a frame: nothing processed, nothing changed
    assert emu.probability_one == 0.0
    (frame,) = parser.feed(raw[12:])
    assert isinstance(frame, Frame)
    emu.handle_frame(frame)
    assert emu.probability_one == pytest.approx(1.0, abs=1e-3)
