"""Two-qubit extension: coupler CZ, CNOT, Bell state (vs Qiskit), and V1 behaviour unchanged."""

import math
import struct

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from emulator.emulator import SAMPLE_PERIOD_S, QubitEmulator, decay_kraus
from emulator.experiments import BELL_OUTCOMES, bell_experiment, bell_fidelity, bell_prepare, cnot, cz, gate
from emulator.mock_fpga import ControllerError, LocalLink, MockFPGA
from emulator.protocol import (
    CHANNEL_COUPLER,
    Error,
    ErrorCode,
    FrameParser,
    Pulse,
    decode_payload,
    encode_frame,
)

T1, T2 = 20e-6, 15e-6


def two_qubit(seed=0, **kwargs):
    emu = QubitEmulator(seed=seed, n_qubits=2, **kwargs)
    return emu, MockFPGA(LocalLink(emu))


def fidelity(a, b) -> float:
    return float(abs(np.vdot(a, b)) ** 2)


def qiskit_state(build) -> np.ndarray:
    qc = QuantumCircuit(2)
    build(qc)
    return Statevector.from_instruction(qc).data


# ----------------------------------------------------------------- gates


def test_coupler_pulse_is_a_cz_gate():
    # Basis states keep their populations (CZ only changes phases)...
    for basis in range(4):
        emu, fpga = two_qubit()
        psi = np.zeros(4, dtype=complex)
        psi[basis] = 1
        emu.state = psi
        cz(fpga)
        assert emu.rho[basis, basis] == pytest.approx(1.0, abs=1e-9)
    # ...and on an equal superposition only |11> flips sign, relative to the others.
    emu, fpga = two_qubit()
    emu.state = np.ones(4) / 2
    cz(fpga)
    assert fidelity(emu.state, np.array([1, 1, 1, -1]) / 2) > 0.999999


@pytest.mark.parametrize("control,target", [(0, 1), (1, 0)])
@pytest.mark.parametrize("b0,b1", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_cnot_truth_table(control, target, b0, b1):
    emu, fpga = two_qubit()
    if b0:
        gate(fpga, "X", 0)
    if b1:
        gate(fpga, "X", 1)
    cnot(fpga, control, target)
    bits = [b0, b1]
    if bits[control]:
        bits[target] ^= 1
    assert emu.p1(0) == pytest.approx(bits[0], abs=1e-3)
    assert emu.p1(1) == pytest.approx(bits[1], abs=1e-3)


def test_bell_state_matches_qiskit():
    emu, fpga = two_qubit()
    bell_prepare(fpga)

    def build(qc):
        qc.h(0)
        qc.cx(0, 1)

    assert fidelity(emu.state, qiskit_state(build)) >= 0.999


@pytest.mark.parametrize(
    "ours,theirs",
    [
        (lambda f: (gate(f, "X", 1),), lambda qc: qc.x(1)),
        (lambda f: (gate(f, "H", 0), gate(f, "H", 1), cz(f)), lambda qc: (qc.h(0), qc.h(1), qc.cz(0, 1))),
        (lambda f: (gate(f, "X/2", 0), cnot(f, 0, 1), gate(f, "Y", 1)), lambda qc: (qc.rx(math.pi / 2, 0), qc.cx(0, 1), qc.ry(math.pi, 1))),
        (lambda f: (gate(f, "H", 1), cnot(f, 1, 0)), lambda qc: (qc.h(1), qc.cx(1, 0))),
    ],
    ids=["X on q1", "H H CZ", "X/2 CNOT Y", "Bell reversed"],
)
def test_two_qubit_circuits_match_qiskit(ours, theirs):
    emu, fpga = two_qubit()
    ours(fpga)
    assert fidelity(emu.state, qiskit_state(theirs)) >= 0.999


def test_drive_on_qubit_1_leaves_qubit_0_alone():
    emu, fpga = two_qubit()
    gate(fpga, "X", 1)
    assert emu.p1(1) == pytest.approx(1.0, abs=1e-3)
    assert emu.p1(0) == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------- Bell measurements


def test_measuring_one_half_of_a_bell_pair_fixes_the_other():
    for seed in range(10):
        emu, fpga = two_qubit(seed=seed)
        bell_prepare(fpga)
        b0 = fpga.readout(channel=0)
        assert emu.p1(1) == pytest.approx(b0, abs=1e-3)  # collapse of q0 decided q1


def test_bell_shot_statistics():
    _, fpga = two_qubit(seed=5)
    result = bell_experiment(fpga, shots=1000)
    p = result.probabilities
    assert set(result.counts) == set(BELL_OUTCOMES)
    assert result.correlation >= 0.99
    assert abs(p["00"] - 0.5) <= 0.05 and abs(p["11"] - 0.5) <= 0.05
    assert result.fidelity >= 0.999


# ------------------------------------------------------ V1 behaviour unchanged


@pytest.mark.parametrize("channel", [1, CHANNEL_COUPLER])
def test_single_qubit_emulator_rejects_extension_channels(channel):
    emu = QubitEmulator(seed=0)
    payload = struct.pack("<IQBBBhH", 4, 0, channel, 0, 0, 32767, 10)
    (frame,) = FrameParser().feed(encode_frame(0x10, 1, payload))
    (reply,) = FrameParser().feed(emu.handle_frame(frame))
    assert decode_payload(reply) == Error(4, ErrorCode.INVALID_FIELD)
    assert emu.probability_one == 0.0 and emu.time == 0


def test_readout_of_qubit_1_on_single_qubit_emulator_is_rejected():
    fpga = MockFPGA(LocalLink(QubitEmulator(seed=0)))
    with pytest.raises(ControllerError, match="INVALID_FIELD"):
        fpga.readout(channel=1)


def test_coupler_respects_logical_time():
    emu, _ = two_qubit()
    emu.apply_pulse(Pulse(1, 0, 0, 0, 0, 32767, 10))
    assert emu.handle_message(Pulse(2, 5, CHANNEL_COUPLER, 0, 0, 32767, 10)) == Error(2, ErrorCode.INVALID_TIME)


# ------------------------------------------------------- with decoherence


def test_both_qubits_relax_during_idle_time():
    emu, fpga = two_qubit(t1=T1, t2=T2)
    gate(fpga, "X", 0)
    gate(fpga, "X", 1)
    p0, p1 = emu.p1(0), emu.p1(1)
    fpga.wait(1000)
    fpga.pulse(0, 1, gain=0, channel=0)  # zero-gain marker pulse to end the gap
    decay = math.exp(-1001 * SAMPLE_PERIOD_S / T1)
    assert emu.p1(0) == pytest.approx(p0 * decay, rel=1e-9)
    assert emu.p1(1) == pytest.approx(p1 * decay, rel=1e-9)


def test_decoherence_lowers_bell_fidelity():
    ideal = bell_fidelity()
    noisy = bell_fidelity(t1=T1, t2=T2)
    very_noisy = bell_fidelity(t1=2e-6, t2=2e-6)
    assert ideal > 0.9999 > noisy > very_noisy > 0.5


def test_cached_coupler_channel_equals_step_by_step_evolution():
    emu, _ = two_qubit(t1=T1, t2=T2)
    emu.state = np.ones(4) / 2
    rho = emu.rho.copy()
    emu.apply_pulse(Pulse(1, 0, CHANNEL_COUPLER, 0, 0, 21000, 7))

    phi = 2 * math.pi * 2.5e6 * (21000 / 32768) * SAMPLE_PERIOD_S
    step = np.diag([1, 1, 1, np.exp(-1j * phi)])
    kraus = decay_kraus(SAMPLE_PERIOD_S, T1, T2)
    eye = np.eye(2)
    for _ in range(7):
        rho = step @ rho @ step.conj().T
        for qubit_ops in ([np.kron(eye, k) for k in kraus], [np.kron(k, eye) for k in kraus]):
            rho = sum(k @ rho @ k.conj().T for k in qubit_ops)
    assert np.allclose(emu.rho, rho, atol=1e-13)


def test_two_qubit_rho_stays_physical():
    emu, fpga = two_qubit(seed=2, t1=T1, t2=T2)
    bell_prepare(fpga)
    fpga.wait(300)
    gate(fpga, "Y/2", 1)
    assert np.real(np.trace(emu.rho)) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(emu.rho, emu.rho.conj().T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(emu.rho) > -1e-12)
