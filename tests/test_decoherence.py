"""T1/T2 decoherence: exact density-matrix checks, then the T1 and Ramsey experiments
recovering the configured values through the full protocol path."""

import math

import numpy as np
import pytest

from emulator.emulator import SAMPLE_PERIOD_S, QubitEmulator, decay_kraus
from emulator.experiments import ramsey_experiment, t1_experiment
from emulator.mock_fpga import LocalLink, MockFPGA
from emulator.protocol import Pulse

T1, T2 = 20e-6, 15e-6


def x_pulse(event, tick, samples=10, phase=0):
    return Pulse(event, tick, 0, 0, phase, 32767, samples)


# ------------------------------------------------------------- exact checks


@pytest.mark.parametrize("t", [1e-9, 20e-9, 5e-6, 1e-3])
@pytest.mark.parametrize("t1,t2", [(T1, T2), (T1, None), (None, T2), (T1, 2 * T1)])
def test_kraus_operators_preserve_probability(t, t1, t2):
    total = sum(k.conj().T @ k for k in decay_kraus(t, t1, t2))
    assert np.allclose(total, np.eye(2), atol=1e-12)


@pytest.mark.parametrize("gap_ticks", [0, 50, 500, 2000])
def test_population_relaxes_as_exp_minus_t_over_t1(gap_ticks):
    emu = QubitEmulator(t1=T1, t2=T2)
    emu.apply_pulse(x_pulse(1, 0))
    p_start = emu.probability_one
    emu.apply_pulse(Pulse(2, 10 + gap_ticks, 0, 0, 0, 0, 1))  # zero-gain marker pulse ends the gap
    t = gap_ticks * SAMPLE_PERIOD_S
    # The marker adds one 20 ns sample of decay; include it.
    assert emu.probability_one == pytest.approx(p_start * math.exp(-(t + SAMPLE_PERIOD_S) / T1), rel=1e-9)


@pytest.mark.parametrize("gap_ticks", [50, 500, 2000])
def test_coherence_decays_as_exp_minus_t_over_t2(gap_ticks):
    emu = QubitEmulator(t1=T1, t2=T2)
    emu.apply_pulse(x_pulse(1, 0, samples=5))  # X/2: maximal coherence
    c_start = abs(emu.rho[0, 1])
    emu.apply_pulse(Pulse(2, 5 + gap_ticks, 0, 0, 0, 0, 1))
    t = (gap_ticks + 1) * SAMPLE_PERIOD_S
    assert abs(emu.rho[0, 1]) == pytest.approx(c_start * math.exp(-t / T2), rel=1e-9)


def test_t1_only_gives_t2_equal_two_t1():
    emu = QubitEmulator(t1=T1)
    emu.apply_pulse(x_pulse(1, 0, samples=5))
    c_start = abs(emu.rho[0, 1])
    emu.apply_pulse(Pulse(2, 1005, 0, 0, 0, 0, 1))
    assert abs(emu.rho[0, 1]) == pytest.approx(c_start * math.exp(-1001 * SAMPLE_PERIOD_S / (2 * T1)), rel=1e-9)


def test_pure_dephasing_leaves_populations_alone():
    emu = QubitEmulator(t2=T2)
    emu.apply_pulse(x_pulse(1, 0, samples=5))
    p = emu.probability_one
    emu.apply_pulse(Pulse(2, 2000, 0, 0, 0, 0, 1))
    assert emu.probability_one == pytest.approx(p, abs=1e-12)
    assert abs(emu.rho[0, 1]) < 0.5 * math.exp(-1900 * SAMPLE_PERIOD_S / T2)


def test_state_becomes_mixed_and_state_vector_is_refused():
    emu = QubitEmulator(t1=T1, t2=T2)
    emu.apply_pulse(x_pulse(1, 0, samples=5))
    emu.apply_pulse(Pulse(2, 1000, 0, 0, 0, 0, 1))
    assert emu.purity < 0.99
    with pytest.raises(ValueError, match="mixed"):
        _ = emu.state


def test_ideal_qubit_stays_pure_across_long_gaps():
    emu = QubitEmulator()
    emu.apply_pulse(x_pulse(1, 0, samples=5))
    emu.apply_pulse(x_pulse(2, 100_000, samples=5))
    assert emu.purity == pytest.approx(1.0, abs=1e-12)
    assert emu.probability_one == pytest.approx(1.0, abs=1e-3)


def test_long_drive_with_decoherence_damps_rabi_toward_half():
    emu = QubitEmulator(t1=1e-6, t2=1e-6)
    emu.apply_pulse(Pulse(1, 0, 0, 0, 0, 32767, 2000))  # 40 us of continuous drive, 40 x T1
    assert emu.probability_one == pytest.approx(0.5, abs=0.02)


def test_trace_stays_one_and_rho_hermitian_under_drive_and_decay():
    emu = QubitEmulator(seed=1, t1=T1, t2=T2)
    tick = 0
    for n, (phase, samples, gap) in enumerate([(0, 7, 30), (16, 13, 0), (40, 3, 400), (5, 9, 10)]):
        tick += gap
        emu.apply_pulse(Pulse(n, tick, 0, 3, phase, 20000, samples))
        tick += samples
        assert np.real(np.trace(emu.rho)) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(emu.rho, emu.rho.conj().T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(emu.rho) > -1e-12)


@pytest.mark.parametrize("t1,t2", [(10e-6, 25e-6), (-1.0, None), (None, 0.0)])
def test_unphysical_coherence_times_are_rejected(t1, t2):
    with pytest.raises(ValueError):
        QubitEmulator(t1=t1, t2=t2)


def test_readout_after_a_gap_includes_the_decay():
    # X, then read out 2*T1 later: about e^-2 = 13.5% of shots should still be 1.
    emu = QubitEmulator(seed=3, t1=T1)
    shots, ones = 3000, 0
    for _ in range(shots):
        emu.reset()
        emu.apply_pulse(x_pulse(1, 0))
        emu.measure(1, tick=10 + 2000)
        ones += emu.measurements[-1]
    expected = math.exp(-2) * math.exp(-10 * SAMPLE_PERIOD_S / (2 * T1))  # ~e^-2; tiny decay during the pulse
    assert ones / shots == pytest.approx(expected, abs=4 * math.sqrt(expected * (1 - expected) / shots))


def test_cached_pulse_channel_equals_step_by_step_evolution():
    # The cached superoperator must give the same rho as applying rotation + decay sample by sample.
    from emulator.emulator import pulse_samples, sample_unitaries

    emu = QubitEmulator(t1=T1, t2=T2)
    emu.apply_pulse(Pulse(1, 0, 0, 5, 12, 25000, 37))
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    i, q = pulse_samples(5, 12, 25000, 37)
    kraus = decay_kraus(SAMPLE_PERIOD_S, T1, T2)
    for u in sample_unitaries(i, q):
        rho = u @ rho @ u.conj().T
        rho = sum(k @ rho @ k.conj().T for k in kraus)
    assert np.allclose(emu.rho, rho, atol=1e-13)


# ------------------------------------------------------ experiments recover T1/T2


def test_t1_experiment_recovers_configured_t1():
    fpga = MockFPGA(LocalLink(QubitEmulator(seed=21, t1=T1, t2=T2)))
    result = t1_experiment(fpga, range(0, 4001, 250), shots=300)
    fitted, err = result.fit_params["t1"], result.fit_errors["t1"]
    assert abs(fitted - T1) <= max(3 * err, 0.1 * T1)


def test_ramsey_experiment_recovers_configured_t2_and_detuning():
    fpga = MockFPGA(LocalLink(QubitEmulator(seed=22, t1=T1, t2=T2)))
    result = ramsey_experiment(fpga, range(0, 2001, 40), shots=200, detuning_hz=400e3)
    assert abs(result.fit_params["t2"] - T2) <= max(3 * result.fit_errors["t2"], 0.15 * T2)
    assert result.fit_params["freq"] == pytest.approx(400e3, rel=0.02)
