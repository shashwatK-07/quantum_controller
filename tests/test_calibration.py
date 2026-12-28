"""Detuning sweep and readout calibration, through the full protocol path."""

import math

import numpy as np
import pytest

from emulator.emulator import QubitEmulator
from emulator.experiments import detuned_rabi_theory, detuning_sweep, readout_calibration
from emulator.mock_fpga import LocalLink, MockFPGA
from emulator.protocol import Pulse


def fpga(seed=11):
    return MockFPGA(LocalLink(QubitEmulator(seed=seed)))


def test_theory_reduces_to_resonant_rabi():
    n = np.arange(0, 41)
    assert detuned_rabi_theory(0, n) == pytest.approx(np.sin(np.pi * n / 20) ** 2, abs=1e-12)


@pytest.mark.parametrize("k", range(0, 13))
def test_emulator_follows_the_detuned_rabi_formula(k):
    # The FPGA holds the phase for each 20 ns sample, so a small deviation from the formula is expected.
    for n in range(1, 41):
        emu = QubitEmulator()
        emu.apply_pulse(Pulse(1, 0, 0, k, 0, 32767, n))
        assert emu.probability_one == pytest.approx(float(detuned_rabi_theory(k, n)), abs=0.03)


def test_measured_detuning_sweep_matches_theory():
    result = detuning_sweep(fpga(), [0, 3, 8], [0, 10], shots=1000)
    assert result.measured.shape == (2, 3)
    assert np.all(result.measured[0] == 0)
    assert result.measured[1] == pytest.approx(detuned_rabi_theory([0, 3, 8], 10), abs=0.06)


def test_calibration_recovers_the_readout_model():
    cal = readout_calibration(fpga(), shots=1000, samples=8)
    c0, c1 = cal.centers
    assert c0 == pytest.approx([-0.4, -0.1], abs=0.01) and c1 == pytest.approx([0.4, 0.1], abs=0.01)
    assert cal.sigma == pytest.approx(0.15 / math.sqrt(8), rel=0.05)
    assert math.atan2(cal.axis[1], cal.axis[0]) == pytest.approx(math.atan2(0.1, 0.4), abs=0.02)
    assert cal.threshold == pytest.approx(0, abs=0.01)
    assert cal.fidelity_v1 >= 0.99 and cal.fidelity_calibrated >= 0.99  # spec section 07


def test_single_sample_fidelity_matches_gaussian_overlap():
    box = fpga()
    cal = readout_calibration(box, shots=3000, samples=1)
    expected = 0.5 * (1 + math.erf(0.4 / 0.15 / math.sqrt(2)))
    assert cal.fidelity_v1 == pytest.approx(expected, abs=0.004)
    assert box.readout_samples == 8  # restored
