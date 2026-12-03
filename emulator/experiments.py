"""Standard qubit-characterization experiments, run through the mock FPGA.

Each function returns plain numbers (no plotting), so tests can check them and
``experiments/plots.py`` can draw them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .emulator import QubitEmulator
from .mock_fpga import FULL_GAIN, MockFPGA
from .protocol import Pulse


def binomial_error(p: np.ndarray, shots: int) -> np.ndarray:
    """Standard error of a probability estimated from ``shots`` yes/no trials."""
    return np.sqrt(p * (1 - p) / shots)


# ---------------------------------------------------------------- Rabi sweep


@dataclass
class RabiResult:
    durations: np.ndarray  # pulse length in samples (20 ns each)
    measured: np.ndarray  # fraction of shots the FPGA classified as 1
    error: np.ndarray  # binomial standard error of `measured`
    exact: np.ndarray  # emulator's exact P(1) before measurement (no shot noise)
    shots: int

    @staticmethod
    def theory(durations: np.ndarray, gain: int = FULL_GAIN) -> np.ndarray:
        """Ideal resonant Rabi: P(1) = sin^2(Omega*t/2) = sin^2(pi * samples/20 * gain/32768)."""
        return np.sin(np.pi * np.asarray(durations) / 20 * gain / 32768) ** 2


def rabi_sweep(fpga: MockFPGA, durations, shots: int = 500, phase: int = 0, gain: int = FULL_GAIN) -> RabiResult:
    durations = np.asarray(list(durations))
    measured = []
    for d in durations:
        ones = 0
        for _ in range(shots):
            fpga.reset()
            if d:
                fpga.pulse(phase, int(d), gain)
            ones += fpga.readout()
        measured.append(ones / shots)
    measured = np.array(measured)
    exact = np.array([exact_p1([(phase, int(d), gain)] if d else []) for d in durations])
    return RabiResult(durations, measured, binomial_error(measured, shots), exact, shots)


def exact_p1(pulses, **emulator_kwargs) -> float:
    """P(1) after a pulse list [(phase, samples, gain), ...], read directly from the emulator."""
    emu = QubitEmulator(**emulator_kwargs)
    tick = 0
    for n, (phase, samples, gain) in enumerate(pulses):
        emu.apply_pulse(Pulse(n, tick, 0, 0, phase, gain, samples))
        tick += samples
    return emu.probability_one


def pi_pulse_length(result: RabiResult) -> int:
    """Calibration step: the first duration where the measured P(1) peaks."""
    first_period = result.durations <= 20
    return int(result.durations[first_period][np.argmax(result.measured[first_period])])
