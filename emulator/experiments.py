"""Standard qubit-characterization experiments, run through the mock FPGA.

Each function returns plain numbers (no plotting), so tests can check them and
``experiments/plots.py`` can draw them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .emulator import QubitEmulator
from .mock_fpga import FULL_GAIN, LocalLink, MockFPGA
from .protocol import CHANNEL_COUPLER, Pulse

# ------------------------------------------------------------ gate library

# Single-qubit gates as (phase index, samples) pulses at full gain, K = 0 (spec section 07).
GATES = {
    "X": [(0, 10)],
    "Y": [(16, 10)],
    "X/2": [(0, 5)],
    "Y/2": [(16, 5)],
    "H": [(0, 10), (48, 5)],  # X then -Y/2 = Hadamard up to a global phase
}
CZ_SAMPLES = 10  # coupler at full gain: conditional phase pi on |11>


def gate(fpga: MockFPGA, name: str, qubit: int = 0) -> None:
    for phase, samples in GATES[name]:
        fpga.pulse(phase, samples, channel=qubit)


def cz(fpga: MockFPGA) -> None:
    fpga.pulse(0, CZ_SAMPLES, channel=CHANNEL_COUPLER)


def cnot(fpga: MockFPGA, control: int, target: int) -> None:
    """CNOT = H(target) . CZ . H(target): the CZ flips the sign of |11>, the Hadamards turn that into a bit flip."""
    gate(fpga, "H", target)
    cz(fpga)
    gate(fpga, "H", target)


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


# ------------------------------------------------------------- T1 and Ramsey

PI_SAMPLES = 10  # X at full gain
HALF_PI_SAMPLES = 5  # X/2 at full gain


@dataclass
class DecayResult:
    delays_s: np.ndarray  # idle time between preparation and readout / second pulse
    measured: np.ndarray
    error: np.ndarray
    shots: int
    fit_params: dict  # fitted parameters by name
    fit_errors: dict  # one-sigma uncertainties from the fit covariance
    phases: np.ndarray | None = None  # Ramsey only: LUT phase index used for the second pulse


def _fit(model, x, y, sigma, p0, names):
    from scipy.optimize import curve_fit

    # Shot-noise sigma is zero where p is exactly 0 or 1; floor it so the fit stays weighted.
    sigma = np.maximum(sigma, 0.01)
    popt, pcov = curve_fit(model, x, y, p0=p0, sigma=sigma, absolute_sigma=True, maxfev=20000)
    perr = np.sqrt(np.diag(pcov))
    return dict(zip(names, popt)), dict(zip(names, perr))


def t1_model(t, amplitude, t1, offset):
    return amplitude * np.exp(-t / t1) + offset


def t1_experiment(fpga: MockFPGA, delays_ticks, shots: int = 300, t1_guess: float = 20e-6) -> DecayResult:
    """X pulse, wait, read: P(1) = A*exp(-t/T1) + B."""
    delays_ticks = np.asarray(list(delays_ticks))
    measured = []
    for d in delays_ticks:
        ones = 0
        for _ in range(shots):
            fpga.reset()
            fpga.pulse(0, PI_SAMPLES)
            fpga.wait(int(d))
            ones += fpga.readout()
        measured.append(ones / shots)
    measured = np.array(measured)
    err = binomial_error(measured, shots)
    t = delays_ticks * 20e-9
    params, perr = _fit(t1_model, t, measured, err, p0=[1.0, t1_guess, 0.0], names=["amplitude", "t1", "offset"])
    return DecayResult(t, measured, err, shots, params, perr)


def bell_prepare(fpga: MockFPGA) -> None:
    """|00> -> (|00> + |11>)/sqrt(2): H on qubit 0, then CNOT(0 -> 1)."""
    gate(fpga, "H", 0)
    cnot(fpga, control=0, target=1)


BELL_OUTCOMES = ["00", "01", "10", "11"]  # written q0 q1


@dataclass
class BellResult:
    counts: dict  # outcome "q0q1" -> number of shots
    shots: int
    fidelity: float  # <Phi+|rho|Phi+> of the emulator's state just before readout

    @property
    def probabilities(self) -> dict:
        return {k: v / self.shots for k, v in self.counts.items()}

    @property
    def correlation(self) -> float:
        """Fraction of shots where both qubits agree (1.0 for a perfect Bell state)."""
        return (self.counts["00"] + self.counts["11"]) / self.shots


def bell_fidelity(**emulator_kwargs) -> float:
    """Overlap of the prepared state with the ideal Bell state (|00> + |11>)/sqrt(2)."""
    emu = QubitEmulator(n_qubits=2, **emulator_kwargs)
    bell_prepare(MockFPGA(LocalLink(emu)))
    rho = emu.rho
    return float(np.real(rho[0, 0] + rho[3, 3] + 2 * rho[0, 3]) / 2)


def bell_experiment(fpga: MockFPGA, shots: int = 1000, **emulator_kwargs) -> BellResult:
    """Prepare the Bell state each shot and read out both qubits (q0, then q1, same tick)."""
    counts = dict.fromkeys(BELL_OUTCOMES, 0)
    for _ in range(shots):
        fpga.reset()
        bell_prepare(fpga)
        b0 = fpga.readout(channel=0)
        b1 = fpga.readout(channel=1)
        counts[f"{b0}{b1}"] += 1
    return BellResult(counts, shots, bell_fidelity(**emulator_kwargs))


def ramsey_phase_index(delay_s: float, detuning_hz: float) -> int:
    """Virtual detuning: advance the second pulse's phase by 2*pi*f*t, quantized to the 64-entry LUT."""
    return int(round(64 * detuning_hz * delay_s)) % 64


def ramsey_model(t, amplitude, t2, freq, phase0, offset):
    return amplitude * np.exp(-t / t2) * np.cos(2 * np.pi * freq * t + phase0) + offset


def ramsey_experiment(
    fpga: MockFPGA, delays_ticks, shots: int = 300, detuning_hz: float = 400e3, t2_guess: float = 15e-6
) -> DecayResult:
    """X/2, wait, X/2 with phase advanced by 2*pi*f*t: P(1) = 1/2 + 1/2*exp(-t/T2)*cos(2*pi*f*t)."""
    delays_ticks = np.asarray(list(delays_ticks))
    t = delays_ticks * 20e-9
    phases = np.array([ramsey_phase_index(ti, detuning_hz) for ti in t])
    measured = []
    for d, phase in zip(delays_ticks, phases):
        ones = 0
        for _ in range(shots):
            fpga.reset()
            fpga.pulse(0, HALF_PI_SAMPLES)
            fpga.wait(int(d))
            fpga.pulse(int(phase), HALF_PI_SAMPLES)
            ones += fpga.readout()
        measured.append(ones / shots)
    measured = np.array(measured)
    err = binomial_error(measured, shots)
    params, perr = _fit(
        ramsey_model,
        t,
        measured,
        err,
        p0=[0.5, t2_guess, detuning_hz, 0.0, 0.5],
        names=["amplitude", "t2", "freq", "phase0", "offset"],
    )
    return DecayResult(t, measured, err, shots, params, perr, phases)
