"""Presentation figures, generated through the full controller protocol (mock FPGA -> frames
-> emulator -> noisy I/Q -> FPGA-style classification).

    python experiments/plots.py rabi          # -> docs/figures/rabi_sweep.png
    python experiments/plots.py all

Static PNGs for slides, light mode. Colors follow the reference data-viz palette:
slot 1 (blue) for measured data, slot 2 (orange) for the emulator's exact value,
and a neutral dashed line for theory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from emulator.emulator import QubitEmulator  # noqa: E402
from emulator.experiments import RabiResult, pi_pulse_length, rabi_sweep  # noqa: E402
from emulator.mock_fpga import LocalLink, MockFPGA  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"

SERIES_1 = "#257de0"  # measured (blue)
SERIES_2 = "#f47230"  # emulator exact (orange)
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
REFERENCE = "#9c9c9c"


def _style(ax, title: str, subtitle: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=22, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2, va="bottom")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)


def _legend(ax, ncol: int = 3) -> None:
    """One row below the x-axis label, so it never covers data."""
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=ncol, frameon=False, fontsize=9, labelcolor=INK
    )


def plot_rabi(shots: int = 500, seed: int = 2026) -> Path:
    fpga = MockFPGA(LocalLink(QubitEmulator(seed=seed)))
    result = rabi_sweep(fpga, range(0, 41), shots=shots)
    pi_len = pi_pulse_length(result)

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    fine = np.linspace(0, 40, 400)
    ax.plot(fine * 20, RabiResult.theory(fine), "--", color=REFERENCE, linewidth=1.5, label="Theory  sin²(Ωt/2)")
    ax.errorbar(
        result.durations * 20,
        result.measured,
        yerr=result.error,
        fmt="o",
        color=SERIES_1,
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=1.5,
        elinewidth=1.5,
        capsize=3,
        label=f"Measured via FPGA protocol ({shots} shots, ±1σ)",
        zorder=3,
    )
    # Drawn on top of the measured disc, so agreement shows as an orange dot inside blue.
    ax.plot(result.durations * 20, result.exact, "o", color=SERIES_2, markersize=3.5, label="Emulator exact P(1)", zorder=4)
    ax.annotate(
        f"π pulse: {pi_len} samples = {pi_len * 20} ns",
        xy=(pi_len * 20, 1.0),
        xytext=(pi_len * 20 + 40, 1.08),
        fontsize=9.5,
        color=INK,
        arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8),
    )
    _style(
        ax,
        "Rabi oscillation",
        "P(1) vs pulse duration at full gain, resonant drive (K = 0, phase 0). 1 sample = 20 ns.",
        "Pulse duration (ns)",
        "P(1)",
    )
    ax.set_ylim(-0.05, 1.17)
    ax.set_xlim(-15, 815)
    _legend(ax)
    return _save(fig, "rabi_sweep.png")


def _measured(ax, x, result, shots_label: str) -> None:
    ax.errorbar(
        x,
        result.measured,
        yerr=result.error,
        fmt="o",
        color=SERIES_1,
        markersize=6,
        markeredgecolor="white",
        markeredgewidth=1.2,
        elinewidth=1.2,
        capsize=2,
        label=shots_label,
        zorder=3,
    )


def plot_decoherence(t1_us: float = 20.0, t2_us: float = 15.0, seed: int = 2026) -> Path:
    from emulator.experiments import ramsey_experiment, ramsey_model, t1_experiment, t1_model

    t1, t2 = t1_us * 1e-6, t2_us * 1e-6
    t1_res = t1_experiment(MockFPGA(LocalLink(QubitEmulator(seed=seed, t1=t1, t2=t2))), range(0, 5001, 125), shots=400)
    ram_res = ramsey_experiment(
        MockFPGA(LocalLink(QubitEmulator(seed=seed + 1, t1=t1, t2=t2))), range(0, 2501, 20), shots=200, detuning_hz=400e3
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.0), dpi=150)
    us = 1e6

    fine = np.linspace(0, t1_res.delays_s.max(), 400)
    _measured(left, t1_res.delays_s * us, t1_res, f"Measured ({t1_res.shots} shots, ±1σ)")
    left.plot(fine * us, t1_model(fine, **t1_res.fit_params), color=SERIES_2, linewidth=2, label="Fit  A·e^(−t/T1) + B")
    fit_t1, err_t1 = t1_res.fit_params["t1"] * us, t1_res.fit_errors["t1"] * us
    left.text(
        0.97, 0.93, f"T1 = {fit_t1:.1f} ± {err_t1:.1f} µs\n(configured {t1_us:g} µs)",
        transform=left.transAxes, ha="right", va="top", fontsize=10, color=INK,
    )  # fmt: skip
    _style(left, "T1 relaxation", "X pulse, wait t, read out", "Wait time t (µs)", "P(1)")
    left.set_ylim(-0.05, 1.08)
    _legend(left, ncol=2)

    fine = np.linspace(0, ram_res.delays_s.max(), 2000)
    _measured(right, ram_res.delays_s * us, ram_res, f"Measured ({ram_res.shots} shots, ±1σ)")
    right.plot(
        fine * us, ramsey_model(fine, **ram_res.fit_params), color=SERIES_2, linewidth=1.5, label="Fit  B + A·e^(−t/T2)·cos(2πft + φ)"
    )
    fit_t2, err_t2 = ram_res.fit_params["t2"] * us, ram_res.fit_errors["t2"] * us
    right.text(
        0.97, 0.93, f"T2 = {fit_t2:.1f} ± {err_t2:.1f} µs\n(configured {t2_us:g} µs)",
        transform=right.transAxes, ha="right", va="top", fontsize=10, color=INK,
    )  # fmt: skip
    _style(
        right,
        "Ramsey (T2)",
        "X/2, wait t, X/2 with phase advanced 2π·400 kHz·t (virtual detuning)",
        "Wait time t (µs)",
        "P(1)",
    )
    right.set_ylim(-0.05, 1.08)
    _legend(right, ncol=2)
    return _save(fig, "decoherence.png")


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


PLOTS = {"rabi": plot_rabi, "decoherence": plot_decoherence}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=[*PLOTS, "all"])
    args = ap.parse_args(argv)
    for name, fn in PLOTS.items():
        if args.which in (name, "all"):
            print(f"wrote {fn()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
