#!/usr/bin/env python3
"""Compact, evidence-faithful theory diagnostics for the fused ICASSP paper."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "data" / "reviewer_priority" / "theory_diagnostics"
OUT = ROOT / "outputs" / "figures"


def read_numeric(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        key: np.asarray([float(row[key]) for row in rows], dtype=float)
        for key in rows[0]
        if key not in {"training_seed", "scenario_seed", "auv", "step"}
    }


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Nimbus Roman",
                "Liberation Serif",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "font.size": 8.6,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.62,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.012,
        }
    )


def main() -> None:
    apply_style()
    event = read_numeric(DATA / "event_records.csv")
    active = read_numeric(DATA / "nonarrival_records.csv")
    light_blue = "#A8D4EF"
    blue = "#2468A2"
    orange = "#D97706"

    # This is drawn at its final one-column width; no post-hoc font shrinking.
    fig, axes = plt.subplots(1, 2, figsize=(3.34, 1.36), layout="constrained")

    ax = axes[0]
    gap = event["target_gap_m"]
    new_error = event["new_error_m"]
    ax.scatter(
        gap,
        new_error,
        s=4.0,
        facecolor=light_blue,
        edgecolor=blue,
        linewidth=0.18,
        alpha=0.42,
        rasterized=True,
    )
    grid = np.linspace(0.0, 175.0, 200)
    ax.plot(grid, np.maximum(grid - 6.0, 0.0), color=orange, lw=1.0, ls="--")
    ax.text(0.96, 0.08, r"$(D-R_{\rm dc})_+$", color=orange,
            ha="right", va="bottom", transform=ax.transAxes)
    ax.set_xlim(0, 175)
    ax.set_ylim(0, 175)
    ax.set_xticks([0, 80, 160])
    ax.set_yticks([0, 80, 160])
    ax.set_xlabel(r"Target gap $D$ (m)", labelpad=1.0)
    ax.set_ylabel(r"Reset error $\|e^+\|$ (m)", labelpad=1.0)

    ax = axes[1]
    residual = np.sort(active["drift_residual"])
    ecdf = np.arange(1, len(residual) + 1) / len(residual)
    ax.plot(residual, ecdf, color=blue, lw=1.15)
    ax.fill_between(residual, 0, ecdf, color=light_blue, alpha=0.30)
    ax.axvline(0.0, color=orange, lw=0.95, ls="--")
    satisfied = float(np.mean(residual <= 0.0))
    ax.text(
        0.96,
        0.08,
        rf"{100*satisfied:.1f}% $\leq 0$",
        color=blue,
        ha="right",
        va="bottom",
        transform=ax.transAxes,
    )
    ax.set_xlim(np.quantile(residual, 0.005), np.quantile(residual, 0.995))
    ax.set_ylim(0, 1.01)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"Residual $L'-L+\eta c$", labelpad=1.0)
    ax.set_ylabel("Empirical CDF", labelpad=1.0)

    for letter, ax in zip("ab", axes):
        ax.text(-0.19, 1.02, f"({letter})", transform=ax.transAxes,
                fontweight="bold", fontsize=8.8, va="bottom")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color="#D0D0D0", ls="--", lw=0.40, alpha=0.72)
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", pad=1.2)

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        "pdf": {"dpi": 600},
        "svg": {"dpi": 600},
        "png": {"dpi": 600},
    }.items():
        fig.savefig(OUT / f"theory_diagnostics_compact.{suffix}", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
