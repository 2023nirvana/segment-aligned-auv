#!/usr/bin/env python3
"""Camera-ready Phase-1 learning curves with unambiguous entry-baseline labels."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "learning"
OUT = ROOT / "outputs" / "figures"
SEEDS = (101, 202, 303, 404, 505)
METHODS = ("SA-LAC", "LAC-Pure", "SAC", "DDPG")
LABELS = {
    "SA-LAC": "SA-LAC",
    "LAC-Pure": "Entry-LAC",
    "SAC": "Entry-SAC",
    "DDPG": "Entry-DDPG",
}
COLORS = {
    "SA-LAC": "#2B67B1",
    "LAC-Pure": "#D9772D",
    "SAC": "#278A5B",
    "DDPG": "#666666",
}
STYLES = {"SA-LAC": "-", "LAC-Pure": "--", "SAC": "-.", "DDPG": ":"}
MARKERS = {"SA-LAC": "o", "LAC-Pure": "s", "SAC": "^", "DDPG": "D"}


def history(method: str, seed: int) -> list[dict]:
    key = method.lower().replace("-", "_")
    path = DATA / f"{key}_seed_{seed}.csv"
    with path.open(newline="") as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def smooth(values, window: int = 21) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    left = window // 2
    right = window - 1 - left
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(np.pad(values, (left, right), mode="edge"), kernel, mode="valid")


def main() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    specs = (
        ("uploads", "Uploads", "(a) Upload initiations $\\uparrow$"),
        ("mean_propulsion_power_w", "Power (W)", "(b) Propulsion power"),
        ("overflow_ratio", "Overflow ratio", "(c) Overflowed-node ratio $\\downarrow$"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.02, 1.52))
    x = np.arange(500)
    for ax, (key, ylabel, title) in zip(axes, specs):
        for method in METHODS:
            traces = []
            for seed in SEEDS:
                rows = history(method, seed)
                if key == "mean_propulsion_power_w":
                    values = [row["propulsion_energy_kj"] for row in rows]
                else:
                    values = [row[key] for row in rows]
                traces.append(smooth(values))
            traces = np.asarray(traces)
            mean = traces.mean(axis=0)
            ci95 = 2.776 * traces.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
            ax.fill_between(x, mean - ci95, mean + ci95, color=COLORS[method], alpha=0.075, lw=0)
            ax.plot(
                x,
                mean,
                color=COLORS[method],
                linestyle=STYLES[method],
                lw=1.05,
                marker=MARKERS[method],
                markevery=55,
                ms=2.8,
                mfc="white",
                mec=COLORS[method],
                mew=0.65,
                label=LABELS[method],
            )
        ax.set_xlim(0, 499)
        ax.set_xticks((0, 100, 200, 300, 400, 500))
        ax.set_xlabel("Episode", labelpad=0.5)
        ax.set_ylabel(ylabel, labelpad=1.5)
        ax.set_title(title, pad=1.5)
        ax.grid(True, color="#C8C8C8", linestyle="--", linewidth=0.42, alpha=0.78)
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", length=2.3, width=0.55, pad=1.3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
            spine.set_color("#333333")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        handlelength=2.0,
        handletextpad=0.35,
        columnspacing=1.15,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.064, right=0.995, bottom=0.235, top=0.72, wspace=0.29)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "learning_dynamics_entry_labels"
    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 500})):
        fig.savefig(stem.with_suffix(f".{suffix}"), bbox_inches="tight", pad_inches=0.012, **kwargs)
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
