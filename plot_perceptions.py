#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Perceptions of Probability – matplotlib replica (scatter + boxplots)

Input:  probly.csv (wide format: columns = phrases, rows = respondents, values 0..100)
Output: perceptions_probability.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


def read_and_melt(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Ensure numeric (coerce errors to NaN)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    long = df.melt(var_name="Phrase", value_name="Assigned Probability").dropna()
    # clamp to [0,100] just in case
    long["Assigned Probability"] = long["Assigned Probability"].clip(0, 100)
    return long


def plot(
    long: pd.DataFrame,
    out_path: Path,
    title: str = "Perceptions of Probability",
    seed: int = 7,
) -> None:
    # Order phrases by median probability (high at top)
    med = (
        long.groupby("Phrase")["Assigned Probability"]
        .median()
        .sort_values(ascending=False)
    )
    phrases = med.index.tolist()
    n = len(phrases)

    # Colour mapping by median (similar “rainbow” feel)
    cmap = mpl.cm.get_cmap("hsv")
    norm = mpl.colors.Normalize(vmin=0, vmax=100)
    phrase_color = {p: cmap(norm(med[p])) for p in phrases}

    # Prepare per-phrase arrays for boxplot
    data = [
        long.loc[long["Phrase"] == p, "Assigned Probability"].to_numpy()
        for p in phrases
    ]
    positions = np.arange(n)

    rng = np.random.default_rng(seed)

    fig_h = max(6.0, 0.45 * n)  # auto height
    fig, ax = plt.subplots(figsize=(11, fig_h))

    # Scatter points with slight y-jitter
    for i, p in enumerate(phrases):
        vals = data[i]
        y = positions[i] + rng.uniform(-0.22, 0.22, size=len(vals))
        ax.scatter(
            vals,
            y,
            s=55,
            alpha=0.28,
            linewidths=0.0,
            color=phrase_color[p],
            zorder=2,
        )

    # Boxplots (horizontal)
    bp = ax.boxplot(
        data,
        positions=positions,
        vert=False,
        widths=0.62,
        patch_artist=True,
        showfliers=True,
        whis=1.5,
        zorder=3,
    )

    # Style boxplot elements
    for i, (box, p) in enumerate(zip(bp["boxes"], phrases)):
        box.set_facecolor(phrase_color[p])
        box.set_alpha(0.55)
        box.set_edgecolor("black")
        box.set_linewidth(1.2)

    for whisker in bp["whiskers"]:
        whisker.set_color("black")
        whisker.set_linewidth(1.1)

    for cap in bp["caps"]:
        cap.set_color("black")
        cap.set_linewidth(1.1)

    for median_line in bp["medians"]:
        median_line.set_color("black")
        median_line.set_linewidth(2.0)

    for flier in bp["fliers"]:
        flier.set_marker("o")
        flier.set_markersize(4.5)
        flier.set_markerfacecolor("#333333")
        flier.set_markeredgecolor("#333333")
        flier.set_alpha(0.6)

    # Axes, ticks, grid
    ax.set_title(title, fontsize=22, pad=16)
    ax.set_xlabel("Assigned Probability", fontsize=16)
    ax.set_ylabel("Phrase", fontsize=16)

    ax.set_yticks(positions)
    ax.set_yticklabels(phrases, fontsize=13)

    ax.set_xlim(-2, 102)
    xticks = np.arange(0, 101, 10)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{t:d}%" for t in xticks], fontsize=12)

    ax.grid(True, which="major", axis="both", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)

    # Put high probabilities at top (like the R plot)
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv", default="probly.csv", help="CSV file (wide format) in current folder"
    )
    ap.add_argument(
        "--out", default="perceptions_probability.png", help="Output image filename"
    )
    ap.add_argument("--title", default="Perceptions of Probability", help="Plot title")
    ap.add_argument("--seed", type=int, default=7, help="Random seed for jitter")
    args = ap.parse_args()

    csv_path = Path(args.csv).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    long = read_and_melt(csv_path)
    out_path = Path(args.out).resolve()
    plot(long, out_path, title=args.title, seed=args.seed)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
