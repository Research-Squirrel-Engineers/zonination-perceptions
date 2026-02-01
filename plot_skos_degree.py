#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Degree of Connection plot for perception phrases
- discrete median points (rank-sorted)
- SKOS perception classes encoded via marker shapes
- logistic approximation curve
- boxplot-like clean matplotlib style

Inputs:
- probly.csv (required)
- skos_perceptions_stats.csv (optional, else medians computed from probly.csv)

Output:
- skos_perceptions_degree_plot_boxstyle.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


# ============================================================
# SKOS perception thresholds
# ============================================================

EXACT_MIN = 0.9382
CLOSE_MIN = 0.4948

DEFAULT_LOGISTIC_K = 0.348
DEFAULT_LOGISTIC_R0 = 9.73


# ============================================================
# Helper functions
# ============================================================


def logistic(r: float, k: float, r0: float) -> float:
    return 1.0 / (1.0 + math.exp(-k * (r - r0)))


def classify_parent(median_unit: float) -> str:
    if median_unit >= EXACT_MIN:
        return "exactMatch"
    if median_unit >= CLOSE_MIN:
        return "closeMatch"
    return "relatedMatch"


def load_stats_if_present(stats_path: Path) -> pd.DataFrame | None:
    if not stats_path.exists():
        return None

    df = pd.read_csv(stats_path)
    cols = {c.lower(): c for c in df.columns}

    phrase_col = cols.get("phrase")
    median_col = cols.get("median", cols.get("median_unit"))

    if phrase_col is None or median_col is None:
        return None

    med = pd.to_numeric(df[median_col], errors="coerce")
    if med.max(skipna=True) > 1.0:
        med = med / 100.0

    out = pd.DataFrame(
        {"Phrase": df[phrase_col].astype(str), "Median": med.astype(float)}
    )

    parent_col = cols.get("skos_parent")
    if parent_col:
        out["SKOS_parent"] = (
            df[parent_col].astype(str).str.replace(r".*[/#]", "", regex=True)
        )
    else:
        out["SKOS_parent"] = out["Median"].apply(classify_parent)

    return out.dropna(subset=["Median"])


def compute_medians_from_probly(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    med = df.median(axis=0, skipna=True)
    if med.max(skipna=True) > 1.0:
        med = med / 100.0

    out = pd.DataFrame(
        {"Phrase": med.index.astype(str), "Median": med.values.astype(float)}
    )

    out["SKOS_parent"] = out["Median"].apply(classify_parent)
    return out.dropna(subset=["Median"])


# ============================================================
# Plot
# ============================================================


def plot_degree(stats: pd.DataFrame, out_path: Path, k: float, r0: float) -> None:
    # Sort by median
    stats = stats.sort_values("Median", ascending=True).reset_index(drop=True)
    stats["rank"] = np.arange(1, len(stats) + 1)

    # Colour mapping (phrase gradient)
    cmap = mpl.cm.get_cmap("hsv")
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    stats["color"] = stats["Median"].apply(lambda m: cmap(norm(m)))

    marker_map = {
        "relatedMatch": "o",
        "closeMatch": "s",
        "exactMatch": "^",
    }

    fig, ax = plt.subplots(figsize=(15, 6))

    # Logistic curve
    xs = np.linspace(1, len(stats), 400)
    ys = [logistic(x, k, r0) for x in xs]
    ax.plot(xs, ys, linewidth=2.6, zorder=2)

    # Discrete points
    for _, row in stats.iterrows():
        ax.scatter(
            row["rank"],
            row["Median"],
            s=95,
            marker=marker_map.get(row["SKOS_parent"], "o"),
            color=row["color"],
            edgecolor="black",
            linewidth=1.1,
            alpha=0.95,
            zorder=3,
        )

    # Threshold reference lines
    # ax.axhline(CLOSE_MIN, linewidth=1.2, alpha=0.35)
    # ax.axhline(EXACT_MIN, linewidth=1.2, alpha=0.35)
    ax.axhline(CLOSE_MIN, linewidth=1.2, alpha=0.35)
    ax.axhline(EXACT_MIN, linewidth=1.2, alpha=0.35)

    # Labels inside the plot, slightly below the lines
    x_label_pos = len(stats) * 0.72  # ≈ right third, but inside

    ax.text(
        x_label_pos,
        CLOSE_MIN - 0.025,
        "threshold skos:closeMatch",
        fontsize=9,
        color="steelblue",
        ha="left",
        va="top",
    )

    ax.text(
        x_label_pos,
        EXACT_MIN - 0.025,
        "threshold skos:exactMatch",
        fontsize=9,
        color="steelblue",
        ha="left",
        va="top",
    )

    # Axis styling
    ax.set_title(
        "Degree of Connection for Perceptions Phrases (17 medians + logistic curve)",
        fontsize=16,
        pad=14,
    )

    ax.set_ylabel("Degree of Connection (median / 100)", fontsize=12)

    # ax.set_xlim(1, len(stats))
    ax.set_xlim(0.5, len(stats) + 0.5)
    ax.set_ylim(0.0, 1.05)

    # Phrase labels on x-axis
    ax.set_xticks(stats["rank"])
    ax.set_xticklabels(stats["Phrase"], rotation=35, ha="right", fontsize=9)

    ax.tick_params(axis="y", labelsize=10)

    ax.grid(True, which="major", axis="both", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)

    # Legend (SKOS parent)
    from matplotlib.lines import Line2D

    legend_items = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=8,
            label="skos:relatedMatch",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=8,
            label="skos:closeMatch",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=8,
            label="skos:exactMatch",
        ),
    ]

    ax.legend(handles=legend_items, frameon=False, fontsize=10, loc="lower right")

    fig.subplots_adjust(bottom=0.30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


# ============================================================
# Main
# ============================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="probly.csv")
    ap.add_argument("--stats", default="skos_perceptions_stats.csv")
    ap.add_argument("--out", default="skos_perceptions_degree_plot_boxstyle.png")
    ap.add_argument("--k", type=float, default=DEFAULT_LOGISTIC_K)
    ap.add_argument("--r0", type=float, default=DEFAULT_LOGISTIC_R0)
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    stats = load_stats_if_present(Path(args.stats))
    if stats is None:
        stats = compute_medians_from_probly(csv_path)

    plot_degree(stats, Path(args.out), k=args.k, r0=args.r0)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
