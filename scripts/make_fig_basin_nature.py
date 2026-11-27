#!/usr/bin/env python3
"""Figure 3 (basin interpolation) in Nature style for the journal version.

Two-panel quantitative grid:
  a) G1 (LoRA, 8B): PPL along the seed-to-seed interpolation for all three
     languages — flat to three decimals (no loss barrier)
  b) G3 (full FT, 1B, English): near-flat with the midpoint below both endpoints
Consistent palette, panel labels below, direct labels instead of a legend.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "runs" / "diagnostics"
OUT = ROOT / "paper_journal" / "figures"

sys.path.insert(0, "/home/ubuntu/.claude/skills/nature-figure/scripts")

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from audit_panel_alignment import require_matplotlib_panel_alignment

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

SIGNAL = "#2a7f8e"
TEAL_MID = "#5ea8b4"
TEAL_LIGHT = "#8fc3cc"
ACCENT = "#c1664a"
INDIGO = "#3f4d8c"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    d1 = json.loads((DIAG / "review2_experiments.json").read_text())["interpolation"]
    d2 = json.loads((DIAG / "p2_review_experiments.json").read_text())["g1_hi_sw_interpolation"]
    d3 = json.loads((DIAG / "ft_interp_and_raw.json").read_text())["interpolation_full_ft"]

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.4))

    # ---- panel a: G1, three languages ----
    ax = axes[0]
    series = [("en", d1["ppls"], SIGNAL, "o", 7.20),
              ("hi", d2["hi"]["ppls"], ACCENT, "s", 3.66),
              ("sw", d2["sw"]["ppls"], INDIGO, "D", 6.03)]
    for name, ppls, color, marker, anchor in series:
        ax.plot(ALPHAS, ppls, f"{marker}-", color=color, lw=2.0, ms=3.5,
                mec="white", mew=0.5, zorder=3)
        ax.text(1.02, ppls[-1] + 0.15, name.upper(), fontsize=6.5, color=color,
                va="center", ha="left", fontweight="bold")
    ax.set_xticks(ALPHAS)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=6.5)
    ax.tick_params(axis="x", direction="in")
    ax.tick_params(axis="y", labelsize=6.5, direction="in")
    ax.set_xlabel(r"$\alpha$", fontsize=7)
    ax.set_ylabel("PPL", fontsize=7)
    ax.set_ylim(3.0, 8.0)
    ax.set_xlim(0, 1.0)
    ax.grid(True, which="major", axis="y", color="#9e9e9e", lw=0.6, ls=":", zorder=0)
    ax.set_title("LoRA, Llama-3.1-8B", fontsize=7, pad=6)
    ax.text(-0.10, -0.30, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

    # ---- panel b: G3, English ----
    ax = axes[1]
    ax.plot(ALPHAS, d3["ppls"], "o-", color=SIGNAL, lw=2.0, ms=3.5, mec="white", mew=0.5, zorder=3)
    # midpoint dip annotation
    ax.annotate("midpoint below\nboth endpoints", xy=(0.5, d3["ppls"][2]),
                xytext=(0.30, d3["ppls"][2] + 0.045), fontsize=6.5, color="#333333",
                arrowprops=dict(arrowstyle="-", lw=0.7, color="#555555"))
    ax.set_xticks(ALPHAS)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=6.5)
    ax.tick_params(axis="x", direction="in")
    ax.tick_params(axis="y", labelsize=6.5, direction="in")
    ax.set_xlabel(r"$\alpha$", fontsize=7)
    ax.set_ylabel("PPL", fontsize=7)
    ax.set_ylim(9.80, 10.05)
    ax.set_xlim(0, 1.0)
    ax.set_yticks([9.80, 9.90, 10.00])
    ax.grid(True, which="major", axis="y", color="#9e9e9e", lw=0.6, ls=":", zorder=0)
    ax.set_title("Full FT, Llama-3.2-1B (en)", fontsize=7, pad=6)
    ax.text(-0.10, -0.30, "b", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.08, right=0.96, wspace=0.42)
    out_base = OUT / "fig2_basin"
    require_matplotlib_panel_alignment(
        fig, json_out=f"{out_base}.alignment.json",
        overlay_svg=f"{out_base}.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.tiff", dpi=600, bbox_inches="tight")
    print(f"[saved] {out_base}.pdf / .svg / .tiff / .alignment.json")


if __name__ == "__main__":
    main()
