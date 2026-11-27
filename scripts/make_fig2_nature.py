#!/usr/bin/env python3
"""Figure 2 (interference matrices) in Nature style for the journal version.

Two-panel quantitative grid: seed-averaged Delta-PPL matrices for both models.
All cells are negative (improvement) -> sequential teal ramp, not a diverging
colormap. Diagonal cells carry a subtle edge to mark own-language gains.
Panel labels below the panels, consistent with Figure 1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_journal" / "figures"

sys.path.insert(0, "/home/ubuntu/.claude/skills/nature-figure/scripts")

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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

# sequential teal ramp consistent with Figure 1's signal colour
TEAL_RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#f7fafc", "#cfe2f1", "#7faeD8".replace("D", "d"), "#2f5e9e"])
EDGE = "#c1664a"          # accent (Figure 1): own-gain diagonal markers


def main() -> None:
    models = [("llama-3.1-8b-ms", "a", "Llama-3.1-8B"),
              ("mistral-nemo-12b", "b", "Mistral-Nemo-12B")]
    mats = []
    for model, _, _ in models:
        M = []
        order = None
        for sd in [0, 1, 2]:
            p = ROOT / f"runs/interference/{model}/seed{sd}/interference.npy"
            if p.exists():
                M.append(np.load(p))
                if order is None:
                    order = json.loads((ROOT / f"runs/interference/{model}/seed{sd}/languages.json").read_text())
        mats.append((np.mean(M, axis=0), order))

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.5))
    vmin, vmax = -1.2, 0.0
    for ax, (model, letter, name), (M, order) in zip(axes, models, mats):
        im = ax.imshow(M, cmap=TEAL_RAMP, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels([o.upper() for o in order], fontsize=6.5)
        ax.set_yticklabels([o.upper() for o in order], fontsize=6.5)
        ax.set_xlabel("Evaluated", fontsize=7)
        ax.set_ylabel("Adapted", fontsize=7)
        ax.tick_params(axis="both", labelsize=6.5, length=2)
        # diagonal emphasis: corner dot on own-language cells (clear of text)
        for i in range(3):
            ax.plot(i + 0.38, i - 0.38, 'o', ms=2.2, mfc='none', mec=EDGE, mew=0.9)
        # cell values with contrast-aware text colour
        for i in range(3):
            for j in range(3):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="#2b2b2b")
        ax.set_title(name, fontsize=7, pad=6)
        ax.text(-0.35, -0.28, letter, transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="top")
    # shared colorbar in a manually placed axes (outside both panels)
    cax = fig.add_axes([0.955, 0.22, 0.012, 0.50])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("ΔPPL (negative = improvement)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.6)

    fig.subplots_adjust(bottom=0.20, top=0.90, left=0.07, right=0.94, wspace=0.18)
    out_base = OUT / "fig2_interference"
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
