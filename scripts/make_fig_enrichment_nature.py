#!/usr/bin/env python3
"""Enrichment figure (three generator-model combinations) in Nature style.

Three-panel quantitative grid: update-energy enrichment over language-dominant
neurons; 1.0 = random baseline. The argument is the NULL: every bar hugs the
baseline. Neutral grey bars, dashed baseline, no per-bar values; panel labels
below, model names as titles. Consistent palette with Figures 1-2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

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

GREY = "#a6a6a6"
SIGNAL = "#6A8FC0"
ACCENT = "#D98A55"
DASH = "#b0b0b0"
TEXT = "#262626"
TEXT2 = "#7a7a7a"
BAND = "#dedede"
MODULE_TINTS = {"gate_proj": "#6A8FC0", "up_proj": "#85A8D2", "down_proj": "#B0C7E3"}


def load_combos() -> list:
    combos = []
    d1 = json.loads((DIAG / "lape_8b_alignment.json").read_text())
    combos.append(("a", "LoRA, Llama-3.1-8B", d1["results"]))
    d2 = json.loads((DIAG / "lape_alignment.json").read_text())
    combos.append(("b", "LoRA, Llama-3.2-1B", d2["results"]))
    g3_file = DIAG / "g3_lape_alignment_full.json"
    if g3_file.exists():
        g3 = json.loads(g3_file.read_text())["results"]   # per-layer rows
    else:
        fg = json.loads((DIAG / "full_ft_decision_gate.json").read_text())
        g3 = {}
        for mod, langs in fg["lape_alignment_full_ft"].items():
            g3[mod] = [{"lang": l, "enrichment_matched": v["mean_enrichment"]}
                       for l, v in langs.items() if v["mean_enrichment"] is not None]
    combos.append(("c", "Full FT, Llama-3.2-1B", g3))
    return combos


def main() -> None:
    combos = load_combos()
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.4))

    for ax, (letter, title, results) in zip(axes, combos):
        groups, vals, errs, cols = [], [], [], []
        for mod in ["gate_proj", "up_proj", "down_proj"]:
            rows = results.get(mod, [])
            for lang in ["en", "hi", "sw"]:
                m = [r["enrichment_matched"] for r in rows if r.get("lang") == lang]
                if m:
                    groups.append(f"{mod.split('_')[0][:3]}-{lang}")
                    vals.append(np.mean(m))
                    errs.append(np.std(m))
                    cols.append(MODULE_TINTS[mod])
        ax.bar(range(len(groups)), vals, yerr=errs, capsize=2, color=cols,
               width=0.55, edgecolor="none", error_kw={"lw": 0.6, "ecolor": TEXT2})
        ax.axhline(1.0, ls="-", c="#3d3d3d", lw=0.8)
        ax.axhspan(0.99, 1.01, color=BAND, alpha=0.6, lw=0)  # permutation CI band
        if ax is axes[0]:
            ax.text(0.4, 1.05, "baseline\nCI", fontsize=6, color=TEXT2,
                    va="bottom", ha="left")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, fontsize=6.5, rotation=90, va="center", rotation_mode="anchor")
        ax.tick_params(axis="x", pad=16, length=0, direction="in")
        ax.tick_params(axis="y", labelsize=6.5, direction="in")
        ax.set_ylim(0.80, 1.15)
        ax.set_yticks([0.80, 0.87, 0.94, 1.01, 1.08, 1.15])
        ax.set_yticklabels(["0.80", "0.87", "0.94", "1.01", "1.08", "1.15"])
        imin, imax = int(np.argmin(vals)), int(np.argmax(vals))
        ax.text(imin, vals[imin] + errs[imin] + 0.04, f"{vals[imin]:.2f}",
                ha="center", va="bottom", fontsize=6.5, color=TEXT2)
        ax.text(imax, vals[imax] + errs[imax] + 0.04, f"{vals[imax]:.2f}",
                ha="center", va="bottom", fontsize=6.5, color=TEXT2)
        if ax is axes[0]:
            ax.set_ylabel("Energy enrichment", fontsize=7)
        ax.set_title(title, fontsize=7, pad=6)
        ax.text(-0.10, -0.30, letter, transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="top")

    fig.subplots_adjust(bottom=0.24, top=0.88, left=0.07, right=0.97, wspace=0.45)
    out_base = OUT / "fig1_enrichment"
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
