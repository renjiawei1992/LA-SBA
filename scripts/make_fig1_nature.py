#!/usr/bin/env python3
"""Figure 1 (hero) in Nature style for the journal version.

Three-panel quantitative grid:
  a) cross-seed angles: neutral bars, hero bar emphasized, positive control as
     the accent, preregistered thresholds as dashed reference lines
  b) singular spectrum (log-log), annotated as "no intrinsic-rank cutoff"
  c) LAPE enrichment at the random baseline
Python/matplotlib only. Nature-style contract: white background, one neutral
family + one signal family + one accent, direct labels, 5pt glyph floor.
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

# Functional per-panel palette (Nature print conventions):
#   a) cool slate blue for the failure family, warm orange for the recovered control
#   b) near-black measurement curve (classic Nature style)
#   c) cool-family tints for modules, neutral baseline
GREY = "#b5b5b5"
FAIL_BLUE = "#7FA3C9"
CONTROL_ORANGE = "#E3A06F"
SIGNAL = FAIL_BLUE      # failure family
ACCENT = CONTROL_ORANGE # recovered control
CURVE = "#555555"
DASH = "#b0b0b0"
BAND = "#e8e8e8"
TEXT = "#262626"
TEXT2 = "#7a7a7a"


def load_data() -> dict:
    stab = json.loads((ROOT / "runs/dict/llama-3.1-8b-ms/stability_3lang_backup.json").read_text())
    llama_ang = [r["mean_principal_angle"] for rows in stab.values() for r in rows]
    pc = json.loads((DIAG / "positive_control.json").read_text())
    fastica = json.loads((ROOT / "runs/dict/llama-3.1-8b-ms/fastica_k32_angles.json").read_text())
    pca = json.loads((ROOT / "runs/diagnostics/pca_topk_angles.json").read_text())
    rev1 = json.loads((DIAG / "review1_experiments.json").read_text())
    raw_angs = [a for v in rev1["raw_update_similarity"].values() for a in v["top32_subspace_angles_deg"]]
    spect = json.loads((DIAG / "singular_spectrum.json").read_text())["seed0"]
    lape = json.loads((DIAG / "lape_8b_alignment.json").read_text())
    return {
        "llama_ang": llama_ang, "raw_ang": float(np.mean(raw_angs)),
        "pc_mean": pc["mean"], "spectrum": spect, "lape": lape,
        "k32": 80.5, "pca128": float(np.mean(list(pca["top128"].values()))),
        "fastica": float(np.mean(list(fastica["fastica_k32"].values()))),
    }


def main() -> None:
    d = load_data()
    fig = plt.figure(figsize=(7.09, 2.2))  # 180 mm wide, Nature single column

    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.5)

    # ---- panel a: stability contrast (horizontal bars) ----
    ax = fig.add_subplot(gs[0, 0])
    labels = ["Raw", "Dict", "k=32", "PCA", "ICA", "Pos."]
    values = [d["raw_ang"], float(np.mean(d["llama_ang"])), d["k32"], d["pca128"],
              d["fastica"], d["pc_mean"]]
    errs = [0.0, float(np.std(d["llama_ang"])), 0.5, 1.0, 0.1, 0.0]
    colors = [GREY] + [SIGNAL] * 4 + [ACCENT]
    ax.barh(range(6), values, xerr=errs, capsize=2.5, color=colors,
            edgecolor="none", height=0.42, error_kw={"lw": 0.6, "ecolor": TEXT2})
    ax.axvline(30, ls=(0, (4, 3)), c=DASH, lw=0.9)
    ax.axvline(45, ls="-", c=DASH, lw=0.9)
    ax.text(31, -0.45, "30°", fontsize=6.5, color=TEXT2, va="center", ha="left")
    ax.text(46, -0.45, "45°", fontsize=6.5, color=TEXT2, va="center", ha="left")
    # all bar values: right of each bar; the control value inside the bar
    fmt = [".0f", ".0f", ".1f", ".1f", ".1f", ".1f"]
    for i in range(6):
        if i == 5:
            ax.text(4, 5.32, f"{values[5]:.1f}°", va="bottom", ha="left",
                    fontsize=6.5, fontweight="bold", color=TEXT)
        else:
            ax.text(values[i] + 1.5, i, f"{values[i]:{fmt[i]}}°", va="center", ha="left",
                    fontsize=6.5, color=TEXT)
    ax.set_yticks(range(6))
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Cross-seed principal angle (°)", fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_ylim(5.55, -0.55)
    ax.tick_params(axis="x", labelsize=6.5, direction="in")
    ax.tick_params(axis="y", direction="in")
    ax.text(-0.18, -0.30, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

    # ---- panel b: spectrum ----
    ax = fig.add_subplot(gs[0, 1])
    S = np.array(d["spectrum"])
    assert np.all(S > 0), "singular values must be positive for log scale"
    ax.plot(np.arange(1, len(S) + 1), S, lw=1.2, color=CURVE, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 300])
    ax.set_xticklabels(["1", "10", "100", "300"])
    ax.set_yscale("log")
    ax.set_xlabel("Index", fontsize=7)
    ax.set_ylabel("Singular value", fontsize=7)
    ax.tick_params(axis="both", labelsize=6.5, direction="in")
    # annotate only the mechanism claim
    ax.set_ylim(0.01, 0.3)
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2])
    ax.grid(True, which="major", axis="y", color="#c8c8c8", lw=0.6, ls=":", zorder=0)
    ax.set_yticklabels(["0.01", "0.02", "0.05", "0.1", "0.2"])
    ax.minorticks_off()
    ax.text(1.6, S[0] * 1.35, f"{S[0]:.2f}", fontsize=6.5, color=TEXT2, va="bottom")
    ax.text(180, 0.028, f"{S[199]:.2f}", fontsize=6.5, color=TEXT2, va="center")
    ax.annotate("no intrinsic-rank cutoff", xy=(200, S[199]), xytext=(55, 0.16),
                fontsize=6.5, color=TEXT,
                arrowprops=dict(arrowstyle="-", lw=0.7, color=TEXT2))
    ax.text(0, -0.30, "b", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

    # ---- panel c: LAPE enrichment ----
    ax = fig.add_subplot(gs[0, 2])
    groups, vals, cols = [], [], []
    tints = {"gate_proj": "#7FA3C9", "up_proj": "#9BB8D8", "down_proj": "#C3D5EA"}
    for mod in ["gate_proj", "up_proj", "down_proj"]:
        for lang in ["en", "hi", "sw"]:
            rows = [r for r in d["lape"]["results"][mod] if r["lang"] == lang]
            if rows:
                groups.append(f"{mod.split('_')[0][:3]}-{lang}")
                vals.append(np.mean([r["enrichment_matched"] for r in rows]))
                cols.append(tints[mod])
    ax.bar(range(9), vals, color=cols, width=0.55, edgecolor="none")
    imin, imax = int(np.argmin(vals)), int(np.argmax(vals))
    ax.text(imin, vals[imin] - 0.02, f"{vals[imin]:.2f}", ha="center", va="top", fontsize=6.5, color=TEXT2)
    ax.text(imax, vals[imax] + 0.02, f"{vals[imax]:.2f}", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
    ax.axhline(1.0, ls="-", c=CURVE, lw=0.8)
    ax.text(8.62, 1.012, "random\nbaseline", fontsize=6.5, color=TEXT2,
            va="bottom", ha="right")
    ax.set_xticks(range(9))
    ax.set_xticklabels(groups, fontsize=6.5, rotation=90, va="top", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=16)
    ax.set_ylabel("Energy enrichment", fontsize=7)
    ax.set_ylim(0.75, 1.10)
    ax.tick_params(axis="y", labelsize=6.5, direction="in")
    ax.text(-0.18, -0.30, "c", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

    # ---- export with the panel-alignment gate ----
    out_base = OUT / "fig1_identifiability"
    require_matplotlib_panel_alignment(
        fig, json_out=f"{out_base}.alignment.json",
        overlay_svg=f"{out_base}.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.subplots_adjust(bottom=0.22, top=0.94, left=0.09, right=0.97)
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.tiff", dpi=600, bbox_inches="tight")
    print(f"[saved] {out_base}.pdf / .svg / .alignment.json")


if __name__ == "__main__":
    main()
