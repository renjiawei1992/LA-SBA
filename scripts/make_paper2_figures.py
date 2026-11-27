#!/usr/bin/env python3
"""Figures for paper 2: enrichment panel + basin interpolation curves."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper2" / "figures"
FIG.mkdir(exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIAG = ROOT / "runs" / "diagnostics"


def main() -> None:
    # ---- Fig 1: enrichment across three generator-model combos ----
    combos = []
    for prefix, label in [("lape_8b", "G1 LoRA-8B"), ("lape", "G2 LoRA-1B")]:
        f = DIAG / f"{prefix}_alignment.json"
        if f.exists():
            d = json.loads(f.read_text())
            combos.append((label, d["results"]))
    fg = json.loads((DIAG / "full_ft_decision_gate.json").read_text())
    # G3 has mean-only per lang; build synthetic rows (mean, n_layers) for plotting
    g3 = {"gate_proj": [], "up_proj": [], "down_proj": []}
    for mod, langs in fg["lape_alignment_full_ft"].items():
        for lang, v in langs.items():
            if v["mean_enrichment"] is not None:
                g3[mod].append({"lang": lang, "enrichment_matched": v["mean_enrichment"]})
    combos.append(("G3 Full-1B", g3))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (label, results) in zip(axes, combos):
        groups, vals = [], []
        for mod in ["gate_proj", "up_proj", "down_proj"]:
            rows = results.get(mod, [])
            for lang in ["en", "hi", "sw"]:
                m = [r["enrichment_matched"] for r in rows if r.get("lang") == lang]
                if m:
                    groups.append(f"{mod.split('_')[0][:4]}-{lang}")
                    vals.append(np.mean(m))
        ax.bar(range(len(groups)), vals, color="#4e79a7", alpha=0.9, width=0.62)
        ax.axhline(1.0, ls="--", c="gray", lw=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, fontsize=5.5, rotation=45)
        ax.set_ylim(0.7, 1.25)
        ax.set_title(label, fontsize=8)
        ax.set_ylabel("Enrichment" if ax is axes[0] else "")
    fig.suptitle("Update-energy enrichment over language-dominant neurons (1.0 = random)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_enrichment.pdf", bbox_inches="tight")
    print("[saved] paper2/figures/fig1_enrichment.pdf")

    # ---- Fig 2: basin interpolation curves ----
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2))
    srcs = [("review2_experiments.json", "G1 LoRA-8B (en)"),
            ("ft_interp_and_raw.json", "G3 Full-1B (en)")]
    for ax, (fname, label) in zip(axes, srcs):
        f = DIAG / fname
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        d = data.get("interpolation") or data.get("interpolation_full_ft")
        ax.plot(d["alphas"], d["ppls"], "o-", color="#4e79a7", lw=1.5, ms=4)
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel("PPL")
        ax.set_title(label, fontsize=8)
        if label.startswith("G1"):
            ax.set_ylim(6.5, 8.0)
        else:
            ax.set_ylim(9.7, 10.1)
    fig.suptitle("Linear interpolation between two seeds' updates (no loss barrier)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_basin.pdf", bbox_inches="tight")
    print("[saved] paper2/figures/fig2_basin.pdf")


if __name__ == "__main__":
    main()
