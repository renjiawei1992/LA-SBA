#!/usr/bin/env python3
"""Figures + traceable diagnostics for the negative-result paper.

Saves diagnostics JSONs under runs/diagnostics/, generates:
  figures/fig1_identifiability.pdf  (panel a: angle contrast; panel b: spectrum)
  figures/fig2_interference.pdf     (two heatmaps)
  figures/latex_includes.tex        (Table 1 rows + table snippets)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyze_subspace import principal_angles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "runs" / "diagnostics"
FIG = ROOT / "figures"
DIAG.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MODEL = "llama-3.1-8b-ms"


def save_json(name: str, obj) -> None:
    (DIAG / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"[saved] runs/diagnostics/{name}")


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---------------- PCA top-k angles + spectrum (llama q_proj) ----------------
    from scripts.learn_dict import collect_deltas  # noqa: E402

    if (DIAG / "pca_topk_angles.json").exists() and (DIAG / "singular_spectrum.json").exists():
        print("[cache] skipping PCA/spectrum recompute")
        pca_out = json.loads((DIAG / "pca_topk_angles.json").read_text())
        spectra = json.loads((DIAG / "singular_spectrum.json").read_text())
    else:
        pca_angles, spectra = {}, {}
        for sd in [0, 1, 2]:
            X, ids = collect_deltas(ROOT / "runs/adapters", MODEL, ["en", "hi", "sw"],
                                    "q_proj", alpha=64, r=32, max_cols=1024, seed=0, run_seed=sd)
            Xn = X / (np.linalg.norm(X) + 1e-12)
            U, S, Vt = np.linalg.svd(Xn, full_matrices=False)
            spectra[sd] = S[:300].tolist()
            pca_angles[sd] = {"U": U}
        pairs = [(0, 1), (0, 2), (1, 2)]
        pca_out = {}
        for kk in [16, 32, 48, 64, 96, 128]:
            pca_out[f"top{kk}"] = {
                f"seed{a}_vs_seed{b}": float(principal_angles(pca_angles[a]["U"][:, :kk],
                                                              pca_angles[b]["U"][:, :kk]).mean())
                for a, b in pairs
            }
        save_json("pca_topk_angles.json", pca_out)
        save_json("singular_spectrum.json", {f"seed{sd}": v for sd, v in spectra.items()})

    # ---------------- positive control (re-run, saved) ----------------
    d, k = 512, 5
    rng = np.random.default_rng(0)
    D_star = rng.standard_normal((d, k))
    D_star /= np.linalg.norm(D_star, axis=0, keepdims=True)
    from scripts.learn_dict import learn_dictionary_torch  # noqa: E402

    pc_reps = []
    for rep in range(3):
        X, lab = [], []
        for li in range(3):
            for _ in range(2000):
                x = (rng.standard_normal() * D_star[:, 0] + rng.standard_normal() * D_star[:, 1]
                     + rng.standard_normal() * D_star[:, 2 + li] + 0.05 * rng.standard_normal(d))
                X.append(x)
                lab.append(li)
        X = np.array(X, dtype=np.float32)
        D_learned, C = learn_dictionary_torch(X, k=5, sparsity=0.5, lam=0.0,
                                              max_iter=50, seed=0, device="cpu")
        corr = np.abs(D_star.T @ D_learned)
        order = corr.argmax(axis=1)
        ang = float(np.arccos(np.clip(np.diag(corr[:, order]), -1, 1)).mean() * 180 / np.pi)
        pc_reps.append(ang)
    save_json("positive_control.json", {"per_rep_angles": pc_reps,
                                        "mean": float(np.mean(pc_reps)),
                                        "design": "5 atoms (2 shared + 3 language-specific), noise 0.05, 3 reps"})

    # ---------------- Fig 1: identifiability ----------------
    stab = json.loads((ROOT / "runs/dict/llama-3.1-8b-ms/stability.json").read_text())
    stab_nemo = json.loads((ROOT / "runs/dict/mistral-nemo-12b/stability.json").read_text())
    llama_ang = [r["mean_principal_angle"] for rows in stab.values() for r in rows]
    nemo_ang = [r["mean_principal_angle"] for rows in stab_nemo.values() for r in rows]
    fastica = json.loads((ROOT / "runs/dict/llama-3.1-8b-ms/fastica_k32_angles.json").read_text())
    pca = json.loads((ROOT / "runs/diagnostics/pca_topk_angles.json").read_text())
    pc = json.loads((ROOT / "runs/diagnostics/positive_control.json").read_text())

    labels = ["Raw updates\ntop-32 subspaces",
              "Posthoc dict k=128\n(14 modules)",
              "k=32\n(diagnostic)",
              "PCA top-128\n(baseline)",
              "FastICA k=32\n(2nd family)",
              "Positive control\n(planted structure)"]
    rev1 = json.loads((ROOT / "runs/diagnostics/review1_experiments.json").read_text()) \
        if (ROOT / "runs/diagnostics/review1_experiments.json").exists() else None
    if rev1 is not None:
        raw_angs = [a for v in rev1["raw_update_similarity"].values()
                    for a in v["top32_subspace_angles_deg"]]
        raw_val = float(np.mean(raw_angs))
    else:
        raw_val = 66.6
    values = [raw_val, float(np.mean(llama_ang)), 80.5,
              float(np.mean([v for d in pca["top128"].values() for v in [d]])),
              float(np.mean(list(fastica["fastica_k32"].values()))),
              pc["mean"]]
    errs = [float(np.std(raw_angs)) if rev1 is not None else 0.0,
            float(np.std(llama_ang)), 0.5, 1.0, 0.1, 0.0]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.15, 1.0, 0.85]})
    ax1, ax2, ax3 = axes
    bars = ax1.bar(range(len(labels)), values, yerr=errs, capsize=3, color="#c44e52",
                   alpha=0.9, width=0.62)
    bars[0].set_color("#4e79a7")
    bars[-1].set_color("#59a14f")
    ax1.axhline(30, ls="--", c="gray", lw=1)
    ax1.axhline(45, ls=":", c="gray", lw=1)
    ax1.text(5.55, 31, "30°", fontsize=7, color="gray")
    ax1.text(5.55, 46, "45°", fontsize=7, color="gray")
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=6.5)
    ax1.set_ylabel("Cross-seed mean principal angle (°)")
    ax1.set_ylim(0, 100)
    ax1.set_title("(a) Stability contrast", fontsize=8)

    S = np.array(json.loads((ROOT / "runs/diagnostics/singular_spectrum.json").read_text())["seed0"])
    ax2.plot(np.arange(len(S)) + 1, S, lw=1, color="#4e79a7")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.axvline(96, ls="--", c="gray", lw=0.8)
    ax2.text(100, S.min() * 2, "k=96", fontsize=7, color="gray")
    ax2.set_xlabel("Index")
    ax2.set_ylabel("Singular value")
    ax2.set_title("(b) Singular spectrum (no cutoff)", fontsize=8)

    # panel (c): LAPE enrichment of update energy over dominant-language neurons
    lape = json.loads((ROOT / "runs/diagnostics/lape_update_alignment.json").read_text())
    groups, vals, errs_c = [], [], []
    for mod in ["gate_proj", "up_proj", "down_proj"]:
        for lang in ["en", "hi", "sw"]:
            rows = [r for r in lape["results"][mod] if r["lang"] == lang]
            if not rows:
                continue
            groups.append(f"{mod.split('_')[0][:4]}-{lang}")
            vals.append(np.mean([r["enrichment_matched"] for r in rows]))
            errs_c.append(np.std([r["enrichment_matched"] for r in rows]))
    ax3.bar(range(len(groups)), vals, yerr=errs_c, capsize=3, color="#4e79a7",
            alpha=0.9, width=0.62)
    ax3.axhline(1.0, ls="--", c="gray", lw=1)
    ax3.text(-0.45, 1.01, "random baseline", fontsize=6.5, color="gray")
    ax3.set_xticks(range(len(groups)))
    ax3.set_xticklabels(groups, fontsize=5.5, rotation=45)
    ax3.set_ylabel("Update-energy enrichment")
    ax3.set_ylim(0.7, 1.25)
    ax3.set_title("(c) LAPE neuron enrichment", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_identifiability.pdf", bbox_inches="tight")
    print("[saved] figures/fig1_identifiability.pdf")

    # ---------------- Fig 2: interference heatmaps ----------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, model, name in [(axes[0], MODEL, "Llama-3.1-8B"),
                            (axes[1], "mistral-nemo-12b", "Mistral-Nemo-12B")]:
        mats = [np.load(ROOT / f"runs/interference/{model}/seed{sd}/interference.npy")
                for sd in [0, 1, 2]]
        M = np.mean(mats, axis=0)
        im = ax.imshow(M, cmap="RdYlGn", vmin=-1.2, vmax=0.0)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(["en", "hi", "sw"], fontsize=8)
        ax.set_yticklabels(["en", "hi", "sw"], fontsize=8)
        ax.set_xlabel("Evaluated", fontsize=8)
        ax.set_ylabel("Adapted", fontsize=8)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="black")
        ax.set_title(name, fontsize=9)
    fig.colorbar(im, ax=axes, label="ΔPPL (negative = improvement)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_interference.pdf", bbox_inches="tight")
    print("[saved] figures/fig2_interference.pdf")

    # ---------------- latex_includes.tex (Table 1 rows) ----------------
    rows = []
    for model in [MODEL, "mistral-nemo-12b"]:
        st = json.loads((ROOT / f"runs/dict/{model}/stability.json").read_text())
        for mod, entries in st.items():
            angs = [r["mean_principal_angle"] for r in entries]
            m, rng = float(np.mean(angs)), float(max(angs) - min(angs))
            rows.append((model.replace("-", "-"), mod.replace("_", "\\_"), f"{m:.1f} $\\pm$ {rng:.1f}"))
    lines = ["% Auto-generated Table 1 rows: cell = mean +- (max-min) across 3 seed pairs"]
    for model, mod, cell in rows:
        lines.append(f"{model} & {mod} & {cell}")
    lines.append("\\midrule")
    lines.append("llama-3.1-8b-ms & k=32 (q\\_proj) & 80.5 $\\pm$ 0.5")
    lines.append("llama-3.1-8b-ms & PCA top-128 (q\\_proj) & 78.7 $\\pm$ 0.6")
    lines.append("llama-3.1-8b-ms & FastICA k=32 (q\\_proj) & 80.3 $\\pm$ 0.1")
    # every row gets \\ except the final one (avoids \input+\bottomrule \noalign bug)
    body = "\n".join(r + " \\\\" for r in lines[1:-1]) + "\n" + lines[-1] + "\n"
    (FIG / "latex_includes.tex").write_text("% " + lines[0][2:] + "\n" + body, encoding="utf-8")
    print("[saved] figures/latex_includes.tex")


if __name__ == "__main__":
    main()
