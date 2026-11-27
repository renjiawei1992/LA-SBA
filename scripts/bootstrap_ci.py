#!/usr/bin/env python3
"""Bootstrap CIs for the journal version's statistical-rigor section.

1. Angle mean CI per generator group (cells = seed-pair x module)
2. Attribution gap CI (LoRA-1B vs Full-1B, same-module pairing)
3. Enrichment CI per module x language (layers as units)
4. Interference cell CI (3 seeds as units, bootstrap SE)
5. Interpolation flatness (barrier + midpoint-vs-endpoint)
6. LAPE dominance CI (layers as units)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.analyze_subspace import principal_angles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "runs" / "diagnostics"
B = 2000
rng = np.random.default_rng(0)


def boot_ci(x, stat=np.mean, b=B):
    if len(x) == 0:
        return None
    vals = np.array([stat(rng.choice(x, len(x), replace=True)) for _ in range(b)])
    return {"mean": float(np.mean(x)), "ci_lo": float(np.percentile(vals, 2.5)),
            "ci_hi": float(np.percentile(vals, 97.5)), "n_units": int(len(x))}


def load_pair_angles_from_dictdir(model: str):
    """Per-cell pair angles from D.npy per module/seed."""
    cells = []
    for mod in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
        Ds = []
        for sd in [0, 1, 2]:
            p = ROOT / f"runs/dict/{model}/{mod}/seed{sd}/D.npy"
            if p.exists():
                Ds.append(np.load(p))
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            if a < len(Ds) and b < len(Ds):
                cells.append(float(principal_angles(Ds[a], Ds[b]).mean()))
    return cells


def main() -> None:
    out = {}

    # ---- 1. angle mean CI per generator ----
    llama8 = []
    for model in ["llama-3.1-8b-ms", "mistral-nemo-12b"]:
        st = json.loads((ROOT / f"runs/dict/{model}/stability_3lang_backup.json").read_text())
        for mod, rows in st.items():
            for r in rows:
                llama8.append(r["mean_principal_angle"])
    lora1b = load_pair_angles_from_dictdir("llama-3.2-1b-ms")
    full1b = []
    fg = json.loads((DIAG / "full_ft_decision_gate.json").read_text())
    for mod, d in fg["h1_full_ft"].items():
        full1b.extend(d["pair_angles"])
    out["angle_ci"] = {
        "lora_8b": boot_ci(llama8), "lora_1b": boot_ci(lora1b), "full_1b": boot_ci(full1b)}
    print(f"1) angle CI: LoRA-8B {out['angle_ci']['lora_8b']}")
    print(f"            LoRA-1B {out['angle_ci']['lora_1b']}")
    print(f"            Full-1B {out['angle_ci']['full_1b']}")

    # ---- 2. attribution gap CI (same-module pairing) ----
    lora1b_by_mod = {}
    for mod in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
        Ds = [np.load(ROOT / f"runs/dict/llama-3.2-1b-ms/{mod}/seed{sd}/D.npy") for sd in [0, 1, 2]]
        angs = [float(principal_angles(Ds[a], Ds[b]).mean()) for a, b in [(0, 1), (0, 2), (1, 2)]]
        lora1b_by_mod[mod] = float(np.mean(angs))
    full1b_by_mod = {mod: d["mean_cross_seed_angle"] for mod, d in fg["h1_full_ft"].items()}
    common = sorted(set(lora1b_by_mod) & set(full1b_by_mod))
    gaps = np.array([lora1b_by_mod[m] - full1b_by_mod[m] for m in common])
    out["attribution_gap"] = {"per_module": {m: float(g) for m, g in zip(common, gaps)},
                              "bootstrap": boot_ci(gaps, b=B)}
    print(f"2) attribution gap (LoRA-1B - Full-1B): {out['attribution_gap']['bootstrap']}")

    # ---- 3. enrichment CI per module x language (layers as units) ----
    enrich_ci = {}
    for prefix, label in [("lape_8b", "lora_8b"), ("lape", "lora_1b")]:
        f = DIAG / f"{prefix}_alignment.json"
        if not f.exists():
            print(f"    [skip] {f} missing")
            continue
        d = json.loads(f.read_text())
        for mod, rows in d["results"].items():
            for lang in ["en", "hi", "sw"]:
                vals = [r["enrichment_matched"] for r in rows if r["lang"] == lang]
                if vals:
                    enrich_ci[f"{label}/{mod}/{lang}"] = boot_ci(vals, b=min(B, 2000))
    out["enrichment_ci"] = enrich_ci
    print(f"3) enrichment CI computed for {len(enrich_ci)} groups; e.g. "
          f"{enrich_ci.get('lora_8b/gate_proj/en', {})}")

    # ---- 4. interference cell CI (3 seeds) ----
    inter_ci = {}
    for model in ["llama-3.1-8b-ms", "mistral-nemo-12b"]:
        mats = []
        order = None
        for sd in [0, 1, 2]:
            p = ROOT / f"runs/interference/{model}/seed{sd}/interference.npy"
            if p.exists():
                mats.append(np.load(p))
                if order is None:
                    order = json.loads((ROOT / f"runs/interference/{model}/seed{sd}/languages.json").read_text())
        if not mats:
            continue
        M = np.stack(mats)
        for i, src in enumerate(order):
            for j, tgt in enumerate(order):
                inter_ci[f"{model}/{src}->{tgt}"] = boot_ci(M[:, i, j], b=min(B, 2000))
    out["interference_ci"] = inter_ci
    hi_en = [v for k, v in inter_ci.items() if k.endswith("/hi->en")]
    print(f"4) interference CI computed for {len(inter_ci)} cells; hi->en: {hi_en}")

    # ---- 5. interpolation flatness ----
    flat = {}
    for label, fname in [("lora_8b", "review2_experiments.json"), ("full_1b", "ft_interp_and_raw.json")]:
        f = DIAG / fname
        if not f.exists():
            continue
        d0 = json.loads(f.read_text())
        d = d0.get("interpolation") or d0.get("interpolation_full_ft")
        ppls = np.array(d["ppls"])
        barrier = float(ppls.max() - ppls.min())
        mid_vs_end = float(ppls[2] - min(ppls[0], ppls[-1]))
        flat[label] = {"ppls": d["ppls"], "alphas": d["alphas"],
                       "barrier": barrier, "mid_vs_endpoint_min": mid_vs_end}
        print(f"5) {label}: barrier {barrier:.3f}, mid-vs-endpoint {mid_vs_end:+.3f}")
    out["interpolation_flatness"] = flat

    # ---- 6. LAPE dominance CI (layers as units) ----
    dom_ci = {}
    for prefix, label in [("lape_8b", "8b"), ("lape", "1b")]:
        f = DIAG / f"{prefix}_profiles.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        frac5 = [x["frac_maxp_gt_0_5"] for x in d["dominance_stats"]]
        frac3 = [x["frac_spread_gt_0_3"] for x in d["dominance_stats"]]
        dom_ci[label] = {"frac_maxp_gt_0_5": boot_ci(frac5, b=min(B, 2000)),
                         "frac_spread_gt_0_3": boot_ci(frac3, b=min(B, 2000))}
    out["lape_dominance_ci"] = dom_ci
    print(f"6) dominance CI: {dom_ci}")

    (DIAG / "bootstrap_ci.json").write_text(json.dumps(out, indent=2))
    print("[saved] runs/diagnostics/bootstrap_ci.json")


if __name__ == "__main__":
    main()
