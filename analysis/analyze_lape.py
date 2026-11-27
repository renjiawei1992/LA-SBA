#!/usr/bin/env python3
"""Does LAPE predict which dictionary atoms are language-specific? (H5)

SCAFFOLD: maps each atom to its dominant input neuron (max |D| over the
input dimension), then tests whether low LAPE entropy predicts that the atom
is used by exactly one language. This is a rough proxy; a production version
should map atoms to neurons per layer and control for atom norm/frequency.

Usage:
    python analysis/analyze_lape.py --config configs/p1.yaml --model llama-3.1-8b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC with higher score -> label 1. Labels: 1 = specific."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    lape_path = root / cfg["paths"]["runs_dir"] / "lape" / args.model / "lape.npz"
    if not lape_path.exists():
        raise SystemExit(f"missing {lape_path}; run scripts/compute_lape.py first")
    lape = np.load(lape_path)
    entropy = lape["entropy"]           # (n_layers, d_ff); low = specific

    dict_root = root / cfg["paths"]["runs_dir"] / "dict" / args.model
    results = {}
    for mdir in sorted(p for p in dict_root.iterdir() if p.is_dir()):
        D = np.load(mdir / "D.npy")
        z = np.load(mdir / "codes.npz")
        C, lang_ids = z["C"], z["lang_ids"]

        # Specific if used by exactly one language.
        usage = np.zeros(C.shape[1], dtype=int)
        for li in sorted(set(lang_ids.tolist())):
            rows = C[lang_ids == li]
            usage += (np.abs(rows).sum(axis=0) > 0).astype(int)
        specific = (usage == 1).astype(int)

        # Atom -> dominant neuron index (input dimension of D).
        neuron = np.argmax(np.abs(D), axis=0)
        # Flatten entropy to 1-D; this assumes entropy's d_ff matches D's d_in,
        # which only holds for square-ish projections. TODO: map per layer/module.
        ent_flat = entropy.reshape(-1)
        if neuron.max() >= ent_flat.size:
            print(f"[skip] {mdir.name}: atom index exceeds LAPE size; adapt mapping per layer")
            continue
        scores = -ent_flat[neuron]       # higher score = lower entropy = more specific
        auc = roc_auc(scores, specific)
        results[mdir.name] = {
            "n_atoms": int(D.shape[1]),
            "n_specific": int(specific.sum()),
            "auc_lape_predicts_specific": auc,
        }
        print(f"[{mdir.name}] AUC={auc:.3f} (n_specific={specific.sum()}/{D.shape[1]})")

    out = dict_root / "lape_alignment.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print("H5 threshold: AUC > 0.7. If not, drop the LAPE narrative (see docs/03_proposal.md).")


if __name__ == "__main__":
    main()
