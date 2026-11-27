#!/usr/bin/env python3
"""Subspace metrics: principal angles, atom-support Jaccard, optional
correlation with the interference matrix.

SCAFFOLD: assumes runs/dict/<model>/<module>/{D.npy, codes.npz} produced by
scripts/learn_dict.py.

Usage:
    python analysis/analyze_subspace.py --config configs/p1.yaml --model llama-3.1-8b
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import yaml


def language_subspaces(D: np.ndarray, C: np.ndarray, lang_ids: np.ndarray):
    """Return {lang: basis matrix} using atoms used by that language."""
    out = {}
    for li in sorted(set(lang_ids.tolist())):
        rows = C[lang_ids == li]
        used = np.where(np.abs(rows).sum(axis=0) > 0)[0]
        if len(used) == 0:
            continue
        basis = D[:, used]
        # Orthonormalize for stable principal angles.
        q, _ = np.linalg.qr(basis)
        out[int(li)] = q
    return out


def principal_angles(A: np.ndarray, B: np.ndarray, degrees: bool = True):
    """Principal angles between column spaces of A and B."""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    ang = np.arccos(s)
    return np.degrees(ang) if degrees else ang


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    dict_root = root / cfg["paths"]["runs_dir"] / "dict" / args.model
    if not dict_root.exists():
        raise SystemExit(f"missing {dict_root}; run scripts/learn_dict.py first")

    results = {}
    for mdir in sorted(p for p in dict_root.iterdir() if p.is_dir()):
        D = np.load(mdir / "D.npy")
        z = np.load(mdir / "codes.npz")
        C, lang_ids = z["C"], z["lang_ids"]
        subs = language_subspaces(D, C, lang_ids)
        ids = sorted(subs)
        pairs = []
        for i, j in itertools.combinations(ids, 2):
            ang = principal_angles(subs[i], subs[j])
            # Atom support Jaccard (recompute from codes).
            def at(i_):
                rows = C[lang_ids == i_]
                return set(np.where(np.abs(rows).sum(axis=0) > 0)[0].tolist())
            pairs.append({
                "i": i, "j": j,
                "mean_principal_angle": float(np.mean(ang)),
                "max_principal_angle": float(np.max(ang)),
                "jaccard": jaccard(at(i), at(j)),
            })
        results[mdir.name] = pairs
        print(f"[{mdir.name}] {len(pairs)} pairs; "
              f"mean angle={np.mean([p['mean_principal_angle'] for p in pairs]):.2f}")

    out = dict_root / "subspace_metrics.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print("Next: test whether these overlaps predict the interference matrix "
          "(see docs/03_proposal.md, H3).")


if __name__ == "__main__":
    main()
