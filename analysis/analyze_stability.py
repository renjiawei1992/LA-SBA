#!/usr/bin/env python3
"""Cross-seed stability of the shared/specific decomposition (H1).

SCAFFOLD: expects one directory per seed, e.g.
    runs/dict/<model>/<module>/seed0/{D.npy, codes.npz}
    runs/dict/<model>/<module>/seed1/...
If your learn_dict.py run is single-seed, extend it to write `seed<N>/`
subdirectories before using this script.

Usage:
    python analysis/analyze_stability.py --config configs/p1.yaml --model llama-3.1-8b
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import yaml

from analyze_subspace import principal_angles, jaccard


def atom_set(z, threshold: float = 0.0) -> set:
    C, lang_ids = z["C"], z["lang_ids"]
    used = np.where(np.abs(C).sum(axis=0) > threshold)[0]
    return set(used.tolist())


def shared_atom_set(z) -> set:
    C, lang_ids = z["C"], z["lang_ids"]
    usage = np.zeros(C.shape[1], dtype=int)
    for li in sorted(set(lang_ids.tolist())):
        rows = C[lang_ids == li]
        usage += (np.abs(rows).sum(axis=0) > 0).astype(int)
    return set(np.where(usage >= 2)[0].tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    dict_root = root / cfg["paths"]["runs_dir"] / "dict" / args.model

    results = {}
    for mdir in sorted(p for p in dict_root.iterdir() if p.is_dir()):
        seed_dirs = sorted([p for p in mdir.iterdir() if p.is_dir() and p.name.startswith("seed")])
        if len(seed_dirs) < 2:
            print(f"[skip] {mdir.name}: need >=2 seed dirs, found {len(seed_dirs)}")
            continue
        Ds = [np.load(sd / "D.npy") for sd in seed_dirs]
        zs = [np.load(sd / "codes.npz") for sd in seed_dirs]
        rows = []
        for (i, d1), (j, d2) in itertools.combinations(enumerate(Ds), 2):
            # Principal angles between full dictionaries.
            ang = principal_angles(d1, d2)
            rows.append({
                "seed_i": seed_dirs[i].name,
                "seed_j": seed_dirs[j].name,
                "mean_principal_angle": float(np.mean(ang)),
                "max_principal_angle": float(np.max(ang)),
                "all_atom_jaccard": jaccard(atom_set(zs[i]), atom_set(zs[j])),
                "shared_atom_jaccard": jaccard(shared_atom_set(zs[i]), shared_atom_set(zs[j])),
            })
        results[mdir.name] = rows
        print(f"[{mdir.name}] mean angle={np.mean([r['mean_principal_angle'] for r in rows]):.2f}, "
              f"shared Jaccard={np.mean([r['shared_atom_jaccard'] for r in rows]):.3f}")

    out = dict_root / "stability.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print("H1 threshold: mean angle < 30 deg and Jaccard > 0.6 across seeds.")


if __name__ == "__main__":
    main()
