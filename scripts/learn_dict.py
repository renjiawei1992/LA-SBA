#!/usr/bin/env python3
"""Learn a shared dictionary D and per-language sparse codes C^(l).

SCAFFOLD: for LLM-scale weights this needs a memory-efficient implementation
(streaming / column sampling / per-module sharding). The code below is a
reference implementation on sampled columns; replace `collect_deltas` and
`learn_dictionary` with your production version.

Input : LoRA adapters produced by scripts/train_update.py
Output: runs/dict/<model>/<module>/{D.npy, codes.npz, summary.json}

Usage:
    python scripts/learn_dict.py --config configs/p1.yaml --model llama-3.1-8b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

try:
    from safetensors.torch import load_file
except ImportError as e:  # pragma: no cover
    raise SystemExit("pip install safetensors") from e


def lora_delta(state: dict, prefix: str, alpha: int, r: int) -> np.ndarray:
    """Reconstruct ΔW = B @ A * (alpha / r) for one LoRA module."""
    a = state[f"{prefix}.lora_A.weight"].float().cpu().numpy()   # (r, d_in)
    b = state[f"{prefix}.lora_B.weight"].float().cpu().numpy()   # (d_out, r)
    return (b @ a) * (alpha / r)                                 # (d_out, d_in)


def collect_deltas(adapter_root: Path, model: str, languages: list[str], module: str,
                   alpha: int, r: int, max_cols: int, seed: int = 0, run_seed: int = 0):
    """Return (X, lang_ids): X is (n_cols, d_in), one sample per weight column.

    Adapters live in per-run-seed dirs: adapters/<model>/<lang>/seed<N>/.
    TODO: shard by layer for 7B+ models; the current path loads one module at a time.
    """
    rng = np.random.default_rng(seed)
    xs, ids = [], []
    for li, lang in enumerate(languages):
        sd_path = adapter_root / model / lang / f"seed{run_seed}" / "adapter_model.safetensors"
        if not sd_path.exists():
            print(f"[skip] {lang}/seed{run_seed}: {sd_path} not found")
            continue
        state = load_file(str(sd_path))
        prefixes = sorted({k.rsplit(".lora_A.weight", 1)[0] for k in state if k.endswith(f"{module}.lora_A.weight")})
        for p in prefixes:
            if f"{p}.lora_B.weight" not in state:
                continue
            delta = lora_delta(state, p, alpha, r)          # (d_out, d_in)
            cols = delta.T                                   # (d_in, d_out)
            if cols.shape[1] > max_cols:
                idx = rng.choice(cols.shape[1], size=max_cols, replace=False)
                cols = cols[:, idx]
            xs.append(cols.T.astype(np.float32))             # (n_cols, d_in)
            ids.extend([li] * cols.shape[1])
    if not xs:
        raise SystemExit("no deltas found; run scripts/train_update.py first")
    return np.concatenate(xs, axis=0), np.asarray(ids)


def learn_dictionary_torch(X: np.ndarray, k: int, sparsity: float, lam: float,
                           max_iter: int, seed: int, device: str = "cuda"):
    """GPU dictionary learning: hard-thresholding alternating minimization.

    Coding: keep top-(1-sparsity)*k atoms by |correlation| with D (one ISTA
    step). Dict update: least squares D = X^T C (C^T C + eps I)^-1, atoms
    renormalized; unused atoms re-seeded from random samples (K-SVD style).
    sklearn's per-sample OMP was ~100x too slow at 98k-sample scale.
    """
    import torch

    torch.manual_seed(seed)
    dev = device if torch.cuda.is_available() else "cpu"
    Xt = torch.from_numpy(X).to(dev, dtype=torch.float32)
    Xt = Xt / (Xt.norm() + 1e-12)
    n, d = Xt.shape
    keep = max(1, int(round((1.0 - sparsity) * k)))

    idx = torch.randperm(n, device=dev)[:k]
    D = Xt[idx].T.clone()
    D = D / (D.norm(dim=0, keepdim=True) + 1e-12)
    eye = torch.eye(k, device=dev)

    for it in range(max_iter):
        S = Xt @ D                                   # (n, k)
        top = torch.topk(S.abs(), keep, dim=1).indices
        C = torch.zeros_like(S)
        C.scatter_(1, top, S.gather(1, top))
        G = C.T @ C + 1e-6 * eye                     # (k, k)
        # D^T = (C^T C)^-1 (C^T X)  ->  solve(G, C^T X).T gives (d, k)
        D = torch.linalg.solve(G, C.T @ Xt).T        # (d, k)
        norms = D.norm(dim=0, keepdim=True) + 1e-12
        D = D / norms
        unused = (C.abs().sum(0) == 0)
        if unused.any():
            nu = int(unused.sum())
            reidx = torch.randperm(n, device=dev)[:nu]
            D[:, unused] = Xt[reidx].T
            D[:, unused] = D[:, unused] / (D[:, unused].norm(dim=0, keepdim=True) + 1e-12)
        if it % 50 == 0 or it == max_iter - 1:
            resid = (Xt - C @ D.T).norm().item() / Xt.norm().item()
            n_unused = int(unused.sum())
            print(f"    [torch dict] iter {it}: rel_resid={resid:.4f}, unused={n_unused}/{k}")

    return D.float().cpu().numpy(), C.float().cpu().numpy()


def learn_dictionary(X: np.ndarray, k: int, sparsity: float, lam: float,
                     max_iter: int, seed: int, backend: str = "torch",
                     device: str = "cuda"):
    """Dictionary learning + sparse coding.

    backend="torch": GPU hard-thresholding alternating minimization (default).
    backend="sklearn": sklearn's DictionaryLearning as a reference.
    """
    if backend == "torch":
        return learn_dictionary_torch(X, k, sparsity, lam, max_iter, seed, device)
    from sklearn.decomposition import DictionaryLearning

    # Scale X to unit total Frobenius norm: makes the dictionary update
    # numerically stable for raw LoRA deltas (~1e-2..1e-1 magnitudes).
    X = X / (np.linalg.norm(X) + 1e-12)

    # OMP coding with a FIXED support size = target sparsity. This is scale-free
    # by construction: lasso_lars with the config's lambda=0.1 collapses every
    # code to zero for this data scale (observed in prelim runs 1-2).
    # sklearn>=1.9: alpha acts as OMP residual-stop threshold, so it MUST be 0
    # here (else OMP stops at 0 atoms on normalized data); sparsity is instead
    # controlled by transform_n_nonzero_coefs + the post-fit top-k trim below.
    keep = max(1, int(round((1.0 - sparsity) * k)))
    dl = DictionaryLearning(
        n_components=k,
        alpha=0.0,   # empirically required: sklearn 1.9 treats transform_alpha=0.0
        max_iter=max_iter,  # as falsy and falls back to alpha>0, collapsing all
        transform_algorithm="omp",  # codes; alpha=0.0 is the only working config
        transform_n_nonzero_coefs=keep,
        random_state=seed,
        n_jobs=32,  # full R013 runs after training finishes; 64-core host free
    )
    codes = dl.fit_transform(X)          # (n_samples, k)
    D = dl.components_.T                 # (n_features, k)
    n_unused = int((np.abs(codes).sum(axis=0) == 0).sum())
    if n_unused > 0.5 * k:
        print(f"[warn] {n_unused}/{k} atoms unused — codes may be collapsed; "
              f"lambda too strong for this data scale")
    # Normalize atoms.
    norms = np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    D = D / norms
    codes = codes * norms
    # Enforce target sparsity by keeping top-(1-p) entries per row.
    keep = max(1, int(round((1.0 - sparsity) * k)))
    for i in range(codes.shape[0]):
        row = codes[i]
        if np.count_nonzero(row) > keep:
            thr = np.partition(np.abs(row), -keep)[-keep]
            row[np.abs(row) < thr] = 0.0
    return D.astype(np.float32), codes.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--languages", nargs="*", default=None)
    ap.add_argument("--max-cols", type=int, default=2048,
                    help="sample at most this many columns per module per language")
    ap.add_argument("--seeds", nargs="*", type=int, default=None,
                    help="run seeds to decompose (default: all from config)")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="override dict.max_iter (preliminary runs use fewer)")
    ap.add_argument("--modules", nargs="*", default=None,
                    help="subset of dict modules (default: all from config)")
    ap.add_argument("--backend", default="torch", choices=["torch", "sklearn"],
                    help="dictionary learning backend")
    ap.add_argument("--device", default="cuda",
                    help="torch backend device (cuda | cpu)")
    ap.add_argument("--k", type=int, default=None,
                    help="override dict.k (diagnostics, e.g. k=32)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    langs = yaml.safe_load((root / cfg["languages_config"]).read_text(encoding="utf-8"))["languages"]
    codes_to_use = [l["code"] for l in langs if not l.get("heldout")]
    if args.languages:
        codes_to_use = [c for c in codes_to_use if c in args.languages]

    adapter_root = root / cfg["paths"]["runs_dir"] / "adapters"
    out_root = root / cfg["paths"]["runs_dir"] / "dict" / args.model
    out_root.mkdir(parents=True, exist_ok=True)

    seeds = args.seeds if args.seeds is not None else cfg["seed"]
    max_iter = args.max_iter if args.max_iter is not None else cfg["dict"]["max_iter"]
    modules = args.modules if args.modules is not None else cfg["dict"]["modules"]
    k = args.k if args.k is not None else cfg["dict"]["k"]

    for module in modules:
        # LAPACK int32 indexing overflow: X (n_cols x d_in) must stay under
        # ~2^31 elements. down_proj has d_in=14336, so cap its column sample.
        mod_max_cols = min(args.max_cols, 1024) if module == "down_proj" else args.max_cols
        for run_seed in seeds:
            X, lang_ids = collect_deltas(
                adapter_root, args.model, codes_to_use, module,
                alpha=cfg["update"]["alpha"], r=cfg["update"]["r"],
                max_cols=mod_max_cols, seed=cfg["seed"][0], run_seed=run_seed,
            )
            print(f"[{module}/seed{run_seed}] X={X.shape}, languages={len(set(lang_ids.tolist()))}")
            D, C = learn_dictionary(
                X, k=k, sparsity=cfg["dict"]["sparsity"],
                lam=cfg["dict"]["lambda"], max_iter=max_iter,
                seed=cfg["seed"][0], backend=args.backend, device=args.device,
            )
            mdir = out_root / module / f"seed{run_seed}"
            mdir.mkdir(parents=True, exist_ok=True)
            np.save(mdir / "D.npy", D)
            np.savez_compressed(mdir / "codes.npz", C=C, lang_ids=lang_ids)
            # Per-seed summary so a failed seed is visible.
            usage = np.zeros(D.shape[1], dtype=np.int32)
            for li in sorted(set(lang_ids.tolist())):
                rows = C[lang_ids == li]
                used = (np.abs(rows).sum(axis=0) > 0)
                usage += used.astype(np.int32)
            shared = np.where(usage >= cfg["dict"]["share_threshold"])[0].tolist()
            specific = np.where(usage == 1)[0].tolist()
            summary = {
                "module": module,
                "seed": run_seed,
                "n_samples": int(X.shape[0]),
                "d_in": int(X.shape[1]),
                "k": int(D.shape[1]),
                "sparsity": cfg["dict"]["sparsity"],
                "shared_atoms": shared,
                "specific_atoms": specific,
                "usage_histogram": {int(i): int((usage == i).sum()) for i in range(usage.max() + 1)},
            }
            (mdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[{module}/seed{run_seed}] shared={len(shared)} specific={len(specific)}")


if __name__ == "__main__":
    main()
