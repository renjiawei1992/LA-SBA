#!/usr/bin/env python3
"""Round-1 review experiments: precision raw angles, more spectra,
equivalence-class residuals, per-sample support Jaccard, spectrally-matched control."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_subspace import principal_angles  # noqa: E402
from scripts.learn_dict import collect_deltas, learn_dictionary_torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "runs" / "diagnostics"
DIAG.mkdir(exist_ok=True)


def raw_delta_matrix(model: str, lang: str, module: str, sd: int) -> np.ndarray:
    st = load_file(str(ROOT / f"runs/adapters/{model}/{lang}/seed{sd}/adapter_model.safetensors"))
    parts = []
    for k in sorted(st):
        if k.endswith(f"{module}.lora_A.weight"):
            p = k.rsplit(".lora_A.weight", 1)[0]
            A = st[f"{p}.lora_A.weight"].float().numpy()
            B = st[f"{p}.lora_B.weight"].float().numpy()
            parts.append((B @ A) * 2.0)
    return np.concatenate(parts, axis=1)


def top_singular_subspace(M: np.ndarray, k: int = 32):
    """Top-k left singular subspace (d_out, k) — meaningful for rank-deficient deltas.
    NOTE: principal_angles with qr() of a (d, n) matrix with d < n returns a SQUARE
    orthogonal matrix, for which angles are trivially 0° — do NOT use it there.
    Computed via eigendecomposition of M M^T (d x d, GPU): cuSOLVER's Jacobi SVD
    rejects matrices this wide, and eigh of the Gram matrix is exact for the
    top-k subspace."""
    import torch
    Mt = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float32)).cuda()
    G = Mt @ Mt.T                                  # (d, d)
    evals, evecs = torch.linalg.eigh(G)
    idx = torch.argsort(evals, descending=True)[:k]
    return evecs[:, idx].cpu().numpy(), torch.sqrt(torch.clamp(evals[idx], min=0)).cpu().numpy()


def main() -> None:
    out = {}

    # 1) raw-update similarity, measured CORRECTLY: per-layer relative Frobenius
    # distance + principal angles between top-32 singular subspaces (rank-32 deltas)
    raw = {}
    for model, mods in [("llama-3.1-8b-ms", ["q_proj", "gate_proj", "down_proj"]),
                        ("mistral-nemo-12b", ["q_proj"])]:
        for mod in mods:
            for lang in ["en", "hi", "sw"]:
                Ms = [raw_delta_matrix(model, lang, mod, sd) for sd in [0, 1, 2]]
                frob, angs = [], []
                for a, b in [(0, 1), (0, 2), (1, 2)]:
                    frob.append(float(np.linalg.norm(Ms[a] - Ms[b]) / np.linalg.norm(Ms[a])))
                    Ua, _ = top_singular_subspace(Ms[a])
                    Ub, _ = top_singular_subspace(Ms[b])
                    angs.append(float(principal_angles(Ua, Ub).mean()))
                raw[f"{model}/{mod}/{lang}"] = {
                    "relative_frobenius": frob,
                    "top32_subspace_angles_deg": angs}
                print(f"raw {model}/{mod}/{lang}: frob {[f'{x:.4f}' for x in frob]} | "
                      f"top32 angles {[f'{x:.2f}' for x in angs]}")
    out["raw_update_similarity"] = raw

    # 2) equivalence-class evidence: seed0/seed1 dicts, residuals on the same X
    eq = {}
    for model in ["llama-3.1-8b-ms", "mistral-nemo-12b"]:
        X0, ids0 = collect_deltas(ROOT / "runs/adapters", model, ["en", "hi", "sw"], "q_proj",
                                  alpha=64, r=32, max_cols=1024, seed=0, run_seed=0)
        X1, ids1 = collect_deltas(ROOT / "runs/adapters", model, ["en", "hi", "sw"], "q_proj",
                                  alpha=64, r=32, max_cols=1024, seed=0, run_seed=1)
        # NOTE: same column indices per language are compared; X0/X1 are near-identical inputs
        Xn = X0 / (np.linalg.norm(X0) + 1e-12)
        X1n = X1 / (np.linalg.norm(X1) + 1e-12)
        r = {}
        for sd in [0, 1]:
            D = np.load(ROOT / f"runs/dict/{model}/q_proj/seed{sd}/D.npy")
            C = np.load(ROOT / f"runs/dict/{model}/q_proj/seed{sd}/codes.npz")["C"]
            # residual of seed-sd dictionary on seed-0 input, and on seed-1 input
            for other, Xo in [(0, Xn), (1, X1n)]:
                # project with fixed supports from sd onto Xo: least squares per row support is
                # expensive; use hard-thresholded coding with the sd dictionary (pipeline coding)
                S = Xo @ D
                keep = 13
                top = np.argpartition(-np.abs(S), keep, axis=1)[:, :keep]
                Cc = np.zeros_like(S)
                for i in range(S.shape[0]):
                    Cc[i, top[i]] = S[i, top[i]]
                resid = float(np.linalg.norm(Xo - Cc @ D.T) / np.linalg.norm(Xo))
                r[f"dict_seed{sd}_on_input_seed{other}"] = resid
        eq[model] = r
        print(f"equivalence {model}:", r)
    out["equivalence_class"] = eq

    # 3) per-sample support Jaccard across seeds (replacement for the vacuous aggregate metric)
    pj = {}
    for model in ["llama-3.1-8b-ms", "mistral-nemo-12b"]:
        for mod in ["q_proj", "gate_proj"]:
            Cs, ids = [], None
            for sd in [0, 1, 2]:
                z = np.load(ROOT / f"runs/dict/{model}/{mod}/seed{sd}/codes.npz")
                Cs.append(z["C"])
                ids = z["lang_ids"]
            # mean per-sample Jaccard between seed pairs (support sets of 13 atoms)
            vals = []
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                sup_a = (Cs[a] != 0)
                sup_b = (Cs[b] != 0)
                inter = (sup_a & sup_b).sum(axis=1)
                union = (sup_a | sup_b).sum(axis=1)
                vals.append(float((inter / np.maximum(union, 1)).mean()))
            pj[f"{model}/{mod}"] = {"mean_per_sample_support_jaccard": float(np.mean(vals))}
            print(f"per-sample Jaccard {model}/{mod}: {np.mean(vals):.3f}")
    out["per_sample_support_jaccard"] = pj

    # 4) spectrally-matched control: smooth spectrum + planted atoms in the top subspace
    sm = {}
    rng = np.random.default_rng(42)
    d, n = 1024, 6000
    k_plant = 5
    D_star = rng.standard_normal((d, k_plant))
    D_star /= np.linalg.norm(D_star, axis=0, keepdims=True)
    # smooth spectrum like the real data: s_i ~ 0.21*(i+1)^-0.5 style decay, no cutoff
    s = 0.21 / np.sqrt(np.arange(1, d + 1))
    U = np.linalg.qr(rng.standard_normal((d, d)))[0]
    base = (U * s)[:, :]  # smooth-spectrum background
    per_rep = []
    for rep in range(3):
        X = []
        for li in range(3):
            for _ in range(n // 3):
                x = (rng.standard_normal() * D_star[:, 0] + rng.standard_normal() * D_star[:, 1]
                     + rng.standard_normal() * D_star[:, 2 + li])
                # add a smooth-spectrum noise floor, scaled like real data
                x = x + 0.3 * base @ rng.standard_normal(d)
                X.append(x)
        X = np.array(X, dtype=np.float32)
        D_learned, C = learn_dictionary_torch(X, k=5, sparsity=0.5, lam=0.0,
                                              max_iter=100, seed=0, device="cuda")
        corr = np.abs(D_star.T @ D_learned)
        order = corr.argmax(axis=1)
        ang = float(np.arccos(np.clip(np.diag(corr[:, order]), -1, 1)).mean() * 180 / np.pi)
        per_rep.append(ang)
        print(f"spectrally-matched control rep{rep}: {ang:.1f}°")
    sm = {"per_rep_angles": per_rep, "mean": float(np.mean(per_rep)),
          "design": "5 planted atoms (2 shared + 3 specific) inside smooth-spectrum background (s_i=0.21/sqrt(i), no cutoff)"}
    out["spectrally_matched_control"] = sm

    (DIAG / "review1_experiments.json").write_text(json.dumps(out, indent=2))
    print("[saved] runs/diagnostics/review1_experiments.json")


if __name__ == "__main__":
    main()
