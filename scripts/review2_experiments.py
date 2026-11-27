#!/usr/bin/env python3
"""Round-2 review experiments:
  1) flat-basin interpolation probe: PPL along theta + a*D0 + (1-a)*D1 (en, llama, seeds 0/1)
  2) positive-control SNR sweep: recovery angle vs planted signal amplitude
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safetensors.torch import load_file  # noqa: E402
from scripts.learn_dict import lora_delta, learn_dictionary_torch  # noqa: E402
from eval_lm import perplexity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "llama-3.1-8b-ms"
HF_ID = "/home/ubuntu/models/models/LLM-Research--Meta-Llama-3.1-8B/snapshots/master"
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_delta_sum(model: str, lang: str, sd: int, modules):
    """{full_param_name: delta (d_out, d_in)} for one adapter."""
    st = load_file(str(ROOT / f"runs/adapters/{model}/{lang}/seed{sd}/adapter_model.safetensors"))
    out = {}
    for k in sorted(st):
        for mod in modules:
            if k.endswith(f"{mod}.lora_A.weight"):
                p = k.rsplit(".lora_A.weight", 1)[0]
                A = st[f"{p}.lora_A.weight"].float()
                B = st[f"{p}.lora_B.weight"].float()
                out[f"{p}.weight"] = (B @ A) * 2.0
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chunks", type=int, default=200)
    args = ap.parse_args()

    out = {}

    # ---------- 1) interpolation probe ----------
    print("[1/2] flat-basin interpolation probe (llama, en, seeds 0/1)...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_ID, use_fast=True)
    d0 = load_delta_sum(MODEL, "en", 0, MODULES)
    d1 = load_delta_sum(MODEL, "en", 1, MODULES)
    eval_file = ROOT / "data/raw/en/valid.txt"
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    ppls = []
    for a in alphas:
        model = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.bfloat16,
                                                     device_map="auto")
        sd = model.state_dict()
        with torch.no_grad():
            for name in d0:
                if name in sd:
                    sd[name].add_((a * d0[name] + (1 - a) * d1[name]).to(sd[name].dtype))
        model.eval()
        p = perplexity(model, tok, eval_file, 2048, args.max_chunks)
        ppls.append(p)
        print(f"    alpha={a}: PPL {p:.3f}")
        del model
        torch.cuda.empty_cache()
    out["interpolation"] = {"alphas": alphas, "ppls": ppls,
                            "note": "PPL along theta + a*D0 + (1-a)*D1; flat => no barrier => flat basin"}

    # ---------- 2) positive-control SNR sweep ----------
    print("[2/2] SNR sweep (recovery angle vs planted amplitude)...")
    rng = np.random.default_rng(42)
    d, n = 512, 6000
    D_star = rng.standard_normal((d, 5))
    D_star /= np.linalg.norm(D_star, axis=0, keepdims=True)
    s = 0.21 / np.sqrt(np.arange(1, d + 1))
    U = np.linalg.qr(rng.standard_normal((d, d)))[0]
    base = U * s
    sweep = {}
    for amp in [0.01, 0.05, 0.1, 0.3, 1.0]:
        reps = []
        for rep in range(3):
            X = []
            for li in range(3):
                for _ in range(n // 3):
                    x = (amp * rng.standard_normal() * D_star[:, 0]
                         + amp * rng.standard_normal() * D_star[:, 1]
                         + amp * rng.standard_normal() * D_star[:, 2 + li]
                         + 0.3 * base @ rng.standard_normal(d))
                    X.append(x)
            X = np.array(X, dtype=np.float32)
            D_learned, C = learn_dictionary_torch(X, k=5, sparsity=0.5, lam=0.0,
                                                  max_iter=100, seed=0, device="cuda")
            corr = np.abs(D_star.T @ D_learned)
            order = corr.argmax(axis=1)
            ang = float(np.arccos(np.clip(np.diag(corr[:, order]), -1, 1)).mean() * 180 / np.pi)
            reps.append(ang)
        sweep[str(amp)] = {"per_rep": reps, "mean": float(np.mean(reps))}
        print(f"    amp={amp}: {np.mean(reps):.1f}°")
    out["snr_sweep"] = sweep

    (ROOT / "runs" / "diagnostics" / "review2_experiments.json").write_text(
        json.dumps(out, indent=2))
    print("[saved] runs/diagnostics/review2_experiments.json")


if __name__ == "__main__":
    main()
