#!/usr/bin/env python3
"""Paper-2 E2+E3: full-FT flat-basin interpolation probe + raw update cross-seed
similarity (frob distance and top-32 subspace angles), 1B model, en/hi/sw."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.analyze_subspace import principal_angles  # noqa: E402
from eval_lm import perplexity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "llama-3.2-1b-ms"
HF_ID = "/home/ubuntu/models/models/LLM-Research--Llama-3.2-1B/snapshots/master"
LANGS = ["en", "hi", "sw"]
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_ft_weights(lang: str, sd: int):
    from safetensors.torch import load_file
    return load_file(str(ROOT / f"runs/ft/{MODEL}/{lang}/seed{sd}/model.safetensors"))


def top32_subspace(M: np.ndarray, k: int = 32):
    Mt = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float32)).cuda()
    G = Mt @ Mt.T
    ev, evec = torch.linalg.eigh(G)
    idx = torch.argsort(ev, descending=True)[:k]
    return evec[:, idx].cpu().numpy()


def main() -> None:
    out = {}

    # ---------- E3: raw cross-seed similarity of full-FT updates ----------
    print("[E3] raw full-FT cross-seed similarity (per module, pooled over layers)...")
    # deltas require base weights; load base once
    from transformers import AutoModelForCausalLM
    base_m = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.bfloat16,
                                                  device_map="cpu")
    base_sd = {k: v.float() for k, v in base_m.state_dict().items()}
    del base_m
    import re
    LAYER_RE = re.compile(r"layers\.(\d+)")
    raw = {}
    for mod in ["q_proj", "gate_proj", "down_proj"]:
        for lang in LANGS:
            Ms = []
            for sd in [0, 1, 2]:
                ft = load_ft_weights(lang, sd)
                parts = []
                for k in sorted(base_sd):
                    if k.endswith(f".{mod}.weight") and LAYER_RE.search(k):
                        parts.append((ft[k].float() - base_sd[k]).numpy())
                Ms.append(np.concatenate(parts, axis=1))  # (d_out, L*d_in)
            frob, angs = [], []
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                frob.append(float(np.linalg.norm(Ms[a] - Ms[b]) / np.linalg.norm(Ms[a])))
                angs.append(float(principal_angles(top32_subspace(Ms[a]),
                                                   top32_subspace(Ms[b])).mean()))
            raw[f"{mod}/{lang}"] = {"frob": frob, "top32_angles": angs}
            print(f"  {mod}/{lang}: frob {[f'{x:.3f}' for x in frob]} | top32 {[f'{x:.1f}' for x in angs]}")
    out["raw_similarity_full_ft"] = raw

    # ---------- E2: interpolation probe (en, seeds 0/1) ----------
    print("[E2] flat-basin interpolation probe (1B full FT, en, seeds 0/1)...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_ID, use_fast=True)
    w0 = load_ft_weights("en", 0)
    w1 = load_ft_weights("en", 1)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    ppls = []
    eval_file = ROOT / "data/raw/en/valid.txt"
    for a in alphas:
        model = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.bfloat16,
                                                     device_map="auto")
        sd = model.state_dict()
        with torch.no_grad():
            for k in sd:
                if k in w0 and k in w1 and k in base_sd:
                    d0 = w0[k] - base_sd[k]
                    d1 = w1[k] - base_sd[k]
                    sd[k].add_((a * d0 + (1 - a) * d1).to(sd[k].dtype).to(sd[k].device))
        model.eval()
        p = perplexity(model, tok, eval_file, 2048, 200)
        ppls.append(p)
        print(f"  alpha={a}: PPL {p:.3f}")
        del model
        torch.cuda.empty_cache()
    out["interpolation_full_ft"] = {"alphas": alphas, "ppls": ppls}

    (ROOT / "runs" / "diagnostics" / "ft_interp_and_raw.json").write_text(
        json.dumps(out, indent=2))
    print("[saved] runs/diagnostics/ft_interp_and_raw.json")


if __name__ == "__main__":
    main()
