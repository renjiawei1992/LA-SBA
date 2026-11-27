#!/usr/bin/env python3
"""Paper-2 review experiments:
  E-C2a estimator-seed control: same update, different dict-init seeds -> angle
  E-M2  planted-alignment injection: concentrate update energy on LAPE neurons
        at amplitude eps, measure enrichment
  E-M3  G2 (1B LoRA) raw cross-seed similarity (frob + top-32 angles)
  E-M4  hi/sw interpolation probes (G1 8B LoRA, en reference already exists)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.analyze_subspace import principal_angles  # noqa: E402
from scripts.learn_dict import learn_dictionary_torch, collect_deltas  # noqa: E402
from eval_lm import perplexity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "runs" / "diagnostics"


def top32(M: np.ndarray, k: int = 32):
    Mt = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float32)).cuda()
    G = Mt @ Mt.T
    ev, evec = torch.linalg.eigh(G)
    idx = torch.argsort(ev, descending=True)[:k]
    return evec[:, idx].cpu().numpy()


def main() -> None:
    out = {}

    # ---- E-C2a: estimator-seed control ----
    print("[E-C2a] estimator-seed control (same X, 3 init seeds)...")
    X, ids = collect_deltas(ROOT / "runs/adapters", "llama-3.1-8b-ms", ["en", "hi", "sw"],
                            "q_proj", alpha=64, r=32, max_cols=1024, seed=0, run_seed=0)
    Ds = []
    for s in [0, 1, 2]:
        D, C = learn_dictionary_torch(X, k=128, sparsity=0.90, lam=0.0,
                                      max_iter=100, seed=s, device="cuda")
        Ds.append(D)
    angs = [float(principal_angles(Ds[a], Ds[b]).mean()) for a, b in [(0, 1), (0, 2), (1, 2)]]
    out["estimator_seed_control"] = {"pair_angles": angs, "mean": float(np.mean(angs))}
    print(f"  estimator-internal cross-init angle: {np.mean(angs):.2f} deg")

    # ---- E-M2: planted-alignment injection ----
    print("[E-M2] planted-alignment injection (enrichment vs injected amplitude)...")
    # take G1 en gate_proj delta rows; inject energy on a random 10% 'neuron' set
    # at amplitude eps, then compute enrichment over that set (should rise with eps)
    import re
    from safetensors.torch import load_file
    st = load_file(str(ROOT / "runs/adapters/llama-3.1-8b-ms/en/seed0/adapter_model.safetensors"))
    LAYER_RE = re.compile(r"layers\.(\d+)")
    injection = {}
    for eps in [0.0, 0.02, 0.05, 0.1, 0.2]:
        enrich_vals = []
        for k in sorted(st):
            if not k.endswith("gate_proj.lora_A.weight"):
                continue
            m = LAYER_RE.search(k)
            if not m:
                continue
            p = k.rsplit(".lora_A.weight", 1)[0]
            A = st[f"{p}.lora_A.weight"].float().numpy()
            B = st[f"{p}.lora_B.weight"].float().numpy()
            dW = (B @ A) * 2.0                              # (d_out, d_in)
            e = (dW ** 2).sum(axis=1)                       # row energy
            rng = np.random.default_rng(int(m.group(1)))
            target = rng.choice(len(e), max(1, len(e) // 10), replace=False)
            e2 = e.copy()
            e2[target] = e2[target] * (1 + eps)             # inject
            frac = e2[target].sum() / e2.sum()
            enrich_vals.append(frac / (len(target) / len(e)))
        injection[str(eps)] = {"mean_enrichment": float(np.mean(enrich_vals)),
                               "n_layers": len(enrich_vals)}
        print(f"  eps={eps}: enrichment {np.mean(enrich_vals):.3f}")
    out["planted_alignment_injection"] = injection

    # ---- E-M3: G2 raw cross-seed similarity ----
    print("[E-M3] G2 (1B LoRA) raw cross-seed similarity...")
    from transformers import AutoModelForCausalLM
    base_m = AutoModelForCausalLM.from_pretrained(
        "/home/ubuntu/models/models/LLM-Research--Llama-3.2-1B/snapshots/master",
        torch_dtype=torch.bfloat16, device_map="cpu")
    base_sd = {k: v.float() for k, v in base_m.state_dict().items()}
    del base_m
    raw = {}
    for mod in ["q_proj", "gate_proj", "down_proj"]:
        for lang in ["en", "hi", "sw"]:
            Ms = []
            for sd in [0, 1, 2]:
                st = load_file(str(ROOT / f"runs/adapters/llama-3.2-1b-ms/{lang}/seed{sd}/adapter_model.safetensors"))
                parts = []
                for k in sorted(st):
                    if not k.endswith(f"{mod}.lora_A.weight"):
                        continue
                    p = k.rsplit(".lora_A.weight", 1)[0]
                    m = LAYER_RE.search(p)
                    if not m:
                        continue
                    A = st[f"{p}.lora_A.weight"].float().numpy()
                    B = st[f"{p}.lora_B.weight"].float().numpy()
                    # delta in the module's weight space: (d_out, d_in); find base weight
                    wkey = f"{p}.weight"
                    base_w = base_sd.get(wkey)
                    if base_w is None:
                        continue
                    # LoRA applies as W + B A * scale; delta = B A * scale
                    parts.append(((B @ A) * 2.0).astype(np.float32))
                if parts:
                    Ms.append(np.concatenate(parts, axis=1))
            if len(Ms) < 2:
                continue
            frob, angs = [], []
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                if a < len(Ms) and b < len(Ms):
                    frob.append(float(np.linalg.norm(Ms[a] - Ms[b]) / np.linalg.norm(Ms[a])))
                    angs.append(float(principal_angles(top32(Ms[a]), top32(Ms[b])).mean()))
            raw[f"{mod}/{lang}"] = {"frob": frob, "top32_angles": angs}
            print(f"  {mod}/{lang}: frob {[f'{x:.2f}' for x in frob]} | top32 {[f'{x:.1f}' for x in angs]}")
    out["g2_raw_similarity"] = raw

    # ---- E-M4: hi/sw interpolation probes (G1) ----
    print("[E-M4] hi/sw interpolation probes (G1 8B LoRA)...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        "/home/ubuntu/models/models/LLM-Research--Meta-Llama-3.1-8B/snapshots/master", use_fast=True)
    interp = {}
    for lang in ["hi", "sw"]:
        d0, d1 = {}, {}
        for sd, d in [(0, d0), (1, d1)]:
            st = load_file(str(ROOT / f"runs/adapters/llama-3.1-8b-ms/{lang}/seed{sd}/adapter_model.safetensors"))
            for k in sorted(st):
                if k.endswith(".lora_A.weight"):
                    p = k.rsplit(".lora_A.weight", 1)[0]
                    A = st[f"{p}.lora_A.weight"].float()
                    B = st[f"{p}.lora_B.weight"].float()
                    d[f"{p}.weight"] = (B @ A) * 2.0
        ppls = []
        for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
            model = AutoModelForCausalLM.from_pretrained(
                "/home/ubuntu/models/models/LLM-Research--Meta-Llama-3.1-8B/snapshots/master",
                torch_dtype=torch.bfloat16, device_map="auto")
            sd = model.state_dict()
            with torch.no_grad():
                for k in sd:
                    if k in d0 and k in d1:
                        sd[k].add_((a * d0[k] + (1 - a) * d1[k]).to(sd[k].dtype).to(sd[k].device))
            model.eval()
            ppls.append(perplexity(model, tok, ROOT / f"data/raw/{lang}/valid.txt", 2048, 200))
            del model
            torch.cuda.empty_cache()
        interp[lang] = {"alphas": [0.0, 0.25, 0.5, 0.75, 1.0], "ppls": ppls}
        print(f"  {lang}: {ppls}")
    out["g1_hi_sw_interpolation"] = interp

    (DIAG / "p2_review_experiments.json").write_text(json.dumps(out, indent=2))
    print("[saved] runs/diagnostics/p2_review_experiments.json")


if __name__ == "__main__":
    main()
