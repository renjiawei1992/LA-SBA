#!/usr/bin/env python3
"""Compute LAPE-style per-neuron language activation probabilities and entropy.

Definition used here (following Tang et al., ACL 2024):
  - for each FFN gate neuron, an activation is "active" if gate output > threshold;
  - p_active[lang, layer, neuron] = fraction of active tokens in that language;
  - LAPE score = entropy across languages of the normalized activation profile.

Low entropy  -> language-specific neuron.
High entropy -> language-shared neuron.

SCAFFOLD: hooks assume Llama/Mistral-style `mlp.gate_proj`. Adapt `find_gate_modules`.

Usage:
    python scripts/compute_lape.py --config configs/p1.yaml --model llama-3.1-8b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def find_gate_modules(model):
    mods = []
    for name, module in model.named_modules():
        if name.endswith("mlp.gate_proj"):
            mods.append((name, module))
    if not mods:
        raise SystemExit("no mlp.gate_proj found; adapt find_gate_modules for this architecture")
    return mods


@torch.no_grad()
def activation_prob(model, tokenizer, gate_modules, texts, threshold: float, max_len: int = 512):
    """Return (n_layers, d_ff) activation probability over a list of texts."""
    buffers = []
    handles = []

    def make_hook(idx):
        def hook(_module, _inp, out):
            # out: (batch, seq, d_ff)
            active = (out > threshold).float().sum(dim=(0, 1))   # (d_ff,)
            total = torch.tensor(out.shape[0] * out.shape[1], device=out.device, dtype=torch.float32)
            if len(buffers) <= idx:
                buffers.append([active.cpu(), total.cpu()])
            else:
                buffers[idx][0] += active.cpu()
                buffers[idx][1] += total.cpu()
        return hook

    for i, (_, m) in enumerate(gate_modules):
        handles.append(m.register_forward_hook(make_hook(i)))

    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        model(**enc)

    for h in handles:
        h.remove()

    probs = []
    for active, total in buffers:
        probs.append((active / total.clamp_min(1.0)).numpy())
    return np.stack(probs, axis=0)   # (n_layers, d_ff)


def entropy_across_languages(p: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """p: (n_lang, n_layers, d_ff) -> entropy (n_layers, d_ff)."""
    q = p / (p.sum(axis=0, keepdims=True) + eps)
    return -(q * np.log(q + eps)).sum(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-texts", type=int, default=200)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    models = {m["key"]: m for m in yaml.safe_load((root / cfg["models_config"]).read_text(encoding="utf-8"))["models"]}
    langs = yaml.safe_load((root / cfg["languages_config"]).read_text(encoding="utf-8"))["languages"]
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))

    mc = models[args.model]
    tok = AutoTokenizer.from_pretrained(mc["hf_id"], use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        mc["hf_id"], torch_dtype=torch.bfloat16, device_map=mc.get("device_map", "auto")
    )
    model.eval()
    gates = find_gate_modules(model)

    probs = {}
    used = []
    for lang in langs:
        code = lang["code"]
        entry = manifest["languages"].get(code, {})
        files = [f["path"] for f in entry.get("files", [])]
        if not files:
            print(f"[skip] {code}: no files")
            continue
        texts = []
        for rel in files[:1]:
            p = root / rel
            raw = p.read_text(encoding="utf-8", errors="ignore")
            texts.extend([t for t in raw.split("\n\n") if t.strip()][: args.max_texts])
        probs[code] = activation_prob(
            model, tok, gates, texts,
            threshold=cfg["lape"]["activation_threshold"],
        )
        used.append(code)
        print(f"[{code}] {probs[code].shape}")

    P = np.stack([probs[c] for c in used], axis=0)   # (n_lang, n_layers, d_ff)
    ent = entropy_across_languages(P)

    out_dir = root / cfg["paths"]["runs_dir"] / "lape" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "lape.npz", P=P, entropy=ent, languages=np.array(used))
    summary = {
        "model": args.model,
        "languages": used,
        "layers": int(P.shape[1]),
        "d_ff": int(P.shape[2]),
        "entropy_mean_per_layer": ent.mean(axis=1).tolist(),
        "note": "low entropy = language-specific; high entropy = shared",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir}/lape.npz")


if __name__ == "__main__":
    main()
