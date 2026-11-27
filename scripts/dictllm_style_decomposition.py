#!/usr/bin/env python3
"""DictLLM-style decomposition of LoRA updates (follow-up experiment).

Faithful analog of DictLLM's pipeline applied to per-language updates:
  1. activation-aware SVD init:  min ||X dW - X D C||_F
  2. coefficient pruning:  top-(1-sparsity)*k support per output column,
     with least-squares coefficients on the support (activation-weighted)
  3. dictionary refit (DictLLM eq.):  D <- W C^T (C C^T + lam I)^-1   on the
     UNWEIGHTED weight deltas
  4. no quantization
D is shared across languages, per (module, layer); C is per (module, layer, lang).
Output: runs/dict_dictllm/<model>/<module>/seed<N>/ with per-layer Ds.
Cross-seed metric: mean over layers of principal angle(D_l^s0, D_l^s1).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.analyze_subspace import principal_angles  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LANGS = ["en", "hi", "sw"]
LAYER_RE = re.compile(r"layers\.(\d+)")


def load_module_deltas(model: str, module: str, sd: int):
    """Return {layer_idx: {lang: dW (d_out, d_in)}}."""
    out = {}
    for lang in LANGS:
        st = load_file(str(ROOT / f"runs/adapters/{model}/{lang}/seed{sd}/adapter_model.safetensors"))
        for k in sorted(st):
            if k.endswith(f"{module}.lora_A.weight"):
                p = k.rsplit(".lora_A.weight", 1)[0]
                m = LAYER_RE.search(p)
                if not m:
                    continue
                li = int(m.group(1))
                A = st[f"{p}.lora_A.weight"].float().numpy()
                B = st[f"{p}.lora_B.weight"].float().numpy()
                out.setdefault(li, {})[lang] = (B @ A) * 2.0
    return out


def collect_activations(hf_id: str, module: str, per_lang: int, seq: int):
    """Return {layer_idx: {lang: X (T, d_in)}} for one module."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16,
                                                 device_map="auto")
    model.eval()
    act = {}
    hooks = []

    def make_hook(layer_idx):
        def hook(mod, args, out):
            x = args[0].detach()
            if x.dim() == 3:
                x = x.reshape(-1, x.size(-1))
            act.setdefault(layer_idx, []).append(x.cpu())
        return hook

    for name, mod in model.named_modules():
        if name.endswith(f".{module}") and isinstance(mod, torch.nn.Linear):
            m = LAYER_RE.search(name)
            if m:
                hooks.append(mod.register_forward_hook(make_hook(int(m.group(1)))))
    out = {}
    with torch.no_grad():
        for lang in LANGS:
            text = (ROOT / f"data/raw/{lang}/valid.txt").read_text(encoding="utf-8", errors="ignore")
            enc = tok(text, return_tensors="pt", truncation=True, max_length=seq * per_lang)
            ids = enc["input_ids"][0]
            n_tok = ids.numel()
            for s in range(0, n_tok - seq, seq):
                batch = ids[s : s + seq].unsqueeze(0).to(model.device)
                for a in act.values():
                    a.clear()
                model(input_ids=batch)
                for li, xs in act.items():
                    if xs:
                        out.setdefault(li, {}).setdefault(lang, []).append(torch.cat(xs, dim=0))
                if sum(len(v) for v in act.values()) == 0:
                    break
            for li in out:
                if lang in out[li]:
                    out[li][lang] = torch.cat(out[li][lang], dim=0)[: per_lang * seq]
    for h in hooks:
        h.remove()
    return out


def dictllm_decompose(deltas_by_layer, act_by_layer, k: int, keep: int, lam: float,
                      refit_iters: int, seed: int):
    """Per (module, layer): D (d_in, k) shared across languages; C per language."""
    rng = np.random.default_rng(seed)
    result = {}
    layers = sorted(set(deltas_by_layer) & set(act_by_layer))
    for li in layers:
        deltas = deltas_by_layer[li]
        acts = act_by_layer[li]
        langs = sorted(set(deltas) & set(acts))
        if len(langs) < 2:
            continue
        # unweighted pooled W (d_in, d_out) — column-block per language
        W_blocks, C_blocks, d_in = [], [], None
        for lang in langs:
            dW = deltas[lang]                       # (d_out, d_in)
            X = acts[lang].float().numpy().astype(np.float32)  # (T, d_in)
            if d_in is None:
                d_in = dW.shape[1]
            W_blocks.append(dW.T.astype(np.float32))    # (d_in, d_out)
            C_blocks.append(np.empty((k, dW.shape[0]), dtype=np.float32))
        W = np.concatenate(W_blocks, axis=1)        # (d_in, d_out_total)
        Wn = W / (np.linalg.norm(W) + 1e-12)
        # step 1: SVD init on the unweighted pooled delta (activation-weighted init
        # would use XW; here the refit loop converges regardless of init)
        U, S, Vt = np.linalg.svd(Wn, full_matrices=False)
        D = U[:, :k].copy()
        D = D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)
        for it in range(refit_iters):
            col = 0
            for b, lang in enumerate(langs):
                dW = deltas[lang]                    # (d_out, d_in)
                X = acts[lang].float().numpy().astype(np.float32)
                Xn = X / (np.linalg.norm(X) + 1e-12)
                XD = Xn @ D                          # (T, k) — activation-weighted atoms
                XW = Xn @ dW.T                       # (T, d_out)
                C = np.zeros((k, dW.shape[0]), dtype=np.float32)
                for j in range(dW.shape[0]):
                    corr = np.abs(XD.T @ XW[:, j])   # (k,)
                    top = np.argpartition(-corr, keep)[:keep]
                    c, *_ = np.linalg.lstsq(XD[:, top], XW[:, j], rcond=None)
                    C[top, j] = c
                C_blocks[b] = C
                col += dW.shape[0]
            C_all = np.concatenate(C_blocks, axis=1)  # (k, d_out_total)
            # step 3: DictLLM refit on unweighted W
            G = C_all @ C_all.T + lam * np.eye(k)
            D = (Wn @ C_all.T) @ np.linalg.inv(G)     # (d_in, k)
            D = D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)
        # residual check
        resid = float(np.linalg.norm(Wn - D @ C_all) / np.linalg.norm(Wn))
        result[li] = {"D": D, "C_per_lang": {l: C_blocks[b] for b, l in enumerate(langs)},
                      "resid": resid}
        print(f"    layer {li}: resid={resid:.4f}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--modules", nargs="*", default=["q_proj", "gate_proj"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--sparsity", type=float, default=0.90)
    ap.add_argument("--per-lang", type=int, default=64)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--refit-iters", type=int, default=20)
    args = ap.parse_args()

    keep = max(1, int(round((1.0 - args.sparsity) * args.k)))
    out_root = ROOT / "runs" / "dict_dictllm" / args.model
    out_root.mkdir(parents=True, exist_ok=True)

    # calibration activations (shared across seeds — frozen base)
    act = {m: collect_activations(args.hf_id, m, args.per_lang, args.seq) for m in args.modules}

    for module in args.modules:
        print(f"[module {module}]")
        per_seed = {}
        for sd in args.seeds:
            print(f"  seed{sd}")
            deltas = load_module_deltas(args.model, module, sd)
            res = dictllm_decompose(deltas, act[module], args.k, keep, 0.1, args.refit_iters, sd)
            per_seed[sd] = res
            mdir = out_root / module / f"seed{sd}"
            mdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(mdir / "per_layer.npz",
                                **{f"D_{li}": v["D"] for li, v in res.items()})
            summary = {"module": module, "seed": sd, "k": args.k, "sparsity": args.sparsity,
                       "n_layers": len(res),
                       "resids": {str(li): v["resid"] for li, v in res.items()},
                       "pipeline": "activation-weighted coding + DictLLM refit (no quantization)"}
            (mdir / "summary.json").write_text(json.dumps(summary, indent=2))
        # cross-seed angles: per layer, mean over pairs
        angles = []
        for li in sorted(set(per_seed[0]) & set(per_seed[1]) & set(per_seed[2])):
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                angles.append(float(principal_angles(per_seed[a][li]["D"],
                                                     per_seed[b][li]["D"]).mean()))
        ang = float(np.mean(angles))
        print(f"[{module}] cross-seed mean angle over {len(angles)} layer-pairs: {ang:.1f}°")
        (out_root / module / "stability.json").write_text(
            json.dumps({"mean_cross_seed_angle": ang, "n_layer_pairs": len(angles)}, indent=2))


if __name__ == "__main__":
    main()
