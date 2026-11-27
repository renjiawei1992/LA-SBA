#!/usr/bin/env python3
"""P2 decision-gate trio for full-FT deltas (Llama-3.2-1B):
  1. H1 retest: posthoc dictionary decomposition per module per seed, cross-seed angles
  2. Spectrum diagnosis: singular spectrum of pooled full deltas
  3. LAPE alignment retest: energy enrichment of full deltas over the 1B base's
     language-dominant neurons (fresh LAPE profiling on the 1B)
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
from scripts.learn_dict import learn_dictionary_torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "llama-3.2-1b-ms"
HF_ID = "/home/ubuntu/models/models/LLM-Research--Llama-3.2-1B/snapshots/master"
LANGS = ["en", "hi", "sw"]
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LAYER_RE = re.compile(r"layers\.(\d+)")


def load_full_deltas(lang: str, sd: int, module: str):
    """{layer: delta (d_out, d_in)} from ft_deltas npz."""
    p = ROOT / f"runs/ft_deltas/{MODEL}/{lang}/seed{sd}/{module}.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    return {int(k): z[k] for k in z.files}


def pool_columns(deltas_by_layer_lang, max_cols=1024, seed=0):
    """X (n, d_in), lang_ids — columns of the delta, like the LoRA pipeline."""
    rng = np.random.default_rng(seed)
    xs, ids = [], []
    for li, lang in enumerate(LANGS):
        for layer in sorted(deltas_by_layer_lang.get(lang, {})):
            dW = deltas_by_layer_lang[lang][layer]          # (d_out, d_in)
            cols = dW.T                                     # (d_in, d_out)
            if cols.shape[1] > max_cols:
                idx = rng.choice(cols.shape[1], max_cols, replace=False)
                cols = cols[:, idx]
            xs.append(cols.T.astype(np.float32))
            ids.extend([li] * cols.shape[1])
    if not xs:
        return None, None
    X = np.concatenate(xs, axis=0)
    return X / (np.linalg.norm(X) + 1e-12), np.asarray(ids)


def spectrum(X: np.ndarray, top: int = 300):
    import torch
    Xt = torch.from_numpy(X).cuda()
    # singular values^2 = eigenvalues of the FEATURE Gram (d x d), not the sample Gram
    G = Xt.T @ Xt
    ev = torch.linalg.eigvalsh(G)
    s = torch.sqrt(torch.clamp(torch.sort(ev, descending=True).values, min=0))
    return s[:top].cpu().numpy()


def lape_profile_1b(per_lang: int, seq: int):
    """LAPE profiling on the 1B base: {layer: {lang: p(active)}}."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_ID, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.bfloat16,
                                                 device_map="auto")
    model.eval()
    counts, totals, hooks = {}, {}, []
    cur_lang = {"v": None}

    def make_hook(layer):
        def hook(mod, args, out):
            a = out.detach().float()
            if a.dim() == 3:
                a = a.reshape(-1, a.size(-1))
            active = (a > 0).sum(dim=0).cpu()
            d = counts.setdefault(layer, {})
            t = totals.setdefault(layer, {})
            lang = cur_lang["v"]
            if lang not in d:
                d[lang] = torch.zeros(a.size(1), dtype=torch.long)
                t[lang] = 0
            d[lang] += active
            t[lang] += a.size(0)
        return hook

    for name, mod in model.named_modules():
        if name.endswith(".gate_proj") and isinstance(mod, torch.nn.Linear):
            m = LAYER_RE.search(name)
            if m:
                hooks.append(mod.register_forward_hook(make_hook(int(m.group(1)))))
    with torch.no_grad():
        for lang in LANGS:
            cur_lang["v"] = lang
            text = (ROOT / f"data/raw/{lang}/valid.txt").read_text(encoding="utf-8", errors="ignore")
            enc = tok(text, return_tensors="pt", truncation=True, max_length=seq * per_lang)
            ids = enc["input_ids"][0]
            for s in range(0, ids.numel() - seq, seq):
                model(input_ids=ids[s:s + seq].unsqueeze(0).to(model.device))
            print(f"  profiled {lang} ({ids.numel()} tokens)")
    for h in hooks:
        h.remove()
    out = {}
    for layer in counts:
        out[layer] = {}
        for lang in LANGS:
            c = counts[layer].get(lang)
            n = totals[layer].get(lang, 1)
            out[layer][lang] = (c.float() / n).numpy() if c is not None else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--sparsity", type=float, default=0.90)
    ap.add_argument("--per-lang", type=int, default=1000)
    ap.add_argument("--seq", type=int, default=256)
    args = ap.parse_args()

    out = {}

    # ---------- 1) H1 retest on full deltas ----------
    print("[1/3] H1 retest: posthoc dict on full-FT deltas...")
    h1 = {}
    for module in MODULES:
        per_seed = {}
        for sd in args.seeds:
            d = {l: load_full_deltas(l, sd, module) for l in LANGS}
            X, ids = pool_columns(d)
            if X is None:
                print(f"  [{module}/seed{sd}] no data")
                continue
            D, C = learn_dictionary_torch(X, k=args.k, sparsity=args.sparsity, lam=0.0,
                                          max_iter=100, seed=0, device="cuda")
            per_seed[sd] = D
            n_unused = int((np.abs(C).sum(axis=0) == 0).sum())
            print(f"  [{module}/seed{sd}] X={X.shape}, unused={n_unused}/{args.k}")
        if len(per_seed) >= 2:
            angs = [float(principal_angles(per_seed[a], per_seed[b]).mean())
                    for a, b in [(0, 1), (0, 2), (1, 2)] if a in per_seed and b in per_seed]
            h1[module] = {"mean_cross_seed_angle": float(np.mean(angs)), "pair_angles": angs}
            print(f"  [{module}] cross-seed mean angle: {np.mean(angs):.1f}°")
    out["h1_full_ft"] = h1

    # ---------- 2) spectrum ----------
    print("[2/3] spectrum of pooled full deltas (q_proj, seed 0)...")
    d = {l: load_full_deltas(l, 0, "q_proj") for l in LANGS}
    X, ids = pool_columns(d, max_cols=2048)
    S = spectrum(X)
    out["spectrum_full_ft_q_proj"] = {"top10": S[:10].tolist(), "idx100": float(S[100]),
                                      "idx300": float(S[299]) if len(S) > 299 else None}
    print(f"  spectrum: s[0]={S[0]:.3f} s[10]={S[10]:.3f} s[100]={S[100]:.3f}")

    # ---------- 3) LAPE alignment on full deltas ----------
    print("[3/3] LAPE alignment: 1B profiles + full-delta energy enrichment...")
    profiles = lape_profile_1b(args.per_lang, args.seq)
    P = {}
    for layer, pl in profiles.items():
        A = np.stack([pl[l] for l in LANGS], axis=0)
        An = A / (A.sum(axis=0, keepdims=True) + 1e-12)
        H = -(An * np.log(An + 1e-12)).sum(axis=0) / np.log(len(LANGS))
        dominant = An.argmax(axis=0)
        P[layer] = {"entropy": H, "dominant": dominant}
    maxp = np.concatenate([np.stack([profiles[l][lang] for lang in LANGS], 0).max(0)
                           for l in profiles])
    align = {}
    for module in ["gate_proj", "up_proj", "down_proj"]:
        enrich = {lang: [] for lang in LANGS}
        for layer in P:
            for li, lang in enumerate(LANGS):
                dW = load_full_deltas(lang, 0, module).get(layer)
                if dW is None:
                    continue
                if module in ("gate_proj", "up_proj"):
                    e = (dW ** 2).sum(axis=1)
                else:
                    e = (dW ** 2).sum(axis=0)
                if e.shape[0] != len(P[layer]["dominant"]):
                    continue
                matched = np.where(P[layer]["dominant"] == li)[0]
                if len(matched) == 0:
                    continue
                frac = e[matched].sum() / e.sum()
                enrich[lang].append(frac / (len(matched) / len(e)))
        align[module] = {l: {"mean_enrichment": float(np.mean(v)) if v else None,
                             "n_layers": len(v)} for l, v in enrich.items()}
        print(f"  {module}: " + " ".join(f"{l}:{np.mean(v):.2f}" for l, v in enrich.items() if v))
    out["lape_alignment_full_ft"] = align

    (ROOT / "runs" / "diagnostics" / "full_ft_decision_gate.json").write_text(
        json.dumps(out, indent=2))
    print("[saved] runs/diagnostics/full_ft_decision_gate.json")


if __name__ == "__main__":
    main()
