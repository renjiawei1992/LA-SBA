#!/usr/bin/env python3
"""LAPE-update alignment test (bypasses the failed dictionary decomposition).

Question: do LoRA updates preferentially touch language-specific neurons
(LAPE low-entropy / dominant-language neurons in the frozen base)?

Method:
  1. LAPE profiling on the FROZEN base: per FFN gate neuron (intermediate dim),
     activation probability p(active | lang) with active := gate output > 0,
     aggregated online over calibration texts; entropy across languages;
     dominant language per neuron.
  2. Update energy: for each language's LoRA delta, row energy of gate_proj /
     up_proj deltas and column energy of down_proj deltas (rows/columns index
     the intermediate neurons).
  3. Enrichment: fraction of update energy falling on the dominant-language
     neuron set, divided by the set's size fraction (=1.0 under no alignment);
     permutation baseline (100 random neuron sets per layer).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safetensors.torch import load_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LANGS = ["en", "hi", "sw"]


def lape_profile(hf_id: str, per_lang: int, seq: int):
    """Return {layer: {lang: active_counts (d_intermediate,)}} + totals."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16,
                                                 device_map="auto")
    model.eval()

    import re
    LAYER_RE = re.compile(r"layers\.(\d+)")
    counts = {}      # layer -> {lang: count array}
    totals = {}      # layer -> {lang: n_tokens}
    hooks = []
    cur_lang = {"v": None}

    def make_hook(layer):
        def hook(mod, args, out):
            a = out.detach().float()                     # (B, T, d_inter)
            if a.dim() == 3:
                a = a.reshape(-1, a.size(-1))
            active = (a > 0).sum(dim=0).cpu()            # (d_inter,)
            n_tok = a.size(0)
            d = counts.setdefault(layer, {})
            t = totals.setdefault(layer, {})
            lang = cur_lang["v"]
            if lang not in d:
                d[lang] = torch.zeros(a.size(1), dtype=torch.long)
                t[lang] = 0
            d[lang] += active
            t[lang] += n_tok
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
                model(input_ids=ids[s : s + seq].unsqueeze(0).to(model.device))
            print(f"  profiled {lang}: {ids.numel()} tokens")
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


def lape_specificity(profiles, ent_thresh_quantile: float = 0.10):
    """Per layer: entropy across languages; dominant language; specific set =
    bottom quantile of entropy. Returns {layer: {entropy, dominant, specific_idx,
    lang_of_specific}}."""
    out = {}
    for layer, pl in profiles.items():
        P = np.stack([pl[l] for l in LANGS], axis=0)          # (L, d)
        Z = P.sum(axis=0, keepdims=True) + 1e-12
        Pn = P / Z
        H = -(Pn * np.log(Pn + 1e-12)).sum(axis=0) / np.log(len(LANGS))
        dominant = Pn.argmax(axis=0)
        k = max(1, int(P.shape[1] * ent_thresh_quantile))
        thr = np.quantile(H, ent_thresh_quantile)
        specific = np.where(H <= thr)[0]
        out[layer] = {"entropy": H, "dominant": dominant, "specific_idx": specific,
                      "lang_of_specific": dominant[specific], "k": int(k)}
    return out


def update_energy(model: str, module: str, sd: int):
    """Per layer per language: neuron energy of the LoRA delta (rows for
    gate/up, columns for down). Returns {layer: {lang: (d_inter,)}}."""
    out = {}
    import re
    LAYER_RE = re.compile(r"layers\.(\d+)")
    for lang in LANGS:
        st = load_file(str(ROOT / f"runs/adapters/{model}/{lang}/seed{sd}/adapter_model.safetensors"))
        for k in sorted(st):
            if k.endswith(f"{module}.lora_A.weight"):
                p = k.rsplit(".lora_A.weight", 1)[0]
                m = LAYER_RE.search(p)
                if not m:
                    continue
                layer = int(m.group(1))
                A = st[f"{p}.lora_A.weight"].float().numpy()
                B = st[f"{p}.lora_B.weight"].float().numpy()
                dW = (B @ A) * 2.0                              # (d_out, d_in)
                if module in ("gate_proj", "up_proj"):
                    energy = (dW ** 2).sum(axis=1)              # rows = neurons
                else:  # down_proj: columns = intermediate neurons
                    energy = (dW ** 2).sum(axis=0)
                out.setdefault(layer, {})[lang] = energy
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--modules", nargs="*", default=["gate_proj", "up_proj", "down_proj"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-lang", type=int, default=1000)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--out-prefix", default="lape", help="output filename prefix")
    args = ap.parse_args()

    print("[1/3] LAPE profiling on the frozen base...")
    profiles = lape_profile(args.hf_id, args.per_lang, args.seq)
    spec = lape_specificity(profiles)
    # validity check: is the LAPE signal real in this calibration?
    dom_stats = []
    for layer, s in spec.items():
        Pn = np.stack([profiles[layer][l] for l in LANGS], axis=0)
        Pn = Pn / (Pn.sum(axis=0, keepdims=True) + 1e-12)
        maxp = Pn.max(axis=0)
        spread = Pn.max(axis=0) - Pn.min(axis=0)
        dom_stats.append({"layer": layer,
                          "frac_maxp_gt_0_5": float((maxp > 0.5).mean()),
                          "frac_spread_gt_0_3": float((spread > 0.3).mean()),
                          "entropy_p10": float(np.quantile(s["entropy"], 0.10)),
                          "entropy_p50": float(np.quantile(s["entropy"], 0.50)),
                          "entropy_p90": float(np.quantile(s["entropy"], 0.90))})
    (ROOT / "runs" / "diagnostics" / f"{args.out_prefix}_profiles.json").write_text(
        json.dumps({"n_specific": {str(l): int(len(v["specific_idx"])) for l, v in spec.items()},
                    "dominance_stats": dom_stats}, indent=2))
    f50 = np.mean([x["frac_maxp_gt_0_5"] for x in dom_stats])
    f30 = np.mean([x["frac_spread_gt_0_3"] for x in dom_stats])
    print(f"  LAPE signal validity: neurons with max-lang prob > 0.5: {f50:.2%} | "
          f"cross-lang spread > 0.3: {f30:.2%} (across {len(profiles)} layers)")
    print(f"  profiled {len(profiles)} layers")

    results = {}
    for module in args.modules:
        print(f"[2/3] update energy ({module})...")
        energy = update_energy(args.model, module, args.seed)
        rows = []
        for layer in sorted(set(energy) & set(spec)):
            d = energy[layer]
            s = spec[layer]
            # matched: neurons whose dominant language == the adapted language
            for li, lang in enumerate(LANGS):
                if lang not in d:
                    continue
                e = d[lang]
                tot = e.sum()
                matched = np.where(s["dominant"] == li)[0]
                if len(matched) == 0:
                    continue
                frac_matched = e[matched].sum() / tot
                baseline = len(matched) / len(e)
                enrich_matched = frac_matched / baseline if baseline > 0 else np.nan
                # specific (low-entropy) set enrichment
                sidx = s["specific_idx"]
                frac_spec = e[sidx].sum() / tot
                enrich_spec = frac_spec / (len(sidx) / len(e))
                # permutation baseline for the matched set
                rng = np.random.default_rng(0)
                perm_vals = []
                for _ in range(args.n_perm):
                    rnd = rng.choice(len(e), len(matched), replace=False)
                    perm_vals.append((e[rnd].sum() / tot) / baseline)
                rows.append({"layer": layer, "lang": lang, "module": module,
                             "frac_matched": float(frac_matched),
                             "enrichment_matched": float(enrich_matched),
                             "enrichment_specific": float(enrich_spec),
                             "perm_mean": float(np.mean(perm_vals)),
                             "perm_std": float(np.std(perm_vals))})
        results[module] = rows

    (ROOT / "runs" / "diagnostics" / f"{args.out_prefix}_alignment.json").write_text(
        json.dumps({"model": args.model, "seed": args.seed, "results": results}, indent=2))

    print("[3/3] summary (enrichment over dominant-language neurons; 1.0 = no alignment):")
    for module in args.modules:
        for lang in LANGS:
            vals = [r["enrichment_matched"] for r in results[module] if r["lang"] == lang]
            if vals:
                print(f"  {module} {lang}: mean {np.mean(vals):.2f} "
                      f"(perm baseline {np.mean([r['perm_mean'] for r in results[module] if r['lang'] == lang]):.2f}"
                      f" ± {np.mean([r['perm_std'] for r in results[module] if r['lang'] == lang]):.2f})")


if __name__ == "__main__":
    main()
