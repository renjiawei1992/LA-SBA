#!/usr/bin/env python3
"""Build the cross-lingual interference matrix.

For each adapted language i and evaluated language j:
    I[i, j] = perf_j(theta + Delta_i) - perf_j(theta)

SCAFFOLD: uses perplexity on each language's validation file. Replace
`score_language` with FLORES BLEU / downstream accuracy as needed.

Usage:
    python scripts/eval_interference.py --config configs/p1.yaml --model llama-3.1-8b
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftModel
except ImportError as e:  # pragma: no cover
    raise SystemExit("pip install peft") from e


@torch.no_grad()
def score_language(model, tokenizer, text_file: Path, max_len: int = 2048,
                   max_chunks: int = 200) -> float:
    """Chunked token-weighted PPL (reuses eval_lm.perplexity)."""
    from eval_lm import perplexity
    return perplexity(model, tokenizer, text_file, max_len, max_chunks)


def load_base(mc):
    tok = AutoTokenizer.from_pretrained(mc["hf_id"], use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        mc["hf_id"], torch_dtype=torch.bfloat16, device_map=mc.get("device_map", "auto")
    )
    model.eval()
    return tok, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--languages", nargs="*", default=None)
    ap.add_argument("--seed", type=int, required=True, help="adapter run seed")
    ap.add_argument("--max-chunks", type=int, default=200,
                    help="cap PPL windows per eval (~400k tokens; 0 = whole file)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    models = {m["key"]: m for m in yaml.safe_load((root / cfg["models_config"]).read_text(encoding="utf-8"))["models"]}
    langs = yaml.safe_load((root / cfg["languages_config"]).read_text(encoding="utf-8"))["languages"]
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    codes = [l["code"] for l in langs if not l.get("heldout")]
    if args.languages:
        codes = [c for c in codes if c in args.languages]

    # Resolve the VALIDATION text file per language (prefer split tag).
    files = {}
    for c in codes:
        entry = manifest["languages"].get(c, {})
        cand = [f for f in entry.get("files", []) if f.get("split") == "valid"]
        if not cand:
            cand = [f for f in entry.get("files", []) if Path(f["path"]).suffix in {".txt", ".jsonl"}]
        if cand:
            files[c] = root / cand[0]["path"]
    missing = [c for c in codes if c not in files]
    if missing:
        print(f"[warn] no valid file for: {missing}")

    mc = models[args.model]
    tok, base = load_base(mc)
    base_scores = {c: score_language(base, tok, f, max_chunks=args.max_chunks) for c, f in files.items()}
    print("base:", {k: round(v, 3) for k, v in base_scores.items()})

    n = len(files)
    mat = np.full((n, n), np.nan, dtype=np.float32)
    order = sorted(files)
    for i, src in enumerate(order):
        adapter_dir = root / cfg["paths"]["runs_dir"] / "adapters" / args.model / src / f"seed{args.seed}"
        if not adapter_dir.exists():
            print(f"[skip] no adapter for {src}/seed{args.seed}")
            continue
        model = PeftModel.from_pretrained(base, adapter_dir)
        model.eval()
        for j, tgt in enumerate(order):
            mat[i, j] = score_language(model, tok, files[tgt], max_chunks=args.max_chunks)
        model.unload()          # detach the adapter before the next language
        del model
        torch.cuda.empty_cache()

    # I[i, j] = PPL_j(adapted_i) - PPL_j(base); negative = improvement.
    base_vec = np.array([base_scores[c] for c in order], dtype=np.float32)
    interference = mat - base_vec[None, :]

    out_dir = root / cfg["paths"]["runs_dir"] / "interference" / args.model / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "ppl_matrix.npy", mat)
    np.save(out_dir / "interference.npy", interference)
    (out_dir / "languages.json").write_text(json.dumps(order), encoding="utf-8")

    # Human-readable CSV.
    with (out_dir / "interference.csv").open("w", encoding="utf-8") as f:
        f.write("adapted\\evaluated," + ",".join(order) + "\n")
        for i, src in enumerate(order):
            row = [src] + ["" if np.isnan(x) else f"{x:.4f}" for x in interference[i]]
            f.write(",".join(row) + "\n")

    print(f"Wrote {out_dir}/interference.csv")
    print("Interpretation: diagonal = own-language gain; off-diagonal = interference.")
    print("Use analysis/analyze_subspace.py to test whether overlap predicts off-diagonal.")


if __name__ == "__main__":
    main()
