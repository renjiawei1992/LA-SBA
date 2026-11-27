#!/usr/bin/env python3
"""Evaluate per-language perplexity (and optionally FLORES) for a base model
with or without a LoRA adapter.

SCAFFOLD: FLORES loading is left as a TODO. Perplexity path works on plain text.

Usage:
    python scripts/eval_lm.py --config configs/p1.yaml --model llama-3.1-8b \
        --language sw --text-file data/raw/sw/valid.txt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def perplexity(model, tokenizer, text_file: Path, max_len: int = 2048,
               max_chunks: int = 0) -> float:
    """Chunked, token-weighted PPL; max_chunks caps the number of windows (0 = all)."""
    text = text_file.read_text(encoding="utf-8", errors="ignore")
    # Tokenize in slices to stay under the model's max sequence length.
    parts = []
    for i in range(0, len(text), max_len * 4):  # ~4 chars/token
        parts.append(tokenizer(text[i : i + max_len * 4], return_tensors="pt",
                               return_attention_mask=False)["input_ids"][0])
    ids = torch.cat(parts) if parts else torch.tensor([], dtype=torch.long)
    dev = next(model.parameters()).device
    total_nll, total_n = 0.0, 0
    n_chunks = 0
    for i in range(0, max(len(ids) - 1, 1), max_len):
        if max_chunks and n_chunks >= max_chunks:
            break
        chunk = ids[i : i + max_len].unsqueeze(0).to(dev)
        if chunk.size(1) < 2:
            continue
        out = model(input_ids=chunk, labels=chunk)
        n = chunk.size(1) - 1
        total_nll += out.loss.item() * n
        total_n += n
        n_chunks += 1
    return float(math.exp(total_nll / total_n)) if total_n else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--language", required=True)
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (optional)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    models = {m["key"]: m for m in yaml.safe_load((root / cfg["models_config"]).read_text(encoding="utf-8"))["models"]}
    mc = models[args.model]

    tokenizer = AutoTokenizer.from_pretrained(mc["hf_id"], use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        mc["hf_id"], torch_dtype=torch.bfloat16, device_map=mc.get("device_map", "auto")
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    ppl = perplexity(model, tokenizer, root / args.text_file)
    rec = {"model": args.model, "language": args.language, "adapter": args.adapter, "ppl": ppl}
    print(json.dumps(rec, ensure_ascii=False))

    log_dir = root / cfg["paths"]["runs_dir"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "eval_lm.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
