#!/usr/bin/env python3
"""Full fine-tuning per language on Llama-3.2-1B (P2 robustness experiment).

Trains ALL parameters (no LoRA) with the same budget/schedule/replay as P1,
saves the checkpoint; scripts/full_deltas.py then extracts per-module deltas
for the identifiability and LAPE-alignment analyses.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_update import TextCorpus, MixDataset, collate  # noqa: E402

try:
    from eval_lm import perplexity
except ImportError:  # pragma: no cover
    perplexity = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True, help="key in configs/models.yaml")
    ap.add_argument("--languages", nargs="*", default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5.0e-5, help="full-FT learning rate")
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="override cfg.update.weight_decay (basin-sharpening experiments)")
    ap.add_argument("--ckpt-suffix", default="",
                    help="appended to the checkpoint dir name (variant experiments)")
    ap.add_argument("--eval-file", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    models = {m["key"]: m for m in yaml.safe_load((root / cfg["models_config"]).read_text(encoding="utf-8"))["models"]}
    langs = yaml.safe_load((root / cfg["languages_config"]).read_text(encoding="utf-8"))["languages"]
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))

    model_cfg = models[args.model]
    todo = [l for l in langs if not l.get("heldout") and (args.languages is None or l["code"] in args.languages)]

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["hf_id"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for lang in todo:
        code = lang["code"]
        entry = manifest["languages"].get(code, {})
        if entry.get("status") != "ok":
            print(f"[skip] {code}: corpus missing")
            continue
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        files = [str(root / f["path"]) for f in entry["files"] if f.get("split") == "train"]
        if not files:
            print(f"[skip] {code}: no train files")
            continue
        ds = TextCorpus(files, tokenizer, cfg["update"]["max_seq_len"])
        if len(ds) == 0:
            print(f"[skip] {code}: empty corpus")
            continue
        replay = cfg["update"].get("english_replay", 0.0)
        if code != "en" and replay > 0:
            en_entry = manifest["languages"].get("en", {})
            en_files = [str(root / f["path"]) for f in en_entry.get("files", []) if f.get("split") == "train"]
            ds_en = TextCorpus(en_files, tokenizer, cfg["update"]["max_seq_len"])
            if len(ds_en) > 0:
                ds = MixDataset(ds, ds_en, replay)
        dl = DataLoader(ds, batch_size=cfg["update"]["batch_size"], shuffle=True,
                        num_workers=cfg["update"].get("num_workers", 2),
                        collate_fn=lambda b: collate(b, tokenizer.pad_token_id))

        valid_files = [root / f["path"] for f in entry["files"] if f.get("split") == "valid"]
        eval_file = Path(args.eval_file) if args.eval_file else (valid_files[0] if valid_files else None)
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["hf_id"], torch_dtype=torch.bfloat16, device_map=model_cfg.get("device_map", "auto"))
        dev = next(model.parameters()).device
        ppl_before = None
        if perplexity is not None and eval_file and eval_file.exists():
            model.eval()
            ppl_before = perplexity(model, tokenizer, eval_file, cfg["update"]["max_seq_len"],
                                    cfg["eval"].get("max_eval_chunks", 200))
            torch.cuda.empty_cache()
        if cfg["update"].get("gradient_checkpointing"):
            model.gradient_checkpointing_enable()
        model.train()

        wd = args.weight_decay if args.weight_decay is not None else cfg["update"]["weight_decay"]
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd)
        max_tokens = args.max_tokens if args.max_tokens is not None \
            else (entry.get("token_budget") or cfg["update"].get("max_tokens_per_language", 0))
        probe = next(iter(dl))
        fill = probe["attention_mask"].sum().item() / probe["attention_mask"].numel()
        tokens_per_step = cfg["update"]["batch_size"] * cfg["update"]["max_seq_len"] * max(fill, 0.1)
        if max_tokens:
            n_opt_steps = max(1, round(max_tokens / tokens_per_step / cfg["update"]["grad_accum"]))
        else:
            n_opt_steps = (len(dl) * cfg["update"]["epochs"] + cfg["update"]["grad_accum"] - 1) // cfg["update"]["grad_accum"]
        sched = get_cosine_schedule_with_warmup(
            opt, num_warmup_steps=max(1, int(n_opt_steps * cfg["update"]["warmup_ratio"])),
            num_training_steps=n_opt_steps)

        t0 = time.time()
        step, tokens_seen, opt_steps_taken, budget_hit = 0, 0, 0, False
        for epoch in range(cfg["update"]["epochs"]):
            for batch in dl:
                batch = {k: v.to(dev) for k, v in batch.items()}
                out = model(**batch)
                loss = out.loss / cfg["update"]["grad_accum"]
                loss.backward()
                tokens_seen += int(batch["attention_mask"].sum().item())
                if (step + 1) % cfg["update"]["grad_accum"] == 0:
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    opt_steps_taken += 1
                step += 1
                if max_tokens and tokens_seen >= max_tokens:
                    budget_hit = True
                    break
            if budget_hit:
                break
        if step % cfg["update"]["grad_accum"] != 0:
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); opt_steps_taken += 1
        gpu_hours = (time.time() - t0) / 3600

        ppl_after = None
        if perplexity is not None and eval_file and eval_file.exists():
            model.eval()
            ppl_after = perplexity(model, tokenizer, eval_file, cfg["update"]["max_seq_len"],
                                   cfg["eval"].get("max_eval_chunks", 200))

        out_dir = root / cfg["paths"]["runs_dir"] / "ft" / args.model / code / f"seed{args.seed}{args.ckpt_suffix}"
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)

        rec = {"run_id": f"{args.model}-{code}-ft-seed{args.seed}", "phase": "P2",
               "model": args.model, "language": code, "seed": args.seed,
               "method": "full_ft", "trainable_params": sum(p.numel() for p in model.parameters()),
               "gpu_hours": gpu_hours, "tokens": tokens_seen, "opt_steps": opt_steps_taken,
               "lr": args.lr, "eval_file": str(eval_file.relative_to(root)) if eval_file and eval_file.exists() else None,
               "ppl_before": ppl_before, "ppl_after": ppl_after, "budget_hit": budget_hit,
               "ckpt_path": str(out_dir.relative_to(root))}
        log_dir = root / cfg["paths"]["runs_dir"] / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "train_full_ft.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[done] {code}: {gpu_hours:.2f} GPU-h, {tokens_seen:,} tokens, "
              f"PPL {ppl_before} -> {ppl_after}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
