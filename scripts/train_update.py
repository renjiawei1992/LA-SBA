#!/usr/bin/env python3
"""Train one LoRA update per language (the "update generator" in P1).

SCAFFOLD: dataset loading is intentionally simple (plain text / JSONL).
Adapt `TextCorpus` to your data layout before a full run.

Usage:
    python scripts/train_update.py --config configs/p1.yaml --model llama-3.1-8b
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

# Set BEFORE torch import: lets the CUDA allocator split large reserved
# segments, avoiding the eval-cache fragmentation that caused the M1 OOMs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

try:
    from peft import LoraConfig, get_peft_model
except ImportError as e:  # pragma: no cover
    raise SystemExit("pip install peft") from e

try:  # same-directory helper for the smoke PPL check
    from eval_lm import perplexity
except ImportError:  # pragma: no cover
    perplexity = None


class TextCorpus(Dataset):
    """Minimal line/JSONL corpus. TODO: replace with your tokenized dataset."""

    def __init__(self, files, tokenizer, max_seq_len: int):
        self.samples = []
        for fp in files:
            p = Path(fp)
            if p.suffix == ".jsonl":
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("content") or ""
                    if text:
                        self.samples.append(text)
            else:
                text = p.read_text(encoding="utf-8", errors="ignore")
                # Chunk long documents into rough windows.
                for i in range(0, len(text), max_seq_len * 4):
                    chunk = text[i : i + max_seq_len * 4]
                    if chunk.strip():
                        self.samples.append(chunk)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.samples[idx],
            truncation=True,
            max_length=self.max_seq_len,
            padding=False,
            return_tensors=None,
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc


class MixDataset(Dataset):
    """Interleave a second dataset at a fixed sample ratio (english replay).

    Every k-th sample (k = round(1/en_ratio)) is drawn from ds_en; the rest
    from ds_main. Deterministic index mapping — no RNG in the dataset, so the
    DataLoader's seeded shuffle stays the only source of order variation.
    """

    def __init__(self, ds_main, ds_en, en_ratio: float):
        assert 0.0 < en_ratio < 1.0
        self.ds_main, self.ds_en = ds_main, ds_en
        self.k = max(2, round(1.0 / en_ratio))
        self.n = len(ds_main) + len(ds_main) // (self.k - 1)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if (idx + 1) % self.k == 0:
            return self.ds_en[idx % len(self.ds_en)]
        main_idx = idx - (idx + 1) // self.k
        return self.ds_main[main_idx % len(self.ds_main)]


def collate(batch, pad_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attn = [], [], []
    for x in batch:
        n = len(x["input_ids"])
        pad = max_len - n
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    ap.add_argument("--model", required=True, help="key in configs/models.yaml")
    ap.add_argument("--languages", nargs="*", default=None, help="subset of language codes")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="override cfg.update.max_tokens_per_language (smoke runs)")
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--num-workers", type=int, default=None,
                    help="override cfg.update.num_workers (0 = inline tokenization)")
    ap.add_argument("--eval-file", default=None,
                    help="optional validation text file for a before/after PPL check")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    models = {m["key"]: m for m in yaml.safe_load((root / cfg["models_config"]).read_text(encoding="utf-8"))["models"]}
    langs = yaml.safe_load((root / cfg["languages_config"]).read_text(encoding="utf-8"))["languages"]
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))

    if args.model not in models:
        raise SystemExit(f"unknown model key: {args.model}")
    model_cfg = models[args.model]
    todo = [l for l in langs if not l.get("heldout") and (args.languages is None or l["code"] in args.languages)]

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["hf_id"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for lang in todo:
        code = lang["code"]
        entry = manifest["languages"].get(code, {})
        if entry.get("status") != "ok":
            print(f"[skip] {code}: corpus missing (see data/manifest.json)")
            continue

        # Train on the train split ONLY — valid/test must never enter training.
        files = [str(root / f["path"]) for f in entry["files"] if f.get("split") == "train"]
        if not files:
            print(f"[skip] {code}: no train-split files in manifest")
            continue
        ds = TextCorpus(files, tokenizer, cfg["update"]["max_seq_len"])
        if len(ds) == 0:
            print(f"[skip] {code}: train corpus is empty")
            continue

        # English replay: mix 20% EN samples into non-EN training (plan 2.1).
        replay = cfg["update"].get("english_replay", 0.0)
        if code != "en" and replay > 0:
            en_entry = manifest["languages"].get("en", {})
            en_files = [str(root / f["path"]) for f in en_entry.get("files", [])
                        if f.get("split") == "train"]
            ds_en = TextCorpus(en_files, tokenizer, cfg["update"]["max_seq_len"])
            if len(ds_en) > 0:
                ds = MixDataset(ds, ds_en, replay)
            else:
                print(f"[warn] {code}: EN replay requested but EN train corpus empty; skipping")

        dl = DataLoader(
            ds,
            batch_size=cfg["update"]["batch_size"],
            shuffle=True,
            num_workers=args.num_workers if args.num_workers is not None
            else cfg["update"].get("num_workers", 2),
            collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
        )

        # --- reproducibility: seed every RNG the run touches ---
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["hf_id"], torch_dtype=torch.bfloat16, device_map=model_cfg.get("device_map", "auto")
        )
        dev = next(model.parameters()).device

        # --- before-training PPL (smoke check; skipped if no eval file) ---
        valid_files = [root / f["path"] for f in entry["files"] if f.get("split") == "valid"]
        eval_file = (
            Path(args.eval_file) if args.eval_file
            else (valid_files[0] if valid_files else root / "data" / "raw" / code / "valid.txt")
        )
        ppl_before = None
        if perplexity is not None and eval_file.exists():
            model.eval()
            ppl_before = perplexity(model, tokenizer, eval_file, cfg["update"]["max_seq_len"],
                                    cfg["eval"].get("max_eval_chunks", 200))
            torch.cuda.empty_cache()  # free eval caches before training

        lora_cfg = LoraConfig(
            r=cfg["update"]["r"],
            lora_alpha=cfg["update"]["alpha"],
            lora_dropout=cfg["update"]["dropout"],
            target_modules=cfg["update"]["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if cfg["update"].get("gradient_checkpointing"):
            # Recompute activations in backward: batch 4 x 2048 on an 8B model
            # otherwise needs ~45 GB (large MLP intermediate sizes).
            model.gradient_checkpointing_enable()
        model.print_trainable_parameters()

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg["update"]["lr"],
            weight_decay=cfg["update"]["weight_decay"],
        )

        # --- token budget + cosine schedule (warmup 3%, per plan) ---
        # Per-language budget: CLI override > languages.yaml token_budget >
        # global update.max_tokens_per_language.
        max_tokens = args.max_tokens if args.max_tokens is not None \
            else (entry.get("token_budget") or cfg["update"].get("max_tokens_per_language", 0))
        # Measure the real fill factor (real tokens vs batch*seq) on one batch so
        # the schedule length matches the token budget instead of the padded size.
        probe = next(iter(dl))
        fill = probe["attention_mask"].sum().item() / probe["attention_mask"].numel()
        tokens_per_step = cfg["update"]["batch_size"] * cfg["update"]["max_seq_len"] * max(fill, 0.1)
        if max_tokens:
            n_opt_steps = max(1, round(max_tokens / tokens_per_step / cfg["update"]["grad_accum"]))
        else:
            n_opt_steps = (len(dl) * cfg["update"]["epochs"] + cfg["update"]["grad_accum"] - 1) // cfg["update"]["grad_accum"]
        sched = get_cosine_schedule_with_warmup(
            opt,
            num_warmup_steps=max(1, int(n_opt_steps * cfg["update"]["warmup_ratio"])),
            num_training_steps=n_opt_steps,
        )

        model.train()
        t0 = time.time()
        step = 0
        tokens_seen = 0
        opt_steps_taken = 0
        budget_hit = False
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
        # Flush a final partial accumulation window instead of dropping it.
        if step % cfg["update"]["grad_accum"] != 0:
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_steps_taken += 1
        gpu_hours = (time.time() - t0) / 3600

        # --- after-training PPL on the same eval file ---
        ppl_after = None
        if perplexity is not None and eval_file.exists():
            model.eval()
            ppl_after = perplexity(model, tokenizer, eval_file, cfg["update"]["max_seq_len"],
                                   cfg["eval"].get("max_eval_chunks", 200))

        # Per-seed subdir: H1 stability analysis needs every seed's delta.
        out_dir = root / cfg["paths"]["runs_dir"] / "adapters" / args.model / code / f"seed{args.seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)

        rec = {
            "run_id": f"{args.model}-{code}-seed{args.seed}",
            "phase": cfg["phase"],
            "model": args.model,
            "language": code,
            "seed": args.seed,
            "method": f"lora_r{cfg['update']['r']}",
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "gpu_hours": gpu_hours,
            "tokens": tokens_seen,
            "opt_steps": opt_steps_taken,
            "eval_file": str(eval_file.relative_to(root)) if eval_file.exists() else None,
            "ppl_before": ppl_before,
            "ppl_after": ppl_after,
            "budget_hit": budget_hit,
            "adapter_path": str(out_dir.relative_to(root)),
        }
        log_dir = root / cfg["paths"]["runs_dir"] / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "train_update.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[done] {code}: {rec['trainable_params']:,} params, {gpu_hours:.2f} GPU-h, "
              f"{tokens_seen:,} tokens, PPL {ppl_before} -> {ppl_after}")

        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
