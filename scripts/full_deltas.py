#!/usr/bin/env python3
"""Extract per-module deltas from full-FT checkpoints: dW = W_ft - W_base.

Output: runs/ft_deltas/<model>/<lang>/seed<N>/<module>.npz  {layer: delta (d_out, d_in)}
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
LAYER_RE = re.compile(r"layers\.(\d+)")
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-id", required=True)
    ap.add_argument("--languages", nargs="*", default=["en", "hi", "sw"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    base_model = AutoModelForCausalLM.from_pretrained(args.base_id, torch_dtype=torch.bfloat16,
                                                      device_map="cpu")
    base_sd = {k: v.detach().float() for k, v in base_model.state_dict().items()}
    del base_model

    for lang in args.languages:
        for sd in args.seeds:
            ckpt_dir = ROOT / "runs" / "ft" / args.model / lang / f"seed{sd}"
            if not (ckpt_dir / "model.safetensors").exists():
                print(f"[skip] {lang}/seed{sd}: checkpoint missing")
                continue
            ft = load_file(str(ckpt_dir / "model.safetensors"))
            out = {}
            for k in base_sd:
                for mod in MODULES:
                    if k.endswith(f".{mod}.weight"):
                        m = LAYER_RE.search(k)
                        if not m:
                            continue
                        layer = int(m.group(1))
                        if k not in ft:
                            break
                        dW = (ft[k].float() - base_sd[k]).numpy().astype(np.float32)
                        out.setdefault(mod, {})[layer] = dW
            out_dir = ROOT / "runs" / "ft_deltas" / args.model / lang / f"seed{sd}"
            out_dir.mkdir(parents=True, exist_ok=True)
            for mod, d in out.items():
                np.savez_compressed(out_dir / f"{mod}.npz",
                                    **{str(li): v for li, v in d.items()})
            print(f"[saved] {lang}/seed{sd}: {len(out)} modules")


if __name__ == "__main__":
    main()
