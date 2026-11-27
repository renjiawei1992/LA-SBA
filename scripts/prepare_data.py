#!/usr/bin/env python3
"""Prepare a manifest for the LA-SBA corpora.

SCAFFOLD: this script does NOT download data (licenses differ per source).
Point `local_path` in configs/languages.yaml at your own copy, then run:

    python scripts/prepare_data.py --config configs/p1.yaml

It writes data/manifest.json with file paths, sizes, SHA-256, and a rough
token count. The training script reads the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml

# Token-boundary split detection: stem must contain train/valid/val/test as a
# word (underscore/hyphen/dot delimited), not as a substring ("interval" etc.).
_SPLIT_RE = re.compile(r"(?:^|[_.\-])(train|valid|val|test)(?:[_.\-]|$)")


def detect_split(stem: str) -> str:
    m = _SPLIT_RE.search(stem.lower())
    if not m:
        return "other"
    word = m.group(1)
    return {"val": "valid"}.get(word, word)


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_text_files(root: Path):
    exts = {".txt", ".jsonl", ".json"}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p1.yaml")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    langs = yaml.safe_load((root / cfg["languages_config"]).read_text(encoding="utf-8"))["languages"]

    manifest = {"phase": cfg["phase"], "languages": {}}
    missing = []

    for lang in langs:
        code = lang["code"]
        local = root / lang["local_path"]
        entry = {
            "name": lang["name"],
            "script": lang["script"],
            "family": lang["family"],
            "resource": lang["resource"],
            "heldout": lang.get("heldout", False),
            "token_budget": lang.get("token_budget", 0),
            "eval": lang["eval"],
            "files": [],
        }
        if not local.exists():
            missing.append(str(local))
            entry["status"] = "missing"
        else:
            total_bytes = 0
            for f in iter_text_files(local):
                size = f.stat().st_size
                total_bytes += size
                entry["files"].append(
                    {
                        "path": str(f.relative_to(root)),
                        "bytes": size,
                        "sha256": sha256(f),
                        "split": detect_split(f.stem),
                    }
                )
            # Rough proxy only: ~4 bytes/token for Latin scripts, worse for others.
            entry["approx_tokens"] = total_bytes // 4
            entry["status"] = "ok"

        manifest["languages"][code] = entry

    out = root / "data" / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {out}")
    if missing:
        print("\nMissing corpora (create these directories or edit configs/languages.yaml):")
        for m in missing:
            print(f"  - {m}")
        print("\nThis scaffold does not download data. Fetch each corpus under its own license.")
    else:
        print("All corpora present.")


if __name__ == "__main__":
    main()
