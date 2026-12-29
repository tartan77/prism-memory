"""Generate a fresh held-out synthetic question set (not used for tuning).

Uses the same independent generator as dev/test but a new seed and user IDs
(`<split>-*`).  The original dev/test files and their manifest hashes are left
untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from prism_memory.eval.dataset import make

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="newtest2")
    parser.add_argument("--personas", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2074)
    args = parser.parse_args()

    data = make(args.split, args.personas, args.seed)
    path = ROOT / "data" / f"{args.split}.json"
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    path.write_text(raw, encoding="utf-8")
    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[args.split] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "personas": args.personas,
        "questions": args.personas * 25,
        "seed": args.seed,
        "generator": "prism_memory.eval.dataset.make",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(path)
    print(manifest[args.split])


if __name__ == "__main__":
    main()
