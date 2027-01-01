"""CLI wrapper for prism_memory.eval.paraphrase."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from prism_memory.eval.paraphrase import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "data" / f"paraphrase_{args.split}.json"
    obj = build(args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, ensure_ascii=True, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "personas": len(obj["personas"]),
        "questions": sum(len(p["questions"]) for p in obj["personas"]),
    }, indent=2))


if __name__ == "__main__":
    main()
