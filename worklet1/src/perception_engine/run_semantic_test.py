"""Run the PRISM Android Semantic Reasoner against synthetic interpreter data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Expected to run from the PRISM repository root.
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if SRC.exists():
    sys.path.insert(0, str(SRC))

from perception_engine.interpreters.android.semantic import (  # noqa: E402
    AndroidSemanticReasoner,
    ReasonerConfig,
)

DATA_PATH = ROOT / "data" / "synthetic_android_interpreter_outputs.json"
OUTPUT_PATH = ROOT / "synthetic_semantic_output.json"


def main() -> int:
    if not DATA_PATH.exists():
        print(f"Input file not found: {DATA_PATH}")
        return 1

    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    reasoner = AndroidSemanticReasoner(
        ReasonerConfig(
            model="qwen3.5:9b",
            ollama_url="http://localhost:11434",
            timeout_seconds=180,
            max_history_windows=10,
            retention_minutes=30,
            min_observations_for_reasoning=1,
        )
    )

    print("Sending synthetic Android observations to Qwen3.5 9B via Ollama...")
    result = reasoner.reason(
        payload["interpreter_outputs"],
        window_start=payload["window_start"],
        window_end=payload["window_end"],
    )

    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n===== FINAL SEMANTIC OUTPUT =====\n")
    print(json.dumps(result, indent=2))
    print(f"\nSaved output to: {OUTPUT_PATH}")
    print(f"Reasoning status: {reasoner.last_reasoning_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
