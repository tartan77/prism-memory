"""Measure a local small model through the FastAPI action endpoint.

Seeds each held-out persona with its train-only store (same split as
``eval-persona-actions``), serves ``POST /v1/agent/predict-action`` with
``strategy='direct'`` and records real HTTP-path accuracy and latency.  This is
a bounded smoke benchmark over the first ``--limit-per-persona`` held-out rows
per persona unless ``--limit-per-persona`` is omitted (full 192 rows can take
about an hour on CPU with qwen3:0.6b).  No reply text is requested or scored.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
from prism_memory.api.app import create_app
from prism_memory.eval.persona_action_eval import _seed_store, _situation, heldout_split
from prism_memory.eval.personas4 import ACTIONS, generate_personas4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen3:0.6b"))
    ap.add_argument("--limit-per-persona", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results" / "persona_action_fastapi_qwen3_06b_smoke.json"))
    args = ap.parse_args()
    os.environ["LLM_MODEL"] = args.model
    data = generate_personas4()
    rows = []
    for persona in data["personas"]:
        pid = persona["user_id"]
        split = heldout_split(persona)
        test_rows = split["test_interactions"][: max(0, args.limit_per_persona)] if args.limit_per_persona is not None else split["test_interactions"]
        store = _seed_store(split)
        token = "fastapi-smoke-" + pid
        os.environ["PRISM_CLIENT_TOKENS"] = json.dumps({token: {"user_id": pid, "role": "owner", "scopes": ["general"], "sensitivities": ["general"]}})
        try:
            app = create_app(store)
            with TestClient(app) as client:
                for row in test_rows:
                    situation = _situation(row)
                    body = {"user_id": pid, "strategy": "direct", **situation}
                    t0 = time.perf_counter()
                    resp = client.post("/v1/agent/predict-action", headers={"Authorization": "Bearer " + token}, json=body)
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    d = resp.json()
                    predicted = d.get("action")
                    rows.append({
                        "id": f"{row.get('timestamp','')}#{row.get('event_index')}",
                        "user_id": pid,
                        "relationship": row["relationship"],
                        "expected_action": row["action"],
                        "predicted_action": predicted,
                        "correct": predicted == row["action"] and predicted in ACTIONS,
                        "mode": d.get("mode"),
                        "fallback_reason": d.get("fallback_reason"),
                        "model": d.get("model"),
                        "authorization_ok": d.get("authorization") == "not_determined_by_memory",
                        "action_only": "reply_as_persona" not in d,
                        "internal_latency_ms": d.get("latency_ms"),
                        "http_wall_ms": wall_ms,
                    })
                    print(json.dumps({k: rows[-1][k] for k in ("user_id", "expected_action", "predicted_action", "correct", "http_wall_ms")}), flush=True)
        finally:
            store.close()
    lat = [r["http_wall_ms"] for r in rows]
    internal = [r["internal_latency_ms"] for r in rows if r.get("internal_latency_ms") is not None]
    result = {
        "schema": "prism.persona_action_fastapi_eval.v1",
        "scope": "bounded held-out rows through FastAPI TestClient (in-process HTTP), action prediction only",
        "complete_full_192": len(rows) == 192,
        "limit_per_persona": args.limit_per_persona,
        "rows_total": len(rows),
        "expected_full_total": 192,
        "model": args.model,
        "split": "chronological_70_30_train_only_store",
        "hardware": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "metrics": {
            "action_accuracy": round(statistics.mean(r["correct"] for r in rows), 6) if rows else None,
            "fallback_rate": round(statistics.mean(r.get("mode") != "llm_direct" for r in rows), 6) if rows else None,
            "authorization_invariant_rate": round(statistics.mean(r["authorization_ok"] for r in rows), 6) if rows else None,
            "action_only_scope_rate": round(statistics.mean(r["action_only"] for r in rows), 6) if rows else None,
            "http_wall_ms": {"p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2), "mean": round(statistics.mean(lat), 2)},
            "internal_latency_ms": {"p50": round(float(np.percentile(internal, 50)), 2), "p95": round(float(np.percentile(internal, 95)), 2)} if internal else None,
        },
        "comparison_note": "Direct full 192-row artifact is results/persona_action_eval_qwen3_06b_full.json; this smoke verifies the FastAPI route and measures its added latency on a bounded slice.",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    return result


if __name__ == "__main__":
    main()
