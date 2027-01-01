"""Real BGE-small embeddings + MiniLM cross-encoder retrieval benchmark.

Runs the frozen offline protocol with the shared deterministic closed-option
answer rule and compares lexical retrieval with real dense/neural retrieval on
the full test split (or a user-supplied --limit for smoke runs).  This is a
retrieval/answer diagnostic, NOT the LLM Tier A benchmark and NOT an official
Tier A score.  The artifact records the exact scope and real model names.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from prism_memory.ledger.episodes import episodes
from prism_memory.retrieval.bge import CachedEmbedder, DEFAULT_EMBEDDER, DEFAULT_RERANKER, load_bge
from prism_memory.retrieval.search import rank, select_multi_memory
from prism_memory.eval.runner import answer_rule, commit, make_docs, sha, verify
from prism_memory.schema.models import Observation

SYSTEMS = {
    "bm25_lexical": ("bm25", False, False),
    "hybrid_lexical": ("hybrid", False, False),
    "prism_lexical": ("prism", False, False),
    "dense_bge": ("dense", True, False),
    "prism_bge_rerank": ("prism", True, True),
}


def run(split: str = "test", limit: int | None = None, out: Path | None = None,
        *, embedder_name: str = DEFAULT_EMBEDDER, reranker_name: str = DEFAULT_RERANKER) -> tuple[Path, dict]:
    path = verify(split)
    data = json.loads(path.read_text(encoding="utf-8"))
    t_load = time.perf_counter()
    model, reranker = load_bge(embedder_name, reranker_name)
    model = CachedEmbedder(model)
    load_s = time.perf_counter() - t_load
    run_id = f"retrieval-bge-{split}-{uuid.uuid4().hex[:10]}"
    results = []
    latency = defaultdict(list)
    started = time.time()
    for persona in data["personas"]:
        events = list({e["event_id"]: Observation.model_validate(e) for e in persona["events"]}.values())
        eps = episodes(events)
        questions = persona["questions"][:limit] if limit is not None else persona["questions"]
        for system, (mode, use_bge, use_rerank) in SYSTEMS.items():
            for q in questions:
                t0 = time.perf_counter()
                cut = datetime.fromisoformat(q["as_of"]) if q["as_of"] else None
                docs = make_docs(eps, mode, cut, q["context"])
                ranked, trace = rank(
                    q["query"], docs, mode, q["context"],
                    model if use_bge else None,
                    reranker if use_rerank else None,
                )
                selected = select_multi_memory(q["query"], ranked, 5) if mode == "prism" else ranked[:5]
                latency[system].append((time.perf_counter() - t0) * 1000.0)
                public = {k: q[k] for k in ("query", "context", "as_of", "options", "type")}
                pred = answer_rule(selected, public)
                # Retrieval metrics score approved memories only. Raw-evidence
                # fallback rows are retrieval-only context and must not inflate
                # precision/recall as if they were approved memories.
                grounded = [d for d in selected if not d.get("fallback")]
                relevant = set(q["predicates"]) if q["type"] != "unanswerable" else set()
                hit = {d["group"] for d in grounded} & relevant
                first = next((i for i, d in enumerate(grounded, 1) if d["group"] in relevant), None)
                results.append({
                    "system": system, "mode": mode, "persona": persona["user_id"],
                    "question_id": q["id"], "type": q["type"], "expected": q["answer"],
                    "answer": pred, "correct": pred == q["answer"], "returned": len(grounded),
                    "raw_fallback_returned": len(selected) - len(grounded),
                    "relevant_groups": len(relevant), "hits": len(hit),
                    "precision": len(hit) / len(grounded) if grounded else 0.0,
                    "fixed_precision": len(hit) / 5.0,
                    "max_fixed_precision": min(len(relevant), 5) / 5.0,
                    "recall": len(hit) / len(relevant) if relevant else None,
                    "mrr": 1.0 / first if first else 0.0,
                    "retrieved_ids": [d["id"] for d in grounded],
                    "reference_valid": all(bool(d["evidence"]) for d in grounded),
                    "reranker_used": bool(trace.get("reranker")),
                    "backend": trace.get("backend"),
                })
    metrics = {}
    for system in SYSTEMS:
        rows = [x for x in results if x["system"] == system]
        current = [x for x in rows if x["type"] == "current"]
        rel = [x for x in rows if x["relevant_groups"]]
        p = statistics.mean(x["precision"] for x in rel)
        rec = statistics.mean(x["recall"] for x in rel)
        lat = latency[system]
        metrics[system] = {
            "questions": len(rows),
            "accuracy": round(statistics.mean(x["correct"] for x in rows), 6),
            "current_questions": len(current),
            "current_accuracy": round(statistics.mean(x["correct"] for x in current), 6),
            "precision_at_5": round(p, 6),
            "fixed_precision_at_5": round(statistics.mean(x["fixed_precision"] for x in rel), 6),
            "max_fixed_precision": round(statistics.mean(x["max_fixed_precision"] for x in rel), 6),
            "recall_at_5": round(rec, 6),
            "f1": round(2 * p * rec / (p + rec) if (p + rec) else 0.0, 6),
            "mrr": round(statistics.mean(x["mrr"] for x in rel), 6),
            "mean_returned": round(statistics.mean(x["returned"] for x in rows), 4),
            "raw_fallback_returned_mean": round(statistics.mean(x.get("raw_fallback_returned", 0) for x in rows), 4),
            "grounded_retrieval_only": True,
            "reference_nonempty": round(statistics.mean(x["reference_valid"] for x in rows), 6),
            "query_p50_ms": round(float(np.percentile(lat, 50)), 3),
            "query_p95_ms": round(float(np.percentile(lat, 95)), 3),
            "reranker_used_rate": round(statistics.mean(x["reranker_used"] for x in rows), 6),
        }
    by_type = {}
    for qtype in sorted({r["type"] for r in results}):
        by_type[qtype] = {
            "count": sum(1 for r in results if r["system"] == "prism_bge_rerank" and r["type"] == qtype),
            "prism_lexical": round(statistics.mean(r["correct"] for r in results if r["system"] == "prism_lexical" and r["type"] == qtype), 6),
            "prism_bge_rerank": round(statistics.mean(r["correct"] for r in results if r["system"] == "prism_bge_rerank" and r["type"] == qtype), 6),
        }
    obj = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit(),
        "dataset_hash": sha(path),
        "hardware": {"platform": platform.platform(), "cpu_count": __import__("os").cpu_count(), "python": sys.version},
        "models": {"embedder": embedder_name, "reranker": reranker_name, "reranker_applied_to": ["prism_bge_rerank"]},
        "scope": "retrieval/answer diagnostic on frozen offline protocol with shared deterministic answer rule; not LLM Tier A",
        "split": split,
        "limit_per_persona": limit,
        "complete_full_300": len({r["question_id"] for r in results}) == 300 and limit is None,
        "official_comparison": False,
        "model_load_s": round(load_s, 3),
        "metrics": metrics,
        "by_type": by_type,
        "elapsed_s": round(time.time() - started, 2),
        "rows": results,
    }
    out_path = out or (ROOT / "results" / f"{run_id}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return out_path, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out, obj = run(args.split, args.limit, Path(args.out) if args.out else None)
    print(json.dumps({k: v for k, v in obj.items() if k != "rows"}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
