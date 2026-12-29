"""Rule-hard paraphrase challenge on dev free-text queries.

Compares, on the same paraphrased questions and the same PRISM memory docs:
  rules_lexical        deterministic lexical retrieval + deterministic answer rule
  rules_bge            real BGE-small + MiniLM retrieval + deterministic answer rule
  rag_lexical_llm      lexical retrieval + local small-model answerer
  rag_bge_llm          BGE-small + MiniLM retrieval + local small-model answerer
  small_model_no_rag   local small-model answerer with no memory
  langgraph_bge_agent  compiled LangGraph retrieve/rules/llm/finalize agent

No fabricated numbers.  The runner writes a checkpoint after each row so a
long CPU run can resume without repeating real model calls.  Dev only; never
touches the frozen test protocol or protected artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from prism_memory.eval.runner import ABSTAIN, answer_rule, commit, llm_answer, make_docs
from prism_memory.ledger.episodes import episodes
from prism_memory.llm.client import Client
from prism_memory.retrieval.search import rank, select_multi_memory
from prism_memory.schema.models import Observation

SYSTEMS = [
    "rules_lexical",
    "rules_bge",
    "rag_lexical_llm",
    "rag_bge_llm",
    "small_model_no_rag",
    "langgraph_bge_agent",
]
LLM_SYSTEMS = {"rag_lexical_llm", "rag_bge_llm", "small_model_no_rag", "langgraph_bge_agent"}


def norm(value) -> str:
    s = "" if value is None else str(value)
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*\|\s*", " | ", s)
    return s


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pct(values, fn, default=0.0):
    return round(float(fn(values)) if values else default, 6)


def _p95(values):
    return round(float(np.percentile(values, 95)), 3) if values else 0.0


def _p50(values):
    return round(float(np.percentile(values, 50)), 3) if values else 0.0


def _metrics(rows: list[dict], system: str) -> dict:
    r = [x for x in rows if x["system"] == system]
    n = len(r)
    if not n:
        return {"questions": 0}
    by_type = {}
    for qtype in sorted({x["type"] for x in r}):
        vals = [x for x in r if x["type"] == qtype]
        by_type[qtype] = {
            "count": len(vals),
            "accuracy": round(sum(1 for x in vals if x["correct"]) / len(vals), 6),
        }
    by_persona = {}
    for pid in sorted({x["persona"] for x in r}):
        vals = [x for x in r if x["persona"] == pid]
        by_persona[pid] = {
            "count": len(vals),
            "accuracy": round(sum(1 for x in vals if x["correct"]) / len(vals), 6),
        }
    lat = [float(x.get("latency_ms") or 0.0) for x in r]
    ret = [float(x.get("retrieval_ms") or 0.0) for x in r]
    out = {
        "questions": n,
        "accuracy": round(sum(1 for x in r if x["correct"]) / n, 6),
        "correct": sum(1 for x in r if x["correct"]),
        "answer_in_options_rate": round(sum(1 for x in r if x.get("answer_in_options")) / n, 6),
        "abstain_rate": round(sum(1 for x in r if norm(x.get("answer")) == norm(ABSTAIN)) / n, 6),
        "mean_grounded_returned": round(statistics.mean(x.get("returned_grounded", 0) for x in r), 3),
        "mean_raw_fallback_returned": round(statistics.mean(x.get("returned_raw_fallback", 0) for x in r), 3),
        "by_type": by_type,
        "by_persona": by_persona,
        "latency_ms": {"p50": _p50(lat), "p95": _p95(lat), "mean": round(statistics.mean(lat), 3)},
        "retrieval_ms": {"p50": _p50(ret), "p95": _p95(ret), "mean": round(statistics.mean(ret), 3)},
        "llm_calls": sum(int(x.get("llm_calls") or 0) for x in r),
        "llm_tokens": sum(int(x.get("llm_tokens") or 0) for x in r),
    }
    if system == "langgraph_bge_agent":
        out["fallback_rate"] = round(sum(1 for x in r if x.get("mode") != "llm_agent") / n, 6)
        out["evidence_valid_rate"] = round(sum(1 for x in r if x.get("evidence_valid")) / n, 6)
        out["fallback_reasons"] = dict(sorted(
            {k: sum(1 for x in r if (x.get("fallback_reason") or "none") == k)
             for k in {x.get("fallback_reason") or "none" for x in r}}.items()
        ))
    return out


def run(data_path: Path, out_path: Path, checkpoint_path: Path, *,
        limit_personas: int | None = None, limit_questions: int | None = None,
        systems: list[str] | None = None, force: bool = False,
        skip_llm: bool = False) -> tuple[Path, dict]:
    systems = [s for s in (systems or SYSTEMS) if s in SYSTEMS]
    if skip_llm:
        systems = [s for s in systems if s not in LLM_SYSTEMS]
    data = json.loads(data_path.read_text(encoding="utf-8"))
    personas = data["personas"][:limit_personas] if limit_personas is not None else data["personas"]
    total_questions = sum(len(p["questions"][:limit_questions] if limit_questions is not None else p["questions"]) for p in personas)

    embedder = reranker = None
    need_bge = any(s in ("rules_bge", "rag_bge_llm", "langgraph_bge_agent") for s in systems)
    if need_bge:
        from prism_memory.retrieval.bge import CachedEmbedder, DEFAULT_EMBEDDER, DEFAULT_RERANKER, load_bge
        model, reranker = load_bge(DEFAULT_EMBEDDER, DEFAULT_RERANKER)
        embedder = CachedEmbedder(model)
    else:
        DEFAULT_EMBEDDER = DEFAULT_RERANKER = None

    client = None
    if any(s in LLM_SYSTEMS for s in systems):
        client = Client()
        if not client.model:
            raise RuntimeError("LLM_MODEL must be set for LLM systems; use --skip-llm for rules-only")
        # fail early if the model endpoint is unavailable
        client.chat([{"role": "user", "content": "Return JSON {\"ok\":true}"}])

    agent_available = False
    if "langgraph_bge_agent" in systems:
        from prism_memory.agentic.qa_langgraph import qa_langgraph_available, run_langgraph_qa_agent
        agent_available = qa_langgraph_available()
        if not agent_available:
            raise RuntimeError("langgraph is not installed; install it or omit langgraph_bge_agent")

    rows = []
    if checkpoint_path.exists() and not force:
        try:
            rows = json.loads(checkpoint_path.read_text(encoding="utf-8")).get("rows", [])
        except Exception:
            rows = []
    by_key = {(r["system"], r["persona"], r["question_id"]): r for r in rows}
    caches = {s: {} for s in systems}
    started = time.time()

    def write_checkpoint():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(json.dumps({"rows": list(by_key.values())}, ensure_ascii=True), encoding="utf-8")

    for persona in personas:
        events = {e["event_id"]: Observation.model_validate(e) for e in persona["events"]}
        eps = episodes(list(events.values()))
        questions = persona["questions"][:limit_questions] if limit_questions is not None else persona["questions"]
        for q in questions:
            public = {k: q[k] for k in ("query", "context", "as_of", "options", "type")}
            cut = datetime.fromisoformat(q["as_of"]) if q["as_of"] else None
            docs = make_docs(eps, "prism", cut, q["context"])

            t0 = time.perf_counter()
            ranked_lex, trace_lex = rank(q["query"], docs, "prism", q["context"])
            selected_lex = select_multi_memory(q["query"], ranked_lex, 5)
            lex_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if trace_lex.get("backend") is None:
                trace_lex["backend"] = "tfidf_lexical_fallback"

            if need_bge:
                t0 = time.perf_counter()
                ranked_bge, trace_bge = rank(
                    q["query"], docs, "prism", q["context"], embedder, reranker,
                )
                selected_bge = select_multi_memory(q["query"], ranked_bge, 5)
                bge_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            else:
                selected_bge = []
                trace_bge = {}
                bge_ms = 0.0

            def base_row(system, selected, retrieval_ms, trace, answer, *, latency_ms=0.0,
                         calls=0, tokens=0, mode=None, fallback_reason=None,
                         evidence=None, evidence_valid=None):
                grounded = [d for d in selected if not d.get("fallback")]
                raw_fb = [d for d in selected if d.get("fallback")]
                options_norm = {norm(o) for o in q["options"]}
                key = (system, persona["user_id"], q["id"])
                if key in by_key and not force:
                    return None
                row = {
                    "system": system,
                    "persona": persona["user_id"],
                    "question_id": q["id"],
                    "type": q["type"],
                    "query": q["query"],
                    "expected": q["answer"],
                    "options": q["options"],
                    "answer": answer,
                    "correct": norm(answer) == norm(q["answer"]),
                    "answer_in_options": norm(answer) in options_norm,
                    "returned_grounded": len(grounded),
                    "returned_raw_fallback": len(raw_fb),
                    "retrieved_ids": [d["id"] for d in grounded],
                    "retrieval_ms": retrieval_ms,
                    "latency_ms": round(latency_ms, 3),
                    "llm_calls": calls,
                    "llm_tokens": tokens,
                    "backend": trace.get("backend"),
                    "reranker_used": bool(trace.get("reranker")),
                }
                if mode is not None:
                    row["mode"] = mode
                if fallback_reason is not None:
                    row["fallback_reason"] = fallback_reason
                if evidence is not None:
                    row["evidence"] = list(evidence)
                if evidence_valid is not None:
                    row["evidence_valid"] = bool(evidence_valid)
                return row

            # Rule systems
            if "rules_lexical" in systems:
                row = base_row("rules_lexical", selected_lex, lex_ms, trace_lex,
                               answer_rule(selected_lex, public))
                if row is not None:
                    by_key[("rules_lexical", persona["user_id"], q["id"])] = row
                    write_checkpoint()
            if "rules_bge" in systems and need_bge:
                row = base_row("rules_bge", selected_bge, bge_ms, trace_bge,
                               answer_rule(selected_bge, public))
                if row is not None:
                    by_key[("rules_bge", persona["user_id"], q["id"])] = row
                    write_checkpoint()

            # Real small-model systems
            if client is not None:
                for system, selected, rms, trace in (
                    ("rag_lexical_llm", selected_lex, lex_ms, trace_lex),
                    ("rag_bge_llm", selected_bge if need_bge else selected_lex,
                     bge_ms if need_bge else lex_ms, trace_bge if need_bge else trace_lex),
                    ("small_model_no_rag", [], lex_ms, trace_lex),
                ):
                    if system not in systems:
                        continue
                    key = (system, persona["user_id"], q["id"])
                    if key in by_key and not force:
                        continue
                    calls0, tokens0 = client.calls, client.tokens
                    t0 = time.perf_counter()
                    pred = llm_answer(client, selected if system != "small_model_no_rag" else [],
                                      public, caches[system])
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    row = base_row(
                        system, selected, rms, trace, pred,
                        latency_ms=elapsed,
                        calls=client.calls - calls0,
                        tokens=client.tokens - tokens0,
                    )
                    if row is not None:
                        by_key[key] = row
                        write_checkpoint()

                if "langgraph_bge_agent" in systems:
                    key = ("langgraph_bge_agent", persona["user_id"], q["id"])
                    if key not in by_key or force:
                        selected = selected_bge if need_bge else selected_lex
                        rms = bge_ms if need_bge else lex_ms
                        trace = trace_bge if need_bge else trace_lex
                        calls0, tokens0 = client.calls, client.tokens
                        t0 = time.perf_counter()
                        res = run_langgraph_qa_agent(
                            client, public, docs,
                            model=embedder if need_bge else None,
                            reranker=reranker if need_bge else None,
                            k=5, cache=caches["langgraph_bge_agent"],
                        )
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        retrieved_ids = set(res.get("retrieved_ids") or [])
                        evidence = res.get("evidence") or []
                        evidence_valid = all(str(e) in retrieved_ids for e in evidence)
                        row = base_row(
                            "langgraph_bge_agent",
                            res.get("retrieved") or selected, rms, trace,
                            res.get("answer", ABSTAIN),
                            latency_ms=elapsed,
                            calls=client.calls - calls0,
                            tokens=client.tokens - tokens0,
                            mode=res.get("mode"),
                            fallback_reason=res.get("fallback_reason"),
                            evidence=evidence,
                            evidence_valid=evidence_valid,
                        )
                        if row is not None:
                            by_key[key] = row
                            write_checkpoint()

    rows = list(by_key.values())
    expected_rows = total_questions * len(systems)
    complete = len([r for r in rows if r["system"] in systems]) == expected_rows
    metrics = {s: _metrics(rows, s) for s in systems}
    if "rules_lexical" in metrics and metrics["rules_lexical"].get("questions"):
        base = metrics["rules_lexical"]["accuracy"]
        for s in systems:
            if metrics.get(s, {}).get("questions"):
                metrics[s]["delta_vs_rules_lexical_pp"] = round((metrics[s]["accuracy"] - base) * 100.0, 3)
    artifact = {
        "run_id": f"paraphrase-challenge-{uuid.uuid4().hex[:10]}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit(),
        "dataset_path": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
        "dataset_sha256": sha(data_path),
        "source_split": data.get("source_split"),
        "source_sha256": data.get("source_sha256"),
        "scope": (
            "reduced dev-only paraphrase challenge on free-text queries; "
            "same persona events and closed-option answers as dev; not the frozen test protocol"
        ),
        "challenge": "paraphrased_free_text_queries",
        "split": data.get("source_split", "dev"),
        "limit_personas": limit_personas,
        "limit_questions": limit_questions,
        "systems": systems,
        "expected_rows": expected_rows,
        "complete": bool(complete),
        "model": getattr(client, "model", None) if client else None,
        "models": {
            "answerer": getattr(client, "model", None) if client else "deterministic shared closed-option rule; no LLM",
            "embedder": DEFAULT_EMBEDDER,
            "reranker": DEFAULT_RERANKER,
        },
        "hardware": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "python": sys.version},
        "metrics": metrics,
        "elapsed_s": round(time.time() - started, 2),
        "rows": rows,
    }
    if complete:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return out_path, artifact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "paraphrase_dev.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "paraphrase_challenge_dev_qwen3_06b.json"))
    ap.add_argument("--checkpoint", default=str(ROOT / "results" / "paraphrase_challenge_dev_checkpoint.json"))
    ap.add_argument("--limit-personas", type=int, default=None)
    ap.add_argument("--limit-questions", type=int, default=None)
    ap.add_argument("--systems", default=None, help="comma-separated subset of systems")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()
    systems = [s.strip() for s in args.systems.split(",") if s.strip()] if args.systems else None
    out, obj = run(
        Path(args.data), Path(args.out), Path(args.checkpoint),
        limit_personas=args.limit_personas,
        limit_questions=args.limit_questions,
        systems=systems,
        force=args.force,
        skip_llm=args.skip_llm,
    )
    summary = {k: v for k, v in obj.items() if k not in ("rows",)}
    print(json.dumps(summary, indent=2))
    print("wrote", out if obj["complete"] else "checkpoint only (incomplete)")


if __name__ == "__main__":
    main()
