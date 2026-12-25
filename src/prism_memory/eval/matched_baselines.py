"""Matched-protocol PRISM test-set comparison against Mem0 OSS and A-MEM.

This is an explicitly *reduced-scope* local protocol harness: it uses the same
persona histories, questions, answerer LLM, and BGE-small embedder for PRISM and
the isolated Mem0/A-MEM subprocess adapters, but users can cap the number of
personas/questions because local CPU inference for the adapters is slow. Every
result file records the exact scope; nothing here claims the full 300-question
test set unless all personas and questions were actually run.
"""
from __future__ import annotations

import json
import os
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

from prism_memory.eval.public_bench import _Adapter, _adapter_env, _python_for
from prism_memory.eval.runner import (
    ABSTAIN,
    ROOT,
    answer_rule,
    commit,
    llm_answer,
    make_docs,
    sha,
    verify,
)
from prism_memory.ledger.episodes import episodes
from prism_memory.retrieval.search import rank
from prism_memory.schema.models import Observation

EXTERNAL_SYSTEMS = ('mem0', 'amem')


def _episode_docs(eps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'id': e['id'],
            'text': e.get('text', ''),
            'time': e.get('observed_at').isoformat() if e.get('observed_at') else None,
            'predicates': sorted({ev['predicate'] for ev in e.get('evidence', [])}),
            'context': {},
        }
        for e in eps
    ]


def _run_external_persona(
    system: str,
    eps: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    work_dir: Path,
    top_k: int = 5,
    env: dict[str, str] | None = None,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """One fresh adapter subprocess per persona history (required by A-MEM)."""
    env = _adapter_env(env)
    python = _python_for(system, env)
    adapter = ROOT / 'baselines' / system / 'adapter.py'
    sample_env = dict(env)
    work_dir.mkdir(parents=True, exist_ok=True)
    if system == 'mem0':
        sample_env['MEM0_DIR'] = str(work_dir)
        sample_env['MEM0_QDRANT_PATH'] = str(work_dir / 'qdrant')
    log_path = work_dir / f'{system}.log'
    proc = _Adapter([python, str(adapter)], sample_env, log_path)
    results: list[list[dict[str, Any]]] = []
    errors = 0
    episode_by_id = {str(e['id']): e for e in eps}
    try:
        reset = proc.call({'cmd': 'reset', **({'user_id': 'persona'} if system == 'mem0' else {})})
        if not reset.get('ok'):
            raise RuntimeError(f'{system} reset failed: {reset.get("error")}')
        for e in eps:
            add = proc.call({
                'cmd': 'add',
                'user_id': 'persona',
                'episode_id': str(e['id']),
                'timestamp': e.get('observed_at').isoformat() if e.get('observed_at') else '',
                'text': e.get('text', ''),
            })
            if not add.get('ok'):
                errors += 1
        for q in questions:
            # Fetch a wider pool so an as_of cutoff can be applied without
            # silently replacing later results with nothing.
            resp = proc.call({
                'cmd': 'search',
                'user_id': 'persona',
                'query': q['query'],
                'top_k': max(50, top_k),
            })
            if not resp.get('ok'):
                errors += 1
                results.append([])
                continue
            cutoff = q.get('as_of')
            items = []
            for it in resp.get('results', []):
                ep_id = it.get('episode_id')
                source = episode_by_id.get(str(ep_id))
                if cutoff and source is not None and source.get('observed_at'):
                    if source['observed_at'].isoformat() > str(cutoff):
                        continue
                items.append({
                    'id': it.get('id'),
                    'episode_id': ep_id,
                    'text': it.get('text') or it.get('memory') or '',
                    'score': it.get('score'),
                    'group': None,
                })
                if len(items) >= top_k:
                    break
            results.append(items)
        stats = proc.call({'cmd': 'stats'}).get('stats', {})
        return results, {'stats': stats, 'adapter_errors': errors, 'log': str(log_path)}
    finally:
        proc.close()


def run_matched_bench(
    *,
    split: str = 'test',
    personas: int = 1,
    limit: int = 5,
    systems: tuple[str, ...] = ('bm25', 'prism', 'mem0', 'amem'),
    client=None,
    use_dense: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    if split not in ('dev', 'test'):
        raise ValueError('split must be dev or test')
    if personas < 1 or limit < 1:
        raise ValueError('personas and limit must be positive integers')
    unknown = [s for s in systems if s not in ('bm25', 'prism') + EXTERNAL_SYSTEMS]
    if unknown:
        raise ValueError(f'unknown system(s): {unknown}')
    started = time.perf_counter()
    path = verify(split)
    data = json.loads(path.read_text(encoding='utf-8'))
    selected_personas = data['personas'][:personas]

    embed_model = reranker = None
    embedder_label = 'BM25/FTS + lexical (no dense embedder)' if 'prism' not in systems else 'NOT RUN'
    if use_dense and 'prism' in systems:
        from sentence_transformers import CrossEncoder, SentenceTransformer
        embed_model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        embedder_label = 'BAAI/bge-small-en-v1.5 + cross-encoder/ms-marco-MiniLM-L-6-v2'
    elif 'prism' in systems:
        embedder_label = 'offline TF-IDF/BM25 lexical retrieval; no dense embedder'

    run_id = f'{split}-matched-{uuid.uuid4().hex[:10]}'
    work_root = ROOT / 'runtime' / 'matched_bench' / run_id
    rows: list[dict[str, Any]] = []
    system_meta: dict[str, Any] = {}
    cache: dict[str, str] = {}
    latencies: dict[str, list[float]] = {s: [] for s in systems}

    for persona in selected_personas:
        events = {e['event_id']: Observation.model_validate(e) for e in persona['events']}
        eps = episodes(list(events.values()))
        questions = persona['questions'][:limit]
        episode_by_id = {str(e['id']): e for e in eps}
        for system in systems:
            if system in EXTERNAL_SYSTEMS:
                try:
                    retrieved_lists, meta = _run_external_persona(
                        system,
                        eps,
                        questions,
                        work_dir=work_root / persona['user_id'] / system,
                        env=os.environ,
                    )
                    system_meta.setdefault(system, meta)
                except Exception as exc:
                    retrieved_lists = [[] for _ in questions]
                    system_meta.setdefault(system, {'error': f'{type(exc).__name__}: {exc}', 'adapter_errors': len(questions)})
                for q, retrieved in zip(questions, retrieved_lists):
                    cut = q.get('as_of')
                    for item in retrieved:
                        source = episode_by_id.get(str(item.get('episode_id')))
                        if source is not None:
                            item['group'] = item.get('group') or ' | '.join(
                                sorted({ev['predicate'] for ev in source.get('evidence', [])})
                            ) or None
                            item['_predicates'] = sorted({ev['predicate'] for ev in source.get('evidence', [])})
                    selected = retrieved
                    t = time.perf_counter()
                    pred = llm_answer(client, selected, q, cache) if client else answer_rule(selected, q)
                    latencies[system].append((time.perf_counter() - t) * 1000)
                    relevant = set(q['predicates']) if q['type'] != 'unanswerable' else set()
                    retrieved_groups = set()
                    for item in selected:
                        for g in item.get('_predicates') or ([item['group']] if item.get('group') else []):
                            retrieved_groups.add(g)
                    hit = set(retrieved_groups) & relevant
                    first = next(
                        (i for i, item in enumerate(selected, 1)
                         if set(item.get('_predicates') or []) & relevant),
                        None,
                    )
                    rows.append({
                        'system': system,
                        'persona': persona['user_id'],
                        'question_id': q['id'],
                        'type': q['type'],
                        'expected': q['answer'],
                        'answer': pred,
                        'correct': pred == q['answer'],
                        'returned': len(selected),
                        'relevant_groups': len(relevant),
                        'hits': len(hit),
                        'precision': len(hit) / len(selected) if selected else 0.0,
                        'fixed_precision': len(hit) / 5,
                        'max_fixed_precision': min(len(relevant), 5) / 5,
                        'recall': len(hit) / len(relevant) if relevant else None,
                        'mrr': 1 / first if first else 0.0,
                        'retrieved_ids': [item.get('episode_id') or item.get('id') for item in selected],
                        'reference_nonempty': all(bool(item.get('text')) for item in selected),
                    })
                continue
            for q in questions:
                t = time.perf_counter()
                from datetime import datetime
                cut = datetime.fromisoformat(q['as_of']) if q['as_of'] else None
                docs = make_docs(eps, system, cut, q['context'])
                ranked, _trace = rank(
                    q['query'],
                    docs,
                    system,
                    q['context'],
                    embed_model if system == 'prism' else None,
                    reranker if system == 'prism' else None,
                )
                selected = ranked[:5]
                latencies[system].append((time.perf_counter() - t) * 1000)
                pred = llm_answer(client, selected, q, cache) if client else answer_rule(selected, q)
                relevant = set(q['predicates']) if q['type'] != 'unanswerable' else set()
                hit = set(d['group'] for d in selected) & relevant
                first = next((i for i, d in enumerate(selected, 1) if d['group'] in relevant), None)
                rows.append({
                    'system': system,
                    'persona': persona['user_id'],
                    'question_id': q['id'],
                    'type': q['type'],
                    'expected': q['answer'],
                    'answer': pred,
                    'correct': pred == q['answer'],
                    'returned': len(selected),
                    'relevant_groups': len(relevant),
                    'hits': len(hit),
                    'precision': len(hit) / len(selected) if selected else 0.0,
                    'fixed_precision': len(hit) / 5,
                    'max_fixed_precision': min(len(relevant), 5) / 5,
                    'recall': len(hit) / len(relevant) if relevant else None,
                    'mrr': 1 / first if first else 0.0,
                    'retrieved_ids': [d['id'] for d in selected],
                    'reference_nonempty': all(bool(d.get('evidence')) for d in selected),
                })

    metrics: dict[str, Any] = {}
    for system in systems:
        srows = [r for r in rows if r['system'] == system]
        n = len(srows)
        rel = [r for r in srows if r['relevant_groups']]
        current = [r for r in srows if r['type'] == 'current']
        p = statistics.mean(r['precision'] for r in rel) if rel else 0.0
        rec = statistics.mean(r['recall'] for r in rel) if rel else 0.0
        lat = latencies[system] or [0.0]
        metrics[system] = {
            'questions': n,
            'accuracy': statistics.mean(r['correct'] for r in srows) if n else 0.0,
            'current_accuracy': statistics.mean(r['correct'] for r in current) if current else 0.0,
            'current_questions': len(current),
            'retrieval_hit_rate': statistics.mean(1.0 if r['hits'] else 0.0 for r in srows) if n else 0.0,
            'precision_at_5': p,
            'recall_at_5': rec,
            'f1': 2 * p * rec / (p + rec) if p + rec else 0.0,
            'mrr': statistics.mean(r['mrr'] for r in rel) if rel else 0.0,
            'query_p50_ms': statistics.median(lat),
            'query_p95_ms': sorted(lat)[max(0, int(0.95 * (len(lat) - 1)))] if lat else 0.0,
        }

    result = {
        'schema': 'prism.matched_baselines.v1',
        'run_id': run_id,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git_commit': commit(),
        'dataset_hash': sha(path),
        'split': split,
        'personas': [p['user_id'] for p in selected_personas],
        'personas_requested': personas,
        'questions_per_persona': limit,
        'systems': list(systems),
        'models': {
            'answerer': getattr(client, 'model', None) if client is not None else 'deterministic closed-option rule; no LLM',
            'embedder': embedder_label,
            'mem0_embedder': 'fastembed BAAI/bge-small-en-v1.5 (ONNX, 384 dims)',
            'amem_embedder': 'sentence-transformers BAAI/bge-small-en-v1.5 (CPU)',
        },
        'scope': (
            'reduced matched-protocol local comparison; same persona histories/questions/answerer and '
            'BGE-small embedder per system; not the full 300-question test split unless all 12 personas '
            'x 25 questions were run'
        ),
        'metrics': metrics,
        'system_meta': system_meta,
        'elapsed_s': round(time.perf_counter() - started, 3),
        'llm_calls': getattr(client, 'calls', 0) if client is not None else 0,
        'llm_tokens': getattr(client, 'tokens', 0) if client is not None else 0,
        'rows': rows,
    }
    if out_path is None:
        out_path = ROOT / 'results' / f'{run_id}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    result['out_path'] = str(out_path)
    return result
