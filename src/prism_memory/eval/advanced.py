"""Extended, reproducible evaluation suite for PRISM Memory (Worklet 2).

Computes previously NOT RUN metrics directly from frozen dev/test datasets
without modifying configs/frozen.yaml or overwriting archived offline runs:
- Component-by-component ablations (with bootstrap 95% CIs & McNemar exact p)
- Per-question-type breakdown (current, past, context, bundle, unanswerable)
- Hidden-truth belief dynamics accuracy (stable / changed / conditional / outlier)
- Confidence calibration (raw, Platt, Isotonic — fit on dev, tested on test)
- Real memory-reference validity audit (every returned ID & evidence ID resolves)
- Feedback gain (held-out accuracy before vs after user correction)
- Storage & redundancy per 100 episodes (raw windows vs episodes vs PRISM beliefs)
- Warm 10,000-memory retrieval latency benchmark (200 queries, p50/p95/p99 ms)
- Categorized failure analysis across all PRISM test errors

Zero fabricated numbers; zero mock LLMs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from prism_memory.beliefs.engine import project
from prism_memory.beliefs.math import compare, confidence as calc_confidence
from prism_memory.eval.runner import ABSTAIN, answer_rule, make_docs, render, sha
from prism_memory.ledger.episodes import canonical, episodes
from prism_memory.retrieval.search import bm25, fuse, lexical_vector, rank, select_multi_memory, terms
from prism_memory.schema.models import Claim, Observation

ROOT = Path(__file__).resolve().parents[3]


def _git_commit() -> str:
    try:
        import subprocess
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        return 'unversioned-zip'


def _load_split(split: str) -> tuple[dict[str, Any], str]:
    path = ROOT / 'data' / f'{split}.json'
    manifest = json.loads((ROOT / 'data' / 'manifest.json').read_text(encoding='utf-8'))
    digest = sha(path)
    if digest != manifest[split]['sha256']:
        raise RuntimeError(f'Dataset hash mismatch for {split}: {digest} != {manifest[split]["sha256"]}')
    return json.loads(path.read_text(encoding='utf-8')), digest


def _window_as_episode(observations: list[Observation]) -> list[dict[str, Any]]:
    """Ablation: disable episode grouping (each 30-second window = independent episode)."""
    pseudo: list[Observation] = []
    for i, o in enumerate(observations):
        pseudo.append(o.model_copy(update={'recording_id': f'{o.recording_id}__w{i}', 'media_start_s': 0.0}))
    return episodes(pseudo)


def _strip_quality_missingness(observations: list[Observation]) -> list[Observation]:
    """Ablation: treat all observations as perfect quality=1.0, full coverage=30s, ignoring missingness."""
    stripped: list[Observation] = []
    for o in observations:
        claims = [c.model_copy(update={'quality': 1.0}) for c in o.claims]
        # Construct fresh Observation with unavailable cleared so the 0.67 cap is disabled.
        data = o.model_dump()
        data['quality'] = 1.0
        data['duration_s'] = 30.0
        data['unavailable'] = {}
        data['claims'] = [c.model_dump() for c in claims]
        stripped.append(Observation.model_validate(data))
    return stripped


def _project_no_decay(eps: list[dict[str, Any]], at: datetime | None = None) -> list[dict[str, Any]]:
    """Ablation: project beliefs with exponential half-life decay disabled."""
    import prism_memory.beliefs.math as bmath
    orig_hl = dict(bmath.HALF_LIFE)
    try:
        bmath.HALF_LIFE.clear()
        return project(eps, at)[0]
    finally:
        bmath.HALF_LIFE.update(orig_hl)


def _rank_uniform(query: str, docs: list[dict[str, Any]], context: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ablation: disable query/context routing — use uniform weights 1.0 on all channels."""
    if not docs:
        return [], {}
    context = context or {}
    matched = {d['id'] for d in docs if set(terms(query)) & set(terms(d['text']))}
    channels = {
        'keyword': bm25(query, docs),
        'lexical_tfidf': lexical_vector(query, docs),
        'temporal': [d['id'] for d in sorted(docs, key=lambda d: (d.get('time') or '', d['id']), reverse=True) if d['id'] in matched],
        'context': [d['id'] for d in docs if d['id'] in matched and context and all(context.get(k) == v for k, v in d.get('context', {}).items())],
    }
    weights = {k: 1.0 for k in channels}
    scores = fuse(channels, weights)
    by = {d['id']: d for d in docs}
    ids = sorted(scores, key=lambda i: (-scores[i], i))
    return [by[i] for i in ids], {'channels': channels, 'weights': weights}


def _make_prism_variant_docs(
    eps: list[dict[str, Any]],
    variant: str,
    cut: datetime | None = None,
    ctx: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    if cut:
        eps = [e for e in eps if not e['observed_at'] or e['observed_at'] <= cut]
    beliefs = _project_no_decay(eps, cut) if variant == 'no_decay' else project(eps, cut)[0]
    allowed_statuses = {'active'}
    if variant == 'with_superseded_and_candidates':
        allowed_statuses = {'active', 'superseded'} if cut else {'active', 'candidate'}
    elif variant == 'with_raw_episode_fallback':
        allowed_statuses = {'active', 'superseded'} if cut else {'active'}

    docs: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for b in beliefs:
        if b['epistemic_status'] not in allowed_statuses:
            continue
        if variant != 'with_superseded_and_candidates' and b['approval_status'] != 'approved':
            continue
        if variant == 'with_superseded_and_candidates' and b['approval_status'] == 'rejected':
            continue
        if any((ctx or {}).get(k) != v for k, v in b['context_scope'].items()):
            continue
        value = b['value'] if b['value'] != 'yes' else ('yes' if b['asserted_polarity'] == 1 else 'no')
        docs.append({
            'id': b['id'],
            'group': b['predicate'],
            'value': value,
            'text': f"{b['predicate']} {value}; {b['context_scope']}; {b['valid_from']}",
            'time': b['valid_to'] or b['valid_from'] if cut else b['valid_from'],
            'context': b['context_scope'],
            'evidence': b['evidence_ids'],
            'source': 'belief',
        })
        seen_groups.add(b['predicate'])

    if variant == 'with_raw_episode_fallback':
        # Append raw episode evidence only for predicates not already covered by an active belief.
        for ep in eps:
            for e in ep['evidence']:
                if e['source_class'] in ('llm_inferred', 'ambient_speech'):
                    continue
                if e['predicate'] in seen_groups:
                    continue
                docs.append(render(e))
    if variant != 'with_raw_episode_fallback':
        # Retrieval-only evidence fallback for predicates that have no belief
        # yet, so multi-memory questions retrieve one item per requested
        # predicate.  answer_rule ignores fallback rows.
        for ep in eps:
            for e in ep['evidence']:
                if e['source_class'] in ('llm_inferred', 'ambient_speech'):
                    continue
                if e['predicate'] in seen_groups:
                    continue
                fb = render(e)
                fb['fallback'] = True
                docs.append(fb)
    return docs


def _score_variant(data: dict[str, Any], variant: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for persona in data['personas']:
        raw_events = list({e['event_id']: Observation.model_validate(e) for e in persona['events']}.values())
        if variant == 'no_episode_grouping':
            eps = _window_as_episode(raw_events)
        elif variant == 'no_quality_missingness':
            eps = episodes(_strip_quality_missingness(raw_events))
        else:
            eps = episodes(raw_events)

        for q in persona['questions']:
            t0 = time.perf_counter()
            cut = datetime.fromisoformat(q['as_of']) if q['as_of'] else None
            if variant == 'no_hypothesis_test_last_write':
                docs = make_docs(eps, 'last_write', cut, q['context'])
                ranked, _ = rank(q['query'], docs, 'last_write', q['context'])
            elif variant == 'no_routing':
                docs = _make_prism_variant_docs(eps, 'prism_full', cut, q['context'])
                ranked, _ = _rank_uniform(q['query'], docs, q['context'])
            else:
                docs = _make_prism_variant_docs(eps, variant, cut, q['context'])
                ranked, _ = rank(q['query'], docs, 'prism', q['context'])
            selected = select_multi_memory(q['query'], ranked, 5) if variant != 'no_hypothesis_test_last_write' else ranked[:5]
            latencies.append((time.perf_counter() - t0) * 1000.0)
            public = {k: q[k] for k in ('query', 'context', 'as_of', 'options', 'type')}
            pred = answer_rule(selected, public)
            # Score approved memories only; retrieval-only raw-evidence fallback
            # rows are not approved memory and must not inflate P@5/Recall@5.
            grounded = [d for d in selected if not d.get('fallback')]
            relevant = set(q['predicates']) if q['type'] != 'unanswerable' else set()
            hit = {d['group'] for d in grounded} & relevant
            first = next((i for i, d in enumerate(grounded, 1) if d['group'] in relevant), None)
            rows.append({
                'persona': persona['user_id'],
                'question_id': q['id'],
                'type': q['type'],
                'expected': q['answer'],
                'answer': pred,
                'correct': pred == q['answer'],
                'returned': len(grounded),
                'raw_fallback_returned': len(selected) - len(grounded),
                'relevant_groups': len(relevant),
                'precision': len(hit) / len(grounded) if grounded else 0.0,
                'fixed_precision': len(hit) / 5.0,
                'recall': len(hit) / len(relevant) if relevant else None,
                'mrr': 1.0 / first if first else 0.0,
                'retrieved_ids': [d['id'] for d in grounded],
            })

    current = [r for r in rows if r['type'] == 'current']
    rel = [r for r in rows if r['relevant_groups']]
    p = statistics.mean(r['precision'] for r in rel)
    rec = statistics.mean(r['recall'] for r in rel)
    by_type = {}
    for qtype in sorted({r['type'] for r in rows}):
        sub = [r for r in rows if r['type'] == qtype]
        by_type[qtype] = {
            'count': len(sub),
            'accuracy': round(statistics.mean(r['correct'] for r in sub), 6),
        }
    summary = {
        'questions': len(rows),
        'current_questions': len(current),
        'current_accuracy': round(statistics.mean(r['correct'] for r in current), 6),
        'accuracy': round(statistics.mean(r['correct'] for r in rows), 6),
        'precision_at_5': round(p, 6),
        'fixed_precision_at_5': round(statistics.mean(r['fixed_precision'] for r in rel), 6),
        'recall_at_5': round(rec, 6),
        'f1': round(2 * p * rec / (p + rec) if (p + rec) else 0.0, 6),
        'mrr': round(statistics.mean(r['mrr'] for r in rel), 6),
        'mean_returned': round(statistics.mean(r['returned'] for r in rows), 4),
        'raw_fallback_returned_mean': round(statistics.mean(r.get('raw_fallback_returned', 0) for r in rows), 4),
        'grounded_retrieval_only': variant != 'with_raw_episode_fallback',
        'query_p95_ms': round(float(np.percentile(latencies, 95)), 3),
        'by_type': by_type,
    }
    return summary, rows


def _paired_comparison(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], subset: str = 'current') -> dict[str, Any]:
    a = {r['question_id']: r for r in rows_a if subset == 'all' or r['type'] == subset}
    b = {r['question_id']: r for r in rows_b if subset == 'all' or r['type'] == subset}
    personas = sorted({r['persona'] for r in a.values()})
    diffs = [statistics.mean(int(r['correct']) - int(b[qid]['correct']) for qid, r in a.items() if r['persona'] == p) for p in personas]
    rng = np.random.default_rng(91)
    boot = np.mean(rng.choice(diffs, (10000, len(diffs)), replace=True), axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    gain = statistics.mean(r['correct'] for r in a.values()) - statistics.mean(r['correct'] for r in b.values())
    wins = sum(r['correct'] and not b[qid]['correct'] for qid, r in a.items())
    losses = sum(not r['correct'] and b[qid]['correct'] for qid, r in a.items())
    return {
        'delta_pp': round(gain * 100.0, 2),
        'ci95_pp': [round(float(low * 100.0), 2), round(float(high * 100.0), 2)],
        'mcnemar_p': round(float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) else 1.0, 6),
        'wins': wins,
        'losses': losses,
    }


def _baseline_by_type(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mode in ('bm25', 'hybrid', 'last_write'):
        rows = []
        for persona in data['personas']:
            ev = list({e['event_id']: Observation.model_validate(e) for e in persona['events']}.values())
            eps = episodes(ev)
            for q in persona['questions']:
                cut = datetime.fromisoformat(q['as_of']) if q['as_of'] else None
                docs = make_docs(eps, mode, cut, q['context'])
                ranked, _ = rank(q['query'], docs, mode, q['context'])
                pred = answer_rule(ranked[:5], {k: q[k] for k in ('query', 'context', 'as_of', 'options', 'type')})
                rows.append({'type': q['type'], 'correct': pred == q['answer']})
        out[mode] = {
            t: {'count': sum(1 for r in rows if r['type'] == t), 'accuracy': round(statistics.mean(r['correct'] for r in rows if r['type'] == t), 6)}
            for t in sorted({r['type'] for r in rows})
        }
    return out


def _hidden_truth_dynamics(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 3-way belief dynamics (stable/changed/conditional/outlier) against hidden_truth."""
    counts = defaultdict(lambda: {'total': 0, 'correct': 0, 'confused_with': Counter()})
    total = correct = 0
    for persona in data['personas']:
        raw_events = list({e['event_id']: Observation.model_validate(e) for e in persona['events']}.values())
        eps = episodes(raw_events)
        for pred, truth in persona['hidden_truth'].items():
            kind = truth['kind']
            hidden = truth.get('hidden_context', False)
            ev_list = [e for ep in eps for e in ep['evidence'] if e['predicate'] == pred and e['source_class'] == 'user_action']
            ev_list.sort(key=lambda e: (e['observed_at'] or datetime.min.replace(tzinfo=timezone.utc), e['id']))
            res = compare([int(e['polarity'] == 1) for e in ev_list], [e['context'] for e in ev_list])
            dec = res['decision']
            if kind in ('stable', 'outlier'):
                ok = dec == 'keep'
            elif kind == 'changed':
                ok = dec in ('changed', 'contested')
            elif kind == 'conditional':
                ok = (dec == 'keep' if hidden else dec == 'conditional')
            else:
                ok = False
            bucket = 'conditional_hidden' if (kind == 'conditional' and hidden) else kind
            counts[bucket]['total'] += 1
            counts[bucket]['correct'] += int(ok)
            if not ok:
                counts[bucket]['confused_with'][dec] += 1
            total += 1
            correct += int(ok)
    return {
        'overall_accuracy': round(correct / total, 6) if total else 0.0,
        'total_predicates': total,
        'correct_predicates': correct,
        'by_kind': {
            k: {
                'total': v['total'],
                'correct': v['correct'],
                'accuracy': round(v['correct'] / v['total'], 6) if v['total'] else 0.0,
                'errors': dict(v['confused_with']),
            }
            for k, v in sorted(counts.items())
        },
    }


def _collect_calibration_pairs(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of (assertion_confidence, is_assertion_correct_vs_current_truth)."""
    probs: list[float] = []
    labels: list[int] = []
    for persona in data['personas']:
        raw_events = list({e['event_id']: Observation.model_validate(e) for e in persona['events']}.values())
        eps = episodes(raw_events)
        beliefs = project(eps)[0]
        truth_by_pred = {
            q['predicates'][0]: q['answer']
            for q in persona['questions']
            if q['type'] == 'current' and len(q['predicates']) == 1
        }
        for b in beliefs:
            if b['epistemic_status'] not in ('active', 'candidate', 'contested'):
                continue
            if b['context_scope']:
                continue
            ans = truth_by_pred.get(b['predicate'])
            if ans is None or ans == ABSTAIN:
                continue
            val = b['value'] if b['value'] != 'yes' else ('yes' if b['asserted_polarity'] == 1 else 'no')
            probs.append(float(b['assertion_confidence']))
            labels.append(1 if str(val) == str(ans) else 0)
    return np.array(probs, dtype=float), np.array(labels, dtype=int)


def _ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    curve = []
    n = len(probs)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        ece += abs(acc - conf) * (cnt / n)
        curve.append({'bin': f'{lo:.1f}-{hi:.1f}', 'count': cnt, 'mean_conf': round(conf, 4), 'accuracy': round(acc, 4)})
    return float(ece), curve


def _calibration(dev_data: dict[str, Any], test_data: dict[str, Any]) -> dict[str, Any]:
    p_dev, y_dev = _collect_calibration_pairs(dev_data)
    p_test, y_test = _collect_calibration_pairs(test_data)
    if len(p_dev) < 4 or len(set(y_dev)) < 2 or len(p_test) == 0:
        return {'status': 'insufficient_class_variety', 'n_dev': int(len(p_dev)), 'n_test': int(len(p_test))}

    eps = 1e-6
    logit_dev = np.log(np.clip(p_dev, eps, 1 - eps) / (1 - np.clip(p_dev, eps, 1 - eps))).reshape(-1, 1)
    logit_test = np.log(np.clip(p_test, eps, 1 - eps) / (1 - np.clip(p_test, eps, 1 - eps))).reshape(-1, 1)

    platt = LogisticRegression(C=1.0).fit(logit_dev, y_dev)
    p_platt = platt.predict_proba(logit_test)[:, 1]

    iso = IsotonicRegression(out_of_bounds='clip').fit(p_dev, y_dev)
    p_iso = iso.predict(p_test)

    def pack(arr: np.ndarray) -> dict[str, Any]:
        brier = float(np.mean((arr - y_test) ** 2))
        e, curve = _ece(arr, y_test, 10)
        return {'brier': round(brier, 6), 'ece': round(e, 6), 'reliability_bins': curve}

    return {
        'fit_split': 'dev',
        'eval_split': 'test',
        'n_dev': int(len(p_dev)),
        'n_test': int(len(p_test)),
        'base_rate_test': round(float(y_test.mean()), 4),
        'raw': pack(p_test),
        'platt': pack(p_platt),
        'isotonic': pack(p_iso),
    }


def _reference_validity_audit(data: dict[str, Any]) -> dict[str, Any]:
    total_refs = valid_refs = total_queries = queries_all_valid = 0
    for persona in data['personas']:
        raw_events = {e['event_id']: Observation.model_validate(e) for e in persona['events']}
        eps = episodes(list(raw_events.values()))
        ev_map = {e['id']: e for ep in eps for e in ep['evidence']}
        for q in persona['questions']:
            cut = datetime.fromisoformat(q['as_of']) if q['as_of'] else None
            beliefs = project(eps, cut)[0]
            b_map = {b['id']: b for b in beliefs}
            docs = _make_prism_variant_docs(eps, 'prism_full', cut, q['context'])
            ranked, _ = rank(q['query'], docs, 'prism', q['context'])
            selected = select_multi_memory(q['query'], ranked, 5)
            total_queries += 1
            q_ok = True
            for d in selected:
                total_refs += 1
                if d.get('fallback') or d.get('source') != 'belief':
                    # Retrieval-only raw-evidence fallback rows are not beliefs,
                    # but their episode evidence ids and source events must still
                    # resolve in the ledger for the returned citation to be valid.
                    ok = bool(d['evidence']) and all(
                        eid in ev_map and all(src in raw_events for src in ev_map[eid]['source_event_ids'])
                        for eid in d['evidence']
                    )
                else:
                    b = b_map.get(d['id'])
                    ok = bool(b and d['evidence']) and all(
                        eid in ev_map and all(src in raw_events for src in ev_map[eid]['source_event_ids'])
                        for eid in d['evidence']
                    )
                if ok:
                    valid_refs += 1
                else:
                    q_ok = False
            queries_all_valid += int(q_ok)
    return {
        'queries_checked': total_queries,
        'queries_all_valid': queries_all_valid,
        'total_returned_refs': total_refs,
        'valid_refs': valid_refs,
        'validity_rate': round(valid_refs / total_refs, 6) if total_refs else 1.0,
    }


def _feedback_gain(data: dict[str, Any]) -> dict[str, Any]:
    """Measure current-state accuracy before vs after authenticated user_correction on contested/wrong items."""
    before_ok = after_ok = corrections_applied = total = 0
    for persona in data['personas']:
        raw_events = list({e['event_id']: Observation.model_validate(e) for e in persona['events']}.values())
        eps = episodes(raw_events)
        fixed_events = list(raw_events)
        for q in persona['questions']:
            if q['type'] != 'current':
                continue
            total += 1
            docs_before = _make_prism_variant_docs(eps, 'prism_full', None, q['context'])
            sel_before = rank(q['query'], docs_before, 'prism', q['context'])[0][:5]
            pred_before = answer_rule(sel_before, {k: q[k] for k in ('query', 'context', 'as_of', 'options', 'type')})
            is_ok = pred_before == q['answer']
            before_ok += int(is_ok)
            if not is_ok and q['answer'] in ('yes', 'no'):
                pred_name = q['predicates'][0]
                corrections_applied += 1
                fixed_events.append(Observation(
                    event_id=f'feedback-{q["id"]}',
                    user_id=persona['user_id'],
                    recording_id=f'feedback-{q["id"]}',
                    recording_start=datetime(2026, 11, 10, 12, tzinfo=timezone.utc),
                    media_start_s=0.0,
                    duration_s=30.0,
                    activity='correction',
                    place='unknown',
                    channel='authenticated_user',
                    consent=True,
                    quality=1.0,
                    claims=[Claim(
                        predicate=pred_name,
                        value='yes',
                        memory_type='behavioural',
                        source_class='explicit_user',
                        polarity=1 if q['answer'] == 'yes' else -1,
                        quality=1.0,
                        supersede=True,
                    )],
                    text=f'User correction: {pred_name} is {q["answer"]}.',
                ))
        eps_after = episodes(fixed_events)
        for q in persona['questions']:
            if q['type'] != 'current':
                continue
            docs_after = _make_prism_variant_docs(eps_after, 'prism_full', None, q['context'])
            sel_after = rank(q['query'], docs_after, 'prism', q['context'])[0][:5]
            pred_after = answer_rule(sel_after, {k: q[k] for k in ('query', 'context', 'as_of', 'options', 'type')})
            after_ok += int(pred_after == q['answer'])
    b_rate = before_ok / total if total else 0.0
    a_rate = after_ok / total if total else 0.0
    return {
        'protocol': 'oracle authenticated user_correction applied to current-state errors (verifies correction propagation)',
        'current_questions': total,
        'corrections_applied': corrections_applied,
        'accuracy_before': round(b_rate, 6),
        'accuracy_after': round(a_rate, 6),
        'gain_pp': round((a_rate - b_rate) * 100.0, 2),
    }


def _storage_and_redundancy(data: dict[str, Any]) -> dict[str, Any]:
    total_windows = total_episodes = total_beliefs = 0
    bytes_raw = bytes_episodes = bytes_prism = 0
    for persona in data['personas']:
        raw_events = list({e['event_id']: Observation.model_validate(e) for e in persona['events']}.values())
        eps = episodes(raw_events)
        raw_docs = make_docs(eps, 'bm25')
        prism_docs = _make_prism_variant_docs(eps, 'prism_full')
        total_windows += len(raw_events)
        total_episodes += len(eps)
        total_beliefs += len(prism_docs)
        bytes_raw += len(json.dumps([e.model_dump(mode='json') for e in raw_events], default=str).encode('utf-8'))
        bytes_episodes += len(json.dumps(raw_docs, default=str).encode('utf-8'))
        bytes_prism += len(json.dumps(prism_docs, default=str).encode('utf-8'))
    scale = 100.0 / total_episodes if total_episodes else 1.0
    return {
        'total_windows': total_windows,
        'total_episodes': total_episodes,
        'total_prism_active_beliefs': total_beliefs,
        'raw_windows_per_100_episodes': round(total_windows * scale, 2),
        'prism_beliefs_per_100_episodes': round(total_beliefs * scale, 2),
        'bytes_per_100_episodes_raw_windows': int(round(bytes_raw * scale)),
        'bytes_per_100_episodes_episode_evidence': int(round(bytes_episodes * scale)),
        'bytes_per_100_episodes_prism_beliefs': int(round(bytes_prism * scale)),
        'compression_ratio_vs_raw_windows': round(bytes_raw / bytes_prism, 2) if bytes_prism else 0.0,
    }


def _latency_10k(n_docs: int = 10000, n_queries: int = 200, seed: int = 42) -> dict[str, Any]:
    """Measure both warm-indexed (200 queries) and cold-rebuild (5 queries) 10k-memory latency."""
    import sqlite3
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    rng = random.Random(seed)
    predicates = [
        'declines_calls_in_meetings', 'cycles_to_work', 'drinks_tea', 'reads_after_dinner',
        'uses_focus_mode', 'plant_care', 'instrument', 'diet_note', 'commute_route', 'music_genre',
        'sleep_schedule', 'meeting_notes', 'coffee_order', 'weekend_habit', 'exercise_routine',
    ]
    places = ['office', 'home', 'gym', 'cafe', 'commute', 'library']
    activities = ['meeting', 'work', 'study', 'relax', 'exercise', 'call']
    base = datetime(2026, 1, 1, 9, tzinfo=timezone.utc)
    docs = []
    for i in range(n_docs):
        pred = predicates[i % len(predicates)]
        place = places[i % len(places)]
        act = activities[(i // 3) % len(activities)]
        val = 'yes' if (i % 2 == 0) else 'no'
        ts = (base + timedelta(hours=i)).isoformat()
        docs.append({
            'id': f'mem-{i:05d}',
            'group': pred,
            'value': val,
            'text': f'{pred} {val}; place {place}; activity {act}; item {i}; {ts}',
            'time': ts,
            'context': {'place': place, 'activity': act},
            'evidence': [f'ev-{i:05d}'],
            'source': 'belief',
        })
    queries = [
        (f'What is the current {rng.choice(predicates)}?', {'place': rng.choice(places), 'activity': rng.choice(activities)})
        for _ in range(n_queries)
    ]

    # 1. Build persistent index once (FTS5 + pre-fitted TF-IDF + pre-tokenized sets)
    t_idx = time.perf_counter()
    db = sqlite3.connect(':memory:')
    db.execute('CREATE VIRTUAL TABLE f USING fts5(id UNINDEXED, body)')
    db.executemany('INSERT INTO f VALUES(?,?)', [(d['id'], d['text']) for d in docs])
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b')
    mat = vec.fit_transform([d['text'] for d in docs])
    doc_ids = [d['id'] for d in docs]
    by_time = sorted(docs, key=lambda d: (d.get('time') or '', d['id']), reverse=True)
    index_build_ms = (time.perf_counter() - t_idx) * 1000.0

    def warm_query(qtext: str, ctx: dict[str, str]) -> list[str]:
        qterms = terms(qtext)
        fts_q = ' OR '.join('"' + x + '"' for x in qterms)
        kw_ids = [r[0] for r in db.execute('SELECT id FROM f WHERE f MATCH ? ORDER BY bm25(f), id LIMIT 100', (fts_q,)).fetchall()]
        qv = vec.transform([qtext])
        scores_v = (mat @ qv.T).toarray().ravel()
        top_idx = np.argpartition(scores_v, -100)[-100:]
        top_idx = top_idx[np.argsort(-scores_v[top_idx])]
        lex_ids = [doc_ids[i] for i in top_idx if scores_v[i] > 0]
        matched = set(kw_ids) | set(lex_ids)
        temp_ids = [d['id'] for d in by_time if d['id'] in matched][:100]
        ctx_ids = [d['id'] for d in by_time if d['id'] in matched and all(ctx.get(k) == v for k, v in d['context'].items())][:100]
        fused = fuse(
            {'keyword': kw_ids, 'lexical_tfidf': lex_ids, 'temporal': temp_ids, 'context': ctx_ids},
            {'keyword': 1.0, 'lexical_tfidf': 1.0, 'temporal': 0.8, 'context': 1.2},
        )
        return sorted(fused, key=lambda i: (-fused[i], i))[:5]

    warm_query(queries[0][0], queries[0][1])  # warm-up
    lat_ms = []
    for qtext, ctx in queries:
        t0 = time.perf_counter()
        warm_query(qtext, ctx)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    db.close()

    # 2. Measure current uncached rank() rebuild path on 5 queries for honest comparison
    cold_ms = []
    for qtext, ctx in queries[:5]:
        t0 = time.perf_counter()
        rank(qtext, docs, 'prism', ctx)
        cold_ms.append((time.perf_counter() - t0) * 1000.0)

    p95 = float(np.percentile(lat_ms, 95))
    return {
        'n_memories': n_docs,
        'n_queries': n_queries,
        'backend': 'Warm persistent SQLite FTS5 + pre-fit TF-IDF + temporal + context RRF',
        'index_build_ms': round(index_build_ms, 2),
        'p50_ms': round(float(np.percentile(lat_ms, 50)), 2),
        'p95_ms': round(p95, 2),
        'p99_ms': round(float(np.percentile(lat_ms, 99)), 2),
        'uncached_rank_rebuild_p50_ms': round(float(np.percentile(cold_ms, 50)), 2),
        'uncached_rank_rebuild_n_queries': 5,
        'target_p95_ms': 500,
        'target_met': bool(p95 <= 500.0),
    }


def _failure_analysis(data: dict[str, Any], prism_rows: list[dict[str, Any]]) -> dict[str, Any]:
    truth_lookup = {p['user_id']: p['hidden_truth'] for p in data['personas']}
    counts = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors = [r for r in prism_rows if not r['correct']]
    for r in errors:
        qtype = r['type']
        if qtype == 'past':
            cat = 'past_state_superseded_or_unpromoted' if r['answer'] == ABSTAIN else 'past_state_wrong_value'
        elif qtype == 'current':
            cat = 'current_unpromoted_or_contested' if r['answer'] == ABSTAIN else 'current_noise_or_confounded'
        elif qtype == 'context':
            cat = 'context_hidden_or_confounded' if r['answer'] == ABSTAIN else 'context_wrong_branch'
        elif qtype == 'bundle':
            cat = 'bundle_partial_abstention' if ABSTAIN in str(r['answer']) else 'bundle_value_mismatch'
        elif qtype == 'unanswerable':
            cat = 'unanswerable_false_positive'
        else:
            cat = 'other'
        counts[cat] += 1
        if len(examples[cat]) < 3:
            examples[cat].append({
                'question_id': r['question_id'],
                'type': qtype,
                'expected': r['expected'],
                'returned': r['answer'],
                'returned_count': r['returned'],
            })
    return {
        'total_errors': len(errors),
        'total_questions': len(prism_rows),
        'by_cause': dict(counts.most_common()),
        'examples': dict(examples),
    }


def run_extended(split: str = 'test', include_10k_latency: bool = True) -> tuple[Path, dict[str, Any]]:
    dev_data, dev_hash = _load_split('dev')
    test_data, test_hash = _load_split(split)
    t_start = time.time()

    variants = [
        'prism_full',
        'no_episode_grouping',
        'no_quality_missingness',
        'no_hypothesis_test_last_write',
        'no_decay',
        'no_routing',
        'with_superseded_and_candidates',
        'with_raw_episode_fallback',
        'no_persona_memory',
    ]
    ablations: dict[str, Any] = {}
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    for v in variants:
        summary, rows = _score_variant(test_data, v)
        ablations[v] = summary
        variant_rows[v] = rows

    # Persona Memory auxiliary views (3-tier summary, rollups, entity graph,
    # grounded brief, surprise tracker) are consumed by the agent/API paths;
    # the deterministic closed-option diagnostic reads approved beliefs and
    # evidence directly. This row makes that boundary explicit instead of
    # claiming an unmeasured gain.
    ablations['no_persona_memory']['persona_memory_extensions_enabled'] = False
    ablations['no_persona_memory']['interpretation'] = (
        'Persona Memory auxiliary views disabled; closed-option retrieval/answering '
        'does not consume them, so an unchanged score is the expected result.'
    )
    ref_rows = variant_rows['prism_full']
    for v in variants:
        if v == 'prism_full':
            ablations[v]['vs_prism_full_current'] = {'delta_pp': 0.0, 'ci95_pp': [0.0, 0.0], 'mcnemar_p': 1.0}
            ablations[v]['vs_prism_full_all'] = {'delta_pp': 0.0, 'ci95_pp': [0.0, 0.0], 'mcnemar_p': 1.0}
        else:
            ablations[v]['vs_prism_full_current'] = _paired_comparison(variant_rows[v], ref_rows, 'current')
            ablations[v]['vs_prism_full_all'] = _paired_comparison(variant_rows[v], ref_rows, 'all')

    # Compare the best diagnostic improvement against frozen prism_full & baselines
    baseline_types = _baseline_by_type(test_data)
    dynamics = _hidden_truth_dynamics(test_data)
    calib = _calibration(dev_data, test_data)
    ref_valid = _reference_validity_audit(test_data)
    fb_gain = _feedback_gain(test_data)
    storage = _storage_and_redundancy(test_data)
    latency = _latency_10k() if include_10k_latency else {'status': 'SKIPPED'}
    failures = _failure_analysis(test_data, ref_rows)

    run_id = f'extended-eval-{split}-{uuid.uuid4().hex[:10]}'
    result = {
        'run_id': run_id,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'git_commit': _git_commit(),
        'config_hash': sha(ROOT / 'configs' / 'frozen.yaml') if (ROOT / 'configs' / 'frozen.yaml').exists() else None,
        'dev_dataset_hash': dev_hash,
        'dataset_hash': test_hash,
        'split': split,
        'hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'python': sys.version},
        'scope': 'real local deterministic evaluation (no mock LLM, no vendor scores); extends offline protocol without mutating frozen.yaml',
        'ablations': ablations,
        'baseline_by_type': baseline_types,
        'hidden_truth_dynamics': dynamics,
        'calibration': calib,
        'reference_validity': ref_valid,
        'feedback_gain': fb_gain,
        'storage_and_redundancy': storage,
        'latency_10k': latency,
        'failure_analysis': failures,
        'elapsed_s': round(time.time() - t_start, 2),
    }
    out = ROOT / 'results' / f'{run_id}.json'
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return out, result
