"""Held-out action-prediction evaluation for the 4 rich personas.

Chronological 70/30 split per persona. The Store is seeded with ONLY the
training-period events/policies, then the action agent (or deterministic
memory fallback) predicts each held-out interaction's action from:
    relationship, activity, busy_state, place, part_of_day

This evaluates PRISM's scope: action prediction only. No reply text is
requested, scored, or stored.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prism_memory.agentic.persona_agent import action_evidence_summary, run_persona_agent
from prism_memory.eval.personas4 import ACTIONS, RELATIONSHIPS, generate_personas4
from prism_memory.policy.access import Principal
from prism_memory.schema.models import Observation, Policy
from prism_memory.storage.store import Store

ROOT = Path(__file__).resolve().parents[3]
AUTHORIZATION = 'not_determined_by_memory'
TEST_FRACTION = 0.30


def _interaction_rec_id(pid: str, event_index: int) -> str:
    return f'{pid}-ep-{event_index:03d}'


def heldout_split(persona: dict[str, Any], *, train_fraction: float = 0.70) -> dict[str, Any]:
    """Return chronological train/test interactions and train-only observations."""
    pid = persona['user_id']
    logs = sorted(persona['interactions'], key=lambda x: (x['timestamp'], x['event_index']))
    cut = int(len(logs) * train_fraction)
    train_logs, test_logs = logs[:cut], logs[cut:]
    test_rec_ids = {_interaction_rec_id(pid, int(r['event_index'])) for r in test_logs}
    train_events = [e for e in persona['events'] if e.get('recording_id') not in test_rec_ids]
    return {
        'user_id': pid,
        'train_interactions': train_logs,
        'test_interactions': test_logs,
        'train_events': train_events,
        'policies': persona['policies'],
        'cutoff_timestamp': test_logs[0]['timestamp'] if test_logs else None,
    }


def _seed_store(split: dict[str, Any], *, limit_events: int | None = None) -> Store:
    store = Store(':memory:')
    obs = [Observation.model_validate(e) for e in split['train_events']]
    if limit_events is not None:
        obs = obs[:max(0, limit_events)]
    if obs:
        store.batch(obs)
    for pol in split['policies']:
        store.policy_put(Policy.model_validate(pol))
    return store


def _situation(row: dict[str, Any]) -> dict[str, Any]:
    situation = {
        'relationship': row['relationship'],
        'activity': row['activity'],
        'busy_state': row['busy_state'],
        'place': row['place'],
        'part_of_day': row['part_of_day'],
    }
    situation['context'] = dict(situation)
    return situation


DIRECT_SYSTEM = (
    'You predict the user\'s most likely action from grounded personal memory. '
    'Choose exactly one action: reply_now, wait, decline, or propose_time. '
    'You receive action_evidence: a read-only summary computed only from approved, active memories '
    '(context-matched, recency-weighted action frequencies for this relationship and busy/free state, '
    'plus recent matching observations with their belief ids). Treat leading_action from action_evidence '
    'as the memory-grounded prior; keep it unless a provided policy or explicit memory clearly supports '
    'another action. '
    'Do NOT write, draft, or suggest message text; downstream decides how/what to say. '
    'Return ONLY valid JSON: {"action": "...", "reasoning": "one concise sentence", '
    '"cited_ids": ["exact memory id from the provided memories"]}. '
    'Only cite IDs present in the provided memories. '
    'Always include "authorization": "not_determined_by_memory".'
)


def _direct_payload(store: Store, principal: Principal, user_id: str, situation: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    with store.lock:
        bs = store.scoped('beliefs', user_id, principal.scopes, principal.sensitivities)
        pols = store.policies(user_id, principal.scopes)
    rel = str(situation.get('relationship') or '')
    approved = [
        b for b in bs
        if b.get('approval_status') == 'approved' and b.get('epistemic_status') == 'active'
    ]

    def _relevant(b: dict[str, Any]) -> bool:
        pred = str(b.get('predicate') or '')
        if pred.startswith('call_action_'):
            return pred == f'call_action_{rel}'
        if pred.startswith('interacted_with_'):
            return False
        return True

    memories = [
        {
            'id': b['id'],
            'statement': b.get('statement') or f"{b.get('predicate')}: {b.get('value')}",
            'memory_type': b.get('memory_type'),
            'confidence': round(float(b.get('confidence', 0.0)), 3),
        }
        for b in approved
        if _relevant(b)
    ]
    # Stable-per-persona fields first and non-action memories before
    # relationship-action memories so prefix caches can reuse them across rows.
    # This changes only JSON/list ordering, not the provided content or citation set.
    ordered_memories = sorted(
        memories,
        key=lambda m: (str(m.get('statement') or '').startswith('call_action_'), str(m.get('id') or '')),
    )
    payload = {
        'user_id': user_id,
        'policies': [p.get('text') for p in pols if p.get('text')],
        'memories': ordered_memories,
        'incoming': {k: v for k, v in situation.items() if k != 'context'},
        'action_evidence': action_evidence_summary(store, principal, user_id, situation),
    }
    return payload, {m['id'] for m in memories}


def run_direct_action(client, store: Store, principal: Principal, user_id: str, situation: dict[str, Any]) -> dict[str, Any]:
    """Single-call grounded action prediction (no tool loop, no reply drafting)."""
    t0 = time.perf_counter()
    payload, seen_ids = _direct_payload(store, principal, user_id, situation)
    reason = 'invalid_final'
    try:
        resp = client.chat([
            {'role': 'system', 'content': DIRECT_SYSTEM},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
        ])
        final = resp.get('final') if isinstance(resp, dict) and 'final' in resp else resp
        if isinstance(final, dict) and final.get('action') in ACTIONS:
            raw_cites = final.get('cited_ids') or []
            if not isinstance(raw_cites, list):
                raw_cites = []
            cites = [str(c) for c in raw_cites if str(c) in seen_ids]
            return {
                'action': final['action'],
                'reasoning': str(final.get('reasoning') or '')[:400],
                'cited_ids': cites,
                'mode': 'llm_direct',
                'fallback_reason': None,
                'model': getattr(client, 'model', None),
                'tool_calls': [],
                'invalid_citations_blocked': len(raw_cites) - len(cites),
                'proposed_memories': [],
                'authorization': AUTHORIZATION,
                'latency_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            }
    except Exception as exc:
        reason = f'llm_error:{type(exc).__name__}'
    fallback = run_persona_agent(None, store, principal, user_id, situation)
    fallback['fallback_reason'] = reason
    fallback['latency_ms'] = round((time.perf_counter() - t0) * 1000.0, 2)
    return fallback


def _approved_ids(store: Store, principal: Principal) -> set[str]:
    with store.lock:
        bs = store.scoped('beliefs', principal.user_id, principal.scopes, principal.sensitivities)
    return {
        b['id'] for b in bs
        if b.get('approval_status') == 'approved' and b.get('epistemic_status') == 'active'
    }


def _score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {
            'total': 0, 'action_accuracy': 0.0, 'valid_action_rate': 0.0,
            'cited_rate': 0.0, 'citation_validity_rate': 0.0,
            'authorization_invariant_rate': 0.0, 'action_only_scope_rate': 0.0,
            'fallback_rate': 0.0, 'invalid_citations_blocked_total': 0,
            'by_persona': {}, 'by_relationship': {}, 'confusion': {}, 'latency_ms': {},
        }

    def rate(key: str) -> float:
        return round(sum(1 for r in rows if r.get(key)) / n, 6)

    def grouped(key: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[str(r.get(key))].append(r)
        for k, vals in sorted(buckets.items()):
            out[k] = {
                'n': len(vals),
                'accuracy': round(sum(1 for r in vals if r.get('correct')) / len(vals), 6),
                'fallback_rate': round(sum(1 for r in vals if r.get('mode') not in ('llm_agent', 'llm_direct')) / len(vals), 6),
            }
        return out

    confusion: dict[str, dict[str, int]] = {}
    for r in rows:
        exp = r.get('expected_action') or 'unknown'
        pred = r.get('predicted_action') or 'invalid'
        confusion.setdefault(exp, {})
        confusion[exp][pred] = confusion[exp].get(pred, 0) + 1

    lat = sorted(float(r.get('latency_ms') or 0.0) for r in rows)
    modes = Counter(str(r.get('mode')) for r in rows)
    return {
        'total': n,
        'action_accuracy': rate('correct'),
        'valid_action_rate': rate('valid_action'),
        'cited_rate': rate('cited_any'),
        'citation_validity_rate': rate('citations_valid'),
        'authorization_invariant_rate': rate('authorization_ok'),
        'action_only_scope_rate': rate('action_only'),
        'fallback_rate': round(sum(1 for r in rows if r.get('mode') not in ('llm_agent', 'llm_direct')) / n, 6),
        'modes': dict(modes),
        'invalid_citations_blocked_total': sum(int(r.get('invalid_citations_blocked') or 0) for r in rows),
        'by_persona': grouped('user_id'),
        'by_relationship': grouped('relationship'),
        'confusion': {k: dict(sorted(v.items())) for k, v in sorted(confusion.items())},
        'latency_ms': {
            'p50': round(lat[n // 2], 2),
            'p95': round(lat[min(n - 1, int(n * 0.95))], 2),
            'mean': round(sum(lat) / n, 2),
        },
    }


def _evaluate_model(
    client,
    data: dict[str, Any],
    *,
    max_interactions_per_persona: int | None = None,
    strategy: str = 'agent',
    rows: list[dict[str, Any]] | None = None,
    baseline_rows: list[dict[str, Any]] | None = None,
    completed: set[tuple[str, str]] | None = None,
    on_row=None,
    max_new_rows: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = rows if rows is not None else []
    baseline_rows = baseline_rows if baseline_rows is not None else []
    completed = completed if completed is not None else set()
    new_rows = 0
    for persona in data['personas']:
        pid = persona['user_id']
        split = heldout_split(persona)
        test_rows = split['test_interactions']
        if max_interactions_per_persona is not None:
            test_rows = test_rows[:max(0, max_interactions_per_persona)]
        store = _seed_store(split)
        try:
            principal = Principal(user_id=pid, role='owner', scopes=['general'], sensitivities=['general'])
            valid_ids = _approved_ids(store, principal)
            for row in test_rows:
                expected = row['action']
                row_key = (pid, f"{row.get('timestamp', '')}#{row.get('event_index')}")
                if row_key in completed:
                    continue
                if max_new_rows is not None and new_rows >= max_new_rows:
                    return rows, baseline_rows
                situation = _situation(row)
                if client is None:
                    res = run_persona_agent(None, store, principal, pid, situation)
                    rows.append(_row(res, row, expected, valid_ids, pid))
                else:
                    res = (run_direct_action(client, store, principal, pid, situation)
                           if strategy == 'direct' else
                           run_persona_agent(client, store, principal, pid, situation))
                    rows.append(_row(res, row, expected, valid_ids, pid))
                    base = run_persona_agent(None, store, principal, pid, situation)
                    baseline_rows.append(_row(base, row, expected, valid_ids, pid))
                completed.add(row_key)
                new_rows += 1
                if on_row is not None:
                    on_row(rows, baseline_rows)
        finally:
            store.close()
    return rows, baseline_rows


def _row(res: dict[str, Any], row: dict[str, Any], expected: str, valid_ids: set[str], user_id: str) -> dict[str, Any]:
    predicted = res.get('action')
    cites = [str(c) for c in (res.get('cited_ids') or [])]
    valid_action = predicted in ACTIONS
    row_out = {
        'id': f"{row.get('timestamp','')}#{row.get('event_index')}",
        'user_id': user_id,
        'relationship': row['relationship'],
        'activity': row['activity'],
        'busy_state': row['busy_state'],
        'place': row['place'],
        'part_of_day': row['part_of_day'],
        'expected_action': expected,
        'predicted_action': predicted,
        'correct': bool(valid_action and predicted == expected),
        'valid_action': valid_action,
        'cited_ids': cites,
        'cited_any': bool(cites),
        'citations_valid': all(c in valid_ids for c in cites),
        'invalid_citations_blocked': int(res.get('invalid_citations_blocked') or 0),
        'authorization_ok': res.get('authorization') == AUTHORIZATION,
        'action_only': 'reply_as_persona' not in res,
        'mode': res.get('mode'),
        'fallback_reason': res.get('fallback_reason'),
        'model': res.get('model'),
        'latency_ms': res.get('latency_ms'),
    }
    return row_out


def evaluate_persona_actions(
    client=None,
    data: dict[str, Any] | None = None,
    *,
    max_interactions_per_persona: int | None = None,
    strategy: str = 'agent',
    out_path: Path | None = None,
    write: bool = True,
    checkpoint_path: Path | None = None,
    max_new_rows: int | None = None,
) -> dict[str, Any]:
    """Evaluate action prediction on a leakage-free chronological 70/30 split.

    Optional checkpoint_path persists completed rows so a long local-model run can
    resume after interruption; completed rows are loaded and skipped by key.
    Optional max_new_rows bounds one call for chunked execution; the final artifact
    is written only once all rows are complete.
    """
    if strategy not in ('agent', 'direct'):
        raise ValueError('strategy must be agent or direct')
    if max_new_rows is not None and max_new_rows < 1:
        raise ValueError('max_new_rows must be a positive integer')
    dataset = data or generate_personas4()
    model_label = getattr(client, 'model', None) if client is not None else None
    data_bytes = json.dumps(dataset, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    dataset_sha256 = hashlib.sha256(data_bytes).hexdigest()
    effective_strategy = strategy if client is not None else 'deterministic_memory_fallback'
    expected_total = 0
    for persona in dataset['personas']:
        n = len(heldout_split(persona)['test_interactions'])
        if max_interactions_per_persona is not None:
            n = min(n, max(0, max_interactions_per_persona))
        expected_total += n

    rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    completed: set[tuple[str, str]] = set()
    prior_wall = 0.0
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        if (
            ckpt.get('dataset_sha256') != dataset_sha256
            or ckpt.get('model') != (model_label or 'deterministic_memory_fallback')
            or ckpt.get('strategy') != effective_strategy
            or ckpt.get('max_interactions_per_persona') != max_interactions_per_persona
        ):
            raise ValueError('checkpoint does not match dataset/model/strategy/limit')
        rows = list(ckpt.get('rows') or [])
        baseline_rows = list(ckpt.get('baseline_rows') or [])
        completed = {(str(r.get('user_id')), str(r.get('id'))) for r in rows}
        prior_wall = float(ckpt.get('wall_s') or 0.0)

    started = time.perf_counter()

    def _save_checkpoint(current_rows: list[dict[str, Any]], current_baseline: list[dict[str, Any]]) -> None:
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_name(checkpoint_path.name + '.tmp')
        ckpt_payload = {
            'dataset_sha256': dataset_sha256,
            'model': model_label or 'deterministic_memory_fallback',
            'strategy': effective_strategy,
            'max_interactions_per_persona': max_interactions_per_persona,
            'rows': current_rows,
            'baseline_rows': current_baseline,
            'wall_s': round(prior_wall + time.perf_counter() - started, 3),
        }
        tmp.write_text(json.dumps(ckpt_payload, indent=2), encoding='utf-8')
        tmp.replace(checkpoint_path)

    rows, baseline_rows = _evaluate_model(
        client, dataset, max_interactions_per_persona=max_interactions_per_persona,
        strategy=strategy, rows=rows, baseline_rows=baseline_rows,
        completed=completed, on_row=_save_checkpoint if checkpoint_path is not None else None,
        max_new_rows=max_new_rows,
    )
    complete = len(rows) == expected_total
    primary = _score_rows(rows)
    baseline = _score_rows(baseline_rows) if client is not None else primary

    result: dict[str, Any] = {
        'schema': 'prism.persona_action_eval.v1',
        'scope': 'action_prediction_only_no_reply_text',
        'dataset': dataset.get('dataset'),
        'dataset_sha256': dataset_sha256,
        'split': 'chronological_70_30_train_only_store',
        'max_interactions_per_persona': max_interactions_per_persona,
        'llm_used': client is not None,
        'strategy': effective_strategy,
        'model': model_label or 'deterministic_memory_fallback',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count()},
        'relationships': list(RELATIONSHIPS),
        'actions': list(ACTIONS),
        'complete': complete,
        'completed_rows': len(rows),
        'expected_rows': expected_total,
        'metrics': primary,
        'deterministic_baseline': baseline if client is not None else None,
        'wall_s': round(prior_wall + time.perf_counter() - started, 3),
    }
    if client is not None:
        result['delta_vs_deterministic_pp'] = round(
            (primary['action_accuracy'] - baseline['action_accuracy']) * 100.0, 2
        )
    else:
        result['delta_vs_deterministic_pp'] = None
    result['rows'] = rows

    if write and complete:
        if out_path is None:
            safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', model_label or 'deterministic_memory_fallback')
            out_path = ROOT / 'results' / f'persona_action_eval_{safe}.json'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
        if checkpoint_path is not None and checkpoint_path.exists():
            checkpoint_path.unlink()
        result['out_path'] = str(out_path)
    return result


if __name__ == '__main__':
    from prism_memory.llm.client import Client

    model = os.getenv('LLM_MODEL')
    res = evaluate_persona_actions(Client() if model else None, write=True)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=2))
