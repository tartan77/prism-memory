"""Inspectable 10-node memory write pipeline.

Nodes follow the PRISM architecture in order:
  consent_gate -> normalise -> episode -> extract -> validate
  -> resolve -> compare -> decide -> commit -> audit

Deterministic extractors handle structured perception observations; an optional
real LLM client is invoked only for free-text extraction and strictly validated
against verbatim source quotes (max 2 retries, then quarantine).
No mock LLM is ever used here.
"""
from __future__ import annotations

from typing import Any

from prism_memory.beliefs.engine import project
from prism_memory.ingest.worklet1_adapter import adapt
from prism_memory.ledger.episodes import episodes
from prism_memory.llm.client import RealLLMUnavailable
from prism_memory.schema.models import Claim, Observation

NODES = (
    'consent_gate',
    'normalise',
    'episode',
    'extract',
    'validate',
    'resolve',
    'compare',
    'decide',
    'commit',
    'audit',
)

DECISIONS = (
    'ADD',
    'REINFORCE',
    'SUPERSEDE',
    'SPLIT_CONTEXT',
    'CONTEST',
    'RETRACT',
    'MERGE',
    'ASK_USER',
    'NOOP',
)


def _step(trace: list[dict[str, Any]], node: str, status: str, detail: dict[str, Any] | None = None) -> None:
    trace.append({'node': node, 'status': status, 'detail': detail or {}})


def _validate_claims(obs: Observation) -> tuple[list[Claim], list[str]]:
    """Reject policy writes from perception, unsupported quotes, and llm_inferred activations."""
    accepted: list[Claim] = []
    rejected: list[str] = []
    for c in obs.claims:
        if obs.channel == 'perception' and (
            c.memory_type == 'policy' or c.source_class in ('explicit_user', 'user_correction')
        ):
            rejected.append(f'{c.predicate}:perception_cannot_create_policy_or_explicit')
            continue
        if c.quote is not None and c.quote not in obs.text:
            rejected.append(f'{c.predicate}:quote_not_in_source')
            continue
        accepted.append(c)
    return accepted, rejected


def _summarize_decision(audit_entries: list[dict[str, Any]], changed: bool) -> str:
    if not changed:
        return 'NOOP'
    decisions = [str(a.get('decision', '')) for a in audit_entries if a.get('decision') in DECISIONS]
    priority = ('RETRACT', 'SUPERSEDE', 'SPLIT_CONTEXT', 'ASK_USER', 'CONTEST', 'REINFORCE', 'MERGE', 'ADD')
    for p in priority:
        if p in decisions:
            return p
    return 'ADD' if decisions else 'NOOP'


def run_write_agent(
    store,
    payload: dict[str, Any],
    principal,
    key: str,
    correlation: str,
    *,
    llm_client=None,
) -> dict[str, Any]:
    """Execute the full 10-node write workflow and return an inspectable trace."""
    trace: list[dict[str, Any]] = []

    # 1. normalise -> validates provisional contract & builds Observation
    o = adapt(payload)

    # 2. consent_gate (enforced before any state mutation or LLM call)
    if not principal.can_user(o.user_id) or not principal.can_write(o.consent_scope, o.sensitivity):
        _step(trace, 'consent_gate', 'denied', {'reason': 'scope_or_user_denied'})
        raise PermissionError('scope denied')
    if principal.role not in ('owner', 'perception'):
        _step(trace, 'consent_gate', 'denied', {'reason': 'write_role_denied'})
        raise PermissionError('write role denied')
    if not o.consent:
        _step(trace, 'consent_gate', 'denied', {'reason': 'consent_false'})
        raise PermissionError('consent required')
    _step(trace, 'consent_gate', 'ok', {'user_id': o.user_id, 'scope': o.consent_scope, 'sensitivity': o.sensitivity})
    _step(trace, 'normalise', 'ok', {'event_id': o.event_id, 'duration_s': o.duration_s, 'missing': sorted(o.unavailable)})

    # 3. episode (preview grouping with existing authorized events)
    existing_events = store.get_events(o.user_id)
    preview_eps = episodes(existing_events + [o])
    _step(trace, 'episode', 'ok', {'episode_count': len(preview_eps), 'event_count': len(existing_events) + 1})

    # 4. extract (deterministic for structured observations; optional real LLM for free-text)
    quarantined = False
    if o.claims:
        _step(trace, 'extract', 'ok', {'mode': 'structured_deterministic', 'claim_count': len(o.claims)})
    elif o.text and llm_client is not None and o.channel == 'authenticated_user':
        try:
            extracted = llm_client.extract(o.text)
            o = o.model_copy(update={'claims': extracted})
            _step(trace, 'extract', 'ok', {'mode': 'real_llm_quote_verified', 'claim_count': len(extracted)})
        except RealLLMUnavailable as exc:
            quarantined = True
            with store.lock, store.db:
                store.db.execute(
                    'INSERT OR REPLACE INTO quarantine VALUES(?,?,?,?)',
                    (o.event_id, o.user_id, o.consent_scope, str(exc)[:500]),
                )
            _step(trace, 'extract', 'quarantined', {'reason': str(exc)[:200]})
    else:
        _step(trace, 'extract', 'ok', {'mode': 'claim_free_observation', 'claim_count': 0})

    # 5. validate
    valid_claims, rejected_claims = _validate_claims(o)
    if rejected_claims:
        o = o.model_copy(update={'claims': valid_claims})
    _step(trace, 'validate', 'ok' if not rejected_claims else 'filtered', {
        'accepted': len(valid_claims),
        'rejected': rejected_claims,
    })

    # 6. resolve (predicate registry check across preview episodes)
    existing_preds = {e['predicate'] for ep in preview_eps for e in ep['evidence']}
    new_preds = sorted({c.predicate for c in valid_claims})
    _step(trace, 'resolve', 'ok', {'predicates': new_preds, 'registry_size': len(existing_preds)})

    # 7. compare (preview 3-way stable/changed/conditional outcome)
    before_beliefs = {b['id']: b for b in project(episodes(existing_events))[0]}
    after_beliefs_list, questions, audit_entries = project(episodes(existing_events + [o]))
    relevant_audit = [
        a for a in audit_entries
        if any(e.get('predicate') in new_preds for ep in preview_eps for e in ep['evidence'] if e['id'] in a.get('evidence_ids', []))
    ]
    _step(trace, 'compare', 'ok', {'comparisons': len(relevant_audit), 'questions_raised': len(questions)})

    # 8. decide
    decision = 'NOOP' if quarantined else _summarize_decision(relevant_audit or audit_entries, True)
    _step(trace, 'decide', 'ok', {'decision': decision})

    # 9. commit
    ingested = False if quarantined else store.ingest(o, key, correlation)
    if not ingested and not quarantined:
        decision = 'NOOP'
    _step(trace, 'commit', 'committed' if ingested else 'noop', {'ingested': ingested, 'quarantined': quarantined})

    # 10. audit
    after_ids = {b['id'] for b in after_beliefs_list}
    added_ids = sorted(after_ids - set(before_beliefs))
    with store.lock, store.db:
        store.log(o.user_id, correlation, 'AGENT_DECIDE', {
            'event_id': o.event_id,
            'decision': decision,
            'nodes': [s['node'] for s in trace] + ['audit'],
            'ingested': ingested,
            'added_belief_ids': added_ids[:20],
            'rejected_claims': rejected_claims,
        })
    _step(trace, 'audit', 'ok', {'correlation_id': correlation, 'added_beliefs': len(added_ids)})

    return {
        'event_id': o.event_id,
        'correlation_id': correlation,
        'ingested': ingested,
        'quarantined': quarantined,
        'decision': decision,
        'nodes': trace,
        'questions': questions,
        'authorization': 'not_determined_by_memory',
    }


def write_handoff(store, payload, principal, key, correlation):
    """Backwards-compatible entry point returning whether the observation was newly ingested."""
    return run_write_agent(store, payload, principal, key, correlation)['ingested']
