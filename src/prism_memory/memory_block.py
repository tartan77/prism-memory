"""Read-only extended memory block projection (view/API only; database is unchanged).

Surfaces extra attributes on read without persisting or rewriting anything:
- memory tiers ``current`` / ``short_term`` / ``long_term`` (from
  ``inference.persona.classify_tier``)
- age, Bayesian confidence, evidence counts, dominant source class, detectors,
  working-memory TTL/expiry, conflict links and a one-line summary
- relationship levels L1-L4 and transient-anomaly protection

Relationship levels
-------------------
L1 inner circle    mom / dad / parents / family / close friend -> strong affection
L2 extended circle friend / friend-of-friend / colleague       -> a little affection
L3 stranger/service stranger / unknown / delivery / service    -> no affection, verify first
L4 spam/hostile    spam / promo / marketing / scam             -> never kept as a relationship

Anomaly protection
------------------
A transient negative event from an L1/L2 contact (for example a fight followed by a
missed or declined call) is shown as ``anomaly: true`` with
``long_term_memory_affected: false`` and ``relationship_memory_changed: false``.
It never changes the contact's stable relationship level. Only an authenticated
explicit user statement or correction can change relationship memory. The underlying
belief engine already treats relationship memory as a sensitive type that needs
explicit user evidence to become active; this module only computes the read-only
classification and flags for the memory block view.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import html
import json
from typing import Any

from prism_memory.inference.persona import (
    CURRENT_MAX_SECONDS,
    SHORT_TERM_MAX_SECONDS,
    _ref_time,
    classify_tier,
)

AUTHORIZATION = 'not_determined_by_memory'
SCHEMA_VERSION = 'memory_block.v1'
WORKING_TTL_SECONDS = 7200

LEVEL_DEFS: dict[str, dict[str, Any]] = {
    'L1': {
        'label': 'inner_circle',
        'affection': 1.0,
        'trust': 'high',
        'long_term_protected': True,
        'explicit_change_required': True,
        'long_term_memory_policy': 'keep_long_term; change_only_by_explicit_user; anomalies_short_term_only',
        'handling': (
            'Inner circle: notify/escalate; transient conflicts or missed calls stay short-term '
            'anomalies and never change the relationship level.'
        ),
    },
    'L2': {
        'label': 'extended_circle',
        'affection': 0.25,
        'trust': 'medium',
        'long_term_protected': True,
        'explicit_change_required': True,
        'long_term_memory_policy': 'keep_long_term; change_only_by_explicit_user; anomalies_short_term_only',
        'handling': (
            'Extended circle (friend / friend-of-friend / colleague): normal handling with a little '
            'affection; transient conflicts or missed calls stay short-term anomalies and never '
            'change the relationship level.'
        ),
    },
    'L3': {
        'label': 'stranger_or_service',
        'affection': 0.0,
        'trust': 'low',
        'long_term_protected': False,
        'explicit_change_required': True,
        'long_term_memory_policy': 'short_term_only; verify_before_trust; promote_only_by_explicit_user',
        'handling': (
            'Stranger/service: verify before trusting; keep only short-term episodic evidence; '
            'promote to a real relationship only when the user explicitly says so.'
        ),
    },
    'L4': {
        'label': 'spam_or_hostile',
        'affection': -1.0,
        'trust': 'untrusted',
        'long_term_protected': False,
        'explicit_change_required': True,
        'long_term_memory_policy': 'never_store_as_relationship; auto_decline; do_not_notify',
        'handling': (
            'Spam/hostile: auto_decline/block; never store as a relationship or long-term memory; '
            'do not surface as a contact.'
        ),
    },
}

# Labels are matched as whole normalized labels, never single words inside a
# compound label (so "delivery partner" and "ex-wife" are not L1).
_L1_WORDS = {
    'mom', 'mother', 'mum', 'maa', 'amma', 'dad', 'father', 'papa', 'appa',
    'parent', 'parents', 'family', 'family_member', 'family_members',
    'grandma', 'grandpa', 'grandmother', 'grandfather', 'aunt', 'uncle',
    'sibling', 'brother', 'sister', 'spouse', 'wife', 'husband', 'partner',
    'child', 'son', 'daughter', 'guardian',
    'close_friend', 'close_friends', 'best_friend', 'best_friends', 'bestie',
    'boyfriend', 'girlfriend', 'fiance', 'fiancee', 'inner_circle',
}
_L4_WORDS = {
    'spam', 'spammer', 'promo', 'promotion', 'promotions', 'marketing', 'marketer',
    'advertisement', 'telemarketer', 'telemarketing', 'scam', 'scammer', 'fraud',
    'phishing', 'prank', 'blocked', 'harasser', 'harassment', 'hostile', 'unsolicited',
}
_L2_WORDS = {
    'friend', 'friends', 'friend_of_friend', 'friends_of_friends', 'fof', 'colleague',
    'colleagues', 'coworker', 'coworkers', 'co_worker', 'classmate', 'classmates',
    'teammate', 'teammates', 'acquaintance', 'neighbour', 'neighbor', 'mentor',
    'batchmate', 'extended_circle', 'manager', 'boss', 'roommate', 'roommates',
}
_L3_WORDS = {
    'stranger', 'strangers', 'unknown', 'service', 'delivery_person', 'delivery',
    'courier', 'vendor', 'support', 'other', 'guest', 'visitor', 'unknown_number',
    'new_contact', 'contact', 'stranger_or_service',
}

_CONFLICT_KEYWORDS = (
    'fight', 'argument', 'conflict', 'quarrel', 'dispute', 'missed_call', 'missedcall',
    'ignored', 'not_pick', 'notpick', 'didnt_pick', 'did_not_pick', 'unfriend',
    'blocked_contact', 'block_contact', 'avoid', 'avoided', 'angry', 'upset', 'rude',
    'breakup', 'broke_up', 'falling_out', 'estrang', 'cold_war', 'no_contact',
)
_NEG_RELATION_VALUES = {
    'not_friend', 'no_longer_friend', 'unfriend', 'unfriended', 'removed', 'ended',
    'blocked', 'stranger', 'former_friend', 'ex_friend', 'ex', 'false', 'no', 'none',
}
_CHANGE_PREDICATE_KEYS = (
    'relationship_status', 'friend_status', 'relation_status', 'contact_status',
    'unfriend', 'relationship_change',
)


def _norm(value: Any) -> str:
    text = str(value if value is not None else '').strip().lower()
    if text.startswith('contact:'):
        text = text.split(':', 1)[1].strip()
    for ch in ('-', ' ', '/'):
        text = text.replace(ch, '_')
    return text.strip('_')


def relationship_level(relationship: Any) -> dict[str, Any]:
    """Classify a whole relationship label into L1-L4 with handling metadata."""
    raw = relationship if relationship is None else str(relationship)
    key = _norm(relationship)
    if not key:
        level = 'L3'
    elif key in _L1_WORDS:
        level = 'L1'
    elif key in _L4_WORDS:
        level = 'L4'
    elif key in _L2_WORDS:
        level = 'L2'
    else:
        level = 'L3'
    return {'relationship': raw, 'level': level, **LEVEL_DEFS[level]}


def _parse_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


_GENERIC_CONTACTS = {'unknown', 'none', 'unknown_number', 'unknown_contact', 'private_number', 'withheld'}
_STATUS_PREDICATES = {
    'relationship_status', 'friend_status', 'relation_status', 'contact_status',
    'unfriend', 'relationship_change', 'relationship', 'relationship_type', 'relationship_label',
}
_NON_LABEL_VALUES = {
    'yes', 'true', 'no', 'false', 'none', 'active', 'approved', 'pending', 'candidate',
    'always_answer', 'reply_now', 'wait', 'decline', 'propose_time',
}


def _infer_label_from_predicate(predicate: Any) -> str | None:
    pred = _norm(predicate)
    for prefix in ('call_action_', 'interacted_with_', 'from_', 'with_'):
        if pred.startswith(prefix) and len(pred) > len(prefix):
            return _norm(pred[len(prefix):])
    if pred.endswith('_status'):
        base = pred[:-len('_status')]
        if base and base not in ('relationship', 'relation', 'contact'):
            return _norm(base)
    if pred.endswith('_priority'):
        base = pred[:-len('_priority')]
        if base:
            return _norm(base)
    return None


def _evidence_identity(ev: dict[str, Any]) -> tuple[str | None, str | None, int]:
    """Return (person key, relationship label, label priority)."""
    ctx = ev.get('context') or {}
    rel = _norm(ctx.get('relationship'))
    counterpart = _norm(ctx.get('counterpart'))
    if counterpart in _GENERIC_CONTACTS:
        counterpart = ''
    inferred = _infer_label_from_predicate(ev.get('predicate'))
    label = rel or inferred or counterpart or None
    priority = 2 if rel else (1 if inferred else 0)
    person = counterpart or label
    return (person or None), (label or None), priority


def _evidence_relationship(ev: dict[str, Any]) -> str | None:
    person, label, _ = _evidence_identity(ev)
    return label or person


def _evidence_person(ev: dict[str, Any]) -> str | None:
    person, _, _ = _evidence_identity(ev)
    return person


def _belief_relationships(belief: dict[str, Any], belief_evidence: list[dict[str, Any]]) -> list[str]:
    out: set[str] = set()
    ctx = belief.get('context_scope') or {}
    if ctx.get('relationship'):
        out.add(_norm(ctx['relationship']))
    if ctx.get('counterpart'):
        cp = _norm(ctx['counterpart'])
        if cp and cp not in _GENERIC_CONTACTS:
            out.add(cp)
    for ev in belief_evidence:
        rel = _evidence_relationship(ev)
        if rel:
            out.add(rel)
    pred = _norm(belief.get('predicate'))
    for prefix in ('call_action_', 'interacted_with_'):
        if pred.startswith(prefix) and len(pred) > len(prefix):
            out.add(_norm(pred[len(prefix):]))
    if pred.endswith('_priority'):
        out.add(_norm(pred[:-len('_priority')]))
    return sorted(x for x in out if x)


def _is_negative_relationship_value(value: Any) -> bool:
    val = _norm(value)
    if not val:
        return False
    if val in _NEG_RELATION_VALUES:
        return True
    tokens = {t for t in val.split('_') if t}
    if tokens & {'removed', 'unfriend', 'unfriended', 'blocked', 'ended', 'former', 'ex', 'no_longer', 'not_friend'}:
        return True
    return val.startswith(('no_longer_', 'not_friend', 'ex_', 'former_', 'unfriend'))


def _is_explicit_relationship_change(ev: dict[str, Any]) -> bool:
    if ev.get('source_class') not in ('explicit_user', 'user_correction'):
        return False
    pred = _norm(ev.get('predicate'))
    typ = ev.get('memory_type')
    if not (typ == 'relationship' or any(k in pred for k in _CHANGE_PREDICATE_KEYS)):
        return False
    if ev.get('polarity') == -1 or ev.get('supersede'):
        return True
    return _is_negative_relationship_value(ev.get('value'))


def _is_status_statement(ev: dict[str, Any]) -> bool:
    if ev.get('source_class') not in ('explicit_user', 'user_correction'):
        return False
    pred = _norm(ev.get('predicate'))
    if not (pred in _STATUS_PREDICATES or pred.endswith('_status')):
        return False
    return ev.get('memory_type') == 'relationship' or pred in _STATUS_PREDICATES or any(
        k in pred for k in _CHANGE_PREDICATE_KEYS
    )


def _tier_for_age(observed_at: datetime | None, ref: datetime) -> str:
    if observed_at is None:
        return 'short_term'
    age = max(0.0, (ref - observed_at).total_seconds())
    return 'current' if age <= CURRENT_MAX_SECONDS else 'short_term'


def _dominant_source(evs: list[dict[str, Any]]) -> str | None:
    counts = Counter(str(e.get('source_class') or 'unknown') for e in evs)
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _build_relationship_summaries(
    beliefs: list[dict[str, Any]],
    belief_evidence: dict[str, list[dict[str, Any]]],
    all_evidence: list[dict[str, Any]],
    ref: datetime,
) -> tuple[list[dict[str, Any]], dict[str, bool], set[str], set[str]]:
    """Return per-person relationship summaries plus maps for per-record annotation.

    A person is identified by counterpart/contact when present; otherwise the
    relationship label itself is the key.  Returns
    ``(summaries, anomaly_map, anomaly_evidence_ids, changed_evidence_ids)``.
    """
    evidence_by_person: dict[str, list[tuple[dict[str, Any], str | None, int, int]]] = defaultdict(list)
    for idx, ev in enumerate(all_evidence):
        person, label, priority = _evidence_identity(ev)
        if person:
            evidence_by_person[person].append((ev, label, priority, idx))

    beliefs_by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in beliefs:
        evs = belief_evidence.get(b['id'], [])
        persons: set[str] = set()
        for ev in evs:
            person = _evidence_person(ev)
            if person:
                persons.add(person)
        if not persons:
            ctx = b.get('context_scope') or {}
            counterpart = _norm(ctx.get('counterpart'))
            if counterpart and counterpart not in _GENERIC_CONTACTS:
                persons.add(counterpart)
            elif ctx.get('relationship'):
                persons.add(_norm(ctx['relationship']))
        if not persons:
            for rel in _belief_relationships(b, evs):
                if rel:
                    persons.add(rel)
        for person in sorted(persons):
            beliefs_by_person[person].append(b)
            evidence_by_person.setdefault(person, [])

    people = sorted(set(evidence_by_person) | set(beliefs_by_person))
    anomaly_evidence_ids: set[str] = set()
    changed_evidence_ids: set[str] = set()
    anomaly_map: dict[str, bool] = {}
    summaries: list[dict[str, Any]] = []

    for person in people:
        entries = sorted(
            evidence_by_person.get(person, []),
            key=lambda item: (_parse_dt(item[0].get('observed_at')) or datetime.min.replace(tzinfo=timezone.utc), item[3]),
        )
        rel_evs = [item[0] for item in entries]
        rel_bs = beliefs_by_person.get(person, [])

        label_candidates = [
            (priority, _parse_dt(ev.get('observed_at')) or datetime.min.replace(tzinfo=timezone.utc), idx, label)
            for ev, label, priority, idx in entries if label
        ]
        base_label = max(label_candidates)[3] if label_candidates else person
        info = relationship_level(base_label)
        level = info['level']

        status_entries = [
            item for item in entries if _is_status_statement(item[0])
        ]
        effective_level = level
        effective_label = base_label
        relationship_memory_changed = False
        changed_evidence_ids_for_person: list[str] = []
        if status_entries:
            latest_ev, _, _, _ = max(
                status_entries,
                key=lambda item: (
                    _parse_dt(item[0].get('observed_at')) or datetime.min.replace(tzinfo=timezone.utc),
                    item[3],
                ),
            )
            value = _norm(latest_ev.get('value'))
            is_negative = (
                latest_ev.get('polarity') == -1
                or bool(latest_ev.get('supersede'))
                or _is_negative_relationship_value(value)
            )
            if is_negative:
                value_level = relationship_level(value)['level'] if value else 'L3'
                effective_level = 'L4' if value and value_level == 'L4' else 'L3'
                effective_label = value or 'removed'
            else:
                candidate = value if value and value not in _NON_LABEL_VALUES else base_label
                effective_label = candidate or base_label
                effective_level = relationship_level(effective_label)['level']
            relationship_memory_changed = effective_level != level
            if relationship_memory_changed:
                changed_evidence_ids_for_person = [latest_ev['id']]

        for eid in changed_evidence_ids_for_person:
            changed_evidence_ids.add(eid)

        anomaly_ids: list[str] = []
        anomaly_belief_ids: set[str] = set()
        if effective_level in ('L1', 'L2') and not relationship_memory_changed:
            for ev in rel_evs:
                if _is_explicit_relationship_change(ev):
                    continue
                related_bs = [b for b in rel_bs if ev['id'] in set(b.get('evidence_ids') or [])]
                nonstable = (not related_bs) or any(
                    b.get('epistemic_status') != 'active' or b.get('approval_status') != 'approved'
                    for b in related_bs
                )
                observed = _parse_dt(ev.get('observed_at'))
                recent = observed is not None and 0 <= (ref - observed).total_seconds() <= SHORT_TERM_MAX_SECONDS
                text = _norm(ev.get('predicate')) + ' ' + _norm(ev.get('value'))
                conflict = any(k in text for k in _CONFLICT_KEYWORDS)
                # A non-explicit negative relationship-status assertion (e.g. from a
                # perception/ambient source) is a transient suspicion, never a level change.
                neg_rel_assertion = (
                    ev.get('memory_type') == 'relationship'
                    and ev.get('source_class') not in ('explicit_user', 'user_correction')
                    and (
                        _norm(ev.get('value')) in _NEG_RELATION_VALUES
                        or any(k in _norm(ev.get('predicate')) for k in _CHANGE_PREDICATE_KEYS)
                    )
                )
                neg_pol = ev.get('polarity') == -1
                call_withdraw = str(ev.get('predicate') or '').startswith('call_action') and str(ev.get('value') or '').lower() in ('decline', 'wait')
                is_anomaly = False
                if (conflict or neg_pol or neg_rel_assertion) and (recent or nonstable):
                    is_anomaly = True
                elif call_withdraw and nonstable:
                    is_anomaly = True
                if is_anomaly:
                    anomaly_ids.append(ev['id'])
                    for b in related_bs:
                        anomaly_belief_ids.add(b['id'])

        for eid in anomaly_ids:
            anomaly_evidence_ids.add(eid)

        anomaly_times = sorted(t for t in (_parse_dt(e.get('observed_at')) for e in rel_evs if e['id'] in set(anomaly_ids)) if t)
        obs_times = sorted(t for t in (_parse_dt(e.get('observed_at')) for e in rel_evs) if t)
        anomaly = bool(anomaly_ids)
        if anomaly:
            latest = anomaly_times[-1]
            anomaly_tier = _tier_for_age(latest, ref)
            anomaly_age_days = round(max(0.0, (ref - latest).total_seconds()) / 86400.0, 2)
            recommended = (
                f'Do not change the stable {level} relationship memory; keep this as a short-term '
                'anomaly only. Ask the user before acting on it; only an explicit user statement '
                'or correction can change the relationship level.'
            )
        else:
            anomaly_tier = None
            anomaly_age_days = None
            recommended = info['handling']

        summary = {
            'relationship': base_label,
            'relationship_label': base_label,
            'contact': person,
            'counterpart': person,
            'person': person,
            **LEVEL_DEFS[level],
            'level': level,
            'effective_level': effective_level,
            'effective_relationship': effective_label,
            'evidence_count': len(rel_evs),
            'belief_count': len(rel_bs),
            'last_observed_at': _iso(obs_times[-1]) if obs_times else None,
            'relationship_memory_changed': relationship_memory_changed,
            'changed_by': 'explicit_user' if relationship_memory_changed else None,
            'explicit_change_evidence_ids': sorted(changed_evidence_ids_for_person),
            'anomaly': anomaly,
            'anomaly_kind': 'transient_negative_interaction' if anomaly else None,
            'anomaly_evidence_ids': sorted(set(anomaly_ids)),
            'anomaly_count': len(set(anomaly_ids)),
            'anomaly_belief_ids': sorted(anomaly_belief_ids),
            'anomaly_first_seen': _iso(anomaly_times[0]) if anomaly_times else None,
            'anomaly_last_seen': _iso(anomaly_times[-1]) if anomaly_times else None,
            'anomaly_tier': anomaly_tier,
            'anomaly_age_days': anomaly_age_days,
            'long_term_memory_affected': False,
            'protection': (
                'Stable relationship level and relationship-type beliefs are preserved; anomaly '
                'evidence stays short-term and cannot change long-term relationship memory.'
                if anomaly else None
            ),
            'recommended_handling': recommended,
        }
        summaries.append(summary)
        anomaly_map[person] = anomaly

    return summaries, anomaly_map, anomaly_evidence_ids, changed_evidence_ids


def build_memory_block(
    store: Any,
    user_id: str,
    scopes: list[str],
    sensitivities: list[str],
    *,
    as_of: datetime | None = None,
    owner: bool = False,
) -> dict[str, Any]:
    """Build the read-only extended memory block for one user."""
    if as_of is not None and as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)
    with store.lock:
        if as_of is not None:
            from prism_memory.ledger.episodes import episodes as build_episodes
            from prism_memory.beliefs.engine import project
            beliefs = project(build_episodes(store.get_events(user_id, scopes, sensitivities)), as_of)[0]
            beliefs = [
                b for b in beliefs
                if (live := store.lookup('beliefs', b['id'], user_id, scopes, sensitivities))
                and live['approval_status'] != 'rejected'
                and (owner or live['approval_status'] == 'approved')
            ]
            all_evidence = [
                e for e in store.scoped('evidence', user_id, scopes, sensitivities)
                if (o := _parse_dt(e.get('observed_at'))) is None or o <= as_of
            ]
        else:
            beliefs = store.scoped('beliefs', user_id, scopes, sensitivities)
            all_evidence = store.scoped('evidence', user_id, scopes, sensitivities)
        if not owner:
            beliefs = [b for b in beliefs if b.get('approval_status') == 'approved' and b.get('epistemic_status') == 'active']
            allowed = {eid for b in beliefs for eid in (b.get('evidence_ids') or [])}
            all_evidence = [e for e in all_evidence if e.get('id') in allowed]
        policies = store.policies(user_id, scopes)

    ref = as_of if as_of is not None else _ref_time(beliefs, None)
    ev_by_id = {e['id']: e for e in all_evidence if e.get('id')}
    belief_evidence = {
        b['id']: [ev_by_id[eid] for eid in (b.get('evidence_ids') or []) if eid in ev_by_id]
        for b in beliefs
    }

    try:
        from prism_memory.inference.engine import infer
        detectors_by_memory: dict[str, list[str]] = defaultdict(list)
        for item in infer(beliefs):
            detectors_by_memory[item['memory_id']].append(item['detector'])
    except Exception:
        detectors_by_memory = defaultdict(list)

    relationship_summaries, anomaly_map, anomaly_evidence_ids, changed_evidence_ids = _build_relationship_summaries(
        beliefs, belief_evidence, all_evidence, ref
    )
    summary_by_person = {s['contact']: s for s in relationship_summaries}
    beliefs_by_ev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in beliefs:
        for eid in b.get('evidence_ids') or []:
            beliefs_by_ev[eid].append(b)

    min_time = datetime.min.replace(tzinfo=timezone.utc)
    records: list[dict[str, Any]] = []
    for b in beliefs:
        evs = belief_evidence.get(b['id'], [])
        obs_times = sorted(t for t in (_parse_dt(e.get('observed_at')) for e in evs) if t)
        anchor = _parse_dt(b.get('valid_to') or b.get('valid_from'))
        age_seconds = round(max(0.0, (ref - anchor).total_seconds()), 1) if anchor else None
        tier = classify_tier(b, ref)
        labels: list[tuple[int, datetime, int, str]] = []
        belief_persons: set[str] = set()
        for idx, ev in enumerate(evs):
            person, label, priority = _evidence_identity(ev)
            if person:
                belief_persons.add(person)
            if label:
                labels.append((priority, _parse_dt(ev.get('observed_at')) or min_time, idx, label))
        ctx = b.get('context_scope') or {}
        ctx_rel = _norm(ctx.get('relationship'))
        ctx_cp = _norm(ctx.get('counterpart'))
        if ctx_cp in _GENERIC_CONTACTS:
            ctx_cp = ''
        if ctx_rel:
            labels.append((2, min_time, len(evs), ctx_rel))
        if ctx_cp:
            belief_persons.add(ctx_cp)
        if not labels:
            for idx, rel in enumerate(_belief_relationships(b, evs)):
                labels.append((1, min_time, len(evs) + idx, rel))
        primary_rel = max(labels)[3] if labels else (sorted(belief_persons)[0] if belief_persons else None)
        matched = [summary_by_person[p] for p in sorted(belief_persons) if p in summary_by_person]
        if len(matched) == 1:
            rel_summary = matched[0]
        elif matched and len({(m['effective_level'], m['anomaly']) for m in matched}) == 1:
            rel_summary = matched[0]
        else:
            rel_summary = summary_by_person.get(primary_rel) if primary_rel else None
        is_anomaly = any(eid in anomaly_evidence_ids for eid in (b.get('evidence_ids') or []))
        working = b.get('memory_type') == 'working'
        expires_at = None
        if working and anchor is not None:
            expires_at = _iso(anchor.replace(microsecond=0) + timedelta(seconds=WORKING_TTL_SECONDS))
        level_info = relationship_level(primary_rel) if primary_rel else None
        conflicts_with = sorted({
            x.get('memory_id') for x in (b.get('exceptions') or [])
            if isinstance(x, dict) and x.get('memory_id')
        })
        record = dict(b)
        record.update({
            'memory_id': b['id'],
            'record_type': b.get('memory_type'),
            'review_status': b.get('approval_status'),
            'summary': b.get('statement'),
            'tier': tier,
            'age_seconds': age_seconds,
            'age_days': round(age_seconds / 86400.0, 2) if age_seconds is not None else None,
            'evidence_count': len(b.get('evidence_ids') or []),
            'supporting_count': len(b.get('supporting_evidence_ids') or []),
            'contradicting_count': len(b.get('contradicting_evidence_ids') or []),
            'source_class': _dominant_source(evs),
            'source_classes': sorted({str(e.get('source_class') or 'unknown') for e in evs}),
            'last_observed_at': _iso(obs_times[-1]) if obs_times else None,
            'detectors': sorted(set(detectors_by_memory.get(b['id'], []))),
            'ttl_s': WORKING_TTL_SECONDS if working else None,
            'expires_at': expires_at,
            'conflicts_with': conflicts_with,
            'supersedes': sorted({eid for e in evs if e.get('supersede') for eid in (e.get('source_event_ids') or [])}),
            'relationship': primary_rel,
            'relationship_contact': (
                rel_summary['contact'] if rel_summary else (sorted(belief_persons)[0] if len(belief_persons) == 1 else None)
            ),
            'relationship_level': (
                {
                    'level': level_info['level'],
                    **{
                        k: level_info[k]
                        for k in ('label', 'affection', 'trust', 'long_term_protected', 'explicit_change_required', 'handling')
                    },
                }
                if level_info else None
            ),
            'effective_relationship_level': (
                rel_summary['effective_level'] if rel_summary else (level_info['level'] if level_info else None)
            ),
            'anomaly': bool(is_anomaly),
            'anomaly_detail': (
                {
                    'kind': 'transient_negative_interaction',
                    'tier': rel_summary['anomaly_tier'],
                    'long_term_memory_affected': False,
                    'relationship_memory_changed': False,
                    'stable_relationship_level': rel_summary['level'],
                    'protection': rel_summary['protection'],
                    'recommended_handling': rel_summary['recommended_handling'],
                }
                if is_anomaly and rel_summary else None
            ),
            'long_term_protected': level_info['long_term_protected'] if level_info else None,
            'relationship_memory_changed': bool(
                b.get('memory_type') == 'relationship' and any(eid in changed_evidence_ids for eid in (b.get('evidence_ids') or []))
            ),
            'long_term_memory_affected': False if is_anomaly else None,
            'authorization': AUTHORIZATION,
        })
        records.append(record)

    rules: list[dict[str, Any]] = []
    for p in policies:
        rules.append({
            'memory_id': 'policy:' + str(p['id']),
            'id': 'policy:' + str(p['id']),
            'record_type': 'policy',
            'memory_type': 'policy',
            'summary': p['text'],
            'statement': p['text'],
            'predicate': 'policy:' + str(p['id']),
            'value': p['text'],
            'tier': 'long_term',
            'age_seconds': None,
            'age_days': None,
            'confidence': 1.0,
            'assertion_confidence': 1.0,
            'alpha': None,
            'beta': None,
            'polarity': 1,
            'asserted_polarity': 1,
            'epistemic_status': 'active',
            'approval_status': 'approved',
            'review_status': 'approved',
            'evidence_count': 0,
            'supporting_count': 0,
            'contradicting_count': 0,
            'evidence_ids': [],
            'supporting_evidence_ids': [],
            'contradicting_evidence_ids': [],
            'source_class': 'explicit_user',
            'source_classes': ['explicit_user'],
            'last_observed_at': None,
            'detectors': [],
            'ttl_s': None,
            'expires_at': None,
            'conflicts_with': [],
            'supersedes': [],
            'scope': p['scope'],
            'sensitivity': None,
            'context_scope': {},
            'relationship': None,
            'relationship_level': None,
            'effective_relationship_level': None,
            'anomaly': False,
            'anomaly_detail': None,
            'relationship_memory_changed': False,
            'long_term_memory_affected': False,
            'long_term_protected': True,
            'authorization': AUTHORIZATION,
        })

    by_tier = Counter(r['tier'] for r in records)
    by_type = Counter(r['record_type'] for r in records)
    by_status = Counter(f"{r['epistemic_status']}/{r['approval_status']}" for r in records)
    summary = {
        'total_memories': len(records),
        'total_rules': len(rules),
        'by_tier': dict(sorted(by_tier.items())),
        'by_type': dict(sorted(by_type.items())),
        'by_status': dict(sorted(by_status.items())),
        'relationship_count': len(relationship_summaries),
        'anomaly_relationship_count': sum(1 for s in relationship_summaries if s['anomaly']),
        'anomaly_relationships': sorted(s['relationship'] for s in relationship_summaries if s['anomaly']),
    }
    return {
        'schema_version': SCHEMA_VERSION,
        'view': 'read_only_projection',
        'store_persisted': False,
        'user_id': user_id,
        'as_of': ref.isoformat(),
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'authorization': AUTHORIZATION,
        'summary': summary,
        'relationship_levels': relationship_summaries,
        'memories': records,
        'rules': rules,
    }


def _json_details(value: Any) -> str:
    pretty = json.dumps(value, indent=2, ensure_ascii=False, default=str)
    return '<td><details><summary>show JSON</summary><pre>' + html.escape(pretty) + '</pre></details></td>'


def _cell(value: Any) -> str:
    if value is None or value == '':
        return '<td class="n">-</td>'
    return '<td>' + html.escape(str(value)) + '</td>'


def _render_user_block(block: dict[str, Any]) -> str:
    esc = html.escape
    summaries = block.get('relationship_levels') or []
    memories = block.get('memories') or []
    rules = block.get('rules') or []
    summary = block.get('summary') or {}

    badges = ' '.join(
        f'<span class="badge">{esc(k)}: {esc(str(v))}</span>'
        for k, v in (summary.get('by_tier') or {}).items()
    )
    rel_rows = []
    for r in summaries:
        level = r['level']
        anomaly = 'YES - transient only' if r['anomaly'] else 'no'
        anomaly_class = 'warn' if r['anomaly'] else ''
        extra = json.dumps({
            'anomaly_kind': r.get('anomaly_kind'),
            'anomaly_evidence_ids': r.get('anomaly_evidence_ids'),
            'anomaly_belief_ids': r.get('anomaly_belief_ids'),
            'anomaly_first_seen': r.get('anomaly_first_seen'),
            'anomaly_last_seen': r.get('anomaly_last_seen'),
            'anomaly_tier': r.get('anomaly_tier'),
            'long_term_memory_affected': r.get('long_term_memory_affected'),
            'explicit_change_evidence_ids': r.get('explicit_change_evidence_ids'),
        }, indent=2, ensure_ascii=False)
        rel_rows.append(
            '<tr>'
            + _cell(r['relationship'])
            + f'<td><b>{esc(level)}</b> {esc(r["label"])}</td>'
            + _cell(r['affection'])
            + _cell(r['effective_level'])
            + f'<td class="{anomaly_class}">{esc(anomaly)}</td>'
            + _cell(r.get('anomaly_count'))
            + _cell('YES' if r.get('relationship_memory_changed') else 'no')
            + _cell(r.get('long_term_memory_affected'))
            + '<td>' + esc(str(r.get('long_term_memory_policy') or '')) + '</td>'
            + '<td>' + esc(str(r.get('recommended_handling') or '')) + '</td>'
            + _json_details(json.loads(extra))
            + '</tr>'
        )
    rel_head = (
        '<tr><th>relationship</th><th>level</th><th>affection</th><th>effective level</th>'
        '<th>anomaly</th><th>anomaly count</th><th>relationship memory changed</th>'
        '<th>long-term memory affected</th><th>long-term memory policy</th>'
        '<th>handling</th><th>details</th></tr>'
    )

    mem_rows = []
    for r in memories:
        level = r.get('relationship_level') or {}
        rel_text = ''
        if level:
            rel_text = f"{level.get('level')} {level.get('label')}"
            if r.get('effective_relationship_level') and r['effective_relationship_level'] != level.get('level'):
                rel_text += f" (effective {r['effective_relationship_level']})"
        anomaly_text = 'YES' if r.get('anomaly') else 'no'
        anomaly_class = 'warn' if r.get('anomaly') else ''
        conf = r.get('confidence')
        conf_text = f'{conf:.3f}' if isinstance(conf, (int, float)) else '-'
        evidence = f"{r.get('supporting_count', 0)}+/{r.get('contradicting_count', 0)}-"
        mem_rows.append(
            '<tr>'
            + _cell(r.get('memory_id'))
            + _cell(r.get('record_type'))
            + f'<td><b>{esc(str(r.get("tier") or ""))}</b></td>'
            + _cell(f"{r.get('epistemic_status')}/{r.get('approval_status')}")
            + _cell(conf_text)
            + _cell(evidence)
            + _cell(', '.join(r.get('detectors') or []))
            + _cell(rel_text)
            + f'<td class="{anomaly_class}">{anomaly_text}</td>'
            + _cell(r.get('source_class'))
            + _cell(r.get('valid_from'))
            + _cell(r.get('valid_to'))
            + _cell(r.get('expires_at'))
            + '<td><b>' + esc(str(r.get('summary') or '')) + '</b></td>'
            + _json_details(r)
            + '</tr>'
        )
    mem_head = (
        '<tr><th>memory_id</th><th>record_type</th><th>tier</th><th>status</th>'
        '<th>confidence</th><th>evidence (sup/contra)</th><th>detectors</th>'
        '<th>relationship level</th><th>anomaly</th><th>source</th><th>valid from</th>'
        '<th>valid to</th><th>expires at</th><th>what it says</th><th>record_json</th></tr>'
    )

    rule_rows = []
    for r in rules:
        rule_rows.append(
            '<tr>'
            + _cell(r.get('memory_id'))
            + _cell(r.get('record_type'))
            + _cell(r.get('tier'))
            + _cell(r.get('scope'))
            + '<td><b>' + esc(str(r.get('summary') or '')) + '</b></td>'
            + _json_details(r)
            + '</tr>'
        )
    rule_head = '<tr><th>memory_id</th><th>record_type</th><th>tier</th><th>scope</th><th>what it says</th><th>record_json</th></tr>'

    return f"""
<section class="user-block">
<h2>User <small>{esc(str(block.get('user_id')))}</small> <small>{esc(str(block.get('as_of')))}</small></h2>
<p class="meta">authorization: <b>{esc(str(block.get('authorization')))}</b> &middot; view: {esc(str(block.get('view')))} &middot; store_persisted: {esc(str(block.get('store_persisted')))} &middot; schema: {esc(str(block.get('schema_version')))}</p>
<p class="meta">{badges}</p>
<h3 id="relationships-{esc(str(block.get('user_id')))}">relationship levels &amp; anomaly protection <small>({len(summaries)} relationships, {int(summary.get('anomaly_relationship_count', 0))} transient anomalies)</small></h3>
<div class="w"><table>{rel_head}{''.join(rel_rows) or '<tr><td>no relationship evidence</td></tr>'}</table></div>
<h3>memories <small>({len(memories)} rows)</small></h3>
<div class="w"><table>{mem_head}{''.join(mem_rows) or '<tr><td>empty</td></tr>'}</table></div>
<h3>rules / policies <small>({len(rules)} rows)</small></h3>
<div class="w"><table>{rule_head}{''.join(rule_rows) or '<tr><td>empty</td></tr>'}</table></div>
</section>"""


def render_memory_block_html(blocks: dict[str, Any] | list[dict[str, Any]], title: str = 'PRISM memory block') -> str:
    """Render one or more memory-block dicts as a self-contained HTML page."""
    items = blocks if isinstance(blocks, list) else [blocks]
    sections = ''.join(_render_user_block(b) for b in items)
    return f"""<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font:14px system-ui,sans-serif;margin:24px;color:#222}}
h2{{margin-top:28px}}h3{{margin-top:22px}}small{{color:#777;font-weight:400}}
.meta{{color:#555}} .badge{{display:inline-block;background:#eef3f8;border-radius:4px;padding:2px 8px;margin-right:6px}}
.w{{overflow-x:auto}}table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ddd;padding:5px 8px;text-align:left;vertical-align:top;font-size:13px}}
th{{background:#f3f3f3;position:sticky;top:0}}tr:nth-child(even) td{{background:#fafafa}}
.n{{color:#aaa}} pre{{font-size:12px;max-width:560px;overflow:auto}}
.warn{{color:#b00020;font-weight:600}}
input{{padding:6px 10px;width:320px;margin:10px 0}}
</style>
<h1>{html.escape(title)}</h1>
<p><input id="q" placeholder="filter rows, e.g. friend, short_term, L1, anomaly" oninput="f()"></p>
{sections}
<script>function f(){{var q=document.getElementById('q').value.toLowerCase();document.querySelectorAll('tr').forEach(function(r){{if(r.querySelector('th'))return;r.style.display=r.textContent.toLowerCase().indexOf(q)<0?'none':''}})}}</script>"""
