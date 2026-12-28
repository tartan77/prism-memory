"""Ledger -> situation appraiser -> action predictor, emitted as ``claim.v1``.

The pipeline is deliberately read-only on the memory ledger: it reads only
approved + active beliefs inside the caller's authorized scopes, maps
action-tendency beliefs into the gated appraiser's memory shape, runs the
existing rule-based appraiser and predictor, and emits the Team 2 -> 3
``w2_to_w3.claim.v1`` handoff document (schema: ``contracts/claim_v1.schema.json``).

It never authorizes an action (``authorization: not_determined_by_memory``,
``advisory.authoritative: false``) and it never learns from the situation
snapshot. Learning happens only through the authenticated write/feedback paths.
"""
from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from prism_memory.appraise.appraiser import ACTIONS, appraise, predict

CONTRACT = 'w2_to_w3.claim.v1'
CONTRACT_VERSION = '1.3.0-lean'
AUTHORIZATION = 'not_determined_by_memory'
ID_PATTERN = r'^[A-Za-z0-9_.-]{1,128}$'
ACTION_TENDENCY_TYPES = frozenset({'behavioural', 'routine'})
CALL_ACTION_PREFIX = 'call_action_'
ACTION_HORIZON_DEFAULT_MS = 20_000
MAX_HORIZON_MS = 86_400_000
SNAPSHOT_DEFAULTS = {
    'activity': 'unknown',
    'relationship': 'unknown',
    'counterpart': '',
    'urgency': 'low',
    'part_of_day': 'afternoon',
}
EVENT_TYPES = (
    'incoming_call', 'missed_call', 'incoming_message', 'notification_arrival',
    'notification', 'app_switch', 'screen_state_change', 'call_event',
    'calendar_event', 'scheduled_window', 'sensor_anomaly', 'manual_query', 'other',
)
NOTIFICATION_CATEGORIES = (
    'message', 'email', 'call', 'calendar', 'social', 'news', 'finance',
    'delivery', 'system', 'promotion', 'reminder', 'other', 'unknown',
)
NOTIFICATION_PRIORITIES = ('min', 'low', 'default', 'high', 'max', 'unknown')
RELATIONSHIPS = (
    'family', 'partner', 'friend', 'colleague', 'classmate', 'manager',
    'teacher', 'service_contact', 'acquaintance', 'other', 'unknown',
)
RELATIONSHIP_ALIASES = {
    'service': 'service_contact',
    'delivery': 'service_contact',
    'delivery_person': 'service_contact',
    'courier': 'service_contact',
    'parent': 'family',
    'mom': 'family',
    'mother': 'family',
    'dad': 'family',
    'father': 'family',
    'sibling': 'family',
    'brother': 'family',
    'sister': 'family',
    'relative': 'family',
    'spouse': 'partner',
    'wife': 'partner',
    'husband': 'partner',
    'girlfriend': 'partner',
    'boyfriend': 'partner',
    'coworker': 'colleague',
    'co-worker': 'colleague',
    'boss': 'manager',
    'professor': 'teacher',
}
MESSAGE_EVENTS = frozenset({'incoming_message'})
NOTIFICATION_EVENTS = frozenset({'notification_arrival', 'notification'})
_MESSAGE_ACTIONS = {
    'reply_now': 'reply_message',
    'wait': 'defer_message',
    'decline': 'ignore_message',
    'propose_time': 'propose_time',
}
_NOTIFICATION_ACTIONS = {
    'reply_now': 'open_notification',
    'wait': 'defer_notification',
    'decline': 'dismiss_notification',
    'propose_time': 'propose_time',
}
_CALL_ACTIONS = {
    'reply_now': 'answer_call',
    'wait': 'defer_call',
    'decline': 'decline_call',
    'propose_time': 'propose_time',
}
MAX_CITED_EVIDENCE = 100
MAX_CITED_EPISODES = 100


def _is_id(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', value) is not None


def _new_id(prefix: str) -> str:
    return f'{prefix}_{uuid4().hex}'


def _iso_utc(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def _to_unix_ms(value: Any) -> int | None:
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str) and value.strip():
        try:
            moment = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
        except ValueError:
            return None
    else:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return max(0, min(9_007_199_254_740_991, int(moment.timestamp() * 1000)))


class SituationSnapshot(BaseModel):
    """Validated situation snapshot for ``POST /v1/claim``."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    activity: str = Field(min_length=1, max_length=40)
    relationship: str = Field(min_length=1, max_length=40)
    counterpart: str = Field(default='', max_length=80)
    urgency: Literal['low', 'medium', 'high', 'unknown'] = 'low'
    part_of_day: str = Field(default='afternoon', min_length=1, max_length=20)
    place: str | None = Field(default=None, max_length=40)
    weekday: str | None = Field(default=None, max_length=20)


class EventInput(BaseModel):
    """Optional trigger-event context echoed into the claim's ``event`` block."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    event_id: str | None = Field(default=None, pattern=ID_PATTERN)
    event_type: Literal[EVENT_TYPES] = 'manual_query'
    channel: str | None = Field(default=None, min_length=1, max_length=1024)
    received_timestamp: datetime | None = None
    expires_at: datetime | None = None
    repeat_count: int | None = Field(default=None, ge=0, le=9_007_199_254_740_991)
    repeat_window_seconds: int | None = Field(default=None, ge=0, le=9_007_199_254_740_991)
    source_app: str | None = Field(default=None, min_length=1, max_length=1024)
    notification_category: Literal[NOTIFICATION_CATEGORIES] | None = None
    notification_priority: Literal[NOTIFICATION_PRIORITIES] | None = None


class UserStateInput(BaseModel):
    """Optional user-state context; not used by the deterministic appraiser."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    availability: Literal['available', 'busy', 'do_not_disturb', 'unknown'] = 'unknown'
    interruptibility: float | None = Field(default=None, ge=0, le=1)
    location_category: str | None = Field(default=None, min_length=1, max_length=1024)
    screen_state: Literal['on', 'off', 'locked', 'unknown'] = 'unknown'
    ringer_mode: Literal['normal', 'silent', 'vibrate', 'unknown'] = 'unknown'
    foreground_app: str | None = Field(default=None, min_length=1, max_length=1024)


class DeviceCapabilitiesInput(BaseModel):
    """Optional device capability metadata echoed into the claim."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    watch_haptic: bool | None = None
    smartthings: bool | None = None
    call_screening_role: Literal['granted', 'not_granted', 'unknown'] = 'unknown'


class ClaimRequest(BaseModel):
    """Request body for ``POST /v1/claim``."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    user_id: str = Field(min_length=1, max_length=100, pattern=ID_PATTERN)
    snapshot: SituationSnapshot
    event: EventInput = Field(default_factory=EventInput)
    user_state: UserStateInput = Field(default_factory=UserStateInput)
    device_capabilities: DeviceCapabilitiesInput = Field(default_factory=DeviceCapabilitiesInput)
    data_origin: Literal['synthetic', 'real', 'mixed'] = 'synthetic'
    action_horizon_ms: int = Field(default=ACTION_HORIZON_DEFAULT_MS, ge=1, le=MAX_HORIZON_MS)
    handoff_id: str | None = Field(default=None, pattern=ID_PATTERN)


def normalize_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Fill appraiser defaults and drop explicit ``None`` values."""
    return {
        **SNAPSHOT_DEFAULTS,
        **{k: v for k, v in snapshot.items() if v is not None},
    }


def _scope_matches(context_scope: dict[str, Any], snapshot: dict[str, Any]) -> bool:
    """A context-scoped belief applies only when every scope attribute matches."""
    return all(snapshot.get(k) == v for k, v in (context_scope or {}).items())


def _belief_relationship(belief: dict[str, Any]) -> str | None:
    context_scope = belief.get('context_scope') or {}
    if context_scope.get('relationship') is not None:
        return context_scope['relationship']
    predicate = str(belief.get('predicate') or '')
    if predicate.startswith(CALL_ACTION_PREFIX) and len(predicate) > len(CALL_ACTION_PREFIX):
        return predicate[len(CALL_ACTION_PREFIX):]
    return None


def contract_relationship(raw: Any) -> str:
    """Map a ledger relationship label onto the claim.v1 relationship enum."""
    key = str(raw or '').strip().lower()
    if not key or key == 'unknown':
        return 'unknown'
    if key in RELATIONSHIPS:
        return key
    return RELATIONSHIP_ALIASES.get(key, 'other')


def map_action(action: str, event_type: str) -> str:
    """Map the appraiser's internal action label onto the claim.v1 ActionEnum."""
    if action not in ACTIONS:
        raise ValueError(f'unknown internal action: {action!r}')
    if event_type in MESSAGE_EVENTS:
        return _MESSAGE_ACTIONS[action]
    if event_type in NOTIFICATION_EVENTS:
        return _NOTIFICATION_ACTIONS[action]
    return _CALL_ACTIONS[action]


def memory_from_belief(belief: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any] | None:
    """Map one ledger belief to the rule-based appraiser's memory shape.

    Eligible beliefs are approved, active, positively asserted action tendencies
    (``memory_type`` behavioural/routine and value in the four action labels)
    whose ``context_scope`` matches the situation. Everything else is ignored.
    """
    if belief.get('approval_status') != 'approved' or belief.get('epistemic_status') != 'active':
        return None
    if belief.get('asserted_polarity') != 1:
        return None
    if belief.get('memory_type') not in ACTION_TENDENCY_TYPES:
        return None
    value = belief.get('value')
    if value not in ACTIONS:
        return None
    context_scope = belief.get('context_scope') or {}
    if not _scope_matches(context_scope, snapshot):
        return None
    try:
        strength = float(belief.get('confidence', 0.0))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(strength):
        return None
    strength = max(0.0, min(1.0, strength))
    return {
        'id': belief['id'],
        'text': belief.get('statement') or f"{belief.get('predicate')}: {value}",
        'relationship': _belief_relationship(belief),
        'context': context_scope.get('activity'),
        'urgency': context_scope.get('urgency'),
        'tendency': value,
        'strength': strength,
        'status': 'approved',
    }


def ledger_memories(
    beliefs: list[dict[str, Any]], snapshot: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Map authorized ledger beliefs to appraiser memories and an id lookup."""
    memories: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for belief in beliefs:
        mapped = memory_from_belief(belief, snapshot)
        if mapped is None:
            continue
        memories.append(mapped)
        by_id[belief['id']] = belief
    return memories, by_id


def _what_is_happening(event_type: str, relationship: str, snapshot: dict[str, Any]) -> str:
    if event_type == 'incoming_call':
        return f'Incoming call; sender relationship: {relationship}.'
    if event_type == 'missed_call':
        return f'Missed call; sender relationship: {relationship}.'
    if event_type == 'incoming_message':
        return f'Incoming message; sender relationship: {relationship}.'
    if event_type in NOTIFICATION_EVENTS:
        return f'Notification arrival; sender relationship: {relationship}.'
    if event_type == 'manual_query':
        return f'Manual situation query during {snapshot["activity"]}; sender relationship: {relationship}.'
    return f'Situation update ({event_type}); sender relationship: {relationship}.'


def _meaning_for_user(outcome: str, flags: list[str], has_citations: bool) -> str:
    if outcome == 'available':
        return 'Appraisal outcome: available. Approved memory weighs toward responding now.'
    if outcome == 'unavailable':
        return 'Appraisal outcome: unavailable. Approved memory weighs against responding now.'
    if 'conflict' in flags:
        return 'Appraisal outcome: uncertain. Conflicting approved memories disagree.'
    if has_citations:
        return 'Appraisal outcome: uncertain. Approved memories exist but their support is too weak.'
    return 'Appraisal outcome: uncertain. No applicable approved memory.'


def _confidence_meaning(flags: list[str]) -> str:
    text = 'Uncalibrated deterministic appraisal confidence from approved memory strengths'
    if 'missing' in flags:
        text += '; missing or insufficient applicable memory'
    if 'conflict' in flags:
        text += '; conflicting approved memories'
    return text + '.'


def _prediction_meaning(flags: list[str], has_citations: bool) -> str:
    if 'conflict' in flags:
        return 'Uncalibrated top-action probability from the rule-based predictor; conflicting approved memories.'
    if 'missing' in flags:
        return 'Uncalibrated top-action probability from the rule-based predictor; no or insufficient applicable approved memory.'
    if not has_citations:
        return 'Uncalibrated top-action probability from the rule-based prior; no applicable approved memory.'
    return 'Uncalibrated top-action probability from the rule-based predictor over approved memories.'


def _scalar_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _claim_citations(
    cited_ids: list[str],
    by_id: dict[str, dict[str, Any]],
    evidence_by_id: dict[str, dict[str, Any]],
    event_type: str,
    generated_ms: int,
) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for memory_id in cited_ids:
        if memory_id in seen or memory_id not in by_id:
            continue
        seen.add(memory_id)
        belief = by_id[memory_id]
        evidence_ids: list[str] = []
        episode_ids: set[str] = set()
        for evidence_id in belief.get('evidence_ids', []):
            row = evidence_by_id.get(evidence_id)
            if row is None or evidence_id in evidence_ids:
                continue
            evidence_ids.append(evidence_id)
            if row.get('episode_id'):
                episode_ids.add(str(row['episode_id']))
        confidence = max(0.0, min(1.0, _safe_float(belief.get('confidence'), 0.0)))
        statement = str(belief.get('statement') or '').strip()
        predicate = str(belief.get('predicate') or '')
        value = belief.get('value')
        if not statement:
            statement = f'{predicate}: {value}' if predicate else str(value)
        times = [_to_unix_ms(evidence_by_id[eid].get('observed_at')) for eid in evidence_ids]
        times = [t for t in times if t is not None]
        fallback_start = (
            _to_unix_ms(belief.get('valid_from'))
            or _to_unix_ms(belief.get('recorded_at'))
            or generated_ms
        )
        fallback_end = (
            _to_unix_ms(belief.get('valid_to'))
            or _to_unix_ms(belief.get('recorded_at'))
            or fallback_start
        )
        start_ms = min(times) if times else fallback_start
        end_ms = max(times) if times else fallback_end
        if end_ms < start_ms:
            end_ms = start_ms
        citations.append({
            'memory_id': memory_id,
            'predicate': predicate,
            'value': value,
            'statement': statement[:1024],
            'memory_type': str(belief.get('memory_type') or ''),
            'confidence': round(confidence, 6),
            'scope': str(belief.get('scope') or ''),
            'sensitivity': str(belief.get('sensitivity') or ''),
            'context_scope': dict(belief.get('context_scope') or {}),
            'evidence_ids': evidence_ids,
            'episode_ids': sorted(episode_ids),
            'mapped_action': map_action(str(value), event_type),
            'support_count': max(1, len(evidence_ids)),
            'window_start_unix_ms': start_ms,
            'window_end_unix_ms': end_ms,
        })
    citations.sort(key=lambda item: (-item['confidence'], item['memory_id']))
    return citations


def _retrieved_memories(
    citations: list[dict[str, Any]], event_type: str, snapshot: dict[str, Any], user_state: dict[str, Any]
) -> list[dict[str, Any]]:
    retrieved: list[dict[str, Any]] = []
    for rank, item in enumerate(citations, start=1):
        if not _is_id(item['memory_id']):
            continue
        retrieved.append({
            'memory_id': item['memory_id'],
            'record_type': 'behavior_pattern',
            'relevance_score': item['confidence'],
            'rank': rank,
            'behavior_pattern': {
                'context': {
                    'event_type': event_type,
                    'activity': snapshot['activity'],
                    'availability': user_state['availability'],
                    'relationship': contract_relationship(snapshot.get('relationship')),
                },
                'action': item['mapped_action'],
                'support_count': item['support_count'],
                'window_start_unix_ms': item['window_start_unix_ms'],
                'window_end_unix_ms': item['window_end_unix_ms'],
                'predicate': item['predicate'],
                'value': item['value'],
                'statement': item['statement'],
                'confidence': item['confidence'],
                'memory_type': item['memory_type'],
                'approval_status': 'approved',
                'epistemic_status': 'active',
                'scope': item['scope'],
                'sensitivity': item['sensitivity'],
                'context_scope': item['context_scope'],
                'evidence_ids': list(item['evidence_ids']),
                'episode_ids': list(item['episode_ids']),
            },
        })
    return retrieved


def _evidence_items(citations: list[dict[str, Any]], evidence_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for citation in citations:
        for evidence_id in citation['evidence_ids']:
            if evidence_id in seen or len(items) >= MAX_CITED_EVIDENCE:
                continue
            row = evidence_by_id.get(evidence_id)
            if row is None or not _is_id(evidence_id):
                continue
            seen.add(evidence_id)
            predicate = str(row.get('predicate') or citation['predicate'] or 'value')
            item: dict[str, Any] = {
                'evidence_id': evidence_id,
                'field_path': f'ledger.evidence.{predicate}.value'[:1024],
                'value': _scalar_value(row.get('value')),
            }
            observed = row.get('observed_at')
            moment = None
            if isinstance(observed, str):
                try:
                    moment = datetime.fromisoformat(observed.strip().replace('Z', '+00:00'))
                except ValueError:
                    moment = None
            elif isinstance(observed, datetime):
                moment = observed
            if moment is not None:
                item['timestamp'] = _iso_utc(moment)
            quality = row.get('quality')
            if isinstance(quality, (int, float)) and not isinstance(quality, bool) and math.isfinite(float(quality)):
                item['confidence'] = round(max(0.0, min(1.0, float(quality))), 6)
            signal = row.get('source_class')
            if signal is not None and _is_id(str(signal)):
                item['signal_id'] = str(signal)
            items.append(item)
    return items


def run_claim_pipeline(
    store,
    user_id: str,
    scopes: tuple[str, ...] | list[str],
    sensitivities: tuple[str, ...] | list[str],
    snapshot: dict[str, Any],
    *,
    event: dict[str, Any] | EventInput | None = None,
    user_state: dict[str, Any] | UserStateInput | None = None,
    device_capabilities: dict[str, Any] | DeviceCapabilitiesInput | None = None,
    data_origin: str = 'synthetic',
    action_horizon_ms: int = ACTION_HORIZON_DEFAULT_MS,
    handoff_id: str | None = None,
    correlation_id: str | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """Run ledger -> appraise -> predict and return a ``w2_to_w3.claim.v1`` payload.

    ``scopes`` and ``sensitivities`` must come from the authenticated principal;
    they are applied before any belief or evidence is read.
    """
    started = time.perf_counter()
    if not _is_id(user_id):
        raise ValueError('user_id must match [A-Za-z0-9_.-]{1,128}')
    if data_origin not in ('synthetic', 'real', 'mixed'):
        raise ValueError('data_origin must be synthetic, real, or mixed')
    if not isinstance(action_horizon_ms, int) or isinstance(action_horizon_ms, bool) or not 1 <= action_horizon_ms <= MAX_HORIZON_MS:
        raise ValueError('action_horizon_ms must be an integer between 1 and 86400000')
    event_input = event if isinstance(event, EventInput) else EventInput.model_validate(event or {})
    state_input = user_state if isinstance(user_state, UserStateInput) else UserStateInput.model_validate(user_state or {})
    caps_input = device_capabilities if isinstance(device_capabilities, DeviceCapabilitiesInput) else DeviceCapabilitiesInput.model_validate(device_capabilities or {})
    if handoff_id is not None and not _is_id(handoff_id):
        raise ValueError('handoff_id must match [A-Za-z0-9_.-]{1,128}')
    raw_correlation = correlation_id if correlation_id is not None else 'local'
    correlation = raw_correlation if _is_id(raw_correlation) else _new_id('corr')
    now = datetime.now(timezone.utc)
    generated_ms = int(now.timestamp() * 1000)
    claim_id = _new_id('claim')
    prediction_id = _new_id('pred')
    appraisal_id = _new_id('appr')
    retrieval_id = _new_id('retr')
    snapshot_norm = normalize_snapshot(snapshot)

    with store.lock:
        beliefs = store.scoped('beliefs', user_id, scopes, sensitivities)
        evidence_rows = store.scoped('evidence', user_id, scopes, sensitivities)
    evidence_by_id = {e['id']: e for e in evidence_rows}
    memories, by_id = ledger_memories(beliefs, snapshot_norm)

    appraisal = appraise(snapshot_norm, memories)
    # The appraiser boosts propose_time when it is unsure ("ask rather than guess"). That is advice, not a
    # prediction, so an uncertain appraisal is reported as an abstention instead of a high probability.
    uncertain = appraisal['claim'] == 'uncertain'
    ranked = [] if uncertain else predict(snapshot_norm, appraisal)
    outcome = str(appraisal['claim'])
    claim_confidence = round(float(appraisal['confidence']), 6)
    flags = sorted({str(f) for f in appraisal.get('flags', [])})
    cited_ids = [mid for mid in appraisal['evidence'] if mid in by_id]
    citations = _claim_citations(cited_ids, by_id, evidence_by_id, event_input.event_type, generated_ms)
    has_citations = bool(citations)

    relationship = contract_relationship(snapshot_norm.get('relationship'))
    event_id = event_input.event_id or _new_id('evt')
    received = event_input.received_timestamp or now
    event_out: dict[str, Any] = {
        'event_id': event_id,
        'event_type': event_input.event_type,
        'received_timestamp': _iso_utc(received),
    }
    if event_input.channel is not None:
        event_out['channel'] = event_input.channel
    if event_input.expires_at is not None:
        event_out['expires_at'] = _iso_utc(event_input.expires_at)
    if event_input.repeat_count is not None:
        event_out['repeat_count'] = event_input.repeat_count
    if event_input.repeat_window_seconds is not None:
        event_out['repeat_window_seconds'] = event_input.repeat_window_seconds
    if event_input.source_app is not None:
        event_out['source_app'] = event_input.source_app
    if event_input.notification_category is not None:
        event_out['notification_category'] = event_input.notification_category
    if event_input.notification_priority is not None:
        event_out['notification_priority'] = event_input.notification_priority

    state_out = state_input.model_dump()
    if state_out.get('interruptibility') is not None:
        state_out['interruptibility'] = round(float(state_out['interruptibility']), 6)
    caps_out = caps_input.model_dump()
    urgency = snapshot_norm.get('urgency') if snapshot_norm.get('urgency') in ('low', 'medium', 'high', 'unknown') else 'unknown'
    request_type = 'call_attempt' if event_input.event_type in ('incoming_call', 'missed_call', 'call_event') else 'unknown'
    claim_out = {
        'what_is_happening': _what_is_happening(event_input.event_type, relationship, snapshot_norm)[:1024],
        'meaning_for_user': _meaning_for_user(outcome, flags, has_citations)[:1024],
        'other_party_needs': 'Not inferred from available memory.',
        'request_type': request_type,
        'sensitivity_flags': {
            'assessment_status': 'not_checked',
            'money': None,
            'credential': None,
            'address': None,
            'commitment_requested': None,
            'scam_indicators': None,
        },
        'urgency': urgency,
    }

    predicted_actions = [
        {'action': map_action(str(action), event_input.event_type), 'p': round(float(probability), 6)}
        for action, probability in ranked
    ]
    top_p = predicted_actions[0]['p'] if predicted_actions else None
    top_action = predicted_actions[0]['action'] if predicted_actions else (
        map_action('propose_time', event_input.event_type) if 'conflict' in flags else None)
    abstention_reason = None if not uncertain else (
        'Approved memories conflict.' if 'conflict' in flags else 'No sufficient approved memory applies to this situation.')
    evidence_out = _evidence_items(citations, evidence_by_id)
    top_citations = citations[:50]
    memory_ids = [item['memory_id'] for item in top_citations if _is_id(item['memory_id'])]
    episodes: list[dict[str, Any]] = []
    seen_episodes: set[tuple[str, str]] = set()
    for item in top_citations:
        for episode_id in item['episode_ids']:
            pair = (episode_id, item['memory_id'])
            if pair in seen_episodes or len(episodes) >= MAX_CITED_EPISODES:
                continue
            if not _is_id(episode_id) or not _is_id(item['memory_id']):
                continue
            seen_episodes.add(pair)
            episodes.append({
                'episode_id': episode_id,
                'memory_id': item['memory_id'],
                'similar_to': (item['statement'] or f"Approved memory for {relationship}")[:1024],
                'user_action': item['mapped_action'],
            })
    memory_out = {
        'style_profile_ref': None,
        'style_memory_id': None,
        'memory_ids': memory_ids,
        'episodes': episodes,
    }
    retrieved_out = _retrieved_memories(top_citations, event_input.event_type, snapshot_norm, state_out)
    snapshot_id = handoff_id or _new_id('snap')

    result = {
        'contract': CONTRACT,
        'contract_version': CONTRACT_VERSION,
        'subject_ref': user_id,
        'correlation_id': correlation,
        'data_origin': data_origin,
        'claim_id': claim_id,
        'prediction_id': prediction_id,
        'generated_at_unix_ms': generated_ms,
        'snapshot_ref': {'handoff_id': snapshot_id},
        'event': event_out,
        'sender': {
            'relationship': relationship,
            'relationship_source': 'unknown',
            'resolution_status': 'unknown',
            'number_verification': 'unknown',
        },
        'claim': claim_out,
        'user_state': state_out,
        'confidence': {
            'sender_resolution': None,
            'claim': claim_confidence,
            'user_state': None,
            'meaning': _confidence_meaning(flags)[:1024],
            'calibration_status': 'uncalibrated',
        },
        'prediction_status': 'abstained' if uncertain else 'predicted',
        'action_horizon_ms': int(action_horizon_ms),
        'predicted_user_actions': predicted_actions,
        'prediction_confidence': {
            'value': top_p,
            'meaning': (f'No prediction was made. {abstention_reason}' if uncertain else _prediction_meaning(flags, has_citations))[:1024],
            'calibration_status': 'unavailable' if uncertain else 'uncalibrated',
        },
        'device_capabilities': caps_out,
        'advisory': {'suggested_action': top_action, 'authoritative': False},
        'appraisal_id': appraisal_id,
        'retrieval_id': retrieval_id,
        'evidence': evidence_out,
        'abstention_reason': abstention_reason,
        'memory': memory_out,
        'retrieved_memories': retrieved_out,
        # Project invariant plus rule-engine diagnostics kept as allowed extras.
        'authorization': AUTHORIZATION,
        'flags': flags,
        'appraisal_outcome': outcome,
        'latency_ms': round((time.perf_counter() - started) * 1000, 3),
    }

    if log:
        with store.lock, store.db:
            store.log(user_id, correlation, 'CLAIM', {
                'claim_id': claim_id,
                'prediction_id': prediction_id,
                'appraisal_id': appraisal_id,
                'appraisal_outcome': outcome,
                'confidence': claim_confidence,
                'flags': flags,
                'memory_ids': memory_ids,
                'top_action': top_action,
            })
    return result
