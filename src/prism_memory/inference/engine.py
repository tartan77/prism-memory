"""Deterministic persona inference engine.

Implements five ledger-backed detectors (zero LLM dependency):
1. Context-conditioned habits (same predicate differing across context scopes)
2. Routines via circular statistics (mean resultant length R for time-of-day)
3. Frequent places (recurring place contexts across episodes)
4. Relationship patterns (counterpart-scoped or relationship-typed beliefs)
5. Preference trends (superseded->active transitions and early-vs-late polarity drift)

Also provides `verify_hypothesis()` to check any LLM-proposed hypothesis
against the evidence ledger and discard unsupported claims.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

INFER_TYPES = ('behavioural', 'routine', 'preference', 'spatial', 'relationship')


def _parse_iso(ts: Any) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace('Z', '+00:00'))
    except ValueError:
        return None


def _evidence_timestamps(belief: dict[str, Any]) -> list[datetime]:
    times: list[datetime] = []
    for ev in belief.get('evidence_summary') or []:
        dt = _parse_iso(ev.get('observed_at'))
        if dt is not None:
            times.append(dt)
    if not times:
        dt = _parse_iso(belief.get('valid_from'))
        if dt is not None:
            times.append(dt)
    return times


def circular_time_stats(timestamps: list[datetime]) -> dict[str, float | int] | None:
    """Compute circular mean hour [0, 24) and mean resultant length R in [0, 1]."""
    if not timestamps:
        return None
    angles = [2.0 * math.pi * ((dt.hour + dt.minute / 60.0 + dt.second / 3600.0) / 24.0) for dt in timestamps]
    sin_sum = sum(math.sin(a) for a in angles)
    cos_sum = sum(math.cos(a) for a in angles)
    n = len(angles)
    r = math.hypot(sin_sum, cos_sum) / n
    mean_angle = math.atan2(sin_sum, cos_sum)
    if mean_angle < 0:
        mean_angle += 2.0 * math.pi
    mean_hour = mean_angle * 24.0 / (2.0 * math.pi)
    return {'n_timed_episodes': n, 'mean_hour': round(mean_hour, 2), 'concentration_R': round(r, 4)}


def _format_hour(hour: float) -> str:
    h = int(hour) % 24
    m = int(round((hour - int(hour)) * 60)) % 60
    if int(round((hour - int(hour)) * 60)) == 60:
        h = (h + 1) % 24
    return f'{h:02d}:{m:02d}'


def _base_record(b: dict[str, Any], detector: str, explanation: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        'memory_id': b['id'],
        'kind': b.get('memory_type', 'behavioural'),
        'detector': detector,
        'statement': b.get('statement', ''),
        'supporting_evidence_ids': list(b.get('supporting_evidence_ids') or []),
        'contradicting_evidence_ids': list(b.get('contradicting_evidence_ids') or []),
        'confidence': b.get('assertion_confidence', b.get('confidence', 0.0)),
        'exceptions': list(b.get('exceptions') or []),
        'explanation': explanation,
        'details': details or {},
    }


def infer(beliefs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run all deterministic detectors over authorized beliefs and return grounded inferences."""
    if not beliefs:
        return []

    out: list[dict[str, Any]] = []

    # 1. Core belief-level summary + preference trend (within evidence history)
    by_predicate: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    place_evidence: dict[str, set[str]] = defaultdict(set)
    place_beliefs: dict[str, dict[str, Any]] = {}

    for b in beliefs:
        mtype = b.get('memory_type', '')
        pred = b.get('predicate', '')
        by_predicate[(pred, mtype)].append(b)

        ctx = b.get('context_scope') or {}
        place = ctx.get('place')
        if place and place not in ('unknown', ''):
            place_evidence[place].update(b.get('supporting_evidence_ids') or [])
            place_beliefs.setdefault(place, b)

        sup = b.get('supporting_evidence_ids') or []
        con = b.get('contradicting_evidence_ids') or []
        conf = b.get('assertion_confidence', b.get('confidence', 0.0))

        # Baseline evidence summary (backwards-compatible with existing contract)
        if mtype in INFER_TYPES:
            out.append(_base_record(
                b,
                detector='belief_summary',
                explanation=f'{len(sup)} supporting and {len(con)} contradicting episodes; confidence {conf:.3f} from ledger, not LLM.',
                details={'context_scope': ctx, 'epistemic_status': b.get('epistemic_status')},
            ))

        # 2. Routine detector using circular time-of-day statistics
        if mtype in ('routine', 'behavioural', 'preference'):
            times = _evidence_timestamps(b)
            if len(times) >= 2:
                stats = circular_time_stats(times)
                if stats and stats['concentration_R'] >= 0.6:
                    hhmm = _format_hour(float(stats['mean_hour']))
                    out.append(_base_record(
                        b,
                        detector='routine_circular_time',
                        explanation=(
                            f'Time-of-day routine around {hhmm} UTC '
                            f'(circular concentration R={stats["concentration_R"]:.2f} across {stats["n_timed_episodes"]} timed episodes).'
                        ),
                        details=stats,
                    ))

        # 3. Relationship pattern detector (counterpart-scoped or relationship memory)
        counterpart = ctx.get('counterpart')
        if mtype == 'relationship' or counterpart:
            who = counterpart or str(b.get('value'))
            out.append(_base_record(
                b,
                detector='relationship_pattern',
                explanation=(
                    f'Pattern associated with {who} backed by {len(sup)} supporting and '
                    f'{len(con)} contradicting episodes (confidence {conf:.3f}).'
                ),
                details={'counterpart': counterpart, 'context_scope': ctx},
            ))

        # 4. Early-vs-late polarity trend inside a single belief's evidence_summary
        ev_sum = sorted(
            [e for e in (b.get('evidence_summary') or []) if e.get('observed_at') and e.get('polarity') in (-1, 1)],
            key=lambda e: str(e['observed_at']),
        )
        if len(ev_sum) >= 4:
            mid = len(ev_sum) // 2
            early_rate = sum(1 for e in ev_sum[:mid] if e['polarity'] == 1) / mid
            late_rate = sum(1 for e in ev_sum[mid:] if e['polarity'] == 1) / (len(ev_sum) - mid)
            delta = late_rate - early_rate
            if abs(delta) >= 0.4:
                direction = 'increasing' if delta > 0 else 'decreasing'
                out.append(_base_record(
                    b,
                    detector='preference_trend',
                    explanation=(
                        f'Positive rate is {direction} ({early_rate:.0%} early vs {late_rate:.0%} recent '
                        f'across {len(ev_sum)} timed episodes).'
                    ),
                    details={'early_positive_rate': round(early_rate, 3), 'late_positive_rate': round(late_rate, 3), 'delta': round(delta, 3)},
                ))

    # 5. Context-conditioned habit detector & superseded->active trend detector across belief groups
    for (pred, mtype), group in sorted(by_predicate.items()):
        scoped = [b for b in group if b.get('context_scope')]
        if len(scoped) >= 2:
            contexts = [b['context_scope'] for b in scoped]
            polarities = {b.get('asserted_polarity') for b in scoped}
            anchor = max(scoped, key=lambda b: b.get('assertion_confidence', b.get('confidence', 0.0)))
            label = 'diverges across contexts' if len(polarities) > 1 else 'has multiple context-scoped rules'
            out.append(_base_record(
                anchor,
                detector='context_conditioned_habit',
                explanation=f'{pred} {label} ({len(scoped)} distinct scopes; {len(anchor.get("supporting_evidence_ids") or [])} supporting episodes in lead scope).',
                details={'predicate': pred, 'scopes': contexts, 'divergent_polarity': len(polarities) > 1},
            ))

        superseded = [b for b in group if b.get('epistemic_status') == 'superseded']
        active = [b for b in group if b.get('epistemic_status') == 'active']
        if superseded and active:
            new_b = max(active, key=lambda b: str(b.get('valid_from') or ''))
            old_b = max(superseded, key=lambda b: str(b.get('valid_to') or b.get('valid_from') or ''))
            if old_b.get('asserted_polarity') != new_b.get('asserted_polarity') or old_b.get('value') != new_b.get('value'):
                out.append(_base_record(
                    new_b,
                    detector='preference_trend',
                    explanation=(
                        f'Preference shift on {pred}: changed from "{old_b.get("statement")}" '
                        f'to "{new_b.get("statement")}" (old valid_to={old_b.get("valid_to")}).'
                    ),
                    details={'previous_memory_id': old_b['id'], 'new_memory_id': new_b['id'], 'valid_to': old_b.get('valid_to')},
                ))

    # 6. Frequent places detector (when >= 2 supporting episodes share a place)
    total_place_eps = sum(len(v) for v in place_evidence.values())
    if total_place_eps >= 2:
        counts = Counter({p: len(ids) for p, ids in place_evidence.items()})
        for place, cnt in counts.most_common(3):
            if cnt < 2:
                continue
            anchor = place_beliefs[place]
            share = cnt / total_place_eps
            out.append({
                'memory_id': anchor['id'],
                'kind': 'spatial',
                'detector': 'frequent_place',
                'statement': f'frequent_place: {place}',
                'supporting_evidence_ids': sorted(place_evidence[place]),
                'contradicting_evidence_ids': [],
                'confidence': round(share, 4),
                'exceptions': [],
                'explanation': f'Place "{place}" appears in {cnt} of {total_place_eps} place-tagged supporting episodes ({share:.0%}).',
                'details': {'place': place, 'episode_count': cnt, 'total_place_episodes': total_place_eps, 'share': round(share, 4)},
            })

    return out


def verify_hypothesis(hypothesis: dict[str, Any], beliefs: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify an LLM-proposed hypothesis against authorized ledger beliefs.

    Unsupported hypotheses (no matching approved belief or contradicting polarity)
    are explicitly rejected and never enter memory.
    """
    pred = str(hypothesis.get('predicate') or '').strip()
    expected_pol = hypothesis.get('polarity')
    if not pred:
        return {'accepted': False, 'reason': 'missing_predicate', 'evidence_ids': [], 'confidence': None}

    matches = [
        b for b in beliefs
        if b.get('predicate') == pred
        and b.get('epistemic_status') == 'active'
        and b.get('approval_status') == 'approved'
    ]
    if not matches:
        return {'accepted': False, 'reason': 'no_supporting_active_belief', 'evidence_ids': [], 'confidence': None}

    if expected_pol in (-1, 1):
        polar_matches = [b for b in matches if b.get('asserted_polarity') == expected_pol]
        if not polar_matches:
            return {
                'accepted': False,
                'reason': 'contradicted_by_ledger',
                'evidence_ids': sorted({eid for b in matches for eid in (b.get('supporting_evidence_ids') or [])}),
                'confidence': max(b.get('assertion_confidence', 0.0) for b in matches),
            }
        matches = polar_matches

    best = max(matches, key=lambda b: b.get('assertion_confidence', b.get('confidence', 0.0)))
    ev_ids = sorted({eid for b in matches for eid in (b.get('supporting_evidence_ids') or [])})
    if not ev_ids:
        return {'accepted': False, 'reason': 'no_evidence_ids', 'evidence_ids': [], 'confidence': None}

    return {
        'accepted': True,
        'reason': 'grounded_in_ledger',
        'memory_id': best['id'],
        'evidence_ids': ev_ids,
        'confidence': best.get('assertion_confidence', best.get('confidence', 0.0)),
    }
