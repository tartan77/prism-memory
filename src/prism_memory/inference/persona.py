"""LightMem-Ego and PersonaAgent-inspired deterministic memory & inference helpers.

All functions are pure Python, zero LLM dependency, zero fabricated confidence,
and strictly preserve provenance IDs and `authorization: not_determined_by_memory`:

1. 3-tier memory hierarchy (current / short_term / long_term) — inspired by LightMem-Ego
2. Multiscale episodic rollups (daily / weekly) — inspired by EM²Mem multiscale blocks
3. Lightweight entity/co-occurrence graph with neighbor queries — inspired by EM²Mem graph
4. Grounded Persona Brief intermediary — inspired by PersonaAgent
5. Prediction-error surprise tracker & borderline conditional detector — inspired by
   PersonaAgent test-time alignment and PRISM's measured conditional failure analysis
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from prism_memory.beliefs.math import compare

AUTHORIZATION_NOTICE = 'not_determined_by_memory'
TIMELESS_TYPES = frozenset({'semantic', 'policy', 'value', 'relationship'})
CURRENT_MAX_SECONDS = 2 * 3600       # <= 2 hours
SHORT_TERM_MAX_SECONDS = 7 * 86400   # <= 7 days


def _parse_iso(ts: Any) -> datetime | None:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace('Z', '+00:00'))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _ref_time(beliefs: list[dict[str, Any]], as_of: datetime | None) -> datetime:
    if as_of is not None:
        return as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    times = [_parse_iso(b.get('valid_to') or b.get('valid_from')) for b in beliefs]
    valid = [t for t in times if t is not None]
    return max(valid) if valid else datetime.now(timezone.utc)


def classify_tier(belief: dict[str, Any], as_of: datetime | None = None) -> str:
    """Assign a belief to `current`, `short_term`, or `long_term` memory tier."""
    mtype = belief.get('memory_type', '')
    if mtype == 'working':
        return 'current'
    if mtype in TIMELESS_TYPES:
        return 'long_term'
    anchor = _parse_iso(belief.get('valid_to') or belief.get('valid_from'))
    if anchor is None or as_of is None:
        return 'long_term'
    age_s = max(0.0, (as_of - anchor).total_seconds())
    if age_s <= CURRENT_MAX_SECONDS:
        return 'current'
    if age_s <= SHORT_TERM_MAX_SECONDS:
        return 'short_term'
    return 'long_term'


def tier_summary(beliefs: list[dict[str, Any]], as_of: datetime | None = None) -> dict[str, Any]:
    """Bucket authorized beliefs into current / short_term / long_term tiers."""
    ref = _ref_time(beliefs, as_of)
    buckets: dict[str, list[dict[str, Any]]] = {'current': [], 'short_term': [], 'long_term': []}
    for b in beliefs:
        buckets[classify_tier(b, ref)].append(b)
    return {
        'reference_time': ref.isoformat(),
        'counts': {k: len(v) for k, v in buckets.items()},
        'tiers': buckets,
    }


def multiscale_rollups(episodes: list[dict[str, Any]], granularity: str = 'daily') -> list[dict[str, Any]]:
    """Aggregate episodes into deterministic daily or weekly digests (EM²Mem-style)."""
    if granularity not in ('daily', 'weekly'):
        raise ValueError('granularity must be daily or weekly')
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        dt = _parse_iso(ep.get('observed_at'))
        if dt is None:
            bucket = 'untimed'
        elif granularity == 'daily':
            bucket = dt.date().isoformat()
        else:
            iso_y, iso_w, _ = dt.isocalendar()
            bucket = f'{iso_y}-W{iso_w:02d}'
        grouped[bucket].append(ep)

    rollups: list[dict[str, Any]] = []
    for bucket in sorted(grouped):
        eps = grouped[bucket]
        places: Counter[str] = Counter()
        activities: Counter[str] = Counter()
        predicates: Counter[str] = Counter()
        windows = 0
        missing_ev = 0
        total_ev = 0
        ep_ids: list[str] = []
        for ep in eps:
            ep_ids.append(ep['id'])
            windows += int(ep.get('window_count', 1))
            for ev in ep.get('evidence') or []:
                total_ev += 1
                if ev.get('missing_signals'):
                    missing_ev += 1
                predicates[str(ev.get('predicate', ''))] += 1
                ctx = ev.get('context') or {}
                if ctx.get('place'):
                    places[str(ctx['place'])] += 1
                if ctx.get('activity'):
                    activities[str(ctx['activity'])] += 1
        rollups.append({
            'bucket': bucket,
            'granularity': granularity,
            'episode_count': len(eps),
            'window_count': windows,
            'top_places': dict(places.most_common(5)),
            'top_activities': dict(activities.most_common(5)),
            'top_predicates': dict(predicates.most_common(8)),
            'missing_signal_evidence_ratio': round(missing_ev / total_ev, 4) if total_ev else 0.0,
            'episode_ids': ep_ids,
        })
    return rollups


def build_entity_graph(
    beliefs: list[dict[str, Any]],
    episodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a lightweight co-occurrence graph across predicates, places, activities & counterparts."""
    nodes: dict[str, dict[str, Any]] = {}
    edge_weights: Counter[tuple[str, str, str]] = Counter()
    edge_evidence: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    def add_node(node_id: str, kind: str, label: str) -> None:
        if node_id not in nodes:
            nodes[node_id] = {'id': node_id, 'kind': kind, 'label': label}

    def add_edge(src: str, dst: str, rel: str, ev_ids: list[str]) -> None:
        if src == dst:
            return
        key = (src, dst, rel)
        edge_weights[key] += 1
        edge_evidence[key].update(ev_ids)

    def index_item(pred: str, ctx: dict[str, Any], ev_ids: list[str]) -> None:
        pnode = f'predicate:{pred}'
        add_node(pnode, 'predicate', pred)
        place = ctx.get('place')
        act = ctx.get('activity')
        cp = ctx.get('counterpart')
        if place and place not in ('unknown', ''):
            pl_node = f'place:{place}'
            add_node(pl_node, 'place', str(place))
            add_edge(pnode, pl_node, 'observed_at', ev_ids)
        if act and act not in ('unknown', ''):
            ac_node = f'activity:{act}'
            add_node(ac_node, 'activity', str(act))
            add_edge(pnode, ac_node, 'during_activity', ev_ids)
            if place and place not in ('unknown', ''):
                add_edge(ac_node, f'place:{place}', 'occurs_in', ev_ids)
        if cp and cp not in ('unknown', ''):
            cp_node = f'counterpart:{cp}'
            add_node(cp_node, 'counterpart', str(cp))
            add_edge(pnode, cp_node, 'involves_contact', ev_ids)
            if place and place not in ('unknown', ''):
                add_edge(cp_node, f'place:{place}', 'seen_at', ev_ids)
            if act and act not in ('unknown', ''):
                add_edge(cp_node, f'activity:{act}', 'interacts_during', ev_ids)

    for b in beliefs:
        pred = str(b.get('predicate') or '').strip()
        if not pred:
            continue
        index_item(pred, b.get('context_scope') or {}, list(b.get('supporting_evidence_ids') or b.get('evidence_ids') or []))

    for ep in episodes or []:
        for ev in ep.get('evidence') or []:
            pred = str(ev.get('predicate') or '').strip()
            if not pred:
                continue
            index_item(pred, ev.get('context') or {}, [str(ev['id'])])

    edges = [
        {
            'source': s,
            'target': t,
            'relation': r,
            'weight': w,
            'evidence_ids': sorted(edge_evidence[(s, t, r)]),
        }
        for (s, t, r), w in sorted(edge_weights.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        'node_count': len(nodes),
        'edge_count': len(edges),
        'nodes': list(nodes.values()),
        'edges': edges,
        'authorization': AUTHORIZATION_NOTICE,
    }


def query_neighbors(graph: dict[str, Any], node_id: str, relation: str | None = None) -> list[dict[str, Any]]:
    """Return 1-hop neighbors of `node_id` (both directions) with supporting evidence IDs."""
    matches = []
    for e in graph.get('edges') or []:
        if relation and e['relation'] != relation:
            continue
        if e['source'] == node_id:
            matches.append({'neighbor': e['target'], 'direction': 'out', 'relation': e['relation'], 'weight': e['weight'], 'evidence_ids': e['evidence_ids']})
        elif e['target'] == node_id:
            matches.append({'neighbor': e['source'], 'direction': 'in', 'relation': e['relation'], 'weight': e['weight'], 'evidence_ids': e['evidence_ids']})
    return sorted(matches, key=lambda x: (-x['weight'], x['neighbor']))


def _compact_belief(b: dict[str, Any], tier: str) -> dict[str, Any]:
    return {
        'memory_id': b['id'],
        'tier': tier,
        'memory_type': b.get('memory_type'),
        'statement': b.get('statement'),
        'context_scope': b.get('context_scope') or {},
        'confidence': round(float(b.get('assertion_confidence', b.get('confidence', 0.0))), 4),
        'epistemic_status': b.get('epistemic_status'),
        'evidence_ids': list(b.get('supporting_evidence_ids') or b.get('evidence_ids') or []),
    }


def build_persona_brief(
    beliefs: list[dict[str, Any]],
    policies: list[dict[str, Any]] | None = None,
    inferences: list[dict[str, Any]] | None = None,
    *,
    as_of: datetime | None = None,
    tier_filter: str | None = None,
) -> dict[str, Any]:
    """Build a grounded PersonaAgent-style persona intermediary from approved active beliefs."""
    if tier_filter and tier_filter not in ('current', 'short_term', 'long_term'):
        raise ValueError('tier must be current, short_term, or long_term')

    ref = _ref_time(beliefs, as_of)
    approved = [b for b in beliefs if b.get('approval_status') == 'approved']
    active = [b for b in approved if b.get('epistemic_status') == 'active']
    superseded = [b for b in approved if b.get('epistemic_status') == 'superseded']

    tier_counts = {'current': 0, 'short_term': 0, 'long_term': 0}
    active_habits: list[dict[str, Any]] = []
    context_exceptions: list[dict[str, Any]] = []
    relationship_patterns: list[dict[str, Any]] = []

    for b in sorted(active, key=lambda x: (-float(x.get('assertion_confidence', x.get('confidence', 0.0))), x['id'])):
        tier = classify_tier(b, ref)
        tier_counts[tier] += 1
        if tier_filter and tier != tier_filter:
            continue
        item = _compact_belief(b, tier)
        ctx = b.get('context_scope') or {}
        if b.get('memory_type') == 'relationship' or ctx.get('counterpart'):
            relationship_patterns.append(item)
        elif ctx:
            context_exceptions.append(item)
        else:
            active_habits.append(item)

    recent_shifts = [
        {
            'memory_id': inf.get('memory_id'),
            'explanation': inf.get('explanation'),
            'confidence': inf.get('confidence'),
            'evidence_ids': list(inf.get('supporting_evidence_ids') or []),
        }
        for inf in (inferences or [])
        if inf.get('detector') == 'preference_trend'
    ]
    if not recent_shifts and superseded:
        sup_by_pred = {b['predicate'] for b in superseded}
        for b in active:
            if b['predicate'] in sup_by_pred:
                recent_shifts.append({
                    'memory_id': b['id'],
                    'explanation': f'Updated belief for {b["predicate"]}: now "{b["statement"]}".',
                    'confidence': round(float(b.get('assertion_confidence', b.get('confidence', 0.0))), 4),
                    'evidence_ids': list(b.get('supporting_evidence_ids') or []),
                })

    policy_items = [{'id': p.get('id'), 'scope': p.get('scope'), 'text': p.get('text')} for p in (policies or [])]

    # Delimited, untrusted-data-safe text ready for downstream LLM agents
    lines = ['<PERSONA_BRIEF authorization="not_determined_by_memory">']
    if policy_items:
        lines.append('POLICIES (user-authored, verbatim):')
        for p in policy_items:
            lines.append(f'- [{p["scope"]}] {p["text"]}')
    for section, items in (
        ('ACTIVE_HABITS', active_habits),
        ('CONTEXT_EXCEPTIONS', context_exceptions),
        ('RELATIONSHIP_PATTERNS', relationship_patterns),
    ):
        if items:
            lines.append(f'{section}:')
            for it in items:
                ctx_str = f' when {it["context_scope"]}' if it['context_scope'] else ''
                lines.append(f'- {it["statement"]}{ctx_str} (tier={it["tier"]}, conf={it["confidence"]:.2f}, refs={len(it["evidence_ids"])})')
    if recent_shifts:
        lines.append('RECENT_SHIFTS:')
        for sh in recent_shifts:
            lines.append(f'- {sh["explanation"]}')
    lines.append('</PERSONA_BRIEF>')

    return {
        'reference_time': ref.isoformat(),
        'tier_filter': tier_filter,
        'tier_counts': tier_counts,
        'policies': policy_items,
        'active_habits': active_habits,
        'context_exceptions': context_exceptions,
        'relationship_patterns': relationship_patterns,
        'recent_shifts': recent_shifts,
        'prompt_text': '\n'.join(lines),
        'authorization': AUTHORIZATION_NOTICE,
    }


def detect_surprises(
    beliefs: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    *,
    threshold: float = 0.65,
) -> dict[str, Any]:
    """Detect test-time prediction errors where user_action contradicts an active belief.

    Also flags borderline conditional patterns (0.55 <= P(conditional) < 0.80) as
    candidate exception review questions without altering frozen lifecycle thresholds.
    """
    active_by_pred: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in beliefs:
        if b.get('epistemic_status') == 'active' and b.get('approval_status') == 'approved':
            active_by_pred[str(b['predicate'])].append(b)

    surprises: list[dict[str, Any]] = []
    for ep in episodes:
        for ev in ep.get('evidence') or []:
            if ev.get('source_class') != 'user_action':
                continue
            pred = str(ev.get('predicate') or '')
            ctx = ev.get('context') or {}
            for b in active_by_pred.get(pred, ()):
                bctx = b.get('context_scope') or {}
                if any(ctx.get(k) != v for k, v in bctx.items()):
                    continue
                if ev.get('polarity') == b.get('asserted_polarity'):
                    continue
                # Probability assigned to the observed contradicting outcome = 1 - assertion_confidence
                p_asserted = float(b.get('assertion_confidence', b.get('confidence', 0.5)))
                surprise = round(p_asserted, 4)
                if surprise >= threshold:
                    surprises.append({
                        'memory_id': b['id'],
                        'predicate': pred,
                        'expected_polarity': b.get('asserted_polarity'),
                        'observed_polarity': ev.get('polarity'),
                        'episode_id': ep['id'],
                        'evidence_id': ev['id'],
                        'observed_at': ev['observed_at'].isoformat() if isinstance(ev.get('observed_at'), datetime) else ev.get('observed_at'),
                        'context': ctx,
                        'surprise_score': surprise,
                        'suggested_question': f'Recent action contradicted "{b["statement"]}" in {ctx or "general context"}. Did this preference change or depend on context?',
                    })

    surprises.sort(key=lambda s: (-s['surprise_score'], str(s.get('observed_at') or '')))

    # Borderline conditional candidate check (never auto-splits; asks user only)
    by_pred_ev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        for ev in ep.get('evidence') or []:
            if ev.get('source_class') == 'user_action':
                by_pred_ev[str(ev['predicate'])].append(ev)

    borderline_conditionals: list[dict[str, Any]] = []
    for pred, evs in sorted(by_pred_ev.items()):
        if len(evs) < 4:
            continue
        evs_sorted = sorted(evs, key=lambda e: (str(e.get('observed_at') or ''), e['id']))
        res = compare([int(e['polarity'] == 1) for e in evs_sorted], [e.get('context') or {} for e in evs_sorted])
        p_cond = float(res['posterior']['conditional'])
        if 0.55 <= p_cond < 0.80:
            borderline_conditionals.append({
                'predicate': pred,
                'conditional_posterior': round(p_cond, 4),
                'suggested_attribute': res.get('attribute'),
                'interleaved': res.get('interleaved'),
                'suggested_question': f'"{pred}" shows a borderline context pattern on "{res.get("attribute")}" (P={p_cond:.2f}). Should it split by context?',
            })

    return {
        'threshold': threshold,
        'surprise_count': len(surprises),
        'surprises': surprises[:25],
        'borderline_conditional_count': len(borderline_conditionals),
        'borderline_conditionals': borderline_conditionals,
        'authorization': AUTHORIZATION_NOTICE,
    }
