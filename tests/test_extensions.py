"""Tests for the upgraded deterministic inference engine, 10-node write agent,
adaptive schema unseen topics, and baseline adapter protocol checks.
"""
from datetime import datetime, timedelta, timezone
import json
import pytest

from prism_memory.inference.engine import circular_time_stats, infer, verify_hypothesis
from prism_memory.agent.write import NODES, DECISIONS, run_write_agent
from prism_memory.policy.access import Principal
from prism_memory.schema.models import Claim, Observation
from prism_memory.storage.store import Store
from prism_memory.ledger.episodes import episodes
from prism_memory.beliefs.engine import project


def test_circular_time_stats_concentrated_and_dispersed():
    # Three morning times wrapping close to midnight: 23:50, 00:10, 00:00 -> mean ~00:00, high R
    wrap_times = [
        datetime(2026, 12, 1, 23, 50, tzinfo=timezone.utc),
        datetime(2026, 12, 2, 0, 10, tzinfo=timezone.utc),
        datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc),
    ]
    st = circular_time_stats(wrap_times)
    assert st is not None
    assert st['concentration_R'] > 0.99
    assert st['mean_hour'] < 0.2 or st['mean_hour'] > 23.8

    # Opposite times of day: 06:00 and 18:00 -> R ~ 0
    opp_times = [
        datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc),
    ]
    st2 = circular_time_stats(opp_times)
    assert st2 is not None and st2['concentration_R'] < 0.01


def test_inference_engine_all_five_detectors():
    beliefs = [
        {
            'id': 'b1',
            'predicate': 'morning_coffee',
            'value': 'yes',
            'memory_type': 'routine',
            'context_scope': {'place': 'office', 'counterpart': 'contact:alice'},
            'confidence': 0.85,
            'assertion_confidence': 0.85,
            'asserted_polarity': 1,
            'epistemic_status': 'active',
            'statement': 'morning_coffee: yes',
            'supporting_evidence_ids': ['e1', 'e2', 'e3'],
            'contradicting_evidence_ids': [],
            'exceptions': [],
            'evidence_summary': [
                {'reference': 'e1', 'observed_at': '2026-12-01T09:00:00+00:00', 'polarity': 1},
                {'reference': 'e2', 'observed_at': '2026-12-02T09:15:00+00:00', 'polarity': 1},
                {'reference': 'e3', 'observed_at': '2026-12-03T08:55:00+00:00', 'polarity': 1},
            ],
        },
        {
            'id': 'b2',
            'predicate': 'morning_coffee',
            'value': 'yes',
            'memory_type': 'routine',
            'context_scope': {'place': 'home'},
            'confidence': 0.25,
            'assertion_confidence': 0.75,
            'asserted_polarity': -1,
            'epistemic_status': 'active',
            'statement': 'morning_coffee: not yes',
            'supporting_evidence_ids': ['e4', 'e5'],
            'contradicting_evidence_ids': [],
            'exceptions': [],
            'evidence_summary': [
                {'reference': 'e4', 'observed_at': '2026-12-01T09:00:00+00:00', 'polarity': -1},
                {'reference': 'e5', 'observed_at': '2026-12-02T09:00:00+00:00', 'polarity': -1},
            ],
        },
        {
            'id': 'b3',
            'predicate': 'cycles_to_work',
            'value': 'yes',
            'memory_type': 'behavioural',
            'context_scope': {'place': 'office'},
            'confidence': 0.9,
            'assertion_confidence': 0.9,
            'asserted_polarity': 1,
            'epistemic_status': 'superseded',
            'valid_from': '2026-10-01T09:00:00+00:00',
            'valid_to': '2026-11-01T09:00:00+00:00',
            'statement': 'cycles_to_work: yes',
            'supporting_evidence_ids': ['e6'],
            'contradicting_evidence_ids': [],
            'exceptions': [],
            'evidence_summary': [],
        },
        {
            'id': 'b4',
            'predicate': 'cycles_to_work',
            'value': 'yes',
            'memory_type': 'behavioural',
            'context_scope': {'place': 'office'},
            'confidence': 0.15,
            'assertion_confidence': 0.85,
            'asserted_polarity': -1,
            'epistemic_status': 'active',
            'valid_from': '2026-11-01T09:00:00+00:00',
            'valid_to': None,
            'statement': 'cycles_to_work: not yes',
            'supporting_evidence_ids': ['e7'],
            'contradicting_evidence_ids': [],
            'exceptions': [],
            'evidence_summary': [],
        },
    ]
    res = infer(beliefs)
    detectors = {r['detector'] for r in res}
    assert 'belief_summary' in detectors
    assert 'routine_circular_time' in detectors
    assert 'relationship_pattern' in detectors
    assert 'context_conditioned_habit' in detectors
    assert 'preference_trend' in detectors
    assert 'frequent_place' in detectors
    assert all(r['explanation'] and isinstance(r['supporting_evidence_ids'], list) for r in res)


def test_verify_hypothesis_accepts_and_rejects():
    beliefs = [
        {
            'id': 'b1',
            'predicate': 'drinks_tea',
            'epistemic_status': 'active',
            'approval_status': 'approved',
            'asserted_polarity': 1,
            'assertion_confidence': 0.91,
            'supporting_evidence_ids': ['ev1', 'ev2'],
        }
    ]
    ok = verify_hypothesis({'predicate': 'drinks_tea', 'polarity': 1}, beliefs)
    assert ok['accepted'] is True and ok['evidence_ids'] == ['ev1', 'ev2']

    bad_pol = verify_hypothesis({'predicate': 'drinks_tea', 'polarity': -1}, beliefs)
    assert bad_pol['accepted'] is False and bad_pol['reason'] == 'contradicted_by_ledger'

    missing = verify_hypothesis({'predicate': 'flies_spaceship', 'polarity': 1}, beliefs)
    assert missing['accepted'] is False and missing['reason'] == 'no_supporting_active_belief'


def test_write_agent_ten_node_trace():
    s = Store(':memory:')
    p = Principal(user_id='u1', role='owner', scopes=['general'], sensitivities=['general'])
    payload = {
        'event_id': 'w1',
        'user_id': 'u1',
        'recording_id': 'rec1',
        'recording_start': '2026-12-01T09:00:00+00:00',
        'media_start_s': 0,
        'duration_s': 30,
        'activity': 'meeting',
        'place': 'office',
        'quality': 0.9,
        'consent': True,
        'claims': [{'predicate': 'silences_phone', 'value': 'yes', 'source_class': 'user_action', 'quality': 0.9}],
        'text': 'User silenced phone in meeting.',
    }
    try:
        res = run_write_agent(s, payload, p, 'k1', 'corr-1')
        assert res['ingested'] is True
        assert res['quarantined'] is False
        assert res['decision'] in DECISIONS
        assert tuple(step['node'] for step in res['nodes']) == NODES
        assert res['authorization'] == 'not_determined_by_memory'

        # Replaying with same key returns NOOP
        res2 = run_write_agent(s, payload, p, 'k1', 'corr-2')
        assert res2['ingested'] is False
        assert res2['decision'] == 'NOOP'

        # Denied principal fails at consent_gate
        reader = Principal(user_id='u1', role='reader', scopes=['general'], sensitivities=['general'])
        with pytest.raises(PermissionError):
            run_write_agent(s, payload, reader, 'k2', 'corr-3')
    finally:
        s.close()


def test_adaptive_schema_five_unseen_topics():
    topics = [
        ('sourdough_hydration', '72%'),
        ('guitar_tuning', 'DADGAD'),
        ('bonsai_misting', 'twice_daily'),
        ('chess_opening', 'Sicilian'),
        ('astronomy_scope', 'Dobsonian'),
    ]
    base = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)
    obs = []
    for pred, val in topics:
        # 2 episodes -> still proposed; 3rd episode -> active in predicate registry
        for ep_i in range(3):
            obs.append(Observation(
                event_id=f'{pred}-{ep_i}',
                user_id='u1',
                recording_id=f'{pred}-rec-{ep_i}',
                recording_start=base + timedelta(days=ep_i),
                media_start_s=0.0,
                duration_s=30.0,
                activity='hobby',
                place='home',
                quality=0.9,
                consent=True,
                claims=[Claim(predicate=pred, value=val, memory_type='preference', source_class='user_action', quality=0.9)],
            ))
    beliefs_2 = project(episodes([o for o in obs if not o.event_id.endswith('-2')]))[0]
    beliefs_3 = project(episodes(obs))[0]
    assert all(b['registry_status'] == 'proposed' for b in beliefs_2)
    assert len(beliefs_3) == 5
    assert all(b['registry_status'] == 'active' for b in beliefs_3)
