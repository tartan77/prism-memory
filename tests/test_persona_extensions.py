"""Unit and FastAPI integration tests for LightMem-Ego / PersonaAgent-inspired
persona memory helpers: 3-tier hierarchy, multiscale rollups, entity graph,
grounded persona brief, prediction-error surprise tracker, and borderline conditionals.
"""
from datetime import datetime, timedelta, timezone
import json

import pytest
from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.demo import demo_tokens, replay
from prism_memory.inference.persona import (
    build_entity_graph,
    build_persona_brief,
    classify_tier,
    detect_surprises,
    multiscale_rollups,
    query_neighbors,
    tier_summary,
)
from prism_memory.storage.store import Store


def test_classify_tier_current_short_and_long():
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    assert classify_tier({'memory_type': 'working', 'valid_from': (now - timedelta(days=2)).isoformat()}, now) == 'current'
    assert classify_tier({'memory_type': 'behavioural', 'valid_from': (now - timedelta(minutes=45)).isoformat()}, now) == 'current'
    assert classify_tier({'memory_type': 'behavioural', 'valid_from': (now - timedelta(days=3)).isoformat()}, now) == 'short_term'
    assert classify_tier({'memory_type': 'behavioural', 'valid_from': (now - timedelta(days=14)).isoformat()}, now) == 'long_term'
    assert classify_tier({'memory_type': 'semantic', 'valid_from': now.isoformat()}, now) == 'long_term'
    assert classify_tier({'memory_type': 'policy', 'valid_from': now.isoformat()}, now) == 'long_term'

    summary = tier_summary([
        {'id': '1', 'memory_type': 'working', 'valid_from': now.isoformat()},
        {'id': '2', 'memory_type': 'preference', 'valid_from': (now - timedelta(days=2)).isoformat()},
        {'id': '3', 'memory_type': 'semantic', 'valid_from': now.isoformat()},
    ], as_of=now)
    assert summary['counts'] == {'current': 1, 'short_term': 1, 'long_term': 1}


def test_multiscale_rollups_daily_and_weekly():
    eps = [
        {
            'id': 'ep1',
            'observed_at': '2026-12-01T09:00:00+00:00',
            'window_count': 4,
            'evidence': [{'predicate': 'declines_calls', 'context': {'place': 'office', 'activity': 'meeting'}, 'missing_signals': ['audio']}],
        },
        {
            'id': 'ep2',
            'observed_at': '2026-12-01T15:00:00+00:00',
            'window_count': 2,
            'evidence': [{'predicate': 'drinks_tea', 'context': {'place': 'office', 'activity': 'break'}, 'missing_signals': []}],
        },
        {
            'id': 'ep3',
            'observed_at': '2026-12-10T10:00:00+00:00',
            'window_count': 1,
            'evidence': [{'predicate': 'cycles_to_work', 'context': {'place': 'home', 'activity': 'commute'}, 'missing_signals': []}],
        },
    ]
    daily = multiscale_rollups(eps, 'daily')
    assert len(daily) == 2
    assert daily[0]['bucket'] == '2026-12-01'
    assert daily[0]['window_count'] == 6
    assert daily[0]['missing_signal_evidence_ratio'] == 0.5
    assert daily[0]['episode_ids'] == ['ep1', 'ep2']

    weekly = multiscale_rollups(eps, 'weekly')
    assert len(weekly) == 2
    assert weekly[0]['bucket'].startswith('2026-W')

    with pytest.raises(ValueError):
        multiscale_rollups(eps, 'monthly')


def test_entity_graph_and_neighbors():
    beliefs = [
        {
            'id': 'b1',
            'predicate': 'accept_calls_from_contact',
            'context_scope': {'place': 'office', 'activity': 'meeting', 'counterpart': 'contact:alice'},
            'supporting_evidence_ids': ['ev1', 'ev2'],
        }
    ]
    g = build_entity_graph(beliefs)
    assert g['authorization'] == 'not_determined_by_memory'
    assert g['node_count'] == 4
    nbrs = query_neighbors(g, 'counterpart:contact:alice')
    assert any(n['neighbor'] == 'predicate:accept_calls_from_contact' and n['evidence_ids'] == ['ev1', 'ev2'] for n in nbrs)


def test_persona_brief_filters_unapproved_and_formats_prompt():
    beliefs = [
        {
            'id': 'b_ok',
            'predicate': 'decline_calls',
            'memory_type': 'behavioural',
            'statement': 'decline_calls: yes',
            'context_scope': {'activity': 'meeting'},
            'confidence': 0.92,
            'assertion_confidence': 0.92,
            'epistemic_status': 'active',
            'approval_status': 'approved',
            'valid_from': '2026-12-20T09:00:00+00:00',
            'supporting_evidence_ids': ['ev1'],
        },
        {
            'id': 'b_pending',
            'predicate': 'secret_guess',
            'memory_type': 'behavioural',
            'statement': 'secret_guess: yes',
            'context_scope': {},
            'confidence': 0.6,
            'assertion_confidence': 0.6,
            'epistemic_status': 'candidate',
            'approval_status': 'pending',
            'valid_from': '2026-12-20T09:00:00+00:00',
            'supporting_evidence_ids': ['ev2'],
        },
    ]
    policies = [{'id': 'p1', 'scope': 'general', 'text': 'Never disturb during meetings.'}]
    brief = build_persona_brief(beliefs, policies)
    assert brief['authorization'] == 'not_determined_by_memory'
    assert len(brief['context_exceptions']) == 1
    assert 'secret_guess' not in brief['prompt_text']
    assert 'Never disturb during meetings.' in brief['prompt_text']


def test_detect_surprises_and_borderline_conditional():
    beliefs = [
        {
            'id': 'b1',
            'predicate': 'decline_calls',
            'statement': 'decline_calls: yes',
            'context_scope': {'activity': 'meeting'},
            'asserted_polarity': 1,
            'assertion_confidence': 0.91,
            'epistemic_status': 'active',
            'approval_status': 'approved',
        }
    ]
    eps = [
        {
            'id': 'ep_surprise',
            'evidence': [
                {
                    'id': 'ev_s1',
                    'predicate': 'decline_calls',
                    'source_class': 'user_action',
                    'polarity': -1,
                    'observed_at': '2026-12-22T10:00:00+00:00',
                    'context': {'activity': 'meeting', 'place': 'office'},
                }
            ],
        }
    ]
    out = detect_surprises(beliefs, eps, threshold=0.65)
    assert out['authorization'] == 'not_determined_by_memory'
    assert out['surprise_count'] == 1
    assert out['surprises'][0]['surprise_score'] == 0.91
    assert 'contradicted' in out['surprises'][0]['suggested_question']


def test_fastapi_persona_endpoints_end_to_end():
    owner_token, reader_token = demo_tokens()
    store = Store(':memory:')
    try:
        app = create_app(store)
        replay(store, app, owner_token)
        with TestClient(app) as client:
            # Unauthenticated fails closed
            assert client.get('/v1/persona/brief').status_code == 401

            hdr_owner = {'Authorization': 'Bearer ' + owner_token}
            hdr_reader = {'Authorization': 'Bearer ' + reader_token}

            brief = client.get('/v1/persona/brief', headers=hdr_owner)
            assert brief.status_code == 200
            bd = brief.json()
            assert bd['authorization'] == 'not_determined_by_memory'
            assert '<PERSONA_BRIEF' in bd['prompt_text']
            assert bd['policies']

            # Reader can read brief/graph/rollups, cannot read owner-only surprises
            assert client.get('/v1/persona/brief', headers=hdr_reader).status_code == 200
            assert client.get('/v1/persona/surprises', headers=hdr_reader).status_code == 403

            graph = client.get('/v1/persona/graph', headers=hdr_owner)
            assert graph.status_code == 200 and graph.json()['edge_count'] > 0
            nbr = client.get('/v1/persona/graph', params={'node': 'counterpart:contact:a'}, headers=hdr_owner)
            assert nbr.status_code == 200 and len(nbr.json()['neighbors']) > 0

            rollups = client.get('/v1/persona/rollups', params={'granularity': 'daily'}, headers=hdr_owner)
            assert rollups.status_code == 200 and len(rollups.json()['rollups']) > 0

            surprises = client.get('/v1/persona/surprises', headers=hdr_owner)
            assert surprises.status_code == 200 and surprises.json()['authorization'] == 'not_determined_by_memory'
    finally:
        store.close()
