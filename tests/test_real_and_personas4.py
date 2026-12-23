"""Tests for real AMI 2018 notification adapter and 4-persona multi-relationship integration."""
from datetime import datetime, timezone
from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.eval.personas4 import RELATIONSHIPS, generate_personas4, seed_personas4
from prism_memory.ingest.ami2018_adapter import categorize_package, parse_sql_line, to_observations
from prism_memory.storage.store import Store


def test_ami2018_sql_parser_and_missingness_cap():
    line = "('1', 16, -100, 1, 'com.viber.voip', 1526474747, 1526474778, 1, 0, 1, 0, '0,300', 0, 2, 0, 1, 2, 1, 17),"
    row = parse_sql_line(line)
    assert row is not None
    assert row['user_id'] == 'ami-u1'
    assert row['category'] == 'call_voip'
    row['delay_s'] = row['time_removed'] - row['time_posted']
    row['attended_quickly'] = 1
    obs = to_observations([row])
    assert len(obs) == 1
    # Location unavailable in 19-col dump -> 0.67 missing-modality quality cap applied automatically
    assert obs[0].quality == 0.67
    assert obs[0].signals['location'] is None
    assert categorize_package('com.whatsapp') == 'messaging'


def test_personas4_all_relationships_and_memory_types():
    data = generate_personas4(events_per_persona=60)
    assert len(data['personas']) == 4
    s = Store(':memory:')
    try:
        summary = seed_personas4(s, data)
        assert set(summary.keys()) == {'aarav', 'meera', 'kabir', 'ananya'}
        for uid, info in summary.items():
            assert info['episodes'] >= 40
            assert info['beliefs'] >= 15
            assert info['policies'] >= 2
            # Verify all 4 requested relationships are stored in context scopes / predicates
            bs = s.scoped('beliefs', uid, ['general'], ['general'])
            preds = {b['predicate'] for b in bs}
            for rel in RELATIONSHIPS:
                assert f'call_action_{rel}' in preds
    finally:
        s.close()


def test_list_personas_endpoint_scoped():
    import json, os
    owner_tok = 'p4-owner-test'
    os.environ['PRISM_CLIENT_TOKENS'] = json.dumps({
        owner_tok: {'user_id': 'aarav', 'role': 'owner', 'scopes': ['general'], 'sensitivities': ['general']},
    })
    s = Store(':memory:')
    try:
        seed_personas4(s, generate_personas4(events_per_persona=24))
        app = create_app(s)
        with TestClient(app) as client:
            r = client.get('/v1/personas', headers={'Authorization': 'Bearer ' + owner_tok})
            assert r.status_code == 200
            ps = r.json()['personas']
            assert len(ps) == 1 and ps[0]['user_id'] == 'aarav'
            assert ps[0]['belief_count'] > 0
            assert client.get('/v1/personas').status_code == 401
    finally:
        s.close()
