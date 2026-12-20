from fastapi.testclient import TestClient
from prism_memory.serve.app import make_app
from prism_memory.appraise.scenarios import build

c = TestClient(make_app())


def test_health():
    assert c.get('/health').json()['status'] == 'ok'


def test_appraise_predict_contract_and_no_authorization():
    x = build()[0]; r = c.post('/v1/appraise-predict', json=dict(snapshot=x['snapshot'], memories=x['memories'])).json()
    assert r['claim'] == x['expected_claim'] and r['authorization'] == 'not_determined_by_memory'
    assert abs(sum(a['confidence'] for a in r['ranked_actions']) - 1) < .01 and r['latency_ms'] >= 0


def test_unapproved_memory_never_in_evidence():
    x = next(x for x in build() if x['template'] == 'pending_only'); r = c.post('/v1/appraise-predict', json=dict(snapshot=x['snapshot'], memories=x['memories'])).json()
    assert r['evidence'] == [] and r['claim'] == 'uncertain'


def test_feedback_teaches_the_user_memory():
    e = dict(contact='sam', relationship='friend', activity='meeting', part_of_day='morning', timestamp_ms=1_760_000_000_000)
    for i in range(15): c.post('/v1/users/t1/feedback', json=dict(e, action='decline', timestamp_ms=e['timestamp_ms'] + i * 3_600_000))
    r = c.post('/v1/users/t1/predict', json=dict(e, timestamp_ms=e['timestamp_ms'] + 20 * 3_600_000)).json()
    assert r['ranked_actions'][0]['action'] == 'decline'
    assert any('decline' in s for s in c.get('/v1/users/t1/summary').json()['summary'])


def test_bad_input_rejected():
    assert c.post('/v1/users/t2/feedback', json=dict(contact='x', relationship='friend', activity='meeting', part_of_day='morning', action='explode')).status_code == 422
