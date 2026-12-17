from prism_memory.appraisal import Snapshot, appraise
from prism_memory.prediction import predict, ACTIONS


def snap(**kw):
    return Snapshot(**{'snapshot_id': 's1', 'user_id': 'u', 'event': 'incoming_call', **kw})


def memory(**kw):
    return {'id': 'm1', 'user_id': 'u', 'predicate': 'declines_calls', 'value': 'yes',
            'asserted_polarity': 1, 'confidence': 0.9, 'context_scope': {},
            'epistemic_status': 'active', 'approval_status': 'approved',
            'evidence_ids': ['e1'], **kw}


def test_memory_supports_claim():
    c = appraise(snap(activity='meeting'), [memory()])
    assert c.claim == 'unavailable' and c.memory_refs == ['m1'] and c.evidence_ids == ['e1']


def test_unapproved_and_other_user_ignored():
    c = appraise(snap(), [memory(approval_status='pending'), memory(user_id='x')])
    assert c.claim == 'uncertain' and not c.memory_refs


def test_conflict_is_flagged():
    c = appraise(snap(activity='idle'), [memory()])
    assert c.claim == 'uncertain' and 'conflict:memory_vs_activity' in c.flags


def test_prediction_learns_and_sums_to_one():
    s = snap(activity='meeting', counterpart='sam')
    c = appraise(s, [])
    ex = [{'user_id': 'u', 'claim': 'unavailable', 'counterpart': 'sam',
           'urgency': 'unknown', 'action': 'propose_time'}]
    ranked = predict(c, s, ex)
    assert ranked[0]['action'] == 'propose_time' and len(ranked) == len(ACTIONS)
    assert abs(sum(r['probability'] for r in ranked) - 1) < 0.01
