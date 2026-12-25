from prism_memory.appraise.scenarios import build
from prism_memory.appraise.appraiser import appraise, predict


def test_scenario_set_is_balanced_and_valid():
    s = build(); assert len(s) == 60 and len({x['id'] for x in s}) == 60


def test_unapproved_memories_never_used():
    for x in build():
        a = appraise(x['snapshot'], x['memories']); st = {m['id']: m['status'] for m in x['memories']}
        assert all(st[e] == 'approved' for e in a['evidence'])


def test_prediction_is_a_ranking_not_an_authorisation():
    x = build()[0]; r = predict(x['snapshot'], appraise(x['snapshot'], x['memories']))
    assert abs(sum(p for _, p in r) - 1) < .01 and 'authorized' not in str(r)


def test_conflict_is_flagged_and_safe_action_first():
    x = next(x for x in build() if x['template'] == 'conflicting_memories'); a = appraise(x['snapshot'], x['memories'])
    assert 'conflict' in a['flags'] and predict(x['snapshot'], a)[0][0] == 'propose_time'


def test_three_hand_authored_scenarios_are_present_and_gated():
    from prism_memory.appraise.eval import scenarios

    extra = [x for x in scenarios() if x['id'].startswith('hand_')]
    assert len(extra) == 3
    assert {x['expected_action'] for x in extra} == {'propose_time', 'reply_now'}
    for x in extra:
        a = appraise(x['snapshot'], x['memories'])
        assert a['claim'] == x['expected_claim']
        assert predict(x['snapshot'], a)[0][0] == x['expected_action']
        assert all(m['status'] == 'approved' for m in x['memories'] if m['id'] in a['evidence'])
