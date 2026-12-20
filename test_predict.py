import numpy as np
from prism_memory.predict.sim import make_user, Event, DAY
from prism_memory.predict.model import Memory


def ev(t, action, contact='friend_0'):
    return Event(t, contact, 'friend', 'meeting', 'morning', action)


def test_probabilities_sum_to_one_and_ranked():
    m = Memory(levels=('global', 'rel', 'rel_act'), contact=True, hl=30)
    for i in range(20): m.update(ev(i * DAY, 2))
    r = m.ranked(ev(21 * DAY, 0))
    assert abs(sum(p for _, p in r) - 1) < 1e-9 and r[0][0] == 'decline'


def test_decay_uses_event_time_and_adapts_to_change():
    m = Memory(levels=('rel_act',), hl=14)
    for i in range(30): m.update(ev(i * DAY, 2))
    for i in range(30, 55): m.update(ev(i * DAY, 3))
    assert m.ranked(ev(56 * DAY, 0))[0][0] == "propose_time"


def test_prediction_does_not_mutate_memory():
    m = Memory(levels=('rel_act',), hl=14)
    m.update(ev(0, 1)); before = {k: (v[0].copy(), v[1]) for k, v in m.n.items()}
    m.predict(ev(50 * DAY, 1))
    assert all(np.array_equal(before[k][0], m.n[k][0]) and before[k][1] == m.n[k][1] for k in before)


def test_simulator_deterministic():
    a, _, _ = make_user(7, 'sudden'); b, _, _ = make_user(7, 'sudden')
    assert [e.action for e in a] == [e.action for e in b]


def test_router_picks_contact_when_enough_history():
    from prism_memory.predict.model import Routed, persona_summary
    m = Routed(levels=('global', 'rel', 'rel_act'), hl=30)
    assert m.route(ev(0, 2)) == 'pattern'
    for i in range(12): m.update(ev(i * DAY, 2))
    assert m.route(ev(13 * DAY, 2)) == 'contact'
    assert 'friend calls during meeting: usually decline' in persona_summary(m)[0]
