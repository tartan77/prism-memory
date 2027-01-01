"""The fixed L1-L4 list reaches the call pipeline, which describes people in the team contract's words."""
import json

import pytest

from prism_memory.memory_block import RELATIONSHIP_LABELS, relationship_level
from prism_memory.storage.store import Store
from prism_memory.worklet2.call_log import import_calls
from prism_memory.worklet2.circles import circle_of, fixed_label
from prism_memory.worklet2.demo import Demo
from prism_memory.worklet2.persona_store import PersonaStore
from prism_memory.worklet2.personas import SCOPES
from prism_memory.worklet2.pipeline import Worklet2
from test_erase_person import obs, put

NOW = 1_796_000_000_000


@pytest.fixture
def demo():
    store = Store(':memory:')
    yield Demo(Worklet2(PersonaStore(store)), 'demo-persona', NOW)
    store.close()


def test_the_list_is_exactly_the_agreed_one():
    by_level = {}
    for label, level in RELATIONSHIP_LABELS.items():
        by_level.setdefault(level, set()).add(label)
    assert by_level == {'L1': {'mom', 'dad', 'close_friend'}, 'L2': {'friend', 'school_friend', 'colleague', 'relative'},
                        'L3': {'family_doctor', 'delivery_partner', 'unknown'}, 'L4': {'spam', 'scam'}}


@pytest.mark.parametrize('relationship,closeness,name,label,level', [
    ('family', 'close', 'Papa', 'dad', 'L1'), ('family', 'unknown', 'Mummy', 'mom', 'L1'), ('family', 'close', None, 'family', 'L1'),
    ('family', 'moderate', 'Sharma Aunty', 'relative', 'L2'), ('family', 'distant', None, 'relative', 'L2'), ('partner', 'unknown', None, 'partner', 'L1'),
    ('friend', 'close', None, 'close_friend', 'L1'), ('friend', 'moderate', None, 'friend', 'L2'), ('classmate', 'unknown', None, 'school_friend', 'L2'),
    ('colleague', 'unknown', None, 'colleague', 'L2'), ('manager', 'unknown', None, 'colleague', 'L2'), ('service_contact', 'unknown', 'Ravi Plumber', 'service_contact', 'L3'),
    ('teacher', 'unknown', None, 'unknown', 'L3'), ('other', 'unknown', None, 'unknown', 'L3'), ('unknown', 'unknown', None, 'unknown', 'L3'), (None, 'unknown', None, 'unknown', 'L3')])
def test_contract_words_map_to_the_list(relationship, closeness, name, label, level):
    assert fixed_label(relationship, closeness, name) == (label, level)
    if label in RELATIONSHIP_LABELS:
        assert relationship_level(label)['level'] == level
    assert (circle_of(relationship, closeness) == 1) == (level == 'L1')          # both sides agree on who is close


def test_known_people_keep_their_level_in_a_call(demo):
    def level(contact):
        block = demo.ring(contact=contact, engagement='free')['memory_block']
        return block['relationship_level']['relationship'], block['relationship_level']['level'], block['effective_level']
    want = {'c_papa': ('dad', 'L1', 'L1'), 'c_mummy': ('mom', 'L1', 'L1'), 'c_arjun': ('close_friend', 'L1', 'L1'), 'c_neha': ('colleague', 'L2', 'L2'), None: ('unknown', 'L3', 'L3')}
    assert {c: level(c) for c in want} == want
    # Seen in the ledger, but never described there: not a reason to demote Papa.
    put(demo.engine.store.store, obs('seen', 'note', 'called about dinner', counterpart='c_papa', day=-10))
    assert level('c_papa') == ('dad', 'L1', 'L1')
    # The user's own statement still wins.
    put(demo.engine.store.store, obs('said', 'relationship_status', 'relative', counterpart='c_papa', relationship='relative', day=-5))
    assert level('c_papa') == ('relative', 'L2', 'L2')


def test_imported_relatives_start_at_level_two():
    store = PersonaStore(Store(':memory:'))
    store.create_subject('u1', now_ms=NOW, scopes=SCOPES)
    call = lambda name, number: {'number': number, 'name': name, 'type': 1, 'date_ms': NOW - 1000, 'duration_s': 60}
    import_calls(store, 'u1', [call('Papa', '1'), call('Sharma Aunty', '2'), call('Ravi Plumber', '3')], NOW)
    got = {}
    for r in store.rows('u1', "record_type='relationship'"):
        p = json.loads(r['record'])['relationship']
        got[store.display_name('u1', p['contact_ref'])] = fixed_label(p['relationship'], p['closeness'], store.display_name('u1', p['contact_ref']))
    assert got == {'Papa': ('dad', 'L1'), 'Sharma Aunty': ('relative', 'L2'), 'Ravi Plumber': ('service_contact', 'L3')}
    store.store.close()


def test_erasing_a_quoted_anomaly_removes_the_decision(demo):
    store = demo.engine.store.store
    seen = obs('no', 'call_action_friend', 'decline', counterpart='c_neha', relationship='friend', day=-2)
    seen.claims[0].source_class = 'user_action'                          # one observed decline, not a statement
    put(store, obs('friend', 'relationship_status', 'friend', counterpart='c_neha', relationship='friend', day=-20), seen)
    block = demo.ring(contact='c_neha', engagement='free')['memory_block']
    assert block['anomaly'] and block['anomaly_belief_ids']
    belief = store.lookup('beliefs', block['anomaly_belief_ids'][0], 'demo-persona', ['general'], ['general'])
    store.erase('demo-persona', belief)
    assert not store.db.execute('SELECT 1 FROM w2_decisions WHERE trace LIKE ?', (f"%{belief['id']}%",)).fetchone()
