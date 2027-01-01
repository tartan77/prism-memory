"""One erase clears a person from the call memory and from the evidence ledger."""
from datetime import datetime, timedelta, timezone
import json
import sqlite3

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from prism_memory.api.app import create_app
from prism_memory.ledger.people import Person, norm
from prism_memory.schema.models import Claim, Observation, Policy
from prism_memory.storage.store import Store
from prism_memory.worklet2.demo import Demo
from prism_memory.worklet2.persona_store import PersonaStore
from prism_memory.worklet2.pipeline import Worklet2

NOW = 1_790_000_000_000
D = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)


def obs(eid, predicate='call_action_family', value='reply_now', user='demo-persona', day=0, text='', scope='general', sens='general', **context):
    return Observation(event_id=eid, user_id=user, recording_id=eid, recording_start=D + timedelta(days=day), media_start_s=0, duration_s=30,
                       activity='desk', place='home', context=context, text=text, quality=1, consent=True, consent_scope=scope, sensitivity=sens,
                       channel='authenticated_user', claims=[Claim(predicate=predicate, value=value, source_class='explicit_user', quality=1)])


def put(store, *items):
    for o in items:
        store.ingest(o, o.event_id)


def ids(store, user='demo-persona'):
    return {o.event_id for o in store.get_events(user)}


@pytest.fixture
def both(tmp_path):
    path = tmp_path / 'p.sqlite'
    store = Store(path)
    engine = Worklet2(PersonaStore(store))
    yield engine, store, Demo(engine, 'demo-persona', NOW), path
    store.close()


def test_one_erase_clears_both_memories(both):
    engine, store, demo, path = both
    put(store, obs('e1', counterpart='c_papa'), obs('e2', counterpart='Papa', day=1), obs('e3', 'call_action_papa', day=2),
        obs('e4', 'note', 'x', day=3, text='c_papa asked about dinner'), obs('e5', 'health_note', 'x', counterpart='c_papa', scope='health', sens='sensitive'),
        obs('keep', 'call_action_friend', 'wait', counterpart='c_arjun', day=4))
    demo.ring(contact='c_papa', engagement='free')
    receipt = engine.erase_contact('demo-persona', 'c_papa', demo.now)
    assert receipt['counts']['ledger_events'] == 5 and receipt['counts']['ledger_memories'] >= 4 and receipt['counts']['records'] > 10
    assert receipt['still_mentioned'] == {'events': 0, 'memories': [], 'policies': []}
    assert ids(store) == {'keep'}
    store.rebuild('demo-persona')                                       # nothing comes back from the projection
    assert {b['predicate'] for b in store.scoped('beliefs', 'demo-persona', ['general', 'health'], ['general', 'sensitive'])} == {'call_action_friend'}
    store.close()
    db = sqlite3.connect(path)
    for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        rows = repr(db.execute(f'SELECT * FROM "{table}"').fetchall()).lower()
        assert 'c_papa' not in rows and 'action_papa' not in rows, table
    db.close()
    raw = path.read_bytes().lower()
    assert b'c_papa' not in raw and b'action_papa' not in raw and b'about dinner' not in raw


def test_erased_person_stays_erased(both):
    engine, store, demo, _ = both
    put(store, obs('e1', counterpart='c_papa'))
    engine.erase_contact('demo-persona', 'c_papa', demo.now, also=['contact:a'])
    for who in ('c_papa', 'contact:a', 'Contact:A'):                     # for example from an offline queue
        with pytest.raises(PermissionError, match='person was erased'):
            put(store, obs('late', counterpart=who))
    with pytest.raises(PermissionError, match='replayed'):
        put(store, obs('e1'))
    put(store, obs('other', counterpart='contact:b'))
    put(store, obs('elsewhere', counterpart='c_papa', user='someone-else'))  # another user's memory is untouched
    again = engine.erase_contact('demo-persona', 'c_papa', demo.now)     # repeating is harmless
    assert again['counts']['ledger_events'] == 0 and ids(store) == {'other'} and ids(store, 'someone-else') == {'elsewhere'}


def test_other_people_keep_their_evidence(both):
    engine, store, demo, _ = both
    put(store, obs('p', counterpart='c_papa'), obs('m', counterpart='c_mummy', day=1), obs('papaya', 'likes_papaya', 'yes', day=2),
        obs('longer', counterpart='c_papa_2', day=3))
    engine.erase_contact('demo-persona', 'c_papa', demo.now)
    assert ids(store) == {'m', 'papaya', 'longer'}


def test_ordinary_words_are_reported_not_erased(both):
    """A contact saved as "Office" must not take every memory of the office with it."""
    engine, store, demo, _ = both
    engine.store.set_name('demo-persona', 'c_77', 'Office')
    put(store, obs('call', counterpart='Office'), obs('work', 'works_from_office', 'yes', day=1, text='I am at the office on Mondays'), obs('free', 'hobby', 'chess', day=2))
    store.policy_put(Policy(user_id='demo-persona', policy_id='rule', scope='general', text='Never share my office address'))
    left = engine.erase_contact('demo-persona', 'c_77', demo.now)['still_mentioned']
    assert ids(store) == {'work', 'free'}
    assert left['events'] == 1 and left['policies'] == ['rule'] and len(left['memories']) == 1
    assert store.lookup('beliefs', left['memories'][0], 'demo-persona', ['general'], ['general'])['predicate'] == 'works_from_office'
    done = engine.erase_contact('demo-persona', 'c_77', demo.now, also=['Office'], include_mentions=True)
    assert done['counts']['ledger_policies'] == 1 and ids(store) == {'free'} and not store.policies('demo-persona', ['general'])


def test_shared_name_is_not_enough_to_erase(both):
    engine, store, demo, _ = both
    engine.store.set_name('demo-persona', 'c_1', 'Ashok')
    engine.store.set_name('demo-persona', 'c_2', 'Ashok 2')
    put(store, obs('a', counterpart='Ashok'), obs('b', counterpart='c_1', day=1))
    left = engine.erase_contact('demo-persona', 'c_1', demo.now)['still_mentioned']
    assert ids(store) == {'a'} and left['events'] == 1                  # could be the other Ashok, so the user decides


def test_erasing_a_ledger_memory_drops_decisions_that_quote_it(both):
    engine, store, demo, _ = both
    put(store, *(obs(f'h{i}', 'call_action_friend', 'wait', day=-300 + i) for i in range(3)))
    b = next(b for b in store.scoped('beliefs', 'demo-persona', ['general'], ['general']) if b['approval_status'] == 'approved')
    demo.ring(contact='c_arjun', engagement='free')
    quoting = "SELECT count(*) FROM w2_decisions WHERE memory_ids LIKE ?"
    assert store.db.execute(quoting, (f'%{b["id"]}%',)).fetchone()[0] == 1
    store.erase('demo-persona', b)
    assert store.db.execute(quoting, (f'%{b["id"]}%',)).fetchone()[0] == 0


def test_facts_keyed_by_contact_go_too(both):
    engine, store, demo, _ = both
    from prism_memory.worklet2.personas import record
    consent = store.db.execute('SELECT consent_ref FROM w2_consents').fetchone()[0]
    engine.store.put_record('demo-persona', record('f1', 'semantic_fact', {'fact_key': 'last_tone.c_papa', 'fact_value': 'warm'}, consent=consent, at_ms=NOW))
    engine.erase_contact('demo-persona', 'c_papa', demo.now)
    assert not engine.store.rows('demo-persona', 'memory_id=?', ('f1',))


def test_names_in_indian_scripts_stay_distinct():
    assert norm('पापा') != norm('पीपी') and norm('contact:Ravi-Plumber') == norm('Ravi Plumber') == 'ravi_plumber'
    assert Person(['पापा']).kind_text('पापा ने फोन किया') == 'mention'
    assert Person(['पाप']).kind_text('पापा ने फोन किया') is None
    with pytest.raises(ValueError):
        Person([' '])


def test_route_and_command(tmp_path, monkeypatch):
    path = tmp_path / 'r.sqlite'
    store = Store(path)
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', json.dumps({
        'own': {'user_id': 'u', 'role': 'owner', 'scopes': ['general'], 'sensitivities': ['general']},
        'see': {'user_id': 'u', 'role': 'reader', 'scopes': ['general'], 'sensitivities': ['general']}}))
    with TestClient(create_app(store)) as c:
        put(store, obs('e1', user='u', counterpart='contact:a'), obs('e2', user='u', counterpart='Alice', day=1), obs('e3', user='u', counterpart='contact:b', day=2))
        url = '/v2/contacts/contact:a'
        assert c.delete(url, headers={'Authorization': 'Bearer see'}).status_code == 403 and len(ids(store, 'u')) == 3
        r = c.delete(url, params={'also': ['Alice']}, headers={'Authorization': 'Bearer own'})
        assert r.status_code == 200 and r.json()['counts']['ledger_events'] == 2 and ids(store, 'u') == {'e3'}
    store.close()
    from prism_memory.cli import app
    r = CliRunner().invoke(app, ['w2', 'forget', 'u', 'x', '--also', 'contact:b', '--db', str(path)])
    assert r.exit_code == 0 and json.loads(r.stdout)['counts']['ledger_events'] == 1


def test_offline_queue_cannot_bring_the_person_back(tmp_path, monkeypatch):
    store = Store(tmp_path / 's.sqlite')
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', json.dumps({'own': {'user_id': 'u', 'role': 'owner', 'scopes': ['general'], 'sensitivities': ['general']}}))
    auth = {'Authorization': 'Bearer own'}

    def event(n, who):
        o = obs(f'q{n}', user='u', counterpart=who).model_dump(mode='json')
        o['claims'][0]['source_class'], o['channel'] = 'user_action', 'perception'
        return {'client_event_id': f'dev-{n}', 'client_seq': n, 'occurred_at': o['recording_start'], 'kind': 'observation', 'payload': o}
    with TestClient(create_app(store)) as c:
        assert c.delete('/v2/contacts/contact:a', headers=auth).status_code == 200
        r = c.post('/v1/sync/batch', headers=auth | {'Idempotency-Key': 'k1'},
                   json={'device_id': 'phone', 'events': [event(1, 'contact:a'), event(2, 'contact:b')]})
        assert r.status_code == 200, r.text
        assert [x['status'] for x in r.json()['events']] == ['conflict', 'applied'] and ids(store, 'u') == {'q2'}
    store.close()
