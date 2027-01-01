"""Training data export: reviewed real events, synthetic users, and the rules that keep them honest."""
import copy
import json

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from prism_memory.api.app import create_app
from prism_memory.cli import app
from prism_memory.storage.store import Store
from prism_memory.worklet2 import training as T
from prism_memory.worklet2.appraise import accept_model, build_prompt
from prism_memory.worklet2.contracts import ContractError
from prism_memory.worklet2.persona_store import PersonaStore
from prism_memory.worklet2.personas import SCOPES, record
from prism_memory.worklet2.pipeline import Worklet2
from prism_memory.worklet2.scenarios import handoff

NOW = 1_790_000_000_000
HOUR = 3_600_000


def real_user(store, name='u1', scopes=SCOPES, events=3, contact='c_papa', engagements=('meeting', 'free', 'driving')):
    engine = Worklet2(PersonaStore(store))
    consent = engine.store.create_subject(name, now_ms=NOW, scopes=scopes, data_origin='real')
    engine.store.put_record(name, record(f'rel_{name}', 'relationship', {'contact_ref': contact, 'relationship': 'family', 'relationship_source': 'user_declared',
                                                                       'closeness': 'close'}, consent=consent, at_ms=NOW))
    ids = []
    for i in range(events):
        d = engine.process(handoff(name, NOW + (i + 1) * HOUR, contact=contact, engagement=engagements[i % len(engagements)]), name)['decision']
        ids.append(d['claim']['event']['event_id'])
    return engine, ids


@pytest.fixture
def user():
    store = Store(':memory:')
    yield real_user(store)
    store.close()


@pytest.fixture(scope='module')
def made_up():
    return T.export_synthetic(users=10, events=8, seed=3, now_ms=NOW)[0]


def test_only_reviewed_events_are_exported(user):
    engine, (a, b, c) = user
    with pytest.raises(ValueError, match='3 not reviewed yet'):
        T.export_real(engine.store, ['u1'], NOW + DAY)
    T.review_appraisal(engine.store, 'u1', a, True, NOW + 5 * HOUR)
    T.review_appraisal(engine.store, 'u1', b, False, NOW + 5 * HOUR)
    engine.record_action('u1', a, 'defer_call', NOW + 6 * HOUR)
    doc, left = T.export_real(engine.store, ['u1'], NOW + DAY)
    [s] = doc['samples']
    assert left == {'rejected in review': 1, 'not reviewed yet': 1}
    assert s['label_provenance'] == {'origin': 'user_confirmed', 'source_ref': a, 'reviewer_ref': 'user', 'reviewed_at_unix_ms': NOW + 5 * HOUR, 'review_status': 'approved'}
    assert s['actual_user_action'] == 'defer_call' and s['training_consent_ref'] == 'consent_u1' and s['context_ref']['data_origin'] == 'real'
    assert s['prediction_cutoff_unix_ms'] == NOW + HOUR and 'defer_call' not in json.dumps(s['input'])
    assert [x['event_id'] for x in T.unreviewed(engine.store, 'u1')] == [c]


def test_corrections_become_the_target(user):
    engine, (a, *_) = user
    T.review_appraisal(engine.store, 'u1', a, True, NOW, reviewer='anna', edits={'meaning_for_user': 'He is presenting to the board.', 'urgency': 'unknown'})
    s = T.export_real(engine.store, ['u1'], NOW + DAY)[0]['samples'][0]
    assert s['target']['meaning_for_user']['text'] == 'He is presenting to the board.' and s['target']['meaning_for_user']['support']['evidence_ids']
    assert s['label_provenance']['origin'] == 'human_reviewed' and s['label_provenance']['reviewer_ref'] == 'anna'
    for bad in ({'mood': 'sad'}, {'urgency': 'extreme'}, {'urgency_support': {'evidence_ids': ['ev_999'], 'memory_ids': []}}):
        with pytest.raises(ContractError):
            T.review_appraisal(engine.store, 'u1', a, True, NOW, edits=bad)
    with pytest.raises(KeyError):
        T.review_appraisal(engine.store, 'u1', 'evt_none', True, NOW)


def test_no_training_consent_no_export(user):
    engine, (a, *_) = user
    T.review_appraisal(engine.store, 'u1', a, True, NOW)
    other, (x, *_) = real_user(engine.store.store, 'u2', scopes=[s for s in SCOPES if s != 'training'], contact='c_x')
    T.review_appraisal(other.store, 'u2', x, True, NOW)
    with pytest.raises(PermissionError, match='training'):
        T.export_real(engine.store, ['u1', 'u2'], NOW + DAY)          # one person's refusal is not quietly skipped
    engine.revoke_consent('u1', 'consent_u1', NOW + 2 * HOUR)
    with pytest.raises(PermissionError, match='training'):
        T.export_real(engine.store, ['u1'], NOW + DAY)


def test_erasing_a_person_removes_their_samples(user):
    engine, (a, *_) = user
    T.review_appraisal(engine.store, 'u1', a, True, NOW)
    engine.erase_contact('u1', 'c_papa', NOW + DAY)
    assert engine.store.db.execute('SELECT count(*) FROM w2_labels').fetchone()[0] == 0
    with pytest.raises(ValueError, match='no events yet'):
        T.export_real(engine.store, ['u1'], NOW + DAY)


def test_synthetic_dataset_is_valid_repeatable_and_marked(made_up):
    again = T.export_synthetic(users=10, events=8, seed=3, now_ms=NOW)[0]
    assert again == made_up and T.export_synthetic(users=10, events=8, seed=4, now_ms=NOW)[0]['dataset_version'] != made_up['dataset_version']
    groups = {}
    for s in made_up['samples']:
        groups.setdefault(s['group_ref'], set()).add(s['split'])
        assert s['label_provenance']['origin'] == 'synthetic' and s['context_ref']['data_origin'] == 'synthetic' and s['training_consent_ref'] is None
        assert s['actual_user_action']
    assert all(len(v) == 1 for v in groups.values()) and {x for v in groups.values() for x in v} == set(T.SPLITS)


def test_held_out_situations_never_reach_training(made_up):
    def unusual(s):
        facts = {(e['field_path'], e['value']) for e in s['input']['evidence']}
        return (('trigger_event.sender.number_verification', 'failed') in facts or ('short_term_memory.ongoing_call', True) in facts
                or 'They have not spoken for' in s['target']['meaning_for_user']['text'] or any('flagged' in m for m in s['target']['missing_information']))
    kinds = {split: sum(unusual(s) for s in made_up['samples'] if s['split'] == split) for split in T.SPLITS}
    assert kinds['train'] == kinds['validation'] == kinds['test'] == 0 and kinds['ood_test'] > 0


@pytest.mark.parametrize('damage,why', [
    (lambda s, d: s.update(split='test' if s['split'] != 'test' else 'train'), 'two splits'),
    (lambda s, d: s['input']['evidence'][0].update(observed_at_unix_ms=s['prediction_cutoff_unix_ms'] + 1), 'after the event'),
    (lambda s, d: s['target']['what_is_happening']['support']['evidence_ids'].append('ev_999'), 'not in the input'),
    (lambda s, d: s['context_ref'].update(data_origin='real'), 'made-up label'),
    (lambda s, d: (s['context_ref'].update(data_origin='real'), s['label_provenance'].update(origin='human_reviewed')), 'no consent'),
    (lambda s, d: d['samples'].append(copy.deepcopy(s)), 'twice'),
    (lambda s, d: d['samples'].append(copy.deepcopy(s) | {'sample_id': 'copy', 'group_ref': 'g_other', 'split': 'ood_test'}), 'another split'),
    (lambda s, d: s['label_provenance'].update(review_status='pending'), 'review_status'),
])
def test_check_catches_what_the_schema_cannot(made_up, damage, why):
    d = copy.deepcopy(made_up)
    damage(d['samples'][0], d)
    with pytest.raises(ContractError, match=why):
        T.check_dataset(d)


def test_similar_events_of_two_people_do_not_block_the_export():
    store = Store(':memory:')
    names = {T.split_of(f'p{i}'): f'p{i}' for i in range(60)}
    for name in names.values():
        engine, (a,) = real_user(store, name, events=1)
        T.review_appraisal(engine.store, name, a, True, NOW)
    doc, left = T.export_real(engine.store, names.values(), NOW + DAY)
    assert [s['split'] for s in doc['samples']] == ['train'] and left == {'reads the same as a sample in another split': 2}
    store.close()


def test_chat_format_is_what_the_pipeline_accepts(made_up):
    rows, skipped = T.chat(made_up)
    assert sum(map(len, rows.values())) + skipped == len(made_up['samples']) and not skipped
    by_id = {s['sample_id']: s for s in made_up['samples']}
    for row in rows['train'] + rows['ood_test']:
        system, question, answer = (m['content'] for m in row['messages'])
        s = by_id[row['id']]

        class Event:
            evidence = s['input']['evidence']
        retrieval = {'items': s['input']['retrieved_memories']}
        assert build_prompt(Event, retrieval, s['target']).startswith(question)        # same facts and memories as at run time
        merged = accept_model(json.loads(answer), s['target'], Event, retrieval)
        assert merged['what_is_happening']['text'] == s['target']['what_is_happening']['text']
        assert 'CURRENT DRAFT' not in question
        assert s['context_ref']['event_id'] not in json.dumps(s['input'])                # an earlier outcome is fair, this one is not


def test_commands_and_routes(tmp_path, monkeypatch):
    path = tmp_path / 'p.sqlite'
    store = Store(path)
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', json.dumps({
        t: {'user_id': 'u1', 'role': r, 'scopes': ['general'], 'sensitivities': ['general']} for t, r in (('own', 'owner'), ('see', 'reader'), ('w3', 'worklet3'))}))
    own = {'Authorization': 'Bearer own'}
    with TestClient(create_app(store)) as c:
        _, (a, b, _) = real_user(store)
        assert {x['event_id'] for x in c.get('/v2/appraisals/unreviewed', headers=own).json()['appraisals']} >= {a, b}
        for t in ('see', 'w3'):
            assert c.get('/v2/training-dataset', headers={'Authorization': f'Bearer {t}'}).status_code == 403
            assert c.post(f'/v2/events/{a}/appraisal-review', json={'approve': True}, headers={'Authorization': f'Bearer {t}'}).status_code == 403
        assert c.post(f'/v2/events/{a}/appraisal-review', json={'approve': True}, headers=own).status_code == 200
        assert c.post('/v2/events/none/appraisal-review', json={'approve': True}, headers=own).status_code == 404
        r = c.get('/v2/training-dataset', headers=own)
        assert r.status_code == 200 and len(T.check_dataset(r.json())['samples']) == 1
    store.close()

    def run(*args):
        r = CliRunner().invoke(app, ['w2', *map(str, args)])
        return r.exit_code, r.output
    fix, out = tmp_path / 'fix.json', tmp_path / 'out' / 'mine.json'
    fix.write_text('{"meaning_for_user": "He is relaxing at home."}')
    assert run('review-appraisal', 'u1', b, '--approve', '--edit', fix, '--db', path)[0] == 0
    code, text = run('export-training', 'u1', '--out', out, '--jsonl', '--db', path)
    assert code == 0 and json.loads(text)['samples'] == 2 and 'relaxing at home' in out.read_text(encoding='utf-8')
    assert sum(len(p.read_text(encoding='utf-8').splitlines()) for p in out.parent.glob('mine.*.jsonl')) == 2
    assert run('check-training', out)[0] == 0
    out.write_text(out.read_text(encoding='utf-8').replace('user_confirmed', 'synthetic'), encoding='utf-8')
    code, text = run('check-training', out)
    assert code == 1 and 'made-up label' in text
    assert run('make-training', '--users', 4, '--events', 2, '--out', tmp_path / 's.json')[0] == 0


DAY = 24 * HOUR
