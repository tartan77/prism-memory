"""End-to-end tests for ledger -> appraise -> predict -> w2_to_w3.claim.v1."""
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.eval.personas4 import generate_personas4, seed_personas4
from prism_memory.pipeline import (
    contract_relationship,
    map_action,
    memory_from_belief,
    run_claim_pipeline,
)
from prism_memory.schema.models import Observation
from prism_memory.storage.store import Store

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / 'contracts' / 'claim_v1.schema.json').read_text(encoding='utf-8'))

TOKENS = {
    'owner': {'user_id': 'u', 'role': 'owner', 'scopes': ['general', 'private'], 'sensitivities': ['general', 'private', 'sensitive']},
    'reader': {'user_id': 'u', 'role': 'reader', 'scopes': ['general'], 'sensitivities': ['general']},
    'sensor': {'user_id': 'u', 'role': 'perception', 'scopes': ['general'], 'sensitivities': ['general']},
    'other': {'user_id': 'v', 'role': 'reader', 'scopes': ['general'], 'sensitivities': ['general']},
    'other_owner': {'user_id': 'v', 'role': 'owner', 'scopes': ['general'], 'sensitivities': ['general']},
}

BASE = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
FRIEND_SNAPSHOT = {
    'activity': 'meeting',
    'relationship': 'friend',
    'counterpart': 'Sam',
    'urgency': 'low',
    'part_of_day': 'morning',
}
ID_RE = re.compile(r'^[A-Za-z0-9_.-]{1,128}$')


def _type_ok(value, kind):
    if kind == 'object':
        return isinstance(value, dict)
    if kind == 'array':
        return isinstance(value, list)
    if kind == 'string':
        return isinstance(value, str)
    if kind == 'integer':
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == 'number':
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == 'boolean':
        return isinstance(value, bool)
    if kind == 'null':
        return value is None
    return True


def _resolve(root, ref):
    assert ref.startswith('#/')
    target = root
    for part in ref[2:].split('/'):
        target = target[part]
    return target


def validate_schema(value, schema, root=None, path='$'):
    """Dependency-free validator for the draft-2020-12 subset used by claim_v1."""
    root = root or schema
    if '$ref' in schema:
        validate_schema(value, _resolve(root, schema['$ref']), root, path)
        return
    if 'type' in schema:
        kinds = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
        assert any(_type_ok(value, kind) for kind in kinds), f'{path}: expected {kinds}, got {type(value).__name__}'
    if 'const' in schema:
        assert value == schema['const'], f'{path}: expected const {schema["const"]!r}, got {value!r}'
    if 'enum' in schema:
        assert value in schema['enum'], f'{path}: {value!r} not in enum'
    if isinstance(value, str):
        if 'pattern' in schema:
            assert re.search(schema['pattern'], value), f'{path}: {value!r} fails pattern {schema["pattern"]}'
        if 'minLength' in schema:
            assert len(value) >= schema['minLength'], f'{path}: too short'
        if 'maxLength' in schema:
            assert len(value) <= schema['maxLength'], f'{path}: too long'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 'minimum' in schema:
            assert value >= schema['minimum'], f'{path}: {value} < {schema["minimum"]}'
        if 'maximum' in schema:
            assert value <= schema['maximum'], f'{path}: {value} > {schema["maximum"]}'
    if isinstance(value, list):
        if 'minItems' in schema:
            assert len(value) >= schema['minItems'], f'{path}: too few items'
        if 'maxItems' in schema:
            assert len(value) <= schema['maxItems'], f'{path}: too many items'
        if schema.get('uniqueItems'):
            keys = [json.dumps(item, sort_keys=True) for item in value]
            assert len(set(keys)) == len(keys), f'{path}: duplicate items'
        if 'items' in schema:
            for index, item in enumerate(value):
                validate_schema(item, schema['items'], root, f'{path}[{index}]')
    if isinstance(value, dict):
        for key in schema.get('required', []):
            assert key in value, f'{path}: missing required {key!r}'
        properties = schema.get('properties', {})
        for key, subschema in properties.items():
            if key in value:
                validate_schema(value[key], subschema, root, f'{path}.{key}')
        extra = set(value) - set(properties)
        additional = schema.get('additionalProperties', True)
        if additional is False:
            assert not extra, f'{path}: unexpected properties {sorted(extra)}'
        elif isinstance(additional, dict):
            for key in extra:
                validate_schema(value[key], additional, root, f'{path}.{key}')
        if 'propertyNames' in schema:
            for key in value:
                validate_schema(key, schema['propertyNames'], root, f'{path}.<key {key}>')
    for index, subschema in enumerate(schema.get('allOf', [])):
        validate_schema(value, subschema, root, f'{path}<allOf[{index}]>')
    if 'anyOf' in schema:
        matched = False
        for subschema in schema['anyOf']:
            try:
                validate_schema(value, subschema, root, path)
                matched = True
                break
            except AssertionError:
                continue
        assert matched, f'{path}: value matches none of anyOf'
    if 'not' in schema:
        try:
            validate_schema(value, schema['not'], root, path)
            forbidden = True
        except AssertionError:
            forbidden = False
        assert not forbidden, f'{path}: value matches forbidden "not" schema'
    if 'format' in schema and schema['format'] == 'date-time' and isinstance(value, str):
        assert 'T' in value and (value.endswith('Z') or '+' in value or value.count('-') > 2), f'{path}: not a date-time'
    if 'if' in schema:
        try:
            validate_schema(value, schema['if'], root, path)
            condition = True
        except AssertionError:
            condition = False
        if condition and 'then' in schema:
            validate_schema(value, schema['then'], root, f'{path}<then>')
        if not condition and 'else' in schema:
            validate_schema(value, schema['else'], root, f'{path}<else>')


def assert_claim_valid(data):
    validate_schema(data, SCHEMA)
    assert data['contract'] == 'w2_to_w3.claim.v1'
    assert data['contract_version'] == '1.3.0-lean'
    assert data['authorization'] == 'not_determined_by_memory'
    assert data['advisory']['authoritative'] is False
    assert set(data['flags']) <= {'missing', 'conflict'}
    assert data['appraisal_outcome'] in ('available', 'unavailable', 'uncertain')
    assert data['confidence']['calibration_status'] == 'uncalibrated'
    assert 0.0 <= data['confidence']['claim'] <= 1.0
    actions = data['predicted_user_actions']
    if data['appraisal_outcome'] == 'uncertain':
        # Missing or conflicting memory: abstain. Only a conflict may still advise asking for another time.
        assert data['prediction_status'] == 'abstained' and data['abstention_reason']
        assert actions == [] and data['prediction_confidence']['value'] is None
        assert data['advisory']['suggested_action'] == ('propose_time' if 'conflict' in data['flags'] else None)
    else:
        assert len(actions) == 4
        assert len({item['action'] for item in actions}) == 4
        assert all(0.0 <= item['p'] <= 1.0 for item in actions)
        assert abs(sum(item['p'] for item in actions) - 1.0) < 0.01
        assert [item['p'] for item in actions] == sorted((item['p'] for item in actions), reverse=True)
        assert data['prediction_confidence']['value'] == actions[0]['p']
        assert data['advisory']['suggested_action'] == actions[0]['action']
        assert data['prediction_status'] == 'predicted' and data['abstention_reason'] is None
    assert data['memory']['memory_ids'] == [item['memory_id'] for item in data['retrieved_memories']]
    assert set(data['memory']['memory_ids']) == {item['memory_id'] for item in data['retrieved_memories']}
    for index, item in enumerate(data['retrieved_memories'], start=1):
        assert item['rank'] == index
        assert 0.0 <= item['relevance_score'] <= 1.0
        assert item['record_type'] == 'behavior_pattern'
        pattern = item['behavior_pattern']
        assert pattern['approval_status'] == 'approved'
        assert pattern['epistemic_status'] == 'active'
    for item in data['memory']['episodes']:
        assert item['memory_id'] in data['memory']['memory_ids']
        assert item['similar_to']
        assert item['user_action'] in SCHEMA['$defs']['ActionEnum']['enum']
    for item in data['evidence']:
        assert isinstance(item['value'], (str, int, float, bool)) or item['value'] is None
    return data


def headers(token='owner', key='key', corr='corr-1'):
    return {'Authorization': 'Bearer ' + token, 'Idempotency-Key': key, 'X-Correlation-ID': corr}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', json.dumps(TOKENS))
    store = Store(':memory:')
    with TestClient(create_app(store)) as c:
        yield store, c
    store.close()


def statement(client, key, event_id, predicate, value, text, *, token='owner', scope='general',
              sensitivity='general', day=0, memory_type='behavioural'):
    r = client.post('/v1/ingest/message', headers=headers(token, key), json={
        'user_id': 'u',
        'event_id': event_id,
        'text': text,
        'occurred_at': (BASE + timedelta(days=day)).isoformat(),
        'consent': True,
        'consent_scope': scope,
        'sensitivity': sensitivity,
        'claims': [{'predicate': predicate, 'value': value, 'memory_type': memory_type, 'quote': text}],
    })
    assert r.status_code == 200, r.text
    return r


def claim(client, snapshot=None, *, token='owner', user_id='u', corr='corr-claim', headers_extra=None, **extra):
    body = {'user_id': user_id, 'snapshot': snapshot or FRIEND_SNAPSHOT, **extra}
    h = {'Authorization': 'Bearer ' + token, 'X-Correlation-ID': corr}
    if headers_extra:
        h.update(headers_extra)
    return client.post('/v1/claim', headers=h, json=body)


def test_claim_pipeline_end_to_end_with_citations_and_audit(client):
    store, c = client
    statement(c, 's1', 'say-1', 'call_action_friend', 'reply_now',
              'I always pick up calls from my friends.', day=0)
    statement(c, 's2', 'say-2', 'call_action_friend', 'reply_now',
              'I always pick up calls from my friends.', day=1)
    event = {
        'event_id': 'evt-1',
        'event_type': 'incoming_call',
        'channel': 'phone_call',
        'received_timestamp': '2026-12-01T09:00:00Z',
    }

    revision = store.revision('u')
    beliefs_before = store.scoped('beliefs', 'u', ['general', 'private'], ['general', 'private', 'sensitive'])
    r = claim(c, event=event, corr='corr-e2e')
    assert r.status_code == 200, r.text
    assert r.headers['X-Correlation-ID'] == 'corr-e2e'
    data = assert_claim_valid(r.json())
    assert data['subject_ref'] == 'u' and data['correlation_id'] == 'corr-e2e'
    assert data['data_origin'] == 'synthetic'
    assert data['claim_id'].startswith('claim_') and data['prediction_id'].startswith('pred_')
    assert data['appraisal_id'].startswith('appr_') and data['retrieval_id'].startswith('retr_')
    assert data['snapshot_ref']['handoff_id'].startswith('snap_')
    assert data['event'] == event
    assert data['sender'] == {
        'relationship': 'friend', 'relationship_source': 'unknown',
        'resolution_status': 'unknown', 'number_verification': 'unknown',
    }
    assert data['claim']['request_type'] == 'call_attempt'
    assert 'Incoming call' in data['claim']['what_is_happening']
    assert 'Appraisal outcome: available' in data['claim']['meaning_for_user']
    assert data['claim']['urgency'] == 'low'
    assert data['claim']['sensitivity_flags'] == {
        'assessment_status': 'not_checked', 'money': None, 'credential': None,
        'address': None, 'commitment_requested': None, 'scam_indicators': None,
    }
    assert data['user_state'] == {
        'availability': 'unknown', 'interruptibility': None, 'location_category': None,
        'screen_state': 'unknown', 'ringer_mode': 'unknown', 'foreground_app': None,
    }
    assert data['confidence']['claim'] > 0.5
    assert data['flags'] == [] and data['appraisal_outcome'] == 'available'
    assert data['advisory']['suggested_action'] == 'answer_call'
    assert data['predicted_user_actions'][0]['action'] == 'answer_call'

    # Citations resolve to the live approved+active belief, scoped evidence rows, and episodes.
    assert len(data['retrieved_memories']) == 1
    cited = data['retrieved_memories'][0]
    pattern = cited['behavior_pattern']
    assert pattern['predicate'] == 'call_action_friend' and pattern['value'] == 'reply_now'
    assert pattern['approval_status'] == 'approved' and pattern['epistemic_status'] == 'active'
    assert pattern['scope'] == 'general' and pattern['sensitivity'] == 'general'
    assert pattern['confidence'] > 0.5 and cited['relevance_score'] == pattern['confidence']
    assert pattern['context']['relationship'] == 'friend' and pattern['context']['event_type'] == 'incoming_call'
    assert pattern['action'] == 'answer_call' and pattern['support_count'] == len(pattern['evidence_ids']) >= 1
    assert pattern['window_start_unix_ms'] <= pattern['window_end_unix_ms']
    live = store.lookup('beliefs', cited['memory_id'], 'u', ['general', 'private'], ['general', 'private', 'sensitive'])
    assert live is not None and live['approval_status'] == 'approved' and live['epistemic_status'] == 'active'
    assert data['memory']['memory_ids'] == [cited['memory_id']]
    assert data['memory']['episodes']
    assert {ep['episode_id'] for ep in data['memory']['episodes']} == set(pattern['episode_ids'])
    for ep in data['memory']['episodes']:
        assert ep['user_action'] == 'answer_call' and ep['similar_to']
    top_evidence_ids = {item['evidence_id'] for item in data['evidence']}
    assert top_evidence_ids == set(pattern['evidence_ids'])
    for evidence_id in pattern['evidence_ids']:
        ev = store.lookup('evidence', evidence_id, 'u', ['general', 'private'], ['general', 'private', 'sensitive'])
        assert ev is not None and ev['episode_id'] in pattern['episode_ids']
        assert ev['predicate'] == 'call_action_friend' and ev['value'] == 'reply_now'
    for item in data['evidence']:
        assert item['value'] == 'reply_now' and item['signal_id'] == 'explicit_user'
        assert item['field_path'] == 'ledger.evidence.call_action_friend.value'
        assert item['timestamp'].endswith('Z') and 0.0 <= item['confidence'] <= 1.0

    # Read-only on the projection: no new beliefs, no revision bump; only an audit row is appended.
    assert store.revision('u') == revision
    assert store.scoped('beliefs', 'u', ['general', 'private'], ['general', 'private', 'sensitive']) == beliefs_before
    rows = store.db.execute("SELECT correlation,payload FROM audit WHERE user_id=? AND action='CLAIM'", ('u',)).fetchall()
    assert len(rows) == 1 and rows[0]['correlation'] == 'corr-e2e'
    audit = json.loads(rows[0]['payload'])
    assert audit['claim_id'] == data['claim_id'] and audit['prediction_id'] == data['prediction_id']
    assert audit['appraisal_id'] == data['appraisal_id']
    assert audit['appraisal_outcome'] == 'available' and audit['flags'] == []
    assert audit['memory_ids'] == data['memory']['memory_ids'] and audit['top_action'] == 'answer_call'


def test_claim_request_validation_and_auth(client):
    store, c = client
    # Caller-supplied memories are never accepted.
    body = {'user_id': 'u', 'snapshot': FRIEND_SNAPSHOT,
            'memories': [{'id': 'fake', 'tendency': 'reply_now', 'strength': 1.0, 'status': 'approved'}]}
    assert c.post('/v1/claim', headers=headers(), json=body).status_code == 422
    # Unknown fields in snapshot/event are rejected, not silently ignored.
    assert claim(c, dict(FRIEND_SNAPSHOT, urgency='extreme')).status_code == 422
    assert claim(c, dict(FRIEND_SNAPSHOT, tendency='reply_now')).status_code == 422
    assert claim(c, dict(FRIEND_SNAPSHOT, part_of_day='')).status_code == 422
    assert claim(c, event={'event_type': 'phone_ring'}).status_code == 422
    assert claim(c, event={'event_type': 'incoming_call', 'extra': 1}).status_code == 422
    assert claim(c, event={'event_id': 'bad id'}).status_code == 422
    assert claim(c, user_state={'interruptibility': 1.5}).status_code == 422
    assert claim(c, device_capabilities={'watch_haptic': 'maybe'}).status_code == 422
    assert claim(c, data_origin='moon').status_code == 422
    assert claim(c, action_horizon_ms=0).status_code == 422
    assert claim(c, handoff_id='bad handoff').status_code == 422
    assert claim(c, authorization='granted').status_code == 422
    assert claim(c, user_id='bad user').status_code == 422
    # A non-payload access token is never accepted.
    assert c.post('/v1/claim', json={'user_id': 'u', 'snapshot': FRIEND_SNAPSHOT}).status_code == 401
    assert claim(c, token='bad').status_code == 401
    # Correlation IDs are constrained to the contract Id pattern, header and body agree.
    r = claim(c, corr='bad correlation !!!')
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert ID_RE.fullmatch(data['correlation_id']) and r.headers['X-Correlation-ID'] == data['correlation_id']
    # No audit row was appended for rejected requests (only the successful claim above).
    count = store.db.execute("SELECT COUNT(*) FROM audit WHERE action='CLAIM'").fetchone()[0]
    assert count == 1


def test_claim_defaults_and_manual_query_mapping(client):
    _, c = client
    r = claim(c, corr='defaults-corr')
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert data['event']['event_type'] == 'manual_query'
    assert data['event']['event_id'].startswith('evt_')
    assert data['event']['received_timestamp'].endswith('Z')
    assert data['sender']['relationship'] == 'friend'
    assert data['claim']['what_is_happening'].startswith('Manual situation query during meeting')
    assert data['claim']['request_type'] == 'unknown'
    assert data['flags'] == ['missing'] and data['appraisal_outcome'] == 'uncertain'
    assert 'No applicable approved memory' in data['claim']['meaning_for_user']
    # No history means no prediction and no suggestion, not a confident default.
    assert data['prediction_status'] == 'abstained' and data['abstention_reason']
    assert data['advisory']['suggested_action'] is None and data['predicted_user_actions'] == []
    assert data['retrieved_memories'] == [] and data['evidence'] == []
    assert data['memory'] == {'style_profile_ref': None, 'style_memory_id': None, 'memory_ids': [], 'episodes': []}
    assert data['confidence']['claim'] == 0.4 and data['confidence']['sender_resolution'] is None
    assert data['prediction_confidence']['value'] is None
    assert data['prediction_confidence']['calibration_status'] == 'unavailable'


def test_claim_scope_and_sensitivity_enforced(client):
    store, c = client
    private_text = 'I decline colleague calls when I am in a meeting.'
    statement(c, 'p1', 'private-1', 'call_action_colleague', 'decline', private_text,
              scope='private', sensitivity='private')
    private_belief = next(b for b in store.scoped('beliefs', 'u', ['private'], ['private']))
    private_episodes = {ev['episode_id'] for ev in store.scoped('evidence', 'u', ['private'], ['private'])}

    snapshot = dict(FRIEND_SNAPSHOT, relationship='colleague', counterpart='Priya')
    event = {'event_type': 'incoming_call', 'event_id': 'evt-colleague'}

    owner = claim(c, snapshot, token='owner', event=event)
    assert owner.status_code == 200, owner.text
    owner_data = assert_claim_valid(owner.json())
    assert owner_data['appraisal_outcome'] == 'unavailable'
    assert 'unavailable' in owner_data['claim']['meaning_for_user']
    assert owner_data['advisory']['suggested_action'] == 'decline_call'
    assert [item['memory_id'] for item in owner_data['retrieved_memories']] == [private_belief['id']]
    assert owner_data['retrieved_memories'][0]['behavior_pattern']['scope'] == 'private'
    assert owner_data['retrieved_memories'][0]['behavior_pattern']['sensitivity'] == 'private'
    assert owner_data['evidence'] and all(item['value'] == 'decline' for item in owner_data['evidence'])

    reader = claim(c, snapshot, token='reader', event=event)
    assert reader.status_code == 200, reader.text
    reader_data = assert_claim_valid(reader.json())
    assert reader_data['flags'] == ['missing'] and reader_data['appraisal_outcome'] == 'uncertain'
    assert reader_data['retrieved_memories'] == [] and reader_data['evidence'] == []
    assert reader_data['memory']['memory_ids'] == [] and reader_data['memory']['episodes'] == []
    assert reader_data['advisory']['suggested_action'] is None
    assert private_belief['id'] not in reader.text and private_text not in reader.text
    assert not any(ep in reader.text for ep in private_episodes)

    assert claim(c, snapshot, token='other', user_id='u').status_code == 403
    assert claim(c, snapshot, token='other_owner', user_id='u').status_code == 403
    assert claim(c, snapshot, token='sensor', user_id='u').status_code == 403
    assert claim(c, snapshot, token='owner', user_id='v').status_code == 403
    assert claim(c, snapshot, token='reader', user_id='v').status_code == 403


def test_pending_perception_belief_never_enters_claim(client):
    store, c = client
    obs = Observation(
        event_id='percept-1', user_id='u', recording_id='percept-1',
        recording_start=BASE, media_start_s=0, duration_s=30,
        activity='meeting', place='office', quality=0.9, consent=True,
        claims=[{'predicate': 'call_action_friend', 'value': 'reply_now',
                 'memory_type': 'behavioural', 'source_class': 'user_action', 'quality': 0.9}],
    )
    assert store.ingest(obs, 'percept-key')
    pending = store.scoped('beliefs', 'u', ['general', 'private'], ['general', 'private', 'sensitive'])
    assert pending and all(b['approval_status'] == 'pending' for b in pending)

    r = claim(c, event={'event_type': 'incoming_call'})
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert data['flags'] == ['missing'] and data['appraisal_outcome'] == 'uncertain'
    assert data['retrieved_memories'] == [] and data['evidence'] == []
    assert data['advisory']['suggested_action'] is None
    assert not any(b['id'] in r.text for b in pending)


def test_rejected_belief_never_enters_claim(client):
    store, c = client
    statement(c, 'rj1', 'reject-1', 'call_action_friend', 'reply_now',
              'I always pick up calls from my friends.')
    belief = next(b for b in store.scoped('beliefs', 'u', ['general'], ['general']))
    store.approve('u', belief['id'], False)
    rejected = store.lookup('beliefs', belief['id'], 'u', ['general'], ['general'])
    assert rejected is not None and rejected['approval_status'] == 'rejected'

    r = claim(c, event={'event_type': 'incoming_call'})
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert data['flags'] == ['missing'] and data['retrieved_memories'] == []
    assert data['advisory']['suggested_action'] is None
    assert belief['id'] not in r.text


def test_conflicting_approved_memories_flag_conflict_and_propose_time(client):
    _, c = client
    statement(c, 'cf1', 'friend-yes', 'call_action_friend', 'reply_now',
              'I always pick up calls from my friends.', day=0)
    statement(c, 'cf2', 'friend-no', 'call_action_friend', 'decline',
              'I always decline calls from my friends.', day=1)
    r = claim(c, event={'event_type': 'incoming_call'})
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert data['appraisal_outcome'] == 'uncertain' and data['flags'] == ['conflict']
    assert 'Conflicting approved memories disagree' in data['claim']['meaning_for_user']
    assert 'conflicting approved memories' in data['confidence']['meaning']
    assert data['confidence']['claim'] == 0.5
    assert len(data['retrieved_memories']) == 2
    assert {item['behavior_pattern']['value'] for item in data['retrieved_memories']} == {'reply_now', 'decline'}
    assert {item['behavior_pattern']['action'] for item in data['retrieved_memories']} == {'answer_call', 'decline_call'}
    assert data['advisory']['suggested_action'] == 'propose_time'
    assert data['prediction_status'] == 'abstained' and data['predicted_user_actions'] == []


def test_urgent_situation_shifts_advisory_to_propose_time(client):
    _, c = client
    statement(c, 'u1', 'urgent-1', 'call_action_friend', 'decline',
              'I always decline calls from my friends.')
    snapshot = dict(FRIEND_SNAPSHOT, urgency='high')
    r = claim(c, snapshot, event={'event_type': 'incoming_call'})
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert data['claim']['urgency'] == 'high'
    assert data['appraisal_outcome'] == 'unavailable' and data['flags'] == []
    assert data['advisory']['suggested_action'] == 'propose_time'
    assert data['predicted_user_actions'][0]['action'] == 'propose_time'
    assert data['retrieved_memories'][0]['behavior_pattern']['value'] == 'decline'


def test_claim_event_user_state_and_message_action_mapping(client):
    _, c = client
    statement(c, 'map-1', 'map-key-1', 'call_action_delivery_person', 'wait', 'I always wait before replying to delivery people.')
    snapshot = dict(FRIEND_SNAPSHOT, activity='delivery', relationship='delivery_person', counterpart='')
    event = {
        'event_id': 'msg-1',
        'event_type': 'incoming_message',
        'channel': 'chat',
        'received_timestamp': '2026-12-01T10:00:00+05:30',
        'expires_at': '2026-12-01T11:00:00Z',
        'repeat_count': 2,
        'repeat_window_seconds': 60,
        'source_app': 'com.example.chat',
        'notification_category': 'message',
        'notification_priority': 'high',
    }
    state = {'availability': 'busy', 'interruptibility': 0.25, 'screen_state': 'on',
             'ringer_mode': 'vibrate', 'location_category': 'work'}
    caps = {'watch_haptic': True, 'smartthings': False, 'call_screening_role': 'not_granted'}
    r = claim(c, snapshot, event=event, user_state=state, device_capabilities=caps,
              data_origin='real', action_horizon_ms=600_000, handoff_id='handoff-1', corr='msg-corr')
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert data['sender']['relationship'] == 'service_contact'
    assert data['event']['event_id'] == 'msg-1'
    assert data['event']['event_type'] == 'incoming_message'
    assert data['event']['received_timestamp'] == '2026-12-01T04:30:00Z'
    assert data['event']['expires_at'] == '2026-12-01T11:00:00Z'
    assert data['event']['repeat_count'] == 2 and data['event']['repeat_window_seconds'] == 60
    assert data['event']['source_app'] == 'com.example.chat'
    assert data['event']['notification_category'] == 'message' and data['event']['notification_priority'] == 'high'
    assert data['user_state']['availability'] == 'busy' and data['user_state']['screen_state'] == 'on'
    assert data['user_state']['ringer_mode'] == 'vibrate' and data['user_state']['interruptibility'] == 0.25
    assert data['user_state']['location_category'] == 'work' and data['user_state']['foreground_app'] is None
    assert data['device_capabilities'] == caps
    assert data['data_origin'] == 'real' and data['action_horizon_ms'] == 600_000
    assert data['snapshot_ref']['handoff_id'] == 'handoff-1'
    assert data['claim']['what_is_happening'] == 'Incoming message; sender relationship: service_contact.'
    assert data['claim']['request_type'] == 'unknown'
    assert {item['action'] for item in data['predicted_user_actions']} == {
        'reply_message', 'defer_message', 'ignore_message', 'propose_time',
    }
    assert data['advisory']['suggested_action'] == 'defer_message'
    assert data['authorization'] == 'not_determined_by_memory'


def test_notification_action_family_mapping(client):
    _, c = client
    statement(c, 'map-2', 'map-key-2', 'call_action_friend', 'wait', 'I always wait before opening things from friends.')
    r = claim(c, event={'event_type': 'notification_arrival', 'event_id': 'notif-1'})
    assert r.status_code == 200, r.text
    data = assert_claim_valid(r.json())
    assert data['claim']['what_is_happening'].startswith('Notification arrival;')
    assert data['claim']['request_type'] == 'unknown'
    assert {item['action'] for item in data['predicted_user_actions']} == {
        'open_notification', 'defer_notification', 'dismiss_notification', 'propose_time',
    }


def test_relationship_and_action_mapping_helpers():
    assert contract_relationship('delivery_person') == 'service_contact'
    assert contract_relationship('service') == 'service_contact'
    assert contract_relationship('boss') == 'manager'
    assert contract_relationship('co-worker') == 'colleague'
    assert contract_relationship('friend') == 'friend'
    assert contract_relationship('unknown') == 'unknown'
    assert contract_relationship('') == 'unknown'
    assert contract_relationship('stranger-ish') == 'other'
    assert map_action('reply_now', 'incoming_call') == 'answer_call'
    assert map_action('wait', 'incoming_message') == 'defer_message'
    assert map_action('decline', 'notification_arrival') == 'dismiss_notification'
    assert map_action('propose_time', 'manual_query') == 'propose_time'
    assert map_action('decline', 'manual_query') == 'decline_call'
    with pytest.raises(ValueError):
        map_action('explode', 'incoming_call')


def test_memory_from_belief_filters_and_context_scope():
    base = {
        'id': 'm1', 'predicate': 'call_action_friend', 'value': 'reply_now',
        'memory_type': 'behavioural', 'confidence': 0.8,
        'approval_status': 'approved', 'epistemic_status': 'active', 'asserted_polarity': 1,
        'context_scope': {}, 'statement': 'call_action_friend: reply_now',
    }
    mapped = memory_from_belief(base, FRIEND_SNAPSHOT)
    assert mapped == {
        'id': 'm1', 'text': 'call_action_friend: reply_now', 'relationship': 'friend',
        'context': None, 'urgency': None, 'tendency': 'reply_now', 'strength': 0.8, 'status': 'approved',
    }
    assert memory_from_belief(dict(base, asserted_polarity=-1), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, approval_status='pending'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, approval_status='rejected'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, epistemic_status='candidate'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, epistemic_status='superseded'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, epistemic_status='retracted'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, memory_type='preference'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, memory_type='world_belief'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, value='maybe'), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, confidence=float('nan')), FRIEND_SNAPSHOT) is None
    assert memory_from_belief(dict(base, confidence=5.0), FRIEND_SNAPSHOT)['strength'] == 1.0

    scoped = dict(base, predicate='answer_when_busy', value='decline',
                  context_scope={'activity': 'meeting', 'relationship': 'friend'})
    mapped_scoped = memory_from_belief(scoped, FRIEND_SNAPSHOT)
    assert mapped_scoped is not None
    assert mapped_scoped['relationship'] == 'friend' and mapped_scoped['context'] == 'meeting'
    assert memory_from_belief(scoped, dict(FRIEND_SNAPSHOT, activity='driving')) is None
    assert memory_from_belief(scoped, dict(FRIEND_SNAPSHOT, relationship='colleague')) is None


def test_run_claim_pipeline_library_api_without_audit():
    store = Store(':memory:')
    try:
        store.ingest(Observation(
            event_id='lib-1', user_id='u', recording_id='lib-1', recording_start=BASE,
            media_start_s=0, duration_s=30, activity='meeting', place='office', quality=1.0,
            consent=True, channel='authenticated_user', text='I always wait before replying to friends.',
            claims=[{'predicate': 'call_action_friend', 'value': 'wait', 'memory_type': 'behavioural',
                     'source_class': 'explicit_user', 'quality': 1.0,
                     'quote': 'I always wait before replying to friends.'}],
        ), 'lib-key')
        result = run_claim_pipeline(store, 'u', ['general'], ['general'], FRIEND_SNAPSHOT,
                                    event={'event_type': 'incoming_call'}, log=False)
        assert_claim_valid(result)
        assert result['correlation_id'] == 'local'
        assert result['appraisal_outcome'] == 'unavailable'
        assert result['advisory']['suggested_action'] == 'defer_call'
        assert result['predicted_user_actions'][0]['action'] == 'defer_call'
        assert result['event']['event_type'] == 'incoming_call'
        assert result['retrieved_memories'][0]['behavior_pattern']['value'] == 'wait'
        assert store.db.execute("SELECT COUNT(*) FROM audit WHERE action='CLAIM'").fetchone()[0] == 0
        with pytest.raises(ValueError):
            run_claim_pipeline(store, 'bad user', ['general'], ['general'], FRIEND_SNAPSHOT, log=False)
        with pytest.raises(ValueError):
            run_claim_pipeline(store, 'u', ['general'], ['general'], FRIEND_SNAPSHOT, data_origin='moon', log=False)
        with pytest.raises(ValueError):
            run_claim_pipeline(store, 'u', ['general'], ['general'], FRIEND_SNAPSHOT, action_horizon_ms=0, log=False)
    finally:
        store.close()


def test_claim_on_seeded_personas4_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', json.dumps({
        'p4': {'user_id': 'aarav', 'role': 'owner', 'scopes': ['general'], 'sensitivities': ['general']},
    }))
    store = Store(tmp_path / 'personas4.sqlite')
    try:
        seed_personas4(store, generate_personas4(events_per_persona=60))
        with TestClient(create_app(store)) as c:
            snapshot = {'activity': 'meeting', 'relationship': 'colleague', 'counterpart': 'Priya',
                        'urgency': 'low', 'part_of_day': 'morning'}
            r = c.post('/v1/claim', headers={'Authorization': 'Bearer p4', 'X-Correlation-ID': 'p4-claim'},
                       json={'user_id': 'aarav', 'snapshot': snapshot,
                             'event': {'event_type': 'incoming_call', 'event_id': 'p4-evt'}})
            assert r.status_code == 200, r.text
            data = assert_claim_valid(r.json())
            assert data['subject_ref'] == 'aarav' and data['sender']['relationship'] == 'colleague'
            assert data['claim']['request_type'] == 'call_attempt'
            assert data['retrieved_memories'], 'expected approved call_action_colleague beliefs'
            assert {item['behavior_pattern']['predicate'] for item in data['retrieved_memories']} == {'call_action_colleague'}
            for item in data['retrieved_memories']:
                pattern = item['behavior_pattern']
                assert pattern['scope'] == 'general' and pattern['sensitivity'] == 'general'
                assert pattern['approval_status'] == 'approved' and pattern['epistemic_status'] == 'active'
                assert pattern['episode_ids'] and pattern['evidence_ids']
                for evidence_id in pattern['evidence_ids']:
                    ev = store.lookup('evidence', evidence_id, 'aarav', ['general'], ['general'])
                    assert ev is not None and ev['episode_id'] in pattern['episode_ids']
                live = store.lookup('beliefs', item['memory_id'], 'aarav', ['general'], ['general'])
                assert live is not None and live['approval_status'] == 'approved' and live['epistemic_status'] == 'active'
            assert data['memory']['memory_ids'] == [item['memory_id'] for item in data['retrieved_memories']]
            for evidence_item in data['evidence']:
                ev = store.lookup('evidence', evidence_item['evidence_id'], 'aarav', ['general'], ['general'])
                assert ev is not None and ev['predicate'] == 'call_action_colleague'
            for episode in data['memory']['episodes']:
                ep = store.lookup('episodes', episode['episode_id'], 'aarav', ['general'], ['general'])
                assert ep is not None
    finally:
        store.close()


def test_openapi_contract_tracks_claim_endpoint():
    store = Store(':memory:')
    try:
        generated = create_app(store).openapi()
    finally:
        store.close()
    committed = json.loads((ROOT / 'contracts' / 'openapi.json').read_text(encoding='utf-8'))
    assert '/v1/claim' in committed['paths'] and '/v1/claim' in generated['paths']
    assert 'post' in committed['paths']['/v1/claim']
    assert committed == generated
