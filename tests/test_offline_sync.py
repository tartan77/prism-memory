"""Offline capture queue and authenticated online batch-sync tests."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.schema.models import Claim, Message, Observation
from prism_memory.storage.store import Store
from prism_memory.sync.capture_ui import capture_action_observation, capture_message, serve_capture_ui
from prism_memory.sync.client import SyncClient, SyncPushError
from prism_memory.sync.protocol import validate_payload
from prism_memory.sync.queue import OfflineQueue

TOKENS = {
    'owner': {
        'user_id': 'u',
        'role': 'owner',
        'scopes': ['general', 'private'],
        'sensitivities': ['general', 'private', 'sensitive'],
    },
    'limited': {
        'user_id': 'u',
        'role': 'owner',
        'scopes': ['general'],
        'sensitivities': ['general'],
    },
    'reader': {
        'user_id': 'u',
        'role': 'reader',
        'scopes': ['general'],
        'sensitivities': ['general'],
    },
    'sensor': {
        'user_id': 'u',
        'role': 'perception',
        'scopes': ['general'],
        'sensitivities': ['general'],
    },
    'other-owner': {
        'user_id': 'v',
        'role': 'owner',
        'scopes': ['general'],
        'sensitivities': ['general'],
    },
}


def headers(token: str, key: str) -> dict[str, str]:
    return {'Authorization': 'Bearer ' + token, 'Idempotency-Key': key}


def message_payload(
    event_id: str = 'm1',
    value: str = 'tea',
    occurred_at: str = '2026-12-01T09:00:00Z',
    *,
    scope: str = 'general',
    sensitivity: str = 'general',
    user_id: str = 'u',
    consent: bool = True,
) -> dict:
    text = f'I choose {value}'
    return {
        'event_id': event_id,
        'user_id': user_id,
        'text': text,
        'occurred_at': occurred_at,
        'consent': consent,
        'consent_scope': scope,
        'sensitivity': sensitivity,
        'claims': [
            {
                'predicate': 'test_preference',
                'value': value,
                'memory_type': 'semantic',
                'quote': text,
            }
        ],
    }


def observation_payload(event_id: str = 'obs-1') -> dict:
    return {
        'event_id': event_id,
        'user_id': 'u',
        'recording_id': 'rec-1',
        'media_start_s': 0,
        'duration_s': 30,
        'recording_start': '2026-12-04T09:00:00Z',
        'activity': 'meeting',
        'place': 'office',
        'claims': [
            {
                'predicate': 'call_action_friend',
                'value': 'decline',
                'memory_type': 'behavioural',
                'source_class': 'user_action',
                'quality': 0.9,
            }
        ],
        'consent': True,
        'consent_scope': 'general',
        'sensitivity': 'general',
        'channel': 'perception',
    }


def belief_id_for_message(payload: dict) -> str:
    """Compute the deterministic belief ID produced by ingesting this message."""
    s = Store(':memory:')
    try:
        m = Message.model_validate(payload)
        claims = [c.model_copy(update={'source_class': 'explicit_user', 'quality': 1}) for c in m.claims]
        obs = Observation(
            event_id=m.event_id,
            user_id=m.user_id,
            recording_id=m.event_id,
            media_start_s=0,
            duration_s=30,
            recording_start=m.occurred_at,
            claims=claims,
            quality=1,
            text=m.text,
            channel='authenticated_user',
            consent=m.consent,
            consent_scope=m.consent_scope,
            sensitivity=m.sensitivity,
        )
        s.ingest(obs, 'seed')
        return s.scoped('beliefs', m.user_id, [m.consent_scope], [m.sensitivity])[0]['id']
    finally:
        s.close()


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv('PRISM_CLIENT_TOKENS', json.dumps(TOKENS))
    monkeypatch.delenv('LLM_MODEL', raising=False)
    store = Store(tmp_path / 'server.sqlite')
    with TestClient(create_app(store)) as client:
        yield store, client, tmp_path
    store.close()


def test_offline_queue_is_durable_ordered_and_clears_synced_payload(tmp_path):
    path = tmp_path / 'offline_queue.sqlite'
    q = OfflineQueue(path)
    late = q.enqueue('message', message_payload('late', 'late_value', '2026-12-01T10:00:00Z'))
    early = q.enqueue('message', message_payload('early', 'early_value', '2026-12-01T09:00:00Z'))
    # Same client_event_id + payload is idempotent; different payload is rejected.
    assert q.enqueue(
        'message',
        message_payload('late', 'late_value', '2026-12-01T10:00:00Z'),
        client_event_id=late['client_event_id'],
    )['client_event_id'] == late['client_event_id']
    with pytest.raises(ValueError):
        q.enqueue(
            'message',
            message_payload('late', 'changed_value', '2026-12-01T10:00:00Z'),
            client_event_id=late['client_event_id'],
        )
    assert q.counts()['pending'] == 2
    q.close()

    # Reopen from disk: queue survives process restart and is chronological.
    q = OfflineQueue(path)
    try:
        pending = q.pending()
        assert [p['payload']['event_id'] for p in pending] == ['early', 'late']
        key, batch = q.build_batch(device_id='phone')
        assert key and key == q.build_batch(device_id='phone')[0]
        assert [e['payload']['event_id'] for e in batch['events']] == ['early', 'late']

        # Partial response: applied event becomes synced, payload cleared; missing stays pending.
        summary = q.apply_response(
            {'events': [{'client_event_id': pending[0]['client_event_id'], 'status': 'applied'}]}
        )
        assert summary['applied'] == 1 and summary['missing'] == 1
        rows = {r['client_event_id']: r for r in q.list_events(include_payload=True)}
        assert rows[pending[0]['client_event_id']]['status'] == 'synced'
        assert rows[pending[0]['client_event_id']]['payload'] == {}
        assert rows[pending[1]['client_event_id']]['status'] == 'pending'
        assert rows[pending[1]['client_event_id']]['payload']['event_id'] == 'late'
    finally:
        q.close()


def test_sync_batch_auth_idempotency_and_queue_clear(api):
    store, client, tmp_path = api
    q = OfflineQueue(tmp_path / 'q.sqlite')
    try:
        q.enqueue('message', message_payload('m1', 'tea', '2026-12-01T09:00:00Z'))
        key, batch = q.build_batch(device_id='phone')

        # Unauthenticated and non-owner/wrong-user roles are denied before any state change.
        assert client.post('/v1/sync/batch', headers={'Idempotency-Key': 'k'}, json=batch).status_code == 401
        for token in ('reader', 'sensor', 'other-owner'):
            r = client.post('/v1/sync/batch', headers=headers(token, 'k'), json=batch)
            assert r.status_code in (401, 403), (token, r.status_code, r.text)
        assert store.get_events('u') == []

        # Scope preflight rejects the whole batch before applying earlier valid events.
        bad_batch = {
            'device_id': 'phone',
            'events': [
                {
                    'client_event_id': 'valid-general',
                    'kind': 'message',
                    'occurred_at': '2026-12-01T08:00:00.000000+00:00',
                    'client_seq': 1,
                    'payload': validate_payload('message', message_payload('g1', 'x', '2026-12-01T08:00:00Z')).model_dump(mode='json'),
                },
                {
                    'client_event_id': 'private-scope',
                    'kind': 'message',
                    'occurred_at': '2026-12-01T08:05:00.000000+00:00',
                    'client_seq': 2,
                    'payload': validate_payload(
                        'message',
                        message_payload('p1', 'x', '2026-12-01T08:05:00Z', scope='private', sensitivity='private'),
                    ).model_dump(mode='json'),
                },
            ],
        }
        r = client.post('/v1/sync/batch', headers=headers('limited', 'limited-batch'), json=bad_batch)
        assert r.status_code == 403 and store.get_events('u') == []

        # Offline queue pushes successfully; synced local payload is cleared.
        result = SyncClient(q, 'http://testserver', 'owner', device_id='phone', http=client).push_all()
        assert result['batches'] == 1 and result['status'] == 'ok'
        assert result['server']['applied'] == 1
        assert q.counts()['pending'] == 0 and q.counts()['synced'] == 1
        assert q.list_events(include_payload=True)[0]['payload'] == {}
        assert len(store.get_events('u')) == 1

        # Same batch key + same body replays cached response without duplicate effects.
        replay = client.post('/v1/sync/batch', headers=headers('owner', key), json=batch)
        assert replay.status_code == 200
        assert replay.json()['replayed'] is True and replay.json()['applied'] == 1
        assert replay.json()['authorization'] == 'not_determined_by_memory'
        assert len(store.get_events('u')) == 1

        # Same event in a new batch gets per-event duplicate handling.
        duplicate = client.post('/v1/sync/batch', headers=headers('owner', 'new-batch-key'), json=batch)
        assert duplicate.status_code == 200
        assert duplicate.json()['duplicates'] == 1 and duplicate.json()['applied'] == 0
        assert len(store.get_events('u')) == 1

        # Same idempotency key with different body is a conflict.
        changed = json.loads(json.dumps(batch))
        changed['events'][0]['client_event_id'] = 'different-client-event'
        conflict = client.post('/v1/sync/batch', headers=headers('owner', key), json=changed)
        assert conflict.status_code == 409
    finally:
        q.close()


def test_sync_replays_chronologically_even_when_batch_arrives_out_of_order(api):
    store, client, tmp_path = api
    payload = message_payload('chrono-src', 'old_value', '2026-12-01T09:00:00Z')
    bid = belief_id_for_message(payload)
    feedback = {
        'user_id': 'u',
        'memory_id': bid,
        'action': 'reject',
        'event_id': 'chrono-feedback',
        'occurred_at': '2026-12-01T09:30:00Z',
    }
    batch = {
        'device_id': 'phone',
        'events': [
            {
                'client_event_id': 'late-feedback',
                'kind': 'feedback',
                'occurred_at': '2026-12-01T09:30:00.000000+00:00',
                'client_seq': 2,
                'payload': validate_payload('feedback', feedback).model_dump(mode='json'),
            },
            {
                'client_event_id': 'early-message',
                'kind': 'message',
                'occurred_at': '2026-12-01T09:00:00.000000+00:00',
                'client_seq': 1,
                'payload': validate_payload('message', payload).model_dump(mode='json'),
            },
        ],
    }
    r = client.post('/v1/sync/batch', headers=headers('owner', 'chrono-batch'), json=batch)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['status'] == 'ok' and data['applied'] == 2 and data['conflicts'] == 0
    assert [e['client_event_id'] for e in data['events']] == ['early-message', 'late-feedback']
    assert data['events'][0]['status'] == 'applied'
    assert data['events'][1]['status'] == 'applied'
    belief = store.lookup('beliefs', bid, 'u', ['general'], ['general'])
    assert belief is not None and belief['approval_status'] == 'rejected'


def test_sync_conflicts_stay_durable_for_review(api):
    store, client, tmp_path = api
    q = OfflineQueue(tmp_path / 'q.sqlite')
    try:
        q.enqueue('message', message_payload('partial-ok', 'x', '2026-12-03T08:00:00Z'))
        q.enqueue(
            'approval',
            {'user_id': 'u', 'memory_id': 'missing-belief-id', 'approve': True},
            occurred_at='2026-12-03T09:00:00Z',
            client_event_id='conflict-approval',
        )
        result = SyncClient(q, 'http://testserver', 'owner', device_id='phone', http=client).push_all()
        assert result['status'] == 'partial'
        assert result['server']['applied'] == 1 and result['server']['conflicts'] == 1
        counts = q.counts()
        assert counts['pending'] == 0 and counts['synced'] == 1 and counts['conflict'] == 1
        conflicts = q.conflicts()
        assert len(conflicts) == 1
        assert conflicts[0]['client_event_id'] == 'conflict-approval'
        assert conflicts[0]['payload']['memory_id'] == 'missing-belief-id'
        assert conflicts[0]['result']['detail'].startswith('Memory not found')
        # Synced event payload was cleared; conflict payload is retained for review.
        rows = q.list_events(include_payload=True)
        synced = next(r for r in rows if r['status'] == 'synced')
        assert synced['kind'] == 'message' and synced['payload'] == {}
        assert rows[1]['client_event_id'] == 'conflict-approval'
        assert rows[1]['payload']['memory_id'] == 'missing-belief-id'
        assert q.reopen_conflicts() == 1 and q.counts()['pending'] == 1
    finally:
        q.close()


def test_conflict_can_be_reopened_and_retried_after_target_exists(api):
    store, client, tmp_path = api
    q = OfflineQueue(tmp_path / 'q.sqlite')
    try:
        payload = message_payload('late-target', 'late_value', '2026-12-05T09:00:00Z')
        bid = belief_id_for_message(payload)
        q.enqueue(
            'approval',
            {'user_id': 'u', 'memory_id': bid, 'approve': False},
            occurred_at='2026-12-05T08:00:00Z',
            client_event_id='approve-late-target',
        )
        sync = SyncClient(q, 'http://testserver', 'owner', device_id='phone', http=client)
        first = sync.push_all()
        assert first['status'] == 'conflict'
        assert q.counts()['conflict'] == 1 and q.counts()['pending'] == 0

        # Target belief arrives online; reopened conflict retries the same event/batch key.
        r = client.post(
            '/v1/ingest/message',
            headers=headers('owner', 'target-ingest'),
            json=payload,
        )
        assert r.status_code == 200, r.text
        assert q.reopen_conflicts() == 1
        second = sync.push_all()
        assert second['status'] == 'ok' and second['server']['applied'] == 1
        assert q.counts()['conflict'] == 0 and q.counts()['synced'] == 1
        belief = store.lookup('beliefs', bid, 'u', ['general'], ['general'])
        assert belief is not None and belief['approval_status'] == 'rejected'
    finally:
        q.close()


def test_sync_erasure_tombstone_blocks_replay(api):
    store, client, tmp_path = api
    q = OfflineQueue(tmp_path / 'q.sqlite')
    try:
        message = message_payload('erase-src', 'secret_val', '2026-12-02T09:00:00Z')
        q.enqueue('message', message, client_event_id='source-client-event')
        source_batch_key, source_batch = q.build_batch(device_id='phone')
        sync = SyncClient(q, 'http://testserver', 'owner', device_id='phone', http=client)
        assert sync.push_all()['status'] == 'ok'
        bid = store.scoped('beliefs', 'u', ['general'], ['general'])[0]['id']

        q.enqueue(
            'erase',
            {'user_id': 'u', 'memory_id': bid},
            occurred_at='2026-12-02T10:00:00Z',
            client_event_id='erase-one',
        )
        assert sync.push_all()['status'] == 'ok'
        assert store.lookup('beliefs', bid, 'u', ['general'], ['general']) is None
        assert store.tombstoned('u', bid)
        assert store.get_events('u') == []
        assert 'secret_val' not in str([tuple(r) for r in store.db.execute('SELECT * FROM sync_batches')])
        assert 'secret_val' not in str([tuple(r) for r in store.db.execute('SELECT * FROM sync_events')])

        # Repeating erasure with a fresh offline event is idempotently acknowledged.
        q.enqueue(
            'erase',
            {'user_id': 'u', 'memory_id': bid},
            occurred_at='2026-12-02T11:00:00Z',
            client_event_id='erase-two',
        )
        repeat = sync.push_all()
        assert repeat['server']['duplicates'] == 1 and repeat['server']['conflicts'] == 0

        # Replaying the erased source event through sync is blocked before any write.
        q.enqueue(
            'message',
            message,
            client_event_id='replay-erased-source',
        )
        with pytest.raises(SyncPushError) as exc:
            sync.push_all()
        assert exc.value.status_code == 403
        assert store.get_events('u') == []
        assert q.counts()['pending'] == 1
        assert q.pending()[0]['client_event_id'] == 'replay-erased-source'

        # Replaying the original batch after erasure cannot resurrect cached success.
        old = client.post(
            '/v1/sync/batch',
            headers=headers('owner', source_batch_key),
            json=source_batch,
        )
        assert old.status_code == 403
        assert store.get_events('u') == []

        # A fresh approval for the erased belief is a retained conflict, not an approval.
        q.enqueue(
            'approval',
            {'user_id': 'u', 'memory_id': bid, 'approve': True},
            occurred_at='2026-12-02T12:00:00Z',
            client_event_id='approval-after-erase',
        )
        # Remove the blocked pending source event only by proving it stays pending; sync of the
        # approval alone is tested with a direct batch request.
        approval_only = {
            'device_id': 'phone',
            'events': [
                {
                    'client_event_id': 'approval-after-erase-direct',
                    'kind': 'approval',
                    'occurred_at': '2026-12-02T12:00:00.000000+00:00',
                    'client_seq': 1,
                    'payload': {'user_id': 'u', 'memory_id': bid, 'approve': True},
                }
            ],
        }
        r = client.post('/v1/sync/batch', headers=headers('owner', 'approval-after-erase'), json=approval_only)
        assert r.status_code == 200 and r.json()['conflicts'] == 1
        assert r.json()['events'][0]['status'] == 'conflict'
    finally:
        q.close()


def test_sync_supports_observation_policy_and_rejects_consent_false(api):
    store, client, tmp_path = api
    q = OfflineQueue(tmp_path / 'q.sqlite')
    try:
        q.enqueue('observation', observation_payload(), occurred_at='2026-12-04T09:00:00Z')
        q.enqueue(
            'policy',
            {'user_id': 'u', 'policy_id': 'p1', 'scope': 'general', 'text': 'Do not call after 22:00.'},
            occurred_at='2026-12-04T09:05:00Z',
        )
        result = SyncClient(q, 'http://testserver', 'owner', device_id='phone', http=client).push_all()
        assert result['status'] == 'ok' and result['server']['applied'] == 2
        assert len(store.get_events('u')) == 1
        policies = client.get('/v1/policies', headers={'Authorization': 'Bearer owner'}).json()['policies']
        assert any(p['id'] == 'p1' and '22:00' in p['text'] for p in policies)

        no_consent = {
            'device_id': 'phone',
            'events': [
                {
                    'client_event_id': 'no-consent',
                    'kind': 'message',
                    'occurred_at': '2026-12-04T10:00:00.000000+00:00',
                    'client_seq': 9,
                    'payload': validate_payload(
                        'message',
                        message_payload('no-consent-src', 'y', '2026-12-04T10:00:00Z', consent=False),
                    ).model_dump(mode='json'),
                }
            ],
        }
        r = client.post('/v1/sync/batch', headers=headers('owner', 'no-consent-batch'), json=no_consent)
        assert r.status_code == 403
        assert len(store.get_events('u')) == 1

        # Observation payloads cannot smuggle policy claims or unquoted explicit statements.
        policy_claim_obs = observation_payload('policy-claim-obs')
        policy_claim_obs['channel'] = 'authenticated_user'
        policy_claim_obs['text'] = 'The rule is x'
        policy_claim_obs['claims'] = [
            {'predicate': 'rule', 'value': 'x', 'memory_type': 'policy', 'source_class': 'explicit_user', 'quote': 'x', 'quality': 1}
        ]
        policy_batch = {
            'device_id': 'phone',
            'events': [
                {
                    'client_event_id': 'policy-claim-sync',
                    'kind': 'observation',
                    'occurred_at': '2026-12-04T09:00:00.000000+00:00',
                    'client_seq': 10,
                    'payload': validate_payload('observation', policy_claim_obs).model_dump(mode='json'),
                }
            ],
        }
        r = client.post('/v1/sync/batch', headers=headers('owner', 'policy-claim-batch'), json=policy_batch)
        assert r.status_code == 403
        assert len(store.get_events('u')) == 1

        unquoted_obs = observation_payload('unquoted-obs')
        unquoted_obs['channel'] = 'authenticated_user'
        unquoted_obs['text'] = 'Plain text without the quote'
        unquoted_obs['claims'] = [
            {'predicate': 'test_preference', 'value': 'tea', 'memory_type': 'semantic', 'source_class': 'explicit_user', 'quality': 1}
        ]
        unquoted_batch = {
            'device_id': 'phone',
            'events': [
                {
                    'client_event_id': 'unquoted-sync',
                    'kind': 'observation',
                    'occurred_at': '2026-12-04T09:00:00.000000+00:00',
                    'client_seq': 11,
                    'payload': validate_payload('observation', unquoted_obs).model_dump(mode='json'),
                }
            ],
        }
        r = client.post('/v1/sync/batch', headers=headers('owner', 'unquoted-batch'), json=unquoted_batch)
        assert r.status_code == 422
        assert len(store.get_events('u')) == 1
    finally:
        q.close()


def test_offline_capture_ui_helpers_and_http(tmp_path):
    import json
    import threading
    import urllib.request

    q = OfflineQueue(tmp_path / 'ui.sqlite')
    server = None
    try:
        msg = capture_message(q, user_id='u', text='Call mom on Sunday', occurred_at='2026-12-25T09:00:00Z')
        assert msg['kind'] == 'message' and msg['status'] == 'pending'
        obs = capture_action_observation(
            q, user_id='u', relationship='friend', action='reply_now',
            busy_state='free', place='home', occurred_at='2026-12-25T09:05:00Z',
        )
        assert obs['kind'] == 'observation' and obs['status'] == 'pending'
        assert q.counts()['pending'] == 2

        server = serve_capture_ui(q, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_address[1]}'
        page = urllib.request.urlopen(base + '/').read().decode('utf-8')
        assert 'PRISM offline capture' in page and 'Queue action observation offline' in page
        status = json.loads(urllib.request.urlopen(base + '/api/status').read().decode('utf-8'))
        assert status['counts']['pending'] == 2
        assert all('payload' in row for row in status['pending'])
        req = urllib.request.Request(
            base + '/api/capture/message',
            data=json.dumps({'user_id': 'u', 'text': 'UI captured offline'}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        created = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
        assert created['queued']['kind'] == 'message'
        assert created['counts']['pending'] == 3
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        q.close()
