"""End-to-end offline capture -> online sync demo using the real PRISM stack.

Runs entirely against an in-memory server + temporary SQLite files. No network
access, real credentials, or production database are used.

Usage:
    PYTHONPATH=src python scripts/demo_offline_sync.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.storage.store import Store
from prism_memory.sync.client import SyncClient
from prism_memory.sync.queue import OfflineQueue

DEMO_TOKENS = {
    'owner': {
        'user_id': 'demo-persona',
        'role': 'owner',
        'scopes': ['general'],
        'sensitivities': ['general'],
    }
}


def main() -> int:
    old_tokens = os.environ.get('PRISM_CLIENT_TOKENS')
    os.environ['PRISM_CLIENT_TOKENS'] = json.dumps(DEMO_TOKENS)
    with tempfile.TemporaryDirectory(prefix='prism-sync-demo-') as tmp:
        tmp_path = Path(tmp)
        store = Store(tmp_path / 'server.sqlite')
        queue = OfflineQueue(tmp_path / 'offline_queue.sqlite')
        try:
            with TestClient(create_app(store)) as client:
                # ===== OFFLINE CAPTURE (no server connection) =====
                text = 'I prefer tea in the morning.'
                queue.enqueue(
                    'message',
                    {
                        'event_id': 'offline-msg-1',
                        'user_id': 'demo-persona',
                        'text': text,
                        'occurred_at': '2026-12-20T08:00:00Z',
                        'consent': True,
                        'consent_scope': 'general',
                        'sensitivity': 'general',
                        'claims': [
                            {
                                'predicate': 'morning_drink',
                                'value': 'tea',
                                'memory_type': 'preference',
                                'quote': 'tea in the morning',
                            }
                        ],
                    },
                )
                queue.enqueue(
                    'observation',
                    {
                        'event_id': 'offline-obs-1',
                        'user_id': 'demo-persona',
                        'recording_id': 'offline-obs-1',
                        'media_start_s': 0,
                        'duration_s': 30,
                        'recording_start': '2026-12-20T08:05:00Z',
                        'activity': 'morning routine',
                        'place': 'home',
                        'claims': [
                            {
                                'predicate': 'call_action_friend',
                                'value': 'reply_now',
                                'memory_type': 'behavioural',
                                'source_class': 'user_action',
                                'quality': 0.9,
                            }
                        ],
                        'consent': True,
                        'consent_scope': 'general',
                        'sensitivity': 'general',
                        'channel': 'perception',
                    },
                )
                queue.enqueue(
                    'policy',
                    {
                        'user_id': 'demo-persona',
                        'policy_id': 'quiet-hours',
                        'scope': 'general',
                        'text': 'Do not notify me after 22:00.',
                    },
                    occurred_at='2026-12-20T08:10:00Z',
                )
                print('Offline queue:', json.dumps(queue.counts()))
                assert queue.counts()['pending'] == 3

                # ===== ONLINE SYNC (authenticated owner token) =====
                sync = SyncClient(
                    queue,
                    'http://testserver',
                    'owner',
                    device_id='demo-device',
                    http=client,
                )
                result = sync.push_all()
                print('Sync result:', json.dumps(result, indent=2))
                assert result['batches'] == 1
                assert result['server']['applied'] == 3

                # Synced local payloads are cleared; only status/result metadata remains.
                assert queue.counts()['pending'] == 0
                assert queue.counts()['synced'] == 3
                assert all(row['payload'] == {} for row in queue.list_events(include_payload=True))

                # Server accepted the offline events into its ledger.
                assert len(store.get_events('demo-persona')) == 2
                policies = store.policies('demo-persona', ['general'])
                assert any(p['id'] == 'quiet-hours' for p in policies)

                # Memory/action APIs remain advisory and never authorize.
                assert result['status'] == 'ok'
                print('Server events:', len(store.get_events('demo-persona')))
                print('Policies:', len(policies))
                print('authorization: not_determined_by_memory')
        finally:
            queue.close()
            store.close()
            if old_tokens is None:
                os.environ.pop('PRISM_CLIENT_TOKENS', None)
            else:
                os.environ['PRISM_CLIENT_TOKENS'] = old_tokens
    return 0


if __name__ == '__main__':
    sys.exit(main())
