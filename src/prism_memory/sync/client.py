"""Small HTTP sync client for pushing a durable offline queue online."""
from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import httpx

from prism_memory.sync.queue import OfflineQueue


class SyncPushError(RuntimeError):
    def __init__(self, status_code: int, message: str = 'Sync server rejected the batch'):
        super().__init__(f'{message} (HTTP {status_code})')
        self.status_code = status_code


class SyncClient:
    """Push pending offline events to ``POST /v1/sync/batch`` in order.

    Transport/HTTP failures leave the local queue untouched and durable. Safe to
    retry: the batch key is content-derived, and the server deduplicates both
    batches and individual client events.
    """

    def __init__(
        self,
        queue: OfflineQueue,
        base_url: str,
        token: str,
        *,
        device_id: str = 'offline-device',
        http: Any = None,
        timeout: float = 30.0,
    ):
        if not isinstance(token, str) or not token or not token.isascii() or not token.isprintable():
            raise ValueError('A printable ASCII bearer token is required')
        self.queue = queue
        self.base_url = (base_url or '').rstrip('/')
        self.token = token
        self.device_id = device_id
        self.http = http
        self.timeout = timeout

    def push_once(self, *, limit: int = 50, max_batches: int = 100) -> dict[str, Any]:
        batch_key, batch = self.queue.build_batch(device_id=self.device_id, limit=limit)
        if not batch['events']:
            return {
                'status': 'empty',
                'batches': 0,
                'last_batch_key': None,
                'queue': self.queue.counts(),
            }
        url = (self.base_url + '/v1/sync/batch') if self.base_url else '/v1/sync/batch'
        headers = {
            'Authorization': 'Bearer ' + self.token,
            'Idempotency-Key': batch_key,
            'X-Correlation-ID': 'sync-' + uuid4().hex[:24],
        }
        if self.http is not None:
            response = self.http.post(url, headers=headers, json=batch)
        else:
            response = httpx.post(url, headers=headers, json=batch, timeout=self.timeout)
        status = int(getattr(response, 'status_code', 0))
        if status != 200:
            raise SyncPushError(status)
        try:
            data = response.json()
        except ValueError:
            raise SyncPushError(status, 'Sync server returned invalid JSON') from None
        batch_ids = [event['client_event_id'] for event in batch['events']]
        queue_summary = self.queue.apply_response(data, batch_event_ids=batch_ids)
        return {
            'status': data.get('status', 'unknown'),
            'batches': 1,
            'last_batch_key': batch_key,
            'server': {
                key: data.get(key)
                for key in ('processed', 'applied', 'duplicates', 'conflicts', 'replayed')
            },
            'queue': self.queue.counts(),
            'batch': queue_summary,
        }

    def push_all(self, *, limit: int = 50, max_batches: int = 100) -> dict[str, Any]:
        """Push consecutive pending batches until the queue has no pending rows."""
        if not isinstance(max_batches, int) or max_batches < 1:
            raise ValueError('max_batches must be a positive integer')
        total_batches = 0
        server_applied = 0
        server_duplicates = 0
        server_conflicts = 0
        last_key = None
        last_status = 'empty'
        for _ in range(max_batches):
            if not self.queue.pending(limit=1):
                break
            result = self.push_once(limit=limit, max_batches=1)
            if result['batches'] == 0:
                break
            total_batches += 1
            last_key = result['last_batch_key']
            last_status = result['status']
            server = result.get('server') or {}
            server_applied += int(server.get('applied') or 0)
            server_duplicates += int(server.get('duplicates') or 0)
            server_conflicts += int(server.get('conflicts') or 0)
        return {
            'status': last_status if total_batches else 'empty',
            'batches': total_batches,
            'last_batch_key': last_key,
            'server': {
                'processed': server_applied + server_duplicates + server_conflicts,
                'applied': server_applied,
                'duplicates': server_duplicates,
                'conflicts': server_conflicts,
            },
            'queue': self.queue.counts(),
        }
