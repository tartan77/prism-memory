"""Durable local pending-events queue for offline capture.

SQLite is used so queued events survive process restarts. Events are emitted in
chronological order (``occurred_at``, then local ``client_seq``). A successful
sync clears the local payload while retaining only a small result marker, which
limits local retention of synced memory content.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from prism_memory.sync.protocol import (
    KINDS,
    parse_aware,
    source_event_id,
    utc_iso,
    validate_payload,
)


def _encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _decode(value: str) -> Any:
    return json.loads(value)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


class OfflineQueue:
    """Durable pending-event queue backed by a local SQLite database."""

    def __init__(self, path: str | Path = 'runtime/offline_queue.sqlite'):
        self.path = str(path)
        if self.path != ':memory:':
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            '''PRAGMA journal_mode=WAL; PRAGMA secure_delete=ON;
            CREATE TABLE IF NOT EXISTS pending_events(
                client_event_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                client_seq INTEGER NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                result TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS pending_events_due
                ON pending_events(status, occurred_at, client_seq);'''
        )
        self.db.commit()

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        occurred_at: str | datetime | None = None,
        client_event_id: str | None = None,
        client_seq: int | None = None,
    ) -> dict[str, Any]:
        """Validate and durably append one offline event.

        ``occurred_at`` is mandatory for approval/erase/policy unless supplied in
        the payload. For message/feedback/observation-with-start it is derived
        from the payload and must match if also provided.
        """
        if kind not in KINDS:
            raise ValueError(f'unsupported sync event kind: {kind}')
        model = validate_payload(kind, payload)
        normalized_payload = json.loads(model.model_dump_json())
        payload_time = None
        if kind == 'message':
            payload_time = model.occurred_at
        elif kind == 'feedback':
            payload_time = model.occurred_at
        elif kind == 'observation' and model.recording_start is not None:
            payload_time = model.recording_start

        if payload_time is not None:
            if occurred_at is not None and parse_aware(occurred_at) != parse_aware(payload_time):
                raise ValueError('occurred_at does not match payload timestamp')
            occurred_at_value = parse_aware(payload_time)
        elif occurred_at is not None:
            occurred_at_value = parse_aware(occurred_at)
        else:
            occurred_at_value = datetime.now(timezone.utc)
        occurred = utc_iso(occurred_at_value)

        if client_event_id is None:
            source_id = source_event_id(kind, model)
            client_event_id = f'sync-{source_id}' if source_id else f'sync-{uuid4().hex}'
        if not isinstance(client_event_id, str) or not 1 <= len(client_event_id) <= 200 or not client_event_id.strip():
            raise ValueError('client_event_id must be 1-200 characters')
        if any(ch in client_event_id for ch in ('\x00', '\n', '\r')):
            raise ValueError('invalid client_event_id')

        encoded = _encode(normalized_payload)
        with self.lock, self.db:
            existing = self.db.execute(
                'SELECT * FROM pending_events WHERE client_event_id=?', (client_event_id,)
            ).fetchone()
            if existing is not None:
                if (
                    existing['kind'] == kind
                    and existing['occurred_at'] == occurred
                    and existing['payload'] == encoded
                ):
                    return self._row(existing, include_payload=True)
                raise ValueError('client_event_id reused with different payload')
            if client_seq is None:
                row = self.db.execute('SELECT COALESCE(MAX(client_seq),0)+1 FROM pending_events').fetchone()
                client_seq = int(row[0])
            if not isinstance(client_seq, int) or client_seq < 0 or client_seq > 2_147_483_647:
                raise ValueError('client_seq must be a non-negative 32-bit integer')
            timestamp = _now_iso()
            self.db.execute(
                '''INSERT INTO pending_events(
                       client_event_id,user_id,kind,occurred_at,client_seq,payload,status,attempts,
                       last_error,result,created_at,updated_at
                   ) VALUES(?,?,?,?,?,?,'pending',0,NULL,NULL,?,?)''',
                (
                    client_event_id,
                    model.user_id,
                    kind,
                    occurred,
                    client_seq,
                    encoded,
                    timestamp,
                    timestamp,
                ),
            )
            row = self.db.execute(
                'SELECT * FROM pending_events WHERE client_event_id=?', (client_event_id,)
            ).fetchone()
        return self._row(row, include_payload=True)

    @staticmethod
    def _row(row: sqlite3.Row, *, include_payload: bool = False) -> dict[str, Any]:
        result = _decode(row['result']) if row['result'] else None
        item = {
            'client_event_id': row['client_event_id'],
            'user_id': row['user_id'],
            'kind': row['kind'],
            'occurred_at': row['occurred_at'],
            'client_seq': row['client_seq'],
            'status': row['status'],
            'attempts': row['attempts'],
            'last_error': row['last_error'],
            'result': result,
            'created_at': row['created_at'],
            'updated_at': row['updated_at'],
        }
        if include_payload:
            item['payload'] = _decode(row['payload'])
        return item

    def pending(self, limit: int | None = None) -> list[dict[str, Any]]:
        with self.lock:
            sql = "SELECT * FROM pending_events WHERE status='pending' ORDER BY occurred_at, client_seq, client_event_id"
            args: tuple[Any, ...] = ()
            if limit is not None:
                if not isinstance(limit, int) or limit < 1:
                    raise ValueError('limit must be a positive integer')
                sql += ' LIMIT ?'
                args = (limit,)
            return [self._row(row, include_payload=True) for row in self.db.execute(sql, args)]

    def conflicts(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM pending_events WHERE status='conflict' ORDER BY occurred_at, client_seq, client_event_id"
            )
            return [self._row(row, include_payload=True) for row in rows]

    def list_events(self, status: str | None = None, *, include_payload: bool = False) -> list[dict[str, Any]]:
        with self.lock:
            if status is None:
                rows = self.db.execute(
                    'SELECT * FROM pending_events ORDER BY occurred_at, client_seq, client_event_id'
                )
            else:
                rows = self.db.execute(
                    'SELECT * FROM pending_events WHERE status=? ORDER BY occurred_at, client_seq, client_event_id',
                    (status,),
                )
            return [self._row(row, include_payload=include_payload) for row in rows]

    def counts(self) -> dict[str, int]:
        with self.lock:
            counts = {'pending': 0, 'synced': 0, 'conflict': 0}
            for row in self.db.execute('SELECT status, COUNT(*) AS n FROM pending_events GROUP BY status'):
                counts[row['status']] = int(row['n'])
            counts['total'] = sum(counts.values())
            return counts

    def export_snapshot(self, *, include_payload: bool = True) -> dict[str, Any]:
        """Return a local owner audit snapshot of the queue.

        Pending and conflict rows retain their payloads for review unless
        ``include_payload`` is false; synced rows never retain payload content.
        """
        with self.lock:
            return {
                'schema': 'prism.offline_queue_export.v1',
                'exported_at': _now_iso(),
                'authorization': 'not_determined_by_memory',
                'privacy_note': 'Local owner export; pending/conflict payloads may contain personal data.',
                'counts': self.counts(),
                'events': self.list_events(include_payload=include_payload),
            }

    def build_batch(self, *, device_id: str = 'offline-device', limit: int = 50) -> tuple[str | None, dict[str, Any]]:
        """Build a deterministic batch envelope and matching idempotency key."""
        if not isinstance(device_id, str) or not device_id.strip() or len(device_id) > 100:
            raise ValueError('device_id must be 1-100 characters')
        events = self.pending(limit=limit)
        if not events:
            return None, {'device_id': device_id, 'events': []}
        envelope_events = [
            {
                'client_event_id': item['client_event_id'],
                'kind': item['kind'],
                'occurred_at': item['occurred_at'],
                'client_seq': item['client_seq'],
                'payload': item['payload'],
            }
            for item in events
        ]
        batch = {'device_id': device_id, 'events': envelope_events}
        batch_key = 'sync-batch-' + hashlib.sha256(_encode(batch).encode('utf-8')).hexdigest()[:48]
        return batch_key, batch

    def apply_response(
        self,
        response: dict[str, Any],
        batch_event_ids: list[str] | None = None,
    ) -> dict[str, int]:
        """Apply server outcomes to pending rows.

        ``applied`` and ``duplicate`` become synced and their local payloads are
        cleared. ``conflict``/``quarantined`` stay durable for review. Rows the
        server did not mention remain pending so a later retry can reconcile.
        """
        if not isinstance(response, dict) or not isinstance(response.get('events'), list):
            raise ValueError('invalid sync response')
        results = {}
        for item in response['events']:
            if isinstance(item, dict) and isinstance(item.get('client_event_id'), str):
                results[item['client_event_id']] = item
        with self.lock, self.db:
            pending_rows = self.db.execute(
                "SELECT client_event_id FROM pending_events WHERE status='pending'"
            ).fetchall()
            pending_ids = {row['client_event_id'] for row in pending_rows}
            target_ids = set(batch_event_ids) if batch_event_ids is not None else pending_ids
            summary = {'applied': 0, 'duplicate': 0, 'conflict': 0, 'pending': 0, 'missing': 0}
            for client_id in sorted(target_ids):
                if client_id not in pending_ids:
                    continue
                item = results.get(client_id)
                if item is None:
                    summary['missing'] += 1
                    summary['pending'] += 1
                    self.db.execute(
                        "UPDATE pending_events SET attempts=attempts+1,last_error=?,updated_at=? WHERE client_event_id=? AND status='pending'",
                        ('missing from server response', _now_iso(), client_id),
                    )
                    continue
                status = item.get('status')
                detail = item.get('detail') or item.get('reason')
                if status in ('applied', 'duplicate'):
                    summary[status] += 1
                    self.db.execute(
                        '''UPDATE pending_events
                           SET status='synced',payload='{}',attempts=attempts+1,last_error=NULL,
                               result=?,updated_at=?
                           WHERE client_event_id=? AND status='pending' ''',
                        (_encode(item), _now_iso(), client_id),
                    )
                elif status in ('conflict', 'quarantined'):
                    summary['conflict'] += 1
                    self.db.execute(
                        '''UPDATE pending_events
                           SET status='conflict',attempts=attempts+1,last_error=?,result=?,updated_at=?
                           WHERE client_event_id=? AND status='pending' ''',
                        (str(detail or status)[:500], _encode(item), _now_iso(), client_id),
                    )
                else:
                    summary['pending'] += 1
                    self.db.execute(
                        "UPDATE pending_events SET attempts=attempts+1,last_error=?,updated_at=? WHERE client_event_id=? AND status='pending'",
                        ('unrecognized server status: ' + str(status)[:100], _now_iso(), client_id),
                    )
            return summary

    def reopen_conflicts(self, client_event_ids: list[str] | None = None) -> int:
        """Return conflict events to pending after the owner resolves them."""
        with self.lock, self.db:
            if client_event_ids is None:
                cursor = self.db.execute(
                    "UPDATE pending_events SET status='pending',last_error=NULL,result=NULL,updated_at=? WHERE status='conflict'",
                    (_now_iso(),),
                )
            else:
                if not client_event_ids:
                    return 0
                marks = ','.join('?' for _ in client_event_ids)
                cursor = self.db.execute(
                    f"UPDATE pending_events SET status='pending',last_error=NULL,result=NULL,updated_at=? WHERE status='conflict' AND client_event_id IN ({marks})",
                    (_now_iso(), *client_event_ids),
                )
            return int(cursor.rowcount)
