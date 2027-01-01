from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any

from .models import SensorEvent


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# How far an event may be ahead of the time its phone sent it, as in pipeline.validate_event.
CLOCK_TOLERANCE_MS = 5 * 60 * 1000
# Older late data is stored, but does not change saved windows.
LATE_REFRESH_MS = 2 * 60 * 60 * 1000
# A call or screen state without news for this long is no longer assumed to hold: its ending may have been lost.
CARRY_MS = 2 * 60 * 60 * 1000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _to_ms(stamp: datetime) -> int:
    """Rounded down, so an event never moves into the window after its own."""
    return (stamp - _EPOCH) // timedelta(milliseconds=1)


@dataclass(frozen=True, slots=True)
class SessionProgress:
    session_id: str
    watermark_ms: int
    last_batch_at_ms: int
    late_event_count: int


@dataclass(frozen=True, slots=True)
class WindowResultRow:
    session_id: str
    window_start_ms: int
    window_end_ms: int
    sensor_payload: dict[str, Any]
    semantic: dict[str, Any]
    reasoning_status: str
    event_count: int
    processed_at_ms: int


@dataclass(frozen=True, slots=True)
class BatchPersistResult:
    batch_id: str
    acked_event_ids: tuple[str, ...]
    duplicate_event_ids: tuple[str, ...]
    rejected_event_ids: tuple[str, ...]
    session_keys: tuple[str, ...] = ()


class IngestStore:
    """SQLite WAL persistent deduplication and device pairing store.

    Phones choose their own session names, and some are the same on every phone. Everywhere except in
    claim_session and persist_batch, a session ID means the key claim_session returns, which belongs to one device.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.db_path.chmod(0o600)  # before the WAL files, which copy its permissions
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS paired_devices (
                    device_ref TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ingested_batches (
                    batch_id TEXT PRIMARY KEY,
                    device_ref TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    batch_seq INTEGER NOT NULL,
                    received_at_ms INTEGER NOT NULL,
                    event_count INTEGER NOT NULL,
                    dropped_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS ingested_events (
                    event_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    signal_name TEXT NOT NULL,
                    event_timestamp_ms INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    received_at_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_session_ts
                    ON ingested_events (session_id, event_timestamp_ms);
                CREATE INDEX IF NOT EXISTS idx_ingested_events_signal
                    ON ingested_events (session_id, signal_name, event_timestamp_ms);
                CREATE TABLE IF NOT EXISTS session_progress (
                    session_id TEXT PRIMARY KEY,
                    watermark_ms INTEGER NOT NULL,
                    last_batch_at_ms INTEGER NOT NULL,
                    late_event_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS window_results (
                    session_id TEXT NOT NULL,
                    window_start_ms INTEGER NOT NULL,
                    window_end_ms INTEGER NOT NULL,
                    sensor_payload_json TEXT NOT NULL,
                    semantic_json TEXT NOT NULL,
                    reasoning_status TEXT NOT NULL,
                    event_count INTEGER NOT NULL,
                    processed_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (session_id, window_start_ms)
                );
                CREATE TABLE IF NOT EXISTS availability_snapshots (
                    session_id TEXT PRIMARY KEY,
                    device_ref TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS device_sessions (
                    device_ref TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    session_key TEXT NOT NULL UNIQUE,
                    PRIMARY KEY (device_ref, session_id)
                );
                -- Times of events that arrived after their window was saved or passed over.
                CREATE TABLE IF NOT EXISTS late_marks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_timestamp_ms INTEGER NOT NULL
                );
                -- Sessions from before device_sessions existed belong to the first phone that sent them.
                INSERT OR IGNORE INTO device_sessions(device_ref, session_id, session_key)
                    SELECT device_ref, session_id, session_id FROM ingested_batches
                    WHERE session_id NOT IN (SELECT session_key FROM device_sessions)
                    ORDER BY received_at_ms, rowid;
                """
            )
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(session_progress)")}
            if "clock_limit_ms" not in columns:
                self._conn.execute("ALTER TABLE session_progress ADD COLUMN clock_limit_ms INTEGER")

    def register_device_token(self, device_ref: str, token: str) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO paired_devices(device_ref, token_hash, created_at_ms)
                VALUES (?, ?, ?)
                ON CONFLICT(device_ref) DO UPDATE SET token_hash=excluded.token_hash, created_at_ms=excluded.created_at_ms
                """,
                (device_ref, _hash_token(token), now_ms),
            )

    def verify_bearer_token(self, token: str) -> str | None:
        candidate = _hash_token(token)
        with self._lock:
            rows = self._conn.execute("SELECT device_ref, token_hash FROM paired_devices").fetchall()
        for dev_ref, stored_hash in rows:
            if hmac.compare_digest(candidate, stored_hash):
                return str(dev_ref)
        return None

    def claim_session(self, device_ref: str, session_id: str) -> str:
        """The key under which this device's session is stored; the same for every later call."""
        with self._lock, self._conn:
            return self._claim_session(device_ref, session_id)

    def _claim_session(self, device_ref: str, session_id: str) -> str:
        """Caller holds the lock and transaction."""
        # The first device gets the plain name, others a key that nobody can guess and claim beforehand.
        for key in (session_id, f"{session_id}@{secrets.token_hex(8)}"):
            self._conn.execute("INSERT OR IGNORE INTO device_sessions VALUES (?, ?, ?)", (device_ref, session_id, key))
            row = self._conn.execute(
                "SELECT session_key FROM device_sessions WHERE device_ref = ? AND session_id = ?", (device_ref, session_id),
            ).fetchone()
            if row:
                return str(row[0])
        raise RuntimeError("could not claim session")

    def persist_batch(
        self,
        batch: dict[str, Any],
        events: list[SensorEvent],
        *,
        now_ms: int | None = None,
    ) -> BatchPersistResult:
        now_ms = int(time.time() * 1000) if now_ms is None else now_ms
        batch_id = str(batch["batch_id"])
        device_ref = str(batch["device_ref"])
        clock_limit_ms = int(batch.get("sent_at_unix_ms", now_ms)) + CLOCK_TOLERANCE_MS
        batch_seq = int(batch["batch_seq"])
        drop_stats = batch.get("drop_stats") or {}
        dropped_count = int(drop_stats.get("window_dropped_count", 0) or 0)
        avail_snapshot = batch.get("availability_snapshot") or []

        acked: list[str] = []
        dups: list[str] = []
        inserted_ts: dict[str, list[int]] = {}
        with self._lock, self._conn:
            keys = {name: self._claim_session(device_ref, name)
                    for name in {str(batch["session_id"]), *(ev.session_id for ev in events)}}
            session_id = keys[str(batch["session_id"])]
            self._conn.execute(
                """
                INSERT OR IGNORE INTO ingested_batches(batch_id, device_ref, session_id, batch_seq, received_at_ms, event_count, dropped_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (batch_id, device_ref, session_id, batch_seq, now_ms, len(events), dropped_count),
            )
            if avail_snapshot:
                self._conn.execute(
                    """
                    INSERT INTO availability_snapshots(session_id, device_ref, snapshot_json, updated_at_ms)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        device_ref=excluded.device_ref,
                        snapshot_json=excluded.snapshot_json,
                        updated_at_ms=excluded.updated_at_ms
                    """,
                    (session_id, device_ref, json.dumps(avail_snapshot), now_ms),
                )
            for ev in events:
                ts_ms = _to_ms(ev.event_timestamp)
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO ingested_events(event_id, batch_id, session_id, signal_name, event_timestamp_ms, payload_json, received_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ev.event_id, batch_id, keys[ev.session_id], ev.signal_name, ts_ms, json.dumps(ev.to_dict()), now_ms),
                )
                if cur.rowcount == 1:
                    acked.append(ev.event_id)
                    inserted_ts.setdefault(keys[ev.session_id], []).append(ts_ms)
                else:
                    dups.append(ev.event_id)
            for sid, stamps in inserted_ts.items():
                self._update_progress(sid, stamps, now_ms, clock_limit_ms)

        return BatchPersistResult(
            batch_id=batch_id,
            acked_event_ids=tuple(acked),
            duplicate_event_ids=tuple(dups),
            rejected_event_ids=(),
            session_keys=tuple(keys.values()),
        )

    def _update_progress(self, session_id: str, stamps: list[int], now_ms: int, clock_limit_ms: int) -> None:
        """Caller holds the lock and transaction. Counts newly inserted events that fall
        before the end of an already saved window as late.

        Nothing dated after clock_limit_ms counts as progress: a wrong date would otherwise close every window up to
        it. The limit follows the phone's own clock, so a phone that is simply ahead or behind still works.
        """
        first_start, processed_end = self._conn.execute(
            "SELECT MIN(window_start_ms), MAX(window_end_ms) FROM window_results WHERE session_id = ? AND window_start_ms <= ?",
            (session_id, clock_limit_ms),
        ).fetchone()
        watermark = self._conn.execute(
            "SELECT MAX(event_timestamp_ms) FROM ingested_events WHERE session_id = ? AND event_timestamp_ms <= ?",
            (session_id, clock_limit_ms),
        ).fetchone()[0] or 0
        late = [ts for ts in stamps if processed_end is not None and ts < processed_end]
        self._conn.execute(
            """
            INSERT INTO session_progress(session_id, watermark_ms, last_batch_at_ms, late_event_count, clock_limit_ms)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                watermark_ms = excluded.watermark_ms,
                last_batch_at_ms = excluded.last_batch_at_ms,
                late_event_count = late_event_count + excluded.late_event_count,
                clock_limit_ms = excluded.clock_limit_ms
            """,
            (session_id, watermark, now_ms, len(late), clock_limit_ms),
        )
        oldest = max(first_start, watermark - LATE_REFRESH_MS) if late else 0
        self._mark_late(session_id, [ts for ts in late if ts >= oldest])

    def _mark_late(self, session_id: str, stamps: list[int]) -> None:
        """Caller holds the lock and transaction."""
        self._conn.executemany(
            "INSERT INTO late_marks(session_id, event_timestamp_ms) VALUES (?, ?)", [(session_id, ts) for ts in stamps])

    def late_windows(self, session_id: str, window_ms: int) -> tuple[list[int], int]:
        """Starts of the windows that late events belong to, and the last mark read, for clear_late_marks."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, event_timestamp_ms / ? * ? FROM late_marks WHERE session_id = ?",
                (window_ms, window_ms, session_id),
            ).fetchall()
        return sorted({int(r[1]) for r in rows}), max((int(r[0]) for r in rows), default=0)

    def clear_late_marks(self, session_id: str, last_mark: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM late_marks WHERE session_id = ? AND id <= ?", (session_id, last_mark))

    def get_session_progress(self, session_id: str) -> SessionProgress | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT session_id, watermark_ms, last_batch_at_ms, late_event_count FROM session_progress WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return SessionProgress(*row) if row else None

    def list_session_progress(self) -> list[SessionProgress]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, watermark_ms, last_batch_at_ms, late_event_count FROM session_progress ORDER BY session_id"
            ).fetchall()
        return [SessionProgress(*r) for r in rows]

    def _clock_limit(self, session_id: str) -> int:
        """Caller holds the lock. Without a value, as in sessions from older versions, there is no limit."""
        row = self._conn.execute("SELECT clock_limit_ms FROM session_progress WHERE session_id = ?", (session_id,)).fetchone()
        return int(row[0]) if row and row[0] is not None else 2**62

    def unprocessed_window_starts(self, session_id: str, window_ms: int) -> list[int]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT DISTINCT (e.event_timestamp_ms / :w) * :w AS ws
                FROM ingested_events e
                WHERE e.session_id = :sid
                  -- Only after the newest saved window: keeps the scan small as a session grows,
                  -- and events in older unsaved gaps are late, never reasoned out of order.
                  AND e.event_timestamp_ms >= COALESCE(
                      (SELECT MAX(window_end_ms) FROM window_results
                       WHERE session_id = :sid AND window_start_ms <= :limit), -9223372036854775808)
                  AND e.event_timestamp_ms <= :limit
                  AND NOT EXISTS (
                      SELECT 1 FROM window_results r
                      WHERE r.session_id = e.session_id
                        AND r.window_start_ms = (e.event_timestamp_ms / :w) * :w
                  )
                ORDER BY ws
                """,
                {"w": window_ms, "sid": session_id, "limit": self._clock_limit(session_id)},
            ).fetchall()
        return [int(r[0]) for r in rows]

    def load_events_between(self, session_id: str, start_ms: int, end_ms: int) -> list[SensorEvent]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM ingested_events
                WHERE session_id = ? AND event_timestamp_ms >= ? AND event_timestamp_ms < ?
                ORDER BY event_timestamp_ms ASC, event_id ASC
                """,
                (session_id, start_ms, end_ms),
            ).fetchall()
        return [SensorEvent.from_dict(json.loads(r[0])) for r in rows]

    def load_carried_events(self, session_id: str, before_ms: int) -> list[SensorEvent]:
        """What still holds at before_ms although no new event says so: the screen state, and calls not yet over.

        The phone reports these only when they change.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM ingested_events
                WHERE session_id = ? AND signal_name IN ('call_event', 'screen_state')
                    AND event_timestamp_ms >= ? AND event_timestamp_ms < ?
                ORDER BY event_timestamp_ms ASC, event_id ASC
                """,
                (session_id, before_ms - CARRY_MS, before_ms),
            ).fetchall()
        screen: list[SensorEvent] = []
        calls: dict[Any, list[SensorEvent]] = {}
        for event in (SensorEvent.from_dict(json.loads(r[0])) for r in rows):
            if event.signal_name == "screen_state":
                screen = [event]
            elif isinstance(event.value, dict):
                calls.setdefault(str(event.value.get("call_ref")), []).append(event)
        live = [events for events in calls.values() if not any("ended_at_unix_ms" in e.value for e in events)]
        return screen + [event for events in live for event in events]

    def load_interpretations(self, session_id: str, from_ms: int, before_ms: int) -> list[dict[str, Any]]:
        """Only what the rules concluded per saved window: whole windows are slow to read."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT json_extract(sensor_payload_json, '$.interpretation.observations') FROM window_results
                WHERE session_id = ? AND window_start_ms >= ? AND window_start_ms < ? ORDER BY window_start_ms ASC
                """,
                (session_id, from_ms, before_ms),
            ).fetchall()
        return [{"interpretation": {"observations": json.loads(r[0] or "{}")}} for r in rows]

    def load_calls(self, session_id: str, from_ms: int, before_ms: int) -> list[dict[str, Any]]:
        """The newest record of each call on this session's phone: a call back can be in a later recording."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM ingested_events
                WHERE signal_name = 'call_event' AND event_timestamp_ms >= ? AND event_timestamp_ms < ?
                    AND session_id IN (SELECT ? UNION SELECT other.session_key FROM device_sessions AS own
                        JOIN device_sessions AS other USING (device_ref) WHERE own.session_key = ?)
                ORDER BY event_timestamp_ms ASC, event_id ASC
                """,
                (from_ms, before_ms, session_id, session_id),
            ).fetchall()
        calls: dict[Any, dict[str, Any]] = {}
        for event in (SensorEvent.from_dict(json.loads(r[0])) for r in rows):
            if isinstance(event.value, dict):
                ref = event.value.get("call_ref")
                calls[ref] = {**calls.get(ref, {}), **event.value}
        return list(calls.values())

    def save_window_result(self, row: WindowResultRow) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO window_results(session_id, window_start_ms, window_end_ms,
                    sensor_payload_json, semantic_json, reasoning_status, event_count, processed_at_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.session_id, row.window_start_ms, row.window_end_ms,
                    json.dumps(row.sensor_payload), json.dumps(row.semantic),
                    row.reasoning_status, row.event_count, row.processed_at_ms,
                ),
            )
            if cur.rowcount == 1 and row.reasoning_status != "error":
                self._note_arrivals_during_reasoning(row)
        return cur.rowcount == 1

    def _note_arrivals_during_reasoning(self, row: WindowResultRow) -> None:
        """Caller holds the lock and transaction. Such events came before the window was saved, so were not late yet."""
        count = self._conn.execute(
            "SELECT COUNT(*) FROM ingested_events WHERE session_id = ? AND event_timestamp_ms >= ? AND event_timestamp_ms < ?",
            (row.session_id, row.window_start_ms, row.window_end_ms),
        ).fetchone()[0]
        if count > row.event_count:
            self._conn.execute("UPDATE session_progress SET late_event_count = late_event_count + ? WHERE session_id = ?",
                               (count - row.event_count, row.session_id))
            self._mark_late(row.session_id, [row.window_start_ms])

    def refresh_window_result(
        self, session_id: str, window_start_ms: int, *, sensor_payload: dict[str, Any], event_count: int, processed_at_ms: int,
    ) -> WindowResultRow | None:
        """Replace the sensor part of a saved window and keep its reasoning. None if the window was never saved."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE window_results SET sensor_payload_json = ?, event_count = ?, processed_at_ms = ?
                WHERE session_id = ? AND window_start_ms = ?
                """,
                (json.dumps(sensor_payload), event_count, processed_at_ms, session_id, window_start_ms),
            )
            r = self._conn.execute(
                f"SELECT {self._RESULT_COLUMNS} FROM window_results WHERE session_id = ? AND window_start_ms = ?",
                (session_id, window_start_ms),
            ).fetchone()
        return self._to_row(r) if r else None

    _RESULT_COLUMNS = (
        "session_id, window_start_ms, window_end_ms, sensor_payload_json, semantic_json, "
        "reasoning_status, event_count, processed_at_ms"
    )

    @staticmethod
    def _to_row(r: tuple) -> WindowResultRow:
        return WindowResultRow(r[0], int(r[1]), int(r[2]), json.loads(r[3]), json.loads(r[4]), r[5], int(r[6]), int(r[7]))

    def latest_window_result(self, session_id: str) -> WindowResultRow | None:
        with self._lock:
            r = self._conn.execute(
                f"SELECT {self._RESULT_COLUMNS} FROM window_results WHERE session_id = ? AND window_start_ms <= ? "
                "ORDER BY window_start_ms DESC LIMIT 1",
                (session_id, self._clock_limit(session_id)),
            ).fetchone()
        return self._to_row(r) if r else None

    def list_window_results(self, session_id: str, since_ms: int | None = None, limit: int = 100) -> list[WindowResultRow]:
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT {self._RESULT_COLUMNS} FROM window_results
                WHERE session_id = ? AND window_start_ms >= ?
                ORDER BY window_start_ms ASC LIMIT ?
                """,
                (session_id, since_ms if since_ms is not None else -(2**62), limit),
            ).fetchall()
        return [self._to_row(r) for r in rows]

    def load_session_events(self, session_id: str) -> list[SensorEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM ingested_events WHERE session_id = ? ORDER BY event_timestamp_ms ASC, event_id ASC",
                (session_id,),
            ).fetchall()
        return [SensorEvent.from_dict(json.loads(r[0])) for r in rows]

    def load_session_metadata(self, session_id: str) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            snap_row = self._conn.execute(
                "SELECT snapshot_json FROM availability_snapshots WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            drop_row = self._conn.execute(
                "SELECT COALESCE(SUM(dropped_count), 0) FROM ingested_batches WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        snap = json.loads(snap_row[0]) if snap_row else []
        dropped = int(drop_row[0] or 0) if drop_row else 0
        return snap, dropped

    def close(self) -> None:
        with self._lock:
            self._conn.close()
