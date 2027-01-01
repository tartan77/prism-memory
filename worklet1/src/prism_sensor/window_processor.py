"""Close 30 s windows as data arrives, run rules + semantic reasoning once, save the result."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Callable

from perception_engine.interpreters.android.semantic.android_semantic_reasoner import AndroidSemanticReasoner

from .ingest_store import IngestStore, WindowResultRow
from .pipeline import SensorPipeline
from .semantic_interpretation import legacy_summary_fields, semantic_api_payload
from .suggestions import DAY_MS, HISTORY_MS, suggest

logger = logging.getLogger(__name__)

Listener = Callable[[str, WindowResultRow], None]


class DisabledLLM:
    """LLM stand-in for --no-llm: every call fails, so the reasoner keeps the rule-based result."""

    def generate_json(self, messages, schema=None):
        raise RuntimeError("LLM disabled")


@dataclass
class ProcessorConfig:
    window_seconds: int = 30
    close_grace_seconds: int = 30
    idle_close_seconds: int = 90
    llm_max_lag_seconds: int = 300
    idle_check_seconds: float = 15
    stream_keepalive_seconds: float = 15


def _wall_clock_ms() -> int:
    return int(time.time() * 1000)


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def iso_to_ms(value: str) -> int:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


async def _in_daemon_thread(func: Callable, *args: Any) -> Any:
    """Like asyncio.to_thread, but a model call still running cannot keep the program from exiting."""
    loop = asyncio.get_running_loop()
    done: asyncio.Future = loop.create_future()

    def finish(result: Any, error: BaseException | None) -> None:
        if done.done():  # cancelled
            return
        if error is None:
            done.set_result(result)
        else:
            done.set_exception(error)

    def work() -> None:
        result, error = None, None
        try:
            result = func(*args)
        except Exception as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(finish, result, error)
        except RuntimeError:  # the hub has stopped
            pass

    threading.Thread(target=work, name="prism-window-worker", daemon=True).start()
    return await done


class WindowProcessor:
    def __init__(
        self,
        store: IngestStore,
        config: ProcessorConfig | None = None,
        *,
        reasoner_factory: Callable[[str], AndroidSemanticReasoner],
        clock_ms: Callable[[], int] = _wall_clock_ms,
        llm_disabled: bool = False,
    ) -> None:
        self.store = store
        self.config = config or ProcessorConfig()
        self._factory = reasoner_factory
        self._clock = clock_ms
        self.llm_state = "disabled" if llm_disabled else "unknown"
        self._reasoners: dict[str, AndroidSemanticReasoner] = {}
        self._session_locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._listeners: list[Listener] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[str] | None = None
        self._task: asyncio.Task | None = None

    # -- per-session state -------------------------------------------------
    def reasoner_for(self, session_id: str) -> AndroidSemanticReasoner:
        with self._guard:
            reasoner = self._reasoners.get(session_id)
            if reasoner is None:
                reasoner = self._reasoners[session_id] = self._factory(session_id)
            return reasoner

    def _lock_for(self, session_id: str) -> threading.Lock:
        with self._guard:
            return self._session_locks.setdefault(session_id, threading.Lock())

    @property
    def _window_ms(self) -> int:
        return self.config.window_seconds * 1000

    def pending_windows(self, session_id: str) -> int:
        return len(self.store.unprocessed_window_starts(session_id, self._window_ms))

    # -- listeners ---------------------------------------------------------
    def add_listener(self, callback: Listener) -> Callable[[], None]:
        with self._guard:
            self._listeners.append(callback)

        def unsubscribe() -> None:
            with self._guard:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return unsubscribe

    def _emit(self, session_id: str, row: WindowResultRow) -> None:
        with self._guard:
            listeners = list(self._listeners)
        for callback in listeners:
            try:
                callback(session_id, row)
            except Exception:  # a broken listener must not stop processing
                logger.exception("window result listener failed")

    # -- processing --------------------------------------------------------
    def process_session(self, session_id: str) -> list[WindowResultRow]:
        with self._lock_for(session_id):
            progress = self.store.get_session_progress(session_id)
            if progress is None:
                return []
            now = self._clock()
            window_ms = self._window_ms
            idle = now - progress.last_batch_at_ms >= self.config.idle_close_seconds * 1000
            closed_before = float("inf") if idle else progress.watermark_ms - self.config.close_grace_seconds * 1000
            saved: list[WindowResultRow] = []
            for start in self.store.unprocessed_window_starts(session_id, window_ms):
                if start + window_ms > closed_before:
                    break
                # Fresh clock per window: a long catch-up run must still see older windows as backlog.
                row = self._process_window_safely(session_id, start, self._clock())
                if row is not None and self.store.save_window_result(row):
                    saved.append(row)
                    self._emit(session_id, row)
            self._refresh_late_windows(session_id)
            return saved

    def _refresh_late_windows(self, session_id: str) -> None:
        """Add late events to their windows by the rules alone: reasoning ran once and its result is kept."""
        starts, last_mark = self.store.late_windows(session_id, self._window_ms)
        if not starts:
            return
        for start in starts:
            try:
                self._refresh_window(session_id, start)
            except Exception:  # the saved result stays as it was
                logger.exception("refreshing window %s@%s failed", session_id, start)
        self.store.clear_late_marks(session_id, last_mark)

    def _refresh_window(self, session_id: str, start: int) -> None:
        now = self._clock()
        payload, event_count = self._sensor_payload(session_id, start)
        if payload is None:
            return
        row = self.store.refresh_window_result(
            session_id, start, sensor_payload=payload, event_count=event_count, processed_at_ms=now)
        if row is None:
            # Never saved: every event of the window was late. A separate reasoner, because this one's
            # history must stay in time order.
            semantic = self._without_reasoning(
                self._factory(session_id), payload, start, "Late data; LLM skipped.")
            row = WindowResultRow(session_id, start, start + self._window_ms, payload, semantic,
                                  "skipped_backlog", event_count, now)
            self.store.save_window_result(row)
        latest = self.store.latest_window_result(session_id)
        if latest is not None and latest.window_start_ms == start:
            self._emit(session_id, row)

    def _sensor_payload(self, session_id: str, start: int) -> tuple[dict[str, Any] | None, int]:
        events = self.store.load_events_between(session_id, start, start + self._window_ms)
        if not events:
            return None, 0
        windows = SensorPipeline(window_seconds=self.config.window_seconds).process(
            events, carried=self.store.load_carried_events(session_id, start))
        # Older versions could store an event one window too late, which then forms a window of its own here.
        payload = max(windows, key=lambda window: len(window["signals"]))
        payload["suggestions"] = self._suggestions(session_id, start, payload)
        return payload, len(events)

    def _suggestions(self, session_id: str, start: int, payload: dict[str, Any]) -> list[dict[str, Any]]:
        end = start + self._window_ms
        if self._clock() - end > self.config.llm_max_lag_seconds * 1000:
            return []  # advice about something long over
        try:
            history = self.store.load_interpretations(session_id, end - HISTORY_MS, start)
            return suggest([*history, payload], self.store.load_calls(session_id, end - DAY_MS, end), end)
        except Exception:  # the window matters more than the advice
            logger.exception("suggestions for %s@%s failed", session_id, start)
            return []

    def _without_reasoning(self, reasoner, payload: dict[str, Any], start: int, reason: str) -> dict[str, Any]:
        interpretation = payload.get("interpretation") or {}
        return reasoner.record_without_reasoning(
            interpretation.get("observations") or {}, window_start=_iso(start), window_end=_iso(start + self._window_ms),
            reason=reason, missing_signals=interpretation.get("missing_signals") or [])

    def _process_window_safely(self, session_id: str, start: int, now: int) -> WindowResultRow | None:
        """A window that cannot be processed is saved as an error so the session moves on."""
        try:
            return self._process_window(session_id, start, now)
        except Exception as exc:
            logger.exception("window %s@%s failed", session_id, start)
            end = start + self._window_ms
            semantic = AndroidSemanticReasoner._fallback(
                {"window_start": _iso(start), "window_end": _iso(end),
                 "observations": [], "unavailable_modules": []},
                f"Processing failed: {exc}",
            )
            return WindowResultRow(
                session_id=session_id,
                window_start_ms=start,
                window_end_ms=end,
                sensor_payload={},
                semantic=semantic,
                reasoning_status="error",
                event_count=0,
                processed_at_ms=now,
            )

    def _process_window(self, session_id: str, start: int, now: int) -> WindowResultRow | None:
        end = start + self._window_ms
        payload, event_count = self._sensor_payload(session_id, start)
        if payload is None:
            return None
        interpretation = payload.get("interpretation") or {}
        observations = interpretation.get("observations") or {}
        missing_signals = interpretation.get("missing_signals") or []
        reasoner = self.reasoner_for(session_id)
        window_start, window_end = _iso(start), _iso(end)
        if now - end > self.config.llm_max_lag_seconds * 1000:
            semantic = self._without_reasoning(reasoner, payload, start, "Backlog window; LLM skipped.")
            status = "skipped_backlog"
        else:
            semantic = reasoner.reason(observations, window_start=window_start, window_end=window_end,
                                       missing_signals=missing_signals)
            status = reasoner.last_reasoning_status
            self._update_llm_state(semantic, status)
        return WindowResultRow(
            session_id=session_id,
            window_start_ms=start,
            window_end_ms=end,
            sensor_payload=payload,
            semantic=semantic,
            reasoning_status=status,
            event_count=event_count,
            processed_at_ms=now,
        )

    def _update_llm_state(self, semantic: dict[str, Any], status: str) -> None:
        if self.llm_state == "disabled":
            return
        if status == "completed":
            self.llm_state = "available"
        elif any("Cannot reach Ollama" in str(u) for u in (semantic.get("uncertainty") or {}).get("missing_information", [])):
            self.llm_state = "unreachable"
        elif any("Reasoning output rejected" in str(u) for u in (semantic.get("uncertainty") or {}).get("missing_information", [])):
            self.llm_state = "available"  # reached the model; it just answered badly

    def process_idle_sessions(self) -> list[WindowResultRow]:
        saved: list[WindowResultRow] = []
        for progress in self.store.list_session_progress():
            try:
                saved.extend(self.process_session(progress.session_id))
            except Exception:
                logger.exception("processing session %s failed", progress.session_id)
        return saved

    # -- background loop ---------------------------------------------------
    def notify(self, session_id: str) -> None:
        loop, queue = self._loop, self._queue
        if loop is None or queue is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(queue.put_nowait, session_id)

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.is_running:
            return
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        self._task = asyncio.create_task(self._run(), name="prism-window-processor")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._loop = None
        self._queue = None

    async def _run(self) -> None:
        assert self._queue is not None
        interval = self.config.idle_check_seconds
        last_sweep = time.monotonic()
        while True:
            # Sweep on a fixed cadence even when notifications never stop arriving,
            # so a stopped phone's last window closes while other phones keep uploading.
            timeout = max(0.0, last_sweep + interval - time.monotonic())
            try:
                session_id = await asyncio.wait_for(self._queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                session_id = None
            if session_id is not None:
                try:
                    await _in_daemon_thread(self.process_session, session_id)
                except Exception:
                    logger.exception("processing session %s failed", session_id)
            if time.monotonic() - last_sweep >= interval:
                last_sweep = time.monotonic()
                await _in_daemon_thread(self.process_idle_sessions)


def summarize_result(row: WindowResultRow, pending_windows: int) -> dict[str, Any]:
    """Compact body for the phone (/latest and the live stream)."""
    semantic = row.semantic or {}
    legacy = legacy_summary_fields(semantic)
    interpretation = row.sensor_payload.get("interpretation") or {}
    factors = {
        name: {"state": obs.get("state"), "status": obs.get("status"), "confidence": obs.get("confidence")}
        for name, obs in (interpretation.get("observations") or {}).items()
        if isinstance(obs, dict)
    }
    return {
        "session_id": row.session_id,
        "window_start": _iso(row.window_start_ms),
        "window_end": _iso(row.window_end_ms),
        "reasoning_status": row.reasoning_status,
        **legacy,
        "factors": factors,
        "suggestions": list(row.sensor_payload.get("suggestions", [])),
        "processed_at": _iso(row.processed_at_ms),
        "pending_windows": pending_windows,
        "semantic": semantic_api_payload(semantic),
    }
