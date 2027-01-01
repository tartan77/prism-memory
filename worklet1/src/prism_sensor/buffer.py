from __future__ import annotations

from collections import deque

from .models import SensorEvent


class EventBuffer:
    """Ingest event buffer. Unbounded by default for batch ingestion; optional bounded capacity tracks evictions."""

    def __init__(self, capacity: int | None = None) -> None:
        if capacity is not None and capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._events: deque[SensorEvent] = deque(maxlen=capacity) if capacity is not None else deque()
        self._ids: set[str] = set()
        self.dropped_count: int = 0

    def append(self, event: SensorEvent) -> bool:
        if event.event_id in self._ids:
            return False
        if self.capacity is not None and len(self._events) == self.capacity:
            self._ids.discard(self._events[0].event_id)
            self.dropped_count += 1
        self._events.append(event)
        self._ids.add(event.event_id)
        return True

    def drain(self) -> list[SensorEvent]:
        events = sorted(self._events, key=lambda event: (event.event_timestamp, event.event_id))
        self._events.clear()
        self._ids.clear()
        return events

    def __len__(self) -> int:
        return len(self._events)
