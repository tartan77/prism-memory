"""Bounded in-memory history of recent semantic input windows."""
from collections import deque
from datetime import datetime, timedelta, timezone

def _parse(value):
    if not value: return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None

class TemporalContext:
    def __init__(self, max_windows=20, retention_minutes=30):
        if max_windows < 1 or retention_minutes < 1:
            raise ValueError("History limits must be positive")
        self.windows = deque(maxlen=max_windows)
        self.retention = timedelta(minutes=retention_minutes)

    def add(self, payload):
        self.windows.append(dict(payload))
        self._prune()

    def _prune(self):
        now = datetime.now(timezone.utc)
        while self.windows:
            end = _parse(self.windows[0].get("window_end"))
            if end is None or now - end <= self.retention: break
            self.windows.popleft()

    def get_context(self, limit=10):
        self._prune()
        return list(self.windows)[-max(0, limit):]

    def clear(self):
        self.windows.clear()
