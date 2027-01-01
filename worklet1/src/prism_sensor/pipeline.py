from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import fmean, pstdev
from typing import Iterable
from uuid import uuid4

from .buffer import EventBuffer
from .models import Feature, QualityStatus, SensorEvent, SourceType
from perception_engine.interpreters.android import AndroidActivityInterpreter

VECTOR_SIGNALS = {"accelerometer", "gyroscope"}
QUATERNION_SIGNALS = {"device_orientation"}
NUMERIC_SIGNALS = VECTOR_SIGNALS | {
    "heart_rate",
    "battery_level",
    "ambient_light",
    "skin_temperature",
    "eda",
    "steps",
}
EVENT_SIGNALS = {
    "screen_state",
    "screen_interaction",
    "foreground_app_usage",
    "app_switches",
    "activity_recognition",
    "charging_state",
    "network_connectivity",
    "notification_metadata",
    "notification_event",
    "call_event",
    "self_report",
    "sleep_summary",
    "activity_summary",
    "dnd_state",
    "ringer_mode",
    "call_history",
}
TELEMETRY_META_SIGNALS = {"drop_report", "session_heartbeat"}
UNITS = {
    "accelerometer": "m/s^2",
    "gyroscope": "rad/s",
    "device_orientation": "quaternion",
    "activity_recognition": "state",
    "heart_rate": "bpm",
    "steps": "count",
    "battery_level": "percent",
    "ambient_light": "lux",
    "skin_temperature": "degC",
    "eda": "source_unit",
    "screen_state": "boolean",
    "screen_interaction": "count",
    "foreground_app_usage": "s",
    "app_switches": "count",
    "charging_state": "boolean",
    "network_connectivity": "state",
    "notification_metadata": "count",
    "self_report": "structured_report",
    "sleep_summary": "summary",
    "activity_summary": "summary",
    "drop_report": "report",
    "session_heartbeat": "heartbeat",
    "dnd_state": "boolean",
    "ringer_mode": "state",
    "call_history": "summary",
}


def _number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _json_value(value: object) -> object:
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _extract_count(value: object, *dict_keys: str) -> float | None:
    if _number(value) and float(value) >= 0:
        return float(value)
    if isinstance(value, dict):
        for key in dict_keys:
            candidate = value.get(key)
            if _number(candidate) and float(candidate) >= 0:
                return float(candidate)
        return 1.0
    return None


def _permission_summary(states: set[str]) -> str:
    asked = states - {"not_required"}
    if not asked:
        return "granted"
    if "unknown" in asked:
        return "unknown"
    if states <= {"denied", "restricted"}:
        return "denied" if "denied" in states else "restricted"
    return "granted" if asked == {"granted"} else "partially_granted"


def validate_event(event: SensorEvent) -> QualityStatus:
    if event.permission_state.value in {"denied", "restricted"}:
        return QualityStatus.PERMISSION_DENIED
    if event.quality_status != QualityStatus.VALID:
        return event.quality_status
    if event.event_timestamp > event.received_timestamp + timedelta(minutes=5):
        return QualityStatus.INVALID
    if event.signal_name in QUATERNION_SIGNALS:
        if (
            not isinstance(event.value, (list, tuple))
            or len(event.value) not in (3, 4)
            or not all(_number(v) for v in event.value)
        ):
            return QualityStatus.INVALID
        if event.unit not in {"quaternion", "rad", "deg"}:
            return QualityStatus.INVALID
    elif event.signal_name in NUMERIC_SIGNALS:
        if event.signal_name in VECTOR_SIGNALS:
            if not isinstance(event.value, (list, tuple)) or len(event.value) != 3 or not all(_number(v) for v in event.value):
                return QualityStatus.INVALID
        elif not _number(event.value):
            return QualityStatus.INVALID
        expected_unit = UNITS[event.signal_name]
        if event.unit != expected_unit:
            return QualityStatus.INVALID
        if event.signal_name == "heart_rate" and not 20 <= event.value <= 250:
            return QualityStatus.LOW_QUALITY
        if event.signal_name == "battery_level" and not 0 <= event.value <= 100:
            return QualityStatus.INVALID
        if event.signal_name == "steps" and event.value < 0:
            return QualityStatus.INVALID
    elif event.signal_name in EVENT_SIGNALS:
        if event.signal_name in {"app_switches", "screen_interaction", "notification_metadata"}:
            if isinstance(event.value, str) and event.signal_name == "screen_interaction" and event.value:
                return QualityStatus.VALID
            if _extract_count(event.value, "count", "unlock_count", "switch_count") is None:
                return QualityStatus.INVALID
        elif event.signal_name == "foreground_app_usage":
            if isinstance(event.value, dict):
                dur = event.value.get("duration_s", event.value.get("foreground_ms", 0))
                if not _number(dur) or float(dur) < 0:
                    return QualityStatus.INVALID
            elif not (_number(event.value) and float(event.value) >= 0):
                return QualityStatus.INVALID
        elif event.signal_name == "call_event":
            if not isinstance(event.value, dict) or not event.value.get("call_ref") or not event.value.get("status"):
                return QualityStatus.INVALID
        elif event.signal_name == "self_report":
            if not isinstance(event.value, dict) or not event.value:
                return QualityStatus.INVALID
        elif event.signal_name == "activity_recognition":
            if not (isinstance(event.value, (str, dict)) and event.value):
                return QualityStatus.INVALID
        elif event.signal_name == "dnd_state":
            if not isinstance(event.value, bool):
                return QualityStatus.INVALID
        elif event.signal_name == "ringer_mode":
            if event.value not in {"normal", "vibrate", "silent"}:
                return QualityStatus.INVALID
        elif event.signal_name == "call_history":
            entries = event.value.get("entries") if isinstance(event.value, dict) else None
            if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries):
                return QualityStatus.INVALID
    return QualityStatus.VALID


def _signal_entry(event: SensorEvent, quality: QualityStatus) -> dict:
    sig_entry = {
        "event_id": event.event_id,
        "name": event.signal_name,
        "value": _json_value(event.value),
        "unit": event.unit,
        "source_type": event.source_type.value,
        "quality_status": quality.value,
        "event_timestamp": event.event_timestamp.isoformat().replace("+00:00", "Z"),
    }
    if event.source_device_id is not None:
        sig_entry["source_device_id"] = event.source_device_id
    if event.sampling_rate_hz is not None:
        sig_entry["sampling_rate_hz"] = event.sampling_rate_hz
    if event.metadata:
        sig_entry["metadata"] = _json_value(event.metadata)
    return sig_entry


class SensorPipeline:
    def __init__(self, window_seconds: int = 30, buffer_capacity: int | None = None) -> None:
        if window_seconds < 1:
            raise ValueError("window_seconds must be positive")
        self.window_seconds = window_seconds
        self.buffer = EventBuffer(buffer_capacity)
        self.android_interpreter = AndroidActivityInterpreter()

    def ingest(self, event: SensorEvent) -> bool:
        return self.buffer.append(event)

    def process(self, events: Iterable[SensorEvent] | None = None, *, carried: Iterable[SensorEvent] = ()) -> list[dict]:
        """One payload per window. [carried] are earlier events that still hold, such as a call in progress: the
        interpreters see them, but they are not part of the window's own signals or features.
        """
        still_true = [_signal_entry(event, QualityStatus.VALID) for event in carried
                      if validate_event(event) == QualityStatus.VALID]
        ordered = sorted(events if events is not None else self.buffer.drain(), key=lambda e: (e.event_timestamp, e.event_id))
        windows: dict[tuple[str, datetime], list[tuple[SensorEvent, QualityStatus]]] = defaultdict(list)
        span = self.window_seconds
        for event in ordered:
            epoch = int(event.event_timestamp.timestamp())
            start = datetime.fromtimestamp(epoch - epoch % span, tz=timezone.utc)
            windows[(event.session_id, start)].append((event, validate_event(event)))
        return [self._make_window(session_id, start, rows, still_true) for (session_id, start), rows in sorted(windows.items())]

    def _make_window(self, session_id: str, start: datetime, rows: list[tuple[SensorEvent, QualityStatus]],
                     still_true: list[dict]) -> dict:
        end = start + timedelta(seconds=self.window_seconds)
        groups: dict[str, list[tuple[SensorEvent, QualityStatus]]] = defaultdict(list)
        for event, quality in rows:
            groups[event.signal_name].append((event, quality))
        features: list[Feature] = []
        signals: list[dict] = []
        drop_count = 0
        drop_reasons: dict[str, int] = defaultdict(int)
        source_device_ids = [e.source_device_id for e, _ in rows if e.source_device_id]

        for name, group in sorted(groups.items()):
            good = [(event, q) for event, q in group if q == QualityStatus.VALID]
            if name == "drop_report":
                for event, _ in good:
                    if isinstance(event.value, dict):
                        cnt = event.value.get("dropped_count", 0)
                        cnt = int(cnt) if _number(cnt) else 0
                        reason = str(event.value.get("drop_reason", "unknown"))
                        drop_count += max(0, cnt)
                        drop_reasons[reason] += max(0, cnt)
            elif name in VECTOR_SIGNALS and good:
                axes = list(zip(*(event.value for event, _ in good)))
                source = good[-1][0].source_type
                ids = tuple(event.event_id for event, _ in good)
                quality = QualityStatus.LOW_QUALITY if len(good) != len(group) else QualityStatus.VALID
                for axis_name, values in zip(("x", "y", "z"), axes):
                    features.append(Feature(f"{name}_{axis_name}_mean", fmean(values), UNITS[name], source, quality, len(values), len(group) - len(good), ids))
                    features.append(Feature(f"{name}_{axis_name}_std", pstdev(values), UNITS[name], source, quality, len(values), len(group) - len(good), ids))
                magnitudes = [math.sqrt(sum(axis * axis for axis in value)) for value in (event.value for event, _ in good)]
                features.append(Feature(f"{name}_magnitude_mean", fmean(magnitudes), UNITS[name], source, quality, len(good), len(group) - len(good), ids))
            elif name in QUATERNION_SIGNALS and good:
                dim = len(good[0][0].value)
                axis_labels = ("x", "y", "z", "w")[:dim]
                axes = list(zip(*(event.value[:dim] for event, _ in good)))
                source = good[-1][0].source_type
                ids = tuple(event.event_id for event, _ in good)
                quality = QualityStatus.LOW_QUALITY if len(good) != len(group) else QualityStatus.VALID
                unit = good[-1][0].unit
                for axis_name, values in zip(axis_labels, axes):
                    features.append(Feature(f"{name}_{axis_name}_mean", fmean(values), unit, source, quality, len(values), len(group) - len(good), ids))
            elif name in NUMERIC_SIGNALS and good:
                values = [event.value for event, _ in good]
                source = good[-1][0].source_type
                ids = tuple(event.event_id for event, _ in good)
                quality = QualityStatus.LOW_QUALITY if len(good) != len(group) else QualityStatus.VALID
                for suffix, value in (("mean", fmean(values)), ("min", min(values)), ("max", max(values))):
                    features.append(Feature(f"{name}_{suffix}", value, UNITS[name], source, quality, len(values), len(group) - len(good), ids))
            elif name in EVENT_SIGNALS:
                valid_count = len(good)
                ids = tuple(e.event_id for e, _ in good)
                missing = len(group) - valid_count
                q = QualityStatus.VALID if valid_count else group[-1][1]
                src = group[-1][0].source_type
                if name in {"screen_state", "charging_state", "network_connectivity", "dnd_state", "ringer_mode"} and good:
                    features.append(Feature(name, good[-1][0].value, UNITS[name], src, q, valid_count, missing, ids))
                elif name == "call_history" and good:
                    entries = [e for event, _ in good for e in (event.value.get("entries") or [])]
                    features.append(Feature("call_history_count", len(entries), "count", src, q, valid_count, missing, ids))
                elif name == "activity_recognition" and good:
                    last_val = good[-1][0].value
                    lbl = last_val.get("activity", "unknown") if isinstance(last_val, dict) else str(last_val)
                    features.append(Feature("activity_recognition_label", str(lbl), "state", src, q, valid_count, missing, ids))
                elif name == "foreground_app_usage" and good:
                    total_s = 0.0
                    cats = set()
                    for e, _ in good:
                        if isinstance(e.value, dict):
                            if "duration_s" in e.value:
                                total_s += float(e.value["duration_s"])
                            elif "foreground_ms" in e.value:
                                total_s += float(e.value["foreground_ms"]) / 1000.0
                            if e.value.get("app_category"):
                                cats.add(str(e.value["app_category"]))
                        elif _number(e.value):
                            total_s += float(e.value)
                    features.append(Feature("foreground_app_duration_s", total_s, "s", src, q, valid_count, missing, ids))
                    if cats:
                        features.append(Feature("foreground_app_category_count", len(cats), "count", src, q, valid_count, missing, ids))
                elif name in {"screen_interaction", "app_switches", "notification_metadata"} and good:
                    total_cnt = 0
                    for e, _ in good:
                        c = _extract_count(e.value, "count", "unlock_count", "switch_count")
                        total_cnt += int(c) if c is not None else 1
                    features.append(Feature(f"{name}_count", total_cnt, "count", src, q, valid_count, missing, ids))
                elif name == "call_event" and good:
                    # Several events describe one call; the newest has its outcome and, once over, its duration.
                    calls = {str(e.value["call_ref"]): e.value for e, _ in good}
                    features.append(Feature("call_count", len(calls), "count", src, q, valid_count, missing, ids))
                    missed_calls = sum(1 for call in calls.values() if call["status"] == "missed")
                    features.append(Feature("missed_call_count", missed_calls, "count", src, q, valid_count, missing, ids))
                    durations = [call["duration_ms"] for call in calls.values() if _number(call.get("duration_ms"))]
                    if durations:
                        features.append(Feature("call_duration_s", sum(durations) / 1000, "s", src, q, valid_count, missing, ids))
                elif name == "self_report" and good:
                    features.append(Feature("self_report_count", valid_count, "count", SourceType.SELF_REPORT, q, valid_count, missing, ids))
                elif good:
                    features.append(Feature(f"{name}_count", valid_count, UNITS.get(name, "count"), src, q, valid_count, missing, ids))

            for event, quality in group:
                signals.append(_signal_entry(event, quality))

        valid_sources = {event.source_type for event, quality in rows if quality == QualityStatus.VALID}
        any_invalid = any(quality != QualityStatus.VALID for _, quality in rows)
        availability = "available" if valid_sources and not any_invalid else "partially_available" if valid_sources else "unavailable"
        permission_state = _permission_summary({event.permission_state.value for event, _ in rows})
        payload = {
            "schema_version": "prism.perception.sensor.v1",
            "event_id": str(uuid4()),
            "session_id": session_id,
            "modality": "sensor",
            "availability": {"status": availability, "permission_state": permission_state},
            "time_window": {
                "start": start.isoformat().replace("+00:00", "Z"),
                "end": end.isoformat().replace("+00:00", "Z"),
            },
            "signals": signals,
            "derived_features": [feature.to_dict() for feature in features],
            "observations": [],
            "unavailable_signals": [
                {"name": name, "reason": quality.value}
                for name in sorted(groups)
                for quality in {q for _, q in groups[name] if q != QualityStatus.VALID}
            ],
        }
        if source_device_ids:
            payload["source_device_id"] = source_device_ids[-1]
        # Interpreter output is not an evidence-linked observation; keep it under its own key.
        payload["interpretation"] = self.android_interpreter.interpret({**payload, "signals": still_true + signals})
        if drop_count > 0:
            payload["drop_stats"] = {"dropped_count": drop_count, "reasons": dict(sorted(drop_reasons.items()))}
        return payload
