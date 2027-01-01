from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json
from typing import Any, Iterable

from jsonschema import Draft202012Validator, FormatChecker

from .models import SensorEvent

INGEST_SCHEMA = json.loads(files("prism_sensor").joinpath("android_ingest.schema.json").read_text(encoding="utf-8"))
Draft202012Validator.check_schema(INGEST_SCHEMA)
_INGEST_VALIDATOR = Draft202012Validator(INGEST_SCHEMA, format_checker=FormatChecker())

# Far beyond any real count or time, and safe to store and to add up in SQLite.
MAX_INTEGER = 2**53

FORBIDDEN_RAW_KEYS = frozenset({
    "raw_package_name",
    "track_title",
    "artist",
    "album",
    "notification_title",
    "notification_body",
    "message_body",
    "sms_body",
    "keystrokes",
    "free_text",
    "phone_number",
    "email",
    "ssid",
    "bssid",
})

TIER1_CORE_SIGNALS = (
    "accelerometer",
    "gyroscope",
    "device_orientation",
    "activity_recognition",
    "screen_state",
    "screen_interaction",
    "foreground_app_usage",
    "app_switches",
    "battery_level",
    "charging_state",
    "network_connectivity",
    "self_report",
)


def find_forbidden_raw_fields(obj: Any, prefix: str = "") -> list[str]:
    """Defense-in-depth check ensuring raw sensitive strings are never accepted in ingest payloads."""
    violations: list[str] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            lower_key = str(key).strip().lower()
            path = f"{prefix}.{key}" if prefix else str(key)
            if lower_key in FORBIDDEN_RAW_KEYS and val not in (None, "", [], {}):
                violations.append(path)
            elif lower_key == "package_name" and isinstance(val, str) and "." in val:
                violations.append(path)
            if isinstance(val, (dict, list)):
                violations.extend(find_forbidden_raw_fields(val, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            violations.extend(find_forbidden_raw_fields(item, f"{prefix}[{idx}]"))
    return violations


def split_ingest_batch(
    batch: dict[str, Any], *, reject_raw_pii: bool = True,
) -> tuple[list[SensorEvent], dict[str, str]]:
    """Validate a prism.android.ingest.v1 batch: its normalized events, and the reason for each rejected event ID.

    Raises ValueError if the batch itself is unusable, or a bad event has no ID to report it by.
    """
    problems: dict[int, str] = {}
    for err in sorted(_INGEST_VALIDATOR.iter_errors(batch), key=lambda err: [str(p) for p in err.path]):
        path = list(err.path)
        message = f"ingest schema validation failed at {'.'.join(map(str, path)) or 'batch'}: {err.message[:300]}"
        if len(path) < 2 or path[0] != "events":
            raise ValueError(message)
        problems.setdefault(path[1], message)
    if not batch["privacy_policy"].get("raw_text_stripped", False):
        raise ValueError("privacy_policy.raw_text_stripped must be true")
    if max(batch["batch_seq"], batch["sent_at_unix_ms"], batch["drop_stats"].get("window_dropped_count", 0)) > MAX_INTEGER:
        raise ValueError("batch numbers are too large")

    device_ref = str(batch["device_ref"])
    events: list[SensorEvent] = []
    rejected: dict[str, str] = {}
    for index, raw in enumerate(batch["events"]):
        problem = problems.get(index)
        if problem is None and reject_raw_pii:
            violations = find_forbidden_raw_fields(raw)
            if violations:
                problem = f"forbidden raw sensitive fields present: {', '.join(violations[:5])}"
        if problem is None:
            ev_dict = dict(raw)
            if not ev_dict.get("source_device_id"):
                ev_dict["source_device_id"] = device_ref
            try:
                events.append(SensorEvent.from_dict(ev_dict))
                continue
            except (ValueError, OverflowError) as exc:
                problem = f"invalid event {index}: {exc}"
        event_id = raw.get("event_id") if isinstance(raw, dict) else None
        if not isinstance(event_id, str) or not event_id:
            raise ValueError(problem)
        rejected[event_id] = problem
    return events, rejected


def validate_ingest_batch(batch: dict[str, Any], *, reject_raw_pii: bool = True) -> list[SensorEvent]:
    """Like split_ingest_batch, but one bad event fails the whole batch."""
    events, rejected = split_ingest_batch(batch, reject_raw_pii=reject_raw_pii)
    if rejected:
        raise ValueError(next(iter(rejected.values())))
    return events


@dataclass(frozen=True, slots=True)
class CompletenessReport:
    continuous_stream_coverage: float
    active_windows_total: int
    active_windows_meeting_80pct: int
    transport_integrity: float
    total_events_received: int
    logged_dropped_events: int
    availability_accounting_pct: float
    accounted_signals: tuple[str, ...]
    missing_accounting_signals: tuple[str, ...]
    meets_80pct_target: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "continuous_stream_coverage": round(self.continuous_stream_coverage, 4),
            "active_windows_total": self.active_windows_total,
            "active_windows_meeting_80pct": self.active_windows_meeting_80pct,
            "transport_integrity": round(self.transport_integrity, 4),
            "total_events_received": self.total_events_received,
            "logged_dropped_events": self.logged_dropped_events,
            "availability_accounting_pct": round(self.availability_accounting_pct, 4),
            "accounted_signals": list(self.accounted_signals),
            "missing_accounting_signals": list(self.missing_accounting_signals),
            "meets_80pct_target": self.meets_80pct_target,
        }


def compute_completeness_metrics(
    windows: Iterable[dict[str, Any]],
    *,
    availability_snapshot: Iterable[dict[str, Any]] = (),
    expected_signals: Iterable[str] = TIER1_CORE_SIGNALS,
    default_imu_hz: float = 20.0,
    window_seconds: int = 30,
    total_dropped_events: int = 0,
) -> CompletenessReport:
    """Compute the 3-part PRISM >=80% completeness metrics from processed 30s windows."""
    win_list = list(windows)
    avail_map = {str(item["signal_name"]): item for item in availability_snapshot if isinstance(item, dict) and "signal_name" in item}

    # Check if IMU is explicitly unavailable/denied/unsupported across snapshot.
    imu_signals = ("accelerometer", "gyroscope")
    active_coverages: list[float] = []
    windows_meeting_80 = 0
    total_events = 0
    window_drop_sum = 0

    for w in win_list:
        signals = w.get("signals", [])
        total_events += len(signals)
        if isinstance(w.get("drop_stats"), dict):
            window_drop_sum += int(w["drop_stats"].get("dropped_count", 0) or 0)

        # Evaluate IMU stream coverage in this window if any IMU stream is available/active.
        win_imu_ratios: list[float] = []
        for sig_name in imu_signals:
            snap = avail_map.get(sig_name)
            if snap and snap.get("status") == "not_available":
                continue
            if snap and snap.get("permission_state") in {"denied", "restricted"}:
                continue
            sig_rows = [s for s in signals if s.get("name") == sig_name]
            valid_rows = [s for s in sig_rows if s.get("quality_status") == "valid"]
            if not sig_rows and not any(s.get("name") == "session_heartbeat" for s in signals):
                continue
            hz_vals = [float(s["sampling_rate_hz"]) for s in valid_rows if s.get("sampling_rate_hz")]
            hz = hz_vals[-1] if hz_vals else default_imu_hz
            expected_n = max(1.0, hz * float(window_seconds))
            ratio = min(1.0, len(valid_rows) / expected_n)
            win_imu_ratios.append(ratio)

        if win_imu_ratios:
            cov = sum(win_imu_ratios) / len(win_imu_ratios)
            active_coverages.append(cov)
            if cov >= 0.80:
                windows_meeting_80 += 1

    logged_drops = max(window_drop_sum, int(total_dropped_events))
    stream_cov = (sum(active_coverages) / len(active_coverages)) if active_coverages else (1.0 if win_list else 0.0)
    denom = total_events + max(0, logged_drops)
    integrity = (total_events / denom) if denom > 0 else 0.0

    expected_set = list(expected_signals)
    accounted = tuple(sorted(s for s in expected_set if s in avail_map))
    missing = tuple(sorted(s for s in expected_set if s not in avail_map))
    avail_pct = (len(accounted) / len(expected_set)) if expected_set else 1.0

    meets = (
        bool(win_list)
        and stream_cov >= 0.80
        and avail_pct >= 1.0
    )
    return CompletenessReport(
        continuous_stream_coverage=stream_cov,
        active_windows_total=len(active_coverages),
        active_windows_meeting_80pct=windows_meeting_80,
        transport_integrity=integrity,
        total_events_received=total_events,
        logged_dropped_events=logged_drops,
        availability_accounting_pct=avail_pct,
        accounted_signals=accounted,
        missing_accounting_signals=missing,
        meets_80pct_target=meets,
    )
