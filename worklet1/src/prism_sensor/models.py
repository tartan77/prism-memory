from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from enum import StrEnum
from typing import Any
from uuid import uuid4

SCHEMA_VERSION = "prism.perception.sensor.v1"
INGEST_SCHEMA_VERSION = "prism.android.ingest.v1"
ACCEPTED_EVENT_SCHEMA_VERSIONS = {SCHEMA_VERSION, INGEST_SCHEMA_VERSION}


class SourceType(StrEnum):
    PHONE = "phone"
    WEARABLE = "wearable"
    IOT = "iot"
    SELF_REPORT = "self_report"


class QualityStatus(StrEnum):
    VALID = "valid"
    LOW_QUALITY = "low_quality"
    MISSING = "missing"
    STALE = "stale"
    INVALID = "invalid"
    NOT_SUPPORTED = "not_supported"
    PERMISSION_DENIED = "permission_denied"


class PermissionState(StrEnum):
    GRANTED = "granted"
    DENIED = "denied"
    RESTRICTED = "restricted"
    NOT_REQUIRED = "not_required"
    UNKNOWN = "unknown"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_timestamp(value: str | datetime) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if result.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return result.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class SensorEvent:
    session_id: str
    signal_name: str
    source_type: SourceType
    event_timestamp: datetime
    value: Any
    unit: str
    source_device_id: str | None = None
    received_timestamp: datetime = field(default_factory=utc_now)
    sampling_rate_hz: float | None = None
    quality_status: QualityStatus = QualityStatus.VALID
    permission_state: PermissionState = PermissionState.UNKNOWN
    event_id: str = field(default_factory=lambda: str(uuid4()))
    schema_version: str = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_timestamp", parse_timestamp(self.event_timestamp))
        object.__setattr__(self, "received_timestamp", parse_timestamp(self.received_timestamp))
        if not self.session_id or not self.signal_name or not self.event_id:
            raise ValueError("session_id, signal_name and event_id are required")
        if self.sampling_rate_hz is not None and (not math.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0):
            raise ValueError("sampling_rate_hz must be finite and positive")
        if self.schema_version not in ACCEPTED_EVENT_SCHEMA_VERSIONS:
            raise ValueError(f"unsupported event schema: {self.schema_version}")
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SensorEvent":
        known_fields = {
            "session_id",
            "signal_name",
            "source_type",
            "event_timestamp",
            "value",
            "unit",
            "source_device_id",
            "received_timestamp",
            "sampling_rate_hz",
            "quality_status",
            "permission_state",
            "event_id",
            "schema_version",
            "metadata",
        }
        values: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for k, v in data.items():
            if k in known_fields:
                values[k] = v
            else:
                extra[k] = v
        for key, enum_type in (
            ("source_type", SourceType),
            ("quality_status", QualityStatus),
            ("permission_state", PermissionState),
        ):
            if key in values and not isinstance(values[key], enum_type):
                values[key] = enum_type(values[key])
        for key in ("event_timestamp", "received_timestamp"):
            if key in values:
                values[key] = parse_timestamp(values[key])
        meta = dict(values.get("metadata") or {})
        if extra:
            meta.setdefault("extra_fields", extra)
        values["metadata"] = meta
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for key in ("event_timestamp", "received_timestamp"):
            result[key] = getattr(self, key).isoformat().replace("+00:00", "Z")
        for key in ("source_type", "quality_status", "permission_state"):
            result[key] = getattr(self, key).value
        if not result.get("metadata"):
            result.pop("metadata", None)
        return result


@dataclass(frozen=True, slots=True)
class Feature:
    name: str
    value: int | float | str | bool
    unit: str
    source_type: SourceType
    quality_status: QualityStatus
    sample_count: int
    missing_sample_count: int = 0
    evidence_event_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["source_type"] = self.source_type.value
        result["quality_status"] = self.quality_status.value
        result["evidence_event_ids"] = list(self.evidence_event_ids)
        return result
