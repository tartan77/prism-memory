from __future__ import annotations

import json
import math
from datetime import datetime
from importlib.resources import files
from typing import Any

from jsonschema import Draft202012Validator

REQUIRED = {"schema_version", "event_id", "session_id", "modality", "availability", "time_window", "signals", "derived_features", "observations", "unavailable_signals"}
SCHEMA = json.loads(files("prism_sensor").joinpath("sensor_payload.schema.json").read_text(encoding="utf-8"))
Draft202012Validator.check_schema(SCHEMA)


def validate_payload(payload: dict[str, Any]) -> None:
    missing = REQUIRED - payload.keys()
    if missing:
        raise ValueError(f"missing payload fields: {', '.join(sorted(missing))}")
    if payload["schema_version"] != "prism.perception.sensor.v1" or payload["modality"] != "sensor":
        raise ValueError("unsupported schema_version or modality")
    if not payload["event_id"] or not payload["session_id"]:
        raise ValueError("event_id and session_id must be non-empty")
    availability = payload["availability"]
    if availability.get("status") not in {"available", "partially_available", "unavailable"}:
        raise ValueError("invalid availability status")
    if availability.get("permission_state") not in {"granted", "partially_granted", "denied", "restricted", "unknown"}:
        raise ValueError("invalid permission state")
    window = payload["time_window"]
    try:
        start = datetime.fromisoformat(window["start"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(window["end"].replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("time_window requires ISO timestamps") from exc
    if start.tzinfo is None or end.tzinfo is None or end <= start:
        raise ValueError("time_window timestamps must be timezone-aware and increasing")
    for collection in ("signals", "derived_features", "observations", "unavailable_signals"):
        if not isinstance(payload[collection], list):
            raise ValueError(f"{collection} must be an array")
    for signal in payload["signals"]:
        required = {"event_id", "name", "value", "unit", "source_type", "quality_status", "event_timestamp"}
        if not isinstance(signal, dict) or not required <= signal.keys():
            raise ValueError("signal is missing required fields")
        if signal["source_type"] not in {"phone", "wearable", "iot", "self_report"}:
            raise ValueError("invalid signal source_type")
        if signal["quality_status"] not in {"valid", "low_quality", "missing", "stale", "invalid", "not_supported", "permission_denied"}:
            raise ValueError("invalid signal quality_status")
        try:
            timestamp = datetime.fromisoformat(signal["event_timestamp"].replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ValueError("signal event_timestamp must be ISO formatted") from exc
        if timestamp.tzinfo is None:
            raise ValueError("signal event_timestamp must include a timezone")
    event_ids = {item["event_id"] for item in payload["signals"] if isinstance(item, dict) and "event_id" in item}
    feature_ids = {item["feature_id"] for item in payload["derived_features"] if isinstance(item, dict) and "feature_id" in item}
    for feature in payload["derived_features"]:
        if not isinstance(feature, dict) or not {"name", "value", "unit", "source_type", "quality_status", "sample_count", "missing_sample_count", "evidence_event_ids"} <= feature.keys():
            raise ValueError("derived feature is missing required fields")
        if isinstance(feature["value"], float) and not math.isfinite(feature["value"]):
            raise ValueError("feature values must be finite")
        if any(ref not in event_ids and ref not in feature_ids for ref in feature["evidence_event_ids"]):
            raise ValueError("feature references an unknown event or feature")
    for observation in payload["observations"]:
        if not isinstance(observation, dict) or not observation.get("evidence_event_ids"):
            raise ValueError("observations require evidence_event_ids")
        if any(ref not in event_ids and ref not in feature_ids for ref in observation["evidence_event_ids"]):
            raise ValueError("observation references an unknown event or feature")
    for unavailable in payload["unavailable_signals"]:
        if not isinstance(unavailable, dict) or not unavailable.get("name") or not unavailable.get("reason"):
            raise ValueError("unavailable signals require name and reason")
    errors = sorted(Draft202012Validator(SCHEMA).iter_errors(payload), key=lambda error: list(error.path))
    if errors:
        error = errors[0]
        path = ".".join(str(part) for part in error.path) or "payload"
        raise ValueError(f"schema validation failed at {path}: {error.message}")


def dumps(payload: dict[str, Any]) -> str:
    validate_payload(payload)
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
