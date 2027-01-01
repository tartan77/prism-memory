"""Normalize specialist outputs while preserving missing-data status."""
from datetime import datetime, timezone
from collections.abc import Mapping

PRIVATE_KEYS = {"raw_text", "message_body", "notification_text", "track_title",
                "artist", "precise_coordinates",
                "call_ref", "caller_ref", "calls_back_ref", "package_hmac"}
MODULES = ("movement", "device_usage", "communication", "physiology",
           "sleep_rest", "mobility", "environment")

def _availability(result):
    """Interpreters report `status`; "unavailable" there means they had nothing to work with."""
    default = "unavailable" if result.get("status") == "unavailable" else "available"
    return result.get("availability", default)

def _safe(value):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:500]
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()
                if str(k).lower() not in PRIVATE_KEYS}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value[:100]]
    return str(value)[:500]

class ObservationBuilder:
    def build(self, outputs, window_start=None, window_end=None, missing_signals=()):
        observations, unavailable = [], []
        for module in MODULES:
            result = outputs.get(module)
            if result is None:
                unavailable.append({"module": module, "reason": "not_provided"})
                continue
            if isinstance(result, Mapping):
                status = _availability(result)
                if status != "available":
                    unavailable.append({"module": module, "reason": str(status)})
                    continue
                items = result.get("observations")
                items = items if isinstance(items, list) else [result]
            elif isinstance(result, list):
                items = result
            else:
                items = [result]
            for i, item in enumerate(items):
                if isinstance(item, Mapping) and _availability(item) != "available":
                    unavailable.append({"module": module, "reason": str(_availability(item))})
                    continue
                observations.append({
                    "observation_id": f"{module}:{i}",
                    "source_module": module,
                    "data": _safe(item)
                })
        return {
            "window_start": window_start, "window_end": window_end,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "observations": observations, "unavailable_modules": unavailable,
            "missing_signals": list(missing_signals),
            "rules": ["Missing data is unknown, not negative evidence.",
                      "Every inference must cite observation IDs.",
                      "Do not infer diagnoses, emotions, intentions or productivity."]
        }
