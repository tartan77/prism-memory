"""Helpers for PRISM sensor windows and normalized event batches."""
import math

def grouped_events(batch):
    grouped = {}
    events = batch.get("events", batch.get("signals", []))
    for event in events:
        signal = event.get("signal", event.get("name")) if isinstance(event, dict) else None
        if signal:
            grouped.setdefault(signal, []).append(event)
    return grouped

def values(grouped, *signals):
    out = []
    for signal in signals:
        for event in grouped.get(signal, []):
            if event.get("availability", "available") != "available":
                continue
            if event.get("quality", event.get("quality_status")) in {
                "invalid", "stale", "permission_denied", "missing", "not_supported"
            }:
                continue
            if event.get("value") is not None:
                out.append(event["value"])
    return out

def numbers(grouped, *signals):
    return [float(v) for v in values(grouped, *signals) if number(v) is not None]

def number(value):
    """[value] if it is a usable number, else None."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:  # an integer too large for a float
        return None

def count_of(value, *keys):
    """How many things an event stands for: a number, a count inside a dict, or the event itself."""
    found = [value, *(value.get(k) for k in keys)] if isinstance(value, dict) else [value]
    return next((max(0, n) for n in map(number, found) if n is not None), 1)

def event_quality(event):
    return event.get("quality", event.get("quality_status"))

def make_observation(factor, state, evidence=None, confidence=None,
                     status="observed", details=None):
    return {"factor": factor, "state": state, "status": status,
            "confidence": confidence, "evidence": evidence or [],
            "details": details or {}}
