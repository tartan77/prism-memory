"""Validate semantic responses and keep evidence tied to observed interpreter signals."""
from datetime import datetime
import math

class OutputValidationError(ValueError):
    pass


def _object(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise OutputValidationError(f"{where} must contain exactly: {', '.join(sorted(keys))}")
    return value


def _strings(value, where):
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise OutputValidationError(f"{where} must be an array of strings")


def _confidence(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise OutputValidationError(f"{where} must be a number between 0 and 1")


def validate_output(data, current, history=()):
    required = {
        "schema_version", "source", "time_window", "activity_understanding",
        "emotional_understanding", "behavioural_understanding", "contextual_interpretation",
        "baseline_comparison", "evidence", "uncertainty", "memory_candidates", "overall_confidence",
    }
    _object(data, required, "response")
    if data["schema_version"] != "1.0" or data["source"] != "android_perception":
        raise OutputValidationError("schema_version or source is invalid")

    window = _object(data["time_window"], {"start", "end", "duration_seconds"}, "time_window")
    start, end = current.get("window_start"), current.get("window_end")
    if not isinstance(start, str) or not isinstance(end, str):
        raise OutputValidationError("current window must include ISO-8601 start and end")
    try:
        start_dt, end_dt = datetime.fromisoformat(start.replace("Z", "+00:00")), datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError as exc:
        raise OutputValidationError("current window timestamps must be ISO-8601") from exc
    if start_dt.tzinfo is None or end_dt.tzinfo is None or end_dt <= start_dt:
        raise OutputValidationError("current window timestamps must be timezone-aware and ordered")
    if isinstance(window["duration_seconds"], bool) or not isinstance(window["duration_seconds"], int):
        raise OutputValidationError("time_window.duration_seconds must be an integer")
    data["time_window"] = {"start": start, "end": end, "duration_seconds": round((end_dt - start_dt).total_seconds())}

    activity = _object(data["activity_understanding"], {"primary_activity", "secondary_activities", "activity_category", "confidence", "reasoning"}, "activity_understanding")
    for key in ("primary_activity", "activity_category"):
        if activity[key] is not None and not isinstance(activity[key], str):
            raise OutputValidationError(f"activity_understanding.{key} must be a string or null")
    _strings(activity["secondary_activities"], "secondary_activities")
    if not isinstance(activity["reasoning"], str):
        raise OutputValidationError("activity_understanding.reasoning must be a string")
    _confidence(activity["confidence"], "activity_understanding.confidence")

    emotion = _object(data["emotional_understanding"], {"possible_emotion", "other_possible_emotions", "confidence", "intensity", "reasoning"}, "emotional_understanding")
    if (emotion["possible_emotion"] is not None or emotion["other_possible_emotions"] != []
            or isinstance(emotion["confidence"], bool) or emotion["confidence"] != 0
            or emotion["intensity"] != "unknown"):
        raise OutputValidationError("emotion must remain unknown until explicit emotional self-report is available")
    if not isinstance(emotion["reasoning"], str):
        raise OutputValidationError("emotional_understanding.reasoning must be a string")

    behaviour = _object(data["behavioural_understanding"], {"observed_behaviour", "behavioural_pattern", "confidence"}, "behavioural_understanding")
    _strings(behaviour["observed_behaviour"], "observed_behaviour")
    if not isinstance(behaviour["behavioural_pattern"], str):
        raise OutputValidationError("behavioural_pattern must be a string")
    _confidence(behaviour["confidence"], "behavioural_understanding.confidence")

    context = _object(data["contextual_interpretation"], {"current_context", "possible_trigger", "alternative_explanations"}, "contextual_interpretation")
    if not isinstance(context["current_context"], str) or (context["possible_trigger"] is not None and not isinstance(context["possible_trigger"], str)):
        raise OutputValidationError("contextual_interpretation text fields have invalid types")
    _strings(context["alternative_explanations"], "alternative_explanations")

    baseline = _object(data["baseline_comparison"], {"available", "deviations", "behavioural_change"}, "baseline_comparison")
    if not isinstance(baseline["available"], bool) or not isinstance(baseline["behavioural_change"], str) or not isinstance(baseline["deviations"], list):
        raise OutputValidationError("baseline_comparison has invalid types")
    if baseline["available"] and not history:
        raise OutputValidationError("baseline cannot be available without historical windows")
    if not baseline["available"] and baseline["deviations"]:
        raise OutputValidationError("unavailable baseline cannot contain deviations")
    for i, deviation in enumerate(baseline["deviations"]):
        _object(deviation, {"signal", "change", "significance"}, f"baseline_comparison.deviations[{i}]")
        if not all(isinstance(deviation[key], str) for key in ("signal", "change", "significance")):
            raise OutputValidationError("baseline deviation fields must be strings")
        if deviation["significance"] not in {"low", "moderate", "high", "unknown"}:
            raise OutputValidationError("baseline deviation significance is invalid")

    observed_signals = {}
    for item in current.get("observations", []):
        module = item.get("source_module")
        observed_signals[module] = {
            entry.get("signal") for entry in (item.get("data", {}).get("evidence", []))
            if isinstance(entry, dict) and isinstance(entry.get("signal"), str)
        }
    if not isinstance(data["evidence"], list):
        raise OutputValidationError("evidence must be an array")
    evidence_pairs = set()
    for i, evidence in enumerate(data["evidence"]):
        _object(evidence, {"signal", "observation", "source_module", "supports"}, f"evidence[{i}]")
        if not all(isinstance(evidence[key], str) and evidence[key] for key in ("signal", "observation", "source_module")):
            raise OutputValidationError("evidence signal, observation, and source_module must be non-empty strings")
        _strings(evidence["supports"], f"evidence[{i}].supports")
        module = evidence["source_module"].removesuffix("_interpreter")
        if evidence["signal"] not in observed_signals.get(module, set()):
            raise OutputValidationError(f"evidence[{i}] refers to a signal not emitted by {module}")
        evidence_pairs.add(evidence["signal"])
    for deviation in baseline["deviations"]:
        if deviation["signal"] not in evidence_pairs:
            raise OutputValidationError("baseline deviation must refer to an evidenced signal")

    uncertainty = _object(data["uncertainty"], {"level", "missing_information", "missing_signals"}, "uncertainty")
    if uncertainty["level"] not in {"unknown", "low", "moderate", "high"}:
        raise OutputValidationError("uncertainty.level is invalid")
    _strings(uncertainty["missing_information"], "uncertainty.missing_information")
    if not isinstance(uncertainty["missing_signals"], list):
        raise OutputValidationError("uncertainty.missing_signals must be an array")
    for i, signal in enumerate(uncertainty["missing_signals"]):
        _object(signal, {"signal", "source_module", "status", "reason"}, f"uncertainty.missing_signals[{i}]")
        if not all(isinstance(signal[key], str) and signal[key] for key in ("signal", "source_module", "reason")) or signal["status"] != "missing":
            raise OutputValidationError("missing signal entries must identify a signal, module, reason, and missing status")
    uncertainty["missing_signals"] = current.get("missing_signals", [])
    if not isinstance(data["memory_candidates"], list):
        raise OutputValidationError("memory_candidates must be an array")
    if data["memory_candidates"] and not history:
        raise OutputValidationError("memory candidates require repeated historical evidence")
    for i, candidate in enumerate(data["memory_candidates"]):
        _object(candidate, {"observation", "type", "confidence", "requires_confirmation"}, f"memory_candidates[{i}]")
        if not isinstance(candidate["observation"], str) or not isinstance(candidate["type"], str) or candidate["requires_confirmation"] is not True:
            raise OutputValidationError("memory candidate must be text and require confirmation")
        _confidence(candidate["confidence"], f"memory_candidates[{i}].confidence")
    _confidence(data["overall_confidence"], "overall_confidence")
    return dict(data)
