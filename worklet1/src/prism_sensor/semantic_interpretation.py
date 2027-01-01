"""Adapters between the semantic contract and the Android live-summary fields."""
from __future__ import annotations

from datetime import datetime
from typing import Any


def _window(start: str | None, end: str | None) -> dict[str, Any]:
    duration = 30
    if isinstance(start, str) and isinstance(end, str):
        try:
            duration = max(1, round((datetime.fromisoformat(end.replace("Z", "+00:00")) - datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds()))
        except ValueError:
            pass
    return {"start": start or "", "end": end or "", "duration_seconds": duration}


def _canonical(semantic: dict[str, Any]) -> dict[str, Any]:
    if "activity_understanding" in semantic:
        return dict(semantic)

    inferences = [item for item in semantic.get("inferences", []) if isinstance(item, dict)]
    primary = next((item for item in inferences if item.get("label") != "unknown"), None)
    confidence = primary.get("confidence", 0) if primary else 0
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        confidence = 0
    confidence = min(1.0, max(0.0, float(confidence)))
    evidence = []
    for item in semantic.get("observations", []):
        if not isinstance(item, dict):
            continue
        ids = item.get("evidence_ids", [])
        module = ids[0].split(":", 1)[0] if ids and isinstance(ids[0], str) else "android_semantic_reasoner"
        supports = [inf.get("description", "") for inf in inferences if set(ids) & set(inf.get("evidence_ids", []))]
        evidence.append({
            "signal": str(item.get("label", "observation")),
            "observation": str(item.get("description", "")),
            "source_module": f"{module}_interpreter" if module != "android_semantic_reasoner" else module,
            "supports": [value for value in supports if value],
        })
    uncertainty = [str(value) for value in semantic.get("uncertainties", []) if value]
    summary = str(semantic.get("summary", ""))
    return {
        "schema_version": "1.0",
        "source": "android_perception",
        "time_window": _window(semantic.get("window_start"), semantic.get("window_end")),
        "activity_understanding": {
            "primary_activity": (str(primary.get("description") or primary.get("label")) if primary else None),
            "secondary_activities": [], "activity_category": None, "confidence": confidence,
            "reasoning": summary or "Adapted from a previously stored semantic result.",
        },
        "emotional_understanding": {
            "possible_emotion": None, "other_possible_emotions": [], "confidence": 0,
            "intensity": "unknown", "reasoning": "Emotion is not inferred from the available sensor signals.",
        },
        "behavioural_understanding": {
            "observed_behaviour": [item["observation"] for item in evidence if item["observation"]],
            "behavioural_pattern": summary, "confidence": confidence,
        },
        "contextual_interpretation": {
            "current_context": summary, "possible_trigger": None, "alternative_explanations": [],
        },
        "baseline_comparison": {
            "available": False, "deviations": [], "behavioural_change": "Historical baseline unavailable.",
        },
        "evidence": evidence,
        "uncertainty": {
            "level": "moderate" if uncertainty else "unknown", "missing_information": uncertainty,
            "missing_signals": [],
        },
        "memory_candidates": [],
        "overall_confidence": confidence,
    }


def legacy_summary_fields(semantic: dict[str, Any]) -> dict[str, Any]:
    """Keep the Android live card's compact fields while semantic uses the full contract."""
    semantic = _canonical(semantic)
    activity = semantic.get("activity_understanding") or {}
    behaviour = semantic.get("behavioural_understanding") or {}
    summary = activity.get("primary_activity") or activity.get("reasoning") or "No summary for this window."
    inferences = []
    if activity.get("primary_activity"):
        inferences.append({
            "label": "activity", "confidence": activity.get("confidence", 0),
            "description": activity["primary_activity"],
        })
    if behaviour.get("behavioural_pattern") and behaviour["behavioural_pattern"] != "No semantic pattern was produced.":
        inferences.append({
            "label": "behaviour", "confidence": behaviour.get("confidence", 0),
            "description": behaviour["behavioural_pattern"],
        })
    uncertainty = semantic.get("uncertainty") or {}
    missing = list(uncertainty.get("missing_information", []))
    missing.extend(f"{item['signal']} missing: {item['reason']}" for item in uncertainty.get("missing_signals", [])
                   if isinstance(item, dict) and item.get("signal") and item.get("reason"))
    return {"summary": summary, "inferences": inferences,
            "uncertainties": missing}


def semantic_api_payload(semantic: dict[str, Any]) -> dict[str, Any]:
    """Expose only the canonical semantic response object."""
    return _canonical(semantic)
