"""Consolidate everything into Claim v1.3 for Worklet 3. Advisory only."""
from __future__ import annotations
from . import contracts
from .intake import iso

SOURCES = {"user_declared": "user_declared", "contact_label": "contact_label", "inferred": "inferred", "reviewed_annotation": "user_declared"}


def _score(value, meaning):
    if value is None:
        return {"value": None, "calibration_status": "unavailable", "meaning": meaning}
    return {"value": round(value, 4), "calibration_status": "uncalibrated", "meaning": meaning}


def build_claim(s, scenarios, attempts, relationship, retrieval, appraisal, prediction, suggested, *, data_origin, now_ms):
    items, target = retrieval["items"], appraisal["claim"]
    rel = next((i for i in items if i["record_type"] == "relationship"), None)
    style = next((i for i in items if i["record_type"] == "communication_profile"), None)
    r = relationship or {}
    flags = s.sensitivity
    scam = list(flags.get("scam_indicators") or [])
    if s.suspected_spam:
        scam.append("flagged as possible spam by Worklet 1")
    if s.verification == "failed":
        scam.append("caller number failed verification")
    checked = flags.get("assessment_status", "not_checked")
    sensitivity = {"assessment_status": "partial" if scam and checked == "not_checked" else checked,
                   **{k: flags.get(k) for k in ("money", "credential", "address", "commitment_requested")},
                   "scam_indicators": scam or ([] if checked == "checked" else None),
                   "evidence_observation_ids": flags.get("evidence_observation_ids") or ([s.observation_id] if scam else [])}
    resolution = s.resolution_confidence if s.resolution_confidence is not None else None
    state = s.state_confidence
    per = {"sender_resolution": _score(resolution, "Worklet 1's confidence in who is calling"),
           "claim": _score(appraisal["confidence"]["value"], appraisal["confidence"]["meaning"]),
           "user_state": _score(state, "Worklet 1's confidence in the user state")}
    availability = s.availability
    if availability == "unknown" and scenarios[0].engagement in ("on_call", "meeting", "driving", "busy"):
        availability = "busy"
    doc = {
        "contract": "w2_to_w3.claim.v1", "contract_version": "1.3.0", "subject_ref": s.subject_ref, "correlation_id": s.correlation_id,
        "data_origin": data_origin, "claim_id": f"claim_{s.event_id}"[:128], "appraisal_id": appraisal["appraisal_id"],
        "prediction_id": prediction["prediction_id"], "retrieval_id": retrieval["retrieval_id"], "generated_at_unix_ms": now_ms,
        "snapshot_ref": {"schema_version": "1.4.0", "handoff_id": s.handoff_id, "context_id": s.context_id, "inference_trace_id": s.trace_id},
        "event": {"event_id": s.event_id, "event_type": s.event_type, "channel": s.channel, "received_timestamp": iso(s.received_ms),
                  "expires_at": iso(s.expires_ms) if s.expires_ms else None, "repeat_count": max(attempts, s.repeat_count or 0) or None,
                  "repeat_window_seconds": s.repeat_window_s if (s.repeat_count or 0) >= attempts else 180},
        "sender": {"contact_id": s.contact_ref, "relationship": r.get("relationship", "unknown"),
                   "relationship_source": SOURCES.get(r.get("relationship_source"), "unknown"), "resolution_status": s.resolution,
                   "number_verification": s.verification, "relationship_memory_ref": rel["memory_id"] if rel else None},
        "claim": {"what_is_happening": target["what_is_happening"]["text"], "meaning_for_user": target["meaning_for_user"]["text"],
                  "other_party_needs": target["other_party_needs"]["text"], "request_type": target["request_type"], "sensitivity_flags": sensitivity},
        "user_state": {"availability": availability, "interruptibility": s.interruptibility, "location_category": s.location,
                       "screen_state": s.screen, "ringer_mode": s.ringer, "foreground_app": s.foreground_app},
        "confidence": {**{k: v["value"] for k, v in per.items()}, "meaning": "three separate scores; see per_score",
                       "calibration_status": "uncalibrated", "ece": None, "per_score": per},
        "signal_availability": s.signals,
        "evidence": [{"signal_id": e["evidence_id"], "evidence_id": e["evidence_id"], "field_path": e["field_path"], "value": e["value"],
                      "source_device": e["source_device_ref"], "timestamp": iso(e["observed_at_unix_ms"]), "confidence": None} for e in appraisal["evidence"]],
        "claim_support": target, "predictions": prediction["outcomes"], "predicted_user_actions": prediction["user_actions"],
        "prediction_status": prediction["action_status"], "action_horizon_ms": prediction["action_horizon_ms"],
        "prediction_confidence": prediction["action_confidence"],
        "memory": {"style_profile_ref": style["communication_profile"]["style_profile_ref"] if style else None,
                   "style_memory_id": style["memory_id"] if style else None, "memory_ids": [i["memory_id"] for i in items],
                   "episodes": [{"episode_id": i["episode"]["episode_ref"], "memory_id": i["memory_id"],
                                 "similar_to": f"{i['episode']['context'].get('relationship', 'unknown')} while {i['episode']['context'].get('activity', 'unknown')}",
                                 "user_action": i["episode"]["actual_user_action"]} for i in items if i["record_type"] == "episode"]},
        "device_capabilities": {"watch_haptic": s.capabilities.get("watch_haptic"), "smartthings": s.capabilities.get("smartthings"),
                                "call_screening_role": s.capabilities.get("call_screening_role", "unknown")},
        "advisory": {"suggested_action": suggested, "authoritative": False}}
    return contracts.check("claim_v1", doc)


def to_lean(claim, abstention_reason=None):
    """The same claim in the lean w2-w3 format (contracts/claim_v1.schema.json). Two fields have no place there."""
    doc = {**claim, "contract_version": "1.3.0-lean", "abstention_reason": abstention_reason,
           "sender": {k: v for k, v in claim["sender"].items() if k != "relationship_memory_ref"},
           "claim": {**claim["claim"], "sensitivity_flags": {k: v for k, v in claim["claim"]["sensitivity_flags"].items() if k != "evidence_observation_ids"}}}
    return contracts.check("claim_v1_lean", doc)
