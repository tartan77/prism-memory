"""Build valid v1.4.0 handoffs from a few plain settings. Used by the demo, the evaluation and the tests."""
from __future__ import annotations
from .persona_store import short_hash

ACTIVITIES = {"free": "relaxing", "busy": "working", "meeting": "in_meeting", "driving": "driving", "sleeping": "sleeping"}


def handoff(subject, at_ms, *, contact="c_1", engagement=None, stress=None, lifecycle="ringing", call_ref=None, trigger=True, resolution=None,
            verification="passed", repeat=1, repeat_window_s=0, spam=False, confidence=0.85, meeting_ends_ms=None, hint=None, timezone="Asia/Kolkata",
            activity=None, direction="incoming", outcomes=(), quiet_hours=None, event_id=None, screen_state=None, foreground_app=None):
    key = call_ref or f"call_{short_hash(subject, contact, at_ms)}"
    hid = f"h_{short_hash(subject, key, lifecycle, at_ms)}"
    resolution = resolution or ("resolved" if contact else "unresolved")
    sender = {"resolution_status": resolution, "number_verification": verification}
    if contact:
        sender["contact_ref"] = contact
    if resolution == "resolved":
        sender["identity_source"] = "contacts_match"
    meta = {"meaning": "Worklet 1 estimate", "calibration_status": "uncalibrated"}
    obs = [{"observation_id": f"{hid}_call", "observed_at_unix_ms": at_ms, "inference_trace_id": f"trace_{hid}",
            "source": {"kind": "SOURCE_KIND_OPERATING_SYSTEM", "source_id": "telephony", "device_ref": "phone_1"},
            "call_event": {"call_ref": key, "lifecycle": lifecycle, "direction": direction, "event_at_unix_ms": at_ms, "sender": sender}}]
    status = [{"signal_name": "stress", "checked_at_unix_ms": at_ms, "availability": "SIGNAL_AVAILABILITY_" + ("AVAILABLE" if stress is not None else "MISSING")}]
    if stress is not None:
        obs.append({"observation_id": f"{hid}_state", "observed_at_unix_ms": at_ms, "inference_trace_id": f"trace_{hid}",
                    "source": {"kind": "SOURCE_KIND_WEARABLE", "source_id": "watch", "device_ref": "watch_1"},
                    "inferred_state": {"state_domain": "affect", "state_label": "stress", "stress_score": stress, "supporting_observation_ids": [f"{hid}_state"]}})
    doc = {"schema_version": "1.4.0", "handoff_id": hid, "subject_ref": subject, "session_id": "session_1", "correlation_id": f"corr_{hid}",
           "created_at_unix_ms": at_ms, "window_start_unix_ms": at_ms - 30_000, "window_end_unix_ms": at_ms,
           "producer": {"worklet_id": "perception", "service_version": "scenario-builder"},
           "device": {"device_ref": "phone_1", "device_type": "smartphone", **({"timezone": timezone} if timezone else {})},
           "privacy": {"policy_version": "demo_1", "raw_notification_content_allowed": False, "notification_title_allowed": False, "notification_body_allowed": False,
                       "transcript_allowed": False, "raw_media_allowed": False, "precise_location_allowed": False, "app_inventory_allowed": False,
                       "app_usage_allowed": True, "redact_personal_identifiers": True, "calendar_context_allowed": True, "physiological_signals_allowed": True,
                       "social_context_allowed": True, "contact_relationship_hints_allowed": True, "personal_behavior_allowed": True, "behavior_preferences_allowed": True},
           "signal_status": status, "observations": obs}
    if trigger and lifecycle == "ringing" and direction == "incoming":
        doc["trigger_event"] = {"event_id": event_id or f"evt_{key}", "event_type": "incoming_call", "observation_id": f"{hid}_call", "channel": "phone_call",
                                "occurred_at_unix_ms": at_ms, "received_at_unix_ms": at_ms, "expires_at_unix_ms": at_ms + 30_000, "repeat_count": repeat,
                                "repeat_window_seconds": repeat_window_s, "sender": sender, **({"event_subtype": "suspected_spam"} if spam else {})}
        text = activity or ACTIVITIES.get(engagement)
        if text:
            u = {"context_id": f"ctx_{hid}", "inferred_at_unix_ms": at_ms, "evidence_observation_ids": [f"{hid}_call"], "primary_activity": text,
                 "availability": "available" if engagement == "free" else "busy", "confidence": confidence, "confidence_metadata": meta}
            if engagement == "meeting" and meeting_ends_ms:
                u["calendar_commitments"] = [{"commitment_ref": f"cal_{hid}", "kind": "meeting", "starts_at_unix_ms": at_ms - 600_000,
                                              "ends_at_unix_ms": meeting_ends_ms, "status": "confirmed"}]
            if screen_state in ("on", "off", "locked", "unknown"):
                u["screen_state"] = screen_state
            if foreground_app:
                u["foreground_app"] = str(foreground_app)[:80]
            doc["user_context"] = u
        if hint:
            doc["social_context"] = {"context_ref": f"soc_{hid}", "observed_at_unix_ms": at_ms, "source": {"kind": "SOURCE_KIND_OPERATING_SYSTEM", "source_id": "contacts"},
                                     "evidence_observation_ids": [f"{hid}_call"], "relationship_hints": [{
                                         "contact_ref": contact, "relationship_label": hint[0], "label_source": hint[1], "source_record_ref": "contact_label",
                                         "recorded_at_unix_ms": at_ms, "source": {"kind": "SOURCE_KIND_USER_PROVIDED", "source_id": "contacts"}}]}
        if quiet_hours is not None:
            doc["personal_behavior"] = {"profile_ref": "profile_1", "subject_ref": subject, "profile_updated_at_unix_ms": at_ms, "consent_ref": "intake_1",
                                        "source": {"kind": "SOURCE_KIND_USER_PROVIDED", "source_id": "settings"}, "user_preferences": {
                                            "source_record_ref": "settings_1", "recorded_at_unix_ms": at_ms, "provenance": "user_declared", "quiet_hours_active": quiet_hours,
                                            "quiet_hours_observed_at_unix_ms": at_ms, "source": {"kind": "SOURCE_KIND_USER_PROVIDED", "source_id": "settings"}}}
    if outcomes:
        doc["outcomes"] = [{"outcome_id": f"out_{hid}_{i}", "event_id": f"evt_{key}", "observed_at_unix_ms": at_ms, "actor": "user", "observation": o,
                            "feedback_source": "observed", "reviewed": False} for i, o in enumerate(outcomes)]
    return doc
