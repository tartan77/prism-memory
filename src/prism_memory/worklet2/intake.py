"""Everything that knows Worklet 1's JSON lives here.

`normalise` accepts a v1.4.0 handoff, or a v1.1.0 one which is upgraded first. Missing stays
missing: absent signals become None/"unknown" and are listed, never filled with a guess.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from . import contracts

_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_AVAILABILITY = {
    "AVAILABLE": "available", "PERMISSION_DENIED": "permission_denied", "DISABLED": "disabled",
    "UNSUPPORTED": "unsupported", "TEMPORARILY_UNAVAILABLE": "temporarily_unavailable", "ERROR": "error",
    "NOT_COLLECTED": "not_collected", "MISSING": "missing", "STALE": "stale", "NOT_APPLICABLE": "not_applicable"}
CALL_EVENTS = ("incoming_call",)
MESSAGE_EVENTS = ("incoming_message",)
NOTIFICATION_EVENTS = ("notification_arrival", "notification")
_LIFECYCLE = {"CALL_STATUS_RINGING": "ringing", "CALL_STATUS_DIALING": "dialing", "CALL_STATUS_ANSWERED": "answered",
              "CALL_STATUS_DECLINED": "declined", "CALL_STATUS_MISSED": "missed"}
_RESPONSES = {"CALL_RESPONSE_TYPE_CALLED_BACK": "called_back", "CALL_RESPONSE_TYPE_MESSAGED_CALLER": "messaged_caller",
              "CALL_RESPONSE_TYPE_OPENED_DIALER": "opened_dialer",
              "CALL_RESPONSE_TYPE_OPENED_MESSAGING_APP": "opened_messaging_app",
              "CALL_RESPONSE_TYPE_NO_ACTION": "no_action"}


@dataclass
class Situation:
    """One event, flattened. `evidence` is the only thing later stages may cite from the snapshot."""
    subject_ref: str
    handoff_id: str
    correlation_id: str
    event_id: str
    event_type: str
    occurred_ms: int
    received_ms: int
    observation_id: str
    expires_ms: int | None = None
    channel: str | None = None
    repeat_count: int | None = None
    repeat_window_s: int | None = None
    contact_ref: str | None = None
    resolution: str = "unknown"
    resolution_confidence: float | None = None
    verification: str = "unknown"
    call_ref: str | None = None
    lifecycle: str | None = None
    call_started_ms: int | None = None
    call_answered_ms: int | None = None
    call_ended_ms: int | None = None
    call_duration_ms: int | None = None
    earlier_calls_24h: int | None = None
    earlier_missed_24h: int | None = None
    calls_back_ref: str | None = None
    time_to_response_ms: int | None = None
    detection_source: str | None = None
    suspected_spam: bool = False
    promotion: bool = False
    sensitivity: dict = field(default_factory=lambda: {"assessment_status": "not_checked"})
    context_id: str | None = None
    trace_id: str | None = None
    activity: str | None = None
    availability: str = "unknown"
    interruptibility: float | None = None
    location: str | None = None
    foreground_app: str | None = None
    screen: str = "unknown"
    ringer: str = "unknown"
    state_confidence: float | None = None
    commitment_kind: str | None = None
    commitment_ends_ms: int | None = None
    stress: float | None = None
    quiet_hours: bool | None = None
    dnd: bool | None = None
    family_override_dnd: bool | None = None
    timezone: str | None = None
    signals: dict = field(default_factory=dict)
    hints: list = field(default_factory=list)
    summaries: list = field(default_factory=list)
    habits: list = field(default_factory=list)
    preferences: dict | None = None
    capabilities: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    on_call_with: str | None = None          # filled from short-term memory by the pipeline

    @property
    def family(self):
        if self.event_type in CALL_EVENTS:
            return "call"
        if self.event_type in MESSAGE_EVENTS:
            return "message"
        return "notification" if self.event_type in NOTIFICATION_EVENTS else "other"

    def local(self, ms=None):
        """Local wall clock, or None when the phone's timezone is unknown."""
        if not self.timezone:
            return None
        try:
            zone = ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError):
            return None
        return datetime.fromtimestamp((ms if ms is not None else self.occurred_ms) / 1000, zone)

    def cite(self, *paths):
        return [e["evidence_id"] for p in paths for e in self.evidence if e["field_path"] == p]

    def ref(self, data_origin):
        return {"subject_ref": self.subject_ref, "handoff_id": self.handoff_id, "event_id": self.event_id,
                "correlation_id": self.correlation_id, "data_origin": data_origin}


# ------------------------------------------------------------------ v1.1.0 -> v1.4.0
def _safe(value, fallback):
    return value if isinstance(value, str) and _ID.match(value) else fallback


def upgrade_v11(doc, subject_ref):
    """Rewrite Team 1's v1.1.0 call samples as v1.4.0. Fields that v1.1.0 lacks are denied or unknown."""
    contracts.check("prism_handoff_v1.1", doc)
    if doc.get("subject_ref") and doc["subject_ref"] != subject_ref:
        raise contracts.ContractError("handoff belongs to another subject")
    created = doc.get("created_at_unix_ms")
    if not isinstance(created, int) or not doc.get("handoff_id"):
        raise contracts.ContractError("v1.1 handoff needs handoff_id and created_at_unix_ms")
    hid = _safe(doc["handoff_id"], None)
    if hid is None:
        raise contracts.ContractError("handoff_id has unsupported characters")
    old = doc.get("privacy", {})
    privacy = {"policy_version": _safe(old.get("policy_version"), "upgraded_from_v1.1")}
    for k in ("raw_notification_content_allowed", "notification_title_allowed", "notification_body_allowed",
              "transcript_allowed", "raw_media_allowed", "precise_location_allowed", "app_inventory_allowed",
              "app_usage_allowed"):
        privacy[k] = old.get(k) is True
    privacy["redact_personal_identifiers"] = old.get("redact_personal_identifiers", True)
    observations, outcomes, trigger = [], [], None
    for i, o in enumerate(doc.get("observations", [])):
        oid = _safe(o.get("observation_id"), f"{hid}_obs_{i}")
        at = o.get("observed_at_unix_ms", created)
        trig = o.get("prediction_trigger", {})
        base = {"observation_id": oid, "observed_at_unix_ms": at, "inference_trace_id": f"trace_{hid}"[:128],
                "source": {"kind": "SOURCE_KIND_OPERATING_SYSTEM", "source_id": "handoff_v1.1"}}
        if "call_event" in o:
            c = o["call_event"]
            if c.get("is_historical"):
                continue
            ref = _safe(c.get("call_ref"), oid)
            caller = _safe(c.get("caller_ref"), None)
            sender = {"resolution_status": "unresolved" if c.get("caller_is_contact") is False else "unknown",
                      "number_verification": "unknown"}
            if caller:
                sender["contact_ref"] = caller
                if c.get("caller_is_contact") is True:
                    sender.update(resolution_status="resolved", identity_source="contacts_match")
            life = _LIFECYCLE.get(c.get("status"), "unknown")
            direction = {"CALL_DIRECTION_INCOMING": "incoming", "CALL_DIRECTION_OUTGOING": "outgoing"}.get(
                c.get("direction"), "unknown")
            base["call_event"] = {"call_ref": ref, "lifecycle": life, "direction": direction,
                                  "event_at_unix_ms": at, "sender": sender}
            if isinstance(c.get("status_confidence"), (int, float)):
                base["confidence"] = c["status_confidence"]
                base["confidence_metadata"] = {"meaning": "how sure Worklet 1 is of the call status",
                                               "calibration_status": "uncalibrated"}
            observations.append(base)
            if trig.get("should_predict") and life == "ringing" and direction == "incoming" and trigger is None:
                trigger = {"event_id": f"evt_{ref}"[:128], "event_type": "incoming_call", "observation_id": oid,
                           "channel": "phone_call", "occurred_at_unix_ms": at, "received_at_unix_ms": at,
                           "sender": sender}
                if trig.get("suspected_spam"):
                    trigger["event_subtype"] = "suspected_spam"
        elif "call_response" in o:
            r = o["call_response"]
            outcomes.append({"outcome_id": f"out_{oid}"[:128], "event_id": f"evt_{_safe(r.get('related_call_ref'), oid)}"[:128],
                             "observed_at_unix_ms": r.get("responded_at_unix_ms", at), "actor": "user",
                             "observation": _RESPONSES.get(r.get("response_type"), "unknown"),
                             "feedback_source": "observed", "reviewed": False})
        elif "notification" in o:
            n = o["notification"]
            note = {"notification_ref": _safe(n.get("notification_ref"), oid),
                    "lifecycle": n.get("lifecycle", "NOTIFICATION_LIFECYCLE_UNSPECIFIED"),
                    "source_app": {"package_name": n.get("source_app", {}).get("package_name", "unknown")}}
            if "category" in n:
                note["category"] = n["category"]
            if n.get("context", {}).get("intents"):
                note["context"] = {"intents": n["context"]["intents"]}
            observations.append({**base, "notification": note})
    out = {"schema_version": "1.4.0", "handoff_id": hid, "subject_ref": subject_ref,
           "session_id": _safe(doc.get("session_id"), f"session_{hid}"[:128]),
           "correlation_id": _safe(doc.get("correlation_id"), f"corr_{hid}"[:128]),
           "created_at_unix_ms": created, "window_start_unix_ms": doc.get("window_start_unix_ms", created),
           "window_end_unix_ms": doc.get("window_end_unix_ms", created),
           "producer": {"worklet_id": "perception", "service_version": "handoff-1.1.0-upgraded"},
           "device": {"device_ref": _safe(doc.get("device", {}).get("device_ref"), "phone_unknown"),
                      "device_type": doc.get("device", {}).get("device_type", "smartphone")},
           "privacy": privacy, "signal_status": doc.get("signal_status", []), "observations": observations}
    if doc.get("device", {}).get("timezone"):
        out["device"]["timezone"] = doc["device"]["timezone"]
    if outcomes:
        out["outcomes"] = outcomes
    if trigger:
        out["trigger_event"] = trigger
    return out


def normalise(doc, subject_ref):
    """Validate, upgrade if needed, and confirm the handoff is about this subject."""
    if not isinstance(doc, dict):
        raise contracts.ContractError("handoff must be a JSON object")
    version = doc.get("schema_version")
    if version == "1.1.0":
        doc = upgrade_v11(doc, subject_ref)
    elif version != "1.4.0":
        raise contracts.ContractError("unsupported handoff version; send 1.4.0 or 1.1.0")
    contracts.check("prism_handoff", doc)
    if doc["subject_ref"] != subject_ref:
        raise contracts.ContractError("handoff belongs to another subject")
    return doc


# ------------------------------------------------------------------ v1.4.0 -> Situation
def situation(doc):
    """Build the Situation for the trigger event, or None when nothing needs a decision."""
    t = doc.get("trigger_event")
    if not t:
        return None
    observations = {o["observation_id"]: o for o in doc["observations"]}
    oid = t.get("observation_id")
    obs = observations.get(oid) or {}
    anchor = oid or (doc["observations"][0]["observation_id"] if doc["observations"] else t["event_id"])
    device = doc["device"]["device_ref"]
    s = Situation(subject_ref=doc["subject_ref"], handoff_id=doc["handoff_id"], correlation_id=doc["correlation_id"],
                  event_id=t["event_id"], event_type=t["event_type"], occurred_ms=t["occurred_at_unix_ms"],
                  received_ms=t["received_at_unix_ms"], observation_id=anchor, expires_ms=t.get("expires_at_unix_ms"),
                  channel=t.get("channel"), repeat_count=t.get("repeat_count"), repeat_window_s=t.get("repeat_window_seconds"),
                  trace_id=obs.get("inference_trace_id"), timezone=doc["device"].get("timezone"))

    def add(path, value, at=None, observation=None, source=None):
        if value is None:
            return
        s.evidence.append({"evidence_id": f"ev_{len(s.evidence) + 1}", "observation_id": observation or anchor,
                           "field_path": path, "value": value, "observed_at_unix_ms": at or s.occurred_ms,
                           "source_device_ref": source or device})

    add("trigger_event.event_type", s.event_type)
    add("trigger_event.occurred_at_unix_ms", s.occurred_ms)
    sender = t.get("sender") or (obs.get("call_event") or {}).get("sender") or \
        (obs.get("notification") or {}).get("sender_identity") or {}
    s.contact_ref = sender.get("contact_ref")
    s.resolution = sender.get("resolution_status", "unknown")
    s.resolution_confidence = sender.get("resolution_confidence")
    s.verification = sender.get("number_verification", "unknown")
    add("trigger_event.sender.resolution_status", sender.get("resolution_status"))
    add("trigger_event.sender.contact_ref", s.contact_ref)
    add("trigger_event.sender.number_verification", sender.get("number_verification"))
    add("trigger_event.repeat_count", s.repeat_count)
    add("trigger_event.repeat_window_seconds", s.repeat_window_s)
    call = obs.get("call_event")
    if call:
        s.call_ref, s.lifecycle = call["call_ref"], call["lifecycle"]
        s.call_started_ms = call.get("started_at_unix_ms", call.get("event_at_unix_ms"))
        s.call_answered_ms = call.get("answered_at_unix_ms")
        s.call_ended_ms = call.get("ended_at_unix_ms")
        s.call_duration_ms = call.get("duration_ms")
        s.earlier_calls_24h = call.get("earlier_calls_24h")
        s.earlier_missed_24h = call.get("earlier_missed_24h")
        s.calls_back_ref = call.get("calls_back_ref")
        s.time_to_response_ms = call.get("time_to_response_ms")
        s.detection_source = call.get("detection_source")
        add("call_event.lifecycle", s.lifecycle)
        add("call_event.direction", call["direction"])
        for path, value in (("call_event.started_at_unix_ms", s.call_started_ms),
                            ("call_event.answered_at_unix_ms", s.call_answered_ms),
                            ("call_event.ended_at_unix_ms", s.call_ended_ms),
                            ("call_event.duration_ms", s.call_duration_ms),
                            ("call_event.earlier_calls_24h", s.earlier_calls_24h),
                            ("call_event.earlier_missed_24h", s.earlier_missed_24h),
                            ("call_event.calls_back_ref", s.calls_back_ref),
                            ("call_event.time_to_response_ms", s.time_to_response_ms),
                            ("call_event.detection_source", s.detection_source)):
            add(path, value, call.get("event_at_unix_ms", s.occurred_ms))
    s.suspected_spam = t.get("event_subtype") in ("suspected_spam", "spam")
    add("trigger_event.event_subtype", t.get("event_subtype"))
    note = obs.get("notification")
    if note:
        intents = (note.get("context") or {}).get("intents", [])
        s.promotion = note.get("category") == "NOTIFICATION_CATEGORY_PROMOTION" or "NOTIFICATION_INTENT_PROMOTION" in intents
        s.sensitivity = (note.get("context") or {}).get("sensitivity_flags") or s.sensitivity
        add("notification.category", note.get("category"))
        add("notification.context.intents", ",".join(intents) or None)
        add("notification.context.appears_time_sensitive", (note.get("context") or {}).get("appears_time_sensitive"))
    if s.sensitivity.get("scam_indicators"):
        add("notification.context.sensitivity_flags.scam_indicators", len(s.sensitivity["scam_indicators"]))

    u = doc.get("user_context")
    if u:
        ids = [i for i in u["evidence_observation_ids"] if i in observations]
        at, src = u["inferred_at_unix_ms"], ids[0] if ids else None
        s.context_id = u["context_id"]
        s.activity, s.availability = u.get("primary_activity"), u.get("availability", "unknown")
        s.interruptibility, s.location = u.get("interruptibility"), u.get("location_category")
        s.foreground_app = u.get("foreground_app") if doc["privacy"]["app_usage_allowed"] else None
        s.screen, s.ringer = u.get("screen_state", "unknown"), u.get("ringer_mode", "unknown")
        s.state_confidence = u.get("confidence")
        for k in ("primary_activity", "availability", "interruptibility", "location_category", "screen_state", "ringer_mode"):
            add(f"user_context.{k}", u.get(k), at, src)
        add("user_context.foreground_app", s.foreground_app, at, src)
        for c in u.get("calendar_commitments", []):
            ends = c.get("ends_at_unix_ms")
            if c["starts_at_unix_ms"] <= s.occurred_ms and (ends is None or ends > s.occurred_ms) \
                    and c.get("status", "unknown") not in ("cancelled", "tentative"):
                s.commitment_kind, s.commitment_ends_ms = c["kind"], ends
                add("user_context.calendar_commitments.kind", c["kind"], at, src)
                add("user_context.calendar_commitments.ends_at_unix_ms", ends, at, src)
                break
    for o in doc["observations"]:
        state = o.get("inferred_state")
        if state:
            score = state.get("stress_score")
            if score is None and state["state_label"].lower() in ("panic", "anxious", "anxiety", "stressed", "overwhelmed"):
                score = state.get("confidence", 0.6)
            if score is not None:
                s.stress = max(s.stress or 0.0, min(1.0, max(0.0, score)))
                add("inferred_state.stress_score", score, o["observed_at_unix_ms"], o["observation_id"],
                    o["source"].get("device_ref"))
        ds = (o.get("device_telemetry") or {}).get("device_state") or {}
        if "do_not_disturb_enabled" in ds:
            s.dnd = ds["do_not_disturb_enabled"]
            add("device_state.do_not_disturb_enabled", s.dnd, o["observed_at_unix_ms"], o["observation_id"])
    for sig in doc["signal_status"]:
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", sig["signal_name"])[:128]
        if name:
            s.signals[name] = _AVAILABILITY.get(sig["availability"].removeprefix("SIGNAL_AVAILABILITY_"), "unknown")
    social = doc.get("social_context") or {}
    s.hints = [h for h in social.get("relationship_hints", []) if h["contact_ref"] == s.contact_ref]
    for h in s.hints[:1]:
        add("social_context.relationship_hints.relationship_label", h["relationship_label"], h["recorded_at_unix_ms"])
    s.summaries = [x for x in social.get("interaction_summaries", []) if x.get("contact_ref") == s.contact_ref]
    behaviour = doc.get("personal_behavior") or {}
    s.habits = behaviour.get("behavioral_habits", [])
    s.preferences = behaviour.get("user_preferences")
    if s.preferences:
        s.quiet_hours = s.preferences.get("quiet_hours_active")
        s.family_override_dnd = s.preferences.get("allow_repeated_family_override_dnd")
        add("personal_behavior.user_preferences.quiet_hours_active", s.quiet_hours,
            s.preferences["recorded_at_unix_ms"])
    s.capabilities = doc.get("device_capabilities") or {}
    return s


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
