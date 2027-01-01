"""Turns Worklet 1 window payloads (prism.perception.sensor.v1) into Worklet 2 handoffs (v1.4.0).

One handoff per call event. Context signals seen earlier are carried forward until they go stale.
Signals that never arrive are reported as missing; nothing is filled in by guessing.

Optional Worklet 1 signals (the hub accepts them today; the Android app sends DND and ringer mode):
  dnd_state     value: true / false
  ringer_mode   value: "normal" / "vibrate" / "silent"
  call_history  value: {"entries": [{caller_ref, direction, status, started_at_unix_ms, caller_is_contact,
                        relationship (optional)}]}

Caller IDs are placeholders that may not match a saved contact on another device; imported history has
no activity, so imported habits are per-person only. Import is capped and repeat-safe.
"""
from __future__ import annotations
import re
from datetime import datetime
from ..worklet2.call_log import INCOMING, MISSED, OUTGOING, REJECTED, import_calls
from ..worklet2.persona_store import short_hash
from .caller_id import caller_id

# How long a value stays usable, in seconds.
FRESH_S = {"activity_recognition": 300, "self_report": 2 * 3600, "screen_state": 600,
           "dnd_state": 12 * 3600, "ringer_mode": 12 * 3600}
MOTION = {"walking": "walking", "on_foot": "walking", "stationary": "stationary"}
TAGS = {"focused_work": "working", "meeting": "in_meeting", "commuting": "commuting", "resting": "relaxing",
        "exercising": "exercising", "socializing": "busy"}
LIFECYCLE = ("ringing", "dialing", "answered", "declined", "missed", "ended")
HISTORY_TYPES = {"answered": INCOMING, "missed": MISSED, "declined": REJECTED}
CALL_REF = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
FAST_CALLBACK_MS = 5 * 60_000
SHORT_CALL_MS = 60_000
LONG_CALL_MS = 120_000


def _meta(meaning):
    return {"meaning": meaning, "calibration_status": "uncalibrated"}


def _ms(stamp):
    return int(datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1000)


class W1Bridge:
    """Feed it windows as often as you like; each Worklet 1 event is used once."""

    def __init__(self, engine, subject, *, timezone="Asia/Kolkata", device_ref="phone_1"):
        self.engine, self.subject, self.timezone, self.device_ref = engine, subject, timezone, device_ref
        self.seen, self.last, self.trigger_at, self.handoffs = set(), {}, {}, []

    def feed(self, windows):
        """-> [{"handoff": ..., "result": ...}] for the call events in these windows, oldest first."""
        events = sorted((s for w in windows for s in w["signals"] if s["event_id"] not in self.seen),
                        key=lambda s: (_ms(s["event_timestamp"]), s["name"] == "call_event"))   # context first on a tie
        out = []
        for e in events:
            self.seen.add(e["event_id"])
            name, at = e["name"], _ms(e["event_timestamp"])
            if e.get("quality_status", "valid") != "valid":
                continue
            if name == "call_history":
                self.import_history(e["value"], at)
            elif name == "call_event":
                doc = self.handoff(e, at)
                if doc:
                    out.append({"handoff": doc, "result": self.engine.process(doc, self.subject)})
            elif name in FRESH_S:
                self.last[name] = (at, e["value"], e["event_id"])
        self.handoffs += out
        return out

    def import_history(self, value, now):
        """Day 0: past calls become episodes. Returns the importer's counts, or None without learning consent.

        Mirrors the phone's opt-in call-history import: caller IDs are placeholders that may not match a
        saved contact on another device, and the history has no activity, so imported habits are per-person
        only. Import is capped and repeat-safe (the importer skips rows it already has).
        """
        rows = []
        for r in (value or {}).get("entries", []):
            ref, at = caller_id(r), r.get("started_at_unix_ms")
            outgoing = r.get("direction") == "outgoing"
            kind = OUTGOING if outgoing else HISTORY_TYPES.get(r.get("status"))
            if ref and kind and isinstance(at, int):
                rows.append({"number": "", "name": "", "type": kind, "date_ms": at, "ref": ref,
                             "saved": r.get("caller_is_contact") is True, "relationship": r.get("relationship")})
        try:
            return import_calls(self.engine.store, self.subject, sorted(rows, key=lambda r: r["date_ms"]), now)
        except PermissionError:
            return None

    def _get(self, name, now):
        item = self.last.get(name)
        return item if item and 0 <= now - item[0] <= FRESH_S[name] * 1000 else None

    def handoff(self, event, at):
        v = event["value"]
        if not isinstance(v, dict) or not v.get("call_ref") or v.get("status") not in LIFECYCLE:
            return None
        ref, call_ref, life = caller_id(v), str(v["call_ref"]), v["status"]
        direction = v.get("direction") if v.get("direction") in ("incoming", "outgoing") else "unknown"
        hid = f"h_{short_hash(self.subject, event['event_id'])}"
        resolved = bool(ref) and v.get("caller_is_contact") is not False
        sender = {"resolution_status": "resolved" if resolved else "unresolved", "number_verification": "unknown"}
        if ref:
            sender["contact_ref"] = ref
        if resolved:
            sender["identity_source"] = "contacts_match"
        source = {"kind": "SOURCE_KIND_OPERATING_SYSTEM", "source_id": "worklet1_hub", "device_ref": self.device_ref}
        base = {"inference_trace_id": f"trace_{hid}", "source": source}
        call_event = {"call_ref": call_ref, "lifecycle": life, "direction": direction,
                      "event_at_unix_ms": at, "sender": sender}
        for key in ("started_at_unix_ms", "answered_at_unix_ms", "ended_at_unix_ms", "duration_ms",
                    "earlier_calls_24h", "earlier_missed_24h", "time_to_response_ms"):
            val = v.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= 9007199254740991:
                if key in ("earlier_calls_24h", "earlier_missed_24h") and val > 100000:
                    continue
                call_event[key] = val
        if isinstance(v.get("calls_back_ref"), str) and CALL_REF.match(v["calls_back_ref"]):
            call_event["calls_back_ref"] = v["calls_back_ref"]
        if v.get("detection_source") in ("notification", "call_log"):
            call_event["detection_source"] = v["detection_source"]
        call = {**base, "observation_id": f"{hid}_call", "observed_at_unix_ms": at, "call_event": call_event}
        if isinstance(v.get("status_confidence"), (int, float)):
            call["confidence"] = v["status_confidence"]
            call["confidence_metadata"] = _meta("how sure Worklet 1 is of the call status")
        observations, status, used = [call], [], [f"{hid}_call"]

        report, motion = self._get("self_report", at), self._get("activity_recognition", at)
        dnd, ringer = self._get("dnd_state", at), self._get("ringer_mode", at)
        screen = self._get("screen_state", at)
        stress = report[1].get("stress_1_5") if report else None
        for name, item in (("stress", stress), ("activity", report or motion), ("do_not_disturb", dnd),
                           ("ringer_mode", ringer), ("screen_state", screen)):
            status.append({"signal_name": name, "checked_at_unix_ms": at,
                           "availability": "SIGNAL_AVAILABILITY_" + ("AVAILABLE" if item is not None else "MISSING")})
        if stress in (1, 2, 3, 4, 5):
            observations.append({**base, "observation_id": f"{hid}_stress", "observed_at_unix_ms": report[0],
                                 "inferred_state": {"state_domain": "affect", "state_label": "self_reported_stress",
                                                    "stress_score": (stress - 1) / 4,
                                                    "supporting_observation_ids": [f"{hid}_stress"]}})
        if dnd is not None:
            observations.append({**base, "observation_id": f"{hid}_dnd", "observed_at_unix_ms": dnd[0],
                                 "device_telemetry": {"sampled_at_unix_ms": dnd[0],
                                                      "device_state": {"do_not_disturb_enabled": bool(dnd[1])}}})

        doc = {"schema_version": "1.4.0", "handoff_id": hid, "subject_ref": self.subject,
               "session_id": str(event.get("session_id") or "w1_session"), "correlation_id": f"corr_{hid}",
               "created_at_unix_ms": at, "window_start_unix_ms": at - 30_000, "window_end_unix_ms": at,
               "producer": {"worklet_id": "perception", "service_version": "w1-bridge-1"},
               "device": {"device_ref": self.device_ref, "device_type": "smartphone", "timezone": self.timezone},
               "privacy": {"policy_version": "w1_bridge_1", "raw_notification_content_allowed": False,
                           "notification_title_allowed": False, "notification_body_allowed": False,
                           "transcript_allowed": False, "raw_media_allowed": False, "precise_location_allowed": False,
                           "app_inventory_allowed": False, "app_usage_allowed": False,
                           "redact_personal_identifiers": True},
               "signal_status": status, "observations": observations}

        if life == "ringing" and direction == "incoming":
            event_id = f"evt_{call_ref}"[:128]
            self.trigger_at[call_ref] = event_id
            doc["trigger_event"] = {"event_id": event_id, "event_type": "incoming_call", "observation_id": f"{hid}_call",
                                    "channel": "phone_call", "occurred_at_unix_ms": at, "received_at_unix_ms": at,
                                    "sender": sender}
            context = self._user_context(report, motion, dnd, ringer, screen)
            if context:
                doc["user_context"] = {"context_id": f"ctx_{hid}", "inferred_at_unix_ms": at,
                                       "evidence_observation_ids": used, **context}
                if "confidence" in context:
                    doc["user_context"]["confidence_metadata"] = _meta("Worklet 1's confidence in the user state")
        earlier = v.get("calls_back_ref")
        if direction == "outgoing" and earlier:
            outcome = {"outcome_id": f"out_{hid}", "event_id": self.trigger_at.get(str(earlier), f"evt_{earlier}"[:128]),
                       "observed_at_unix_ms": at, "actor": "user", "observation": "called_back",
                       "feedback_source": "observed", "reviewed": False}
            response_ms = call_event.get("time_to_response_ms")
            if response_ms is not None:
                outcome["time_to_response_ms"] = response_ms
                outcome["detail"] = "called_back_fast" if response_ms <= FAST_CALLBACK_MS else "called_back_slow"
            doc["outcomes"] = [outcome]
        return doc

    @staticmethod
    def _user_context(report, motion, dnd, ringer, screen):
        context, activity, confidence = {}, None, None
        silenced = bool(dnd and dnd[1])
        tag = report[1].get("activity_tag") if report else None
        if tag in TAGS:                                   # what the user said beats what motion suggests
            activity, confidence = TAGS[tag], 0.9
        elif motion and isinstance(motion[1], dict) and motion[1].get("activity") in MOTION and not silenced:
            activity, confidence = MOTION[motion[1]["activity"]], motion[1].get("confidence")
        if activity:
            context["primary_activity"] = activity
            context["availability"] = "do_not_disturb" if silenced else "available" if activity in ("relaxing", "walking", "stationary") else "busy"
        elif silenced:
            context["availability"], confidence = "do_not_disturb", 0.85
        if isinstance(confidence, (int, float)):
            context["confidence"] = float(confidence)
        if ringer and ringer[1] in ("normal", "vibrate", "silent"):
            context["ringer_mode"] = ringer[1]
        if screen and isinstance(screen[1], bool):
            context["screen_state"] = "on" if screen[1] else "off"
        return context
