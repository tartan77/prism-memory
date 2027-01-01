from collections import Counter

from .common import grouped_events, number, values, make_observation

# Android notification categories that mean someone tried to reach the user.
PERSONAL_CATEGORIES = {"msg", "email", "missed_call", "voicemail"}
LIVE_STATES = ("in_call", "incoming_call_ringing", "outgoing_call_dialing")

def _merge_calls(events):
    """One record per call from its status events, oldest first; an ending is never undone."""
    calls = {}
    for event in events:
        ref = event.get("call_ref")
        known = calls.pop(ref, {})
        ended_already = "ended_at_unix_ms" in known and "ended_at_unix_ms" not in event
        calls[ref] = {**event, **known} if ended_already else {**known, **event}
    return list(calls.values())

def _state(call):
    live, status = "ended_at_unix_ms" not in call, call.get("status")
    if status == "ringing" and live: return "incoming_call_ringing"
    if status == "dialing": return "outgoing_call_dialing" if live else "outgoing_call_not_answered"
    if status == "answered": return "in_call" if live else "call_ended"
    if status in {"missed", "declined"}: return f"{status}_call"
    return "call_activity_detected"

def _describe(call):
    """What matters about a call, without the hashes that identify it or the caller."""
    out = {"direction": str(call.get("direction", "unspecified")), "status": str(call.get("status", "unknown")),
           "in_progress": "ended_at_unix_ms" not in call and call.get("status") not in {"missed", "declined"}}
    duration = number(call.get("duration_ms"))
    if duration is not None: out["duration_seconds"] = round(duration / 1000, 1)
    if isinstance(call.get("caller_is_contact"), bool): out["known_contact"] = call["caller_is_contact"]
    earlier = number(call.get("earlier_missed_24h")) or 0
    if call.get("status") == "missed" and earlier > 0: out["missed_from_same_caller_24h"] = int(earlier) + 1
    if call.get("calls_back_ref"):
        out["returns_unanswered_call"] = True
        wait = number(call.get("time_to_response_ms"))
        if wait is not None: out["response_seconds"] = round(wait / 1000, 1)
    return out

class CommunicationInterpreter:
    SIGNALS = {"call_event", "call_state", "notification_event", "communication_app_event"}

    def interpret(self, batch):
        g = grouped_events(batch)
        call_values = values(g, "call_event")
        calls = _merge_calls([v for v in call_values if isinstance(v, dict) and isinstance(v.get("call_ref"), str)])
        call_states = values(g, "call_state")
        notifications = values(g, "notification_event")
        personal = [n for n in notifications if isinstance(n, dict)
                    and (n.get("label") == "message" or str(n.get("category")) in PERSONAL_CATEGORIES)]
        apps = values(g, "communication_app_event")
        states = [_state(c) for c in calls]
        evidence = []
        if calls:
            evidence.append({"signal": "call_event", "count": len(calls), "calls": [_describe(c) for c in calls]})
        elif call_values:
            evidence.append({"signal": "call_event", "count": len(call_values)})
        if call_states: evidence.append({"signal": "call_state", "count": len(call_states)})
        if notifications:
            labels = Counter(str(n.get("label", "other")) if isinstance(n, dict) else "other" for n in notifications)
            evidence.append({"signal": "notification_event", "count": len(notifications),
                             "communication_count": len(personal), "labels": dict(labels)})
        if apps: evidence.append({"signal": "communication_app_event", "count": len(apps)})
        if calls:
            # What is happening now matters more than a call that is over; otherwise the latest one.
            state = next((s for s in LIVE_STATES if s in states), states[-1])
            sure = number([c for c, s in zip(calls, states) if s == state][-1].get("status_confidence"))
            confidence = 0.65 if sure is None else sure
        elif call_values or call_states: state, confidence = "call_activity_detected", 0.65
        elif personal or apps: state, confidence = "communication_related_activity", 0.4
        elif notifications: state, confidence = "notifications_received", 0.4
        else: state, confidence = "unknown", None
        return make_observation("communication_activity", state, evidence, confidence,
            "observed" if evidence else "unavailable",
            {"message_bodies_required": False, "notification_text_required": False,
             "in_call_now": "in_call" in states,
             "missed_calls": states.count("missed_call"), "declined_calls": states.count("declined_call")})
