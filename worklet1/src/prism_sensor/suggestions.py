"""Suggestions for the phone's card, by fixed rules so that no advice is made up."""
from __future__ import annotations

from typing import Any

DAY_MS = 24 * 3_600_000
CALL_SUGGESTION_MS = 2 * 3_600_000
HISTORY_MS = 20 * 60_000
BREAK_AFTER_SECONDS = 15 * 60
LEISURE = ("social", "entertainment", "games")


def _calls_to_return(calls: list[dict[str, Any]], now_ms: int) -> list[dict[str, Any]]:
    """Per caller, the missed calls since the user last spoke to or rang them, newest caller last."""
    waiting: dict[Any, dict[str, Any]] = {}
    for call in sorted(calls, key=lambda c: c.get("started_at_unix_ms") or 0):
        caller = call.get("caller_ref") or call.get("call_ref")
        if call.get("status") == "missed":
            missed = waiting.pop(caller, {"count": 0})
            waiting[caller] = {
                "count": missed["count"] + 1,
                "at": call.get("ended_at_unix_ms") or call.get("started_at_unix_ms") or 0,
                "contact": call.get("caller_is_contact"),
                "confidence": float(call.get("status_confidence") or 0.5),
            }
        elif call.get("status") in {"answered", "declined"} or call.get("direction") == "outgoing":
            waiting.pop(caller, None)
    return [w for w in waiting.values() if now_ms - w["at"] <= CALL_SUGGESTION_MS]


def _observation(window: dict[str, Any], module: str) -> dict[str, Any]:
    found = ((window.get("interpretation") or {}).get("observations") or {}).get(module)
    return found if isinstance(found, dict) else {}


def _leisure_seconds(window: dict[str, Any]) -> float:
    for item in _observation(window, "device_usage").get("evidence") or []:
        if item.get("signal") == "foreground_app_usage":
            seconds = item.get("seconds_by_category") or {}
            return sum(seconds.get(name, 0) for name in LEISURE)
    return 0


def _walking_with_screen(window: dict[str, Any]) -> float:
    movement, device = _observation(window, "movement"), _observation(window, "device_usage")
    if movement.get("state") != "walking" or device.get("state") != "screen_active":
        return 0
    return min(movement.get("confidence") or 0, device.get("confidence") or 0)


def suggest(windows: list[dict[str, Any]], calls: list[dict[str, Any]], now_ms: int) -> list[dict[str, Any]]:
    """[windows]: sensor payloads of the last HISTORY_MS, the current one last. [calls]: one record per call."""
    found = []

    def add(kind: str, text: str, confidence: float) -> None:
        found.append({"kind": kind, "text": text, "confidence": round(confidence, 2)})

    on_a_call = _observation(windows[-1], "communication").get("state") in {
        "in_call", "incoming_call_ringing", "outgoing_call_dialing"}
    if not on_a_call:
        waiting = _calls_to_return(calls, now_ms)
        repeated = [w for w in waiting if w["count"] >= 3]
        contacts = [w for w in waiting if w["contact"] is True]
        if repeated:
            call = repeated[-1]
            who = "A saved contact" if call["contact"] else "The same caller"
            # That it is urgent is a guess, and a weaker one for a stranger, who may be selling something.
            add("repeated_calls", f"{who} called {call['count']} times. It may be urgent.", 0.6 if call["contact"] else 0.3)
        elif contacts:
            add("call_back", "You missed a call from a saved contact. Call them back?", contacts[-1]["confidence"])

    walking = [_walking_with_screen(window) for window in windows[-2:]]
    if len(walking) == 2 and all(walking):
        add("look_up", "You are walking with the screen on. Look up while you walk.", min(walking))

    minutes = sum(map(_leisure_seconds, windows)) / 60
    if not on_a_call and minutes * 60 >= BREAK_AFTER_SECONDS and _leisure_seconds(windows[-1]):
        add("take_a_break", f"About {round(minutes)} of the last 20 minutes went to social or entertainment apps. Take a short break?", 0.5)
    return found
