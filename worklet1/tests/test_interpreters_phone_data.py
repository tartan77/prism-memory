"""The interpreters against the payload shapes the Android app sends (see the Kotlin collectors)."""
import json

import pytest

from perception_engine.interpreters.android import AndroidActivityInterpreter
from perception_engine.interpreters.android.semantic import AndroidSemanticReasoner
from perception_engine.interpreters.android.semantic.llm_client import OllamaClient
from perception_engine.interpreters.android.semantic.observation_builder import ObservationBuilder
from perception_engine.interpreters.android.semantic.prompt_builder import PromptBuilder

START, END = "2026-12-29T10:00:00Z", "2026-12-29T10:00:30Z"


def interpret(*signals):
    return AndroidActivityInterpreter().interpret(
        {"signals": [{"name": name, "value": value, "quality_status": "valid"} for name, value in signals]})


def module(name, *signals):
    return interpret(*signals)["observations"][name]


def evidence(observation, signal):
    return next((e for e in observation["evidence"] if e["signal"] == signal), None)


def activity(label, confidence=0.85, steps=0):
    return ("activity_recognition",
            {"activity": label, "confidence": confidence, "source": "aosp_step_detector", "step_count_window": steps})


ACCEL = ("accelerometer", [0.1, 0.2, 9.8])
STEP_SUMMARY = ("activity_summary", {"steps_count": 900, "provider_start_time": "2026-12-29T08:00:00Z",
                                     "provider_end_time": "2026-12-29T09:00:00Z"})
SLEEP = ("sleep_summary", {"duration_s": 28800, "stage_count": 5, "provider_start_time": "2026-12-28T22:00:00Z",
                           "provider_end_time": "2026-12-29T06:00:00Z"})


# -- movement ---------------------------------------------------------------

def test_walking_is_reported_even_while_motion_data_streams():
    m = module("movement", ACCEL, activity("walking", steps=35))
    assert (m["state"], m["confidence"]) == ("walking", 0.85)
    assert evidence(m, "activity_recognition")["steps"] == 35


def test_movement_anywhere_in_the_window_beats_stationary():
    assert module("movement", activity("on_foot", 0.65), activity("stationary", 0.75))["state"] == "on_foot"
    assert module("movement", activity("stationary", 0.75))["state"] == "stationary"
    assert module("movement", ("activity_recognition", "walking"))["state"] == "walking"


def test_past_step_summary_is_its_own_evidence_and_not_the_current_activity():
    m = module("movement", activity("stationary", 0.75), STEP_SUMMARY)
    assert m["state"] == "stationary"
    assert evidence(m, "activity_recognition")["latest"] == "stationary"
    assert evidence(m, "activity_summary")["steps"] == 900
    assert module("movement", STEP_SUMMARY)["state"] == "step_summary_available"


# -- sleep and rest -----------------------------------------------------------

def test_sleep_summary_from_the_watch_is_recorded():
    s = module("sleep_rest", SLEEP)
    assert (s["state"], s["confidence"]) == ("sleep_recorded", 0.8)
    assert evidence(s, "sleep_summary") == {"signal": "sleep_summary", "duration_hours": 8.0,
                                            "start": "2026-12-28T22:00:00Z", "end": "2026-12-29T06:00:00Z"}
    assert s["details"]["sleep_confirmed_by_wearable"] is True


def test_an_empty_sleep_record_is_not_sleep():
    assert module("sleep_rest", ("sleep_summary", {"duration_s": 0, "stage_count": 0}))["state"] == "unknown"


def test_rest_needs_screen_off_and_no_steps():
    off, on = ("screen_state", False), ("screen_state", True)
    assert module("sleep_rest", off, activity("stationary", 0.75))["state"] == "rest_candidate"
    assert module("sleep_rest", off, ("steps", 0))["state"] == "rest_candidate"
    assert module("sleep_rest", on, activity("stationary", 0.75))["state"] == "unknown"
    assert module("sleep_rest", off, activity("walking", steps=30))["state"] == "unknown"
    assert module("sleep_rest", off, activity("on_foot", 0.65))["state"] == "unknown"
    assert module("sleep_rest", off)["state"] == "unknown"


# -- device usage -------------------------------------------------------------

def test_usage_adds_up_values_and_leaves_out_app_hashes():
    app = {"package_hmac": "pkg_secret", "foreground_ms": 12000, "launch_count": 1}
    d = module("device_usage",
               ("app_switches", {"count": 7}), ("app_switches", {"from_category": "social", "count": 1}),
               ("screen_interaction", {"event": "unlock", "count": 4}),
               ("foreground_app_usage", {**app, "app_category": "social", "duration_s": 12.0}),
               ("foreground_app_usage", {**app, "app_category": "social", "duration_s": 3.5}),
               ("foreground_app_usage", {**app, "app_category": "maps", "duration_s": 5.0}))
    assert evidence(d, "app_switches")["count"] == 8
    assert evidence(d, "screen_interaction")["count"] == 4
    assert evidence(d, "foreground_app_usage")["seconds_by_category"] == {"social": 15.5, "maps": 5.0}
    assert "pkg_secret" not in json.dumps(d)


# -- calls and notifications ----------------------------------------------------

def call(ref="call_secret1", status="ringing", direction="incoming", **more):
    return ("call_event", {"call_ref": ref, "caller_ref": "c_secret", "detection_source": "notification",
                           "direction": direction, "status": status, "status_confidence": 1.0,
                           "started_at_unix_ms": 1000, "earlier_calls_24h": 0, "earlier_missed_24h": 0, **more})


def calls_of(observation):
    return evidence(observation, "call_event")["calls"]


def test_events_of_one_call_become_one_call_with_its_outcome():
    c = module("communication", call(), call(status="answered", answered_at_unix_ms=4000),
               call(status="answered", ended_at_unix_ms=9000, duration_ms=5000, caller_is_contact=True))
    assert c["state"] == "call_ended"
    assert calls_of(c) == [{"direction": "incoming", "status": "answered", "in_progress": False,
                            "duration_seconds": 5.0, "known_contact": True}]
    assert c["details"]["in_call_now"] is False


@pytest.mark.parametrize("signal, state", [
    (call(), "incoming_call_ringing"),
    (call(status="dialing", direction="outgoing", status_confidence=0.6), "outgoing_call_dialing"),
    (call(status="answered"), "in_call"),
    (call(status="missed", ended_at_unix_ms=2), "missed_call"),
    (call(status="declined", ended_at_unix_ms=2, status_confidence=0.5), "declined_call"),
    (call(status="dialing", direction="outgoing", ended_at_unix_ms=2, duration_ms=0), "outgoing_call_not_answered"),
])
def test_call_state_and_confidence(signal, state):
    c = module("communication", signal)
    assert (c["state"], c["confidence"]) == (state, signal[1]["status_confidence"])
    assert c["details"]["in_call_now"] is (state == "in_call")


def test_a_live_call_outranks_one_that_just_ended():
    c = module("communication", call("a", "answered"), call("b"), call("b", "missed", ended_at_unix_ms=2))
    assert c["state"] == "in_call"
    assert c["details"]["missed_calls"] == 1


def test_an_ending_is_not_undone_by_an_event_stamped_the_same_moment():
    c = module("communication", call(status="answered", ended_at_unix_ms=5, duration_ms=4), call(status="answered"))
    assert c["state"] == "call_ended"


def test_repeated_misses_and_calling_back():
    c = module("communication", call("a", "missed", ended_at_unix_ms=2, earlier_missed_24h=2),
               call("b", "declined", ended_at_unix_ms=3),
               call("c", "dialing", "outgoing", calls_back_ref="call_secret0", time_to_response_ms=51151))
    assert (c["details"]["missed_calls"], c["details"]["declined_calls"]) == (1, 1)
    assert calls_of(c)[0]["missed_from_same_caller_24h"] == 3
    assert calls_of(c)[2]["returns_unanswered_call"] is True
    assert calls_of(c)[2]["response_seconds"] == 51.2


def test_only_real_messages_count_as_communication():
    promo = ("notification_event", {"label": "promo", "category": "promo"})
    c = module("communication", promo)
    assert c["state"] == "notifications_received"
    c = module("communication", promo, ("notification_event", {"label": "message", "category": "msg"}),
               ("notification_event", {"label": "other", "category": "missed_call"}))
    assert c["state"] == "communication_related_activity"
    assert evidence(c, "notification_event") == {
        "signal": "notification_event", "count": 3, "communication_count": 2,
        "labels": {"promo": 1, "message": 1, "other": 1}}


def test_malformed_values_do_not_break_the_window():
    huge = 10 ** 400
    interpret(("steps", huge), ("heart_rate", huge), ("app_switches", {"count": huge}), ("foreground_app_usage", huge),
              ("activity_recognition", {"activity": ["x"], "confidence": huge}), ("sleep_summary", {"duration_s": "8h"}),
              ("call_event", {"call_ref": ["x"]}), ("call_event", "ringing"), ("notification_event", {"category": []}))


# -- semantic layer -------------------------------------------------------------

class LLM:
    def __init__(self):
        self.messages = []

    def generate_json(self, messages):
        self.messages.append(messages)
        current = json.loads(messages[1]["content"])["current_window"]
        result = AndroidSemanticReasoner._fallback(
            {**current, "missing_signals": []}, "No activity stated.")
        for item in result["evidence"]:
            item["observation"] = item["observation"] or "seen"
        return result


def reason(output, llm):
    reasoner = AndroidSemanticReasoner(llm_client=llm)
    result = reasoner.reason(output["observations"], window_start=START, window_end=END,
                             missing_signals=output["missing_signals"])
    return reasoner, result


def test_modules_without_data_are_unavailable_and_an_empty_window_skips_the_model():
    heartbeat = interpret(("session_heartbeat", {"seq": 1}))
    built = ObservationBuilder().build(heartbeat["observations"])
    assert built["observations"] == []
    assert len(built["unavailable_modules"]) == 7
    llm = LLM()
    reasoner, _ = reason(heartbeat, llm)
    assert llm.messages == [] and reasoner.last_reasoning_status == "not_completed"


def test_a_window_where_nothing_is_understood_skips_the_model():
    llm = LLM()
    reason(interpret(("network_connectivity", "wifi")), llm)
    assert llm.messages == []


def test_call_window_passes_the_validator_without_any_identifier_in_the_prompt():
    llm = LLM()
    output = interpret(call(), call("b", "dialing", "outgoing", calls_back_ref="call_secret0", time_to_response_ms=5),
                       activity("walking", steps=20), SLEEP, STEP_SUMMARY, ("screen_state", True))
    reasoner, result = reason(output, llm)
    assert reasoner.last_reasoning_status == "completed", result["uncertainty"]
    assert "secret" not in json.dumps(llm.messages)
    # The model is not asked to copy the list; the result still carries it.
    assert result["uncertainty"]["missing_signals"] == output["missing_signals"]


def test_identifiers_never_reach_the_prompt_even_if_an_interpreter_leaks_one():
    data = {"communication": {"state": "x", "evidence": [
        {"signal": "call_event", "caller_ref": "c_x1", "call_ref": "x1", "calls_back_ref": "x1", "package_hmac": "x1"}]}}
    assert "x1" not in json.dumps(ObservationBuilder().build(data))


def test_prompt_stays_small_with_full_history():
    output = interpret(activity("walking", steps=35), ACCEL, ("screen_state", True), call(status="answered"))
    window = ObservationBuilder().build(output["observations"], START, END, output["missing_signals"])
    size = lambda n: sum(len(m["content"]) for m in PromptBuilder().build(window, [window] * n))
    assert size(10) - size(0) < 10_000
    assert size(10) < 18_000
    user = json.loads(PromptBuilder().build(window, [window])[1]["content"])
    assert user["recent_windows"][0]["window_start"] == START
    assert user["recent_windows"][0]["observations"]["movement"]["state"] == "walking"
    assert "heart_rate" in user["current_window"]["signals_without_data"]["physiology"]


def test_ollama_request_sets_the_context_size(monkeypatch):
    sent = {}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def read(self): return b'{"message": {"content": "{}"}}'

    def urlopen(request, timeout):
        sent.update(json.loads(request.data))
        return Response()

    monkeypatch.setattr("perception_engine.interpreters.android.semantic.llm_client.urlopen", urlopen)
    OllamaClient().generate_json([])
    assert sent["options"]["num_ctx"] >= 8192
