"""The suggestion rules, and that the phone receives what they say."""
import pytest

from prism_sensor.suggestions import suggest
from prism_sensor.window_processor import summarize_result
from test_hub_robustness import BASE_MS, call_event, event, hub  # noqa: F401 (hub is a fixture)

MINUTE = 60_000
NOW = 100 * 3_600_000


def window(movement="stationary", screen="screen_active", calls="unknown", **seconds):
    return {"interpretation": {"observations": {
        "movement": {"state": movement, "confidence": 0.8},
        "communication": {"state": calls, "confidence": 1.0},
        "device_usage": {"state": screen, "confidence": 0.7, "evidence": [
            {"signal": "foreground_app_usage", "seconds_by_category": seconds}]}}}}


def call(status, minutes_ago, who="a", contact=True, direction="incoming", **extra):
    at = NOW - minutes_ago * MINUTE
    return {"call_ref": f"{who}{minutes_ago}", "caller_ref": who, "status": status, "direction": direction,
            "caller_is_contact": contact, "started_at_unix_ms": at, "status_confidence": 0.9, **extra}


def kinds(*windows, calls=()):
    return [s["kind"] for s in suggest(list(windows) or [window()], list(calls), NOW)]


@pytest.mark.parametrize("calls, expected", [
    ([call("missed", 5)], ["call_back"]),
    ([call("missed", 5, contact=False)], []),
    ([call("missed", 5, contact=None)], []),
    ([call("missed", 130)], []),
    ([call("missed", 5), call("dialing", 2, direction="outgoing")], []),
    ([call("missed", 5), call("answered", 2)], []),
    ([call("answered", 9), call("missed", 5)], ["call_back"]),
    ([call("missed", 5), call("answered", 2, who="b")], ["call_back"]),
    ([call("missed", 9), call("missed", 5)], ["call_back"]),
    ([call("missed", 300), call("missed", 9), call("missed", 5)], ["repeated_calls"]),
    ([call("missed", 9), call("missed", 8), call("answered", 7), call("missed", 5)], ["call_back"]),
    ([call("missed", m, contact=False) for m in (9, 7, 5)], ["repeated_calls"]),
    ([], []),
])
def test_calls_to_return(calls, expected):
    assert kinds(calls=calls) == expected


def test_no_advice_about_calls_or_breaks_during_a_call():
    assert kinds(*[window(calls="in_call", social=30.0)] * 40, calls=[call("missed", 5)]) == []


def test_a_strangers_repeated_calls_are_a_weaker_guess():
    known, stranger = (suggest([window()], [call("missed", m, contact=c) for m in (9, 7, 5)], NOW)[0] for c in (True, False))
    assert known["text"] == "A saved contact called 3 times. It may be urgent."
    assert stranger["confidence"] < known["confidence"]


def test_look_up_after_a_minute_of_walking_with_the_screen_on():
    walking = window("walking")
    assert kinds(walking) == [] and kinds(window(), walking) == []
    assert kinds(walking, walking) == ["look_up"]
    assert kinds(walking, window("walking", "screen_inactive")) == []
    assert kinds(window("on_foot"), window("on_foot")) == []


def test_a_break_after_fifteen_minutes_of_leisure_apps():
    assert kinds(*[window(social=20.0, games=10.0)] * 30) == ["take_a_break"]
    assert kinds(*[window(social=30.0)] * 29) == []
    assert kinds(*[window(productivity=30.0)] * 40) == []
    assert kinds(*[window(social=30.0)] * 35, window(productivity=30.0)) == []


def test_missing_data_gives_no_advice():
    assert suggest([{}], [{}], NOW) == []


def missed(at):
    ended = BASE_MS + int(at * 1000)
    return call_event(at, "missed", caller_ref="a", caller_is_contact=True, started_at_unix_ms=ended - 5000, ended_at_unix_ms=ended)


def test_the_phone_gets_the_suggestion_until_the_call_is_returned_in_another_recording(hub):  # noqa: F811
    hub.now = BASE_MS + 120_000
    hub.send([missed(5), event(35), event(100)])
    row = hub.store.latest_window_result("s1")
    assert [s["kind"] for s in summarize_result(row, 0)["suggestions"]] == ["call_back"]

    back = call_event(125, "dialing", ref="call-2", caller_ref="a", started_at_unix_ms=BASE_MS + 125_000) | {
        "direction": "outgoing", "session_id": "s2"}
    back["value"]["direction"] = "outgoing"
    del back["direction"]
    hub.now = BASE_MS + 240_000
    hub.send([back], session="s2")
    hub.send([event(130), event(200)])
    row = hub.store.latest_window_result("s1")
    assert row.window_start_ms == BASE_MS + 120_000
    assert summarize_result(row, 0)["suggestions"] == []


def test_old_data_gives_no_advice(hub):  # noqa: F811
    hub.processor.config.llm_max_lag_seconds = 300
    hub.now = BASE_MS + 3_600_000
    hub.send([missed(5), event(35), event(100)])
    assert all(row.sensor_payload["suggestions"] == [] for row in hub.store.list_window_results("s1"))
