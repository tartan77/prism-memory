"""Worklet 1 -> Worklet 2 -> Worklet 3 stand-in, through Worklet 1's real hub."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "worklet1" / "src"))
# The hub server and pipeline do not need zeroconf (only optional LAN discovery does),
# so these integration tests must run in the ordinary test environment.
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from prism_memory.integration import run_demo as demo
from prism_memory.integration.w1_bridge import W1Bridge
from prism_memory.integration.w3_standin import decide
from prism_memory.storage.store import Store
from prism_memory.worklet2.persona_store import PersonaStore
from prism_memory.worklet2.pipeline import Worklet2
from prism_sensor.ingest_store import IngestStore
from prism_sensor.server import create_app

T = demo.T0


@pytest.fixture
def world(tmp_path):
    hub_store, memory = IngestStore(tmp_path / "hub.sqlite3"), Store(":memory:")
    engine = Worklet2(PersonaStore(memory))
    demo.person(engine, "u")
    with TestClient(create_app(hub_store, pairing_pin="123456")) as hub:
        yield engine, demo.Phone(hub, "phone"), W1Bridge(engine, "u")
    hub_store.close()
    memory.close()


def only(steps):
    assert len(steps) == 1
    return steps[0]["result"]["decision"]


def test_works_with_nothing_but_the_call(world):
    engine, phone, bridge = world
    d = only(bridge.feed(phone.send(demo.call(T, "a", "ringing"))))
    assert d["prediction"]["action_status"] == "abstained"
    action = decide(d["claim"], d["prediction"], d["decision_brief"]["options"])
    assert action["level"] == "R0" and action["offer"] is None


def test_decline_then_call_back_is_learned_as_defer(world):
    engine, phone, bridge = world
    only(bridge.feed(phone.send(demo.checkin(T - demo.MIN), demo.call(T, "a", "ringing"))))
    bridge.feed(phone.send(demo.call(T + 20_000, "a", "declined"),
                           demo.call(T + 5 * demo.MIN, "a-back", "dialing", direction="outgoing", calls_back_ref="a")))
    engine.settle("u", T + 40 * demo.MIN)
    d = only(bridge.feed(phone.send(demo.checkin(T + demo.DAY), demo.call(T + demo.DAY, "b", "ringing"))))
    assert max(d["prediction"]["user_actions"], key=lambda a: a["p"])["action"] == "defer_call"


def test_do_not_disturb_counts_as_busy_even_when_sitting_still(world):
    engine, phone, bridge = world
    still = ("activity_recognition", T - 10_000, {"activity": "stationary", "confidence": 0.75})
    d = only(bridge.feed(phone.send(still, ("dnd_state", T - 5000, True), ("ringer_mode", T - 4000, "silent"),
                                    demo.call(T, "a", "ringing"))))
    assert d["claim"]["user_state"]["availability"] == "do_not_disturb"
    assert d["claim"]["user_state"]["ringer_mode"] == "silent"


def test_stale_context_is_not_used(world):
    engine, phone, bridge = world
    steps = bridge.feed(phone.send(demo.checkin(T - 3 * 3_600_000), demo.call(T, "a", "ringing")))
    handoff = steps[0]["handoff"]
    assert "user_context" not in handoff
    assert {"signal_name": "stress", "checked_at_unix_ms": T, "availability": "SIGNAL_AVAILABILITY_MISSING"} in handoff["signal_status"]


def test_call_history_is_imported_once_and_predicts_on_the_first_call(world):
    engine, phone, bridge = world
    entries = [{"caller_ref": demo.RAVI, "caller_is_contact": True, "direction": "incoming", "status": "answered",
                "started_at_unix_ms": T - i * demo.DAY} for i in range(1, 6)]
    bridge.feed(phone.send(("call_history", T - demo.MIN, {"entries": entries})))
    assert bridge.import_history({"entries": entries}, T - demo.MIN)["calls_read"] == 5
    assert len(engine.store.rows("u", "record_type='episode'")) == 5
    d = only(bridge.feed(phone.send(demo.call(T, "a", "ringing"))))
    assert d["prediction"]["action_status"] == "predicted"


def test_hidden_number(world):
    engine, phone, bridge = world
    event = ("call_event", T, {"call_ref": "a", "direction": "incoming", "status": "ringing", "status_confidence": 0.8})
    d = only(bridge.feed(phone.send(event)))
    assert d["claim"]["sender"]["resolution_status"] == "unresolved"


def test_demo_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_demo", "--out", str(tmp_path)])
    demo.main()
    assert "one tap: defer_call" in capsys.readouterr().out
    assert (tmp_path / "claim.json").exists()


def test_live_runner_reads_the_hub_database(tmp_path):
    from prism_memory.integration import live
    hub_store, memory = IngestStore(tmp_path / "hub.sqlite3"), Store(":memory:")
    engine = Worklet2(PersonaStore(memory))
    demo.person(engine, "u")
    with TestClient(create_app(hub_store, pairing_pin="123456")) as hub:
        demo.Phone(hub, "phone").send(demo.call(T, "a", "ringing"))
    bridge = W1Bridge(engine, "u")
    assert "R0" in live.once(hub_store, bridge, T + 1000)[0]
    assert live.once(hub_store, bridge, T + 2000) == []
    hub_store.close()
    memory.close()

# ---------------------------------------------------------------- call detail, caller ID, W3, ask, API

def test_worklet1_call_detail_reaches_worklet2_urgency(world):
    engine, phone, bridge = world
    event = demo.call(T, "a", "ringing", earlier_calls_24h=3, earlier_missed_24h=2,
                      started_at_unix_ms=T, detection_source="call_log")
    steps = bridge.feed(phone.send(event))
    handoff = steps[0]["handoff"]
    call = next(o["call_event"] for o in handoff["observations"] if "call_event" in o)
    assert call["earlier_calls_24h"] == 3 and call["earlier_missed_24h"] == 2
    assert call["detection_source"] == "call_log"
    assert steps[0]["result"]["decision"]["claim"]["claim_support"]["urgency"] == "high"


def test_answered_duration_and_fast_callback_are_outcome_detail(world):
    engine, phone, bridge = world
    bridge.feed(phone.send(demo.checkin(T - demo.MIN), demo.call(T, "a", "ringing")))
    bridge.feed(phone.send(
        demo.call(T + 5_000, "a", "answered", answered_at_unix_ms=T + 5_000, duration_ms=30_000),
        demo.call(T + 6_000, "a", "ended", ended_at_unix_ms=T + 35_000, duration_ms=30_000),
    ))
    engine.settle("u", T + demo.MIN)
    with engine.store.lock:
        labels = {r["what"] for r in engine.store.db.execute("SELECT what FROM w2_outcomes WHERE subject_ref='u'")}
    assert "answered_short" in labels

    bridge.feed(phone.send(demo.checkin(T + demo.MIN), demo.call(T + demo.MIN, "b", "ringing")))
    bridge.feed(phone.send(
        demo.call(T + demo.MIN + 20_000, "b", "declined"),
        demo.call(T + demo.MIN + 2 * demo.MIN, "b-back", "dialing", direction="outgoing", calls_back_ref="b",
                  time_to_response_ms=90_000),
    ))
    engine.settle("u", T + 40 * demo.MIN)
    with engine.store.lock:
        labels = {r["what"] for r in engine.store.db.execute("SELECT what FROM w2_outcomes WHERE subject_ref='u'")}
    assert "called_back_fast" in labels


def test_worklet1_accepts_dnd_ringer_and_history_events(world):
    engine, phone, bridge = world
    windows = phone.send(("dnd_state", T - 2000, True), ("ringer_mode", T - 1000, "vibrate"),
                         ("call_history", T - 500, {"entries": [
                             {"caller_ref": demo.RAVI, "direction": "incoming", "status": "answered",
                              "started_at_unix_ms": T - demo.DAY}]}))
    names = {f["name"] for w in windows for f in w["derived_features"]}
    assert {"dnd_state", "ringer_mode", "call_history_count"} <= names
    from prism_sensor.models import PermissionState, SensorEvent, SourceType
    from prism_sensor.pipeline import QualityStatus, validate_event
    from datetime import datetime, timezone
    when = datetime.fromtimestamp(T / 1000, timezone.utc)
    bad = SensorEvent("p", "ringer_mode", SourceType.PHONE, when, "loud", "event",
                      permission_state=PermissionState.GRANTED, received_timestamp=when, event_id="bad")
    assert validate_event(bad) == QualityStatus.INVALID


def test_caller_id_normalises_names_and_accepts_stable_keys():
    from prism_memory.integration.caller_id import caller_id, normalize_caller_name
    assert normalize_caller_name("  Alice   Smith ") == "alice smith"
    assert caller_id({"caller_ref": "c_ok"}) == "c_ok"
    assert caller_id({"name": "Alice Smith"}, {"alice smith": "c_existing"}) == "c_existing"
    assert caller_id({"caller_key": "contact_row_42"}) == "contact_row_42"
    assert caller_id({"name": "New Name"}) is None


def test_w3_adapter_validates_and_falls_back(monkeypatch):
    from prism_memory.integration import w3_adapter
    claim = {"claim_id": "claim_1", "event": {"event_id": "evt_1"},
             "sender": {"number_verification": "unknown"}, "claim": {"sensitivity_flags": {}}}
    prediction = {"action_status": "predicted", "user_actions": [{"action": "decline_call", "p": 0.8}]}
    options = [{"option": "decline_call", "draft": None}]
    adapter = w3_adapter.HttpW3("http://example.invalid", timeout=0.01)

    class Resp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self, n):
            return b'{"event_id":"evt_1","level":"R1","offer":{"option":"decline_call"},"why":"changed"}'

    monkeypatch.setattr(w3_adapter.urllib.request, "urlopen", lambda *a, **k: Resp())
    out = adapter(claim, prediction, options)
    assert out["by"] == "worklet3" and out["authorization"] == "not_determined_by_memory"
    assert out["offer"]["option"] == "decline_call"

    def boom(*a, **k):
        raise OSError("down")
    monkeypatch.setattr(w3_adapter.urllib.request, "urlopen", boom)
    out = adapter(claim, prediction, options)
    assert out["by"] == "worklet3_standin" and out["fallback_reason"] == "OSError"
    assert out["authorization"] == "not_determined_by_memory"


def _strong_habit_world(tmp_path):
    from prism_memory.integration.ask import pending_asks, answer_ask
    hub_store, memory = IngestStore(tmp_path / "hub.sqlite3"), Store(":memory:")
    engine = Worklet2(PersonaStore(memory))
    demo.person(engine, "u")
    with TestClient(create_app(hub_store, pairing_pin="123456")) as hub:
        phone = demo.Phone(hub, "phone")
        bridge = W1Bridge(engine, "u")
        past = [{"caller_ref": demo.RAVI, "caller_is_contact": True, "direction": "incoming",
                 "status": "declined", "started_at_unix_ms": T - i * demo.DAY} for i in range(1, 6)]
        bridge.feed(phone.send(("call_history", T - demo.MIN, {"entries": past})))
        for i in range(3):
            at = T + i * demo.DAY
            bridge.feed(phone.send(demo.call(at, f"h{i}", "ringing")))
            bridge.feed(phone.send(demo.call(at + 15_000, f"h{i}", "answered", answered_at_unix_ms=at + 15_000,
                                            duration_ms=30_000)))
            engine.settle("u", at + 60_000)
        asks = pending_asks(engine, "u", T + 2 * demo.DAY + 2 * demo.MIN)
    return engine, asks, pending_asks, answer_ask, hub_store, memory


def test_joined_ask_yes_promotes_and_does_not_reask(tmp_path):
    engine, asks, pending_asks, answer_ask, hub_store, memory = _strong_habit_world(tmp_path)
    try:
        assert len(asks) == 1 and "Has something changed?" in asks[0]["prompt"]
        ask = asks[0]
        out = answer_ask(engine, "u", ask["contact_ref"], ask["action"], "yes", T + 2 * demo.DAY + 3 * demo.MIN,
                         activity=ask["engagement"])
        assert out["meaning"] == "new behaviour has priority"
        assert pending_asks(engine, "u", T + 2 * demo.DAY + 4 * demo.MIN) == []
        with engine.store.lock:
            pref = engine.store.rows("u", "record_type='value_preference'")
        assert any("changed_behaviour" in r["record"] for r in pref)
    finally:
        hub_store.close()
        memory.close()


def test_joined_ask_no_excludes_repeats(tmp_path):
    engine, asks, pending_asks, answer_ask, hub_store, memory = _strong_habit_world(tmp_path)
    try:
        ask = asks[0]
        out = answer_ask(engine, "u", ask["contact_ref"], ask["action"], "no", T + 2 * demo.DAY + 3 * demo.MIN,
                         activity=ask["engagement"])
        assert out["meaning"].startswith("keep the old habit")
        assert out["effect"]["excluded"] >= 1
        assert pending_asks(engine, "u", T + 2 * demo.DAY + 4 * demo.MIN) == []
    finally:
        hub_store.close()
        memory.close()


def test_integration_api_replay_and_page():
    from fastapi.testclient import TestClient
    from prism_memory.integration.api import create_app
    client = TestClient(create_app())
    page = client.get("/")
    assert page.status_code == 200 and "Worklet 1" in page.text
    res = client.get("/api/integration/replay")
    assert res.status_code == 200
    doc = res.json()
    assert doc["mode"] == "replay" and doc["data_origin"] == "synthetic"
    first = next(s for s in doc["steps"] if s.get("w2_claim"))
    assert first["w1_signals"] and first["w2_prediction"] and first["w3_action"]
    assert first["w3_action"]["authorization"] == "not_determined_by_memory"
    assert any(s["step_id"] == "outcome" for s in doc["steps"])

def test_joined_ask_is_not_shown_for_normal_repeats(tmp_path):
    from prism_memory.integration.ask import pending_asks
    hub_store, memory = IngestStore(tmp_path / "hub.sqlite3"), Store(":memory:")
    engine = Worklet2(PersonaStore(memory))
    demo.person(engine, "u")
    try:
        with TestClient(create_app(hub_store, pairing_pin="123456")) as hub:
            phone = demo.Phone(hub, "phone")
            bridge = W1Bridge(engine, "u")
            for i in range(6):
                at = T + i * demo.DAY
                bridge.feed(phone.send(demo.call(at, f"n{i}", "ringing")))
                bridge.feed(phone.send(demo.call(at + 15_000, f"n{i}", "answered", answered_at_unix_ms=at + 15_000,
                                                duration_ms=30_000)))
                engine.settle("u", at + 60_000)
            assert pending_asks(engine, "u", T + 5 * demo.DAY + 2 * demo.MIN) == []
    finally:
        hub_store.close()
        memory.close()
