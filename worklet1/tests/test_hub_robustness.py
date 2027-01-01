"""Hub behaviour with several phones, bad input, late data and wrong clocks."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import gzip
import json
import os
import signal
import socket
import sqlite3
import ssl
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from perception_engine.interpreters.android.semantic.android_semantic_reasoner import AndroidSemanticReasoner
from prism_sensor import discovery, server, tls
from prism_sensor.ingest import compute_completeness_metrics, validate_ingest_batch
from prism_sensor.ingest_store import IngestStore
from prism_sensor.models import SensorEvent
from prism_sensor.pipeline import SensorPipeline
from prism_sensor.window_processor import DisabledLLM, ProcessorConfig, WindowProcessor

BASE = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
BASE_MS = int(BASE.timestamp() * 1000)


def event(at=0.0, signal_name="screen_state", value=True, unit="boolean", session="s1", base=BASE, **extra):
    stamp = (base + timedelta(seconds=at)).isoformat().replace("+00:00", "Z")
    return {
        "event_id": str(uuid4()), "session_id": session, "signal_name": signal_name, "source_type": "phone",
        "event_timestamp": stamp, "received_timestamp": stamp, "value": value, "unit": unit,
        "quality_status": "valid", "permission_state": "not_required",
        "schema_version": "prism.android.ingest.v1", **extra,
    }


def batch(events, device="phone-a", session="s1", sent_at_ms=None):
    return {
        "schema_version": "prism.android.ingest.v1", "batch_id": str(uuid4()), "batch_seq": 1,
        "device_ref": device, "session_id": session,
        "sent_at_unix_ms": BASE_MS + 3_600_000 if sent_at_ms is None else sent_at_ms,
        "privacy_policy": {"policy_version": "1", "package_pseudonym_mode": "hmac_sha256_category", "raw_text_stripped": True},
        "availability_snapshot": [], "drop_stats": {"total_dropped": 0, "dropped_by_reason": {}}, "events": events,
    }


class CountingReasoner(AndroidSemanticReasoner):
    """Runs the rules only, and records which windows were sent for reasoning."""

    def __init__(self, calls, during=None):
        super().__init__(llm_client=DisabledLLM())
        self.calls, self.during = calls, during

    def reason(self, outputs, **kwargs):
        self.calls.append(kwargs["window_start"])
        if self.during:
            self.during()
        return super().reason(outputs, **kwargs) | {"overall_confidence": len(self.calls) / 100}


class Hub:
    def __init__(self, tmp_path):
        self.store = IngestStore(tmp_path / "hub.sqlite3")
        self.calls, self.during, self.now = [], None, BASE_MS + 60_000
        self.processor = WindowProcessor(
            self.store, ProcessorConfig(llm_max_lag_seconds=10**6),
            reasoner_factory=lambda _sid: CountingReasoner(self.calls, lambda: self.during and self.during()),
            clock_ms=lambda: self.now)

    def send(self, events, sent_at=60.0, **kwargs):
        body = batch(events, sent_at_ms=BASE_MS + int(sent_at * 1000), **kwargs)
        self.store.persist_batch(body, validate_ingest_batch(body), now_ms=self.now)
        return self.processor.process_session("s1")

    def starts(self):
        return [(r.window_start_ms - BASE_MS) // 1000 for r in self.store.list_window_results("s1")]


@pytest.fixture
def hub(tmp_path):
    h = Hub(tmp_path)
    yield h
    h.store.close()


@pytest.fixture
def api(tmp_path):
    store = IngestStore(tmp_path / "api.sqlite3")
    with TestClient(server.create_app(store, pairing_pin="123456")) as client:
        def pair(device):
            token = client.post("/api/v1/pair", json={"device_ref": device, "pin": "123456"}).json()["token"]
            return {"Authorization": f"Bearer {token}"}

        client.pair, client.store = pair, store
        yield client
    store.close()


# -- addresses ---------------------------------------------------------------

def fake_network(monkeypatch, host_addresses, routed, physical=()):
    class Probe:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def connect(self, _): pass
        def getsockname(self): return (routed, 0)

    monkeypatch.setattr(discovery.socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", (ip, 0)) for ip in host_addresses])
    monkeypatch.setattr(discovery.socket, "socket", lambda *a, **k: Probe())
    monkeypatch.setattr(discovery, "_physical_ipv4", lambda: list(physical))


def test_debian_loopback_is_not_offered(monkeypatch):
    fake_network(monkeypatch, ["127.0.1.1"], "192.168.1.9")
    assert discovery.get_lan_addresses() == ["192.168.1.9"]


def test_home_network_comes_before_docker_and_vpn(monkeypatch):
    fake_network(monkeypatch, ["172.17.0.1", "2405::1", "192.168.1.9"], "172.16.0.2")
    assert discovery.get_lan_addresses()[0] == "192.168.1.9"
    # A real network card wins even if its address looks like Docker's and a VPN takes the default route.
    fake_network(monkeypatch, ["192.168.122.1"], "10.8.0.2", physical=["172.20.1.5"])
    assert discovery.get_lan_addresses()[0] == "172.20.1.5"


def test_a_vpn_address_is_not_offered_next_to_a_real_network_card(monkeypatch):
    # Phones use any address they are given, and cannot reach the VPN's.
    fake_network(monkeypatch, ["127.0.1.1"], "172.16.0.2", physical=["192.168.29.208"])
    assert discovery.get_lan_addresses() == ["192.168.29.208"]


def test_only_loopback_when_offline(monkeypatch):
    fake_network(monkeypatch, ["127.0.1.1"], "127.0.0.1")
    assert discovery.get_lan_addresses() == ["127.0.0.1"]


# -- one phone never sees another's data -------------------------------------

def test_devices_are_kept_apart_even_with_the_same_session_name(api):
    a, b = api.pair("phone-a"), api.pair("phone-b")
    ea, eb, foreign = event(), event(), event(session="s2")
    api.post("/api/v1/sensor/batches", json=batch([ea, event(session="s2")]), headers=a)
    assert api.get("/api/v1/sessions/s1/windows", headers=b).json()["window_count"] == 0
    # Both phones use the fixed session name "manual_checkin", so neither may be refused.
    # The event below names another phone's session inside a batch for its own.
    sent = api.post("/api/v1/sensor/batches", json=batch([eb, foreign], device="phone-b"), headers=b)
    assert sorted(sent.json()["acked_event_ids"]) == sorted([eb["event_id"], foreign["event_id"]])

    def seen(headers, session):
        body = api.get(f"/api/v1/sessions/{session}/windows", headers=headers).json()
        assert body["session_id"] == session
        assert all(w["session_id"] == session for w in body["windows"])
        return [s["event_id"] for w in body["windows"] for s in w["signals"]]

    assert seen(a, "s1") == [ea["event_id"]]
    assert seen(b, "s1") == [eb["event_id"]]
    assert seen(b, "s2") == [foreign["event_id"]]
    assert foreign["event_id"] not in seen(a, "s2")


def test_results_and_latest_belong_to_the_device_and_keep_its_session_name(api):
    a, b = api.pair("phone-a"), api.pair("phone-b")
    old = datetime.now(timezone.utc) - timedelta(minutes=10)
    now_ms = int(time.time() * 1000)
    for headers, device in ((a, "phone-a"), (b, "phone-b")):
        api.post("/api/v1/sensor/batches", headers=headers,
                 json=batch([event(base=old), event(120, base=old)], device=device, sent_at_ms=now_ms))
    deadline = time.monotonic() + 5
    while api.get("/api/v1/sessions/s1/latest", headers=b).status_code == 204 and time.monotonic() < deadline:
        time.sleep(0.05)
    latest = api.get("/api/v1/sessions/s1/latest", headers=b).json()
    assert latest["session_id"] == "s1"
    results = api.get("/api/v1/sessions/s1/results", headers=b).json()
    assert results["session_id"] == "s1" and len(results["results"]) == 1
    assert api.get("/api/v1/sessions/s1/latest", headers=api.pair("phone-c")).status_code == 204


def test_sessions_from_an_older_database_stay_with_their_phone(tmp_path):
    path = tmp_path / "old.sqlite3"
    IngestStore(path).close()
    con = sqlite3.connect(path)
    con.execute("DROP TABLE device_sessions")
    con.execute("DROP TABLE late_marks")
    con.execute("ALTER TABLE session_progress DROP COLUMN clock_limit_ms")
    con.execute("INSERT INTO ingested_batches VALUES ('b1', 'phone-a', 's1', 1, 1, 1, 0)")
    con.execute("INSERT INTO session_progress VALUES ('s1', 5, 5, 0)")
    con.commit()
    con.close()
    store = IngestStore(path)
    assert store.claim_session("phone-a", "s1") == "s1"
    assert store.claim_session("phone-b", "s1") != "s1"
    assert store.get_session_progress("s1").watermark_ms == 5
    store.close()


# -- late data ---------------------------------------------------------------

def test_late_data_updates_saved_windows_without_reasoning_again(hub):
    hub.send([event(1), event(31), event(100)], sent_at=100)
    assert hub.starts() == [0, 30]
    before = hub.store.list_window_results("s1")
    calls = list(hub.calls)

    emitted = []
    hub.processor.add_listener(lambda _sid, row: emitted.append(row.window_start_ms))
    hub.send([event(5, "heart_rate", 71, "bpm")], sent_at=110)

    after = hub.store.list_window_results("s1")
    assert [s["name"] for s in after[0].sensor_payload["signals"]] == ["heart_rate", "screen_state"]
    assert after[0].event_count == 2
    assert after[0].semantic == before[0].semantic
    assert after[1] == before[1]
    assert hub.calls == calls
    assert emitted == [], "the live card must not jump back to an older window"
    assert hub.store.get_session_progress("s1").late_event_count == 1

    # Nothing new arrived, so nothing is computed again.
    hub.now += 1_000
    hub.processor.process_session("s1")
    assert hub.store.list_window_results("s1") == after


def test_late_data_for_a_window_that_was_never_saved(hub):
    hub.send([event(1), event(61), event(130)], sent_at=130)
    calls = list(hub.calls)
    hub.send([event(35, "heart_rate", 71, "bpm")], sent_at=140)
    assert hub.starts() == [0, 30, 60]
    assert hub.store.list_window_results("s1")[1].reasoning_status == "skipped_backlog"
    assert hub.calls == calls


def test_very_old_data_is_stored_but_not_reprocessed(hub):
    hub.send([event(1), event(100)], sent_at=100)
    hub.send([event(-3600, "heart_rate", 71, "bpm"), event(4 * 3600)], sent_at=4 * 3600)
    assert hub.starts()[0] == 0, "before the recording began"
    before = hub.store.list_window_results("s1")[0]
    hub.send([event(2)], sent_at=4 * 3600)
    assert hub.store.list_window_results("s1")[0] == before
    assert len(hub.store.load_session_events("s1")) == 5


def test_an_event_arriving_during_reasoning_is_counted_and_added(hub):
    late = event(3)

    def arrive():
        hub.during = None
        body = batch([late], sent_at_ms=BASE_MS + 100_000)
        hub.store.persist_batch(body, validate_ingest_batch(body), now_ms=hub.now)

    hub.during = arrive
    hub.send([event(1), event(100)], sent_at=100)
    hub.processor.process_session("s1")
    assert hub.store.list_window_results("s1")[0].event_count == 2
    assert hub.store.get_session_progress("s1").late_event_count == 1
    assert len(hub.calls) == 1


# -- wrong clocks ------------------------------------------------------------

def test_a_future_event_does_not_stop_the_session(hub):
    hub.send([event(1), event(86_400)], sent_at=2)
    hub.now += 600_000  # idle closes everything, but not tomorrow's window
    hub.processor.process_session("s1")
    assert hub.starts() == [0]
    hub.send([event(t) for t in range(40, 200, 10)], sent_at=200)
    assert hub.starts() == [0, 30, 60, 90, 120]
    assert hub.store.get_session_progress("s1").late_event_count == 0
    assert hub.processor.pending_windows("s1") == 2


def test_a_session_recovers_after_the_phone_clock_is_corrected(hub):
    ahead = 86_400
    hub.send([event(ahead + t) for t in (0, 40, 80)], sent_at=ahead + 80)
    assert hub.starts() == [ahead]  # a phone whose clock is simply ahead still works
    hub.send([event(t) for t in (100, 130, 200)], sent_at=200)
    assert hub.starts() == [90, 120, ahead]
    assert hub.store.latest_window_result("s1").window_start_ms == BASE_MS + 120_000


def test_an_event_just_before_a_window_stays_in_its_own_window(hub):
    edge = event(29.9997)
    hub.send([event(1), edge, *(event(30 + i / 10) for i in range(50)), event(100)], sent_at=100)
    rows = hub.store.list_window_results("s1")
    assert [r.event_count for r in rows] == [2, 50]
    assert [len(r.sensor_payload["signals"]) for r in rows] == [2, 50]


# -- bad input ---------------------------------------------------------------

def test_one_bad_event_does_not_reject_the_others(api):
    a = api.pair("phone-a")
    good = [event(i) for i in range(5)]
    bad = [
        event(signal_name=""), event(event_timestamp="not a time"), event(value={"notification_title": "x"}),
        event(sampling_rate_hz=10**400), event(event_timestamp="0001-01-01T00:00:00+05:00"),
    ]
    res = api.post("/api/v1/sensor/batches", json=batch([*good, *bad]), headers=a)
    assert res.status_code == 200
    assert res.json()["acked_event_ids"] == [e["event_id"] for e in good]
    assert sorted(res.json()["rejected_event_ids"]) == sorted(e["event_id"] for e in bad)
    with pytest.raises(ValueError):  # offline conversion stays strict
        validate_ingest_batch(batch(bad[:1]))


def test_bad_batches_get_a_client_error(api):
    a = api.pair("phone-a") | {"Content-Encoding": "gzip"}
    url = "/api/v1/sensor/batches"
    packed = gzip.compress(json.dumps(batch([event()])).encode())
    corrupt = packed[:20] + bytes(b ^ 0xFF for b in packed[20:40]) + packed[40:]
    for body in (packed[:-20], corrupt, b"", b"nope"):
        assert api.post(url, content=body, headers=a).status_code == 400, body[:4]
    assert api.post(url, content=packed, headers=a).status_code == 200
    plain = {"Authorization": a["Authorization"]}
    for text in ('{"a": ' + "9" * 5000 + "}", "[" * 200_000):
        assert api.post(url, content=text, headers=plain).status_code == 400
    assert api.post(url, json=batch([event()]) | {"batch_seq": 10**30}, headers=plain).status_code == 422


def test_unpacking_stops_at_the_size_limit(monkeypatch):
    monkeypatch.setattr(server, "MAX_DECOMPRESSED_BYTES", 1000)
    assert server.gunzip_limited(gzip.compress(b"x" * 1000)) == b"x" * 1000
    assert server.gunzip_limited(gzip.compress(b"a") + gzip.compress(b"b")) == b"ab"
    with pytest.raises(server.HTTPException) as err:
        server.gunzip_limited(gzip.compress(b"x" * 1001))
    assert err.value.status_code == 413


def test_huge_numbers_and_zero_windows_do_not_break_reading(api):
    a = api.pair("phone-a")
    values = [event(value=10**400, signal_name="steps", unit="count"),
              event(signal_name="drop_report", value={"dropped_count": "many"}, unit="report")]
    assert len(api.post("/api/v1/sensor/batches", json=batch(values), headers=a).json()["acked_event_ids"]) == 2
    for path in ("windows", "completeness"):
        assert api.get(f"/api/v1/sessions/s1/{path}", headers=a).status_code == 200
        assert api.get(f"/api/v1/sessions/s1/{path}?window_seconds=0", headers=a).status_code == 422


def test_pairing_pin_cannot_be_guessed(api, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])

    def pair(pin):
        return api.post("/api/v1/pair", json={"device_ref": "x", "pin": pin}).status_code

    assert pair("१२३४५६") == 403
    assert [pair("000000") for _ in range(4)] == [403] * 4
    assert pair("123456") == 429
    clock[0] += server.PIN_LOCKOUT_SECONDS + 1
    assert pair("123456") == 200
    assert pair("123456") == 200


# -- meaning of the payload --------------------------------------------------

@pytest.mark.parametrize("states, expected", [
    (["not_required"], "granted"), (["granted", "not_required"], "granted"), (["denied", "not_required"], "partially_granted"),
    (["denied"], "denied"), (["restricted"], "restricted"), (["denied", "restricted"], "denied"),
    (["granted", "denied"], "partially_granted"), (["granted", "unknown"], "unknown"),
])
def test_permission_summary(states, expected):
    events = [SensorEvent.from_dict(event(i, permission_state=s)) for i, s in enumerate(states)]
    assert SensorPipeline().process(events)[0]["availability"]["permission_state"] == expected


def test_completeness_target_needs_availability_information():
    windows = SensorPipeline().process([SensorEvent.from_dict(event())])
    report = compute_completeness_metrics(windows)
    assert report.availability_accounting_pct == 0
    assert not report.meets_80pct_target


def test_calls_and_notifications_reach_the_window_unchanged(hub):
    def call(at, ref, status, **extra):
        value = {
            "call_ref": ref, "detection_source": "call_log", "direction": "incoming", "status": status,
            "status_confidence": 1.0, "caller_ref": "c_1", "caller_is_contact": True, "earlier_calls_24h": 2,
            "earlier_missed_24h": 1, "started_at_unix_ms": BASE_MS, **extra}
        return event(at, "call_event", value, "event", metadata={"package_hmac": "pkg_1"})

    sent = [
        call(1, "call_a", "ringing"), call(3, "call_a", "answered", answered_at_unix_ms=BASE_MS + 3000),
        call(9, "call_a", "answered", ended_at_unix_ms=BASE_MS + 9000, duration_ms=6000),
        call(12, "call_b", "ringing"), call(20, "call_b", "missed", ended_at_unix_ms=BASE_MS + 20_000, duration_ms=0),
        event(22, "notification_event", {"label": "message", "category": "msg"}, "event"),
        event(23, "notification_event", {"label": "other", "category": None}, "event"),
        event(24, "call_event", "not a call", "event"),
    ]
    hub.send([*sent, event(100)], sent_at=100)
    payload = hub.store.list_window_results("s1")[0].sensor_payload
    got = {s["event_id"]: s for s in payload["signals"]}
    assert all(got[e["event_id"]]["value"] == e["value"] for e in sent)
    assert got[sent[0]["event_id"]]["metadata"] == {"package_hmac": "pkg_1"}
    assert got[sent[-1]["event_id"]]["quality_status"] == "invalid"
    features = {f["name"]: f["value"] for f in payload["derived_features"]}
    assert features["call_count"] == 2
    assert features["missed_call_count"] == 1
    assert features["call_duration_s"] == 6
    assert features["notification_event_count"] == 2


# -- running the real program ------------------------------------------------

def test_certificate_is_renewed_with_the_same_pin(tmp_path, monkeypatch):
    first = tls.ensure_tls_identity(tmp_path)
    old = first.cert_path.read_bytes()
    assert tls.ensure_tls_identity(tmp_path).cert_path.read_bytes() == old
    monkeypatch.setattr(tls, "RENEW_BEFORE_DAYS", 400)
    renewed = tls.ensure_tls_identity(tmp_path)
    assert renewed.cert_path.read_bytes() != old
    assert renewed.spki_sha256_b64 == first.spki_sha256_b64
    assert stat.S_IMODE(os.stat(first.key_path).st_mode) == 0o600


def test_database_is_private(tmp_path):
    store = IngestStore(tmp_path / "x.sqlite3")
    assert stat.S_IMODE(os.stat(store.db_path).st_mode) == 0o600
    store.close()


def test_ctrl_c_stops_the_hub_during_a_stream_and_a_slow_model(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    model = socket.create_server(("127.0.0.1", 0))  # accepts a request and never answers
    asked = threading.Event()
    held = []

    def accept():
        try:
            held.append(model.accept())
            asked.set()
        except OSError:
            pass

    threading.Thread(target=accept, daemon=True).start()
    log = open(tmp_path / "log", "w")
    hub = subprocess.Popen(
        [sys.executable, "-m", "prism_sensor.server", "--host", "127.0.0.1", "--port", str(port), "--pin", "123456",
         "--no-mdns", "--reasoning", "full", "--data-dir", str(tmp_path / "data"), "--ollama-url", f"http://127.0.0.1:{model.getsockname()[1]}"],
        stdout=log, stderr=log)
    context = ssl._create_unverified_context()

    def call(path, body=None, token=""):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"https://127.0.0.1:{port}/api/v1/{path}", data,
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        return urllib.request.urlopen(req, context=context, timeout=10)

    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                call("health").close()
                break
            except OSError:
                assert time.monotonic() < deadline and hub.poll() is None
                time.sleep(0.1)
        token = json.load(call("pair", {"device_ref": "phone-a", "pin": "123456"}))["token"]
        old = datetime.now(timezone.utc) - timedelta(seconds=150)
        call("sensor/batches", batch([event(base=old), event(100, base=old)], sent_at_ms=int(time.time() * 1000)), token).close()
        stream = call("sessions/s1/stream", token=token)
        assert asked.wait(10)
        hub.send_signal(signal.SIGINT)
        started = time.monotonic()
        hub.wait(timeout=10)
        assert time.monotonic() - started < 8
        stream.close()
    finally:
        if hub.poll() is None:
            hub.kill()
            hub.wait()
        model.close()
        for conn, _ in held:
            conn.close()
        log.close()


def call_event(at, status, ref="call-1", **extra):
    return event(at, "call_event", {"call_ref": ref, "direction": "incoming", "status": status, "status_confidence": 1.0, **extra}, "event")


def observations(hub, *events, until):
    """What the interpreters saw per window, with a heartbeat in each so that it exists."""
    beats = [event(at, "session_heartbeat", {"seq": at}, "heartbeat") for at in range(1, until, 30)]
    hub.send([*events, *beats], sent_at=until)
    hub.now += 3_600_000  # idle, so the last window closes too
    hub.processor.process_session("s1")
    rows = hub.store.list_window_results("s1", limit=500)
    return [row.sensor_payload["interpretation"]["observations"] for row in rows]


def test_a_call_and_the_screen_state_last_until_they_change(hub):
    seen = observations(
        hub, event(2, value=False), call_event(5, "ringing"), call_event(10, "answered"),
        call_event(100, "answered", ended_at_unix_ms=1, duration_ms=90_000), until=180)
    assert [o["communication"]["state"] for o in seen] == ["in_call"] * 3 + ["call_ended"] + ["unknown"] * 2
    assert seen[4]["communication"]["status"] == "unavailable"
    assert {o["device_usage"]["state"] for o in seen} == {"screen_inactive"}


def test_a_call_whose_ending_never_arrived_is_not_reported_forever(hub):
    seen = observations(hub, call_event(5, "answered"), until=3 * 3600)
    in_call = [o["communication"]["state"] == "in_call" for o in seen]
    assert in_call[100] and not any(in_call[241:])
