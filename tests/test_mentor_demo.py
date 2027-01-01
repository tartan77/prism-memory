"""End-to-end checks of the mentor demo: ring, say what you did, ring again, restart, one bad day, two Rahuls."""
import pytest
from fastapi.testclient import TestClient

from prism_memory.worklet2.mentor_demo import NUMBERS, ROLES, USERS, create_demo_app

SNEHA = {"user_id": "aarav", "ref": "c_school", "kind": "call", "activity": "meeting", "attempts": 1}


def client(path):
    app = create_demo_app(path)
    return TestClient(app), app.state.demo


def post(c, url, body):
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_every_caller_gets_the_same_level_everywhere(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        levels = [(r[0], r[2]) for r in ROLES] + [(n[0], n[3]) for n in NUMBERS]
        for user in USERS:
            for ref, level in levels:
                r = post(c, "/api/event", {"user_id": user, "ref": ref, "kind": "call", "activity": "free", "attempts": 1})
                assert r["contact"]["level"] == level == r["memory_level"]["level"], (user, ref)
                assert r["predicted"], (user, ref)
    finally:
        demo.store.close()


def test_correction_changes_the_next_prediction_and_survives_restart(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    first = post(c, "/api/event", SNEHA)
    did = next(a["action"] for a in first["actions"] if a["action"] != first["predicted"] and a["action"] == "answer_call")
    f = post(c, "/api/feedback", {"user_id": "aarav", "event_id": first["event_id"], "action": did})
    assert f["same"] is False and f["learned"] is True
    row = next(r for r in f["rows"] if r["words"] == f["actual_words"])
    assert row["times_after"] == row["times_before"] + 1 and row["p_after"] > row["p_before"]
    assert len(f["curve"]["told"]) == 2 and f["curve"]["told"][0] is None
    f = post(c, "/api/feedback", {"user_id": "aarav", "event_id": first["event_id"], "action": did})          # answering twice adds no point
    assert len(f["curve"]["told"]) == 2
    demo.store.close()

    c, demo = client(tmp_path / "d.sqlite")
    try:
        again = post(c, "/api/event", SNEHA)
        assert again["predicted"] == did and again["previous"]["actual"] == did
    finally:
        demo.store.close()


def test_one_bad_day_stays_temporary(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        f = post(c, "/api/incident", {"user_id": "aarav", "ref": "c_close"})
        assert f["before"] == f["after"]
        m = c.get("/api/memory").json()
        bad = [i for i in m["items"] if i["anomaly"] and i["ref"] == "c_close"]
        assert bad and all(i["term"] == "temporary" and i["level"] == "L1" for i in bad)
        arjun = next(x for x in m["ledger_levels"] if x["contact"] == "arjun")
        assert arjun["effective_level"] == "L1" and arjun["anomaly"] is True
    finally:
        demo.store.close()


def test_words_message_reset_and_bad_input(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        u = post(c, "/api/understand", {"text": "Rohan is calling while I am in a meeting"})
        assert u["status"] == "ambiguous" and len(u["matches"]) == 2 and u["activity"] == "meeting"
        u = post(c, "/api/understand", {"text": "mummy called twice, I am driving"})
        assert [x["ref"] for x in u["matches"]] == ["c_mom"] and u["attempts"] == 2 and u["activity"] == "driving"
        r = post(c, "/api/event", {"ref": "c_mom", "kind": "message", "activity": "meeting", "attempts": 1})
        assert r["predicted"] == "defer_message"
        assert c.post("/api/event", json={"ref": "nobody"}).status_code == 404
        assert c.post("/api/feedback", json={"event_id": r["event_id"], "action": "answer_call"}).status_code == 422
        assert c.get("/", headers={"host": "evil.example"}).status_code == 400
        post(c, "/api/reset", {})
        assert c.get("/api/state").json()["events"] == []
    finally:
        demo.store.close()


def test_users_do_not_share_memory(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        other = {**SNEHA, "user_id": "meera"}
        meera_before = post(c, "/api/event", other)["ranked"]
        first = post(c, "/api/event", SNEHA)
        assert c.post("/api/feedback", json={"user_id": "meera", "event_id": first["event_id"], "action": "answer_call"}).status_code == 404
        post(c, "/api/feedback", {"user_id": "aarav", "event_id": first["event_id"], "action": "answer_call"})
        post(c, "/api/incident", {"user_id": "aarav", "ref": "c_close"})
        again = post(c, "/api/event", other)
        assert {a["action"]: a["p"] for a in again["ranked"]} == pytest.approx({a["action"]: a["p"] for a in meera_before}, abs=0.001) and again["previous"]["actual"] is None
        assert not again["curve"]["told"]
        m = c.get("/api/memory?user_id=meera").json()
        assert not any(i["anomaly"] and i["ref"] == "c_close" for i in m["items"])
        assert c.get("/api/state?user_id=meera").json()["user"] == "meera"
        assert c.get("/api/state?user_id=nobody").status_code == 404
    finally:
        demo.store.close()


def test_day0_options_prior_label_and_fresh_setup_answer(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        d = c.get("/api/day0").json()
        assert d["recommended"] == "G"
        assert d["prior_example"]["label"] == "population prior - not personal yet"
        assert "synthetic" in d["prior_example"]["source"].lower()
        assert d["prior_example"]["actions"][0]["action"] == "answer_call"
        assert any(q["id"] == "meeting_response" and "explicit" in q["stored_as"] for q in d["setup_questions"])
        assert "use_first" in d["worklet1"] and "hints" in d["worklet1"]
        assert d["day1_policy"]["evidence_weights"]["explicit_user"] == 8.0

        none = post(c, "/api/day0/preview", {"activity": "meeting"})
        assert none["status"] == "abstained" and not none["ranked"] and "no reviewed history" in none["abstention"]

        one = post(c, "/api/day0/preview", {"activity": "meeting", "action": "defer_call"})
        assert one["status"] == "predicted" and one["predicted"] == "defer_call"
        assert one["ranked"][0]["p"] > 0.6 and "explicit" in one["stored_as"]
        assert c.post("/api/day0/preview", json={"activity": "unknown"}).status_code == 422
        assert c.post("/api/day0/preview", json={"activity": "meeting", "action": "bad"}).status_code == 422
    finally:
        demo.store.close()


def test_stress_checkin_is_converted_to_worklet1_scale_and_hints_reach_handoff(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        r = post(c, "/api/event", {**SNEHA, "stress": 5, "screen_state": "off", "foreground_app": "work"})
        assert r["w1_inputs"] == {"stress_checkin": 5.0, "screen_state": "off", "foreground_app": "work"}
        params = demo.check({"ref": "c_school", "kind": "call", "activity": "meeting", "stress": 1})
        assert params["stress"] == 0.0 and params["stress_checkin"] == 1.0
        params = demo.check({"ref": "c_school", "kind": "call", "activity": "meeting", "stress": 5})
        assert params["stress"] == 1.0
        assert c.post("/api/event", json={**SNEHA, "stress": 0}).status_code == 422
        assert c.post("/api/event", json={**SNEHA, "stress": 6}).status_code == 422
        assert c.post("/api/event", json={**SNEHA, "screen_state": "sideways"}).status_code == 422
    finally:
        demo.store.close()


def test_strong_habit_hold_repeat_promotion_ask_and_reply(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    body = {"user_id": "aarav", "ref": "c_dad", "kind": "call", "activity": "free", "attempts": 1}
    try:
        first = post(c, "/api/event", body)
        f1 = post(c, "/api/feedback", {"user_id": "aarav", "event_id": first["event_id"], "action": "decline_call"})
        assert f1["held"] is True and f1["learned"] is False and f1["ask_user"] is None
        assert not any(ep["actual_user_action"] == "decline_call" for _, ep in demo.episodes("c_dad"))

        second = post(c, "/api/event", body)
        f2 = post(c, "/api/feedback", {"user_id": "aarav", "event_id": second["event_id"], "action": "decline_call"})
        assert f2["held"] is False and f2["learned"] is True and f2["promoted_from_hold"] == 2
        assert sum(ep["actual_user_action"] == "decline_call" for _, ep in demo.episodes("c_dad")) == 2

        third = post(c, "/api/event", body)
        f3 = post(c, "/api/feedback", {"user_id": "aarav", "event_id": third["event_id"], "action": "decline_call"})
        assert f3["held"] is True and f3["ask_user"] == "You've declined Dad 3 times. Has something changed?"

        recorded = post(c, "/api/ask", {"user_id": "aarav", "ref": "c_dad", "action": "decline_call",
                                        "answer": "yes", "activity": "free"})
        assert recorded["answer"] == "yes" and "priority" in recorded["meaning"]
        assert not any(h["action"] == "decline_call" for h in demo.store.db.execute(
            "SELECT action FROM w2_held WHERE subject_ref='aarav'").fetchall())
        assert sum(ep["actual_user_action"] == "decline_call" for _, ep in demo.episodes("c_dad")) == 3
        assert demo.store.db.execute("SELECT document FROM w2_feedback WHERE subject_ref='aarav' AND event_id=?",
                                     (second["event_id"],)).fetchone() is not None
    finally:
        demo.store.close()


def test_answer_no_excludes_repeats_and_no_answer_stops_reasking(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    body = {"user_id": "aarav", "ref": "c_dad", "kind": "call", "activity": "free", "attempts": 1}
    try:
        for _ in range(3):
            ev = post(c, "/api/event", body)
            out = post(c, "/api/feedback", {"user_id": "aarav", "event_id": ev["event_id"], "action": "decline_call"})
        assert out["ask_user"]
        ans = post(c, "/api/ask", {"user_id": "aarav", "ref": "c_dad", "action": "decline_call",
                                   "answer": "no", "activity": "free"})
        assert ans["meaning"].startswith("keep the old habit")
        assert not any(ep["actual_user_action"] == "decline_call" and ep["context"]["activity"] == "free"
                       and ep["occurred_at_unix_ms"] > demo.now - 14 * 86_400_000 for _, ep in demo.episodes("c_dad"))
        later = post(c, "/api/event", body)
        out2 = post(c, "/api/feedback", {"user_id": "aarav", "event_id": later["event_id"], "action": "decline_call"})
        assert out2["ask_user"] is None
    finally:
        demo.store.close()


def test_not_seen_does_not_train_a_habit_and_is_persisted(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        ev = post(c, "/api/event", SNEHA)
        before = sum(ep["actual_user_action"] == "ignore_call" for _, ep in demo.episodes("c_school"))
        out = post(c, "/api/feedback", {"user_id": "aarav", "event_id": ev["event_id"], "action": "ignore_call",
                                       "seen": False})
        assert out["not_seen"] is True and out["learned"] is False and out["reason"].startswith("not seen")
        after = sum(ep["actual_user_action"] == "ignore_call" for _, ep in demo.episodes("c_school"))
        assert after == before and not out["curve"]["told"]
        assert demo.outcome_of(ev["event_id"]) == {"seen": False, "not_seen": True, "detail": "not_seen"}
        memories = c.get("/api/memory").json()["items"]
        assert any(i["ref"] == "c_school" and "did not see it" in i["text"] for i in memories)
        assert not any(e.get("not_seen") for e in c.get("/api/state").json()["events"] if e["event_id"] == ev["event_id"]) is False
    finally:
        demo.store.close()


def test_outcome_detail_is_recorded_without_changing_the_four_actions(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        ev = post(c, "/api/event", SNEHA)
        out = post(c, "/api/feedback", {"user_id": "aarav", "event_id": ev["event_id"], "action": "answer_call",
                                       "detail": "answered_short"})
        assert out["detail"] == "answered_short" and out["learned"] is True
        state = c.get("/api/state").json()
        row = next(e for e in state["events"] if e["event_id"] == ev["event_id"])
        assert row["detail"] == "answered_short" and row["actual"] == "answer_call"
        assert c.post("/api/feedback", json={"user_id": "aarav", "event_id": ev["event_id"], "action": "answer_call",
                                             "detail": "made_up"}).status_code == 422
    finally:
        demo.store.close()


def test_explicit_correction_bypasses_strong_habit_hold(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    body = {"user_id": "aarav", "ref": "c_dad", "kind": "call", "activity": "free", "attempts": 1}
    try:
        ev = post(c, "/api/event", body)
        out = post(c, "/api/feedback", {"user_id": "aarav", "event_id": ev["event_id"], "action": "decline_call",
                                       "correction": True})
        assert out["learned"] is True and out["held"] is False
        row = demo.store.db.execute("SELECT document FROM w2_feedback WHERE subject_ref='aarav' AND event_id=?",
                                    (ev["event_id"],)).fetchone()
        assert '"observation":"user correction"' in row["document"]
    finally:
        demo.store.close()


def test_held_unusual_action_expires_after_fourteen_days(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    body = {"user_id": "aarav", "ref": "c_dad", "kind": "call", "activity": "free", "attempts": 1}
    try:
        ev = post(c, "/api/event", body)
        first = post(c, "/api/feedback", {"user_id": "aarav", "event_id": ev["event_id"], "action": "decline_call"})
        assert first["held"] is True
        demo.set_meta("now", demo.now + 15 * 86_400_000)
        ev2 = post(c, "/api/event", body)
        second = post(c, "/api/feedback", {"user_id": "aarav", "event_id": ev2["event_id"], "action": "decline_call"})
        assert second["held"] is True and not second.get("promoted_from_hold")
        assert sum(ep["actual_user_action"] == "decline_call" for _, ep in demo.episodes("c_dad")) == 0
    finally:
        demo.store.close()
