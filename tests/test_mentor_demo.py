"""End-to-end checks for the four-user synthetic PRISM memory demo."""
from fastapi.testclient import TestClient

from prism_memory.agentic.persona_agent import VALID_ACTIONS
from prism_memory.memory_block import AUTHORIZATION
from prism_memory.worklet2.mentor_demo import USER_ORDER, create_demo_app

EXPECTED_CONTACTS = {
    "aarav": {"mom": ("L1", "mom"), "friend": ("L2", "friend"), "colleague": ("L2", "colleague"),
              "delivery_person": ("L3", "delivery_partner"), "unknown": ("L3", "unknown"),
              "spam": ("L4", "spam"), "scam": ("L4", "scam")},
    "meera": {"mom": ("L1", "mom"), "friend": ("L2", "friend"), "colleague": ("L2", "colleague"),
              "delivery_person": ("L3", "delivery_partner"), "unknown": ("L3", "unknown"),
              "spam": ("L4", "spam"), "scam": ("L4", "scam")},
    "kabir": {"mom": ("L1", "mom"), "friend": ("L2", "friend"), "colleague": ("L2", "colleague"),
              "delivery_person": ("L3", "delivery_partner"), "unknown": ("L3", "unknown"),
              "spam": ("L4", "spam"), "scam": ("L4", "scam")},
    "ananya": {"mom": ("L1", "mom"), "friend": ("L2", "friend"), "colleague": ("L2", "colleague"),
               "delivery_person": ("L3", "delivery_partner"), "unknown": ("L3", "unknown"),
               "spam": ("L4", "spam"), "scam": ("L4", "scam")},
}


def client(path):
    app = create_demo_app(path)
    return TestClient(app), app.state.demo


def post(c, url, body):
    r = c.post(url, json=body)
    return r


def ok_post(c, url, body):
    r = post(c, url, body)
    assert r.status_code == 200, r.text
    return r.json()


def test_all_four_users_and_every_level_are_covered(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        state = c.get("/api/state").json()
        assert state["authorization"] == AUTHORIZATION
        assert state["user_order"] == list(USER_ORDER) == ["aarav", "meera", "kabir", "ananya"]
        assert [u["name"] for u in state["users"]] == ["Aarav", "Meera", "Kabir", "Ananya"]
        assert state["actions"] and [a["action"] for a in state["actions"]] == list(VALID_ACTIONS)
        for u in state["users"]:
            assert u["description"] and u["label"]
            assert set(u["by_level"]) == {"L1", "L2", "L3", "L4"}
            for level, items in u["by_level"].items():
                assert items, f"{u['user_id']} has nobody in {level}"
            got = {x["raw_relationship"]: (x["level"], x["relationship"]) for x in u["contacts"]}
            assert got == EXPECTED_CONTACTS[u["user_id"]]
            for ref, (level, _) in EXPECTED_CONTACTS[u["user_id"]].items():
                r = ok_post(c, "/api/predict", {
                    "user_id": u["user_id"], "ref": ref, "activity": "work", "part_of_day": "night"
                })
                assert r["contact"]["level"] == level
                assert r["predicted"] in VALID_ACTIONS
                assert set(r["probabilities"]) == set(VALID_ACTIONS)
                assert abs(sum(r["probabilities"].values()) - 1.0) < 0.001
                assert r["authorization"] == AUTHORIZATION
                assert r["reply_text_generated"] is False
                assert "draft" not in r
        # The extra L4 callers are clearly marked synthetic, not misrepresented as repo data.
        l4_sources = {x["source"] for u in state["users"] for x in u["by_level"]["L4"]}
        assert l4_sources == {"extra synthetic demo contact (not in personas_4_rich.json)"}
    finally:
        demo.store.close()


def test_feedback_changes_memory_curve_and_survives_restart(tmp_path):
    path = tmp_path / "d.sqlite"
    c, demo = client(path)
    try:
        params = {"user_id": "meera", "ref": "friend", "activity": "work", "part_of_day": "night"}
        first = ok_post(c, "/api/predict", params)
        assert first["curve"]["told"] == []
        f = ok_post(c, "/api/feedback", {"event_id": first["event_id"], "action": "reply_now"})
        assert f["learned"] is True and f["stored"] is True
        assert f["actual"] == "reply_now"
        row = next(x for x in f["rows"] if x["action"] == "reply_now")
        assert row["times_after"] == row["times_before"] + 1
        assert row["p_after"] > row["p_before"]
        assert f["curve"]["told_actions"] == [None, "reply_now"]
        assert len(f["curve"]["series"][0]["p"]) == 2
        assert f["curve"]["series"][0]["p"][1] != f["curve"]["series"][0]["p"][0]
        baseline_p = row["p_before"]
        # Re-answering the same event is refused rather than double-counted.
        assert post(c, "/api/feedback", {"event_id": first["event_id"], "action": "decline"}).status_code == 409
        # No cross-user leakage in the visible feedback log.
        assert c.get("/api/memory?user_id=aarav").json()["feedback_log"] == []
        assert len(c.get("/api/memory?user_id=meera").json()["feedback_log"]) == 1
    finally:
        demo.store.close()

    c2, demo2 = client(path)
    try:
        state = c2.get("/api/state").json()
        assert any(e["event_id"] == first["event_id"] and e["actual"] == "reply_now" for e in state["events"])
        mem = c2.get("/api/memory?user_id=meera").json()
        assert any(e["event_id"] == first["event_id"] and e["actual"] == "reply_now" for e in mem["feedback_log"])
        again = ok_post(c2, "/api/predict", params)
        assert again["support_counts"]["reply_now"] == row["times_after"]
        assert again["probabilities"]["reply_now"] > baseline_p
        assert again["curve"]["told_actions"] == [None, "reply_now"]
    finally:
        demo2.store.close()


def test_memory_view_has_levels_beliefs_and_fixed_labels(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        for uid in USER_ORDER:
            m = c.get(f"/api/memory?user_id={uid}").json()
            assert m["authorization"] == AUTHORIZATION
            by_ref = {s["ref"]: s for s in m["relationship_levels"]}
            assert by_ref["mom"]["level"] == "L1"
            assert by_ref["friend"]["level"] == "L2"
            assert by_ref["colleague"]["level"] == "L2"
            assert by_ref["delivery_person"]["relationship"] == "delivery_partner"
            assert by_ref["delivery_person"]["effective_level"] == "L3"
            assert by_ref["unknown"]["level"] == "L3"
            assert by_ref["spam"]["level"] == "L4" and by_ref["scam"]["level"] == "L4"
            assert m["action_beliefs"]
            assert all(b["predicate"].startswith("call_action_") for b in m["action_beliefs"])
    finally:
        demo.store.close()


def test_bad_input_security_and_reset(tmp_path):
    c, demo = client(tmp_path / "d.sqlite")
    try:
        assert post(c, "/api/predict", {"user_id": "nobody", "ref": "mom"}).status_code == 404
        assert post(c, "/api/predict", {"user_id": "aarav", "ref": "nobody"}).status_code == 404
        assert post(c, "/api/predict", {"user_id": "aarav", "ref": "mom", "activity": "flying"}).status_code == 422
        assert post(c, "/api/predict", {"user_id": "aarav", "ref": "mom", "part_of_day": "midnight"}).status_code == 422
        r = ok_post(c, "/api/predict", {"user_id": "aarav", "ref": "mom", "activity": "free", "part_of_day": "morning"})
        assert post(c, "/api/feedback", {"event_id": r["event_id"], "action": "answer_call"}).status_code == 422
        assert post(c, "/api/feedback", {"event_id": "missing", "action": "wait"}).status_code == 404
        assert c.get("/", headers={"host": "evil.example"}).status_code == 400
        ok_post(c, "/api/feedback", {"event_id": r["event_id"], "action": "decline"})
        assert c.get("/api/state").json()["events"]
        ok_post(c, "/api/reset", {})
        state = c.get("/api/state").json()
        assert state["events"] == []
        assert c.get("/api/memory?user_id=aarav").json()["feedback_log"] == []
        assert len(state["users"]) == 4
    finally:
        demo.store.close()
