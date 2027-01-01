"""Worklet 2 end to end. Each test states a behaviour the mentors or the contracts ask for."""
import copy
import json
import random
import sqlite3
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from prism_memory.api.app import create_app
from prism_memory.storage.store import Store
from prism_memory.worklet2 import contracts, learn, search
from prism_memory.worklet2 import predict as P
from prism_memory.worklet2.call_log import import_calls, read
from prism_memory.worklet2.contracts import ContractError
from prism_memory.worklet2.demo import PRESETS, Demo
from prism_memory.worklet2.llm import LocalModel
from prism_memory.worklet2.persona_store import DAY, PersonaStore
from prism_memory.worklet2.personas import SCOPES, load_all
from prism_memory.worklet2.pipeline import Worklet2
from prism_memory.worklet2.scenarios import handoff

DATA = Path(__file__).resolve().parents[1] / "data" / "worklet2"
NOW, MIN = 1_796_000_000_000, 60_000
V11 = {p.stem: json.loads(p.read_text()) for p in (DATA / "handoff_v1.1").glob("*.json")}


@pytest.fixture
def engine():
    e = Worklet2(PersonaStore(Store(":memory:")))
    yield e
    e.store.store.close()


@pytest.fixture
def demo(engine):
    return Demo(engine, "demo-persona", NOW)


def play(demo, preset):
    p = next(x for x in PRESETS if x["id"] == preset)
    return demo.ring(**{k: v for k, v in p.items() if k not in ("id", "title")})


def draft(d):
    return next((o["draft"] for o in d["decision_brief"]["options"] if o["draft"]), None)


def new_user(engine, name="u1", auto=True, scopes=SCOPES):
    return engine.store.create_subject(name, now_ms=NOW - 100 * DAY, scopes=scopes, auto_learn=auto, data_origin="synthetic")


# ---------------------------------------------------------------- contracts and intake
def test_all_shared_schemas_are_valid():
    from jsonschema import Draft202012Validator
    for d in contracts._documents().values():
        Draft202012Validator.check_schema(d)


@pytest.mark.parametrize("preset", [p["id"] for p in PRESETS])
def test_every_document_matches_its_contract(demo, preset):
    d = play(demo, preset)
    contracts.check("retrieved_memory", d["retrieved_memory"])
    contracts.check("appraisal", d["appraisal"])
    contracts.check_prediction(d["prediction"])
    contracts.check("claim_v1", d["claim"])
    contracts.check_references(d["retrieved_memory"], d["appraisal"], d["prediction"], d["claim"])
    assert d["claim"]["advisory"]["authoritative"] is False
    assert len(d["decision_brief"]["memory_points"]) <= 5 and len(d["decision_brief"]["options"]) == 3


@pytest.mark.parametrize("preset", [p["id"] for p in PRESETS])
def test_every_claim_also_fits_the_lean_format(demo, preset):
    from prism_memory.worklet2.claim import to_lean
    d = play(demo, preset)
    lean = to_lean(d["claim"], d["prediction"]["abstention_reason"])
    assert lean["predicted_user_actions"] == d["claim"]["predicted_user_actions"] and lean["advisory"] == d["claim"]["advisory"]


def test_schema_gaps_are_checked(demo):
    good = play(demo, "own_words")["prediction"]
    for change in (lambda d: d["user_actions"].reverse(), lambda d: d["user_actions"][0].update(p=0.9), lambda d: d["user_actions"].append(d["user_actions"][0])):
        bad = copy.deepcopy(good)
        change(bad)
        with pytest.raises(ContractError):
            contracts.check_prediction(bad)


def test_official_v14_example_is_accepted_and_abstains_without_history(engine):
    engine.store.create_subject("u_demo", now_ms=NOW, scopes=SCOPES)
    r = engine.process(json.loads((DATA / "handoff_v1.4_example.json").read_text()), "u_demo")
    d = r["decision"]
    assert d["prediction"]["action_status"] == "abstained" and d["claim"]["advisory"]["suggested_action"] is None
    assert d["claim"]["sender"]["relationship"] == "friend"
    assert r["candidates_for_review"] == 2


def test_v11_samples_missed_then_called_back_is_a_deferral(engine):
    load_all(engine.store, 1_765_000_000_000)
    d = engine.process(V11["incoming_call"], "u_a")["decision"]
    assert d["prediction"]["user_actions"][0]["action"] == "answer_call"
    learned = engine.process(V11["call_back_after_missed"], "u_a")["learned"]
    assert len(learned) == 1 and learned[0]["learned"]
    ep = json.loads(engine.store.rows("u_a", "memory_id=?", (learned[0]["episode_id"],))[0]["record"])["episode"]
    assert ep["actual_user_action"] == "defer_call"
    assert engine.process(V11["promotional_notification"], "u_a")["decision"] is None


@pytest.mark.parametrize("bad", [{}, [], {"schema_version": "9"}, {"schema_version": "1.4.0"}, {"schema_version": "1.1.0", "observations": []}])
def test_malformed_handoffs_are_refused(engine, bad):
    new_user(engine)
    with pytest.raises(ContractError):
        engine.process(bad, "u1")


def test_another_users_handoff_is_refused(engine):
    new_user(engine)
    with pytest.raises(ContractError):
        engine.process(handoff("u2", NOW), "u1")


def test_calendar_sent_without_permission_is_refused(engine):
    new_user(engine)
    h = handoff("u1", NOW, engagement="meeting", meeting_ends_ms=NOW + MIN)
    h["privacy"]["calendar_context_allowed"] = False
    with pytest.raises(ContractError):
        engine.process(h, "u1")


def test_replay_is_idempotent_and_reuse_is_refused(engine):
    new_user(engine)
    h = handoff("u1", NOW, event_id="evt_1", call_ref="call_1")
    assert engine.process(h, "u1")["decision"] == engine.process(h, "u1")["decision"]
    with pytest.raises(ContractError):
        engine.process(handoff("u1", NOW + 1, event_id="evt_1", call_ref="call_1"), "u1")


# ---------------------------------------------------------------- the mentor's scenarios
def test_board_meeting(demo):
    d = play(demo, "board_meeting")
    assert d["decision_brief"]["scenarios"][0]["circle"] == 1
    assert d["claim"]["claim_support"]["urgency"] == "high"
    assert d["claim"]["advisory"]["suggested_action"] == "defer_call"
    assert draft(d) == "Papa, I'm in a meeting right now. I'll call you back after 11:45 am."
    assert "notify_user" in d["decision_brief"]["options"][0]


def test_second_call_tells_caller_and_user(demo):
    d = play(demo, "second_call")
    best = d["decision_brief"]["options"][0]
    assert best["option"] == "defer_call" and "another call" in best["draft"] and "notify_user" in best
    assert "Mummy" not in json.dumps(d) and "c_mummy" not in json.dumps(d)


def test_old_friend_is_recognised(demo):
    d = play(demo, "old_friend")
    assert "3 year" in d["claim"]["claim"]["meaning_for_user"] and "after so long" in draft(d)
    assert d["claim"]["advisory"]["suggested_action"] == "answer_call"


def test_known_friend_on_flagged_line_is_not_spam(demo):
    d = play(demo, "friend_company")
    assert d["decision_brief"]["scenarios"][0]["circle"] == 1
    assert d["claim"]["claim"]["sensitivity_flags"]["scam_indicators"]


def test_reply_uses_the_users_own_words(demo):
    assert draft(play(demo, "own_words")).startswith("Yaar")


def test_spam_and_spoofed_numbers_get_no_reply(demo):
    assert draft(play(demo, "promotion")) is None
    d = play(demo, "spoofed")
    assert draft(d) is None and d["claim"]["advisory"]["suggested_action"] != "answer_call"


def test_missing_signals_stay_unknown(demo):
    d = play(demo, "no_signals")
    assert d["claim"]["claim_support"]["meaning_for_user"]["status"] == "unknown"
    assert d["claim"]["user_state"]["interruptibility"] is None
    assert "what the user is doing right now" in d["claim"]["claim_support"]["missing_information"]


@pytest.mark.parametrize("engagement", ["free", "busy", "meeting", "driving", "sleeping", None])
@pytest.mark.parametrize("contact", ["c_papa", "c_neha", "c_ravi", None])
def test_drafts_never_leak_state_or_invent_a_time(demo, contact, engagement):
    text = draft(demo.ring(contact=contact, engagement=engagement, stress=0.95, attempts=3)) or ""
    assert not any(w in text.lower() for w in ("stress", "panic", "anxi", "overwhelm", "sleep"))
    assert not any(ch.isdigit() for ch in text)                   # no calendar end was given
    if contact != "c_papa":
        assert "meeting" not in text.lower() and "driving" not in text.lower()


def test_repeat_calls_are_counted_from_short_term_memory(engine):
    new_user(engine)
    for i in range(3):
        d = engine.process(handoff("u1", NOW + i * 50_000, contact="c_x", hint=("family", "contact_label"), call_ref=f"k{i}"), "u1")["decision"]
    assert d["decision_brief"]["scenarios"][0]["persistence"] == "insistent" and d["claim"]["event"]["repeat_count"] == 3
    later = engine.process(handoff("u1", NOW + 600_000, contact="c_x", call_ref="k9"), "u1")["decision"]
    assert later["decision_brief"]["scenarios"][0]["persistence"] == "single"


# ---------------------------------------------------------------- search
def _random_tree(r):
    return [(f"l{d}", (lambda d: lambda path: _branch(r_seed=hash((d, path)) & 0xffff))(d)) for d in range(4)]


def _branch(r_seed):
    r = random.Random(r_seed)
    w = [r.random() + 0.01 for _ in range(r.randint(2, 4))]
    return {f"b{i}": x / sum(w) for i, x in enumerate(w)}


def test_uniform_cost_equals_exhaustive_search_with_less_work():
    cheaper = 0
    for seed in range(40):
        tree = [(n, (lambda f, s: lambda path: f((s,) + path))(f, seed)) for n, f in _random_tree(None)]
        fast, n1 = search.uniform_cost(tree, 3)
        for other in (search.depth_first, search.breadth_first):
            full, n2 = other(tree, 3)
            assert [round(p, 9) for _, p in fast] == [round(p, 9) for _, p in full]
            cheaper += n1 < n2
    assert cheaper >= 70


def test_hill_climbing_can_miss_the_best_leaf():
    tree = [("a", lambda path: {"x": .55, "y": .45}), ("b", lambda path: {"1": .5, "2": .5} if path[0] == "x" else {"1": 1.0})]
    assert search.hill_climb(tree)[0][0][0] == ("x", "1")
    assert search.uniform_cost(tree, 1)[0][0][0] == ("y", "1")


# ---------------------------------------------------------------- learning
def live(engine, i, did, contact="c_x", engagement="meeting", response=None, wait=40 * MIN, confidence=None):
    at = NOW + i * 6 * 3_600_000
    engine.process(handoff("u1", at, contact=contact, engagement=engagement, hint=("friend", "user_declared"), call_ref=f"c{i}"), "u1")
    h = handoff("u1", at + 20_000, contact=contact, lifecycle=did, call_ref=f"c{i}", trigger=False)
    if confidence is not None:
        h["observations"][0].update(confidence=confidence, confidence_metadata={"meaning": "status", "calibration_status": "uncalibrated"})
    out = engine.process(h, "u1")["learned"]
    if response:
        out += engine.process(handoff("u1", at + 6 * MIN, contact=contact, lifecycle="ended", call_ref=f"c{i}", trigger=False, outcomes=[response]), "u1")["learned"]
    return out + engine.settle("u1", at + wait)


def predicted(engine, i=900, engagement="meeting", contact="c_x"):
    return {a["action"]: a["p"] for a in engine.process(handoff("u1", NOW + i * 6 * 3_600_000, contact=contact, engagement=engagement, hint=("friend", "user_declared"),
                                                                call_ref=f"q{i}"), "u1")["decision"]["prediction"]["user_actions"]}


def test_outcomes_change_the_next_prediction(engine):
    new_user(engine)
    assert predicted(engine, 1) == {}
    for i in range(2, 10):
        assert [x["learned"] for x in live(engine, i, "declined", response="messaged_caller")] == [True]
    p = predicted(engine, 11)
    assert max(p, key=p.get) == "defer_call" and p["defer_call"] > 0.6


@pytest.mark.parametrize("did,response,wait,confidence,want", [
    ("answered", None, 0, None, "answer_call"), ("declined", None, 40 * MIN, None, "decline_call"), ("missed", None, 40 * MIN, None, "ignore_call"),
    ("missed", "called_back", 40 * MIN, 0.6, "defer_call"), ("missed", None, 40 * MIN, 0.6, None), ("declined", None, 10 * MIN, None, None)])
def test_call_outcome_rules(engine, did, response, wait, confidence, want):
    new_user(engine)
    out = live(engine, 1, did, response=response, wait=wait, confidence=confidence)
    rows = engine.store.rows("u1", "record_type='episode'")
    assert [json.loads(r["record"])["episode"]["actual_user_action"] for r in rows] == ([want] if want else [])
    assert len(out) == (1 if want else 0)


def test_without_standing_consent_learning_waits_for_review(engine):
    new_user(engine, auto=False)
    out = live(engine, 1, "answered")
    assert out[0]["learned"] is False and not engine.store.rows("u1", "record_type='episode'")
    assert engine.approve_feedback("u1", out[0]["feedback_id"], True, NOW + DAY)["learned"] is True
    assert len(engine.store.rows("u1", "record_type='episode'")) == 1


def test_user_correction_replaces_the_observed_outcome(engine):
    new_user(engine)
    live(engine, 1, "answered")
    engine.record_action("u1", "evt_c1", "defer_call", NOW + DAY)
    rows = engine.store.rows("u1", "record_type='episode'")
    assert [json.loads(r["record"])["episode"]["actual_user_action"] for r in rows] == ["defer_call"]
    assert engine.settle("u1", NOW + 2 * DAY) == []
    with pytest.raises(ContractError):
        engine.record_action("u1", "evt_c1", "reply_message", NOW + DAY)


def test_worklet1_cannot_approve_its_own_outcome(engine):
    new_user(engine, auto=False)
    engine.process(handoff("u1", NOW, contact="c_x", call_ref="k1"), "u1")
    h = handoff("u1", NOW + MIN, contact="c_x", call_ref="k1", lifecycle="unknown", trigger=False, outcomes=["done"])
    h["outcomes"][0].update(actual_user_action="answer_call", reviewed=True)
    engine.process(h, "u1")
    assert not engine.store.rows("u1", "record_type='episode'")
    assert engine.store.db.execute("SELECT status FROM w2_feedback").fetchone()[0] == "pending"


def test_feedback_must_match_a_real_prediction(engine):
    new_user(engine)
    live(engine, 1, "answered")
    doc = json.loads(engine.store.db.execute("SELECT document FROM w2_feedback").fetchone()[0])
    with pytest.raises(ContractError):
        learn.apply_feedback(engine.store, "u1", doc | {"prediction_id": "pred_other", "feedback_id": "fb_other"}, NOW)


def test_outcome_estimates_need_five_cases(engine):
    new_user(engine)
    for i in range(1, 5):
        live(engine, i, "declined", response="called_back")
    d = engine.process(handoff("u1", NOW + 60 * 6 * 3_600_000, contact="c_x", hint=("friend", "user_declared"), call_ref="z1"), "u1")["decision"]
    assert {o["status"] for o in d["prediction"]["outcomes"]} == {"abstained"}
    live(engine, 5, "declined", response="called_back")
    live(engine, 6, "declined", response="called_back")
    d = engine.process(handoff("u1", NOW + 61 * 6 * 3_600_000, contact="c_x", hint=("friend", "user_declared"), call_ref="z2"), "u1")["decision"]
    back = next(o for o in d["prediction"]["outcomes"] if o["what"] == "user_contacts_back_within_30min")
    assert back["status"] == "estimated" and back["p"] > 0.4


def test_candidates_from_worklet1_are_unused_until_approved(engine):
    engine.store.create_subject("u_demo", now_ms=NOW, scopes=SCOPES)
    doc = json.loads((DATA / "handoff_v1.4_example.json").read_text())
    engine.process(doc, "u_demo")
    habit = engine.store.rows("u_demo", "record_type='behavior_pattern'")[0]
    assert habit["review_status"] == "pending"
    engine.store.review("u_demo", habit["memory_id"], True, "user", doc["created_at_unix_ms"])
    again = copy.deepcopy(doc)
    again["trigger_event"].update(event_id="evt_2", occurred_at_unix_ms=doc["created_at_unix_ms"] + 1, received_at_unix_ms=doc["created_at_unix_ms"] + 1)
    d = engine.process(again, "u_demo")["decision"]
    assert d["prediction"]["user_actions"][0]["action"] == "defer_call" and habit["memory_id"] in d["prediction"]["support"]["memory_ids"]


def test_beliefs_from_the_existing_ledger_are_used(engine):
    from prism_memory.schema.models import Observation
    from datetime import datetime, timezone
    new_user(engine)
    text = "Please do not disturb me in meetings."
    engine.store.store.ingest(Observation(event_id="m", user_id="u1", recording_id="m", media_start_s=0, duration_s=30, channel="authenticated_user", consent=True, text=text, quality=1,
                                          recording_start=datetime.fromtimestamp(NOW / 1000 - 86400, timezone.utc),
                                          claims=[dict(predicate="decline_meeting_calls", value="yes", source_class="explicit_user", quote=text, quality=1)]), "m")
    p = predicted(engine, 1)
    assert p["decline_call"] == max(p.values())
    assert predicted(engine, 2, engagement="free") == {}


def test_habits_learned_in_the_workbench_reach_the_call_pipeline(engine):
    from prism_memory.schema.models import Observation
    from datetime import datetime, timezone
    new_user(engine)
    for n, (predicate, value) in enumerate((("call_action_friend", "decline"), ("call_action_mom", "reply_now"))):
        text = f"My rule number {n}."
        engine.store.store.ingest(Observation(event_id=f"w{n}", user_id="u1", recording_id=f"w{n}", media_start_s=0, duration_s=30, channel="authenticated_user", consent=True,
                                              text=text, quality=1, recording_start=datetime.fromtimestamp(NOW / 1000 - 86400, timezone.utc),
                                              claims=[dict(predicate=predicate, value=value, source_class="explicit_user", quote=text, quality=1)]), f"w{n}")
    p = predicted(engine, 1, engagement="free")                    # hinted as a friend
    assert max(p, key=p.get) == "decline_call"
    family = engine.process(handoff("u1", NOW + DAY, contact="c_y", hint=("family", "user_declared")), "u1")["decision"]
    assert family["prediction"]["action_status"] == "abstained"      # mom's habit is not every relative's


# ---------------------------------------------------------------- privacy
def test_no_consent_no_processing(engine):
    with pytest.raises(PermissionError):
        engine.process(handoff("u1", NOW), "u1")
    ref = new_user(engine)
    engine.revoke_consent("u1", ref, NOW - 1)
    with pytest.raises(PermissionError):
        engine.process(handoff("u1", NOW), "u1")


def test_learning_scope_is_required_to_learn(engine):
    new_user(engine, scopes=("retrieval", "appraisal", "prediction"))
    assert not any(x["learned"] for x in live(engine, 1, "answered"))
    with pytest.raises(PermissionError):
        engine.record_action("u1", "evt_c1", "answer_call", NOW + DAY)


def test_other_contacts_never_appear_in_retrieval(demo):
    for who in ("c_papa", "c_neha", None):
        for engagement in ("free", "meeting", "busy"):
            d = demo.ring(contact=who, engagement=engagement)
            text = json.dumps([d["retrieved_memory"], d["claim"], d["decision_brief"]])
            assert not [c for c in ("c_papa", "c_mummy", "c_arjun", "c_neha", "c_ravi", "c_vikram") if c != who and c in text]


def test_names_never_leave_in_a_claim(demo):
    d = play(demo, "board_meeting")
    assert "Papa" not in json.dumps(d["claim"])


def test_erasing_a_contact_removes_every_trace(tmp_path):
    path = tmp_path / "p.sqlite"
    e = Worklet2(PersonaStore(Store(path)))
    d = Demo(e, "demo-persona", NOW)
    for _ in range(3):
        event = d.ring(contact="c_papa", engagement="free")["claim"]["event"]["event_id"]
        e.record_action("demo-persona", event, "answer_call", d.now)
    receipt = e.erase_contact("demo-persona", "c_papa", d.now)
    assert receipt["counts"]["records"] > 10 and receipt["counts"]["names"] == 1
    again = d.ring(contact="c_papa", engagement="free")
    assert "c_papa" not in json.dumps(again) and again["claim"]["sender"]["relationship"] == "unknown"
    e.store.store.close()
    db = sqlite3.connect(path)
    for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'w2_%'").fetchall():
        assert "c_papa" not in repr(db.execute(f"SELECT * FROM {table}").fetchall()), table
    db.close()
    assert b"c_papa" not in path.read_bytes()


def test_erasing_an_episode_undoes_its_influence(engine):
    new_user(engine)
    for i in range(1, 7):
        live(engine, i, "answered")
    out = live(engine, 8, "answered")
    engine.erase_record("u1", out[0]["episode_id"], NOW + 9 * DAY)
    assert len(engine.store.rows("u1", "record_type='episode'")) == 6
    habits = [json.loads(r["record"])["behavior_pattern"]["action"] for r in engine.store.rows("u1", "record_type='behavior_pattern'")]
    assert set(habits) == {"answer_call"}


def test_model_must_be_on_this_device():
    for url in ("https://api.example.com/v1", "http://10.0.0.5:11434/v1", "http://localhost.evil.com/v1"):
        with pytest.raises(ValueError):
            LocalModel(url, "qwen")


# ---------------------------------------------------------------- optional local model
class Fake:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, system, user):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(user)


def _statement(ids, text="A family member keeps calling."):
    return {"text": text, "status": "inferred", "support_ids": ids}


@pytest.mark.parametrize("reply,used", [
    (lambda u: {k: _statement(["ev_1"]) for k in ("what_is_happening", "meaning_for_user", "other_party_needs")}, True),
    (lambda u: {k: _statement(["made_up"]) for k in ("what_is_happening", "meaning_for_user", "other_party_needs")}, False),
    (lambda u: {k: _statement([]) for k in ("what_is_happening", "meaning_for_user", "other_party_needs")}, False),
    (lambda u: "not json", False), (RuntimeError("down"), False)])
def test_model_text_is_used_only_when_grounded(engine, reply, used):
    engine.model = Fake(reply)
    d = Demo(engine, "demo-persona", NOW).ring(contact="c_papa", engagement="meeting", attempts=3)
    assert (d["appraisal"]["model"]["method"] == "qwen") is used
    assert (d["model_note"] is None) is used


def test_local_model_over_http(engine):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            answer = {k: _statement(["ev_1"]) for k in ("what_is_happening", "meaning_for_user", "other_party_needs")}
            body = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        engine.model = LocalModel(f"http://127.0.0.1:{server.server_port}/v1", "qwen2.5:3b-instruct")
        d = Demo(engine, "demo-persona", NOW).ring(contact="c_papa", engagement="meeting")
        assert d["appraisal"]["model"] == {"model_ref": "local_model", "model_version": "qwen2.5:3b-instruct", "method": "qwen", "artifact_ref": None}
        assert "Papa" not in json.dumps(seen)
    finally:
        server.shutdown()
        server.server_close()
    d = Demo(engine, "demo-persona", NOW + 30 * DAY).ring(contact="c_papa", engagement="meeting")
    assert d["appraisal"]["model"]["method"] == "rules" and d["model_note"]           # model gone: rules take over


def test_model_cannot_answer_what_the_rules_refuse(engine):
    engine.model = Fake(lambda u: {k: _statement(["ev_1"], "He is in hospital.") for k in ("what_is_happening", "meaning_for_user", "other_party_needs")})
    d = Demo(engine, "demo-persona", NOW).ring(contact="c_papa", engagement="meeting", attempts=1)
    assert d["appraisal"]["claim"]["other_party_needs"]["status"] == "unknown"
    assert "hospital" not in d["appraisal"]["claim"]["other_party_needs"]["text"]


# ---------------------------------------------------------------- names and call log
def test_which_ashok(engine):
    new_user(engine)
    for n in (1, 2, 3):
        engine.store.set_name("u1", f"c_a{n}", f"Ashok_{n}")
    assert engine.store.resolve_name("u1", "Ashok", NOW)["status"] == "ambiguous"
    assert engine.store.resolve_name("u1", "Ashok_3", NOW)["contact_ref"] == "c_a3"
    live(engine, 1, "answered", contact="c_a2")
    assert engine.store.resolve_name("u1", "ashok", NOW + DAY)["contact_ref"] == "c_a2"
    assert engine.store.resolve_name("u1", "Zubin", NOW)["status"] == "unresolved"


CALLS = [("9000000001", "Papa", 1, 0), ("9000000001", "Papa", 3, 100), ("9000000001", "Papa", 2, 110), ("9000000001", "Papa", 1, 300),
         ("9000000002", "Ravi Plumber", 5, 200), ("9000000003", "Office Neha", 1, 250), ("9000000009", "(Unknown)", 3, 260), ("9000000001", "Papa", 4, 400)]


@pytest.mark.parametrize("kind", ["xml", "csv"])
def test_call_log_import(engine, tmp_path, kind):
    new_user(engine)
    base = NOW - 5 * DAY
    f = tmp_path / f"calls.{kind}"
    if kind == "xml":
        f.write_text("<?xml version='1.0'?><calls>" + "".join(f'<call number="+91{n}" contact_name="{c}" type="{t}" date="{base + m * MIN}" duration="9"/>' for n, c, t, m in CALLS) + "</calls>")
    else:
        f.write_text("number,name,type,date,duration\n" + "".join(f"+91{n},{c},{t},{base + m * MIN},9\n" for n, c, t, m in CALLS))
    r = import_calls(engine.store, "u1", read(f), NOW)
    assert r["episodes"] == 6 and r["contacts"] == 3
    assert r["relationships_from_labels"] == {"family": 1, "service_contact": 1, "colleague": 1}
    papa = engine.store.rows("u1", "record_type='episode' AND circle=1", order="at_ms")
    assert [json.loads(x["record"])["episode"]["actual_user_action"] for x in papa] == ["answer_call", "defer_call", "answer_call"]
    assert "900000000" not in json.dumps(engine.store.export("u1")) and "Papa" not in json.dumps(engine.store.export("u1"))
    n = len(engine.store.rows("u1"))
    import_calls(engine.store, "u1", read(f), NOW)
    assert len(engine.store.rows("u1")) == n


def test_call_log_refuses_entities(tmp_path):
    f = tmp_path / "x.xml"
    f.write_text('<!DOCTYPE x [<!ENTITY a "b">]><calls/>')
    with pytest.raises(ValueError):
        read(f)


# ---------------------------------------------------------------- models
def test_blend_moves_from_prior_to_person():
    start = {"answer_call": .7, "defer_call": .1, "decline_call": .1, "ignore_call": .1}
    p = P.blend(start, [("contact", {"ignore_call": 60.0})])
    assert p["ignore_call"] > .85 and abs(sum(p.values()) - 1) < 1e-9
    assert P.blend(start, [("contact", {})]) == start


def test_old_history_fades():
    counts, _ = P.decayed_counts([(NOW - 60 * DAY, "answer_call"), (NOW, "ignore_call")], NOW)
    assert counts == {"answer_call": pytest.approx(.5), "ignore_call": pytest.approx(1)}


def test_lstm_gradients_are_correct():
    from prism_memory.worklet2.lstm import LSTM, encode
    from prism_memory.worklet2.sim import persona
    net = LSTM(5, seed=1)
    x, y = (v[None] for v in encode(persona(1, 12)))
    _, g = net.gradients(x, y)
    r = np.random.default_rng(0)
    for k in net.p:
        for _ in range(6):
            at = tuple(r.integers(0, n) for n in net.p[k].shape)
            old = net.p[k][at]
            net.p[k][at] = old + 1e-5
            up = net.gradients(x, y)[0]
            net.p[k][at] = old - 1e-5
            down = net.gradients(x, y)[0]
            net.p[k][at] = old
            assert (up - down) / 2e-5 == pytest.approx(g[k][at], abs=1e-6)


def test_step_by_step_lstm_equals_the_training_pass():
    from prism_memory.worklet2.lstm import encode, shipped
    from prism_memory.worklet2.sim import persona
    calls, net = persona(77, 30), shipped()
    full = net.forward(encode(calls)[0][None])[0][0, -1]
    row = net.next_action([(c.contact, c.key, c.action) for c in calls[:-1]], [(calls[-1].contact, calls[-1].key)])[0]
    assert list(row.values()) == pytest.approx(full.tolist())


def test_pipeline_prediction_equals_the_evaluated_model(engine):
    """The numbers in the evaluation are about the code that ships, not a copy of it."""
    from prism_memory.worklet2 import evaluate as E
    from prism_memory.worklet2.lstm import encode, shipped
    from prism_memory.worklet2.sim import Call
    new_user(engine)
    calls = []
    for i in range(1, 9):
        did = "answered" if i % 2 else "declined"
        live(engine, i, did)
        calls.append(Call(NOW + i * 6 * 3_600_000, "c_x", 2, "single", "meeting", "unknown", "answer_call" if i % 2 else "decline_call", "", False))
    # Certain perception, so one scenario carries all the probability.
    h = handoff("u1", NOW + 9 * 6 * 3_600_000, contact="c_x", engagement="meeting", hint=("friend", "user_declared"), call_ref="last", confidence=1.0)
    sender = {"resolution_confidence": 1.0, "confidence_metadata": {"meaning": "x", "calibration_status": "uncalibrated"}}
    h["trigger_event"]["sender"].update(sender)
    got = {a["action"]: a["p"] for a in engine.process(h, "u1")["decision"]["prediction"]["user_actions"]}
    calls.append(Call(NOW + 9 * 6 * 3_600_000, "c_x", 2, "single", "meeting", "unknown", "answer_call", "", False))
    want = E.mixed(E.personal_blend(calls, P.prior_model()), shipped().forward(encode(calls)[0][None])[0][0])[-1]
    assert [got[a] for a in contracts.CALL_ACTIONS] == pytest.approx(want.tolist(), abs=0.004)


# ---------------------------------------------------------------- HTTP
@pytest.fixture
def client(monkeypatch):
    roles = {"owner": "own", "perception": "w1", "worklet3": "w3", "reader": "rd"}
    monkeypatch.setenv("PRISM_CLIENT_TOKENS", json.dumps({t: {"user_id": "u1", "role": r, "scopes": ["general"], "sensitivities": ["general"]} for r, t in roles.items()}))
    monkeypatch.delenv("PRISM_W2_MODEL", raising=False)
    store = Store(":memory:")
    with TestClient(create_app(store)) as c:
        c.call = lambda role, method, path, **kw: c.request(method, path, headers={"Authorization": "Bearer " + roles[role]}, **kw)
        yield c
    store.close()


def test_http_flow_between_the_three_worklets(client):
    import time
    now = int(time.time() * 1000)
    h = handoff("u1", now, contact="c_x", engagement="free", event_id="evt_h", call_ref="call_h")
    assert client.call("perception", "POST", "/v2/handoff", json=h).status_code == 403          # no consent yet
    assert client.call("owner", "PUT", "/v2/consent", json={"scopes": list(SCOPES)}).status_code == 200
    assert client.call("owner", "PUT", "/v2/contacts", json={"contact_ref": "c_x", "relationship": "family", "closeness": "close", "name": "Papa", "address_as": "Papa"}).status_code == 200
    h = handoff("u1", now + 1000, contact="c_x", engagement="free", event_id="evt_h", call_ref="call_h")
    r = client.call("perception", "POST", "/v2/handoff", json=h)
    assert r.json() == {"handoff_id": h["handoff_id"], "accepted": True}
    claim = client.call("worklet3", "GET", "/v2/events/evt_h/claim").json()["claim"]
    assert client.call("worklet3", "GET", "/v2/events/evt_h/claim?format=lean").json()["claim"]["contract_version"] == "1.3.0-lean"
    assert claim["sender"]["relationship"] == "family"
    for role, method, path in (("perception", "GET", "/v2/events/evt_h/claim"), ("reader", "GET", "/v2/memory"), ("worklet3", "GET", "/v2/events/evt_h"), ("worklet3", "POST", "/v2/handoff"),
                               ("worklet3", "GET", "/v2/memory"), ("worklet3", "GET", "/v1/beliefs")):
        assert client.call(role, method, path, **({"json": h} if method == "POST" else {})).status_code == 403, path
    fb = {"schema_version": "1.1.0", "context_ref": {k: claim[k] for k in ("subject_ref", "correlation_id", "data_origin")} | {"handoff_id": h["handoff_id"], "event_id": "evt_h"},
          "feedback_id": "fb_w3", "prediction_id": claim["prediction_id"], "claim_id": claim["claim_id"], "in_reply_to_action_id": "act_1", "observed_at_unix_ms": now, "received_at_unix_ms": now,
          "actor": "sender", "observation": "sender_replied", "actual_user_action": None, "outcome_labels": [], "source": "observed", "source_ref": "act_1",
          "review": {"status": "pending", "review_ref": None, "reviewer_ref": None, "reviewed_at_unix_ms": None}, "consent_ref": None, "learning_status": "pending", "supersedes_feedback_id": None}
    assert client.call("worklet3", "POST", "/v2/feedback", json=fb).status_code == 200
    assert client.call("worklet3", "POST", "/v2/feedback", json=fb | {"actor": "user", "actual_user_action": "answer_call"}).status_code == 403
    assert client.call("owner", "POST", "/v2/events/evt_h/action", json={"action": "answer_call"}).json()["learned"] is True
    contracts.check("persona_memory", client.call("owner", "GET", "/v2/memory").json())
    assert client.call("owner", "DELETE", "/v2/contacts/c_x").json()["counts"]["records"] >= 3
    assert client.call("owner", "GET", "/v2/events/evt_h").status_code == 404


def test_http_errors(client):
    assert client.get("/v2/memory").status_code == 401
    assert client.call("owner", "GET", "/v2/memory").status_code == 404
    assert client.call("owner", "POST", "/v2/handoff", json={"schema_version": "7"}).status_code == 422
    assert client.call("owner", "POST", "/v2/handoff", json=handoff("u1", 9_000_000_000_000)).status_code == 422
    assert client.call("owner", "POST", "/v2/demo/ring", json={}).status_code == 404
    assert client.get("/worklet2").status_code == 200


def test_label_sheet_does_not_reveal_answers(tmp_path):
    from prism_memory.worklet2.counterfactuals import score, write_sheet
    f = tmp_path / "s.csv"
    assert write_sheet(f) == 40
    import csv
    rows = list(csv.DictReader(f.open()))
    assert all(r["would_do"] == r["should_do"] == "" for r in rows) and "answer_call" not in f.read_text()
    rows[0]["would_do"] = rows[1]["should_do"] = "answer_call"
    r = score(rows)
    assert r["skipped"] == 38 and r["would_do"]["labelled"] == r["should_do"]["labelled"] == 1
