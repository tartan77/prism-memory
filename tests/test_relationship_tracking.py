"""Relationship-level tracking per person, whole-label matching, and Worklet 2 effects."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from prism_memory.memory_block import build_memory_block, relationship_level
from prism_memory.schema.models import Claim, Observation
from prism_memory.storage.store import Store
from prism_memory.worklet2.persona_store import DAY, PersonaStore
from prism_memory.worklet2.personas import SCOPES
from prism_memory.worklet2.pipeline import Worklet2
from prism_memory.worklet2.scenarios import handoff

D = datetime(2026, 12, 10, 9, tzinfo=timezone.utc)
NOW = 1_796_000_000_000
MIN = 60_000
HOUR = 60 * MIN


def _dt(ms):
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def _obs(eid, claims, context, start=D, *, activity="statement", ms=None):
    when = _dt(ms) if isinstance(ms, (int, float)) else (ms or start)
    return Observation(
        event_id=eid,
        user_id="u1",
        recording_id=eid,
        recording_start=when,
        media_start_s=0.0,
        duration_s=30.0,
        activity=activity,
        place="home",
        context=context,
        quality=1.0,
        consent=True,
        claims=claims,
        channel="authenticated_user",
    )


def _claim(predicate, value, memory_type="relationship", *, source="explicit_user", polarity=1, quality=1.0):
    return Claim(
        predicate=predicate,
        value=value,
        memory_type=memory_type,
        source_class=source,
        polarity=polarity,
        quality=quality,
        quote=f"{predicate}={value}",
    )


def _person(block, person):
    matches = []
    for summary in block["relationship_levels"]:
        identities = {
            str(summary.get(k) or "").strip().lower()
            for k in ("contact", "counterpart", "person")
        }
        if str(summary.get("relationship") or "").strip().lower() == person:
            matches.append(summary)
        elif person in identities:
            matches.append(summary)
    assert len(matches) == 1, matches
    return matches[0]


def _engine():
    persona = PersonaStore(Store(":memory:"))
    engine = Worklet2(persona)
    persona.create_subject("u1", now_ms=NOW - 100 * DAY, scopes=SCOPES, auto_learn=True, data_origin="synthetic")
    return engine


def _pattern(ledger, predicate="call_action_friend", value="reply_now", at_ms=NOW - 10 * DAY,
             context=None):
    ledger.ingest(_obs(
        "pattern-" + predicate + "-" + str(at_ms),
        [_claim(predicate, value, "behavioural", source="explicit_user")],
        context or {"relationship": "friend"},
        ms=at_ms,
    ), "pattern-" + predicate + "-" + str(at_ms))


def _seed_relationship(ledger, eid, counterpart, relationship, value, *, at_ms, source="explicit_user",
                       predicate="friend_status", polarity=1, memory_type="relationship"):
    ledger.ingest(_obs(
        eid,
        [_claim(predicate, value, memory_type, source=source, polarity=polarity)],
        {"relationship": relationship, "counterpart": counterpart},
        ms=at_ms,
    ), eid)


def _run(engine, at_ms, contact, hint, call_ref):
    safe_ref = "".join(ch if ch.isalnum() or ch in "_.:-" else "_" for ch in call_ref)
    return engine.process(
        handoff("u1", at_ms, contact=contact, hint=(hint, "user_declared"), call_ref=safe_ref),
        "u1",
    )["decision"]


def _top(prediction):
    actions = prediction.get("user_actions") or []
    return actions[0]["action"] if actions else None


@pytest.mark.parametrize("label", [
    "delivery partner", "delivery_partner", "business partner", "family doctor",
    "ex boyfriend", "ex-boyfriend", "ex-wife", "ex_wife",
])
def test_compound_labels_with_whole_words_are_not_l1(label):
    assert relationship_level(label)["level"] != "L1"


@pytest.mark.parametrize("label,level", [
    ("Amma", "L1"), ("Appa", "L1"), ("grandma", "L1"), ("grandpa", "L1"),
    ("aunt", "L1"), ("uncle", "L1"),
    ("manager", "L2"), ("boss", "L2"), ("roommate", "L2"),
])
def test_family_aliases_and_extended_circle_labels(label, level):
    assert relationship_level(label)["level"] == level


def test_named_contact_with_relationship_is_one_entry(tmp_path):
    store = Store(tmp_path / "one-entry.sqlite")
    try:
        store.ingest(_obs(
            "sam-rel",
            [_claim("friend_status", "friend")],
            {"relationship": "friend", "counterpart": "Sam"},
        ), "sam-rel")
        store.ingest(_obs(
            "sam-call",
            [_claim("call_action_sam", "reply_now", "behavioural", source="user_action", quality=0.8)],
            {"counterpart": "Sam"},
        ), "sam-call")
        block = build_memory_block(store, "u1", ["general"], ["general"], owner=True)
        entries = [
            s for s in block["relationship_levels"]
            if str(s.get("contact") or s.get("counterpart") or s.get("person") or "").lower() == "sam"
            or str(s.get("relationship") or "").lower() == "sam"
        ]
        assert len(entries) == 1
        assert len(block["relationship_levels"]) == 1
        assert entries[0]["level"] == "L2"
    finally:
        store.close()


def test_changing_one_friend_does_not_affect_another_friend(tmp_path):
    store = Store(tmp_path / "per-person.sqlite")
    try:
        _seed_relationship(store, "sam-friend", "Sam", "friend", "friend", at_ms=NOW - 2 * DAY)
        _seed_relationship(store, "alex-friend", "Alex", "friend", "friend", at_ms=NOW - 2 * DAY)
        _seed_relationship(store, "sam-removed", "Sam", "friend", "removed", at_ms=NOW - 1 * DAY,
                           source="user_correction")
        block = build_memory_block(store, "u1", ["general"], ["general"], owner=True)
        sam = _person(block, "sam")
        alex = _person(block, "alex")
        assert sam["level"] == "L2"
        assert sam["effective_level"] == "L3"
        assert sam["relationship_memory_changed"] is True
        assert alex["level"] == "L2"
        assert alex["effective_level"] == "L2"
        assert alex["relationship_memory_changed"] is False
    finally:
        store.close()


def test_latest_explicit_statement_wins_both_directions(tmp_path):
    store = Store(tmp_path / "latest.sqlite")
    try:
        _seed_relationship(store, "sam-1", "Sam", "friend", "friend", at_ms=NOW - 3 * DAY)
        _seed_relationship(store, "sam-2", "Sam", "friend", "removed", at_ms=NOW - 2 * DAY,
                           source="user_correction")
        _seed_relationship(store, "sam-3", "Sam", "friend", "friend", at_ms=NOW - 1 * DAY,
                           source="user_correction")
        _seed_relationship(store, "bob-1", "Bob", "stranger", "stranger", at_ms=NOW - 3 * DAY)
        _seed_relationship(store, "bob-2", "Bob", "close_friend", "close_friend", at_ms=NOW - 1 * DAY,
                           source="user_correction")
        block = build_memory_block(store, "u1", ["general"], ["general"], owner=True)
        sam = _person(block, "sam")
        bob = _person(block, "bob")
        assert sam["effective_level"] == "L2"
        assert sam["relationship_memory_changed"] is False
        assert sam["anomaly"] is False
        assert bob["effective_level"] == "L1"
    finally:
        store.close()


@pytest.mark.parametrize("label", ["complex_but_close", "flex_time_friend"])
def test_ex_substring_labels_do_not_count_as_removal(tmp_path, label):
    store = Store(tmp_path / f"{label}.sqlite")
    try:
        store.ingest(_obs(
            "seed",
            [_claim("relationship_status", label)],
            {"relationship": label, "counterpart": "Sam"},
        ), "seed")
        block = build_memory_block(store, "u1", ["general"], ["general"], owner=True)
        summary = _person(block, "sam")
        assert summary["relationship_memory_changed"] is False
        assert summary["explicit_change_evidence_ids"] == []
        assert summary["effective_level"] == summary["level"]
    finally:
        store.close()


@pytest.mark.parametrize("relationship,level,counterpart", [
    ("mom", "L1", "Mom"),
    ("friend", "L2", "Sam"),
])
def test_single_declined_call_is_anomaly_without_level_change(tmp_path, relationship, level, counterpart):
    store = Store(tmp_path / f"decline-{relationship}.sqlite")
    try:
        _seed_relationship(store, "seed", counterpart, relationship, "always_answer", at_ms=D - timedelta(days=3),
                           predicate=f"{relationship}_priority", memory_type="relationship")
        store.ingest(_obs(
            "decline",
            [_claim(f"call_action_{relationship}", "decline", "behavioural", source="user_action", quality=0.9)],
            {"relationship": relationship, "counterpart": counterpart},
            start=D,
        ), "decline")
        block = build_memory_block(store, "u1", ["general"], ["general"], owner=True)
        summary = _person(block, counterpart.lower())
        assert summary["level"] == level
        assert summary["effective_level"] == level
        assert summary["anomaly"] is True
        assert summary["relationship_memory_changed"] is False
        assert summary["long_term_memory_affected"] is False
    finally:
        store.close()


def test_worklet2_per_person_correction_and_toggle_predictions():
    engine = _engine()
    try:
        ledger = engine.store.store
        _pattern(ledger, "call_action_friend", "reply_now", at_ms=NOW - 15 * DAY)
        _seed_relationship(ledger, "sam-friend", "Sam", "friend", "friend", at_ms=NOW - 10 * DAY)
        _seed_relationship(ledger, "alex-friend", "Alex", "friend", "friend", at_ms=NOW - 10 * DAY)

        before = _run(engine, NOW - 5 * DAY, "c_sam", "friend", "sam-before")
        assert _top(before["prediction"]) == "answer_call"

        _seed_relationship(ledger, "sam-removed", "Sam", "friend", "removed", at_ms=NOW - 4 * DAY,
                           source="user_correction")
        sam_after = _run(engine, NOW - 3 * DAY, "c_sam", "friend", "sam-after-removed")
        alex_after = _run(engine, NOW - 3 * DAY, "c_alex", "friend", "alex-after-removed")
        assert sam_after["memory_block"]["effective_level"] == "L3"
        assert sam_after["memory_block"]["relationship_memory_changed"] is True
        assert sam_after["prediction"]["action_status"] == "abstained"
        assert alex_after["memory_block"]["effective_level"] == "L2"
        assert alex_after["memory_block"]["relationship_memory_changed"] is False
        assert _top(alex_after["prediction"]) == "answer_call"

        _seed_relationship(ledger, "sam-friend-again", "Sam", "friend", "friend", at_ms=NOW - 2 * DAY,
                           source="user_correction")
        sam_again = _run(engine, NOW - 1 * DAY, "c_sam", "friend", "sam-friend-again")
        assert sam_again["memory_block"]["effective_level"] == "L2"
        assert sam_again["memory_block"]["relationship_memory_changed"] is False
        assert _top(sam_again["prediction"]) == "answer_call"
    finally:
        engine.store.store.close()


def test_worklet2_stranger_to_close_friend_uses_latest_statement():
    engine = _engine()
    try:
        ledger = engine.store.store
        _pattern(ledger, "call_action_friend", "reply_now", at_ms=NOW - 15 * DAY)
        _seed_relationship(ledger, "bob-stranger", "Bob", "stranger", "stranger", at_ms=NOW - 10 * DAY)
        _seed_relationship(ledger, "bob-close", "Bob", "close_friend", "close_friend", at_ms=NOW - 5 * DAY,
                           source="user_correction")
        decision = _run(engine, NOW, "c_bob", "friend", "bob-close-check")
        assert decision["memory_block"]["effective_level"] == "L1"
        assert _top(decision["prediction"]) == "answer_call"
    finally:
        engine.store.store.close()


@pytest.mark.parametrize("relationship,level,counterpart,hint,pattern", [
    ("family", "L1", "Mom", "family", "call_action_family"),
    ("friend", "L2", "Sam", "friend", "call_action_friend"),
])
def test_worklet2_declined_call_is_anomaly_and_does_not_change_prediction(
    relationship, level, counterpart, hint, pattern,
):
    engine = _engine()
    try:
        ledger = engine.store.store
        _pattern(ledger, pattern, "reply_now", at_ms=NOW - 15 * DAY)
        _seed_relationship(ledger, "seed", counterpart, relationship, "always_answer", at_ms=NOW - 10 * DAY,
                           predicate=f"{relationship}_priority")
        before = _run(engine, NOW - HOUR, f"c_{counterpart.lower()}", hint, "before-decline")
        assert _top(before["prediction"]) == "answer_call"
        ledger.ingest(_obs(
            "one-decline",
            [_claim(f"call_action_{relationship}", "decline", "behavioural", source="user_action", quality=0.9)],
            {"relationship": relationship, "counterpart": counterpart},
            ms=NOW - 10 * MIN,
        ), "one-decline")
        after = _run(engine, NOW, f"c_{counterpart.lower()}", hint, "after-decline")
        block = after["memory_block"]
        assert block["relationship_level"]["level"] == level
        assert block["effective_level"] == level
        assert block["anomaly"] is True
        assert block["relationship_memory_changed"] is False
        assert _top(after["prediction"]) == "answer_call"
    finally:
        engine.store.store.close()


@pytest.mark.parametrize("label,expected", [
    ("delivery partner", None), ("business partner", None), ("family doctor", None),
    ("ex boyfriend", None), ("ex-wife", None),
    ("Amma", "L1"), ("Appa", "L1"), ("grandma", "L1"), ("grandpa", "L1"), ("aunt", "L1"), ("uncle", "L1"),
    ("manager", "L2"), ("boss", "L2"), ("roommate", "L2"),
])
def test_worklet2_static_label_levels_and_prediction_unchanged(label, expected):
    engine = _engine()
    try:
        ledger = engine.store.store
        ledger.ingest(_obs(
            "static-label",
            [_claim("relationship_status", label)],
            {"relationship": label, "counterpart": "Sam"},
            ms=NOW - 5 * DAY,
        ), "static-label")
        decision = _run(engine, NOW, "c_sam", "friend", "static-" + label.replace(" ", "_"))
        level = decision["memory_block"]["relationship_level"]["level"]
        if expected is None:
            assert level != "L1"
        else:
            assert level == expected
        assert decision["memory_block"]["relationship_memory_changed"] is False
        assert decision["prediction"]["action_status"] == "abstained"
    finally:
        engine.store.store.close()


@pytest.mark.parametrize("label", ["complex_but_close", "flex_time_friend"])
def test_worklet2_ex_substring_labels_do_not_block_prediction(label):
    engine = _engine()
    try:
        ledger = engine.store.store
        _pattern(ledger, "call_action_friend", "reply_now", at_ms=NOW - 15 * DAY)
        store_obs = _obs(
            "label-seed",
            [_claim("relationship_status", label)],
            {"relationship": label, "counterpart": "Sam"},
            ms=NOW - 5 * DAY,
        )
        ledger.ingest(store_obs, "label-seed")
        decision = _run(engine, NOW, "c_sam", "friend", "label-" + label)
        assert decision["memory_block"]["relationship_memory_changed"] is False
        assert _top(decision["prediction"]) == "answer_call"
    finally:
        engine.store.store.close()
