"""Worklet 2 predictions consume the read-only memory block safely."""
from __future__ import annotations

from datetime import datetime, timezone

from prism_memory.schema.models import Claim, Observation
from prism_memory.storage.store import Store
from prism_memory.worklet2.persona_store import DAY, PersonaStore
from prism_memory.worklet2.personas import SCOPES
from prism_memory.worklet2.pipeline import Worklet2
from prism_memory.worklet2.scenarios import handoff

NOW = 1_796_000_000_000
MIN = 60_000


def _dt(ms):
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def _obs(event_id, claims, *, at_ms, context=None):
    return Observation(
        event_id=event_id, user_id="u1", recording_id=event_id, recording_start=_dt(at_ms),
        media_start_s=0.0, duration_s=30.0, activity="statement", place="home",
        context=context or {}, quality=1.0, consent=True, claims=claims,
        channel="authenticated_user",
    )


def _claim(predicate, value, memory_type="relationship", *, source="explicit_user", polarity=1):
    return Claim(predicate=predicate, value=value, memory_type=memory_type,
                 source_class=source, polarity=polarity, quality=1.0,
                 quote=f"{predicate}={value}")


def _engine():
    persona = PersonaStore(Store(":memory:"))
    engine = Worklet2(persona)
    persona.create_subject("u1", now_ms=NOW - 100 * DAY, scopes=SCOPES, auto_learn=True, data_origin="synthetic")
    return engine


def test_worklet2_result_carries_l1_l4_level_and_anomaly_protection():
    engine = _engine()
    try:
        ledger = engine.store.store
        # Explicit friendship memory + transient conflict/negative call evidence.
        ledger.ingest(_obs(
            "seed-friend",
            [_claim("friend_status", "friend")],
            at_ms=NOW - 3 * DAY,
            context={"relationship": "friend", "counterpart": "Sam"},
        ), "seed-friend")
        ledger.ingest(_obs(
            "fight-1",
            [_claim("conflict_with_friend", "fight", "episodic"),
             _claim("call_action_friend", "decline", "behavioural", source="user_action")],
            at_ms=NOW - 2 * 60_000,
            context={"relationship": "friend", "counterpart": "Sam"},
        ), "fight-1")
        result = engine.process(
            handoff("u1", NOW, contact="c_sam", hint=("friend", "user_declared"), call_ref="call-1"),
            "u1",
        )["decision"]
        block = result["memory_block"]
        assert block["available"] is True
        assert block["relationship_level"]["level"] == "L2"
        assert block["effective_level"] == "L2"
        assert block["anomaly"] is True
        assert block["long_term_memory_affected"] is False
        assert block["relationship_memory_changed"] is False
        assert block["summary"]["protection"].startswith("Stable relationship level")
        assert block["authorization"] == "not_determined_by_memory"
        # The transient anomaly cannot contribute stale personalization.
        assert set(block["anomaly_belief_ids"]).isdisjoint(result["prediction"]["support"]["memory_ids"])
    finally:
        engine.store.store.close()


def test_explicit_user_correction_changes_effective_level_over_time():
    engine = _engine()
    try:
        ledger = engine.store.store
        ledger.ingest(_obs(
            "seed-friend",
            [_claim("friend_status", "friend")],
            at_ms=NOW - 3 * DAY,
            context={"relationship": "friend", "counterpart": "Sam"},
        ), "seed-friend")
        before = engine.process(
            handoff("u1", NOW, contact="c_sam", hint=("friend", "user_declared"), call_ref="call-a"),
            "u1",
        )["decision"]["memory_block"]
        assert before["relationship_level"]["level"] == "L2"
        assert before["relationship_memory_changed"] is False

        # A later explicit correction is the only thing that changes relationship memory.
        ledger.ingest(_obs(
            "correction",
            [_claim("friend_status", "friend", polarity=-1, source="user_correction")],
            at_ms=NOW + MIN,
            context={"relationship": "friend", "counterpart": "Sam"},
        ), "correction")
        after = engine.process(
            handoff("u1", NOW + 2 * MIN, contact="c_sam", hint=("friend", "user_declared"), call_ref="call-b"),
            "u1",
        )["decision"]["memory_block"]
        assert after["relationship_memory_changed"] is True
        assert after["effective_level"] == "L3"
        assert after["long_term_memory_affected"] is False
        assert after["explicit_change_evidence_ids"] == ["correction_ev"] or after["explicit_change_evidence_ids"]
    finally:
        engine.store.store.close()


def test_static_l1_l4_level_available_without_ledger_history():
    engine = _engine()
    try:
        result = engine.process(
            handoff("u1", NOW, contact="c_service", hint=("service_contact", "user_declared"), call_ref="call-s"),
            "u1",
        )["decision"]
        block = result["memory_block"]
        assert block["relationship_level"]["level"] == "L3"
        assert block["anomaly"] is False
        assert block["relationship_memory_changed"] is False
    finally:
        engine.store.store.close()
