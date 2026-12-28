import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.storage.store import Store

BASE = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)


@pytest.fixture
def learning_client(monkeypatch):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS", json.dumps({
        "owner": {
            "user_id": "demo-persona", "role": "owner",
            "scopes": ["general", "private"],
            "sensitivities": ["general", "private", "sensitive"],
        },
        "reader": {
            "user_id": "demo-persona", "role": "reader",
            "scopes": ["general"], "sensitivities": ["general"],
        },
    }))
    store = Store(":memory:")
    app = create_app(store)
    app.state.learning_demo = True
    with TestClient(app) as client:
        yield client
    store.close()


def headers(token="owner"):
    return {"Authorization": "Bearer " + token, "Idempotency-Key": uuid.uuid4().hex}


def test_learning_demo_page_is_offline_and_has_learning_phases(learning_client):
    r = learning_client.get("/learning-demo")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    for text in (
        "Watch PRISM learn",
        "Learning phase",
        "Teach observation",
        "not_determined_by_memory",
        "authorization",
    ):
        assert text in r.text
    assert "https://" not in r.text and "http://" not in r.text
    assert "/v1/learning-demo/reset" not in learning_client.get("/openapi.json").text


def test_learning_demo_reset_requires_owner_and_explicit_enable(monkeypatch):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS", json.dumps({
        "owner": {
            "user_id": "demo-persona", "role": "owner",
            "scopes": ["general", "private"],
            "sensitivities": ["general", "private", "sensitive"],
        },
        "reader": {
            "user_id": "demo-persona", "role": "reader",
            "scopes": ["general"], "sensitivities": ["general"],
        },
    }))
    store = Store(":memory:")
    app = create_app(store)
    with TestClient(app) as client:
        assert client.post("/v1/learning-demo/reset", json={}, headers=headers()).status_code == 404
        assert client.post("/v1/learning-demo/reset", json={}).status_code == 401
        app.state.learning_demo = True
        assert client.post("/v1/learning-demo/reset", json={}, headers=headers("reader")).status_code == 403
        r = client.post("/v1/learning-demo/reset", json={}, headers=headers())
        assert r.status_code == 200
        assert r.json() == {
            "reset": True, "user_id": "demo-persona",
            "authorization": "not_determined_by_memory",
        }
    store.close()


def observation(index, value="decline"):
    event_id = f"obs-{index}"
    return {
        "event_id": event_id,
        "user_id": "demo-persona",
        "recording_id": "demo-rec-" + event_id,
        "media_start_s": 0,
        "duration_s": 30,
        "recording_start": (BASE + timedelta(days=index)).isoformat(),
        "activity": "meeting",
        "place": "office",
        "context": {},
        "signals": {"call_event": "declined", "ambient_sound": "speech"},
        "unavailable": {},
        "quality": 0.9,
        "claims": [{
            "predicate": "call_action_colleague", "value": value,
            "memory_type": "behavioural", "source_class": "user_action",
            "polarity": 1, "quality": 0.9,
        }],
        "text": "Synthetic observation",
        "raw_reference": event_id,
        "consent_scope": "general", "sensitivity": "general",
        "consent": True, "channel": "perception",
    }


def claim_body():
    return {
        "user_id": "demo-persona",
        "snapshot": {
            "activity": "meeting", "relationship": "colleague",
            "counterpart": "Alice", "urgency": "low",
            "part_of_day": "morning",
        },
        "event": {"event_type": "incoming_call"},
    }


def test_learning_demo_flow_observes_reinforces_corrects_and_resets(learning_client):
    c = learning_client
    assert c.get("/v1/beliefs", headers=headers()).json()["memories"] == []

    for i in range(3):
        r = c.post("/v1/workbench/run", headers=headers(), json={
            "snapshot": observation(i), "question": "", "k": 5,
            "include_candidates": True, "allow_external": False,
        })
        assert r.status_code == 200, r.text
        receipt = r.json()["observation_memories"]
        assert receipt[0]["predicate"] == "call_action_colleague"
        if i < 2:
            assert receipt[0]["epistemic_status"] == "candidate"
            assert receipt[0]["approval_status"] == "pending"
        else:
            assert receipt[0]["epistemic_status"] == "active"
            assert receipt[0]["approval_status"] == "approved"

    belief = c.get("/v1/beliefs", headers=headers()).json()["memories"][0]
    assert belief["value"] == "decline"
    assert len(belief["evidence_ids"]) == 3
    assert 0.65 < belief["confidence"] < 0.95

    pred = c.post("/v1/claim", headers=headers(), json=claim_body()).json()
    assert pred["predicted_user_actions"][0]["action"] == "decline_call"
    assert pred["authorization"] == "not_determined_by_memory"
    assert pred["retrieved_memories"][0]["memory_id"] == belief["id"]
    assert pred["claim"]["meaning_for_user"].startswith("Appraisal outcome: unavailable.")

    text = "When my colleague calls during a meeting, I usually wait and reply after the meeting."
    r = c.post("/v1/ingest/message", headers=headers(), json={
        "user_id": "demo-persona", "event_id": "msg-1", "text": text,
        "occurred_at": (BASE + timedelta(days=4)).isoformat(),
        "consent": True, "consent_scope": "general", "sensitivity": "general",
        "claims": [{
            "predicate": "call_action_colleague", "value": "wait",
            "quote": text, "memory_type": "behavioural",
        }],
    })
    assert r.status_code == 200 and r.json()["ingested"] is True
    beliefs = c.get("/v1/beliefs", headers=headers()).json()["memories"]
    assert {(b["predicate"], b["value"], b["epistemic_status"], b["approval_status"])
            for b in beliefs} == {
        ("call_action_colleague", "decline", "active", "approved"),
        ("call_action_colleague", "wait", "active", "approved"),
    }

    r = c.post("/v1/feedback", headers=headers(), json={
        "user_id": "demo-persona", "memory_id": belief["id"],
        "action": "correct", "value": "propose_time",
        "event_id": "fb-1",
        "occurred_at": (BASE + timedelta(days=5)).isoformat(),
    })
    assert r.status_code == 200 and r.json()["ingested"] is True
    beliefs = c.get("/v1/beliefs", headers=headers()).json()["memories"]
    old = next(b for b in beliefs if b["id"] == belief["id"])
    assert old["epistemic_status"] == "retracted"
    assert any(b["value"] == "propose_time" and b["epistemic_status"] == "active"
               and b["approval_status"] == "approved" for b in beliefs)

    r = c.put("/v1/policies", headers=headers(), json={
        "user_id": "demo-persona", "policy_id": "demo-meeting-boundary",
        "scope": "general", "text": "Please do not disturb me in meetings.",
    })
    assert r.status_code == 200
    assert c.get("/v1/policies", headers=headers()).json()["policies"][0]["id"] == "demo-meeting-boundary"

    assert c.post("/v1/learning-demo/reset", headers=headers(), json={}).status_code == 200
    assert c.get("/v1/beliefs", headers=headers()).json()["memories"] == []
    assert c.get("/v1/policies", headers=headers()).json()["policies"] == []
    reset_pred = c.post("/v1/claim", headers=headers(), json=claim_body()).json()
    assert reset_pred["prediction_status"] == "abstained" and reset_pred["predicted_user_actions"] == []
    assert reset_pred["authorization"] == "not_determined_by_memory"
    assert reset_pred["retrieved_memories"] == []
