"""Live Worklet 1 and Worklet 3 contract integration over both HTTP paths.

Worklet 1 (``perception``) writes handoffs through ``/v1/ingest/handoff`` and
``/v2/handoff``. Worklet 3 (``worklet3``) may read claims, never raw beliefs or
memories, and may submit only pending observations as feedback. The owner
remains the only role that can approve, correct, or erase memories.
"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.eval.personas4 import generate_personas4, seed_personas4
from prism_memory.storage.store import Store
from prism_memory.worklet2 import contracts
from prism_memory.worklet2.scenarios import handoff

UID = "meera"
TOKENS = {
    "owner": {"user_id": UID, "role": "owner", "scopes": ["general"], "sensitivities": ["general"]},
    "perception": {"user_id": UID, "role": "perception", "scopes": ["general"], "sensitivities": ["general"]},
    "worklet3": {"user_id": UID, "role": "worklet3", "scopes": ["general"], "sensitivities": ["general"]},
    "reader": {"user_id": UID, "role": "reader", "scopes": ["general"], "sensitivities": ["general"]},
}


def _auth(role):
    return {"Authorization": "Bearer " + role, "Idempotency-Key": "live-" + role}


def _v1_handoff():
    return {
        "event_id": "w1-live-1",
        "user_id": UID,
        "recording_id": "rec-live-1",
        "recording_start": "2026-12-01T09:00:00Z",
        "media_start_s": 0,
        "duration_s": 30,
        "activity": "meeting",
        "place": "office",
        "quality": 0.67,
        "consent": True,
        "claims": [
            {
                "predicate": "call_action_mom",
                "value": "decline",
                "memory_type": "behavioural",
                "source_class": "user_action",
                "polarity": 1,
                "quality": 0.67,
            }
        ],
    }


def test_v1_live_handoff_and_claim_roles(monkeypatch):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS", json.dumps(TOKENS))
    monkeypatch.delenv("LLM_MODEL", raising=False)
    store = Store(":memory:")
    try:
        seed_personas4(store, generate_personas4(events_per_persona=24))
        with TestClient(create_app(store)) as c:
            # Worklet 1 can submit a provisional handoff; Worklet 3 cannot write.
            r = c.post("/v1/ingest/handoff", headers=_auth("perception"), json=_v1_handoff())
            assert r.status_code == 200, r.text
            assert r.json() == {"ingested": True, "schema_version": "1.0"}
            assert c.post("/v1/ingest/handoff", headers=_auth("worklet3"), json=_v1_handoff() | {"event_id": "w1-live-2"}).status_code == 403

            # Worklet 3 reads the claim contract for the same user/scope.
            body = {
                "user_id": UID,
                "snapshot": {"relationship": "mom", "activity": "meeting", "place": "office", "part_of_day": "morning", "urgency": "low"},
                "event": {"event_id": "call-live-1", "event_type": "incoming_call", "channel": "phone_call"},
                "data_origin": "synthetic",
            }
            r = c.post("/v1/claim", headers={**_auth("worklet3"), "X-Correlation-ID": "live-corr-1"}, json=body)
            assert r.status_code == 200, r.text
            claim = r.json()
            assert claim["contract"] == "w2_to_w3.claim.v1"
            assert claim["authorization"] == "not_determined_by_memory"
            assert claim["advisory"]["authoritative"] is False
            assert r.headers["X-Correlation-ID"] == claim["correlation_id"]

            # Worklet 3 is claim-only: raw belief/memory views and writes stay closed.
            for path in ("/v1/beliefs", "/v1/memory-block", "/v1/personas"):
                assert c.get(path, headers=_auth("worklet3")).status_code == 403, path
            assert c.post("/v1/feedback", headers=_auth("worklet3"), json={"user_id": UID, "memory_id": claim["memory"]["memory_ids"][0], "action": "confirm", "event_id": "fb-live", "occurred_at": "2026-12-02T00:00:00Z"}).status_code == 403
            # Worklet 1 is not a claim reader.
            assert c.post("/v1/claim", headers=_auth("perception"), json=body).status_code == 403
            # Cross-user tokens cannot claim another persona's memory.
            other = dict(TOKENS["worklet3"], user_id="aarav")
            monkeypatch.setenv("PRISM_CLIENT_TOKENS", json.dumps(TOKENS | {"other": other}))
            assert c.post("/v1/claim", headers=_auth("other"), json=body).status_code == 403
    finally:
        store.close()


def test_v2_handoff_claim_feedback_contract_flow_round_trip(monkeypatch, tmp_path):
    monkeypatch.setenv("PRISM_CLIENT_TOKENS", json.dumps(TOKENS))
    monkeypatch.delenv("PRISM_W2_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    store = Store(":memory:")
    import time
    now = int(time.time() * 1000)
    try:
        with TestClient(create_app(store)) as c:
            def call(role, method, path, **kw):
                return c.request(method, path, headers={"Authorization": "Bearer " + role}, **kw)

            assert call("owner", "PUT", "/v2/consent", json={"scopes": ["retrieval", "appraisal", "prediction", "learning"]}).status_code == 200
            assert call("owner", "PUT", "/v2/contacts", json={"contact_ref": "c_mom", "relationship": "family", "closeness": "close", "name": "Maa", "address_as": "Maa"}).status_code == 200
            h = handoff(UID, now + 1000, contact="c_mom", engagement="free", event_id="evt_live", call_ref="call_live")
            r = call("perception", "POST", "/v2/handoff", json=h)
            assert r.status_code == 200, r.text
            assert r.json() == {"handoff_id": h["handoff_id"], "accepted": True}

            full = call("worklet3", "GET", "/v2/events/evt_live/claim").json()
            lean = call("worklet3", "GET", "/v2/events/evt_live/claim?format=lean").json()
            contracts.check("claim_v1", full["claim"])
            contracts.check("claim_v1_lean", lean["claim"])
            assert lean["claim"]["contract_version"] == "1.3.0-lean"
            assert full["claim"]["advisory"]["authoritative"] is False
            assert full["claim"]["claim_id"] and full["claim"]["prediction_id"]

            # Worklet 3 can only submit a pending observation; the owner approves learning.
            fb = {
                "schema_version": "1.1.0",
                "context_ref": {k: full["claim"][k] for k in ("subject_ref", "correlation_id", "data_origin")} | {"handoff_id": h["handoff_id"], "event_id": "evt_live"},
                "feedback_id": "fb_live_w3",
                "prediction_id": full["claim"]["prediction_id"],
                "claim_id": full["claim"]["claim_id"],
                "in_reply_to_action_id": "act_live_1",
                "observed_at_unix_ms": now,
                "received_at_unix_ms": now,
                "actor": "sender",
                "observation": "sender_replied",
                "actual_user_action": None,
                "outcome_labels": [],
                "source": "observed",
                "source_ref": "act_live_1",
                "review": {"status": "pending", "review_ref": None, "reviewer_ref": None, "reviewed_at_unix_ms": None},
                "consent_ref": None,
                "learning_status": "pending",
                "supersedes_feedback_id": None,
            }
            assert call("worklet3", "POST", "/v2/feedback", json=fb).status_code == 200
            assert call("worklet3", "POST", "/v2/feedback", json=fb | {"feedback_id": "fb_bad", "actor": "user", "actual_user_action": "answer_call"}).status_code == 403
            assert call("worklet3", "GET", "/v2/memory").status_code == 403
            assert call("perception", "GET", "/v2/events/evt_live/claim").status_code == 403
            assert call("owner", "POST", "/v2/events/evt_live/action", json={"action": "answer_call"}).status_code == 200
            contracts.check("persona_memory", call("owner", "GET", "/v2/memory").json())
    finally:
        store.close()
