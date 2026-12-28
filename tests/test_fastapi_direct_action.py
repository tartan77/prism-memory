"""FastAPI action endpoint supports the single-call direct strategy without reply text."""
import json
import os
from fastapi.testclient import TestClient

from prism_memory.api.app import create_app
from prism_memory.eval.personas4 import generate_personas4, seed_personas4
from prism_memory.storage.store import Store


def test_predict_action_direct_strategy_route(monkeypatch):
    tok = "direct-token"
    monkeypatch.setenv("PRISM_CLIENT_TOKENS", json.dumps({tok: {"user_id": "meera", "role": "owner", "scopes": ["general"], "sensitivities": ["general"]}}))
    monkeypatch.delenv("LLM_MODEL", raising=False)
    s = Store(":memory:")
    try:
        seed_personas4(s, generate_personas4(events_per_persona=24))
        with TestClient(create_app(s)) as c:
            r = c.post("/v1/agent/predict-action", headers={"Authorization": "Bearer " + tok},
                       json={"user_id": "meera", "relationship": "mom", "activity": "meeting", "strategy": "direct"})
            assert r.status_code == 200
            d = r.json()
            assert d["action"] in ("reply_now", "wait", "decline", "propose_time")
            assert d["authorization"] == "not_determined_by_memory"
            assert "reply_as_persona" not in d
            assert d["mode"] == "memory_fallback"  # no LLM configured; honest fallback
            bad = c.post("/v1/agent/predict-action", headers={"Authorization": "Bearer " + tok},
                         json={"user_id": "meera", "relationship": "mom", "strategy": "other"})
            assert bad.status_code == 422
    finally:
        s.close()
