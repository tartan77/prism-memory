"""Optional LangGraph agent: fallback contract and graph execution when installed."""
import json

import pytest

from prism_memory.agentic.langgraph_agent import (
    LangGraphUnavailable,
    build_graph,
    langgraph_available,
    run_langgraph_agent,
)
from prism_memory.agentic.agent import Tools
from prism_memory.appraise.appraiser import appraise, predict


class StubClient:
    model = "stub"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        return self.reply


def _scenario():
    from prism_memory.appraise.eval import scenarios
    return scenarios()[0]


def test_missing_langgraph_raises_clear_error(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def blocked(name, *a, **kw):
        if name.startswith("langgraph"):
            raise ImportError("no langgraph")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", blocked)
    assert langgraph_available() is False
    with pytest.raises(LangGraphUnavailable, match="langgraph"):
        build_graph(Tools({"snapshot": {}}, []), StubClient({}))


@pytest.mark.skipif(not langgraph_available(), reason="langgraph optional dependency not installed")
def test_langgraph_agent_uses_valid_llm_final_and_validates_citations():
    x = _scenario()
    tools = Tools(x["snapshot"], x["memories"])
    retrieved = tools.retrieve_memories()
    evidence = [retrieved[0]["id"]] if retrieved else []
    reply = {"final": {"claim": x["expected_claim"], "confidence": 0.8, "ranked_actions": [x["expected_action"]],
                       "evidence": evidence, "rationale": "grounded"}}
    out = run_langgraph_agent(StubClient(reply), x["snapshot"], x["memories"])
    assert out["graph_backend"] == "langgraph" and out["mode"] == "llm_agent"
    assert out["authorization"] == "not_determined_by_memory"
    assert set(out["evidence"]).issubset(set(out["retrieved_memory_ids"]))


@pytest.mark.skipif(not langgraph_available(), reason="langgraph optional dependency not installed")
def test_langgraph_agent_rejects_ungrounded_citation_and_falls_back():
    x = _scenario()
    reply = {"final": {"claim": "available", "confidence": 0.9, "ranked_actions": ["reply_now"],
                       "evidence": ["made_up_id"], "rationale": "hallucinated"}}
    out = run_langgraph_agent(StubClient(reply), x["snapshot"], x["memories"])
    assert out["mode"] == "rules_fallback" and out["fallback_reason"] == "invalid_final"
    a = appraise(x["snapshot"], x["memories"])
    assert out["claim"] == a["claim"]
    assert out["ranked_actions"] == [k for k, _ in predict(x["snapshot"], a)]
    assert out["authorization"] == "not_determined_by_memory"
