"""LangGraph orchestration for the situaton-appraisal action agent.

The graph is deliberately small and inspectable::

    prepare -> retrieve_memories -> rules_and_pattern -> llm_final -> finalize

Every node keeps the existing guardrails in code: only authorized memories are
retrieved, citations must name ids returned by the retrieve node, proposed
memories stay pending, and any LLM/parse failure falls back to the
deterministic appraiser with ``mode='rules_fallback'``.  ``langgraph`` is an
optional dependency; when it is absent the caller gets an explicit
``LangGraphUnavailable`` error (or can use ``run_agent`` directly).
"""
from __future__ import annotations

import json
import time
from typing import Any, TypedDict

from prism_memory.appraise.appraiser import ACTIONS, appraise, predict
from .agent import CLAIMS, SYSTEM, Tools, _valid_final


class LangGraphUnavailable(RuntimeError):
    pass


class AgentState(TypedDict, total=False):
    snap: dict[str, Any]
    situation: dict[str, Any]
    retrieved_ids: list[str]
    retrieved: list[dict[str, Any]]
    rules: dict[str, Any]
    pattern: Any
    final: dict[str, Any] | None
    why: str | None
    trace: list[Any]
    messages: list[dict[str, Any]]


def langgraph_available() -> bool:
    try:
        import langgraph  # noqa: F401
        from langgraph.graph import END, START, StateGraph  # noqa: F401
        return True
    except ImportError:
        return False


def build_graph(tools: Tools, client):
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise LangGraphUnavailable("langgraph is not installed (pip install langgraph)") from exc

    def prepare(state: AgentState) -> AgentState:
        snap = state["snap"]
        return {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps({"situation": snap})},
            ],
            "trace": [],
            "final": None,
            "why": None,
        }

    def retrieve_memories(state: AgentState) -> AgentState:
        items = tools.retrieve_memories()
        return {
            "retrieved": items,
            "retrieved_ids": [m["id"] for m in items],
        }

    def rules_and_pattern(state: AgentState) -> AgentState:
        return {"rules": tools.rules_appraisal(), "pattern": tools.user_pattern()}

    def llm_final(state: AgentState) -> AgentState:
        prompt = {
            "situation": state["snap"],
            "retrieved_memories": state.get("retrieved", []),
            "rules_appraisal": state.get("rules"),
            "user_pattern": state.get("pattern"),
            "instruction": (
                "Return ONE JSON object {\"final\": {\"claim\": \"available|unavailable|uncertain\", "
                "\"confidence\": 0..1, \"ranked_actions\": [...], \"evidence\": [memory ids from "
                "retrieved_memories only], \"rationale\": \"one sentence\"}}. If memories are missing "
                "or conflict, use claim uncertain and rank propose_time first."
            ),
        }
        messages = list(state.get("messages") or []) + [
            {"role": "user", "content": json.dumps(prompt)},
        ]
        trace = list(state.get("trace") or [])
        try:
            reply = client.chat(messages)
            trace.append(reply)
            if isinstance(reply, dict) and "final" in reply:
                validated = _valid_final(reply["final"], set(state.get("retrieved_ids") or []))
                if validated is not None:
                    return {"final": validated, "trace": trace, "why": "ok"}
                return {"final": None, "trace": trace, "why": "invalid_final"}
            return {"final": None, "trace": trace, "why": "bad_shape"}
        except Exception as exc:  # malformed output / unavailable model
            return {"final": None, "trace": trace, "why": "llm_error:" + type(exc).__name__}

    def finalize(state: AgentState) -> AgentState:
        final = state.get("final")
        why = state.get("why")
        mode = "llm_agent"
        if final is None:
            rules = state.get("rules") or {}
            a = appraise(state["snap"], tools.memories)
            final = {
                "claim": a["claim"],
                "confidence": a["confidence"],
                "ranked_actions": [x for x, _ in predict(state["snap"], a)],
                "evidence": a["evidence"],
                "rationale": "rule-based fallback",
            }
            mode = "rules_fallback"
        return {"final": {**final, "mode": mode, "fallback_reason": None if mode == "llm_agent" else why}}

    graph = StateGraph(AgentState)
    graph.add_node("prepare", prepare)
    graph.add_node("retrieve_memories", retrieve_memories)
    graph.add_node("rules_and_pattern", rules_and_pattern)
    graph.add_node("llm_final", llm_final)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "retrieve_memories")
    graph.add_edge("retrieve_memories", "rules_and_pattern")
    graph.add_edge("rules_and_pattern", "llm_final")
    graph.add_edge("llm_final", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_langgraph_agent(client, snap, memories, user_memory=None, max_steps=4):
    """Run the compiled LangGraph and return a ``run_agent``-shaped result."""
    started = time.perf_counter()
    tools = Tools(snap, memories, user_memory)
    graph = build_graph(tools, client)
    initial: AgentState = {
        "snap": snap,
        "situation": snap,
        "retrieved_ids": [],
        "retrieved": [],
        "trace": [],
        "messages": [],
    }
    state = graph.invoke(initial, config={"recursion_limit": max(4, max_steps * 3)})
    final = state["final"]
    return {
        **final,
        "steps": len(state.get("trace") or []),
        "proposed_memories": tools.proposed,
        "authorization": "not_determined_by_memory",
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "messages_sent": state.get("messages") or [],
        "graph_backend": "langgraph",
        "retrieved_memory_ids": state.get("retrieved_ids") or [],
    }
