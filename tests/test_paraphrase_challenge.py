"""Paraphrase challenge builder and QA LangGraph fallback contract."""
import json

import pytest

from prism_memory.agentic.qa_langgraph import (
    qa_langgraph_available,
    run_langgraph_qa_agent,
)
from prism_memory.eval.paraphrase import VERB, build


def test_paraphrase_challenge_hides_predicate_names_and_preserves_labels(tmp_path):
    src = tmp_path / "tiny.json"
    src.write_text(json.dumps({
        "personas": [{
            "user_id": "u0",
            "events": [],
            "questions": [
                {"id": "q1", "type": "current", "query": "What is the current drinks_tea?",
                 "predicates": ["drinks_tea"], "context": {}, "options": ["yes", "no", "not enough information"],
                 "answer": "yes", "as_of": None},
                {"id": "q2", "type": "past", "query": "What was drinks_tea before October 12?",
                 "predicates": ["drinks_tea"], "context": {}, "options": ["yes", "no", "not enough information"],
                 "answer": "no", "as_of": "2026-10-12T08:00:00+00:00"},
                {"id": "q3", "type": "context", "query": "drinks_tea in office?",
                 "predicates": ["drinks_tea"], "context": {"place": "office"},
                 "options": ["yes", "no", "not enough information"], "answer": "not enough information", "as_of": None},
                {"id": "q4", "type": "bundle", "query": "Current states: drinks_tea, uses_focus_mode",
                 "predicates": ["drinks_tea", "uses_focus_mode"], "context": {},
                 "options": ["yes | no"], "answer": "yes | no", "as_of": None},
                {"id": "q5", "type": "unanswerable", "query": "What is the current favourite orchestra?",
                 "predicates": ["favourite_orchestra"], "context": {}, "options": ["yes", "no", "not enough information"],
                 "answer": "not enough information", "as_of": None},
            ],
        }],
    }), encoding="utf-8")
    obj = build("dev", src)
    qs = obj["personas"][0]["questions"]
    assert len(qs) == 5
    for q in qs:
        for pred in VERB:
            assert pred not in q["query"].lower()
        assert q["query"] != q["paraphrase_of_query"]
    assert qs[0]["answer"] == "yes" and qs[0]["query"].startswith("Does the user currently")
    assert qs[1]["as_of"] == "2026-10-12T08:00:00+00:00"
    assert qs[2]["context"] == {"place": "office"}
    assert qs[3]["answer"] == "yes | no" and "drinks_tea" not in qs[3]["query"]
    assert qs[4]["type"] == "unanswerable"


class StubClient:
    model = "stub"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        return self.reply


DOCS = [{
    "id": "d1", "group": "drinks_tea", "value": "yes",
    "text": "drinks_tea yes; {}; 2026-10-01", "time": "2026-10-01",
    "context": {}, "evidence": ["e1"], "source": "belief",
}]
PUBLIC = {
    "query": "Does the user drink tea?", "context": {}, "as_of": None,
    "options": ["yes", "no", "not enough information"], "type": "current",
}


@pytest.mark.skipif(not qa_langgraph_available(), reason="langgraph optional dependency not installed")
def test_qa_langgraph_accepts_grounded_answer_and_blocks_bad_citation():
    ok = run_langgraph_qa_agent(StubClient({"answer": "yes", "evidence": ["d1"]}), PUBLIC, DOCS)
    assert ok["answer"] == "yes" and ok["mode"] == "llm_agent"
    assert ok["graph_backend"] == "langgraph" and ok["evidence"] == ["d1"]
    assert ok["authorization"] == "not_determined_by_memory"
    bad = run_langgraph_qa_agent(StubClient({"answer": "yes", "evidence": ["nope"]}), PUBLIC, DOCS)
    assert bad["mode"] == "rules_fallback" and bad["fallback_reason"] == "ungrounded_evidence"
    assert bad["answer"] == "not enough information"
    invalid = run_langgraph_qa_agent(StubClient({"answer": "maybe", "evidence": []}), PUBLIC, DOCS)
    assert invalid["mode"] == "rules_fallback" and invalid["fallback_reason"] == "invalid_answer"
