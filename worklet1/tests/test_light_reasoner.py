"""The light reasoner: rules state the facts, a small model may only word them."""
import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from perception_engine.interpreters.android.semantic.light_reasoner import Fact, LightReasoner, facts_from, is_faithful
from prism_sensor import server
from prism_sensor.ingest_store import IngestStore
from prism_sensor.semantic_interpretation import legacy_summary_fields

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "schemas" / "prism_semantic_interpretation.schema.json").read_text())
WINDOW = {"window_start": "2026-12-29T12:00:00Z", "window_end": "2026-12-29T12:00:30Z"}


def seen(state, confidence=0.7, **evidence):
    return {"factor": "x", "state": state, "status": "observed", "confidence": confidence,
            "evidence": [evidence] if evidence else [], "details": {}}


def call(state, confidence=1.0, **about):
    return seen(state, confidence, signal="call_event", count=1, calls=[about])


ON_A_WALK = {"communication": call("in_call", known_contact=True), "movement": seen("walking", 0.8, signal="step_count", latest=20),
             "device_usage": seen("screen_inactive", signal="screen_state", latest=False)}


class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def generate_json(self, messages, schema=None):
        self.prompts.append(messages[-1]["content"])
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {"sentence": answer}


def reason(llm, outputs):
    reasoner = LightReasoner(llm_client=llm)
    return reasoner, reasoner.reason(outputs, **WINDOW)


@pytest.mark.parametrize("outputs, expected", [
    (ON_A_WALK, ["on a phone call with a saved contact", "walking", "screen off"]),
    ({"communication": call("in_call", known_contact=False, returns_unanswered_call=True)},
     ["on a phone call with someone outside the contacts, returning an unanswered call"]),
    ({"communication": call("missed_call", known_contact=True, missed_from_same_caller_24h=3)},
     ["missed a call from a saved contact, 3 missed calls from them in 24 hours"]),
    ({"communication": call("call_ended", duration_seconds=251.4)}, ["phone call ended after about 4 minutes"]),
    ({"communication": call("call_ended", duration_seconds=4.7)}, ["phone call ended after 5 seconds"]),
    ({"movement": seen("stationary"), "device_usage": seen("screen_active", signal="foreground_app_usage",
      seconds_by_category={"social": 20.0, "other": 25.0})}, ["phone lying still", "screen on", "using social apps"]),
    ({"sleep_rest": seen("sleep_recorded", 0.8, signal="sleep_summary", duration_hours=7.5)}, ["watch recorded 7.5 hours of sleep"]),
    ({"movement": seen("movement_data_available", None)}, []),
])
def test_facts_come_from_the_rules(outputs, expected):
    assert [fact.text for fact in facts_from(outputs)] == expected


def test_nobody_rests_during_a_call():
    resting = {"sleep_rest": seen("rest_candidate", 0.35)}
    assert [f.text for f in facts_from(resting)] == ["possibly resting"]
    assert "possibly resting" not in [f.text for f in facts_from(ON_A_WALK | resting)]


def test_a_faithful_sentence_is_used_with_the_confidence_of_the_rules():
    sentence = "The user is walking while on a phone call with a saved contact, and the screen is off."
    reasoner, result = reason(FakeLLM(sentence), ON_A_WALK)
    assert reasoner.last_reasoning_status == "completed"
    Draft202012Validator(SCHEMA).validate(result)
    assert result["activity_understanding"]["activity_category"] == "in_call"
    assert result["overall_confidence"] == 1.0
    assert result["emotional_understanding"]["possible_emotion"] is None
    assert legacy_summary_fields(result)["summary"] == sentence


@pytest.mark.parametrize("invented", [
    "Walking to work on a phone call with a saved contact, screen off.",
    "On a phone call with an unknown contact while walking, screen off.",
    "Walking down the street on a phone call with a saved contact, screen off.",
    "On a phone call with a saved contact, screen off.",
    "On a phone call with a saved contact while walking, screen on.",
    "On 2 phone calls with a saved contact while walking, screen off.",
    "",
])
def test_added_changed_or_dropped_facts_fall_back_to_the_rules(invented):
    assert not is_faithful(invented, facts_from(ON_A_WALK))
    reasoner, result = reason(FakeLLM(invented), ON_A_WALK)
    assert reasoner.last_reasoning_status == "not_completed"
    Draft202012Validator(SCHEMA).validate(result)
    assert legacy_summary_fields(result)["summary"] == "On a phone call with a saved contact, walking, screen off."


@pytest.mark.parametrize("facts, sentence, faithful", [
    (["on a phone call", "phone lying still", "screen off"], "The phone was on a phone call while it lies still with its screen turned off.", True),
    (["phone call ended after about 9 minutes", "on foot"], "The phone call ended after approximately 9 minutes, while walking on foot.", True),
    (["phone call ended after about 9 minutes", "on foot"], "The phone call ended after 4 minutes, while on foot.", False),
    (["on a phone call", "on foot"], "The user is walking to the phone for a call.", False),
    (["missed a call from a saved contact", "screen on"], "Missed a call to a saved contact, screen on.", False),
    (["walking", "screen on"], "The user is walking, not looking, with the screen on.", False),
])
def test_other_wording_is_fine_but_other_facts_are_not(facts, sentence, faithful):
    assert is_faithful(sentence, [Fact(text, "x", 1.0) for text in facts]) is faithful


def test_the_model_is_asked_once_per_situation_and_never_sees_raw_data():
    llm = FakeLLM("bad answer", "The user is walking and the screen is off.")
    reasoner, _ = reason(llm, ON_A_WALK)
    reasoner.reason(ON_A_WALK, **WINDOW)
    quiet = {k: v for k, v in ON_A_WALK.items() if k != "communication"}
    for _ in range(3):
        assert reasoner.reason(quiet, **WINDOW)["overall_confidence"] == 0.8
        assert reasoner.last_reasoning_status == "completed"
    assert len(llm.prompts) == 2 and len(llm.prompts[0]) < 200
    assert "step_count" not in llm.prompts[0]


def test_an_unreachable_model_is_tried_again():
    llm = FakeLLM(RuntimeError("Cannot reach Ollama: refused"), "Walking with the screen off.")
    quiet = {k: v for k, v in ON_A_WALK.items() if k != "communication"}
    reasoner, first = reason(llm, quiet)
    assert reasoner.last_reasoning_status == "not_completed"
    assert "Cannot reach Ollama" in first["uncertainty"]["missing_information"][0]
    reasoner.reason(quiet, **WINDOW)
    assert reasoner.last_reasoning_status == "completed"


def test_one_fact_or_none_needs_no_model():
    llm = FakeLLM()
    reasoner, result = reason(llm, {"movement": seen("walking", 0.8)})
    assert legacy_summary_fields(result)["summary"] == "Walking."
    _, empty = reason(llm, {"movement": seen("movement_data_available", None)})
    Draft202012Validator(SCHEMA).validate(empty)
    assert empty["overall_confidence"] == 0 and empty["activity_understanding"]["primary_activity"] is None


def test_windows_skipped_for_lag_still_get_the_rules_sentence():
    reasoner = LightReasoner(llm_client=FakeLLM())
    result = reasoner.record_without_reasoning(ON_A_WALK, **WINDOW, reason="Backlog window; LLM skipped.")
    assert reasoner.last_reasoning_status == "skipped_backlog"
    assert legacy_summary_fields(result)["summary"].startswith("On a phone call")


@pytest.mark.parametrize("reasoning, model, expected", [
    ("light", None, "qwen2.5:1.5b"), ("full", None, "qwen3.5:9b"), ("light", "other:3b", "other:3b")])
def test_hub_picks_the_reasoner(tmp_path, reasoning, model, expected):
    args = argparse.Namespace(reasoning=reasoning, llm_model=model, ollama_url="http://x", no_llm=False,
                              close_grace_seconds=30, idle_close_seconds=90, llm_max_lag_seconds=300)
    store = IngestStore(tmp_path / "x.sqlite3")
    reasoner = server.build_processor(store, args).reasoner_for("s")
    assert isinstance(reasoner, LightReasoner) == (reasoning == "light")
    assert reasoner.llm.model == expected
    store.close()
