"""A small model's share of the work: the rules state the facts, and the model may only word them.

Small models invent places, people and certainty. So the facts, the category and the confidence always come from the
interpreters, and a sentence that adds, changes or drops a fact is replaced by one the rules wrote.
"""
from collections import OrderedDict
from dataclasses import dataclass
import re

from .android_semantic_reasoner import AndroidSemanticReasoner, ReasonerConfig
from .llm_client import OllamaClient

LIGHT_MODEL = "qwen2.5:1.5b"
MAX_REMEMBERED = 100
SENTENCE_SCHEMA = {"type": "object", "properties": {"sentence": {"type": "string", "maxLength": 240}}, "required": ["sentence"]}
SYSTEM_PROMPT = """Join the facts about a phone user into one short, natural English sentence.
Keep every fact and every number. Reuse the words of the facts. Add nothing: no places, reasons, people or feelings.
Example facts: on a phone call; walking; screen on
Example answer: {"sentence": "The user is walking while on a phone call, with the screen on."}"""

# Words that carry no fact of their own. "to" and "from" are left out: they decide who called whom.
FILLER = frozenset("a an the is are was were be been being has have had and while user person they them their now "
                   "currently also at in on of with it its as same time during when turned remained".split())
# Other words for the same thing.
SAME = {"lies": "lying", "approximately": "about"}
LIVE_CALL = {"in_call", "incoming_call_ringing", "outgoing_call_dialing"}
CALLS = {
    "in_call": "on a phone call{with}", "incoming_call_ringing": "phone ringing with a call{from}",
    "outgoing_call_dialing": "calling{whom}", "outgoing_call_not_answered": "call{to} left unanswered",
    "missed_call": "missed a call{from}", "declined_call": "declined a call{from}", "call_ended": "phone call{with} ended",
}
MOVEMENT = {"walking": "walking", "on_foot": "on foot", "stationary": "phone lying still", "still": "phone lying still",
            "walking_or_step_motion": "taking steps", "movement_detected": "phone moving"}
NOT_A_FACT = {"unknown", "movement_data_available", "step_summary_available"}


@dataclass(frozen=True)
class Fact:
    text: str
    category: str
    confidence: float


def _evidence(observation, signal):
    return next((e for e in observation.get("evidence") or [] if isinstance(e, dict) and e.get("signal") == signal), {})


def _duration(seconds):
    if seconds < 90:
        return f"{round(seconds)} seconds"
    return f"about {round(seconds / 60)} minutes"


def _call_text(state, observation):
    calls = _evidence(observation, "call_event").get("calls") or [{}]
    wanted = {"in_call": "answered", "incoming_call_ringing": "ringing", "outgoing_call_dialing": "dialing"}.get(state)
    call = next((c for c in reversed(calls) if wanted is None or c.get("status") in (wanted, None)), calls[-1])
    who = {True: "a saved contact", False: "someone outside the contacts"}.get(call.get("known_contact"))
    text = CALLS[state].format(**{key: f" {key} {who}" if who else "" for key in ("with", "from", "to")},
                               whom=f" {who or 'someone'}")
    if state == "call_ended" and call.get("duration_seconds") is not None:
        text += f" after {_duration(call['duration_seconds'])}"
    if state in {"in_call", "outgoing_call_dialing"} and call.get("returns_unanswered_call"):
        text += ", returning an unanswered call"
    if state == "missed_call" and call.get("missed_from_same_caller_24h"):
        text += f", {call['missed_from_same_caller_24h']} missed calls from them in 24 hours"
    return text


def facts_from(observations):
    """What the interpreters are saying, in plain words, most important first."""
    facts = []

    def add(text, observation, category=None):
        facts.append(Fact(text, category or observation["state"], min(1.0, max(0.0, float(observation.get("confidence") or 0)))))

    def get(module):
        found = observations.get(module)
        usable = isinstance(found, dict) and found.get("status") != "unavailable" and found.get("state") not in NOT_A_FACT
        return (found, str(found.get("state"))) if usable else ({}, None)

    calls, call_state = get("communication")
    if call_state in CALLS:
        add(_call_text(call_state, calls), calls)
    elif call_state == "communication_related_activity":
        add("message notification received", calls)

    sleep, sleep_state = get("sleep_rest")
    if sleep_state == "sleep_recorded":
        hours = _evidence(sleep, "sleep_summary").get("duration_hours")
        add(f"watch recorded {hours:g} hours of sleep" if hours else "watch recorded sleep", sleep)
    elif sleep_state == "rest_candidate" and call_state not in LIVE_CALL:
        add("possibly resting", sleep)

    movement, movement_state = get("movement")
    if movement_state:
        add(MOVEMENT.get(movement_state, movement_state.replace("_", " ")), movement)

    device, device_state = get("device_usage")
    if device_state in {"screen_active", "screen_inactive"}:
        add("screen on" if device_state == "screen_active" else "screen off", device)
    seconds = _evidence(device, "foreground_app_usage").get("seconds_by_category") or {}
    named = {name: used for name, used in seconds.items() if name != "other" and used >= 5}
    if named:
        add(f"using {max(named, key=named.get).replace('_', ' ')} apps", device, "app_use")
    return facts


def _content(text):
    """The words that carry facts, without endings, so that "walking" and "walks" are the same."""
    words = [SAME.get(w, w) for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower()) if w not in FILLER]
    return {re.sub(r"(?<=[a-z]{3})(ing|ed|es|s|e)$", "", w) for w in words}


def is_faithful(sentence, facts):
    """True if the sentence says all the facts and nothing else. It cannot catch facts that are swapped around."""
    # "on" is filler in "on a call" but a fact in "screen on".
    screens = [set(re.findall(r"\bscreen (?:(?:is|was|turned|remained) )*(on|off)\b", t.lower())) for t in (sentence, "; ".join(f.text for f in facts))]
    said, known = _content(sentence), _content(" ".join(f.text for f in facts))
    if "foot" in known:
        said.discard("walk")  # "walking on foot"
    return said == known and screens[0] == screens[1]


def _plain_sentence(facts):
    text = ", ".join(f.text for f in facts)
    return text[:1].upper() + text[1:] + "."


class LightReasoner(AndroidSemanticReasoner):
    """Same interface and output as AndroidSemanticReasoner, for computers that cannot run a large model."""

    def __init__(self, config=None, *, llm_client=None):
        config = config or ReasonerConfig(model=LIGHT_MODEL, timeout_seconds=20)
        # The prompt is about 200 tokens; a small context saves memory, and the limit stops runaway answers.
        super().__init__(config, llm_client=llm_client or OllamaClient(
            config.ollama_url, config.model, config.timeout_seconds, num_ctx=1024, num_predict=100))
        # Sentences by situation, None where the model failed: asking again would only repeat the answer.
        self._sentences = OrderedDict()

    def reason(self, interpreter_outputs, *, window_start=None, window_end=None, missing_signals=()):
        current = self.builder.build(interpreter_outputs, window_start, window_end, missing_signals)
        facts = self._facts(current)
        sentence, problem = self._word(facts) if len(facts) > 1 else (None, None)
        self.last_reasoning_status = "completed" if sentence else "not_completed"
        return self._result(current, facts, sentence, problem)

    @classmethod
    def _fallback(cls, current, reason):
        return cls._result(current, cls._facts(current), None, reason)

    @staticmethod
    def _facts(current):
        return facts_from({item["source_module"]: item["data"] for item in current["observations"]})

    def _word(self, facts):
        """The model's sentence, or None and the reason. Each situation is worded once."""
        key = tuple(f.text for f in facts)
        if key in self._sentences:
            self._sentences.move_to_end(key)
            return self._sentences[key], None
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Facts: " + "; ".join(key)}]
        try:
            sentence = str(self.llm.generate_json(messages, SENTENCE_SCHEMA).get("sentence", "")).strip()
        except Exception as exc:  # not remembered: the model may be back for the next window
            return None, f"Reasoning output unavailable: {exc}"
        faithful = is_faithful(sentence, facts)
        self._sentences[key] = sentence if faithful else None
        if len(self._sentences) > MAX_REMEMBERED:
            self._sentences.popitem(last=False)
        return (sentence, None) if faithful else (None, "Reasoning output rejected: the sentence did not match the facts.")

    @classmethod
    def _result(cls, current, facts, sentence, problem):
        result = super()._fallback(current, problem or "No activity could be derived from the available signals.")
        if not facts:
            return result
        main, text = facts[0], sentence or _plain_sentence(facts)
        result["activity_understanding"].update(
            primary_activity=text, activity_category=main.category, confidence=main.confidence,
            secondary_activities=[f.text for f in facts[1:]], reasoning="Stated by the rule-based interpreters.")
        result["contextual_interpretation"]["current_context"] = text
        result["uncertainty"].update(level="moderate", missing_information=[problem] if problem else [])
        result["overall_confidence"] = main.confidence
        return result
