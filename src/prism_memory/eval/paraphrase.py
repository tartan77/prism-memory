"""Rule-hard paraphrase challenge builder (dev free-text query variants).

The memory (events) is unchanged; only the visible question text is rewritten
in natural language so it does not contain dataset predicate identifiers.
Answers, options, contexts and as_of timestamps are preserved from the source
split, so closed-option scoring remains exact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

VERB = {
    "declines_calls_in_meetings": ("turns down phone calls while in meetings", "turn down phone calls while in meetings"),
    "cycles_to_work": ("rides a bicycle to work", "ride a bicycle to work"),
    "drinks_tea": ("drinks tea", "drink tea"),
    "reads_after_dinner": ("reads after finishing dinner", "read after finishing dinner"),
    "uses_focus_mode": ("uses focus mode", "use focus mode"),
    "plant_care": ("waters the plants", "water the plants"),
    "instrument": ("plays a musical device", "play a musical device"),
    "diet_note": ("follows a vegetarian diet", "follow a vegetarian diet"),
    "favourite_orchestra": ("has a favorite orchestra", "have a favorite orchestra"),
}
SEMANTIC_QUESTION = {
    "plant_care": "How often does the user water their plants?",
    "instrument": "Which musical device does the user play?",
    "diet_note": "What is the user's diet?",
    "favourite_orchestra": "Does the user have a favorite orchestra?",
}


def paraphrase(q: dict) -> str:
    qtype = q["type"]
    preds = list(q.get("predicates") or [])
    if qtype == "unanswerable":
        return "Does the user have a favorite orchestra?"
    if qtype == "bundle":
        parts = []
        for p in preds:
            if p not in VERB:
                raise KeyError(f"no paraphrase verb for {p}")
            parts.append(VERB[p][0])
        return "In order, report whether the user currently " + "; ".join(parts) + "."
    if len(preds) != 1:
        raise ValueError(f"expected one predicate for {q['id']}: {preds}")
    pred = preds[0]
    if pred in SEMANTIC_QUESTION and (q["query"].startswith("Current ") or qtype == "current"):
        return SEMANTIC_QUESTION[pred]
    if pred not in VERB:
        raise KeyError(f"no paraphrase verb for {pred}")
    verb = VERB[pred][1]
    if qtype == "past":
        return f"Before October 12, did the user {verb}?"
    if qtype == "context":
        place = (q.get("context") or {}).get("place")
        if not place:
            raise ValueError(f"context question without place: {q['id']}")
        return f"When at the {place}, does the user {verb}?"
    if qtype == "current":
        return f"Does the user currently {verb}?"
    raise ValueError(f"unsupported question type: {qtype}")


def build(split: str = "dev", source: Path | None = None) -> dict:
    source = source or (ROOT / "data" / f"{split}.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    personas = []
    all_predicates = set(VERB)
    for persona in data["personas"]:
        questions = []
        for q in persona["questions"]:
            text = paraphrase(q)
            lowered = text.lower()
            for pred in all_predicates:
                if pred.lower() in lowered:
                    raise AssertionError(f"predicate {pred} leaked into paraphrase for {q['id']}: {text}")
            questions.append({
                "id": q["id"],
                "type": q["type"],
                "query": text,
                "paraphrase_of_query": q["query"],
                "predicates": list(q["predicates"]),
                "context": dict(q["context"]),
                "options": list(q["options"]),
                "answer": q["answer"],
                "as_of": q["as_of"],
            })
        personas.append({
            "user_id": persona["user_id"],
            "events": persona["events"],
            "hidden_truth": persona.get("hidden_truth"),
            "questions": questions,
        })
    return {
        "schema_version": "1.0",
        "challenge": "paraphrased_free_text_queries",
        "source_split": split,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "synthetic": True,
        "personas": personas,
    }
