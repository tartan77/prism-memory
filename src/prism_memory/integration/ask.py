"""The "Has something changed?" prompt in the joined Worklet 1 -> 2 -> 3 flow.

Rules (same as the mentor demo):
* ask only after the same unusual action repeats (ASK_AFTER_REPEATS) within ASK_WINDOW_DAYS;
* a recent prompt is not repeated while unanswered or already answered;
* yes  -> count held occurrences now and store the new behaviour as an explicit high-priority preference;
* no   -> keep the old habit and exclude the repeats in the ask window from the habit;
* no answer -> carry on the normal repeat/hold rules and do not ask again soon.
"""
from __future__ import annotations
import json

from ..worklet2 import learn
from ..worklet2.personas import record
from ..worklet2.persona_store import short_hash
from ..worklet2.policy import ACTION_TO_PREFERRED, ASK_AFTER_REPEATS, ASK_WINDOW_MS, change_prompt

ANSWERS = ("yes", "no", "no_answer")
MEANING = {
    "yes": "new behaviour has priority",
    "no": "keep the old habit and treat these repeats as temporary",
    "no_answer": "carry on the repeat rules and do not ask again soon",
}


def _recent_feedback(store, subject, contact_ref, action, now_ms):
    with store.lock:
        rows = store.db.execute(
            "SELECT f.document, d.contact_ref, d.scenario FROM w2_feedback f JOIN w2_decisions d "
            "ON d.subject_ref=f.subject_ref AND d.event_id=f.event_id WHERE f.subject_ref=? AND f.status='eligible'",
            (subject,)).fetchall()
    matches = []
    since = now_ms - ASK_WINDOW_MS
    for row in rows:
        if row["contact_ref"] != contact_ref:
            continue
        doc = json.loads(row["document"])
        if doc.get("actual_user_action") != action:
            continue
        if (doc.get("observed_at_unix_ms") or 0) >= since:
            matches.append((doc, json.loads(row["scenario"])))
    return matches


def pending_asks(engine, subject, now_ms):
    """Prompts that should be shown now, one per (contact, action) with repeated unusual behaviour."""
    store = engine.store
    with store.lock:
        pairs = store.db.execute(
            "SELECT DISTINCT d.contact_ref, f.document FROM w2_feedback f JOIN w2_decisions d "
            "ON d.subject_ref=f.subject_ref AND d.event_id=f.event_id "
            "WHERE f.subject_ref=? AND f.status='eligible' AND d.contact_ref IS NOT NULL", (subject,)).fetchall()
    seen, out = set(), []
    for row in pairs:
        action = json.loads(row["document"]).get("actual_user_action")
        contact = row["contact_ref"]
        if not action or (contact, action) in seen:
            continue
        seen.add((contact, action))
        ask = pending_ask(engine, subject, contact, action, now_ms)
        if ask:
            out.append(ask)
    return out


def _was_unusual(store, subject, contact_ref, action, now_ms):
    with store.lock:
        row = store.db.execute(
            "SELECT 1 FROM w2_unusual WHERE subject_ref=? AND contact_ref=? AND action=? AND at_ms>? LIMIT 1",
            (subject, contact_ref, action, now_ms - ASK_WINDOW_MS)).fetchone()
    return row is not None


def pending_ask(engine, subject, contact_ref, action, now_ms):
    store = engine.store
    old = store.ask_row(subject, contact_ref, action)
    if old and old["asked_ms"] is not None and old["asked_ms"] > now_ms - ASK_WINDOW_MS:
        return None
    if not _was_unusual(store, subject, contact_ref, action, now_ms):
        return None
    matches = _recent_feedback(store, subject, contact_ref, action, now_ms)
    if len(matches) < ASK_AFTER_REPEATS:
        return None
    name = store.display_name(subject, contact_ref) or contact_ref
    text = change_prompt(name, action, len(matches))
    if not text:
        return None
    engagement = next((s.get("engagement") for _, s in reversed(matches) if s.get("engagement") not in (None, "unknown")), None)
    store.save_ask(subject, contact_ref, action, now_ms)
    return {"contact_ref": contact_ref, "action": action, "engagement": engagement,
            "prompt": text, "repeat_count": len(matches)}


def answer_ask(engine, subject, contact_ref, action, answer, now_ms, *, activity=None, kind="call"):
    if answer not in ANSWERS:
        raise ValueError("answer must be yes, no or no_answer")
    if action not in learn.CALL_ACTIONS + learn.MESSAGE_ACTIONS:
        raise ValueError("action is not valid")
    store = engine.store
    store.save_ask(subject, contact_ref, action, now_ms, answer=answer, answered_ms=now_ms)
    effect = None
    if answer == "yes":
        effect = learn.promote_held(store, subject, contact_ref, action, now_ms, engagement=activity)
        consent = next(iter(store.consents(subject, ("learning",), now_ms)), None)
        preferred = ACTION_TO_PREFERRED.get(action)
        if consent and preferred:
            context = {"event_type": "incoming_call" if kind == "call" else "incoming_message", "contact_ref": contact_ref}
            if activity:
                context["activity"] = activity
            store.put_record(subject, record(
                f"pref_ask_{short_hash(subject, contact_ref, action, now_ms)}", "value_preference",
                {"preference_key": f"changed_behaviour_{contact_ref}", "description": "user confirmed a change after repeated prompt",
                 "priority": "high", "preferred_action": preferred, "context": context},
                consent=consent, at_ms=now_ms, origin="user_declared", source="ask_user"))
    elif answer == "no":
        effect = learn.reject_unusual(store, subject, contact_ref, action, now_ms - ASK_WINDOW_MS, now_ms, engagement=activity)
    return {"recorded": True, "answer": answer, "effect": effect, "meaning": MEANING[answer]}
