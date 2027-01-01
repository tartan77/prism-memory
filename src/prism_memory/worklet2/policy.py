"""Day 0 memory policy, strong-habit guard, and Worklet 1 input policy helpers.

This module holds the small, testable rules that sit around the statistical predictor:

* Day 0 options and the recommended Day 1 start-up policy.
* The strong-habit guard: an unusual observed action is held short-term and only counted
  if it happens again within the hold window.
* The "has something changed?" prompt threshold.
* Which Worklet 1 inputs are used first, which are hints, and the Day 1 weightage summary.

Nothing here authorizes an action. It only changes what the memory block may learn
and which evidence a prediction may cite.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

DAY_MS = 86_400_000

# Starting values proposed for testing; tune on development data only.
STRONG_HABIT_MIN_CASES = 5
STRONG_HABIT_MIN_SHARE = 0.70
UNUSUAL_HOLD_DAYS = 14
UNUSUAL_HOLD_MS = UNUSUAL_HOLD_DAYS * DAY_MS
ASK_AFTER_REPEATS = 3
ASK_WINDOW_DAYS = 14
ASK_WINDOW_MS = ASK_WINDOW_DAYS * DAY_MS

# The four predicted call actions, mapped to the shared persona-action preference labels.
# Worklet 2 stores an explicit preference using its own action contract names.
# The separate shared persona-action vocabulary (reply_now / wait / decline / propose_time)
# is mapped at the API boundary, not stored directly in Worklet 2 preference records.
ACTION_TO_PREFERRED = {
    "answer_call": "answer_call",
    "defer_call": "defer_call",
    "decline_call": "decline_call",
    "ignore_call": "ignore_call",
    "reply_message": "reply_message",
    "defer_message": "defer_message",
    "ignore_message": "ignore_message",
}

# Day 0 / Day 1 choices. "recommended" is the hybrid we show to mentors.
DAY0_OPTIONS = [
    {
        "id": "A",
        "name": "Rules only (abstain)",
        "first_call": "Describes the situation and memory rules, but predicts nothing until personal evidence exists.",
        "catch": "Honest, but there is little personal behaviour to show on Day 0.",
        "recommended": False,
    },
    {
        "id": "B",
        "name": "Default prior (population guess)",
        "first_call": "Shows the synthetic population prior for a close contact in a meeting: answer about 47%, call back about 34%. The screen label is 'population prior - not personal yet'.",
        "catch": "The prior comes from synthetic users, so it must never be presented as this user's habit; real actions have to outweigh it.",
        "recommended": True,
    },
    {
        "id": "C",
        "name": "2-3 setup questions",
        "first_call": "Asks two or three explicit questions on first launch. An earlier Day-0 prototype raised call-back to about 75% after one answer; in this Worklet 2 blend the same answer currently gives about 68%. It is stored as an explicit user statement, not an inferred habit.",
        "catch": "Needs a short setup screen and careful wording so the user knows the answer is a stated preference, not a habit learned from calls.",
        "recommended": True,
    },
    {
        "id": "D",
        "name": "Import call history (opt-in)",
        "first_call": "Uses an approved call-log / SMS Backup export to learn from past calls. In the Day-0 prototype, made-up logs raised call-back to about 80%.",
        "catch": "Worklet 1 does not send history; imported caller IDs may not match Worklet 1's references, so the rows need mapping and user review. Imported habits are capped at 10 observations and stay pending until approved.",
        "recommended": False,
    },
    {
        "id": "E",
        "name": "Explicit contact onboarding",
        "first_call": "Asks the user to set relationships and quiet hours for a few important contacts, without importing call logs.",
        "catch": "Only tells the system who people are; it still has no action habit until the first outcome.",
        "recommended": False,
    },
    {
        "id": "F",
        "name": "First-action micro-feedback",
        "first_call": "Predicts nothing at first; after the first call, asks one question ('What did you do?') and learns from that episode.",
        "catch": "A prediction cannot be shown before the first action, so it is best combined with B and C.",
        "recommended": True,
    },
    {
        "id": "G",
        "name": "Recommended hybrid: C + B + F, with D opt-in later",
        "first_call": "Asks two or three setup questions, shows any default as a clearly labelled 'not personal yet' prior, records the first real action immediately, and leaves call-history import as an optional later switch. Real actions gradually outweigh the prior.",
        "catch": "Needs an honest 'population prior, not personal yet' label and a setup screen; the stated-preference weight is a starting value to test.",
        "recommended": True,
    },
]

# Worklet 1 inputs that are available first in the merged handoff.
W1_USE_FIRST = [
    ("call status and caller ID", "episode itself: who called and what the user did; saved vs unknown caller on Day 0"),
    ("call-back flag", "declined/missed then called back is deferred, not ignored"),
    ("saved contact or not", "separates known from unknown callers; unknown starts at L3"),
    ("earlier and missed calls in 24h", "raises urgency when someone keeps trying"),
    ("activity (walking, still, in vehicle)", "walking/still map to free, in-vehicle maps to driving (possibly driving: passenger ambiguity lowers confidence)"),
    ("stress check-in (1-5)", "calm/strained hint in the user's own words; recent only, never a diagnosis"),
]

# Inputs that should be hints, not hard rules.
W1_HINTS = [
    ("screen state and unlocks", "whether the call was likely seen; not seen must not count as ignoring someone"),
    ("app category and time", "work app suggests busy; games/social suggest free; weak prior only"),
    ("screen off + still + night", "likely asleep; treat a missed call as not seen"),
    ("call duration", "long call suggests a closer contact but never decides relationship alone; short answer can mean 'busy', long answer can mean real talk; action label stays answer_call"),
    ("heart rate", "stress hint only after a personal resting baseline and only when recent"),
    ("notification type", "filters promos; messages can be learned later"),
    ("charging, network, steps, sleep summary, mood, energy, company", "optional weak hints with missingness kept as missing"),
]

MORE_OUTCOMES = [
    "Predicted action space stays fixed to the four shared actions: reply_now / wait / decline / propose_time (calls: answer_call / ignore_call / decline_call / defer_call).",
    "Observed detail can be recorded without adding a fifth predicted action: not_seen (asleep or phone unused; does not train a habit), answered_short vs answered_long (picked up to say 'I am busy' vs a real conversation), called_back / messaged_caller, call-back speed (fast vs slow shows priority), no_action, and notification opened / dismissed / snoozed.",
    "A call-back or message after a missed/declined call settles as defer_call, not ignore_call; not-seen calls remain out of the habit.",
    "Call-back speed and call duration are hints only; they never change the four-action prediction label by themselves.",
]


def strong_habit(actions: Iterable[str], *, min_cases: int = STRONG_HABIT_MIN_CASES,
                 min_share: float = STRONG_HABIT_MIN_SHARE) -> dict | None:
    """Return the dominant action when there is a strong habit, otherwise None.

    A strong habit means at least *min_cases* past cases with the same action in at
    least *min_share* of them. Ties cannot form a strong habit on their own.
    """
    seq = [a for a in actions if a]
    total = len(seq)
    if total < min_cases:
        return None
    counts = Counter(seq)
    action, count = counts.most_common(1)[0]
    share = count / total
    if share < min_share:
        return None
    return {"action": action, "count": count, "total": total, "share": round(share, 4)}


def against_strong_habit(actions: Iterable[str], new_action: str) -> tuple[bool, dict | None]:
    """True when *new_action* goes against a strong habit in the same context."""
    habit = strong_habit(actions)
    return bool(habit and new_action != habit["action"]), habit


_PAST = {
    "decline_call": "declined",
    "ignore_call": "ignored",
    "defer_call": "called back",
    "answer_call": "answered",
    "reply_message": "replied to",
    "defer_message": "deferred",
    "ignore_message": "ignored",
    "decline": "declined",
    "wait": "ignored",
    "propose_time": "called back",
    "reply_now": "answered",
}


def change_prompt(name: str, action: str, count: int, *, threshold: int = ASK_AFTER_REPEATS) -> str | None:
    """Prompt only when the same unusual action keeps happening."""
    if count < threshold:
        return None
    verb = _PAST.get(action, action.replace("_", " "))
    return f"You've {verb} {name} {count} times. Has something changed?"


def day0_option_cards() -> list[dict]:
    return [dict(x) for x in DAY0_OPTIONS]


def worklet1_policy() -> dict:
    return {
        "use_first": [{"input": a, "use": b} for a, b in W1_USE_FIRST],
        "hints": [{"input": a, "use": b} for a, b in W1_HINTS],
        "strong_habit": {"min_cases": STRONG_HABIT_MIN_CASES, "min_share": STRONG_HABIT_MIN_SHARE,
                         "hold_days": UNUSUAL_HOLD_DAYS, "ask_after": ASK_AFTER_REPEATS,
                         "ask_window_days": ASK_WINDOW_DAYS},
    }


def memory_policy() -> dict:
    """The Day 1 policy and weightage rules, read from the constants the code uses."""
    from prism_memory.beliefs.math import HALF_LIFE, RELIABILITY
    from prism_memory.inference.persona import CURRENT_MAX_SECONDS, SHORT_TERM_MAX_SECONDS
    from prism_memory.memory_block import LEVEL_DEFS
    from . import predict

    return {
        "evidence_weights": dict(RELIABILITY),
        "half_life_days": dict(HALF_LIFE),
        "tiers": {
            "current_max_seconds": CURRENT_MAX_SECONDS,
            "short_term_max_seconds": SHORT_TERM_MAX_SECONDS,
            "short_term_call_store_days": 3,
        },
        "relation_levels": {
            k: {"label": v["label"], "affection": v["affection"], "trust": v["trust"],
                "handling": v["handling"]} for k, v in LEVEL_DEFS.items()
        },
        "prediction": {
            "personal_blend": "Dirichlet update from population prior at circle, relationship, contact and contact-activity levels",
            "sequence_blend": "weighted geometric mean with the small LSTM",
            "dirichlet_kappa": dict(predict.KAPPA),
            "stated_weight": predict.STATED_WEIGHT,
            "sequence_weight": predict.SEQUENCE_WEIGHT,
            "import_cap": predict.IMPORT_CAP,
            "min_personal": predict.MIN_PERSONAL,
            "behaviour_half_life_days": predict.HALF_LIFE_DAYS,
        },
        "strong_habit": {
            "min_cases": STRONG_HABIT_MIN_CASES,
            "min_share": STRONG_HABIT_MIN_SHARE,
            "hold_days": UNUSUAL_HOLD_DAYS,
            "ask_after": ASK_AFTER_REPEATS,
            "ask_window_days": ASK_WINDOW_DAYS,
        },
    }
