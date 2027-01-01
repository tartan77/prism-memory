"""The mentor's caller circles.

1 close family, partner and close friends   2 other people the user knows
3 unknown, unsaved callers                  4 promotion or spam
"""
from __future__ import annotations
import re

CIRCLE_NAMES = {1: "close circle", 2: "known contact", 3: "unknown caller", 4: "promotion or spam"}

# How people label contacts on their own phone. Only used for source "contact_label".
_LABELS = {
    "family": "papa pappa dad daddy father appa baba bapu abba nanna mom mum mummy mother maa ma amma ammi aai "
              "bhai bhaiya bhaiyya bro brother anna didi sis sister akka tammudu thambi thangachi chelli son daughter "
              "dada dadi nana nani thatha paati grandpa grandma uncle aunty auntie chacha chachi mama mami",
    "partner": "wife husband hubby wifey",
    "manager": "manager boss hod",
    "teacher": "sir madam maam teacher professor prof tutor",
    "colleague": "office colleague teammate team work hr",
    "classmate": "classmate batchmate college hostel roommate",
    "service_contact": "plumber electrician driver cab taxi delivery courier water can milk milkman maid cleaner cook "
                       "gas carpenter mechanic doctor clinic hospital pharmacy laundry tailor salon security watchman bank",
}
_WORDS = {w: rel for rel, words in _LABELS.items() for w in words.split()}


def relationship_from_label(label):
    """Guess a relationship from a saved name such as 'Papa' or 'Ravi Plumber'; None if nothing matches."""
    words = re.findall(r"[a-z]+", (label or "").lower())
    hits = [_WORDS[w] for w in words if w in _WORDS]
    if not hits:
        return None
    # "Ravi Uncle Plumber" is a service contact first; the job is the more specific label.
    return "service_contact" if "service_contact" in hits else hits[0]


def circle_of(relationship, closeness="unknown"):
    if relationship in (None, "unknown"):
        return 3
    if closeness == "close":
        return 1
    if relationship == "family" and closeness == "unknown" or relationship == "partner" and closeness != "distant":
        return 1
    return 2


# ------------------------------------------------------------------ the fixed relationship list (memory_block.py)
_PARENTS = {w: label for label, words in (("dad", "papa pappa dad daddy father appa baba bapu abba nanna"),
                                          ("mom", "mom mum mummy mother maa ma amma ammi aai")) for w in words.split()}


def is_parent(name):
    return next((_PARENTS[w] for w in re.findall(r"[a-z]+", (name or "").lower()) if w in _PARENTS), None)


def fixed_label(relationship, closeness="unknown", name=None):
    """(label, level) in the fixed L1-L4 list for a contact described in the call contract's words.

    The contract has no word for mom, dad, relative or close friend, so closeness and the saved name fill the gap.
    Family or a partner that is close, or not described further, stays L1 under its own name. A service contact is L3.
    """
    from prism_memory.memory_block import relationship_level
    fixed = relationship_level(relationship)
    if relationship == "friend":
        return ("close_friend", "L1") if closeness == "close" else ("friend", "L2")
    if relationship == "family":
        parent = is_parent(name)
        return (parent, "L1") if parent else ("family", "L1") if circle_of(relationship, closeness) == 1 else ("relative", "L2")
    if relationship == "partner":
        return ("partner", "L1") if circle_of(relationship, closeness) == 1 else ("relative", "L2")
    if relationship in ("manager", "classmate"):
        return ("colleague" if relationship == "manager" else "school_friend"), "L2"
    if relationship == "service_contact":
        words = set(re.findall(r"[a-z]+", (name or "").lower()))
        if words & {"dr", "doctor"}:
            return "family_doctor", "L3"
        if words & {"delivery", "courier"}:
            return "delivery_partner", "L3"
        return relationship, "L3"
    return fixed["relationship"], fixed["level"]
