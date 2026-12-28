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
    if relationship in ("family", "partner") and closeness != "distant":
        return 1
    return 2
