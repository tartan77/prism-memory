"""Synthetic phone users for testing the predictor.

Each user follows if-then habits (not the formula the predictor uses), with personal exceptions for some
contacts, 8% random behaviour, and for 40% of users a habit that changes part-way. The predictor sees a noisy
view: the activity is wrong 10% and missing 10% of the time. Results on these users show that the mechanism
works. They say nothing about accuracy on real people.
"""
from __future__ import annotations
import random
from dataclasses import dataclass
from .contracts import CALL_ACTIONS
from .persona_store import DAY

START = 1_780_000_000_000
NOISE = 0.08
STATES = ("free", "busy", "meeting", "driving", "sleeping")


@dataclass
class Call:
    at_ms: int
    contact: str | None
    circle: int
    persistence: str
    engagement: str          # as perceived
    strain: str              # as perceived
    action: str
    ideal: str               # the habit without the random part
    changed: bool

    @property
    def key(self):
        return (self.circle, self.persistence, self.engagement, self.strain)


def _traits(r, shifted=False):
    if shifted:                                    # habits the training mix rarely or never contains
        return {"meeting": r.choice(["open", "work"]), "driving": r.choice(["open", "work"]), "sleeping": "open", "busy": r.choice(["work", "none"]),
                "strangers": r.random() < .7, "withdraws": r.random() < .6,
                "no": {1: r.choice(["decline_call", "ignore_call"]), 2: r.choice(["decline_call", "defer_call"]), 3: "defer_call", 4: "answer_call" if r.random() < .3 else "defer_call"}}
    pick = lambda opts: r.choices([o for o, _ in opts], [w for _, w in opts])[0]
    return {"meeting": pick([("strict", .3), ("close", .25), ("insistent", .3), ("open", .15)]),
            "driving": pick([("none", .5), ("close", .25), ("open", .25)]),
            "sleeping": pick([("none", .45), ("close", .25), ("insistent", .3)]),
            "busy": pick([("close", .5), ("none", .2), ("open", .3)]),
            "strangers": r.random() < .4, "withdraws": r.random() < .3,
            "no": {1: pick([("defer_call", .7), ("ignore_call", .2), ("decline_call", .1)]),
                   2: pick([("defer_call", .4), ("ignore_call", .35), ("decline_call", .25)]),
                   3: pick([("ignore_call", .6), ("decline_call", .4)]), 4: pick([("decline_call", .5), ("ignore_call", .5)])}}


def _habit(t, override, circle, persistence, state, strained):
    no = t["no"][circle]
    if circle == 4:
        return no
    if override:
        return "answer_call" if override == "always" and state != "sleeping" else no
    if state == "free" and strained and t["withdraws"]:
        state = "busy"
    if circle == 3 and not (t["strangers"] and state == "free"):
        return no
    if state == "free":
        return "answer_call"
    rule = t[state]
    yes = rule == "open" or (rule == "work" and circle == 2) or (rule == "close" and circle == 1) or (rule == "insistent" and persistence == "insistent" and circle <= 2)
    return "answer_call" if yes else no


def persona(seed, calls=150, days=75, shifted=False):
    r = random.Random(seed)
    t = _traits(r, shifted)
    people = [(f"c{seed}_{i}", 1 if i < r.randint(3, 6) else 2) for i in range(r.randint(8, 12))]
    override = {c: r.choice(["always", "never"]) for c, _ in people if r.random() < .2}
    change_at = int(calls * r.uniform(.3, .7)) if r.random() < .4 else None
    weights = [r.uniform(.4, 1) * (2.2 if circle == 1 else 1) for _, circle in people]
    out, now = [], START
    for n in range(calls):
        now += int(r.expovariate(1 / (days * DAY / calls)))
        if n == change_at:
            if r.random() < .5:
                fresh = _traits(r, shifted)
                for k in ("meeting", "busy", "driving"):
                    t[k] = fresh[k]
            else:
                c = r.choice(people)[0]
                override[c] = "never" if override.get(c) == "always" else "always"
        x = r.random()
        contact, circle = (None, 4) if x < .1 else (None, 3) if x < .2 else r.choices(people, weights)[0]
        state = r.choices(STATES, (.33, .27, .22, .1, .08))[0]
        persistence = r.choices(("single", "again", "insistent"), (.72, .14, .14) if circle <= 2 else (.9, .07, .03))[0]
        strained = r.random() < .3
        ideal = _habit(t, override.get(contact), circle, persistence, state, strained)
        action = r.choice(CALL_ACTIONS) if r.random() < NOISE else ideal
        y = r.random()
        seen = "unknown" if y < .1 else r.choice(STATES) if y < .2 else state
        strain = "unknown" if r.random() < .5 else "strained" if strained else "calm"
        out.append(Call(now, contact, circle, persistence, seen, strain, action, ideal, change_at is not None and n >= change_at))
    return out


def cohort(split, size, calls=150):
    """dev/test come from the training mix; dev_shifted/test_shifted follow habits it does not contain."""
    base = {"train": 10_000, "dev": 20_000, "test": 30_000, "dev_shifted": 40_000, "test_shifted": 50_000}[split]
    return [persona(base + i, calls, shifted=split.endswith("shifted")) for i in range(size)]
