"""Scenario search: which situation is this call most likely in?

Two decision trees, as discussed with the mentor. One branches on the caller (known? which circle?
how insistent?), one on the user (what are they doing? under strain?). Every branch carries a
probability, so a leaf costs -log(p) and uniform-cost search (an uninformed search) returns leaves
in order of probability without visiting the whole tree. The two results are joined into a ranked
list of scenarios.

Branch probabilities below are starting values, not measured ones. They only express how much each
signal is trusted; what the user tends to do is learned in predict.py.
"""
from __future__ import annotations
import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass
from .circles import circle_of

KNOWN_IF = {"resolved": 0.98, "ambiguous": 0.5, "unresolved": 0.04, "unknown": 0.15}
RELATION_TRUST = {"user_declared": 0.98, "reviewed_annotation": 0.95, "contact_label": 0.9, "inferred": 0.5}
STATE_TRUST = 0.8            # used when Worklet 1 gives no confidence for the user state
REPEAT_WINDOW_MS = 180_000   # "within two to three minutes, almost thrice"

ENGAGEMENTS = ("free", "busy", "meeting", "driving", "sleeping", "on_call", "unknown")
_ACTIVITY = (("driving", ("driv", "in_vehicle", "in vehicle", "commut", "riding")), ("sleeping", ("sleep", "nap")),
             ("meeting", ("meeting", "present", "lecture", "class", "interview", "exam", "review", "standup")),
             ("busy", ("work", "study", "focus", "cook", "exercise", "gym", "deliver", "coding", "busy")),
             ("free", ("idle", "relax", "free", "leisure", "home", "walking", "stationary", "still")))


@dataclass(frozen=True)
class Scenario:
    circle: int
    persistence: str      # single | again | insistent
    engagement: str
    strain: str           # calm | strained | unknown
    p: float = 1.0

    @property
    def key(self):
        return (self.circle, self.persistence, self.engagement, self.strain)


# ------------------------------------------------------------------ branch tables
def engagement_of(activity):
    text = (activity or "").lower()
    for name, words in _ACTIVITY:
        if any(w in text for w in words):
            return name
    return None


def caller_levels(s, relationship, attempts):
    """[(level name, function(path) -> {branch: p})] for the caller tree."""
    known = KNOWN_IF[s.resolution]
    if s.resolution == "resolved" and s.resolution_confidence is not None:
        known = s.resolution_confidence
    if s.contact_ref is None:
        known = min(known, 0.04)
    if s.verification == "failed":            # possible spoofed number: the saved name cannot be trusted
        known *= 0.3
    # A known person calling from a company line stays a known person; the flag only weighs on strangers.
    spam = 0.97 if s.promotion else 0.85 if s.suspected_spam or s.sensitivity.get("scam_indicators") else 0.1

    def circle(path):
        if path[0] == "stranger":
            return {4: spam, 3: 1 - spam}
        if not relationship:
            return {2: 1.0}                   # saved, but nothing recorded about them yet
        c = circle_of(relationship["relationship"], relationship.get("closeness", "unknown"))
        trust = RELATION_TRUST.get(relationship.get("relationship_source"), 0.5)
        return {c: 1.0} if c != 1 else {1: trust, 2: 1 - trust}

    step = "insistent" if attempts >= 3 else "again" if attempts == 2 else "single"
    return [("known", lambda path: {"known": known, "stranger": 1 - known}), ("circle", circle),
            ("persistence", lambda path: {step: 1.0})]


def state_levels(s):
    """The user tree. Missing signals lead to an explicit 'unknown' branch."""
    conf = s.state_confidence if s.state_confidence is not None else STATE_TRUST
    guess = engagement_of(s.activity)
    if s.on_call_with:
        table = {"on_call": 1.0}
    elif guess == "driving" or guess == "sleeping":
        table = {guess: conf, "busy": 1 - conf}
    elif s.commitment_kind and engagement_of(s.commitment_kind) in ("meeting", None):
        table = {"meeting": max(conf, 0.8), "busy": 1 - max(conf, 0.8)}
    elif s.quiet_hours:
        table = {"sleeping": 0.75, "free": 0.25}
    elif guess:
        other = "busy" if guess in ("free", "meeting") else "free"
        table = {guess: conf, other: 1 - conf}
    elif s.availability in ("busy", "do_not_disturb") or s.dnd:
        table = {"busy": conf, "free": 1 - conf}
    elif s.availability == "available":
        table = {"free": conf, "busy": 1 - conf}
    else:
        table = {"unknown": 1.0}
    strain = {"unknown": 1.0} if s.stress is None else {"strained": s.stress, "calm": 1 - s.stress}
    return [("engagement", lambda path: table), ("strain", lambda path: strain)]


# ------------------------------------------------------------------ searches over the same tree
def _children(levels, path):
    if len(path) == len(levels):
        return []
    return [(path + (b,), -math.log(p)) for b, p in levels[len(path)][1](path).items() if p > 1e-9]


def uniform_cost(levels, k=3):
    """Best-first on accumulated cost. Returns the k most probable leaves and the nodes expanded."""
    order, heap, leaves, expanded = itertools.count(), [(0.0, 0, ())], [], 0
    while heap and len(leaves) < k:
        cost, _, path = heapq.heappop(heap)
        if len(path) == len(levels):
            leaves.append((path, math.exp(-cost)))
            continue
        expanded += 1
        for child, step in _children(levels, path):
            heapq.heappush(heap, (cost + step, next(order), child))
    return leaves, expanded


def _exhaustive(levels, k, take):
    frontier, leaves, expanded = deque([((), 0.0)]), [], 0
    while frontier:
        path, cost = take(frontier)
        if len(path) == len(levels):
            leaves.append((path, math.exp(-cost)))
            continue
        expanded += 1
        frontier.extend((c, cost + step) for c, step in _children(levels, path))
    leaves.sort(key=lambda x: (-x[1], str(x[0])))
    return leaves[:k], expanded


def depth_first(levels, k=3):
    return _exhaustive(levels, k, lambda f: f.pop())


def breadth_first(levels, k=3):
    return _exhaustive(levels, k, lambda f: f.popleft())


def hill_climb(levels, k=1):
    """Always takes the best next branch. Cheapest, but it can miss the most probable leaf."""
    path, p, expanded = (), 1.0, 0
    while len(path) < len(levels):
        expanded += 1
        path, step = min(_children(levels, path), key=lambda c: c[1])
        p *= math.exp(-step)
    return [(path, p)], expanded


def rank_scenarios(s, relationship, attempts, k=3, search=uniform_cost):
    """Join both trees; returns (top-k scenarios, trace for the explanation view)."""
    caller, n1 = search(caller_levels(s, relationship, attempts), k)
    state, n2 = search(state_levels(s), k)
    joined = sorted(((c, u, pc * pu) for c, pc in caller for u, pu in state), key=lambda x: -x[2])[:k]
    out = [Scenario(c[1], c[2], u[0], u[1], round(p, 6)) for c, u, p in joined]
    return out, {"algorithm": search.__name__, "nodes_expanded": n1 + n2,
                 "caller_leaves": [{"path": [str(x) for x in c], "p": round(p, 4)} for c, p in caller],
                 "state_leaves": [{"path": list(u), "p": round(p, 4)} for u, p in state]}
