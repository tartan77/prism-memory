"""Synthetic call-behaviour simulator for prediction/learning evaluation.
Independent of the memory code. Hidden policy is deliberately richer than any
model keyed on (relationship, activity): time-of-day rules, per-contact
overrides, noise, and sudden / gradual habit drift."""
import random
from dataclasses import dataclass

ACTIONS = ['reply_now', 'wait', 'decline', 'propose_time']
REL = ['family', 'friend', 'colleague', 'service', 'unknown']
ACT = ['meeting', 'delivery', 'free', 'driving', 'sleeping']
POD = ['morning', 'afternoon', 'evening', 'night']
DAY = 86_400_000


@dataclass
class Event:
    t: int; contact: str; rel: str; act: str; pod: str; action: int


def _dist(rng, dom, mass):
    rest = [rng.random() + .2 for _ in ACTIONS]; rest[dom] = 0
    s = sum(rest); return [mass if i == dom else (1 - mass) * rest[i] / s for i in range(4)]


def make_user(seed, drift, days=180, per_day=14, noise=.08):
    rng = random.Random(seed); t0 = 1_760_000_000_000
    contacts = {r: [f'{r}_{i}' for i in range(3)] for r in REL}
    base = {(r, a): rng.randrange(4) for r in REL for a in ACT}
    pod_rule = {r: rng.randrange(4) for r in REL if rng.random() < .5}      # evening/night override
    override = {c: rng.randrange(4) for r in REL for c in contacts[r] if rng.random() < .3}
    new = {k: rng.randrange(4) for k in base if rng.random() < .4}           # drifted cells
    d0, d1 = (100, 100) if drift == 'sudden' else (90, 150)
    def dom(c, r, a, p, day):
        if c in override: return override[c], .8
        d = base[(r, a)]
        if (r, a) in new and drift != 'none':
            w = 0 if day < d0 else (1 if day >= d1 else (day - d0) / (d1 - d0))
            if rng.random() < w: d = new[(r, a)]
        if r in pod_rule and p in ('evening', 'night'): d = pod_rule[r]
        return d, .72
    ev = []
    for day in range(days):
        for _ in range(per_day):
            hr = rng.randrange(24); p = POD[0 if 6 <= hr < 12 else 1 if 12 <= hr < 18 else 2 if 18 <= hr < 22 else 3]
            r = rng.choices(REL, [2, 3, 4, 1, 1])[0]; c = rng.choice(contacts[r]); a = rng.choice(ACT)
            d, m = dom(c, r, a, p, day)
            y = rng.randrange(4) if rng.random() < noise else rng.choices(range(4), _dist(rng, d, m))[0]
            ev.append(Event(t0 + day * DAY + hr * 3_600_000 + rng.randrange(3_600_000), c, r, a, p, y))
    ev.sort(key=lambda e: e.t)
    return ev, {k for k in new} if drift != 'none' else set(), t0 + d0 * DAY
