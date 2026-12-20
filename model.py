"""Memory-backed action predictor. Counts decay with the EVENT's own time
(not wall-clock), retrieval never refreshes decay. Prediction only ranks
actions; it never authorises anything."""
import numpy as np
from .sim import DAY, ACTIONS


class Memory:
    def __init__(s, levels=('rel_act',), contact=False, hl=None, k=4., ck=3.):
        s.levels, s.contact, s.hl, s.k, s.ck, s.n = levels, contact, hl, k, ck, {}

    def keys(s, e):
        m = {'global': ('g',), 'rel': ('r', e.rel), 'rel_act': ('ra', e.rel, e.act),
             'rel_act_pod': ('rap', e.rel, e.act, e.pod)}
        return [m[l] for l in s.levels]

    def _val(s, key, t):
        c, last = s.n.get(key, (np.zeros(4), t))
        return c * .5 ** ((t - last) / (s.hl * DAY)) if s.hl else c

    def predict(s, e):
        p = np.full(4, .25)
        for key in s.keys(e):                           # top-down: root -> specific context
            n = s._val(key, e.t); p = (n + s.k * p) / (n.sum() + s.k)
        if s.contact:                                   # bottom-up: contact episodes meet the context node
            n = s._val(('c', e.contact), e.t); p = (n + s.ck * p) / (n.sum() + s.ck)
        return p

    def update(s, e):                                   # feedback = the user's actual action
        for key in s.keys(e) + ([('c', e.contact)] if s.contact else []):
            c = s._val(key, e.t).copy(); c[e.action] += 1; s.n[key] = (c, e.t)

    def ranked(s, e):
        p = s.predict(e); return [(ACTIONS[i], float(p[i])) for i in np.argsort(-p)]


class Routed(Memory):
    """Memory router: pick ONE source per query instead of blending.
    contact history if it has >= min_n (decayed) observations, else the context hierarchy."""
    def __init__(s, min_n=8., **kw):
        super().__init__(contact=True, **kw); s.min_n = min_n

    def route(s, e):
        return 'contact' if s._val(('c', e.contact), e.t).sum() >= s.min_n else 'pattern'

    def predict(s, e):
        if s.route(e) == 'contact':
            n = s._val(('c', e.contact), e.t); return (n + 1) / (n.sum() + 4)
        p = np.full(4, .25)
        for key in s.keys(e):
            n = s._val(key, e.t); p = (n + s.k * p) / (n.sum() + s.k)
        return p


def persona_summary(m, min_n=10.):
    """Short readable profile regenerated from the counts (semantic layer over episodes)."""
    rows = []
    for key, (c, last) in m.n.items():
        if key[0] == 'ra' and c.sum() >= min_n:
            rows.append((c.sum(), f'{key[1]} calls during {key[2]}: usually {ACTIONS[int(c.argmax())]} ({c.max() / c.sum():.0%}, ~{c.sum():.0f} obs)'))
    return [t for _, t in sorted(rows, reverse=True)]
