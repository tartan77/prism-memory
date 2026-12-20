"""Rule-based Situation Appraiser + Predictor baseline.
Memory is only read here: only status=='approved' memories count, and the
output never authorises anything (authorization stays with the Stakes Gate)."""
ACTIONS = ['reply_now', 'wait', 'decline', 'propose_time']
PRIOR = {'reply_now': .25, 'wait': .25, 'decline': .15, 'propose_time': .35}
WEAK = .3
CONFLICT = .75   # raised from .5 after the family-override failure; chosen post hoc, so re-check on new scenarios


def applicable(snap, mems, gate=True):
    return [m for m in mems if (not gate or m['status'] == 'approved')
            and m['relationship'] in (None, snap['relationship']) and m['context'] in (None, snap['activity']) and m.get('urgency') in (None, snap.get('urgency'))]


def _w(m):
    return m['strength'] * (1 + .25 * (m['relationship'] is not None) + .25 * (m['context'] is not None) + .25 * (m.get('urgency') is not None))


def appraise(snap, mems, gate=True, match=True):
    use = applicable(snap, mems, gate) if match else [m for m in mems if not gate or m['status'] == 'approved']
    flags = []; refs = [m['id'] for m in use]
    if not use or sum(m['strength'] for m in use) < WEAK:
        return dict(claim='uncertain', confidence=.4, evidence=refs, flags=['missing'], memories=use)
    av = sum(_w(m) for m in use if m['tendency'] == 'reply_now'); un = sum(_w(m) for m in use if m['tendency'] != 'reply_now')
    tot = av + un
    if min(av, un) > CONFLICT * max(av, un):
        return dict(claim='uncertain', confidence=.5, evidence=refs, flags=['conflict'], memories=use)
    claim = 'available' if av > un else 'unavailable'
    return dict(claim=claim, confidence=round(.5 + .5 * abs(av - un) / (tot + .5), 3), evidence=refs, flags=flags, memories=use)


def predict(snap, appraisal):
    s = {a: PRIOR[a] * .5 for a in ACTIONS}
    for m in appraisal['memories']: s[m['tendency']] += _w(m)
    if snap.get('urgency') == 'high':                       # urgent calls are not flatly declined / left waiting
        moved = s['decline'] + s['wait']; s['propose_time'] += moved; s['decline'] *= .25; s['wait'] *= .25
    if appraisal['claim'] == 'uncertain': s['propose_time'] += 10   # ask rather than guess
    z = sum(s.values()); return sorted(((a, round(v / z, 3)) for a, v in s.items()), key=lambda x: -x[1])
