"""Prediction v0: smoothed counts over past approved examples. Never authorises an action."""
from collections import Counter

ACTIONS = ('reply_now', 'wait', 'decline', 'propose_time')


def predict(claim, snap, examples: list[dict]) -> list[dict]:
    """examples: {user_id, claim, counterpart, urgency, action} from approved history."""
    scores = Counter({a: 1.0 for a in ACTIONS})
    for ex in examples:
        if ex['user_id'] != snap.user_id or ex['claim'] != claim.claim:
            continue
        weight = 1 + (ex['counterpart'] == snap.counterpart) + (ex['urgency'] == snap.urgency)
        scores[ex['action']] += weight
    total = sum(scores.values())
    ranked = sorted(ACTIONS, key=lambda a: (-scores[a], ACTIONS.index(a)))
    return [{'action': a, 'probability': round(scores[a] / total, 4)} for a in ranked]
