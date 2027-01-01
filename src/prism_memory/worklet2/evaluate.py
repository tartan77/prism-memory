"""Train the population prior and compare predictors on held-out synthetic users.

Every system sees each user's calls in order and must predict before the outcome is revealed.
"""
from __future__ import annotations
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from . import predict as P
from .contracts import CALL_ACTIONS
from .sim import cohort

SIZES = {"train": 150, "dev": 40, "test": 60, "dev_shifted": 40, "test_shifted": 60}
OURS = "Blend + LSTM (this build)"
A = {a: i for i, a in enumerate(CALL_ACTIONS)}


def train_prior(train):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    rows = [c for u in train for c in u]
    v = DictVectorizer()
    x = v.fit_transform([{f: 1 for f in P.features(*c.key) if f != "bias"} for c in rows])
    m = LogisticRegression(C=0.5, max_iter=2000).fit(x, [c.action for c in rows])
    weights = {a: {f: round(float(w), 4) for f, w in zip(v.feature_names_, m.coef_[k])} | {"bias": round(float(m.intercept_[k]), 4)}
               for k, a in enumerate(m.classes_)}
    return {"provenance": "multinomial logistic regression on synthetic users (sim.py, seeds 10000-10149); not real people",
            "weights": {a: weights[a] for a in CALL_ACTIONS}}


# ------------------------------------------------------------------ systems: user -> (T, 4) probabilities
def _vec(p):
    return [p[a] for a in CALL_ACTIONS]


def personal_blend(user, model, *, use=("circle", "contact", "contact_activity"), half_life=P.HALF_LIFE_DAYS, detect=False, kappa=P.KAPPA):
    history, out = defaultdict(list), []
    for c in user:
        keys = [("circle", (c.circle, c.engagement)), ("contact", (c.contact,)), ("contact_activity", (c.contact, c.engagement))]
        keys = [(n, k) for n, k in keys if n in use and (n == "contact" or c.engagement != "unknown") and (n == "circle" or c.contact)]
        levels = [(n, P.decayed_counts(history[(n, k)], c.at_ms, half_life_days=half_life, detect_change=detect)[0]) for n, k in keys if history[(n, k)]]
        out.append(_vec(P.blend(P.prior(c.key, model), levels, kappa)))
        for n, k in keys:
            history[(n, k)].append((c.at_ms, c.action))
    return np.array(out)


def last_action(user):
    last, out = {}, []
    for c in user:
        k = c.contact or c.circle
        p = [0.05] * 4
        p[A[last.get(k, "answer_call")]] = 0.85
        out.append(p)
        last[k] = c.action
    return np.array(out)


def earlier_baseline(user):
    """The formula from prism-w2/predict.py, with its habit per relationship group kept up to date."""
    prior, seen, out = np.array([.45, .20, .10, .25]), defaultdict(Counter), []
    for c in user:
        n, p = seen[c.circle], prior
        if n:
            top, k = n.most_common(1)[0]
            total = sum(n.values())
            target = np.full(4, (1 - k / total) / 3)
            target[A[top]] = k / total
            w = 0.5 * min(1, k / 10)
            p = (1 - w) * p + w * target
        out.append(p / p.sum())
        n[c.action] += 1
    return np.array(out)


# ------------------------------------------------------------------ metrics
def ece(p, y, bins=10):
    conf, hit = p.max(1), p.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[which == b].mean() - hit[which == b].mean()) * (which == b).mean() for b in range(bins) if (which == b).any()))


def score(probs, users):
    p, y = np.concatenate(probs), np.array([A[c.action] for u in users for c in u])
    order = np.argsort(-p, 1)
    return {"top1": float((order[:, 0] == y).mean()), "top2": float(((order[:, :2] == y[:, None]).any(1)).mean()),
            "brier": float(((p - np.eye(4)[y]) ** 2).sum(1).mean()), "log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()), "ece": ece(p, y)}


def per_user(probs, users):
    return np.array([(p.argmax(1) == [A[c.action] for c in u]).mean() for p, u in zip(probs, users)])


def gain(a, b, seed=7, rounds=5000):
    """Mean difference in per-user accuracy with a 95% bootstrap interval over users."""
    d, r = a - b, np.random.default_rng(seed)
    means = d[r.integers(0, len(d), (rounds, len(d)))].mean(1)
    return {"points": float(100 * d.mean()), "low": float(100 * np.quantile(means, .025)), "high": float(100 * np.quantile(means, .975))}


def mixed(blend, sequence):
    r = np.exp((1 - P.SEQUENCE_WEIGHT) * np.log(blend + 1e-9) + P.SEQUENCE_WEIGHT * np.log(sequence + 1e-9))
    return r / r.sum(1, keepdims=True)


def train_models():
    """Rebuild prior.json and lstm.json from the synthetic training users."""
    from .lstm import LSTM, shipped
    train, dev = cohort("train", SIZES["train"]), cohort("dev", SIZES["dev"])
    P.PRIOR_FILE.write_text(json.dumps(train_prior(train), indent=1) + "\n", encoding="utf-8")
    P.prior_model.cache_clear()
    net, t0 = LSTM(32), time.perf_counter()
    loss = net.fit(train, dev)
    net.save()
    shipped.cache_clear()
    return {"dev_log_loss": round(float(loss), 4), "lstm_parameters": net.parameters, "train_seconds": round(time.perf_counter() - t0, 1)}


def run(split="test", out=None):
    from .lstm import encode, shipped
    users, model, net = cohort(split, SIZES[split]), P.prior_model(), shipped()
    majority = Counter(c.action for u in cohort("train", SIZES["train"]) for c in u)
    flat = np.array([majority[a] for a in CALL_ACTIONS]) / sum(majority.values())
    sequence = list(net.forward(np.stack([encode(u)[0] for u in users]))[0])

    def blend(**kw):
        return [personal_blend(u, model, **kw) for u in users]

    def both(rows):
        return [mixed(b, s) for b, s in zip(rows, sequence)]
    full = blend()
    systems = {
        "Always the most common action": [np.tile(flat, (len(u), 1)) for u in users],
        "Repeat the last action with this contact": [last_action(u) for u in users],
        "Earlier prism-w2 baseline": [earlier_baseline(u) for u in users],
        "Population prior, no memory": blend(use=()),
        "Blend only": full, "LSTM only": sequence, OURS: both(full),
        "This build without per-contact memory": both(blend(use=("circle",))),
        "This build without fading": both(blend(half_life=1e9)),
        "This build with change detection": both(blend(detect=True))}
    ours = per_user(systems[OURS], users)
    result = {"split": split, "users": len(users), "calls": sum(map(len, users)), "synthetic": True,
              "ceiling_top1": float(np.mean([c.action == c.ideal for u in users for c in u])),
              "systems": {n: score(p, users) for n, p in systems.items()},
              "gain_over": {n: gain(ours, per_user(p, users)) for n, p in systems.items() if n != OURS},
              "learning_curve": {n: {f"{a + 1}-{b}": float(np.mean([systems[n][i][t].argmax() == A[u[t].action] for i, u in enumerate(users) for t in range(a, b)]))
                                     for a, b in ((0, 10), (10, 30), (30, 75), (75, 150))}
                                 for n in ("Population prior, no memory", "LSTM only", OURS)}}
    if out:
        Path(out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
