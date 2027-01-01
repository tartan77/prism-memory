"""A small LSTM in plain numpy (8,452 weights). It reads a user's past calls in order and learns what
kind of person this is, for example "never picks up while busy", from very few examples.

It keeps no hidden state between calls: the state is rebuilt from the stored, consented episodes every
time, so erasing an episode really removes its influence. Weights were trained on synthetic users.
"""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .contracts import CALL_ACTIONS

CIRCLES, PERSISTENCE = (1, 2, 3, 4), ("single", "again", "insistent")
ENGAGEMENT, STRAIN = ("free", "busy", "meeting", "driving", "sleeping", "on_call", "unknown"), ("calm", "strained", "unknown")
SIZE = 17 + 5 + 5 + 4 + 1
WEIGHTS = Path(__file__).with_name("lstm.json")
HISTORY = 150                         # sequence length used in training


class Encoder:
    """Turns a call into an input vector using only calls observed before it."""

    def __init__(self):
        self.by_contact, self.by_situation, self.share = {}, {}, {}

    @staticmethod
    def _who(contact, circle):
        return contact or f"circle{circle}"

    def vector(self, contact, key):
        circle, persistence, engagement, strain = key
        x, i = np.zeros(SIZE), 0
        for options, value in ((CIRCLES, circle), (PERSISTENCE, persistence), (ENGAGEMENT, engagement), (STRAIN, strain)):
            x[i + options.index(value)] = 1
            i += len(options)
        who = self._who(contact, circle)
        x[17 + self.by_contact.get(who, 4)] = 1
        x[22 + self.by_situation.get((circle, engagement), 4)] = 1
        n = self.share.get(who, np.zeros(4))
        x[27:31] = n / max(1, n.sum())
        x[31] = min(1, n.sum() / 10)
        return x

    def observe(self, contact, key, action):
        a, who = CALL_ACTIONS.index(action), self._who(contact, key[0])
        self.by_contact[who] = self.by_situation[(key[0], key[2])] = a
        self.share.setdefault(who, np.zeros(4))[a] += 1
        return a


def encode(calls):
    """(T, SIZE) inputs built only from the past, and (T,) labels."""
    e, x, y = Encoder(), np.zeros((len(calls), SIZE)), np.zeros(len(calls), int)
    for t, c in enumerate(calls):
        x[t] = e.vector(c.contact, c.key)
        y[t] = e.observe(c.contact, c.key, c.action)
    return x, y


class LSTM:
    def __init__(self, hidden=32, seed=0):
        r, h = np.random.default_rng(seed), hidden
        self.h = h
        self.p = {"W": r.normal(0, 1 / np.sqrt(SIZE + h), (4 * h, SIZE + h)), "b": np.zeros(4 * h),
                  "V": r.normal(0, 1 / np.sqrt(h), (4, h)), "c": np.zeros(4)}
        self.p["b"][h:2 * h] = 1                              # start by remembering

    @property
    def parameters(self):
        return sum(v.size for v in self.p.values())

    def forward(self, x):
        """x: (B, T, SIZE) -> probabilities (B, T, 4) and what the backward pass needs."""
        b, steps, _ = x.shape
        h, c, cache, probs = np.zeros((b, self.h)), np.zeros((b, self.h)), [], np.zeros((b, steps, 4))
        for t in range(steps):
            z = np.concatenate([x[:, t], h], 1)
            i, f, o, g = np.split(z @ self.p["W"].T + self.p["b"], 4, 1)
            i, f, o, g = 1 / (1 + np.exp(-i)), 1 / (1 + np.exp(-f)), 1 / (1 + np.exp(-o)), np.tanh(g)
            before, c = c, f * c + i * g
            h = o * np.tanh(c)
            s = h @ self.p["V"].T + self.p["c"]
            e = np.exp(s - s.max(1, keepdims=True))
            probs[:, t] = e / e.sum(1, keepdims=True)
            cache.append((z, i, f, o, g, before, c, h))
        return probs, cache

    def gradients(self, x, y):
        probs, cache = self.forward(x)
        b, steps = y.shape
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        dh, dc = np.zeros((b, self.h)), np.zeros((b, self.h))
        for t in reversed(range(steps)):
            z, i, f, o, a, before, c, h = cache[t]
            ds = probs[:, t].copy()
            ds[np.arange(b), y[:, t]] -= 1
            ds /= b * steps
            g["V"] += ds.T @ h
            g["c"] += ds.sum(0)
            dh = dh + ds @ self.p["V"]
            tc = np.tanh(c)
            dc = dc + dh * o * (1 - tc ** 2)
            dz = np.concatenate([dc * a * i * (1 - i), dc * before * f * (1 - f), dh * tc * o * (1 - o), dc * i * (1 - a ** 2)], 1)
            g["W"] += dz.T @ z
            g["b"] += dz.sum(0)
            dh, dc = (dz @ self.p["W"])[:, SIZE:], dc * f
        return -np.log(probs[np.arange(b)[:, None], np.arange(steps), y] + 1e-12).mean(), g

    def fit(self, train, dev, epochs=60, batch=25, rate=0.01, patience=8, seed=0):
        x, y = (np.stack(v) for v in zip(*map(encode, train)))
        dx, dy = (np.stack(v) for v in zip(*map(encode, dev)))
        r, m, v, step = np.random.default_rng(seed), {k: 0 for k in self.p}, {k: 0 for k in self.p}, 0
        best, kept, bad = np.inf, None, 0
        for _ in range(epochs):
            order = r.permutation(len(x))
            for s in range(0, len(x), batch):
                step += 1
                _, g = self.gradients(x[order[s:s + batch]], y[order[s:s + batch]])
                norm = np.sqrt(sum((q ** 2).sum() for q in g.values()))
                for k in self.p:
                    q = g[k] * min(1, 1 / (norm + 1e-9))
                    m[k], v[k] = .9 * m[k] + .1 * q, .999 * v[k] + .001 * q ** 2
                    self.p[k] = self.p[k] - rate * (m[k] / (1 - .9 ** step)) / (np.sqrt(v[k] / (1 - .999 ** step)) + 1e-8)
            pr, _ = self.forward(dx)
            loss = -np.log(np.take_along_axis(pr, dy[..., None], 2) + 1e-12).mean()
            if loss < best - 1e-4:
                best, kept, bad = loss, {k: q.copy() for k, q in self.p.items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        self.p = kept
        return best

    # -------------------------------------------------------------- use on the device
    def save(self, path=WEIGHTS):
        Path(path).write_text(json.dumps({"provenance": "trained on synthetic users (sim.py, seeds 10000-10149); not real people", "hidden": self.h,
                                          "weights": {k: np.round(v, 4).tolist() for k, v in self.p.items()}}, separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path=WEIGHTS):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        net = cls(d["hidden"])
        net.p = {k: np.array(v) for k, v in d["weights"].items()}
        return net

    def _step(self, x, h, c):
        i, f, o, g = np.split(self.p["W"] @ np.concatenate([x, h]) + self.p["b"], 4)
        c = c / (1 + np.exp(-f)) + np.tanh(g) / (1 + np.exp(-i))
        return np.tanh(c) / (1 + np.exp(-o)), c

    def next_action(self, history, candidates):
        """history: [(contact, scenario key, action)] oldest first; candidates: [(contact, scenario key)].

        Returns one probability row per candidate."""
        e, h, c = Encoder(), np.zeros(self.h), np.zeros(self.h)
        for who, key, action in history[-HISTORY:]:
            h, c = self._step(e.vector(who, key), h, c)
            e.observe(who, key, action)
        rows = []
        for contact, key in candidates:
            s = self.p["V"] @ self._step(e.vector(contact, key), h, c)[0] + self.p["c"]
            s = np.exp(s - s.max())
            rows.append(dict(zip(CALL_ACTIONS, (s / s.sum()).tolist())))
        return rows


@lru_cache(maxsize=1)
def shipped():
    return LSTM.load()
