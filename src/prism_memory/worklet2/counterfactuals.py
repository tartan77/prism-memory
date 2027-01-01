"""Agreement with blind, human-written counterfactuals, the measure named in the challenge brief.

People fill in `would_do` and `should_do` without seeing the system's answer. The sheet never contains it.
"""
from __future__ import annotations
import csv
import itertools
import random
from .contracts import CALL_ACTIONS
from .demo import Demo

WHO = {"c_papa": "father (close)", "c_arjun": "close friend", "c_neha": "colleague", "c_ravi": "plumber", None: "unsaved number"}
FIELDS = ["id", "caller", "user_is", "attempts_in_3_min", "user_seems", "would_do", "should_do", "labeller", "notes"]


def scenarios(n=40, seed=11):
    grid = list(itertools.product(WHO, ("free", "busy", "meeting", "driving", "sleeping"), (1, 3), (None, 0.85)))
    random.Random(seed).shuffle(grid)
    return [dict(id=f"s{i + 1:02d}", contact=c, engagement=e, attempts=a, stress=s) for i, (c, e, a, s) in enumerate(grid[:n])]


def write_sheet(path):
    rows = scenarios()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for s in rows:
            w.writerow({"id": s["id"], "caller": WHO[s["contact"]], "user_is": s["engagement"], "attempts_in_3_min": s["attempts"],
                        "user_seems": "stressed" if s["stress"] else "not known", "would_do": "", "should_do": "", "labeller": "", "notes": ""})
    return len(rows)


def score(rows):
    """Labels must be answer_call, defer_call, decline_call or ignore_call. Unlabelled rows are skipped and counted."""
    from .cli import _engine
    known, hits, skipped = {s["id"]: s for s in scenarios()}, {"would_do": [], "should_do": []}, 0
    for r in rows:
        s = known.get((r.get("id") or "").strip())
        labels = {k: (r.get(k) or "").strip() for k in hits}
        if not s or not any(v in CALL_ACTIONS for v in labels.values()):
            skipped += 1
            continue
        d = Demo(_engine(":memory:"), "demo-persona", 1_796_000_000_000).ring(**{k: v for k, v in s.items() if k != "id"})
        answers = {"would_do": (d["prediction"]["user_actions"] or [{"action": None}])[0]["action"], "should_do": d["claim"]["advisory"]["suggested_action"]}
        for k, v in labels.items():
            if v in CALL_ACTIONS:
                hits[k].append(answers[k] == v)
    return {"skipped": skipped, **{k: {"labelled": len(v), "agreement": round(sum(v) / len(v), 4) if v else None} for k, v in hits.items()}}
