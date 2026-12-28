"""What will the user do? prediction.schema.json v1.0.

Two small models, averaged with equal weight (chosen on development users):

1. Personal blend. A population prior is pulled towards this user's own reviewed history, level by level:
       prior(scenario) -> same circle and activity -> this contact -> this contact in this activity
   Each level is a Dirichlet update, p' = (counts + k * p) / (N + k), with a 60-day half-life. It learns from
   one outcome at a time and every count traces back to memory ids.
2. A tiny LSTM (lstm.py) over the user's recent calls, which picks up the user's general style sooner.

Without any personal history or stated preference that applies, the answer is "abstained".
"""
from __future__ import annotations
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from prism_memory.beliefs.math import compare
from . import contracts
from .contracts import CALL_ACTIONS, MESSAGE_ACTIONS, NOTIFICATION_ACTIONS

DAY = 86_400_000
HALF_LIFE_DAYS = 60
KAPPA = {"circle": 1.0, "relationship": 4.0, "contact": 6.0, "contact_activity": 1.5}   # chosen on dev users
SEQUENCE_WEIGHT = 0.5      # share of the LSTM in the geometric mean, chosen on dev users
STATED_WEIGHT = 8.0        # an explicit user statement, same weight as in the belief engine
IMPORT_CAP = 10.0          # imported habits never count for more than ten observations
MIN_PERSONAL = 1.0         # below one effective observation there is nothing personal to cite: abstain
MIN_OUTCOME_SAMPLES = 5
ACTION_HORIZON_MS = 30_000
PRIOR_FILE = Path(__file__).with_name("prior.json")
PATTERN_ORDER = ("circle", "relationship", "contact", "contact_activity")


# ------------------------------------------------------------------ population prior
def features(circle, persistence, engagement, strain):
    return (f"c{circle}", f"p_{persistence}", f"e_{engagement}", f"s_{strain}", f"c{circle}*e_{engagement}",
            f"c{circle}*p_{persistence}", "bias")


@lru_cache(maxsize=1)
def prior_model():
    return json.loads(PRIOR_FILE.read_text(encoding="utf-8"))


def prior(scenario_key, model=None):
    model = model or prior_model()
    scores = [sum(model["weights"][a].get(f, 0.0) for f in features(*scenario_key)) for a in CALL_ACTIONS]
    top = max(scores)
    e = [math.exp(x - top) for x in scores]
    return {a: v / sum(e) for a, v in zip(CALL_ACTIONS, e)}


# ------------------------------------------------------------------ personal history
def decayed_counts(history, now_ms, *, half_life_days=HALF_LIFE_DAYS, detect_change=False):
    """history: [(time, action)] oldest first -> (weights by action, index of the first episode used).

    detect_change cuts the history at a detected change of habit, using the belief engine's test. It is off by
    default because it gave no measurable gain over fading alone.
    """
    start = 0
    if detect_change and len(history) >= 8:
        recent = history[-60:]
        usual = Counter(a for _, a in recent).most_common(1)[0][0]
        test = compare([int(a == usual) for _, a in recent], [{}] * len(recent))
        if test["decision"] == "changed" and test["split"]:
            start = len(history) - len(recent) + test["split"]
    counts = {}
    for t, a in history[start:]:
        counts[a] = counts.get(a, 0.0) + 0.5 ** (max(0, now_ms - t) / DAY / half_life_days)
    return counts, start


def blend(p, levels, kappa=KAPPA):
    for name, counts in levels:
        total = sum(counts.values())
        if total > 0:
            k = kappa[name]
            p = {a: (counts.get(a, 0.0) + k * p[a]) / (total + k) for a in p}
    return p


def combine(p, q, weight=SEQUENCE_WEIGHT):
    """Weighted geometric mean of two distributions."""
    r = {a: math.exp((1 - weight) * math.log(p[a] + 1e-9) + weight * math.log(q[a] + 1e-9)) for a in p}
    total = sum(r.values())
    return {a: v / total for a, v in r.items()}


def model_key(key):
    """The models were not trained on "already on a call"; they see it as busy."""
    return (key[0], key[1], "busy" if key[2] == "on_call" else key[2], key[3])


def _rounded(p):
    ranked = sorted(((a, round(v, 4)) for a, v in p.items()), key=lambda x: (-x[1], x[0]))
    first = round(1 - sum(v for _, v in ranked[1:]), 4)
    return [{"action": a, "p": first if i == 0 else v} for i, (a, v) in enumerate(ranked)]


# ------------------------------------------------------------------ the prediction document
def actions_for(family):
    return {"call": CALL_ACTIONS, "message": MESSAGE_ACTIONS, "notification": NOTIFICATION_ACTIONS}.get(family)


def _match(context, relationship, situation, scenario):
    """Does a stored context apply here? A field the snapshot cannot confirm does not match."""
    from .search import engagement_of
    checks = {"relationship": relationship, "contact_ref": situation.contact_ref, "event_type": situation.event_type,
              "availability": situation.availability}
    for k, want in checks.items():
        if k in context and context[k] != want:
            return False
    if "activity" in context and (engagement_of(context["activity"]) or context["activity"]) != scenario.engagement:
        return False
    return "channel" not in context or context["channel"] in (situation.channel, "phone_call" if situation.family == "call" else "message")


def predict(situation, scenarios, relationship, retrieval, sidecar, appraisal, outcome_rates, history=(), *, data_origin, now_ms, model=None, memory_block=None):
    """`history` is the user's consented call episodes, oldest first: [(contact, scenario key, action)].

    Optional ``memory_block`` is the read-only ledger-memory projection.  It adds
    two guards: transient anomaly beliefs are excluded from personalization, and
    an explicit relationship correction to L3/L4 stops stale saved-contact
    history from driving predictions for this caller.
    """
    names = actions_for(situation.family)
    block = memory_block or {}
    blocked_ids = set(block.get("anomaly_belief_ids") or [])
    relationship_corrected = bool(block.get("relationship_memory_changed")) and block.get("effective_level") in ("L3", "L4")
    relationship = relationship["relationship"] if relationship else None
    total_p = sum(s.p for s in scenarios) or 1.0
    mixed, used, personal = ({a: 0.0 for a in names} if names else {}), {}, 0.0
    from .lstm import shipped
    sequence = shipped().next_action(
        [(c, model_key(k), a) for c, k, a in history], [(situation.contact_ref if s.circle <= 2 else None, model_key(s.key)) for s in scenarios]) if situation.family == "call" and history else None
    for n, s in enumerate(scenarios if names else []):
        levels = {k: {} for k in PATTERN_ORDER}
        stated = {}
        for item in retrieval["items"]:
            if item["record_type"] == "behavior_pattern":
                b, meta = item["behavior_pattern"], sidecar.get(item["memory_id"], {})
                if b["action"] not in names:
                    continue
                if item["memory_id"] in blocked_ids:
                    continue                  # transient anomaly: protected from changing predictions
                level = meta.get("level", "relationship")
                if relationship_corrected and level in ("relationship", "contact", "contact_activity"):
                    continue                  # explicit correction: stale saved-contact habits no longer apply
                if level != "circle" and s.circle > 2:
                    continue                      # in this scenario the caller is not the saved person
                if level in ("circle", "contact_activity") and meta.get("engagement") != s.engagement:
                    continue
                if level == "circle" and meta.get("circle") != s.circle:
                    continue
                if level == "relationship" and not _match(b["context"], relationship, situation, s):
                    continue
                if level == "relationship":
                    seen = min(IMPORT_CAP, meta.get("weight", b["support_count"]))
                    f = b.get("observed_frequency", 0.5)
                    row = {a: seen * (f if a == b["action"] else (1 - f) / (len(names) - 1)) for a in names}
                else:
                    row = {b["action"]: meta["n_eff"]}
                for a, w in row.items():
                    levels[level][a] = levels[level].get(a, 0.0) + w
                used[item["memory_id"]] = used.get(item["memory_id"], 0.0) + sum(row.values()) * s.p
                if s.engagement != "on_call" or meta.get("engagement") == "on_call":
                    personal += sum(row.values()) * s.p / total_p
            elif item["record_type"] == "value_preference":
                v = item["value_preference"]
                if v.get("preferred_action") in names and s.circle <= 2 and _match(v.get("context", {}), relationship, situation, s):
                    stated[v["preferred_action"]] = stated.get(v["preferred_action"], 0.0) + STATED_WEIGHT
                    used[item["memory_id"]] = used.get(item["memory_id"], 0.0) + STATED_WEIGHT * s.p
                    personal += STATED_WEIGHT * s.p / total_p
        base = prior(model_key(s.key), model) if situation.family == "call" else {a: 1 / len(names) for a in names}
        levels["relationship"] = {a: levels["relationship"].get(a, 0) + stated.get(a, 0) for a in names} if stated else levels["relationship"]
        p = blend(base, [(k, levels[k]) for k in PATTERN_ORDER])
        if sequence:
            p = combine(p, sequence[n])
        for a in names:
            mixed[a] += p[a] * s.p / total_p

    doc = {"schema_version": "1.0.0", "context_ref": situation.ref(data_origin), "prediction_id": f"pred_{situation.event_id}"[:128],
           "appraisal_id": appraisal["appraisal_id"], "retrieval_id": retrieval["retrieval_id"], "generated_at_unix_ms": now_ms,
           "model": {"model_ref": "w2_blend_lstm", "model_version": "1", "method": "statistical", "artifact_ref": "lstm.json"},
           "action_taxonomy_version": "1.0.0", "action_horizon_ms": ACTION_HORIZON_MS}
    reason = None
    if not names:
        reason = "this event type has no user action to predict"
    elif personal < MIN_PERSONAL:
        reason = "no reviewed history or stated preference of this user applies here"
        if scenarios[0].engagement == "on_call":
            reason = "no history yet of what this user does when a second call arrives"
    if reason:
        blank = {"value": None, "calibration_status": "unavailable", "meaning": "No prediction was made."}
        doc.update(action_status="abstained", user_actions=[], action_confidence=blank,
                   support={"evidence_ids": [], "memory_ids": []}, outcomes=[], abstention_reason=reason)
        return contracts.check_prediction(doc)
    ranked = _rounded(mixed)
    cited = sorted(used, key=lambda m: (-used[m], m))[:12]
    doc.update(action_status="predicted", user_actions=ranked,
               action_confidence={"value": ranked[0]["p"], "calibration_status": "uncalibrated",
                                  "meaning": "Probability given to the top action. Checked on synthetic users only."},
               support={"evidence_ids": situation.cite("trigger_event.event_type", "user_context.primary_activity",
                                                       "user_context.calendar_commitments.kind"), "memory_ids": cited},
               outcomes=_outcomes(situation, ranked, outcome_rates), abstention_reason=None)
    return contracts.check_prediction(doc)


def _outcomes(situation, ranked, rates):
    """Follow-up events, estimated only from this user's own closed windows."""
    if situation.family != "call":
        return []
    unanswered = 1 - next(a["p"] for a in ranked if a["action"] == "answer_call")
    out = []
    for what, horizon in (("sender_retries_within_5min", 300_000), ("user_contacts_back_within_30min", 1_800_000)):
        yes, n = rates.get(what, (0, 0))
        enough = n >= MIN_OUTCOME_SAMPLES
        p = round(unanswered * (yes + 1) / (n + 2), 4) if enough else None
        out.append({"what": what, "status": "estimated" if enough else "abstained", "p": p, "horizon_ms": horizon,
                    "support": {"evidence_ids": situation.cite("trigger_event.event_type", "trigger_event.repeat_count"), "memory_ids": []},
                    "confidence": {"value": round(n / (n + 10), 3), "calibration_status": "uncalibrated",
                                   "meaning": f"Grows with the number of past unanswered calls seen in this circle ({n})."}
                    if enough else {"value": None, "calibration_status": "unavailable", "meaning": f"Only {n} past cases; {MIN_OUTCOME_SAMPLES} needed."}})
    return out
