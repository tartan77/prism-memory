"""Training data export: training_dataset.schema.json v1.2.0, task "situation_appraisal".

A sample is what was known when the event arrived (evidence and retrieved memories) and the reading of the
situation a model should learn to write. Two sources, never mixed up:

real       events from the user's own memory. Only appraisals the user or a named reviewer has approved, and
           only while consent for "training" is active.
synthetic  made-up users run through the same pipeline. The target is what the rules wrote, marked synthetic. It
           teaches format and grounding, not judgement.

What the user did is included as a label beside the target, never in the input.
"""
from __future__ import annotations
import copy
import json
import random
from collections import Counter, defaultdict
from . import contracts
from .appraise import SYSTEM, facts_and_memories
from .contracts import ContractError
from .persona_store import DAY, dumps, short_hash
from .personas import SCOPES, load_persona
from .scenarios import handoff
from .sim import START, STATES, _habit, _traits

STATEMENTS = ("what_is_happening", "meaning_for_user", "other_party_needs")
SPLITS = ("train", "validation", "test", "ood_test")
CHAT_SYSTEM = SYSTEM.replace("You rewrite a short factual appraisal", "You write a short factual appraisal")


# ------------------------------------------------------------------ review
def unreviewed(store, subject, limit=20):
    """Newest appraisals nobody has judged yet."""
    with store.lock:
        rows = store.db.execute("SELECT d.event_id, d.trace FROM w2_decisions d LEFT JOIN w2_labels l ON l.subject_ref=d.subject_ref AND l.event_id=d.event_id "
                                "WHERE d.subject_ref=? AND l.event_id IS NULL ORDER BY d.created_ms DESC LIMIT ?", (subject, limit)).fetchall()
    out = []
    for r in rows:
        claim = json.loads(r["trace"])["appraisal"]["claim"]
        out.append({"event_id": r["event_id"], **{k: claim[k]["text"] for k in STATEMENTS}, "urgency": claim["urgency"]})
    return out


def corrected(claim, edits):
    """Apply the reviewer's changes. A plain string replaces a statement's text and keeps what it cites."""
    target = copy.deepcopy(claim)
    for key, value in (edits or {}).items():
        if key not in target:
            raise ContractError("the correction names a field an appraisal does not have")
        target[key] = {**target[key], "text": value} if key in STATEMENTS and isinstance(value, str) else value
    return contracts.check("appraisal", target, "AppraisalTarget")


def review_appraisal(store, subject, event_id, approve, now_ms, *, reviewer="user", edits=None):
    """Judge one appraisal: right, right after these edits, or not usable. A later review replaces an earlier one."""
    if reviewer.startswith("rules"):
        raise ContractError("a reviewer is a person")
    if edits and not approve:
        raise ContractError("a rejected appraisal has no corrected version")
    with store.lock, store.db:
        d = store.db.execute("SELECT trace FROM w2_decisions WHERE subject_ref=? AND event_id=?", (subject, event_id)).fetchone()
        if not d:
            raise KeyError("event not found")
        trace = json.loads(d["trace"])
        target = corrected(trace["appraisal"]["claim"], edits) if approve else None
        if target:
            _known_ids(target, trace["appraisal"]["evidence"], trace["retrieved_memory"]["items"])
        store.db.execute("INSERT OR REPLACE INTO w2_labels VALUES(?,?,?,?,?,?)",
                         (subject, event_id, "approved" if approve else "rejected", reviewer, now_ms, dumps(target)))
    return {"event_id": event_id, "status": "approved" if approve else "rejected", "edited": bool(edits)}


# ------------------------------------------------------------------ export
def _known_ids(target, evidence, memories):
    ev, mem = contracts.cited(target)
    if ev - {e["evidence_id"] for e in evidence} or mem - {m["memory_id"] for m in memories}:
        raise ContractError("the target cites something that is not in the input")


def split_of(group):
    """80/10/10 by a hash, so one person is always in the same split, in every export."""
    n = int(short_hash("split", group, n=8), 16) % 10
    return "test" if n == 9 else "validation" if n == 8 else "train"


def _sample(store, d, target, provenance, consent, split):
    trace = json.loads(d["trace"])
    appraisal, subject = trace["appraisal"], d["subject_ref"]
    with store.lock:
        f = store.db.execute("SELECT document FROM w2_feedback WHERE subject_ref=? AND event_id=? AND status='eligible' ORDER BY rowid DESC LIMIT 1",
                             (subject, d["event_id"])).fetchone()
    outcome = json.loads(f["document"]) if f else {"actual_user_action": None, "outcome_labels": []}
    return {"sample_id": f"s_{short_hash(subject, d['event_id'], n=24)}", "split": split, "group_ref": f"g_{short_hash('group', subject, n=24)}",
            "context_ref": appraisal["context_ref"], "prediction_cutoff_unix_ms": d["created_ms"],
            "input": {"event_type": json.loads(d["scenario"])["event_type"], "evidence": appraisal["evidence"], "retrieved_memories": trace["retrieved_memory"]["items"]},
            "target": target, "label_provenance": provenance, "training_consent_ref": consent,
            "actual_user_action": outcome["actual_user_action"], "outcome_labels": outcome["outcome_labels"]}


def _dataset(samples, dataset_id, now_ms):
    samples.sort(key=lambda s: (SPLITS.index(s["split"]), s["group_ref"], s["prediction_cutoff_unix_ms"], s["sample_id"]))
    doc = {"schema_version": "1.2.0", "dataset_id": dataset_id, "dataset_version": short_hash(dumps(samples)), "created_at_unix_ms": now_ms,
           "task": "situation_appraisal", "samples": samples}
    return check_dataset(doc)


def export_real(store, subjects, now_ms, *, dataset_id="prism_appraisal_reviewed"):
    """Approved appraisals of people who consent to training. Returns (dataset, what was left out and why)."""
    samples, left_out = [], Counter()
    for subject in dict.fromkeys(subjects):
        info = store.subject(subject)
        if not info:
            raise KeyError("subject not found")
        consent = next(iter(store.consents(subject, ("training",), now_ms)), None)
        if not consent:
            raise PermissionError("consent for training is not active")
        with store.lock:
            rows = store.db.execute("SELECT d.*, l.status, l.reviewer_ref, l.reviewed_ms, l.target FROM w2_decisions d LEFT JOIN w2_labels l "
                                    "ON l.subject_ref=d.subject_ref AND l.event_id=d.event_id WHERE d.subject_ref=?", (subject,)).fetchall()
        for d in rows:
            if d["status"] != "approved":
                left_out["rejected in review" if d["status"] else "not reviewed yet"] += 1
                continue
            provenance = {"origin": "user_confirmed" if d["reviewer_ref"] == "user" else "human_reviewed", "source_ref": d["event_id"],
                          "reviewer_ref": d["reviewer_ref"], "reviewed_at_unix_ms": d["reviewed_ms"], "review_status": "approved"}
            samples.append(_sample(store, d, json.loads(d["target"]), provenance, consent, split_of(subject)))
    if not samples:
        raise ValueError("nothing to export: " + (", ".join(f"{n} {why}" for why, n in left_out.items()) or "no events yet"))
    samples, same = _drop_look_alikes(samples)
    if same:
        left_out["reads the same as a sample in another split"] = same
    return _dataset(samples, dataset_id, now_ms), dict(left_out)


# ------------------------------------------------------------------ the rules JSON Schema cannot express
def _signature(s):
    """Two samples with the same signature would read the same to a model: ids and times are ignored, scores rounded."""
    facts = sorted((e["field_path"], dumps(round(e["value"], 1) if isinstance(e["value"], float) else e["value"])) for e in s["input"]["evidence"]
                   if not e["field_path"].endswith(("_ref", "_unix_ms")))
    kinds = sorted(dumps({k: v for k, v in m[m["record_type"]].items() if not k.endswith("_ref")}) for m in s["input"]["retrieved_memories"]
                   if m["record_type"] == "relationship")
    return dumps([s["input"]["event_type"], facts, kinds, [s["target"][k]["text"] for k in STATEMENTS]])


def _drop_look_alikes(samples):
    """Keep a held-out sample only if no other split already has one that reads the same. Training comes first."""
    kept, seen = [], {}
    for s in sorted(samples, key=lambda s: SPLITS.index(s["split"])):
        if seen.setdefault(_signature(s), s["split"]) == s["split"]:
            kept.append(s)
    return kept, len(samples) - len(kept)


def check_dataset(doc):
    contracts.check("training_dataset", doc)
    ids, split_by_group, seen = set(), {}, {}
    for s in doc["samples"]:
        where, cutoff = s["sample_id"], s["prediction_cutoff_unix_ms"]
        if where in ids:
            raise ContractError(f"training_dataset: {where} appears twice")
        ids.add(where)
        if split_by_group.setdefault(s["group_ref"], s["split"]) != s["split"]:
            raise ContractError(f"training_dataset: {where} puts one person in two splits")
        _known_ids(s["target"], s["input"]["evidence"], s["input"]["retrieved_memories"])
        late = [e["observed_at_unix_ms"] for e in s["input"]["evidence"]] + [
            v for m in s["input"]["retrieved_memories"] for k, v in m[m["record_type"]].items() if k in ("occurred_at_unix_ms", "window_end_unix_ms", "last_interaction_at_unix_ms")]
        if any(t > cutoff for t in late):
            raise ContractError(f"training_dataset: {where} contains something learned after the event")
        synthetic = s["context_ref"]["data_origin"] == "synthetic"
        if s["label_provenance"]["origin"] == "synthetic" and not synthetic:
            raise ContractError(f"training_dataset: {where} is a real event with a made-up label")
        if not synthetic and not s["training_consent_ref"]:
            raise ContractError(f"training_dataset: {where} has no consent for training")
        if seen.setdefault(_signature(s), s["split"]) != s["split"]:
            raise ContractError(f"training_dataset: {where} also appears in another split")
    return doc


def summary(doc):
    by = lambda f: dict(sorted(Counter(f(s) for s in doc["samples"]).items()))
    return {"dataset_id": doc["dataset_id"], "dataset_version": doc["dataset_version"], "samples": len(doc["samples"]),
            "people": len({s["group_ref"] for s in doc["samples"]}), "splits": by(lambda s: s["split"]), "label_origin": by(lambda s: s["label_provenance"]["origin"]),
            "with_user_action": sum(s["actual_user_action"] is not None for s in doc["samples"])}


# ------------------------------------------------------------------ chat format for fine-tuning tools
def chat(doc):
    """{split: [{"messages": [...]}]} in the answer format the pipeline accepts from a local model.

    Samples whose target cites a memory the model would not be shown are skipped; the count is returned.
    """
    out, skipped = defaultdict(list), 0
    for s in doc["samples"]:
        text, shown = facts_and_memories(s["input"]["evidence"], s["input"]["retrieved_memories"])
        answer = {k: {"text": s["target"][k]["text"], "status": s["target"][k]["status"],
                      "support_ids": s["target"][k]["support"]["evidence_ids"] + s["target"][k]["support"]["memory_ids"]} for k in STATEMENTS}
        if {m for k in STATEMENTS for m in s["target"][k]["support"]["memory_ids"]} - shown:
            skipped += 1
            continue
        out[s["split"]].append({"id": s["sample_id"], "messages": [{"role": "system", "content": CHAT_SYSTEM}, {"role": "user", "content": text},
                                                                   {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]})
    return dict(out), skipped


# ------------------------------------------------------------------ synthetic users
RELATIONSHIPS = (("family", "close"), ("partner", "close"), ("friend", "close"), ("friend", "moderate"), ("colleague", "moderate"), ("manager", "moderate"),
                 ("classmate", "moderate"), ("teacher", "distant"), ("service_contact", "distant"), ("acquaintance", "distant"))
HELD_OUT = ("second_call", "failed_verification", "back_after_years", "known_contact_on_flagged_line")   # only ever in ood_test


def _person(seed, ood):
    r = random.Random(seed)
    people = [{"contact_ref": f"c_{short_hash(seed, i, n=6)}", "relationship": rel, "closeness": close, "tone": "neutral", "preferred_channels": ["phone_call"]}
              for i, (rel, close) in enumerate(r.sample(RELATIONSHIPS, 6))]
    if ood and not any(p["closeness"] == "close" for p in people):
        people[0] |= {"relationship": "friend", "closeness": "close"}
    spec = {"subject_ref": f"synthetic_{seed}", "consent_scopes": list(SCOPES), "language": "English", "contacts": people, "patterns": [], "preferences": [],
            "places": [], "facts": {}, "episodes": [{"contact_ref": p["contact_ref"], "days_ago": r.randint(1, 30), "action": "answer_call"} for p in people[1 if ood else 0:]]}
    if ood:                                                  # the first close contact was last heard from years ago
        old = next(p for p in people if p["closeness"] == "close")
        spec["episodes"] = [e for e in spec["episodes"] if e["contact_ref"] != old["contact_ref"]] + [
            {"contact_ref": old["contact_ref"], "days_ago": r.randint(500, 1300), "action": "answer_call"}]
        return r, spec, old["contact_ref"]
    return r, spec, None


def _events(r, spec, old, ood, n):
    refs = [p["contact_ref"] for p in spec["contacts"]]
    for i in range(n):
        state = r.choice(STATES)
        e = {"contact": r.choice(refs), "engagement": None if r.random() < 0.1 else state, "repeat": r.choices((1, 2, 3, 4), (.6, .15, .15, .1))[0],
             "stress": None if r.random() < 0.4 else round(r.random(), 2), "quiet_hours": True if state == "sleeping" else None}
        if ood:
            kind = HELD_OUT[i % len(HELD_OUT)]
            if kind == "failed_verification":
                e["verification"] = "failed"
            elif kind == "back_after_years":
                e |= {"contact": old, "engagement": state}
            elif kind == "known_contact_on_flagged_line":
                e["spam"] = True
            else:
                e["busy_with"] = r.choice([x for x in refs if x != e["contact"]])
        elif r.random() < 0.25:
            e |= {"contact": None, "repeat": 1, "spam": r.random() < 0.5}
        yield e, state


def export_synthetic(users=40, events=12, seed=1, now_ms=None):
    """Made-up users through the real pipeline. Returns (dataset, how many look-alikes were dropped)."""
    from prism_memory.storage.store import Store
    from .circles import circle_of
    from .persona_store import PersonaStore
    from .pipeline import Worklet2
    if users < 4 or events < 1:
        raise ValueError("at least 4 users (one per split) and 1 event are needed")
    quota = max(1, users // 10)
    splits = ["ood_test"] * quota + ["test"] * quota + ["validation"] * quota + ["train"] * (users - 3 * quota)
    base = Store(":memory:")
    engine, samples = Worklet2(PersonaStore(base)), []
    try:
        for u, split in enumerate(splits):
            ood = split == "ood_test"
            r, spec, old = _person(seed * 100_000 + u, ood)
            now = START + 60 * DAY
            subject = load_persona(engine.store, spec, now)
            traits, circles = _traits(r), {p["contact_ref"]: circle_of(p["relationship"], p["closeness"]) for p in spec["contacts"]}
            for e, state in _events(r, spec, old, ood, events):
                now += r.randint(3, 30) * 3_600_000
                other = e.pop("busy_with", None)
                if other:
                    engine.process(handoff(subject, now - 60_000, contact=other, lifecycle="answered", call_ref=f"other_{now}", trigger=False), subject)
                repeat = e.pop("repeat")
                engine.process(handoff(subject, now, repeat=repeat, repeat_window_s=50 * (repeat - 1), **e), subject)
                if other:
                    engine.process(handoff(subject, now + 60_000, contact=other, lifecycle="ended", call_ref=f"other_{now}", trigger=False), subject)
                circle = circles.get(e["contact"], 4 if e.get("spam") else 3)
                did = _habit(traits, None, circle, "insistent" if repeat >= 3 else "again" if repeat == 2 else "single", state, (e["stress"] or 0) >= 0.6)
                event_id = base.db.execute("SELECT event_id FROM w2_decisions WHERE subject_ref=? ORDER BY created_ms DESC LIMIT 1", (subject,)).fetchone()[0]
                engine.record_action(subject, event_id, did, now + 120_000)
            for d in base.db.execute("SELECT * FROM w2_decisions WHERE subject_ref=?", (subject,)).fetchall():
                provenance = {"origin": "synthetic", "source_ref": f"scenario_builder_seed_{seed}", "reviewer_ref": "rules_not_a_person",
                              "reviewed_at_unix_ms": d["created_ms"], "review_status": "approved"}
                samples.append(_sample(engine.store, d, json.loads(d["trace"])["appraisal"]["claim"], provenance, None, split))
    finally:
        base.close()
    kept, dropped = _drop_look_alikes(samples)
    return _dataset(kept, "prism_appraisal_synthetic", now_ms if now_ms is not None else now), dropped
