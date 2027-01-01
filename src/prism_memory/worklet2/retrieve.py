"""Pick the memories that may be used for one event: retrieved_memory.schema.json v1.2.

Hard filters first (consent, approval, validity, nobody else's records), then ranking. The score is
relevance only: 0.5 scope match + 0.3 context match + 0.2 recency.
"""
from __future__ import annotations
import json
import re
from datetime import datetime
from . import contracts
from .persona_store import DAY, payload
from .predict import HALF_LIFE_DAYS
from .search import engagement_of

QUOTA = {"relationship": 1, "historical_interaction_stats": 1, "communication_profile": 1, "value_preference": 6,
         "semantic_fact": 3, "spatial_memory": 1, "episode": 4, "behavior_pattern": 24}
_CALL_BELIEF = re.compile(r"^(answer|accept|take|decline|reject|defer|ignore)s?_.*calls?(_|$)")
# Beliefs written by the workbench and learning demo: call_action_<relationship> = reply_now | wait | decline | propose_time
_LEDGER_ACTION = {"reply_now": "answer_call", "wait": "defer_call", "propose_time": "defer_call", "decline": "decline_call"}
_LEDGER_RELATIONSHIP = {r: r for r in ("family", "partner", "friend", "colleague", "classmate", "manager", "teacher", "service_contact", "acquaintance")} | {
    "service": "service_contact", "delivery_person": "service_contact", "delivery": "service_contact", "coworker": "colleague", "boss": "manager"}
_VERB = {"answer": "answer_call", "accept": "answer_call", "take": "answer_call", "decline": "decline_call",
         "reject": "decline_call", "defer": "defer_call", "ignore": "ignore_call"}


def clean_ref(text):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))[:128]


def ledger_patterns(store, subject, contact, relationship, scopes, sensitivities):
    """Approved call habits from the existing evidence ledger, e.g. decline_meeting_calls = yes."""
    out = []                                          # beliefs carry no name, only an opaque counterpart
    for b in store.store.scoped("beliefs", subject, list(scopes), list(sensitivities)):
        if b["epistemic_status"] != "active" or b["approval_status"] != "approved" or b["asserted_polarity"] != 1:
            continue
        scope, about = b["context_scope"], None
        if set(scope) - {"counterpart", "activity", "relationship"}:
            continue                                  # depends on something the snapshot cannot confirm
        if b["predicate"].startswith("call_action_"):
            about = _LEDGER_RELATIONSHIP.get(b["predicate"].removeprefix("call_action_"))
            action = _LEDGER_ACTION.get(b["value"])
            if not about or not action:
                continue                              # "call_action_mom" is one person, not every family member
        else:
            m = _CALL_BELIEF.match(b["predicate"])
            if not m or b["value"] not in ("yes", True):
                continue
            action = _VERB[m.group(1)]
        about = about or _LEDGER_RELATIONSHIP.get(scope.get("relationship"), scope.get("relationship"))
        if about and about != relationship:
            continue
        who = clean_ref(scope["counterpart"]) if scope.get("counterpart") else None
        if who and who != contact:
            continue
        context = {"event_type": "incoming_call"}
        activity = scope.get("activity") or next((w for w in ("meeting", "driving", "study", "class") if w in b["predicate"]), None)
        if activity:
            context["activity"] = activity
        if who:
            context["contact_ref"] = who
        if about:
            context["relationship"] = about
        stamp = b["valid_from"]
        at = int(datetime.fromisoformat(stamp).timestamp() * 1000) if stamp else 0
        weight = max(0.0, b["alpha"] + b["beta"] - 2)          # evidence weight; 8 for one explicit statement
        out.append((weight, {"memory_id": b["id"], "record_type": "behavior_pattern", "consent_ref": "evidence_ledger_scope",
                    "review_ref": "evidence_ledger_approval",
                    "behavior_pattern": {"context": context, "action": action, "support_count": max(1, len(b["evidence_ids"])),
                                         "observed_frequency": round(b["confidence"], 4), "window_start_unix_ms": at, "window_end_unix_ms": at,
                                         "context_trigger": f"evidence ledger belief {b['predicate']}"[:512]}}))
    return out


def retrieve(store, s, scenarios, relationship, *, data_origin, now_ms, scopes=(), sensitivities=(), top_k=40):
    """Returns (retrieved_memory document, sidecar numbers the predictor needs)."""
    subject, at = s.subject_ref, s.occurred_ms
    consents = store.consents(subject, ("retrieval", "appraisal", "prediction"), at)
    style_consents = set(store.consents(subject, ("retrieval", "style_reference"), at))
    circles = {x.circle for x in scenarios}
    engagements = {x.engagement for x in scenarios}
    rel_name = relationship["relationship"] if relationship else None
    places = {s.location} if s.location else set()
    picked, sidecar = [], {}
    if consents:
        marks = ",".join("?" * len(consents))
        rows = store.rows(subject, "review_status='approved' AND valid_from_ms<=? AND (valid_until_ms IS NULL OR valid_until_ms>?) "
                          f"AND consent_ref IN ({marks}) AND (contact_ref IS NULL OR contact_ref=?) "
                          "AND (record_type!='episode' OR contact_ref=?)", (at, at, *consents, s.contact_ref, s.contact_ref))
        for r in rows:
            rec = json.loads(r["record"])
            p, kind = payload(rec), r["record_type"]
            context = p.get("context") or {}
            if kind == "communication_profile" and r["consent_ref"] not in style_consents:
                continue
            if r["contact_ref"] is None:
                want = context.get("relationship") or (p.get("relationship") if kind == "communication_profile" else None)
                if want and want != rel_name:
                    continue                                   # a habit about another kind of caller
                if kind == "spatial_memory" and p["location_category"] not in places:
                    continue
                if kind == "semantic_fact" and "." in p["fact_key"] and p["fact_key"].split(".", 1)[1] != s.contact_ref:
                    continue                                   # facts keyed "last_tone.<contact>" are about that contact
            if kind == "behavior_pattern" and r["circle"] is not None and r["circle"] not in circles:
                continue
            if r["engagement"] and kind == "behavior_pattern" and r["engagement"] not in engagements:
                continue
            scope = 1.0 if r["contact_ref"] else 0.8 if (context.get("relationship") or r["circle"] is not None) else 0.4
            activity = context.get("activity")
            fit = 0.5 if not activity else 1.0 if (engagement_of(activity) or activity) in engagements else 0.0
            recency = 0.5 ** (max(0, at - r["at_ms"]) / DAY / HALF_LIFE_DAYS)
            score = 0.5 * scope + 0.3 * fit + 0.2 * recency
            picked.append((score, kind, rec))
            if kind == "behavior_pattern" and r["n_eff"] is not None:
                level = "circle" if r["circle"] is not None else "contact_activity" if r["engagement"] else "contact"
                sidecar[rec["memory_id"]] = {"level": level, "circle": r["circle"], "engagement": r["engagement"],
                                             "n_eff": r["n_eff"] * 0.5 ** (max(0, at - r["created_ms"]) / DAY / HALF_LIFE_DAYS)}
        for weight, item in ledger_patterns(store, subject, s.contact_ref, rel_name, scopes, sensitivities) if s.family == "call" else []:
            if item["behavior_pattern"]["window_start_unix_ms"] <= at:
                picked.append((0.6, "behavior_pattern", item))
                sidecar[item["memory_id"]] = {"level": "relationship", "weight": weight}
    picked.sort(key=lambda x: (-x[0], x[2]["memory_id"]))
    items, seen = [], {}
    for score, kind, rec in picked:
        if seen.get(kind, 0) >= QUOTA[kind] or len(items) >= top_k:
            continue
        seen[kind] = seen.get(kind, 0) + 1
        items.append({"memory_id": rec["memory_id"], "record_type": kind, "consent_ref": rec["consent_ref"],
                      "review_ref": rec.get("review_ref") or rec["review"]["review_ref"], "relevance_score": round(min(1.0, score), 4),
                      "rank": len(items) + 1, kind: payload(rec)})
    status = "retrieved" if items else "empty" if consents else "unavailable"
    doc = {"schema_version": "1.2.0", "context_ref": s.ref(data_origin), "retrieval_id": f"ret_{s.event_id}"[:128],
           "retrieved_at_unix_ms": now_ms, "persona_as_of_unix_ms": store.subject(subject)["as_of_ms"],
           "purposes": ["appraisal", "prediction"] + (["style_reference"] if style_consents else []), "top_k": top_k,
           "method": "consent and validity filter, then scope + context + recency ranking", "status": status, "items": items,
           "conflicts": _conflicts(items), "reason": None if items else
           "no approved memory applies to this event" if consents else "no active consent covers retrieval, appraisal and prediction"}
    return contracts.check("retrieved_memory", doc), sidecar


def _conflicts(items):
    """Two stated preferences, or a stated preference and a strong habit, that point to different actions."""
    stated = [(i["memory_id"], i["value_preference"]) for i in items if i["record_type"] == "value_preference" and i["value_preference"].get("preferred_action")]
    habits = [(i["memory_id"], i["behavior_pattern"]) for i in items if i["record_type"] == "behavior_pattern"
              and i["behavior_pattern"]["support_count"] >= 5 and i["behavior_pattern"].get("observed_frequency", 0) >= 0.7]
    out = []
    for n, (a, pa) in enumerate(stated):
        for b, pb in stated[n + 1:]:
            if pa.get("context", {}) == pb.get("context", {}) and pa["preferred_action"] != pb["preferred_action"]:
                out.append({"memory_ids": [a, b], "status": "unresolved"})
        for b, pb in habits:
            shared = {k for k in pa.get("context", {}) if k in pb["context"]}
            if shared and all(pa["context"][k] == pb["context"][k] for k in shared) and pa["preferred_action"] != pb["action"]:
                out.append({"memory_ids": [a, b], "status": "review_required"})
    return out[:10]
