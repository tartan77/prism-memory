"""Load persona files (data/worklet2/personas/*.json, the format from prism-w2) into persona memory."""
from __future__ import annotations
import json
from pathlib import Path
from .circles import circle_of
from .learn import rebuild_all
from .persona_store import DAY

PERSONA_DIR = Path(__file__).resolve().parents[3] / "data" / "worklet2" / "personas"
SCOPES = ("retrieval", "appraisal", "prediction", "learning", "training", "style_reference")


def record(memory_id, kind, body, *, consent, at_ms, origin="user_declared", source="profile_setup", valid_from=None):
    return {"memory_id": memory_id, "record_type": kind, "created_at_unix_ms": at_ms, "valid_from_unix_ms": valid_from if valid_from is not None else at_ms,
            "consent_ref": consent, "review": {"status": "approved", "reviewed_at_unix_ms": at_ms, "reviewer_ref": "user", "review_ref": f"rev_{memory_id}"[:128]},
            "provenance": {"origin": origin, "source_ref": source, "recorded_at_unix_ms": at_ms,
                           "evidence_refs": [{"source_record_ref": source, "observed_at_unix_ms": at_ms}]}, kind: body}


def load_persona(store, spec, now_ms, *, data_origin="synthetic", auto_learn=True):
    """`now_ms` is the day the memory is as of; history in the file is placed before it."""
    sub = spec["subject_ref"]
    start = now_ms - 40 * DAY
    consent = store.create_subject(sub, now_ms=start, data_origin=data_origin, scopes=spec["consent_scopes"], auto_learn=auto_learn)
    origin = "synthetic" if data_origin == "synthetic" else "user_declared"
    count = {}

    def add(kind, body, **kw):
        count[kind] = count.get(kind, 0) + 1
        store.put_record(sub, record(f"mem_{sub}_{kind}_{count[kind]}", kind, body, consent=consent, at_ms=start, origin=origin, source="persona_file"), **kw)

    people = {c["contact_ref"]: c for c in spec["contacts"]}
    for ref, c in people.items():
        add("relationship", {"contact_ref": ref, "relationship": c["relationship"], "relationship_source": "user_declared", "closeness": c["closeness"],
                             "preferred_channels": c["preferred_channels"], **({"communication_boundaries": c["communication_boundaries"]}
                                                                               if c.get("communication_boundaries") else {})})
        add("communication_profile", {"style_profile_ref": f"style_{sub}_{ref}", "contact_ref": ref, "relationship": c["relationship"], "tone": c["tone"],
                                      "preferred_length": "short", "language": spec["language"]})
        if c.get("name"):
            store.set_name(sub, ref, c["name"], c.get("address_as"))
        for text in c.get("past_replies", []):
            store.add_reply(sub, text["text"], contact=ref, engagement=text.get("engagement"), at_ms=start)
    for p in spec["patterns"]:
        context = {"event_type": "incoming_call", "relationship": p["relationship"], "channel": "phone_call"}
        if p.get("availability"):
            context["availability"] = p["availability"]
        add("behavior_pattern", {"context": context, "action": p["action"], "support_count": p["support_count"], "observed_frequency": p["frequency"],
                                 "window_start_unix_ms": start - 28 * DAY, "window_end_unix_ms": start})
    for p in spec["preferences"]:
        add("value_preference", {"preference_key": p["key"], "description": p["description"], "priority": p["priority"],
                                 **({"preferred_interruption_threshold": p["threshold"]} if "threshold" in p else {}),
                                 **({k: p[k] for k in ("preferred_action", "context") if k in p})})
    for p in spec["places"]:
        add("spatial_memory", {"place_ref": f"place_{sub}_{p['category']}", "location_category": p["category"], "routine_description": p["routine"]})
    for k, v in spec["facts"].items():
        add("semantic_fact", {"fact_key": k, "fact_value": v})
    for n, e in enumerate(spec["episodes"], 1):
        c, at = people[e["contact_ref"]], now_ms - e["days_ago"] * DAY
        engagement = e.get("engagement") or ("meeting" if "meeting" in e.get("rationale", "") else "unknown")
        body = {"episode_ref": f"ep_{sub}_{n}", "event_ref": f"seedevt_{sub}_{n}", "occurred_at_unix_ms": at, "actual_user_action": e["action"], "outcome_ref": f"seedout_{sub}_{n}",
                "context": {"event_type": "incoming_call", "contact_ref": e["contact_ref"], "relationship": c["relationship"], "channel": "phone_call", "activity": engagement}}
        if e.get("rationale"):
            body.update(decision_rationale=e["rationale"], rationale_source="user_declared")
        store.put_record(sub, record(f"mem_{sub}_episode_{n}", "episode", body, consent=consent, at_ms=at, origin=origin, source="persona_file"),
                         circle=circle_of(c["relationship"], c["closeness"]), engagement=engagement, persistence="single")
    # "history" is shorthand: [contact, activity, action, how many times], spread over the last five weeks.
    n = 0
    total = sum(h[3] for h in spec.get("history", []))
    for ref, engagement, action, times in spec.get("history", []):
        for _ in range(times):
            n += 1
            c = people.get(ref)
            at = now_ms - 35 * DAY + (n * 7919 % total) * 35 * DAY // max(1, total)
            context = {"event_type": "incoming_call", "activity": engagement, "channel": "phone_call", "relationship": c["relationship"] if c else "unknown"}
            if c:
                context["contact_ref"] = ref
            circle = circle_of(c["relationship"], c["closeness"]) if c else 4 if ref == "spam" else 3
            store.put_record(sub, record(f"mem_{sub}_history_{n}", "episode", {
                "episode_ref": f"hist_{sub}_{n}", "event_ref": f"histevt_{sub}_{n}", "occurred_at_unix_ms": at, "actual_user_action": action,
                "outcome_ref": f"histout_{sub}_{n}", "context": context}, consent=consent, at_ms=at, origin=origin, source="persona_file"),
                circle=circle, engagement=engagement, persistence="single", strain="unknown")
    rebuild_all(store, sub, now_ms)
    return sub


def load_all(store, now_ms, directory=PERSONA_DIR):
    return [load_persona(store, json.loads(p.read_text(encoding="utf-8")), now_ms) for p in sorted(Path(directory).glob("u_*.json"))]
