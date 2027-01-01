"""The learning loop: what the user actually did -> feedback v1.1 -> episode -> updated habits.

Learning changes predictions only. It never changes permissions, policies or stated preferences.
"""
from __future__ import annotations
import json
from . import contracts
from .contracts import CALL_ACTIONS, MESSAGE_ACTIONS, NOTIFICATION_ACTIONS, ContractError
from .persona_store import LEARNED, MAX_EPISODES_PER_CONTACT, dumps, short_hash
from .predict import decayed_counts
from .policy import UNUSUAL_HOLD_MS, against_strong_habit, STRONG_HABIT_MIN_CASES, STRONG_HABIT_MIN_SHARE

RESPONSE_WINDOW_MS = 30 * 60_000
RETRY_WINDOW_MS = 5 * 60_000
MIN_STATUS_CONFIDENCE = 0.9
HISTORY_LIMIT = 400                      # newest episodes considered per level
ALL_ACTIONS = CALL_ACTIONS + MESSAGE_ACTIONS + NOTIFICATION_ACTIONS + ("propose_time", "other")
CONTACTED_BACK = ("called_back", "messaged_caller")


# ------------------------------------------------------------------ outcome of a call
def settled_action(call, now_ms):
    """User action for a finished call, or None while it is still open or cannot be told.

    Declined or missed followed by a call or message back is a deferral. Without one, the 30-minute window
    has to close first, and an uncertain declined/missed status is not learned from.
    """
    life, response = call["lifecycle"], call["response"]
    sure = call["confidence"] is None or call["confidence"] >= MIN_STATUS_CONFIDENCE
    if life == "answered":
        return "answer_call" if sure else None
    if life not in ("declined", "missed"):
        return None
    if response in CONTACTED_BACK:
        return "defer_call"
    if now_ms - call["updated_ms"] < RESPONSE_WINDOW_MS or not sure:
        return None
    return "decline_call" if life == "declined" else "ignore_call"


SHORT_CALL_MS = 60_000
LONG_CALL_MS = 120_000
FAST_CALLBACK_MS = 5 * 60_000


def _col(call, name):
    try:
        return call[name]
    except (KeyError, IndexError):
        return None


def outcome_labels(store, subject, call, now_ms):
    """Observed detail beyond the four action labels: duration is a hint, callback speed a priority hint."""
    labels, start = [], call["started_ms"]
    if call["lifecycle"] == "answered":
        duration = _col(call, "duration_ms")
        if isinstance(duration, int) and duration >= 0:
            detail = "answered_short" if duration < SHORT_CALL_MS else "answered_long" if duration >= LONG_CALL_MS else None
            if detail:
                labels.append({"what": detail, "occurred": True, "window_closed_at_unix_ms": now_ms})
        return labels
    if call["lifecycle"] not in ("declined", "missed"):
        return []
    if now_ms >= start + RETRY_WINDOW_MS and call["contact_ref"]:
        with store.lock:
            again = store.db.execute("SELECT 1 FROM w2_calls WHERE subject_ref=? AND contact_ref=? AND direction='incoming' AND started_ms>? "
                                     "AND started_ms<=?", (subject, call["contact_ref"], start, start + RETRY_WINDOW_MS)).fetchone()
        labels.append({"what": "sender_retries_within_5min", "occurred": bool(again), "window_closed_at_unix_ms": start + RETRY_WINDOW_MS})
    if call["response"] in CONTACTED_BACK or now_ms >= call["updated_ms"] + RESPONSE_WINDOW_MS:
        labels.append({"what": "user_contacts_back_within_30min", "occurred": call["response"] in CONTACTED_BACK,
                       "window_closed_at_unix_ms": min(now_ms, call["updated_ms"] + RESPONSE_WINDOW_MS)})
        response_ms = _col(call, "time_to_response_ms")
        if call["response"] in CONTACTED_BACK and isinstance(response_ms, int) and response_ms >= 0:
            labels.append({"what": "called_back_fast" if response_ms <= FAST_CALLBACK_MS else "called_back_slow",
                           "occurred": True, "window_closed_at_unix_ms": now_ms})
    return labels


def make_feedback(store, decision, *, action, at_ms, now_ms, observation, source="observed", labels=(), reviewer=None, action_id=None):
    """Build a feedback document. `reviewer` None leaves it pending until the user approves it."""
    trace = json.loads(decision["trace"])
    subject = decision["subject_ref"]
    consent = next(iter(store.consents(subject, ("learning",), now_ms)), None)
    fid = f"fb_{short_hash(subject, decision['event_id'], action, source, action_id)}"
    ok = bool(reviewer and consent and (action or labels))
    return {"schema_version": "1.1.0", "context_ref": trace["prediction"]["context_ref"], "feedback_id": fid,
            "prediction_id": decision["prediction_id"], "claim_id": decision["claim_id"], "in_reply_to_action_id": action_id,
            "observed_at_unix_ms": at_ms, "received_at_unix_ms": now_ms, "actor": "user" if action else "sender",
            "observation": observation, "actual_user_action": action, "outcome_labels": list(labels), "source": source,
            "source_ref": decision["event_id"],
            "review": {"status": "approved", "review_ref": f"rev_{fid}", "reviewer_ref": reviewer, "reviewed_at_unix_ms": now_ms} if ok
            else {"status": "pending", "review_ref": None, "reviewer_ref": None, "reviewed_at_unix_ms": None},
            "consent_ref": consent, "learning_status": "eligible" if ok else "pending", "supersedes_feedback_id": None}


# ------------------------------------------------------------------ applying feedback
def _context_key(decision):
    """Same context for the strong-habit guard: person + activity when known, else circle + activity."""
    scenario = json.loads(decision["scenario"])
    key = {"contact_ref": decision["contact_ref"]} if decision["contact_ref"] else {"circle": scenario["circle"]}
    if scenario.get("engagement") not in (None, "unknown"):
        key["engagement"] = scenario["engagement"]
    return key


def _context_history(store, subject, decision, consents):
    rows = _episodes(store, subject, _context_key(decision), consents)
    return [json.loads(r["record"])["episode"]["actual_user_action"] for r in rows]


def _held_rows(store, subject, decision, action, now_ms):
    key = _context_key(decision)
    sql = "SELECT * FROM w2_held WHERE subject_ref=? AND action=? AND expires_ms>?"
    args = [subject, action, now_ms]
    if "contact_ref" in key:
        sql += " AND contact_ref=?"
        args.append(key["contact_ref"])
    else:
        sql += " AND circle=?"
        args.append(key["circle"])
    if "engagement" in key:
        sql += " AND engagement=?"
        args.append(key["engagement"])
    else:
        sql += " AND engagement IS NULL"
    return store.db.execute(sql + " ORDER BY at_ms", args).fetchall()


def _mark_unusual(store, subject, decision, action, at_ms):
    """Remember that an action was flagged unusual, so the joined flow can ask after repeats only."""
    ref = decision["contact_ref"]
    if ref:
        with store.db:
            store.db.execute("INSERT INTO w2_unusual VALUES(?,?,?,?)", (subject, ref, action, int(at_ms)))


def _hold_action(store, subject, decision, doc, now_ms):
    """Store an unusual first occurrence as short-term. It enters the habit only if it repeats."""
    key = _context_key(decision)
    with store.db:
        store.db.execute("DELETE FROM w2_held WHERE subject_ref=? AND expires_ms<=?", (subject, now_ms))
        store.db.execute("INSERT OR REPLACE INTO w2_held VALUES(?,?,?,?,?,?,?,?,?,?)", (
            subject, doc["feedback_id"], decision["event_id"], decision["contact_ref"], key.get("circle"),
            key.get("engagement"), doc["actual_user_action"], doc["observed_at_unix_ms"], now_ms + UNUSUAL_HOLD_MS, dumps(doc)))
    _mark_unusual(store, subject, decision, doc["actual_user_action"], now_ms)
    return {"feedback_id": doc["feedback_id"], "learned": False, "held": True, "held_days": UNUSUAL_HOLD_MS // 86_400_000,
            "reason": "held short-term: unusual against a strong habit; counted only if it repeats within 14 days"}


def promote_held(store, subject, contact_ref, action, now_ms, *, engagement=None):
    """The user said the repeated change is real: count the held occurrences now."""
    with store.lock:
        sql = "SELECT * FROM w2_held WHERE subject_ref=? AND contact_ref=? AND action=? AND expires_ms>?"
        args = [subject, contact_ref, action, now_ms]
        if engagement:
            sql += " AND engagement=?"
            args.append(engagement)
        rows = store.db.execute(sql, args).fetchall()
        affected = []
        for held in rows:
            decision = store.db.execute("SELECT * FROM w2_decisions WHERE subject_ref=? AND event_id=?",
                                        (subject, held["event_id"])).fetchone()
            if not decision:
                continue
            doc = json.loads(held["document"])
            episode = _add_episode(store, subject, decision, doc, now_ms)
            affected.append(episode)
            with store.db:
                store.db.execute("DELETE FROM w2_held WHERE subject_ref=? AND feedback_id=?", (subject, held["feedback_id"]))
                store.db.execute("UPDATE w2_feedback SET episode_id=? WHERE subject_ref=? AND feedback_id=?",
                                 (episode["memory_id"], subject, held["feedback_id"]))
        for key in {(e["contact_ref"], e["circle"], e["engagement"]) for e in affected}:
            consolidate(store, subject, *key, now_ms)
        return {"promoted": len(affected), "episode_ids": [e["memory_id"] for e in affected]}


def reject_unusual(store, subject, contact_ref, action, since_ms, now_ms, *, engagement=None):
    """The user said the repeated unusual action is temporary: keep the old habit.

    Episodes and held rows created by this unusual action in the ask window (and same
    activity, when known) are removed from the habit; the feedback rows stay as excluded
    audit records.
    """
    with store.lock:
        rows = store.db.execute(
            "SELECT f.feedback_id, f.event_id, f.episode_id, f.document, d.scenario FROM w2_feedback f "
            "JOIN w2_decisions d ON d.subject_ref=f.subject_ref AND d.event_id=f.event_id "
            "WHERE f.subject_ref=? AND d.contact_ref=? AND f.status='eligible'",
            (subject, contact_ref)).fetchall()
        removed = 0
        for row in rows:
            doc = json.loads(row["document"])
            if doc.get("actual_user_action") != action:
                continue
            if engagement and json.loads(row["scenario"]).get("engagement") != engagement:
                continue
            at = doc.get("observed_at_unix_ms") or 0
            if at < since_ms:
                continue
            with store.db:
                if row["episode_id"]:
                    store.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND memory_id=?", (subject, row["episode_id"]))
                store.db.execute("DELETE FROM w2_held WHERE subject_ref=? AND feedback_id=?", (subject, row["feedback_id"]))
                store.db.execute("UPDATE w2_feedback SET status='excluded', episode_id=NULL WHERE subject_ref=? AND feedback_id=?",
                                 (subject, row["feedback_id"]))
            removed += 1
        if removed:
            rebuild_all(store, subject, now_ms)
        return {"excluded": removed}


def apply_feedback(store, subject, doc, now_ms):
    """Store feedback and, when it is approved and consented, learn from it. Safe to repeat."""
    contracts.check("feedback", doc)
    if doc["context_ref"]["subject_ref"] != subject:
        raise ContractError("feedback belongs to another subject")
    with store.lock:
        d = store.db.execute("SELECT * FROM w2_decisions WHERE subject_ref=? AND event_id=?", (subject, doc["context_ref"]["event_id"])).fetchone()
        if not d or d["prediction_id"] != doc["prediction_id"] or d["claim_id"] != doc["claim_id"]:
            raise ContractError("feedback does not match a prediction we made")
        old = store.db.execute("SELECT * FROM w2_feedback WHERE subject_ref=? AND feedback_id=?", (subject, doc["feedback_id"])).fetchone()
        if old and old["status"] == doc["learning_status"]:
            return {"feedback_id": doc["feedback_id"], "learned": False, "reason": "already recorded"}
        if old and old["status"] == "revoked":
            raise ContractError("this feedback was revoked")
        affected = []
        # One event has one outcome: a newer eligible record replaces whatever was learned from it before.
        previous = [doc["supersedes_feedback_id"]] if doc["supersedes_feedback_id"] else []
        if doc["learning_status"] == "eligible" and doc["actual_user_action"]:
            previous += [r["feedback_id"] for r in store.db.execute(
                "SELECT feedback_id FROM w2_feedback WHERE subject_ref=? AND event_id=? AND episode_id IS NOT NULL", (subject, d["event_id"]))]
            previous += [r["feedback_id"] for r in store.db.execute(
                "SELECT feedback_id FROM w2_held WHERE subject_ref=? AND event_id=?", (subject, d["event_id"]))]
        if doc["learning_status"] == "revoked":
            previous.append(doc["feedback_id"])
        for fid in set(previous):
            affected += _unlearn(store, subject, fid)
        episode = None
        held_result = None
        promoted = 0
        if doc["learning_status"] == "eligible":
            if doc["consent_ref"] not in store.consents(subject, ("learning",), now_ms):
                raise PermissionError("learning consent is not active")
            if doc["actual_user_action"]:
                # Explicit user correction counts immediately. Observed / ordinary actions go through the guard.
                correction = doc.get("observation") == "user correction"
                history = _context_history(store, subject, d, store.consents(subject, ("learning",), now_ms))
                unusual, habit = against_strong_habit(history, doc["actual_user_action"])
                if unusual and not correction:
                    matches = [r for r in _held_rows(store, subject, d, doc["actual_user_action"], now_ms)
                               if r["event_id"] != d["event_id"]]
                    if matches:
                        _mark_unusual(store, subject, d, doc["actual_user_action"], now_ms)
                        prior = matches[0]
                        prior_doc = json.loads(prior["document"])
                        prior_decision = store.db.execute("SELECT * FROM w2_decisions WHERE subject_ref=? AND event_id=?",
                                                          (subject, prior["event_id"])).fetchone()
                        if prior_decision:
                            affected.append(_add_episode(store, subject, prior_decision, prior_doc, now_ms))
                            promoted += 1
                        prior_episode = affected[-1]
                        with store.db:
                            store.db.execute("DELETE FROM w2_held WHERE subject_ref=? AND feedback_id=?", (subject, prior["feedback_id"]))
                            store.db.execute("UPDATE w2_feedback SET episode_id=? WHERE subject_ref=? AND feedback_id=?",
                                             (prior_episode["memory_id"], subject, prior["feedback_id"]))
                        episode = _add_episode(store, subject, d, doc, now_ms)
                        affected.append(episode)
                    else:
                        held_result = _hold_action(store, subject, d, doc, now_ms)
                else:
                    if correction and unusual:
                        _mark_unusual(store, subject, d, doc["actual_user_action"], now_ms)
                    episode = _add_episode(store, subject, d, doc, now_ms)
                    affected.append(episode)
            scenario = json.loads(d["scenario"])
            with store.db:
                for label in doc["outcome_labels"]:
                    store.db.execute("INSERT OR REPLACE INTO w2_outcomes VALUES(?,?,?,?,?,?,?)", (
                        subject, label["what"], scenario["circle"], int(label["occurred"]), doc["observed_at_unix_ms"], d["event_id"], d["contact_ref"]))
        with store.db:
            store.db.execute("INSERT OR REPLACE INTO w2_feedback VALUES(?,?,?,?,?,?)", (
                subject, doc["feedback_id"], d["event_id"], doc["learning_status"], episode and episode["memory_id"], dumps(doc)))
        for key in {(e["contact_ref"], e["circle"], e["engagement"]) for e in affected}:
            consolidate(store, subject, *key, now_ms)
    if held_result:
        return held_result
    learned = episode is not None
    return {"feedback_id": doc["feedback_id"], "learned": learned, "episode_id": episode and episode["memory_id"],
            **({"promoted_from_hold": promoted + 1} if promoted else {}),
            "reason": None if learned else "waiting for review" if doc["learning_status"] == "pending" else "no user action to learn"}


def _unlearn(store, subject, feedback_id):
    row = store.db.execute("SELECT * FROM w2_feedback WHERE subject_ref=? AND feedback_id=?", (subject, feedback_id)).fetchone()
    if not row:
        return []
    gone = store.rows(subject, "memory_id=?", (row["episode_id"],)) if row["episode_id"] else []
    with store.db:
        if row["episode_id"]:
            store.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND memory_id=?", (subject, row["episode_id"]))
        store.db.execute("DELETE FROM w2_outcomes WHERE subject_ref=? AND event_id=?", (subject, row["event_id"]))
        store.db.execute("DELETE FROM w2_held WHERE subject_ref=? AND feedback_id=?", (subject, feedback_id))
        store.db.execute("UPDATE w2_feedback SET status='revoked', episode_id=NULL WHERE subject_ref=? AND feedback_id=?", (subject, feedback_id))
    return [dict(g) for g in gone]


def review(reviewer, at_ms, ref):
    return {"status": "approved", "reviewed_at_unix_ms": at_ms, "reviewer_ref": reviewer, "review_ref": ref}


def _add_episode(store, subject, decision, doc, now_ms):
    s = json.loads(decision["scenario"])
    memory_id = f"ep_{short_hash(subject, decision['event_id'])}"
    context = {"event_type": s["event_type"], "activity": s["engagement"], "relationship": s["relationship"] or "unknown",
               "channel": s["channel"]}
    if decision["contact_ref"]:
        context["contact_ref"] = decision["contact_ref"]
    record = {"memory_id": memory_id, "record_type": "episode", "created_at_unix_ms": now_ms, "valid_from_unix_ms": s["occurred_ms"],
              "consent_ref": doc["consent_ref"],
              "review": review(doc["review"]["reviewer_ref"], doc["review"]["reviewed_at_unix_ms"], doc["review"]["review_ref"]),
              "provenance": {"origin": "user_declared" if doc["source"] == "user_confirmed" else "synthetic" if doc["source"] == "synthetic" else "observed",
                             "source_ref": doc["feedback_id"], "recorded_at_unix_ms": now_ms,
                             "evidence_refs": [{"outcome_id": doc["feedback_id"], "observed_at_unix_ms": doc["observed_at_unix_ms"]}]},
              "episode": {"episode_ref": memory_id, "event_ref": decision["event_id"], "occurred_at_unix_ms": s["occurred_ms"],
                          "context": context, "actual_user_action": doc["actual_user_action"], "outcome_ref": doc["feedback_id"]}}
    store.put_record(subject, record, circle=s["circle"], engagement=s["engagement"], persistence=s["persistence"], strain=s["strain"])
    return {"memory_id": memory_id, "contact_ref": decision["contact_ref"], "circle": s["circle"], "engagement": s["engagement"]}


# ------------------------------------------------------------------ episodes -> habits
def _levels(contact, circle, engagement):
    if circle is not None and engagement not in (None, "unknown"):
        yield "circle", {"circle": circle, "engagement": engagement}
    if contact:
        yield "contact", {"contact_ref": contact}
        if engagement not in (None, "unknown"):
            yield "contact_activity", {"contact_ref": contact, "engagement": engagement}


def consolidate(store, subject, contact, circle, engagement, now_ms):
    """Rebuild the habit records touched by one episode, plus the contact's interaction statistics."""
    consents = store.consents(subject, ("learning",), now_ms)
    with store.lock, store.db:
        for level, key in _levels(contact, circle, engagement):
            _rebuild(store, subject, level, key, consents, now_ms)
        if contact:
            _statistics(store, subject, contact, consents, now_ms)
            extra = store.rows(subject, "record_type='episode' AND contact_ref=?", (contact,))[MAX_EPISODES_PER_CONTACT:]
            for r in extra:
                store.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND memory_id=?", (subject, r["memory_id"]))
        store.db.execute("UPDATE w2_subjects SET as_of_ms=max(as_of_ms, ?) WHERE subject_ref=?", (now_ms, subject))


def rebuild_all(store, subject, now_ms):
    """Used after erasure, consent changes and imports."""
    with store.lock:
        with store.db:
            store.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND source_ref LIKE ?", (subject, LEARNED + "%"))
        rows = store.db.execute("SELECT DISTINCT contact_ref, circle, engagement FROM w2_records WHERE subject_ref=? AND record_type='episode'",
                                (subject,)).fetchall()
        for r in rows:
            consolidate(store, subject, r["contact_ref"], r["circle"], r["engagement"], now_ms)


def _episodes(store, subject, key, consents):
    if not consents:
        return []
    where = " AND ".join(f"{k}=?" for k in key) + f" AND consent_ref IN ({','.join('?' * len(consents))})"
    rows = store.rows(subject, "record_type='episode' AND review_status='approved' AND " + where, (*key.values(), *consents), limit=HISTORY_LIMIT)
    return rows[::-1]


def _rebuild(store, subject, level, key, consents, now_ms):
    tag = f"{LEARNED}_{level}_{short_hash(*key.items())}"
    old = [r["memory_id"] for r in store.rows(subject, "source_ref=?", (tag,))]
    store.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND source_ref=?", (subject, tag))
    rows = _episodes(store, subject, key, consents)
    if not rows:
        return
    history = [(r["at_ms"], json.loads(r["record"])["episode"]["actual_user_action"]) for r in rows]
    counts, start = decayed_counts(history, now_ms)
    kept, total = history[start:], sum(counts.values())
    relationship = rows[-1]["relationship"] or "unknown"
    context = {"event_type": "incoming_call" if history[-1][1] in CALL_ACTIONS else "incoming_message"}
    if "engagement" in key:
        context["activity"] = key["engagement"]
    if "contact_ref" in key:
        context.update(contact_ref=key["contact_ref"], relationship=relationship)
    trigger = "; ".join(f"{k}={v}" for k, v in key.items()) + ("; habit changed, older cases dropped" if start else "")
    for action, weight in sorted(counts.items()):
        n = sum(a == action for _, a in kept)
        record = {"memory_id": f"pat_{short_hash(subject, tag, action, n, kept[-1][0], len(kept))}", "record_type": "behavior_pattern",
                  "created_at_unix_ms": now_ms, "valid_from_unix_ms": kept[0][0], "consent_ref": rows[-1]["consent_ref"],
                  "review": review("memory_consolidation", now_ms, f"rev_{tag}"[:128]),
                  "provenance": {"origin": "inferred", "source_ref": tag, "recorded_at_unix_ms": now_ms,
                                 "evidence_refs": [{"source_record_ref": r["memory_id"], "observed_at_unix_ms": r["at_ms"]} for r in rows[start:][-10:]]},
                  "behavior_pattern": {"context": context, "action": action, "support_count": n, "observed_frequency": round(weight / total, 4),
                                       "window_start_unix_ms": kept[0][0], "window_end_unix_ms": kept[-1][0],
                                       "habit_id": tag[:128], "context_trigger": trigger}}
        if old:
            record["supersedes_memory_ids"] = [m for m in old if m != record["memory_id"]]
        store.put_record(subject, record, circle=key.get("circle"), engagement=key.get("engagement"), n_eff=weight, at_ms=now_ms)


def _statistics(store, subject, contact, consents, now_ms):
    tag = f"{LEARNED}_stats_{short_hash(contact)}"
    store.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND source_ref=?", (subject, tag))
    rows = _episodes(store, subject, {"contact_ref": contact}, consents)
    if not rows:
        return
    actions = [json.loads(r["record"])["episode"]["actual_user_action"] for r in rows]
    last10 = actions[-10:]
    dismissed = sum(a in ("decline_call", "ignore_call", "ignore_message", "dismiss_notification") for a in last10)
    record = {"memory_id": f"stat_{short_hash(subject, contact, len(rows), rows[-1]['at_ms'])}", "record_type": "historical_interaction_stats",
              "created_at_unix_ms": now_ms, "valid_from_unix_ms": rows[0]["at_ms"], "consent_ref": rows[-1]["consent_ref"],
              "review": review("memory_consolidation", now_ms, f"rev_{tag}"),
              "provenance": {"origin": "inferred", "source_ref": tag, "recorded_at_unix_ms": now_ms,
                             "evidence_refs": [{"source_record_ref": rows[-1]["memory_id"], "observed_at_unix_ms": rows[-1]["at_ms"]}]},
              "historical_interaction_stats": {"scope": "contact", "contact_ref": contact, "window_start_unix_ms": rows[0]["at_ms"],
                                               "window_end_unix_ms": rows[-1]["at_ms"], "total_interactions": len(rows), "coverage": "partial",
                                               "dismiss_sample_count": len(last10), "dismissed_count": dismissed,
                                               "recent_dismiss_rate": dismissed / len(last10), "last_interaction_outcome": actions[-1],
                                               "last_interaction_at_unix_ms": rows[-1]["at_ms"]}}
    store.put_record(subject, record, at_ms=rows[-1]["at_ms"])


def call_history(store, subject, at_ms, limit=150):
    """The user's consented call episodes before `at_ms`, oldest first, as the sequence model reads them."""
    consents = store.consents(subject, ("retrieval", "prediction"), at_ms)
    if not consents:
        return []
    rows = store.rows(subject, f"record_type='episode' AND review_status='approved' AND at_ms<? AND consent_ref IN ({','.join('?' * len(consents))})",
                      (at_ms, *consents), limit=limit)
    out = []
    for r in rows[::-1]:
        action = json.loads(r["record"])["episode"]["actual_user_action"]
        if action in CALL_ACTIONS:
            out.append((r["contact_ref"], (r["circle"] or 3, r["persistence"] or "single", r["engagement"] or "unknown", r["strain"] or "unknown"), action))
    return out


def outcome_rates(store, subject, circle):
    with store.lock:
        return {r["what"]: (r["yes"], r["n"]) for r in store.db.execute(
            "SELECT what, sum(occurred) yes, count(*) n FROM w2_outcomes WHERE subject_ref=? AND circle=? GROUP BY what", (subject, circle))}
