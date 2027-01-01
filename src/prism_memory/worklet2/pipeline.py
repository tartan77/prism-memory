"""One handoff in, one claim out; outcomes come back later and update memory."""
from __future__ import annotations
import json
from . import contracts, learn, respond
from .appraise import appraise
from .claim import build_claim
from .contracts import ContractError
from .intake import normalise, situation
from .ledger_block import build_contact_memory_context
from .persona_store import dumps, short_hash
from .predict import actions_for, predict
from .retrieve import clean_ref, retrieve
from .search import REPEAT_WINDOW_MS, rank_scenarios

RESPONSES = ("called_back", "messaged_caller", "opened_dialer", "opened_messaging_app", "no_action")


class Worklet2:
    def __init__(self, store, model=None, scopes=("general",), sensitivities=("general",)):
        self.store, self.model, self.scopes, self.sensitivities = store, model, scopes, sensitivities

    # ---------------------------------------------------------------- entry point
    def process(self, handoff, subject):
        doc = normalise(handoff, subject)
        now = doc["created_at_unix_ms"]
        with self.store.lock:
            info = self.store.subject(subject)
            if not info:
                raise PermissionError("no consent is recorded for this subject")
            if not self.store.consents(subject, ("retrieval",), now):
                raise PermissionError("consent is not active")
            learned = []
            # Status updates may arrive out of order inside one handoff.
            calls = sorted((o for o in doc["observations"] if "call_event" in o), key=lambda o: o["call_event"]["event_at_unix_ms"])
            for o in calls:
                c = o["call_event"]
                self._note(subject, c["call_ref"], c, o.get("confidence"), doc.get("trigger_event"), o["observation_id"])
                learned += self.settle(subject, max(now, c["event_at_unix_ms"]) if c["lifecycle"] == "answered" else c["event_at_unix_ms"])
            for out in doc.get("outcomes", []):
                self._outcome(subject, out)
            learned += self.settle(subject, now)
            candidates = self._import_candidates(subject, doc, now)
            s = situation(doc)
            decision = self.decide(s, info["data_origin"], now, doc) if s else None
            return {"handoff_id": doc["handoff_id"], "decision": decision, "learned": learned, "candidates_for_review": candidates}

    def _safe_contact(self, subject, contact):
        return None if contact and self.store.is_erased(subject, contact) else contact

    def _note(self, subject, call_ref, call, confidence, trigger, observation_id):
        event = trigger["event_id"] if trigger and trigger.get("observation_id") == observation_id else None
        contact = self._safe_contact(subject, (call.get("sender") or {}).get("contact_ref"))
        self.store.note_call(subject, call_ref, event_id=event, contact=contact, direction=call["direction"],
                             lifecycle=call["lifecycle"], at_ms=call["event_at_unix_ms"], confidence=confidence,
                             started_ms=call.get("started_at_unix_ms"), duration_ms=call.get("duration_ms"),
                             answered_ms=call.get("answered_at_unix_ms"), ended_ms=call.get("ended_at_unix_ms"),
                             earlier_calls_24h=call.get("earlier_calls_24h"), earlier_missed_24h=call.get("earlier_missed_24h"),
                             time_to_response_ms=call.get("time_to_response_ms"), detection_source=call.get("detection_source"))

    def _outcome(self, subject, out):
        """OutcomeObservation: a call response, or a reviewed/observed user action for an earlier event."""
        db = self.store.db
        action = out.get("actual_user_action")
        if out["observation"] in RESPONSES:
            with db:
                db.execute("UPDATE w2_calls SET response=?, time_to_response_ms=COALESCE(?, time_to_response_ms), "
                           "duration_ms=COALESCE(?, duration_ms), earlier_calls_24h=COALESCE(?, earlier_calls_24h), "
                           "earlier_missed_24h=COALESCE(?, earlier_missed_24h) WHERE subject_ref=? AND event_id=? "
                           "AND (response IS NULL OR response NOT IN ('called_back','messaged_caller'))",
                           (out["observation"], out.get("time_to_response_ms"), out.get("duration_ms"),
                            out.get("earlier_calls_24h"), out.get("earlier_missed_24h"), subject, out["event_id"]))
        decision = self.decision_row(subject, out["event_id"])
        if decision and out["actor"] == "user" and action in learn.ALL_ACTIONS:
            auto = self.store.subject(subject)["auto_learn"]
            reviewer = "standing_consent" if auto else None       # Worklet 1's own "reviewed" flag is not the user's approval
            doc = learn.make_feedback(self.store, decision, action=action, at_ms=out["observed_at_unix_ms"], now_ms=out["observed_at_unix_ms"],
                                      observation=out["observation"], source=out["feedback_source"], reviewer=reviewer, action_id=out.get("in_reply_to_action_id"))
            learn.apply_feedback(self.store, subject, doc, out["observed_at_unix_ms"])

    # ---------------------------------------------------------------- deciding
    def decide(self, s, data_origin, now, doc):
        subject = s.subject_ref
        digest = short_hash(dumps(doc), n=64)
        old = self.decision_row(subject, s.event_id)
        if old:
            if old["payload_hash"] != digest:
                raise ContractError("event_id was already used for a different handoff")
            return json.loads(old["trace"])
        s.contact_ref = self._safe_contact(subject, s.contact_ref)
        if s.contact_ref is None:
            s.hints, s.evidence = [], [e for e in s.evidence if e["field_path"] not in (
                "trigger_event.sender.contact_ref", "social_context.relationship_hints.relationship_label")]
        attempts = 1
        if s.family == "call":
            ref = s.call_ref or s.event_id
            if not s.call_ref:
                self.store.note_call(subject, ref, event_id=s.event_id, contact=s.contact_ref, direction="incoming", lifecycle="ringing", at_ms=s.occurred_ms)
                s.call_ref = ref
            reported = s.repeat_count or 1
            if (s.repeat_window_s or 0) * 1000 > 2 * REPEAT_WINDOW_MS:
                reported = 1                                   # spread over too long to mean urgency
            attempts = max(reported, self.store.recent_attempts(subject, s.contact_ref, s.occurred_ms, REPEAT_WINDOW_MS), 1)
            other = self.store.ongoing_call(subject, s.occurred_ms, ref)
            if other:
                s.on_call_with = other["contact_ref"] or "unknown"
        # What short-term memory contributed is citable evidence too.
        for path, value in (("ongoing_call", True if s.on_call_with else None), ("attempts_in_3_minutes", attempts if attempts > (s.repeat_count or 1) else None)):
            if value is not None:
                s.evidence.append({"evidence_id": f"ev_{len(s.evidence) + 1}x", "observation_id": s.observation_id, "field_path": f"short_term_memory.{path}",
                                   "value": value, "observed_at_unix_ms": s.occurred_ms, "source_device_ref": None})
        consents = self.store.consents(subject, ("retrieval", "appraisal", "prediction"), s.occurred_ms)
        row = self.store.relationship(subject, s.contact_ref, s.occurred_ms, consents)
        relationship = json.loads(row["record"])["relationship"] if row else None
        if relationship is None and consents:
            # A label from the phone may stand in for a missing record; an inferred one may not.
            hint = next((h for h in s.hints if h["label_source"] in ("user_declared", "contact_label")), None)
            if hint:
                relationship = {"relationship": hint["relationship_label"], "relationship_source": hint["label_source"]}
        scenarios, trace = rank_scenarios(s, relationship, attempts)
        top = scenarios[0]
        retrieval, sidecar = retrieve(self.store, s, scenarios, relationship, data_origin=data_origin, now_ms=now,
                                      scopes=self.scopes, sensitivities=self.sensitivities)
        appraisal, note = appraise(s, scenarios, attempts, retrieval, relationship, data_origin=data_origin, now_ms=now, model=self.model)
        memory_block = build_contact_memory_context(self.store, subject,
                                                    relationship or ({"relationship": "spam"} if s.suspected_spam else None), s.contact_ref,
                                                    self.scopes, self.sensitivities, s.occurred_ms,
                                                    name=self.store.display_name(subject, s.contact_ref))
        prediction = predict(s, scenarios, relationship, retrieval, sidecar, appraisal, learn.outcome_rates(self.store, subject, top.circle),
                             learn.call_history(self.store, subject, s.occurred_ms) if s.family == "call" else (),
                             data_origin=data_origin, now_ms=now, memory_block=memory_block)
        draft, how = (None, None)
        if s.family == "call":
            draft, how = respond.message(s, top, retrieval, self.store.address_as(subject, s.contact_ref),
                                         self.store.replies(subject, s.contact_ref, top.circle))
        choices = respond.options(s, top, prediction, appraisal["claim"]["urgency"], draft, how)
        # With no prediction there is nothing personal to suggest, except not dropping a second call in silence.
        second_call = top.engagement == "on_call" and choices and choices[0]["option"] == "defer_call"
        suggested = choices[0]["option"] if choices and (prediction["action_status"] == "predicted" or second_call) else None
        claim = build_claim(s, scenarios, attempts, relationship, retrieval, appraisal, prediction, suggested, data_origin=data_origin, now_ms=now)
        contracts.check_references(retrieval, appraisal, prediction, claim)
        result = {"claim": claim, "decision_brief": respond.brief(s, scenarios, attempts, retrieval, appraisal, prediction, choices, trace),
                  "retrieved_memory": retrieval, "appraisal": appraisal, "prediction": prediction, "model_note": note,
                  "memory_block": memory_block}
        state = {"event_type": s.event_type, "circle": top.circle, "persistence": top.persistence, "engagement": top.engagement, "strain": top.strain,
                 "relationship": relationship["relationship"] if relationship else None, "occurred_ms": s.occurred_ms,
                 "channel": {"call": "phone_call", "message": "message", "notification": "app_notification"}.get(s.family, "other")}
        with self.store.db:
            self.store.db.execute("INSERT INTO w2_decisions VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                subject, s.event_id, digest, s.call_ref, s.contact_ref, now, prediction["prediction_id"], claim["claim_id"],
                dumps([i["memory_id"] for i in retrieval["items"]] + memory_block["anomaly_belief_ids"]), dumps(state), dumps(result)))
        return result

    def decision_row(self, subject, event_id):
        with self.store.lock:
            return self.store.db.execute("SELECT * FROM w2_decisions WHERE subject_ref=? AND event_id=?", (subject, event_id)).fetchone()

    # ---------------------------------------------------------------- learning
    def settle(self, subject, now):
        """Turn finished calls into feedback once their windows have closed."""
        out = []
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT d.* FROM w2_decisions d JOIN w2_calls c ON c.subject_ref=d.subject_ref AND c.call_ref=d.call_ref "
                "WHERE d.subject_ref=? AND c.lifecycle IN ('answered','declined','missed') AND NOT EXISTS "
                "(SELECT 1 FROM w2_feedback f WHERE f.subject_ref=d.subject_ref AND f.event_id=d.event_id) ORDER BY d.created_ms", (subject,)).fetchall()
            auto = self.store.subject(subject)["auto_learn"]
            for d in rows:
                call = self.store.call(subject, call_ref=d["call_ref"])
                if call["lifecycle"] != "answered" and now < call["started_ms"] + learn.RETRY_WINDOW_MS:
                    continue
                action = learn.settled_action(call, now)
                if action is None:
                    continue
                doc = learn.make_feedback(self.store, d, action=action, at_ms=call["updated_ms"], now_ms=now, observation=call["lifecycle"],
                                          labels=learn.outcome_labels(self.store, subject, call, now), reviewer="standing_consent" if auto else None)
                out.append(learn.apply_feedback(self.store, subject, doc, now))
        return out

    def record_action(self, subject, event_id, action, now, *, at=None, correction=False):
        """The user says what they did (or would have wanted). Replaces anything observed for the event."""
        d = self.decision_row(subject, event_id)
        if not d:
            raise KeyError("event not found")
        allowed = actions_for(contracts_family(json.loads(d["scenario"])["event_type"])) or ()
        if action not in allowed:
            raise ContractError("that action does not fit this event")
        doc = learn.make_feedback(self.store, d, action=action, at_ms=at or now, now_ms=now,
                                  observation="user correction" if correction else "confirmed by the user",
                                  source="user_confirmed", reviewer="user")
        if doc["learning_status"] != "eligible":
            raise PermissionError("learning consent is not active")
        return learn.apply_feedback(self.store, subject, doc, now)

    def approve_feedback(self, subject, feedback_id, approve, now):
        with self.store.lock:
            row = self.store.db.execute("SELECT * FROM w2_feedback WHERE subject_ref=? AND feedback_id=?", (subject, feedback_id)).fetchone()
        if not row:
            raise KeyError("feedback not found")
        doc = json.loads(row["document"])
        consent = next(iter(self.store.consents(subject, ("learning",), now)), None)
        if approve and not consent:
            raise PermissionError("learning consent is not active")
        doc["review"] = {"status": "approved" if approve else "rejected", "review_ref": f"rev_{feedback_id}", "reviewer_ref": "user", "reviewed_at_unix_ms": now}
        doc["consent_ref"] = consent
        useful = bool(doc["actual_user_action"] or doc["outcome_labels"])
        doc["learning_status"] = "eligible" if approve and useful else "excluded"
        return learn.apply_feedback(self.store, subject, doc, now)

    # ---------------------------------------------------------------- candidates offered by Worklet 1
    def _import_candidates(self, subject, doc, now):
        """Habits and preferences sent by Worklet 1 wait for the user's approval before they are used."""
        behaviour = doc.get("personal_behavior")
        consent = next(iter(self.store.consents(subject, ("learning",), now)), None)
        if not behaviour or not consent:
            return 0
        found = []
        for h in behaviour.get("behavioral_habits", []):
            if h["typical_response"] not in learn.ALL_ACTIONS or self._safe_contact(subject, h.get("contact_ref")) != h.get("contact_ref"):
                continue
            body = {"context": {"event_type": "incoming_call" if h["typical_response"].endswith("_call") else "incoming_message",
                                **({"contact_ref": h["contact_ref"]} if h.get("contact_ref") else {})},
                    "action": h["typical_response"], "support_count": max(1, h["observation_count"]), "habit_id": h["habit_id"],
                    "context_trigger": h["context_trigger"][:512], "window_start_unix_ms": h["window_start_unix_ms"], "window_end_unix_ms": h["window_end_unix_ms"]}
            found.append(("behavior_pattern", body, h))
        p = behaviour.get("user_preferences") or {}
        if "preferred_interruption_threshold" in p:
            found.append(("value_preference", {"preference_key": "interruption_threshold", "description": "How readily to interrupt the user",
                                               "preferred_interruption_threshold": p["preferred_interruption_threshold"]}, p))
        added = 0
        for kind, body, src in found:
            mid = f"cand_{short_hash(subject, src['source_record_ref'], kind, dumps(body))}"
            if self.store.rows(subject, "memory_id=?", (mid,)):
                continue
            origin = "user_declared" if src.get("provenance") == "user_declared" else "observed"
            self.store.put_record(subject, {
                "memory_id": mid, "record_type": kind, "created_at_unix_ms": now, "valid_from_unix_ms": min(now, src["recorded_at_unix_ms"]),
                "consent_ref": consent, "review": {"status": "pending"},
                "provenance": {"origin": origin, "source_ref": src["source_record_ref"], "recorded_at_unix_ms": src["recorded_at_unix_ms"],
                               "evidence_refs": [{"source_record_ref": src["source_record_ref"], "observed_at_unix_ms": src["recorded_at_unix_ms"]}]},
                kind: body})
            added += 1
        return added

    # ---------------------------------------------------------------- user control
    def erase_contact(self, subject, contact, now, also=(), include_mentions=False):
        """Erase one person from call memory and from the evidence ledger.

        `also` lists other ids or names the ledger uses for the same person ("contact:a", "Papa"). The ledger goes
        first because the saved name, needed to find the person there, lives in call memory; a repeat is harmless.
        """
        with self.store.lock:
            ref = clean_ref(contact)
            own, loose = self.store.known_as(subject, ref)
            done = self.store.store.erase_person(subject, [contact, *also, *own], loose, include_mentions)
            receipt = self.store.erase_contact(subject, ref, now, {f"ledger_{k}": done[k] for k in ("events", "memories", "policies")})
            learn.rebuild_all(self.store, subject, now)
        self._compact()
        return receipt | {"still_mentioned": done["still_mentioned"]}

    def erase_record(self, subject, memory_id, now):
        with self.store.lock:
            row, receipt = self.store.erase_record(subject, memory_id, now)
            if row["record_type"] == "episode":
                learn.rebuild_all(self.store, subject, now)
        self._compact()
        return receipt

    def revoke_consent(self, subject, consent_ref, now):
        with self.store.lock:
            if not self.store.revoke_consent(subject, consent_ref, now):
                raise KeyError("consent not found")
            learn.rebuild_all(self.store, subject, now)
        return {"revoked": consent_ref}

    def _compact(self):
        """Erased text must not linger in the write-ahead log."""
        with self.store.lock:
            self.store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def contracts_family(event_type):
    from .intake import CALL_EVENTS, MESSAGE_EVENTS, NOTIFICATION_EVENTS
    return "call" if event_type in CALL_EVENTS else "message" if event_type in MESSAGE_EVENTS else "notification" if event_type in NOTIFICATION_EVENTS else "other"
