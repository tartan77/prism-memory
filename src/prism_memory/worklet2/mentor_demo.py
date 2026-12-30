"""Runnable four-persona PRISM memory demo.

    python -m prism_memory.worklet2.mentor_demo
    # then open http://127.0.0.1:8765

The four users (Aarav, Meera, Kabir, Ananya) and their L1-L3 contacts/history
come from ``data/personas_4_rich.json``.  That file has no L4 contacts, so the
L4 spam/scam callers and one L3 unsaved number are clearly labelled synthetic
demo additions.  Everything is made up.  The demo predicts one of the fixed
actions (reply_now, wait, decline, propose_time), lets the user record what
actually happened, stores that outcome in SQLite, and shows the resulting
probability/count change and learning curve.  It never writes reply text and
memory never authorizes an action.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from prism_memory.agentic.persona_agent import (
    VALID_ACTIONS,
    action_evidence_summary,
    memory_context_action_prediction,
)
from prism_memory.eval.personas4 import (
    ACTIVITIES as DATA_ACTIVITIES,
    PARTS_OF_DAY,
    PERSONA_PROFILES,
    seed_personas4,
)
from prism_memory.memory_block import (
    AUTHORIZATION,
    LEVEL_DEFS,
    build_memory_block,
    relationship_level,
)
from prism_memory.policy.access import Principal
from prism_memory.schema.models import Claim, Observation
from prism_memory.storage.store import Store

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "personas_4_rich.json"
PAGE = ROOT / "dashboard" / "mentor_demo.html"
USER_ORDER = ("aarav", "meera", "kabir", "ananya")
ACTIONS = tuple(VALID_ACTIONS)
SCOPES = ("general", "private")
SENSITIVITIES = ("general", "private", "sensitive")
BUSY_ACTIVITIES = ("meeting", "work", "study", "sleep")
ACTION_WORDS = {
    "reply_now": "replied now",
    "wait": "waited",
    "decline": "declined",
    "propose_time": "proposed another time",
}
DISPLAY_NAMES = {"aarav": "Aarav", "meera": "Meera", "kabir": "Kabir", "ananya": "Ananya"}
SYNTH_NOTE = (
    "All four users, their histories, and the extra L4/unsaved callers are made-up synthetic data. "
    "The four users and their mom/friend/colleague/delivery contacts come from data/personas_4_rich.json; "
    "L4 spam/scam callers and the unsaved L3 number are extra synthetic demo examples."
)

# The repo dataset has mom (L1), friend + colleague (L2), delivery_person (L3).
# These explicitly synthetic extras make every user cover L3 unknown and L4
# spam/scam too, using the fixed relationship vocabulary.
EXTRA_CONTACTS: tuple[dict[str, Any], ...] = (
    {
        "raw_relationship": "unknown",
        "name": "Unsaved number",
        "source": "extra synthetic demo contact (not in personas_4_rich.json)",
        "history": (("free", "wait", 3), ("work", "wait", 2)),
    },
    {
        "raw_relationship": "spam",
        "name": "Promotion caller",
        "source": "extra synthetic demo contact (not in personas_4_rich.json)",
        "history": (("free", "decline", 3), ("work", "decline", 2)),
    },
    {
        "raw_relationship": "scam",
        "name": "Suspected scam number",
        "source": "extra synthetic demo contact (not in personas_4_rich.json)",
        "history": (("free", "decline", 3), ("work", "decline", 2)),
    },
)


def _iso_now() -> datetime:
    return datetime.now(timezone.utc)


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _words(action: str | None) -> str | None:
    return ACTION_WORDS.get(action) if action else None


class Demo:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        self.personas = {p["user_id"]: p for p in self.dataset["personas"]}
        self.open()

    # ------------------------------------------------------------ setup
    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.path)
        with self.store.lock, self.store.db:
            self.store.db.execute("CREATE TABLE IF NOT EXISTS demo_meta(key TEXT PRIMARY KEY, value TEXT)")
            self.store.db.execute(
                "CREATE TABLE IF NOT EXISTS demo_events(event_id TEXT PRIMARY KEY, at_ms INTEGER, user_id TEXT, "
                "params TEXT, result TEXT, actual TEXT)"
            )
            self.store.db.execute(
                "CREATE TABLE IF NOT EXISTS demo_curve(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, ref TEXT, "
                "activity TEXT, part_of_day TEXT, event_id TEXT, actual TEXT, probs TEXT)"
            )
        if not self.meta("seeded"):
            self.seed()

    def reset(self):
        with self.lock:
            self.store.close()
            for suffix in ("", "-wal", "-shm"):
                Path(str(self.path) + suffix).unlink(missing_ok=True)
            self.open()

    def meta(self, key):
        with self.store.lock:
            row = self.store.db.execute("SELECT value FROM demo_meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key, value):
        with self.store.lock, self.store.db:
            self.store.db.execute("INSERT OR REPLACE INTO demo_meta VALUES(?,?)", (key, str(value)))

    def seed(self):
        with self.lock:
            seed_personas4(self.store, self.dataset)
            self._seed_extra_contacts()
            self.set_meta("seeded", "1")

    def _seed_extra_contacts(self):
        """Add labelled synthetic L3-unknown/L4 histories for every user."""
        base = datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc)
        observations: list[Observation] = []
        for ui, uid in enumerate(USER_ORDER):
            prof = PERSONA_PROFILES[uid]
            n = 0
            for ci, extra in enumerate(EXTRA_CONTACTS):
                rel = extra["raw_relationship"]
                sent_name = False
                for day_offset, activity, action, times in [
                    (di, activity, action, times)
                    for di, (activity, action, times) in enumerate(extra["history"])
                ]:
                    for copy in range(times):
                        n += 1
                        ts = base + timedelta(days=day_offset * 4 + ui, hours=ci * 3 + copy, minutes=(ui * 7 + copy) % 50)
                        claims = [
                            Claim(
                                predicate=f"call_action_{rel}",
                                value=action,
                                memory_type="behavioural",
                                source_class="user_action",
                                polarity=1,
                                quality=1.0,
                            )
                        ]
                        if not sent_name:
                            claims.append(
                                Claim(
                                    predicate=f"interacted_with_{rel}",
                                    value=extra["name"],
                                    memory_type="episodic",
                                    source_class="sensor_context",
                                    polarity=1,
                                    quality=1.0,
                                )
                            )
                            sent_name = True
                        pod = PARTS_OF_DAY[(n + ui + ci) % len(PARTS_OF_DAY)]
                        observations.append(
                            Observation(
                                event_id=f"demo-extra-{uid}-{rel}-{copy}-{day_offset}-{n}",
                                user_id=uid,
                                recording_id=f"demo-extra-{uid}-{rel}-{copy}-{day_offset}-{n}",
                                recording_start=ts,
                                media_start_s=0.0,
                                duration_s=30.0,
                                activity=activity,
                                place=prof["place_default"],
                                context={"counterpart": f"contact:{rel}", "relationship": rel, "part_of_day": pod},
                                signals={"phone_event": action, "relationship": rel},
                                quality=1.0,
                                consent=True,
                                consent_scope="general",
                                sensitivity="general",
                                channel="perception",
                                claims=claims,
                                text=(
                                    f"Extra synthetic demo example: {extra['name']} called during {activity} "
                                    f"({pod}); user chose {action}."
                                ),
                            )
                        )
        if observations:
            self.store.batch(observations)

    # ------------------------------------------------------------ metadata
    def _user(self, user_id: str) -> dict[str, Any]:
        if user_id not in self.personas:
            raise HTTPException(404, "no such user")
        return self.personas[user_id]

    def _base_contacts(self, user_id: str) -> list[dict[str, Any]]:
        persona = self._user(user_id)
        prof = PERSONA_PROFILES[user_id]
        history_counts: dict[str, int] = {}
        for row in persona.get("interactions", []):
            rel = row["relationship"]
            history_counts[rel] = history_counts.get(rel, 0) + 1
        contacts = []
        for raw in persona.get("relationships", []):
            level = relationship_level(raw)
            contacts.append(
                {
                    "ref": raw,
                    "user_id": user_id,
                    "name": prof["contacts"][raw],
                    "raw_relationship": raw,
                    "relationship": level["relationship"],
                    "level": level["level"],
                    "source": "data/personas_4_rich.json",
                    "history_count": history_counts.get(raw, 0),
                    "handling": LEVEL_DEFS[level["level"]]["handling"],
                }
            )
        for extra in EXTRA_CONTACTS:
            raw = extra["raw_relationship"]
            level = relationship_level(raw)
            contacts.append(
                {
                    "ref": raw,
                    "user_id": user_id,
                    "name": extra["name"],
                    "raw_relationship": raw,
                    "relationship": level["relationship"],
                    "level": level["level"],
                    "source": extra["source"],
                    "history_count": sum(t for _, _, t in extra["history"]),
                    "handling": LEVEL_DEFS[level["level"]]["handling"],
                }
            )
        return contacts

    def _contact(self, user_id: str, ref: str) -> dict[str, Any]:
        for contact in self._base_contacts(user_id):
            if contact["ref"] == ref:
                return contact
        raise HTTPException(404, "no such person")

    def _principal(self, user_id: str) -> Principal:
        return Principal(user_id, SCOPES, SENSITIVITIES, "owner")

    def _memory_block(self, user_id: str) -> dict[str, Any]:
        return build_memory_block(
            self.store,
            user_id,
            list(SCOPES),
            list(SENSITIVITIES),
            as_of=_iso_now(),
            owner=True,
        )

    def _user_summary(self, user_id: str) -> dict[str, Any]:
        persona = self._user(user_id)
        prof = PERSONA_PROFILES[user_id]
        contacts = self._base_contacts(user_id)
        by_level: dict[str, list[dict[str, Any]]] = {f"L{i}": [] for i in range(1, 5)}
        for contact in contacts:
            by_level[contact["level"]].append(contact)
        return {
            "user_id": user_id,
            "name": DISPLAY_NAMES[user_id],
            "label": persona.get("label", prof["label"]),
            "description": persona.get("description", prof["description"]),
            "place_default": prof["place_default"],
            "policies": [
                {"policy_id": p["policy_id"], "text": p["text"]}
                for p in persona.get("policies", [])
            ],
            "contacts": contacts,
            "by_level": by_level,
            "event_count": len(persona.get("events", [])),
            "interaction_count": len(persona.get("interactions", [])),
        }

    def state(self) -> dict[str, Any]:
        users = [self._user_summary(uid) for uid in USER_ORDER]
        with self.store.lock:
            events = [
                {
                    "event_id": r["event_id"],
                    "at_ms": r["at_ms"],
                    "user_id": r["user_id"],
                    "actual": r["actual"],
                    **json.loads(r["params"]),
                    "predicted": json.loads(r["result"]).get("predicted"),
                }
                for r in self.store.db.execute("SELECT * FROM demo_events ORDER BY at_ms DESC, rowid DESC LIMIT 40")
            ]
        return {
            "users": users,
            "user_order": list(USER_ORDER),
            "levels": {
                k: {"label": v["label"], "handling": v["handling"]}
                for k, v in LEVEL_DEFS.items()
            },
            "actions": [{"action": a, "words": ACTION_WORDS[a]} for a in ACTIONS],
            "activities": list(DATA_ACTIVITIES),
            "parts_of_day": list(PARTS_OF_DAY),
            "events": events,
            "authorization": AUTHORIZATION,
            "synth_note": SYNTH_NOTE,
            "database": str(self.path.resolve()),
            "model": "deterministic context/recency evidence weighting (no LLM)",
        }

    # ------------------------------------------------------------ prediction
    @staticmethod
    def _params(body: dict[str, Any]) -> dict[str, Any]:
        try:
            params = {
                "user_id": str(body["user_id"]),
                "ref": str(body["ref"]),
                "activity": str(body.get("activity", "work")),
                "part_of_day": str(body.get("part_of_day", "afternoon")),
            }
        except (KeyError, TypeError):
            raise HTTPException(422, "need user_id and ref") from None
        if params["activity"] not in DATA_ACTIVITIES:
            raise HTTPException(422, "activity is not valid")
        if params["part_of_day"] not in PARTS_OF_DAY:
            raise HTTPException(422, "part_of_day is not valid")
        return params

    def _situation(self, params: dict[str, Any], contact: dict[str, Any]) -> dict[str, Any]:
        return {
            "relationship": contact["raw_relationship"],
            "activity": params["activity"],
            "busy_state": "busy" if params["activity"] in BUSY_ACTIVITIES else "free",
            "part_of_day": params["part_of_day"],
            "place": PERSONA_PROFILES[params["user_id"]]["place_default"],
            "timestamp": _iso_now().isoformat(),
        }

    def _score(self, params: dict[str, Any], contact: dict[str, Any]) -> dict[str, Any]:
        situation = self._situation(params, contact)
        principal = self._principal(params["user_id"])
        scored = action_evidence_summary(self.store, principal, params["user_id"], situation)
        # Keep the action predictor's own functions in the path too: this is
        # the same context-conditioned prediction used by the app/tests.
        legacy = memory_context_action_prediction(self.store, principal, params["user_id"], situation)
        if scored is None or scored.get("leading_action") is None or legacy is None:
            return {
                "situation": situation,
                "scored": scored,
                "predicted": None,
                "probabilities": {},
                "support_counts": {a: 0 for a in ACTIONS},
                "evidence_count": 0,
                "reasoning": "No approved action evidence for this contact/context yet.",
            }
        return {
            "situation": situation,
            "scored": scored,
            "predicted": legacy["action"],
            "probabilities": {a: float(scored["normalized_scores"].get(a, 0.0)) for a in ACTIONS},
            "support_counts": {a: int(scored["support_counts"].get(a, 0)) for a in ACTIONS},
            "evidence_count": int(scored.get("evidence_count", 0)),
            "reasoning": legacy["reasoning"],
        }

    def _curve(self, params: dict[str, Any], contact: dict[str, Any]) -> dict[str, Any]:
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT actual, probs FROM demo_curve WHERE user_id=? AND ref=? AND activity=? AND part_of_day=? ORDER BY id",
                (params["user_id"], params["ref"], params["activity"], params["part_of_day"]),
            ).fetchall()
        return {
            "user_id": params["user_id"],
            "who": contact["name"],
            "contact": contact["name"],
            "activity": params["activity"],
            "part_of_day": params["part_of_day"],
            "told_actions": [r["actual"] for r in rows],
            "told": [_words(r["actual"]) if r["actual"] else None for r in rows],
            "series": [
                {
                    "action": a,
                    "words": ACTION_WORDS[a],
                    "p": [json.loads(r["probs"]).get(a) for r in rows],
                }
                for a in ACTIONS
            ],
        }

    def _contact_public(self, contact: dict[str, Any], user_id: str) -> dict[str, Any]:
        out = {k: contact[k] for k in (
            "ref", "name", "raw_relationship", "relationship", "level", "source", "history_count", "handling"
        )}
        # Include the current ledger-level anomaly/effective state when present.
        try:
            block = self._memory_block(user_id)
            for s in block.get("relationship_levels", []):
                if s.get("contact") in (contact["ref"], contact["relationship"]) or (
                    contact["raw_relationship"] == "delivery_person" and s.get("relationship") == "delivery_partner"
                ):
                    for k in ("effective_level", "effective_relationship", "anomaly", "relationship_memory_changed"):
                        out[k] = s.get(k)
                    break
        except Exception:
            pass
        return out

    def predict(self, body: dict[str, Any]) -> dict[str, Any]:
        params = self._params(body)
        self._user(params["user_id"])
        contact = self._contact(params["user_id"], params["ref"])
        score = self._score(params, contact)
        ranked = sorted(
            [{"action": a, "words": ACTION_WORDS[a], "p": score["probabilities"].get(a)} for a in ACTIONS],
            key=lambda x: (-(x["p"] if x["p"] is not None else -1), x["action"]),
        )
        event_id = f"evt_{uuid.uuid4().hex[:12]}"
        at_ms = _ms(_iso_now())
        result = {
            "event_id": event_id,
            "user_id": params["user_id"],
            "contact": self._contact_public(contact, params["user_id"]),
            "situation": {
                "activity": params["activity"],
                "part_of_day": params["part_of_day"],
                "busy_state": score["situation"]["busy_state"],
                "place": score["situation"]["place"],
            },
            "predicted": score["predicted"],
            "predicted_words": _words(score["predicted"]),
            "confidence": (
                score["probabilities"].get(score["predicted"]) if score["predicted"] else None
            ),
            "probabilities": score["probabilities"],
            "ranked": ranked,
            "support_counts": score["support_counts"],
            "evidence_count": score["evidence_count"],
            "reasoning": score["reasoning"],
            "recent_evidence": (score["scored"] or {}).get("recent_evidence", []),
            "curve": self._curve(params, contact),
            "actions": [{"action": a, "words": ACTION_WORDS[a]} for a in ACTIONS],
            "authorization": AUTHORIZATION,
            "calibration": "uncalibrated",
            "reply_text_generated": False,
        }
        with self.store.lock, self.store.db:
            self.store.db.execute(
                "INSERT INTO demo_events VALUES(?,?,?,?,?,NULL)",
                (event_id, at_ms, params["user_id"], json.dumps(params), json.dumps(result)),
            )
        return result

    # ------------------------------------------------------------ feedback / learning
    def feedback(self, event_id: str, action: str) -> dict[str, Any]:
        if action not in ACTIONS:
            raise HTTPException(422, "that action is not one of the four fixed actions")
        with self.store.lock:
            row = self.store.db.execute("SELECT * FROM demo_events WHERE event_id=?", (event_id,)).fetchone()
        if not row:
            raise HTTPException(404, "event not found")
        if row["actual"] is not None:
            raise HTTPException(409, "this event already has a recorded outcome; predict it again to add another case")
        params = json.loads(row["params"])
        old_result = json.loads(row["result"])
        self._user(params["user_id"])
        contact = self._contact(params["user_id"], params["ref"])
        before = self._score(params, contact)
        at = _iso_now()
        rel = contact["raw_relationship"]
        feedback_event_id = f"demo-feedback-{event_id}"
        observation = Observation(
            event_id=feedback_event_id,
            user_id=params["user_id"],
            recording_id=feedback_event_id,
            recording_start=at,
            media_start_s=0.0,
            duration_s=30.0,
            activity=params["activity"],
            place=before["situation"]["place"],
            context={
                "counterpart": f"contact:{rel}",
                "relationship": rel,
                "part_of_day": params["part_of_day"],
            },
            signals={"phone_event": action, "relationship": rel},
            quality=1.0,
            consent=True,
            consent_scope="general",
            sensitivity="general",
            channel="perception",
            claims=[
                Claim(
                    predicate=f"call_action_{rel}",
                    value=action,
                    memory_type="behavioural",
                    source_class="user_action",
                    polarity=1,
                    quality=1.0,
                )
            ],
            text=(
                f"User feedback: {contact['name']} called during {params['activity']} "
                f"({params['part_of_day']}); user chose {action}."
            ),
        )
        changed = self.store.ingest(observation, feedback_event_id)
        after = self._score(params, contact)
        with self.store.lock:
            belief = next(
                (
                    b for b in self.store.scoped("beliefs", params["user_id"], list(SCOPES), list(SENSITIVITIES))
                    if b.get("predicate") == f"call_action_{rel}" and b.get("value") == action
                ),
                None,
            )
        belief_status = (
            {
                "approval_status": belief.get("approval_status"),
                "epistemic_status": belief.get("epistemic_status"),
                "evidence_count": len(belief.get("evidence_ids") or []),
            }
            if belief
            else None
        )
        with self.store.lock, self.store.db:
            self.store.db.execute("UPDATE demo_events SET actual=? WHERE event_id=?", (action, event_id))
            key = (params["user_id"], params["ref"], params["activity"], params["part_of_day"])
            existing = self.store.db.execute(
                "SELECT 1 FROM demo_curve WHERE user_id=? AND ref=? AND activity=? AND part_of_day=?",
                key,
            ).fetchone()
            if not existing:
                self.store.db.execute(
                    "INSERT INTO demo_curve(user_id, ref, activity, part_of_day, event_id, actual, probs) VALUES(?,?,?,?,?,?,?)",
                    (*key, event_id, None, json.dumps(before["probabilities"])),
                )
            self.store.db.execute(
                "INSERT INTO demo_curve(user_id, ref, activity, part_of_day, event_id, actual, probs) VALUES(?,?,?,?,?,?,?)",
                (*key, event_id, action, json.dumps(after["probabilities"])),
            )
        curve = self._curve(params, contact)
        rows = [
            {
                "action": a,
                "words": ACTION_WORDS[a],
                "times_before": before["support_counts"].get(a, 0),
                "times_after": after["support_counts"].get(a, 0),
                "p_before": before["probabilities"].get(a),
                "p_after": after["probabilities"].get(a),
            }
            for a in ACTIONS
        ]
        if before["support_counts"] == after["support_counts"] and before["probabilities"] == after["probabilities"]:
            note = (
                "Saved in SQLite as candidate evidence, but this action pattern is not an approved prediction yet. "
                "A new pattern becomes approved after at least 3 observations across 2 different days; restarting keeps it."
            )
        else:
            note = "Saved to the local SQLite database. Restarting the server keeps this lesson."
        return {
            "event_id": event_id,
            "user_id": params["user_id"],
            "contact": self._contact_public(contact, params["user_id"]),
            "situation": old_result.get("situation"),
            "authorization": AUTHORIZATION,
            "predicted": old_result.get("predicted"),
            "predicted_words": old_result.get("predicted_words"),
            "actual": action,
            "actual_words": ACTION_WORDS[action],
            "same": None if old_result.get("predicted") is None else old_result.get("predicted") == action,
            "learned": bool(changed),
            "stored": bool(changed),
            "top_before": before["predicted"],
            "top_before_words": _words(before["predicted"]),
            "top_after": after["predicted"],
            "top_after_words": _words(after["predicted"]),
            "rows": rows,
            "curve": curve,
            "belief_status": belief_status,
            "reply_text_generated": False,
            "note": note,
        }

    # ------------------------------------------------------------ memory views
    def memory(self, user_id: str) -> dict[str, Any]:
        self._user(user_id)
        contacts = self._base_contacts(user_id)
        block = self._memory_block(user_id)
        summaries = []
        by_ref = {c["ref"]: c for c in contacts}
        seen: set[str] = set()
        for s in block.get("relationship_levels", []):
            contact = None
            for key in (s.get("contact"), s.get("relationship")):
                if key in by_ref:
                    contact = by_ref[key]
                    break
            ref = contact["ref"] if contact else (s.get("contact") or s.get("relationship"))
            if ref:
                seen.add(ref)
            summaries.append(
                {
                    "ref": ref,
                    "name": contact["name"] if contact else ref,
                    "relationship": s.get("relationship"),
                    "raw_relationship": contact["raw_relationship"] if contact else s.get("relationship"),
                    "level": s.get("level"),
                    "effective_level": s.get("effective_level"),
                    "anomaly": bool(s.get("anomaly")),
                    "relationship_memory_changed": bool(s.get("relationship_memory_changed")),
                    "evidence_count": s.get("evidence_count"),
                    "belief_count": s.get("belief_count"),
                    "last_observed_at": s.get("last_observed_at"),
                    "label_stated": s.get("label_stated"),
                    "source": contact["source"] if contact else "memory ledger",
                }
            )
        for contact in contacts:
            if contact["ref"] in seen:
                continue
            lv = relationship_level(contact["raw_relationship"])
            summaries.append(
                {
                    "ref": contact["ref"],
                    "name": contact["name"],
                    "relationship": lv["relationship"],
                    "raw_relationship": contact["raw_relationship"],
                    "level": lv["level"],
                    "effective_level": lv["level"],
                    "anomaly": False,
                    "relationship_memory_changed": False,
                    "evidence_count": 0,
                    "belief_count": 0,
                    "last_observed_at": None,
                    "label_stated": False,
                    "source": contact["source"],
                }
            )
        order = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}
        summaries.sort(key=lambda s: (order.get(s["level"], 9), s["name"]))
        with self.store.lock:
            beliefs = [
                b for b in self.store.scoped("beliefs", user_id, list(SCOPES), list(SENSITIVITIES))
                if str(b.get("predicate", "")).startswith("call_action_")
            ]
            events = [
                {
                    "event_id": r["event_id"],
                    "at_ms": r["at_ms"],
                    "user_id": r["user_id"],
                    "params": json.loads(r["params"]),
                    "predicted": json.loads(r["result"]).get("predicted"),
                    "actual": r["actual"],
                }
                for r in self.store.db.execute(
                    "SELECT * FROM demo_events WHERE user_id=? ORDER BY at_ms DESC, rowid DESC LIMIT 100",
                    (user_id,),
                )
            ]
        beliefs_out = [
            {
                "predicate": b["predicate"],
                "value": b["value"],
                "approval_status": b.get("approval_status"),
                "epistemic_status": b.get("epistemic_status"),
                "confidence": round(float(b.get("confidence", 0.0)), 3),
                "evidence_count": len(b.get("evidence_ids") or []),
            }
            for b in sorted(beliefs, key=lambda b: (b["predicate"], b["value"]))
        ]
        return {
            "user_id": user_id,
            "authorization": AUTHORIZATION,
            "relationship_levels": summaries,
            "action_beliefs": beliefs_out,
            "feedback_log": events,
            "summary": block.get("summary"),
            "rules": block.get("rules"),
        }


def create_demo_app(db=None):
    demo = Demo(db or Path("runtime") / "mentor_demo.sqlite")
    app = FastAPI(title="PRISM four-user memory demo")
    app.state.demo = demo
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    def locked(fn, *args):
        with demo.lock:
            return fn(*args)

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    @app.get("/api/state")
    def state():
        return locked(demo.state)

    @app.get("/api/memory")
    def memory(user_id: str = "aarav"):
        return locked(demo.memory, user_id)

    @app.post("/api/predict")
    def predict(body: dict = Body(...)):
        return locked(demo.predict, body)

    @app.post("/api/feedback")
    def feedback(body: dict = Body(...)):
        return locked(demo.feedback, str(body.get("event_id", "")), str(body.get("action", "")))

    @app.post("/api/reset")
    def reset(body: dict = Body(...)):  # JSON body so another page cannot trigger it
        locked(demo.reset)
        return {"ok": True}

    return app


def main():
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser(description="PRISM four-user memory demo")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default="runtime/mentor_demo.sqlite")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app = create_demo_app(a.db)
    url = f"http://127.0.0.1:{a.port}"
    print(f"PRISM four-user demo: {url}   (database: {Path(a.db).resolve()})   Ctrl+C to stop")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
