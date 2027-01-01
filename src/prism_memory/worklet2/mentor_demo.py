"""Mentor demo: one SQLite file, the real Worklet 2 pipeline, and a page that shows what is in it.

    python -m prism_memory.worklet2.mentor_demo          # then open http://127.0.0.1:8765

Everything on the page is read from the same tables the predictor reads. All people and history are made up. Four users, each with their own memory.
"""
from __future__ import annotations
import json
import re
import tempfile
import threading
import time
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from prism_memory.memory_block import LEVEL_DEFS, build_memory_block
from prism_memory.schema.models import Claim, Observation
from prism_memory.storage.store import Store

from .contracts import CALL_ACTIONS, MESSAGE_ACTIONS
from .llm import LocalModel
from .persona_store import DAY, SHORT_TERM_MS, PersonaStore, short_hash
from .personas import load_persona, record
from . import learn
from .pipeline import Worklet2
from .policy import (ACTION_TO_PREFERRED, ASK_WINDOW_MS, ASK_WINDOW_DAYS, DAY0_OPTIONS, MORE_OUTCOMES,
                    STRONG_HABIT_MIN_CASES, STRONG_HABIT_MIN_SHARE, UNUSUAL_HOLD_DAYS, change_prompt,
                    day0_option_cards, memory_policy, worklet1_policy)
from .predict import prior
from .scenarios import ACTIVITIES, handoff

HOUR = 3_600_000
ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / "dashboard" / "mentor_demo.html"
SCOPES = ["retrieval", "appraisal", "prediction", "learning", "style_reference"]
LEDGER = (["general"], ["general"])

DATA = ROOT / "data" / "personas_4_rich.json"
USERS = {"aarav": "Aarav", "meera": "Meera", "kabir": "Kabir", "ananya": "Ananya"}
# The dataset's four actions and activities, in the words of a phone call.
FROM_DATA = {"reply_now": "answer_call", "propose_time": "defer_call", "decline": "decline_call", "wait": "ignore_call"}
DOING = {"meeting": "meeting", "work": "busy", "study": "busy", "free": "free", "commute": "driving", "sleep": "sleeping"}

# ref, label, level, contract relationship, closeness, tone, words that mean this person besides the name
ROLES = [
    ("c_mom", "mom", "L1", "family", "close", "warm", "mom mum mummy mother amma maa"),
    ("c_dad", "dad", "L1", "family", "close", "warm", "dad daddy papa father appa"),
    ("c_close", "close_friend", "L1", "friend", "close", "casual", ""),
    ("c_friend", "friend", "L2", "friend", "moderate", "casual", ""),
    ("c_school", "school_friend", "L2", "classmate", "moderate", "casual", ""),
    ("c_colleague", "colleague", "L2", "colleague", "moderate", "formal", ""),
    ("c_colleague2", "colleague", "L2", "colleague", "moderate", "formal", ""),
    ("c_relative", "relative", "L2", "family", "moderate", "warm", ""),
    ("c_doctor", "family_doctor", "L3", "service_contact", "distant", "formal", "doctor"),
    ("c_delivery", "delivery_partner", "L3", "service_contact", "distant", "direct", "delivery courier"),
]
FROM_DATASET = {"c_mom": "mom", "c_friend": "friend", "c_colleague": "colleague", "c_delivery": "delivery_person"}
NAMES = {
    "aarav": {"c_mom": "Mom (Meenakshi)", "c_dad": "Dad", "c_close": "Arjun", "c_friend": "Rohan", "c_school": "Sneha", "c_colleague": "Priya",
              "c_colleague2": "Rohan Mehta", "c_relative": "Suresh Uncle", "c_doctor": "Dr Iyer", "c_delivery": "Delivery (Zomato/Amazon)"},
    "meera": {"c_mom": "Mom (Kavita)", "c_dad": "Dad", "c_close": "Anjali", "c_friend": "Neha", "c_school": "Divya", "c_colleague": "Vikram",
              "c_colleague2": "Neha Kapoor", "c_relative": "Radha Aunty", "c_doctor": "Dr Menon", "c_delivery": "Delivery (BigBasket)"},
    "kabir": {"c_mom": "Mom (Sunita)", "c_dad": "Dad", "c_close": "Ishaan", "c_friend": "Dev", "c_school": "Tanya", "c_colleague": "Tara",
              "c_colleague2": "Dev Malhotra", "c_relative": "Mahesh Uncle", "c_doctor": "Dr Shah", "c_delivery": "Delivery (Swiggy)"},
    "ananya": {"c_mom": "Mom (Lakshmi)", "c_dad": "Dad", "c_close": "Kavya", "c_friend": "Siddharth", "c_school": "Nikhil", "c_colleague": "Prof Rao",
               "c_colleague2": "Siddharth Jain", "c_relative": "Uma Aunty", "c_doctor": "Dr Nair", "c_delivery": "Delivery (BlueDart)"},
}
# Callers with no saved contact. They never get a relationship record.
NUMBERS = [
    ("unknown", "Unsaved number", "unknown", "L3", False, "unknown unsaved stranger"),
    ("spam", "Promotion caller", "spam", "L4", True, "spam promotion promo marketing"),
    ("scam", "Suspected scam number", "scam", "L4", True, "scam fraud"),
]
# What each user does in a meeting with the people the dataset does not have, so the four are not copies of each other.
IN_MEETING = {
    "aarav": {"c_close": "ignore_call", "c_school": "ignore_call", "c_dad": "defer_call"},
    "meera": {"c_close": "defer_call", "c_school": "decline_call", "c_dad": "answer_call"},
    "kabir": {"c_close": "answer_call", "c_school": "defer_call", "c_dad": "ignore_call"},
    "ananya": {"c_close": "decline_call", "c_school": "ignore_call", "c_dad": "defer_call"},
}


def extra_calls(user):
    """Made-up history for everyone the dataset does not cover: (who, activity, action, times)."""
    m = IN_MEETING[user]
    return [("c_dad", "free", "answer_call", 7), ("c_dad", "meeting", m["c_dad"], 4), ("c_dad", "driving", "answer_call", 2),
            ("c_close", "free", "answer_call", 6), ("c_close", "meeting", m["c_close"], 4), ("c_close", "busy", "defer_call", 3),
            ("c_school", "free", "answer_call", 2), ("c_school", "meeting", m["c_school"], 2), ("c_school", "meeting", "defer_call" if m["c_school"] != "defer_call" else "ignore_call", 1),
            ("c_colleague2", "free", "answer_call", 2), ("c_colleague2", "meeting", "decline_call", 2),
            ("c_relative", "free", "answer_call", 3), ("c_relative", "busy", "defer_call", 3),
            ("c_doctor", "free", "answer_call", 3), ("c_doctor", "meeting", "answer_call", 2),
            ("unknown", "free", "ignore_call", 4), ("unknown", "meeting", "ignore_call", 3),
            ("spam", "free", "decline_call", 4), ("spam", "meeting", "decline_call", 3)]


MESSAGES = [
    ("c_mom", "free", "reply_message", 4), ("c_mom", "meeting", "defer_message", 3),
    ("c_close", "free", "reply_message", 3), ("c_close", "meeting", "ignore_message", 3),
    ("c_colleague", "free", "reply_message", 3), ("c_colleague", "meeting", "reply_message", 2),
    ("c_delivery", "free", "reply_message", 2),
]
EVENT_ACTIONS = {"call": CALL_ACTIONS, "message": MESSAGE_ACTIONS}
WORDS = {"answer_call": "answer the call", "defer_call": "call back / message later", "decline_call": "decline", "ignore_call": "let it ring",
         "reply_message": "reply now", "defer_message": "reply later", "ignore_message": "ignore the message",
         "not_seen": "not seen"}


class Demo:
    def __init__(self, path):
        self.path = Path(path)
        self.user = "aarav"
        self.dataset = {p["user_id"]: p for p in json.loads(DATA.read_text(encoding="utf-8"))["personas"]}
        self.lock = threading.RLock()
        self.open()

    # ------------------------------------------------------------ setup
    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.path)
        self.persona = PersonaStore(self.store)
        self.engine = Worklet2(self.persona, LocalModel.from_env())
        with self.store.lock, self.store.db:
            self.store.db.execute("CREATE TABLE IF NOT EXISTS demo_meta(key TEXT PRIMARY KEY, value TEXT)")
            self.store.db.execute("CREATE TABLE IF NOT EXISTS demo_events(event_id TEXT PRIMARY KEY, user_id TEXT, at_ms INTEGER, inputs TEXT, result TEXT, actual TEXT)")
        with self.store.lock, self.store.db:
            self.store.db.execute("CREATE TABLE IF NOT EXISTS demo_curve(id INTEGER PRIMARY KEY, user_id TEXT, ref TEXT, kind TEXT, activity TEXT, "
                                  "event_id TEXT, actual TEXT, probs TEXT)")
        if not self.meta("now"):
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

    def outcome_of(self, event_id):
        raw = self.meta(f"outcome:{self.user}:{event_id}")
        try:
            return json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            return {}

    def use(self, user):
        if user not in USERS:
            raise HTTPException(404, "no such user")
        self.user = user

    def seed(self):
        now = int(time.time() * 1000)
        now += (4 * HOUR + HOUR // 2 - now) % DAY          # the demo day starts at 10:00 in India
        for user in USERS:
            self.use(user)
            self.seed_user(now)
        self.use("aarav")
        self.set_meta("now", now)

    def seed_user(self, now):
        spec = {"subject_ref": self.user, "language": "English", "consent_scopes": SCOPES, "patterns": [], "preferences": [], "places": [], "facts": {},
                "episodes": [], "history": [list(row) for row in extra_calls(self.user)],
                "contacts": [{"contact_ref": r, "name": NAMES[self.user][r], "relationship": rel, "closeness": c, "tone": t, "preferred_channels": ["phone_call"],
                              **({"address_as": label.title()} if label in ("mom", "dad") else {})}
                             for r, label, _, rel, c, t, _ in ROLES]}
        load_persona(self.persona, spec, now)
        consent = self.persona.consents(self.user, ("learning",), now)[0]
        rels = {p[0]: (p[3], p[4]) for p in ROLES}

        def episode(memory_id, at, ref, activity, action, event_type, channel, source):
            self.persona.put_record(self.user, record(memory_id, "episode", {
                "episode_ref": memory_id, "event_ref": f"evt_{memory_id}", "occurred_at_unix_ms": at, "actual_user_action": action, "outcome_ref": f"out_{memory_id}",
                "context": {"event_type": event_type, "contact_ref": ref, "relationship": rels[ref][0], "activity": activity, "channel": channel}},
                consent=consent, at_ms=at, origin="synthetic", source=source),
                circle=1 if rels[ref][1] == "close" else 2, engagement=activity, persistence="single", strain="unknown")

        # Mom, friend, colleague and delivery partner: this user's own rows in data/personas_4_rich.json, moved to end yesterday.
        rows = self.dataset[self.user]["interactions"]
        when = [int(datetime.fromisoformat(r["timestamp"]).timestamp() * 1000) for r in rows]
        shift = now - DAY - max(when)
        back = {v: k for k, v in FROM_DATASET.items()}
        for n, (row, at) in enumerate(zip(rows, when), 1):
            episode(f"data_{self.user}_{n}", at + shift, back[row["relationship"]], DOING[row["activity"]], FROM_DATA[row["action"]],
                    "incoming_call", "phone_call", "personas_4_rich")
        n, total = 0, sum(m[3] for m in MESSAGES)
        for ref, engagement, action, times in MESSAGES:
            for _ in range(times):
                n += 1
                episode(f"msg_{self.user}_{n}", now - 30 * DAY + (n * 7 % total) * 30 * DAY // total, ref, engagement, action,
                        "incoming_message", "message", "persona_file")
        from .learn import rebuild_all
        rebuild_all(self.persona, self.user, now)
        for ref, label, *_ in ROLES:          # who each person is, in the evidence ledger
            self.ledger(f"rel_{ref}", now - 40 * DAY, NAMES[self.user][ref], label,
                        [(f"relationship_with_{ref[2:]}", label, "relationship", "explicit_user", 1)], "statement")

    def ledger(self, event_id, at_ms, name, label, claims, activity):
        event_id = f"{self.user}_{event_id}"
        self.store.ingest(Observation(
            event_id=event_id, user_id=self.user, recording_id=event_id, media_start_s=0, duration_s=1, activity=activity, consent=True, quality=1.0,
            recording_start=datetime.fromtimestamp(at_ms / 1000, timezone.utc), context={"relationship": label, "counterpart": name},
            channel="authenticated_user", claims=[Claim(predicate=p, value=v, memory_type=t, source_class=s, quality=q, quote=f"{p}: {v}")
                                                  for p, v, t, s, q in claims]), event_id)

    @property
    def now(self):
        return int(self.meta("now"))

    def tick(self, ms=HOUR):
        value = self.now + ms
        self.set_meta("now", value)
        return value

    # ------------------------------------------------------------ people
    def who(self, ref):
        for r, label, level, _, _, _, extra in ROLES:
            if r == ref:
                name = NAMES[self.user][r]
                words = set(re.findall(r"[a-z]+", name.lower())) - {"dr", "prof", "uncle", "aunty", "delivery"}
                if label in ("mom", "dad"):
                    words = set()                        # mom's own first name is not needed to find her
                return {"ref": r, "name": name, "label": label, "level": level, "saved": True, "spam": False,
                        "words": " ".join(sorted(words | set(extra.split())))}
        for r, name, label, level, spam, words in NUMBERS:
            if r == ref:
                return {"ref": r, "name": name, "label": label, "level": level, "saved": False, "spam": spam, "words": words}
        raise HTTPException(404, "no such person")

    def name_of(self, ref):
        try:
            return self.who(ref)["name"]
        except HTTPException:
            return ref or "unsaved number"

    def episodes(self, ref):
        """This person's history, from the same rows the predictor reads."""
        if ref in ("unknown", "spam", "scam"):
            circle = 3 if ref == "unknown" else 4
            rows = self.persona.rows(self.user, "record_type='episode' AND contact_ref IS NULL AND circle=?", (circle,))
        else:
            rows = self.persona.rows(self.user, "record_type='episode' AND contact_ref=?", (ref,))
        return [(r, json.loads(r["record"])["episode"]) for r in rows]

    def behaviour(self, ref):
        out = {}
        for row, ep in self.episodes(ref):
            key = (row["engagement"] or "unknown", ep["actual_user_action"])
            out[key] = out.get(key, 0) + 1
        return [{"activity": a, "action": b, "action_words": WORDS.get(b, b), "times": n} for (a, b), n in sorted(out.items(), key=lambda x: (x[0][0], -x[1]))]

    def state(self):
        people = []
        for row in [*ROLES, *NUMBERS]:
            p = self.who(row[0])
            p.pop("words")
            p["history"] = len(self.episodes(p["ref"]))
            people.append(p)
        with self.store.lock:
            events = [{"event_id": r["event_id"], "actual": r["actual"], **self.outcome_of(r["event_id"]), **json.loads(r["inputs"]),
                       "predicted": json.loads(r["result"])["predicted"]}
                      for r in self.store.db.execute("SELECT * FROM demo_events WHERE user_id=? ORDER BY at_ms DESC LIMIT 20", (self.user,))]
        model = self.engine.model
        return {"people": people, "user": self.user, "users": [{"id": k, "name": v, "label": self.dataset[k]["label"]} for k, v in USERS.items()], "saved": len(ROLES), "unsaved": len(NUMBERS), "events": events, "clock_ms": self.now,
                "levels": {k: {"label": v["label"], "handling": v["handling"]} for k, v in LEVEL_DEFS.items()},
                "database": str(self.path.resolve()), "model": f"small local model: {model.name}" if model else "small local model: off"}

    def day0(self):
        """What Day 0 / Day 1 would show before any personal history exists."""
        base = prior((1, "single", "meeting", "unknown"))
        actions = sorted(base.items(), key=lambda kv: (-kv[1], kv[0]))
        return {
            "options": day0_option_cards(),
            "recommended": "G",
            "recommended_note": "Start with C + B + F: 2-3 setup questions, a clearly labelled 'population prior - not personal yet' default, and first-action feedback. Call-history import (D) is opt-in later; real actions gradually outweigh the default.",
            "prior_example": {
                "context": "close contact, single call, user in a meeting, strain unknown",
                "label": "population prior - not personal yet",
                "source": "population prior trained on synthetic users; NOT this user's personal habit",
                "actions": [{"action": a, "words": WORDS.get(a, a), "p": round(v, 4)} for a, v in actions],
            },
            "setup_questions": [
                {"id": "meeting_response",
                 "question": "In a meeting, what do you usually do when a close contact calls?",
                 "answers": ["answer the call", "call back / message later", "decline", "let it ring"],
                 "actions": ["answer_call", "defer_call", "decline_call", "ignore_call"],
                 "stored_as": "explicit user statement (weight 8.0, not inferred)"},
                {"id": "sleep_policy",
                 "question": "When you are asleep and a family member calls, should I ever predict decline?",
                 "answers": ["yes, same as usual", "no, treat it as not seen", "only after 3 attempts"],
                 "stored_as": "user preference / policy, separate from learned habits"},
                {"id": "important_people",
                 "question": "Which people matter most on Day 0?",
                 "answers": ["mom/dad", "close friend", "choose contacts", "skip for now"],
                 "stored_as": "explicit relationship statements; unlisted callers stay unknown (L3)"},
            ],
            "learning_rules": [
                {"rule": "Normal action", "detail": "learn it straight away."},
                {"rule": "Unusual action against a strong habit",
                 "detail": f"hold it as short-term; count it only if it repeats within {UNUSUAL_HOLD_DAYS} days. If it never repeats, it stays out of the habit."},
                {"rule": "Repeats", "detail": "once the unusual action happens again within the window, count both cases."},
                {"rule": "Ask only when it keeps happening",
                 "detail": "after 3 repeats: 'You've declined Ravi 3 times. Has something changed?' Yes = new behaviour gets explicit priority; No = keep the old habit and treat these repeats as temporary; No answer = carry on the repeat rules and do not ask again soon."},
                {"rule": "Your own correction", "detail": "counts immediately as an explicit correction, with no waiting."},
                {"rule": "Strong habit starting value",
                 "detail": f"at least {STRONG_HABIT_MIN_CASES} past cases with the same action in {int(STRONG_HABIT_MIN_SHARE * 100)}% or more of them; tune on development data only."},
            ],
            "strong_habit_example": {
                "user": "Aarav", "person": "Dad", "activity": "free", "usual": "answer the call",
                "try": "Choose Aarav, Dad, call, free. Give 'decline' three times: first is held, second counts both, third asks 'You've declined Dad 3 times. Has something changed?'",
            },
            "worklet1": worklet1_policy(),
            "day1_policy": memory_policy(),
            "ask_window_days": ASK_WINDOW_DAYS,
            "more_outcomes": MORE_OUTCOMES,
        }

    def fresh_preview(self, activity="meeting", action=None):
        """Run a throwaway Day-1 profile with no history, optionally with one setup answer."""
        if activity not in ACTIVITIES:
            raise HTTPException(422, "activity is not valid")
        if action not in (None, "", *CALL_ACTIONS):
            raise HTTPException(422, "setup action is not valid")
        preference = None
        if action:
            preference = {"key": "day0_setup_response", "description": "explicit Day-0 setup answer",
                          "priority": "high", "preferred_action": ACTION_TO_PREFERRED[action],
                          "context": {"event_type": "incoming_call", "activity": activity}}
        now = self.now
        spec = {"subject_ref": "fresh", "language": "English", "consent_scopes": SCOPES, "patterns": [],
                "preferences": [preference] if preference else [], "places": [], "facts": {}, "episodes": [],
                "history": [], "contacts": []}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            store = Store(Path(folder) / "fresh.sqlite")
            try:
                persona = PersonaStore(store)
                load_persona(persona, spec, now, data_origin="synthetic")
                engine = Worklet2(persona)
                doc = handoff("fresh", now, contact="c_close", engagement=activity, hint=("friend", "user_declared"))
                decision = engine.process(doc, "fresh")["decision"]
                pred = decision["prediction"]
                ranked = [{"action": a["action"], "words": WORDS.get(a["action"], a["action"]), "p": a["p"]}
                          for a in pred["user_actions"]]
            finally:
                store.close()
        return {"activity": activity, "setup_action": action or None,
                "setup_words": WORDS.get(action) if action else None,
                "stored_as": "explicit user statement (weight 8.0)" if action else None,
                "status": pred["action_status"], "ranked": ranked,
                "predicted": ranked[0]["action"] if ranked else None,
                "predicted_words": ranked[0]["words"] if ranked else None,
                "abstention": pred["abstention_reason"],
                "note": "Throwaway fresh profile; no seeded history, no persistence. The prior is from synthetic users."}

    # ------------------------------------------------------------ memory
    def memory(self):
        now, items = self.now, []
        level_of = {p["ref"]: p for p in (self.who(r[0]) for r in [*ROLES, *NUMBERS])}
        by_name = {p["name"].lower(): p for p in level_of.values()}

        def add(term, ref, kind, text, source, confidence, approval, anomaly=False, expires=None):
            p = level_of.get(ref)
            items.append({"term": term, "ref": ref, "person": p["name"] if p else "General", "level": p["level"] if p else None, "kind": kind, "text": text,
                          "source": source, "confidence": confidence, "approval": approval, "anomaly": anomaly, "expires_ms": expires})

        with self.store.lock:
            calls = self.store.db.execute("SELECT * FROM w2_calls WHERE subject_ref=? AND started_ms>? ORDER BY started_ms DESC",
                                          (self.user, now - SHORT_TERM_MS)).fetchall()
            done = {r["event_id"]: r["actual"] for r in self.store.db.execute("SELECT event_id, actual FROM demo_events WHERE user_id=?", (self.user,))}
        for c in calls:
            did = done.get(c["event_id"])
            outcome = self.outcome_of(c["event_id"])
            text = "incoming call; " + (f"you did: {WORDS.get(did, did)}" if did else "you have not said what you did")
            if outcome.get("not_seen"):
                text = "incoming call; you did not see it (kept out of the habit)"
            elif outcome.get("detail"):
                text += f" ({outcome['detail'].replace('_', ' ')})"
            add("temporary", c["contact_ref"] or "unknown", "recent call", text,
                "phone", c["confidence"], "not needed", expires=c["started_ms"] + SHORT_TERM_MS)
        with self.store.lock:
            texts = self.store.db.execute("SELECT * FROM demo_events WHERE user_id=? AND at_ms>?", (self.user, now - SHORT_TERM_MS)).fetchall()
        for t in texts:
            params = json.loads(t["inputs"])
            if params["kind"] == "message":
                outcome = self.outcome_of(t["event_id"])
                text = "incoming message; " + (f"you did: {WORDS[t['actual']]}" if t["actual"] else "you have not said what you did")
                if outcome.get("not_seen"):
                    text = "incoming message; you did not see it (kept out of the habit)"
                elif outcome.get("detail"):
                    text += f" ({outcome['detail'].replace('_', ' ')})"
                add("temporary", params["ref"], "recent message", text,
                    "phone", None, "not needed", expires=t["at_ms"] + SHORT_TERM_MS)
        with self.store.lock:
            held = self.store.db.execute("SELECT * FROM w2_held WHERE subject_ref=? AND expires_ms>? ORDER BY at_ms DESC",
                                         (self.user, now)).fetchall()
        for h in held:
            ref = h["contact_ref"] or ("unknown" if h["circle"] == 3 else "spam" if h["circle"] == 4 else "unknown")
            add("temporary", ref, "held short-term (unusual action)",
                f"{WORDS.get(h['action'], h['action'])}; only counted if repeated by " + datetime.fromtimestamp(h["expires_ms"] / 1000, timezone.utc).strftime("%d %b %Y"),
                "strong-habit guard", None, "waiting for repeat", expires=h["expires_ms"])
        for r in self.persona.rows(self.user, order="record_type, at_ms DESC"):
            rec = json.loads(r["record"])
            kind, body = rec["record_type"], rec[rec["record_type"]]
            ref = r["contact_ref"] or ((body.get("context") or {}).get("contact_ref"))
            if not ref and r["circle"] in (3, 4) and kind == "episode":
                ref = "unknown" if r["circle"] == 3 else "spam"
            activity = (body.get("context") or {}).get("activity") or r["engagement"]
            confidence = None
            if kind == "episode":
                text = f"{(activity or 'unknown')}: you chose to {WORDS.get(body['actual_user_action'], body['actual_user_action'])}"
            elif kind == "behavior_pattern":
                text = (f"habit{' while ' + activity if activity else ''}: {WORDS.get(body['action'], body['action'])} "
                        f"({body['support_count']} time(s), weight {body['observed_frequency']:.0%})")
                confidence = body["observed_frequency"]
            elif kind == "relationship":
                p = level_of.get(ref)
                text = f"{p['label'] if p else body['relationship']} ({body.get('closeness')} tie)"
            elif kind == "communication_profile":
                text = f"usual tone: {body['tone']}, {body['preferred_length']}"
            elif kind == "historical_interaction_stats":
                text = f"{body['total_interactions']} interactions; ignored or declined {body['dismissed_count']} of last {body['dismiss_sample_count']}"
            else:
                text = json.dumps(body)[:160]
            add("permanent", ref, kind.replace("_", " "), text, rec["provenance"]["origin"], confidence, rec["review"]["status"])
        block = build_memory_block(self.store, self.user, *LEDGER, as_of=datetime.fromtimestamp(now / 1000, timezone.utc), owner=True)
        for m in block["memories"]:
            name = str(m.get("relationship_contact") or m.get("counterpart") or "").replace("contact:", "").replace("_", " ").lower()
            p = by_name.get(name)
            term = "permanent" if m["tier"] == "long_term" and m.get("approval_status") == "approved" else "temporary"
            detectors = m.get("source_class") or "ledger"
            add(term, p["ref"] if p else None, f"ledger {m['record_type']}", str(m.get("summary") or m.get("statement")), detectors,
                m.get("confidence"), m.get("approval_status") or m.get("review_status"), bool(m.get("anomaly")))
        levels = [{k: s.get(k) for k in ("relationship", "contact", "level", "effective_level", "anomaly", "recommended_handling")}
                  for s in block.get("relationship_levels", [])]
        for i in items:
            if i["person"] == "General":
                i["person"] = "All callers like this"
        return {"items": items, "ledger_levels": levels}

    # ------------------------------------------------------------ understanding typed text
    def understand(self, text):
        t = " " + re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()) + " "
        words = set(t.split())
        scored = []
        for row in [*ROLES, *NUMBERS]:
            p = self.who(row[0])
            score = len(words & set(p["words"].split()))
            if score:
                scored.append((score, p))
        best = max((s for s, _ in scored), default=0)
        matches = [p for s, p in scored if s == best]
        kind = "message" if words & {"message", "messaged", "text", "texted", "whatsapp", "notification", "msg"} else "call"
        activity = next((a for a, keys in (("meeting", {"meeting", "class", "lecture"}), ("driving", {"driving", "drive"}), ("sleeping", {"sleeping", "asleep", "sleep"}),
                                            ("busy", {"busy", "working", "studying", "coding"}), ("free", {"free", "relaxing", "idle"})) if words & keys), None)
        found = re.search(r" (\d) (?:times|calls)| (twice|thrice) ", t)
        attempts = int(found.group(1)) if found and found.group(1) else {"twice": 2, "thrice": 3}.get(found.group(2) if found else "", 1)
        return {"matches": [{"ref": p["ref"], "name": p["name"], "label": p["label"], "level": p["level"]} for p in matches],
                "status": "resolved" if len(matches) == 1 else "ambiguous" if matches else "not found",
                "kind": kind, "activity": activity, "attempts": attempts}

    # ------------------------------------------------------------ one event through the pipeline
    def run(self, engine, params, at):
        p = self.who(params["ref"])
        kind, activity = params["kind"], params["activity"]
        doc = handoff(self.user, at, contact=p["ref"] if p["saved"] else None, engagement=activity, spam=p["spam"],
                      stress=params.get("stress"), repeat=params["attempts"], repeat_window_s=40 * (params["attempts"] - 1),
                      screen_state=params.get("screen_state"), foreground_app=params.get("foreground_app"))
        if kind == "message":
            t = doc["trigger_event"]
            t.update(event_type="incoming_message", channel="message")
            obs = doc["observations"][0]
            obs.pop("call_event")
            obs["source"] = {"kind": "SOURCE_KIND_OPERATING_SYSTEM", "source_id": "messages", "device_ref": "phone_1"}
            obs["notification"] = {"notification_ref": f"n_{at}", "category": "NOTIFICATION_CATEGORY_MESSAGE", "lifecycle": "NOTIFICATION_LIFECYCLE_POSTED", "source_app": {"package_name": "demo.messages"},
                                   "posted_at_unix_ms": at, "sender_identity": t["sender"]}
        return engine.process(doc, self.user)["decision"]

    def view(self, params, result, p):
        pred = result["prediction"]
        ranked = [{"action": a["action"], "words": WORDS.get(a["action"], a["action"]), "p": a["p"]} for a in pred["user_actions"]]
        retrieved = []
        for i in result["retrieved_memory"]["items"]:
            body = i[i["record_type"]]
            if i["record_type"] == "behavior_pattern":
                c = body["context"]
                text = f"{WORDS.get(body['action'], body['action'])}: {body['support_count']} time(s) ({c.get('activity', 'any time')})"
            elif i["record_type"] == "episode":
                text = f"{body['context'].get('activity', 'unknown')}: {WORDS.get(body['actual_user_action'], body['actual_user_action'])}"
            else:
                text = ", ".join(f"{k}: {v}" for k, v in body.items() if isinstance(v, (str, int, float)) and not k.endswith(("_ref", "_ms")))
            about = self.persona.rows(self.user, "memory_id=?", (i["memory_id"],))
            owner = about[0]["contact_ref"] if about else None
            retrieved.append({"about": self.name_of(owner) if owner else "all callers like this", "type": i["record_type"].replace("_", " "), "text": text, "score": i["relevance_score"], "used": i["memory_id"] in pred["support"]["memory_ids"],
                              "id": i["memory_id"]})
        block = result["memory_block"]
        return {"contact": {"name": p["name"], "label": p["label"], "level": p["level"], "saved": p["saved"], "handling": LEVEL_DEFS[p["level"]]["handling"]},
                "memory_level": block["relationship_level"], "anomaly": block["anomaly"],
                "predicted": ranked[0]["action"] if ranked else None, "predicted_words": ranked[0]["words"] if ranked else None, "ranked": ranked,
                "confidence": pred["action_confidence"]["value"], "abstention": pred["abstention_reason"], "retrieved": retrieved,
                "behaviour": self.behaviour(p["ref"]), "situation": result["claim"]["claim"], "urgency": result["appraisal"]["claim"]["urgency"],
                "advice": result["claim"]["advisory"]["suggested_action"], "model_note": result.get("model_note"),
                "w1_inputs": {k: params.get(k) for k in ("stress_checkin", "screen_state", "foreground_app") if params.get(k) not in (None, "")},
                "authorization": "not_determined_by_memory",
                "actions": [{"action": a, "words": WORDS[a]} for a in EVENT_ACTIONS[params["kind"]]]}

    def check(self, body):
        try:
            params = {"ref": str(body["ref"]), "kind": str(body.get("kind", "call")), "activity": str(body.get("activity", "free")),
                      "attempts": int(body.get("attempts", 1))}
        except (KeyError, TypeError, ValueError):
            raise HTTPException(422, "need ref, kind, activity, attempts") from None
        if params["kind"] not in EVENT_ACTIONS or params["activity"] not in ACTIVITIES or not 1 <= params["attempts"] <= 9:
            raise HTTPException(422, "kind, activity or attempts is not valid")
        if body.get("stress") not in (None, ""):
            try:
                checkin = float(body["stress"])
            except (TypeError, ValueError):
                raise HTTPException(422, "stress must be a check-in score from 1 to 5") from None
            if not 1 <= checkin <= 5:
                raise HTTPException(422, "stress must be a check-in score from 1 to 5")
            params["stress_checkin"] = checkin
            params["stress"] = round((checkin - 1) / 4, 4)      # Worklet 1 / handoff scale is 0..1
        screen = str(body.get("screen_state") or "")
        if screen:
            if screen not in ("on", "off", "locked", "unknown"):
                raise HTTPException(422, "screen_state is not valid")
            params["screen_state"] = screen
        app = str(body.get("foreground_app") or "").strip()[:80]
        if app:
            params["foreground_app"] = app
        self.who(params["ref"])
        return params

    def event(self, params):
        at = self.tick()
        result = self.view(params, self.run(self.engine, params, at), self.who(params["ref"]))
        with self.store.lock:
            row = self.store.db.execute("SELECT event_id FROM w2_decisions WHERE subject_ref=? ORDER BY created_ms DESC LIMIT 1", (self.user,)).fetchone()
            previous = None
            for r in self.store.db.execute("SELECT inputs, result, actual FROM demo_events WHERE user_id=? ORDER BY at_ms DESC", (self.user,)):
                if json.loads(r["inputs"]) == params:
                    old = json.loads(r["result"])
                    previous = {"ranked": old["ranked"], "predicted_words": old["predicted_words"], "actual": r["actual"]}
                    break
        result["event_id"] = row["event_id"]
        with self.store.lock, self.store.db:
            self.store.db.execute("INSERT INTO demo_events VALUES(?,?,?,?,?,NULL)", (row["event_id"], self.user, at, json.dumps(params), json.dumps(result)))
        return result | {"previous": previous, "curve": self.curve(params)}

    def preview(self, params):
        """What the same event would predict right now, run on a throwaway copy so nothing is stored."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            copy = Store(Path(folder) / "preview.sqlite")
            try:
                with self.store.lock:
                    self.store.db.backup(copy.db)
                pred = self.run(Worklet2(PersonaStore(copy)), params, self.now + HOUR)["prediction"]
            finally:
                copy.close()
        return {a["action"]: a["p"] for a in pred["user_actions"]}

    def habits(self, params):
        counts = {}
        for row, ep in self.episodes(params["ref"]):
            if row["engagement"] == params["activity"] and ep["actual_user_action"] in EVENT_ACTIONS[params["kind"]]:
                counts[ep["actual_user_action"]] = counts.get(ep["actual_user_action"], 0) + 1
        return counts

    def curve(self, params):
        """The chance of each action after every time the user said what they did, for one person and activity."""
        with self.store.lock:
            rows = self.store.db.execute("SELECT actual, probs FROM demo_curve WHERE user_id=? AND ref=? AND kind=? AND activity=? ORDER BY id",
                                         (self.user, params["ref"], params["kind"], params["activity"])).fetchall()
        return {"who": self.name_of(params["ref"]), "activity": params["activity"],
                "series": [{"action": a, "words": WORDS[a], "p": [json.loads(r["probs"]).get(a) for r in rows]} for a in EVENT_ACTIONS[params["kind"]]],
                "told": [WORDS.get(r["actual"]) for r in rows]}

    DETAILS = {"", "answered_short", "answered_long", "called_back_fast", "called_back_slow", "messaged_caller",
               "no_action", "notification_opened", "notification_dismissed", "notification_snoozed"}

    def feedback(self, event_id, action, *, seen=True, correction=False, detail=""):
        detail = str(detail or "")
        if detail not in self.DETAILS:
            raise HTTPException(422, "detail is not a recognised observed outcome detail")
        with self.store.lock:
            row = self.store.db.execute("SELECT * FROM demo_events WHERE event_id=? AND user_id=?", (event_id, self.user)).fetchone()
        if not row:
            raise HTTPException(404, "event not found")
        params, result = json.loads(row["inputs"]), json.loads(row["result"])
        if action not in EVENT_ACTIONS[params["kind"]]:
            raise HTTPException(422, "that action does not fit this event")
        before_p, before_h = self.preview(params), self.habits(params)
        if not seen:
            # A call/message the user did not see must not train "ignoring someone".
            self.set_meta(f"outcome:{self.user}:{event_id}", json.dumps({"seen": False, "not_seen": True, "detail": "not_seen"}))
            return {"curve": self.curve(params), "same": None, "predicted_words": result["predicted_words"],
                    "actual_words": "not seen", "detail": "not_seen", "learned": False, "not_seen": True,
                    "activity": params["activity"], "who": self.name_of(params["ref"]),
                    "rows": [{"words": WORDS[a], "times_before": before_h.get(a, 0), "times_after": before_h.get(a, 0),
                              "p_before": before_p.get(a), "p_after": before_p.get(a)} for a in EVENT_ACTIONS[params["kind"]]],
                    "top_before": WORDS.get(max(before_p, key=before_p.get) if before_p else None),
                    "top_after": WORDS.get(max(before_p, key=before_p.get) if before_p else None),
                    "reason": "not seen: kept out of the habit; no action was learned",
                    "authorization": "not_determined_by_memory"}
        learned = self.engine.record_action(self.user, event_id, action, self.tick(1000), correction=correction)
        if learned.get("held"):
            after_p, after_h = before_p, before_h
        else:
            with self.store.lock, self.store.db:
                self.store.db.execute("UPDATE demo_events SET actual=? WHERE event_id=?", (action, event_id))
            after_p, after_h = self.preview(params), self.habits(params)
        key = (self.user, params["ref"], params["kind"], params["activity"])
        add = "INSERT INTO demo_curve(user_id,ref,kind,activity,event_id,actual,probs) VALUES(?,?,?,?,?,?,?)"
        if not learned.get("held"):
            with self.store.lock, self.store.db:
                self.store.db.execute("DELETE FROM demo_curve WHERE event_id=? AND actual IS NOT NULL", (event_id,))   # answering again replaces
                if not self.store.db.execute("SELECT 1 FROM demo_curve WHERE user_id=? AND ref=? AND kind=? AND activity=?", key).fetchone():
                    self.store.db.execute(add, (*key, event_id, None, json.dumps(before_p)))
                self.store.db.execute(add, (*key, event_id, action, json.dumps(after_p)))
        names = EVENT_ACTIONS[params["kind"]]
        top = lambda p: max(p, key=p.get) if p else None
        self.set_meta(f"outcome:{self.user}:{event_id}", json.dumps({"seen": True, "detail": detail or None}))
        ask = None
        if learned.get("held") or learned.get("promoted_from_hold"):
            ask = self.ask_prompt(params["ref"], action, engagement=params["activity"])
        return {"curve": self.curve(params), "same": None if result["predicted"] is None else result["predicted"] == action, "predicted_words": result["predicted_words"],
                "actual_words": WORDS[action], "detail": detail or None, "learned": learned["learned"], "held": bool(learned.get("held")),
                "held_until_days": learned.get("held_days"), "promoted_from_hold": learned.get("promoted_from_hold"),
                "reason": learned.get("reason"), "ask_user": ask, "activity": params["activity"], "who": self.name_of(params["ref"]),
                "rows": [{"words": WORDS[a], "times_before": before_h.get(a, 0), "times_after": after_h.get(a, 0),
                          "p_before": before_p.get(a), "p_after": after_p.get(a)} for a in names],
                "top_before": WORDS.get(top(before_p)), "top_after": WORDS.get(top(after_p)),
                "authorization": "not_determined_by_memory"}

    def ask_prompt(self, ref, action, engagement=None):
        """Ask only when the same unusual action keeps happening; not if already answered recently."""
        with self.store.lock:
            if self.store.db.execute("SELECT 1 FROM demo_meta WHERE key=?", (f"ask:{self.user}:{ref}:{action}",)).fetchone():
                return None
            rows = self.store.db.execute(
                "SELECT f.document, d.contact_ref, d.scenario FROM w2_feedback f JOIN w2_decisions d "
                "ON d.subject_ref=f.subject_ref AND d.event_id=f.event_id "
                "WHERE f.subject_ref=? AND f.status='eligible'", (self.user,)).fetchall()
            count = 0
            since = self.now - ASK_WINDOW_MS
            for row in rows:
                if row["contact_ref"] != ref:
                    continue
                doc = json.loads(row["document"])
                if doc.get("actual_user_action") != action:
                    continue
                if engagement and json.loads(row["scenario"]).get("engagement") != engagement:
                    continue
                if (doc.get("observed_at_unix_ms") or 0) >= since:
                    count += 1
        return change_prompt(self.name_of(ref), action, count)

    def answer_ask(self, ref, action, answer, activity=None, kind="call"):
        if answer not in ("yes", "no", "no_answer"):
            raise HTTPException(422, "answer must be yes, no or no_answer")
        if action not in CALL_ACTIONS + MESSAGE_ACTIONS:
            raise HTTPException(422, "action is not valid")
        if activity is not None and activity not in ACTIVITIES:
            raise HTTPException(422, "activity is not valid")
        self.set_meta(f"ask:{self.user}:{ref}:{action}", json.dumps({"answer": answer, "at_ms": self.now}))
        effect = None
        if answer == "yes":
            promoted = learn.promote_held(self.persona, self.user, ref, action, self.now, engagement=activity)
            # New behaviour gets explicit priority as a stated preference, in addition to counting held cases.
            consent = next(iter(self.persona.consents(self.user, ("learning",), self.now)), None)
            preferred = ACTION_TO_PREFERRED.get(action)
            if consent and preferred:
                context = {"event_type": "incoming_call" if kind == "call" else "incoming_message",
                           "contact_ref": ref}
                if activity:
                    context["activity"] = activity
                self.persona.put_record(self.user, record(
                    f"pref_ask_{short_hash(self.user, ref, action, self.now)}", "value_preference",
                    {"preference_key": f"changed_behaviour_{ref}", "description": "user confirmed a change after repeated prompt",
                     "priority": "high", "preferred_action": preferred, "context": context},
                    consent=consent, at_ms=self.now, origin="user_declared", source="ask_user"))
            effect = promoted
        elif answer == "no":
            effect = learn.reject_unusual(self.persona, self.user, ref, action, self.now - ASK_WINDOW_MS, self.now,
                                          engagement=activity)
        return {"recorded": True, "answer": answer, "effect": effect,
                "meaning": {"yes": "new behaviour has priority",
                            "no": "keep the old habit and treat these repeats as temporary",
                            "no_answer": "carry on the repeat rules and do not ask again soon"}[answer]}

    def incident(self, ref):
        """One bad day, told to the ledger memory. It must stay temporary and change no level."""
        p = self.who(ref)
        if not p["saved"]:
            raise HTTPException(422, "choose a saved person")
        params = {"ref": ref, "kind": "call", "activity": "free", "attempts": 1}
        before = self.preview(params)
        at = self.tick(1000)
        self.ledger(f"incident_{short_hash(ref, at)}", at, p["name"], p["label"],
                    [("conflict_with_" + p["label"], f"fight with {p['name']}", "episodic", "explicit_user", 1),
                     ("call_action_" + p["label"], "decline", "behavioural", "user_action", 0.9)], "call")
        return {"who": p["name"], "level": p["level"], "before": before, "after": self.preview(params)}


def create_demo_app(db=None):
    demo = Demo(db or Path("runtime") / "mentor_demo_4users.sqlite")
    app = FastAPI(title="PRISM mentor demo")
    app.state.demo = demo
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    def locked(user, fn, *args):
        with demo.lock:
            demo.use(str(user))
            return fn(*args)

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    @app.get("/api/state")
    def state(user_id: str = "aarav"):
        return locked(user_id, demo.state)

    @app.get("/api/memory")
    def memory(user_id: str = "aarav"):
        return locked(user_id, demo.memory)

    @app.post("/api/understand")
    def understand(body: dict = Body(...)):
        return locked(body.get("user_id", "aarav"), demo.understand, str(body.get("text", ""))[:400])

    @app.post("/api/event")
    def event(body: dict = Body(...)):
        return locked(body.get("user_id", "aarav"), lambda: demo.event(demo.check(body)))

    @app.post("/api/feedback")
    def feedback(body: dict = Body(...)):
        return locked(body.get("user_id", "aarav"), lambda: demo.feedback(
            str(body.get("event_id")), str(body.get("action")), seen=bool(body.get("seen", True)),
            correction=bool(body.get("correction", False)), detail=str(body.get("detail", ""))))

    @app.post("/api/incident")
    def incident(body: dict = Body(...)):
        return locked(body.get("user_id", "aarav"), demo.incident, str(body.get("ref")))

    @app.get("/api/day0")
    def day0(user_id: str = "aarav"):
        return locked(user_id, demo.day0)

    @app.post("/api/day0/preview")
    def day0_preview(body: dict = Body(...)):
        return locked(body.get("user_id", "aarav"), demo.fresh_preview,
                      str(body.get("activity", "meeting")), body.get("action") or None)

    @app.post("/api/ask")
    def ask(body: dict = Body(...)):
        activity = body.get("activity")
        return locked(body.get("user_id", "aarav"), demo.answer_ask, str(body.get("ref")), str(body.get("action")),
                      str(body.get("answer")), None if activity in (None, "") else str(activity), str(body.get("kind", "call")))

    @app.post("/api/reset")
    def reset(body: dict = Body(...)):          # a JSON body, so another web page cannot trigger it
        locked("aarav", demo.reset)
        return {"ok": True}

    return app


def main():
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser(description="PRISM mentor demo")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default="runtime/mentor_demo_4users.sqlite")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app = create_demo_app(a.db)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Mentor demo: {url}   (database: {Path(a.db).resolve()})   Ctrl+C to stop")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
