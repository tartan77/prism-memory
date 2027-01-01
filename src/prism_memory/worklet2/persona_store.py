"""Persona memory v1.2 on SQLite, in the same database file as the evidence ledger.

Short term: `w2_calls`, the last few days of call and message activity (repeat calls, a call in progress).
Long term: `w2_records`, reviewed persona_memory records with consent, validity and provenance.
Names never enter a record. They stay in `w2_names`, on the device, for lookup only.
"""
from __future__ import annotations
import difflib
import hashlib
import json
import math
import re
import secrets
import unicodedata
from . import contracts

DAY = 86_400_000
SHORT_TERM_MS = 3 * DAY
MAX_CALL_MS = 4 * 3_600_000          # an "answered" call with no end event is ignored after this
MAX_EPISODES_PER_CONTACT = 200       # older ones carry almost no weight after decay
LEARNED = "learned"                  # source_ref prefix for records this module writes itself

DDL = """
CREATE TABLE IF NOT EXISTS w2_subjects(subject_ref TEXT PRIMARY KEY, data_origin TEXT NOT NULL, as_of_ms INTEGER NOT NULL,
  auto_learn INTEGER NOT NULL DEFAULT 0, salt TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS w2_consents(subject_ref TEXT, consent_ref TEXT, status TEXT, scopes TEXT, granted_ms INTEGER,
  expires_ms INTEGER, revoked_ms INTEGER, PRIMARY KEY(subject_ref, consent_ref));
CREATE TABLE IF NOT EXISTS w2_records(subject_ref TEXT, memory_id TEXT, record_type TEXT, contact_ref TEXT, relationship TEXT,
  engagement TEXT, circle INTEGER, persistence TEXT, strain TEXT, created_ms INTEGER, valid_from_ms INTEGER, valid_until_ms INTEGER, at_ms INTEGER,
  consent_ref TEXT, review_status TEXT, n_eff REAL, source_ref TEXT, record TEXT, PRIMARY KEY(subject_ref, memory_id));
CREATE INDEX IF NOT EXISTS w2_records_contact ON w2_records(subject_ref, record_type, contact_ref, at_ms);
CREATE INDEX IF NOT EXISTS w2_records_circle ON w2_records(subject_ref, record_type, circle, engagement, at_ms);
CREATE TABLE IF NOT EXISTS w2_calls(subject_ref TEXT, call_ref TEXT, event_id TEXT, contact_ref TEXT, direction TEXT,
  lifecycle TEXT, started_ms INTEGER, updated_ms INTEGER, confidence REAL, response TEXT,
  duration_ms INTEGER, answered_ms INTEGER, ended_ms INTEGER, earlier_calls_24h INTEGER, earlier_missed_24h INTEGER,
  time_to_response_ms INTEGER, detection_source TEXT, PRIMARY KEY(subject_ref, call_ref));
CREATE INDEX IF NOT EXISTS w2_calls_contact ON w2_calls(subject_ref, contact_ref, started_ms);
CREATE TABLE IF NOT EXISTS w2_decisions(subject_ref TEXT, event_id TEXT, payload_hash TEXT, call_ref TEXT, contact_ref TEXT,
  created_ms INTEGER, prediction_id TEXT, claim_id TEXT, memory_ids TEXT, scenario TEXT, trace TEXT,
  PRIMARY KEY(subject_ref, event_id));
CREATE INDEX IF NOT EXISTS w2_decisions_call ON w2_decisions(subject_ref, call_ref);
CREATE TABLE IF NOT EXISTS w2_feedback(subject_ref TEXT, feedback_id TEXT, event_id TEXT, status TEXT, episode_id TEXT,
  document TEXT, PRIMARY KEY(subject_ref, feedback_id));
CREATE TABLE IF NOT EXISTS w2_outcomes(subject_ref TEXT, what TEXT, circle INTEGER, occurred INTEGER, at_ms INTEGER,
  event_id TEXT, contact_ref TEXT, PRIMARY KEY(subject_ref, event_id, what));
CREATE TABLE IF NOT EXISTS w2_labels(subject_ref TEXT, event_id TEXT, status TEXT, reviewer_ref TEXT, reviewed_ms INTEGER, target TEXT,
  PRIMARY KEY(subject_ref, event_id));
CREATE TABLE IF NOT EXISTS w2_names(subject_ref TEXT, contact_ref TEXT, name TEXT, norm TEXT, address_as TEXT,
  PRIMARY KEY(subject_ref, contact_ref));
CREATE TABLE IF NOT EXISTS w2_replies(subject_ref TEXT, reply_id TEXT, contact_ref TEXT, circle INTEGER, engagement TEXT,
  text TEXT, at_ms INTEGER, PRIMARY KEY(subject_ref, reply_id));
CREATE TABLE IF NOT EXISTS w2_deletions(subject_ref TEXT, receipt_id TEXT, at_ms INTEGER, what TEXT, counts TEXT,
  PRIMARY KEY(subject_ref, receipt_id));
CREATE TABLE IF NOT EXISTS w2_erased(subject_ref TEXT, ref_hash TEXT, PRIMARY KEY(subject_ref, ref_hash));
CREATE TABLE IF NOT EXISTS w2_held(subject_ref TEXT, feedback_id TEXT, event_id TEXT, contact_ref TEXT, circle INTEGER,
  engagement TEXT, action TEXT, at_ms INTEGER, expires_ms INTEGER, document TEXT, PRIMARY KEY(subject_ref, feedback_id));
CREATE INDEX IF NOT EXISTS w2_held_context ON w2_held(subject_ref, contact_ref, action, expires_ms);
CREATE TABLE IF NOT EXISTS w2_asks(subject_ref TEXT, contact_ref TEXT, action TEXT, asked_ms INTEGER, answer TEXT,
  answered_ms INTEGER, PRIMARY KEY(subject_ref, contact_ref, action));
CREATE TABLE IF NOT EXISTS w2_unusual(subject_ref TEXT, contact_ref TEXT, action TEXT, at_ms INTEGER);
""" 


def dumps(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


def short_hash(*parts, n=16):
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:n]


def norm_name(name):
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", text)).strip()   # "Ashok_2" and "Ashok 3" -> "ashok"


def payload(record):
    return record[record["record_type"]]


def _contact(record):
    p = payload(record)
    return p.get("contact_ref") or (p.get("context") or {}).get("contact_ref")


class PersonaStore:
    def __init__(self, store):
        self.store, self.lock, self.db = store, store.lock, store.db
        with self.lock:
            self.db.executescript(DDL)
            existing = {r[1] for r in self.db.execute("PRAGMA table_info(w2_calls)")}
            for name, kind in (("duration_ms", "INTEGER"), ("answered_ms", "INTEGER"), ("ended_ms", "INTEGER"),
                               ("earlier_calls_24h", "INTEGER"), ("earlier_missed_24h", "INTEGER"),
                               ("time_to_response_ms", "INTEGER"), ("detection_source", "TEXT")):
                if name not in existing:
                    self.db.execute(f"ALTER TABLE w2_calls ADD COLUMN {name} {kind}")
            self.db.commit()
        # A saved decision may quote a ledger memory; erasing that memory must remove the decision too.
        store.on_erase.append(lambda user, memory_ids: self._drop_traces(user, set(memory_ids)))

    # -------------------------------------------------------------- subjects and consent
    def create_subject(self, subject, *, now_ms, data_origin="real", scopes=(), consent_ref=None, auto_learn=False):
        """Memory exists only for a subject with a recorded consent."""
        with self.lock, self.db:
            self.db.execute("INSERT INTO w2_subjects VALUES(?,?,?,?,?) ON CONFLICT(subject_ref) DO UPDATE SET auto_learn=excluded.auto_learn",
                            (subject, data_origin, now_ms, int(auto_learn), secrets.token_hex(16)))
            ref = consent_ref or f"consent_{subject}"[:128]
            self.db.execute("INSERT OR REPLACE INTO w2_consents VALUES(?,?,?,?,?,?,?)",
                            (subject, ref, "active", dumps(sorted(scopes)), now_ms, None, None))
        return ref

    def subject(self, subject):
        with self.lock:
            return self.db.execute("SELECT * FROM w2_subjects WHERE subject_ref=?", (subject,)).fetchone()

    def revoke_consent(self, subject, consent_ref, now_ms):
        with self.lock, self.db:
            cur = self.db.execute("UPDATE w2_consents SET status='revoked', revoked_ms=? WHERE subject_ref=? AND consent_ref=?",
                                  (now_ms, subject, consent_ref))
            return cur.rowcount == 1

    def consents(self, subject, scopes, at_ms):
        """Consent refs that are active at `at_ms` and cover every scope asked for."""
        out = []
        with self.lock:
            for c in self.db.execute("SELECT * FROM w2_consents WHERE subject_ref=? ORDER BY granted_ms DESC", (subject,)):
                if c["status"] == "active" and (c["expires_ms"] is None or c["expires_ms"] > at_ms) \
                        and c["granted_ms"] <= at_ms and set(scopes) <= set(json.loads(c["scopes"])):
                    out.append(c["consent_ref"])
        return out

    # -------------------------------------------------------------- long-term records
    def put_record(self, subject, record, *, circle=None, engagement=None, persistence=None, strain=None, n_eff=None, at_ms=None):
        contracts.check("persona_memory", record, "MemoryRecord")
        self._insert(subject, record, circle, engagement, persistence, strain, n_eff, at_ms)

    def _insert(self, subject, record, circle=None, engagement=None, persistence=None, strain=None, n_eff=None, at_ms=None):
        p = payload(record)
        contact = _contact(record)
        if contact and self.is_erased(subject, contact):
            raise PermissionError("this contact was erased")
        rel = p.get("relationship") or (p.get("context") or {}).get("relationship")
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO w2_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                subject, record["memory_id"], record["record_type"], contact, rel, engagement, circle, persistence, strain,
                record["created_at_unix_ms"], record["valid_from_unix_ms"], record.get("valid_until_unix_ms"),
                at_ms or p.get("occurred_at_unix_ms") or p.get("window_end_unix_ms") or record["created_at_unix_ms"],
                record["consent_ref"], record["review"]["status"], n_eff, record["provenance"]["source_ref"], dumps(record)))

    def rows(self, subject, where="", args=(), order="at_ms DESC", limit=None):
        sql = "SELECT * FROM w2_records WHERE subject_ref=? " + (f"AND {where} " if where else "") + f"ORDER BY {order}, memory_id"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self.lock:
            return self.db.execute(sql, (subject, *args)).fetchall()

    def relationship(self, subject, contact, at_ms, consents):
        if not contact or not consents:
            return None
        marks = ",".join("?" * len(consents))
        rows = self.rows(subject, "record_type='relationship' AND contact_ref=? AND review_status='approved' AND valid_from_ms<=? "
                         f"AND (valid_until_ms IS NULL OR valid_until_ms>?) AND consent_ref IN ({marks})",
                         (contact, at_ms, at_ms, *consents), limit=1)
        return rows[0] if rows else None

    def review(self, subject, memory_id, approve, reviewer, now_ms):
        with self.lock, self.db:
            row = self.db.execute("SELECT record FROM w2_records WHERE subject_ref=? AND memory_id=?", (subject, memory_id)).fetchone()
            if not row:
                raise KeyError("memory not found")
            rec = json.loads(row["record"])
            rec["review"] = {"status": "approved" if approve else "rejected", "reviewed_at_unix_ms": now_ms,
                             "reviewer_ref": reviewer, "review_ref": f"rev_{short_hash(memory_id, now_ms)}"}
            contracts.check("persona_memory", rec, "MemoryRecord")
            self.db.execute("UPDATE w2_records SET review_status=?, record=? WHERE subject_ref=? AND memory_id=?",
                            (rec["review"]["status"], dumps(rec), subject, memory_id))
        return rec

    def export(self, subject):
        """The whole memory as one persona_memory v1.2 document (also the user's data export)."""
        with self.lock:
            s = self.subject(subject)
            if not s:
                raise KeyError("subject not found")
            consents = []
            for c in self.db.execute("SELECT * FROM w2_consents WHERE subject_ref=?", (subject,)):
                d = {"consent_ref": c["consent_ref"], "status": c["status"], "scopes": json.loads(c["scopes"]),
                     "granted_at_unix_ms": c["granted_ms"]}
                if c["expires_ms"] is not None:
                    d["expires_at_unix_ms"] = c["expires_ms"]
                if c["revoked_ms"] is not None:
                    d["revoked_at_unix_ms"] = c["revoked_ms"]
                consents.append(d)
            records = [json.loads(r["record"]) for r in self.rows(subject, order="record_type")]
        doc = {"schema_version": "1.2.0", "subject_ref": subject, "as_of_unix_ms": s["as_of_ms"],
               "data_origin": s["data_origin"], "consents": consents, "records": records}
        return contracts.check("persona_memory", doc)

    # -------------------------------------------------------------- short-term memory
    def note_call(self, subject, call_ref, *, event_id, contact, direction, lifecycle, at_ms, confidence=None,
                  started_ms=None, duration_ms=None, answered_ms=None, ended_ms=None,
                  earlier_calls_24h=None, earlier_missed_24h=None, time_to_response_ms=None, detection_source=None):
        with self.lock, self.db:
            old = self.db.execute("SELECT * FROM w2_calls WHERE subject_ref=? AND call_ref=?", (subject, call_ref)).fetchone()
            if old and old["updated_ms"] > at_ms:
                return                                         # late, out-of-order status
            final = old["lifecycle"] if old and lifecycle == "ended" and old["lifecycle"] in ("declined", "missed") else lifecycle
            def pick(value, key):
                return value if value is not None else (old[key] if old else None)
            self.db.execute(
                "INSERT OR REPLACE INTO w2_calls(subject_ref, call_ref, event_id, contact_ref, direction, lifecycle, "
                "started_ms, updated_ms, confidence, response, duration_ms, answered_ms, ended_ms, earlier_calls_24h, "
                "earlier_missed_24h, time_to_response_ms, detection_source) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                subject, call_ref, (old["event_id"] if old else None) or event_id, contact or (old["contact_ref"] if old else None),
                direction, final, (old["started_ms"] if old else None) or started_ms or at_ms, at_ms, confidence,
                old["response"] if old else None, pick(duration_ms, "duration_ms"), pick(answered_ms, "answered_ms"),
                pick(ended_ms, "ended_ms"), pick(earlier_calls_24h, "earlier_calls_24h"),
                pick(earlier_missed_24h, "earlier_missed_24h"), pick(time_to_response_ms, "time_to_response_ms"),
                pick(detection_source, "detection_source")))
            self.db.execute("DELETE FROM w2_calls WHERE subject_ref=? AND started_ms<?", (subject, at_ms - SHORT_TERM_MS))

    def call(self, subject, *, call_ref=None, event_id=None):
        column, value = ("call_ref", call_ref) if call_ref else ("event_id", event_id)
        with self.lock:
            return self.db.execute(f"SELECT * FROM w2_calls WHERE subject_ref=? AND {column}=?", (subject, value)).fetchone()

    def recent_attempts(self, subject, contact, at_ms, window_ms):
        """Incoming, unanswered attempts by this contact in the window, this one included."""
        if not contact:
            return 1
        with self.lock:
            return self.db.execute(
                "SELECT count(*) FROM w2_calls WHERE subject_ref=? AND contact_ref=? AND direction='incoming' AND started_ms>? "
                "AND started_ms<=? AND lifecycle IN ('ringing','missed','declined')", (subject, contact, at_ms - window_ms, at_ms)).fetchone()[0]

    def ongoing_call(self, subject, at_ms, not_call=None):
        with self.lock:
            return self.db.execute("SELECT * FROM w2_calls WHERE subject_ref=? AND lifecycle='answered' AND updated_ms>? AND updated_ms<=? "
                                   "AND call_ref IS NOT ? ORDER BY updated_ms DESC LIMIT 1",
                                   (subject, at_ms - MAX_CALL_MS, at_ms, not_call)).fetchone()

    # -------------------------------------------------------------- names (device only)
    def set_name(self, subject, contact, name, address_as=None):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO w2_names VALUES(?,?,?,?,?)", (subject, contact, name, norm_name(name), address_as))

    def ask_row(self, subject, contact_ref, action):
        with self.lock:
            return self.db.execute("SELECT * FROM w2_asks WHERE subject_ref=? AND contact_ref=? AND action=?",
                                   (subject, contact_ref, action)).fetchone()

    def save_ask(self, subject, contact_ref, action, asked_ms, answer=None, answered_ms=None):
        with self.lock, self.db:
            old = self.db.execute("SELECT * FROM w2_asks WHERE subject_ref=? AND contact_ref=? AND action=?",
                                  (subject, contact_ref, action)).fetchone()
            self.db.execute("INSERT OR REPLACE INTO w2_asks VALUES(?,?,?,?,?,?)", (
                subject, contact_ref, action, old["asked_ms"] if old else asked_ms,
                answer if answer is not None else (old["answer"] if old else None),
                answered_ms if answer is not None else (old["answered_ms"] if old else None)))

    def address_as(self, subject, contact):
        with self.lock:
            r = self.db.execute("SELECT address_as FROM w2_names WHERE subject_ref=? AND contact_ref=?", (subject, contact)).fetchone()
        return r["address_as"] if r else None

    def resolve_name(self, subject, name, now_ms):
        """Which 'Ashok'? Rank by name match, then by how recently and how often they spoke.

        Returns {"status": resolved|ambiguous|unresolved, "contact_ref", "candidates"}. A close race stays
        ambiguous on purpose, so the user is asked instead of the wrong person being picked.
        """
        want = norm_name(name)
        exact = re.sub(r"\s+", " ", (name or "").strip().lower())
        found = []
        with self.lock:
            people = self.db.execute("SELECT * FROM w2_names WHERE subject_ref=?", (subject,)).fetchall()
            for p in people:
                match = 1.0 if want and want == p["norm"] else difflib.SequenceMatcher(None, want, p["norm"]).ratio()
                if want and set(want.split()) & set(p["norm"].split()):
                    match = max(match, 0.85)
                if not want or match < 0.75:
                    continue
                row = self.db.execute("SELECT max(at_ms) last, count(*) n FROM w2_records WHERE subject_ref=? AND contact_ref=? "
                                      "AND record_type='episode'", (subject, p["contact_ref"])).fetchone()
                days = (now_ms - row["last"]) / DAY if row["last"] else None
                recency = 0.5 ** (max(0, days) / 14) if days is not None else 0.0
                exact_bonus = 1.0 if exact == p["name"].strip().lower() else 0.0
                score = 0.5 * match + 0.3 * recency + 0.1 * min(1, math.log1p(row["n"]) / 4) + 0.6 * exact_bonus
                found.append((score, p["contact_ref"], days))
        found.sort(key=lambda x: (-x[0], x[1]))
        candidates = [{"contact_ref": c, "score": round(sc, 3), "days_since_last": None if d is None else round(d, 1)}
                      for sc, c, d in found[:5]]
        if not found:
            return {"status": "unresolved", "contact_ref": None, "candidates": []}
        clear = len(found) == 1 or found[0][0] - found[1][0] >= 0.12
        return {"status": "resolved" if clear else "ambiguous", "contact_ref": found[0][1] if clear else None,
                "candidates": candidates}

    # -------------------------------------------------------------- the user's own past replies
    def add_reply(self, subject, text, *, contact=None, circle=None, engagement=None, at_ms=0):
        rid = f"reply_{short_hash(subject, contact, circle, engagement, text)}"
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO w2_replies VALUES(?,?,?,?,?,?,?)",
                            (subject, rid, contact, circle, engagement, text.strip(), at_ms))
        return rid

    def replies(self, subject, contact, circle):
        with self.lock:
            return self.db.execute("SELECT * FROM w2_replies WHERE subject_ref=? AND (contact_ref=? OR (contact_ref IS NULL AND circle=?)) "
                                   "ORDER BY contact_ref IS NULL, at_ms DESC", (subject, contact, circle)).fetchall()

    # -------------------------------------------------------------- erasure
    def is_erased(self, subject, ref):
        with self.lock:
            return self.db.execute("SELECT 1 FROM w2_erased WHERE subject_ref=? AND ref_hash=?",
                                   (subject, short_hash(subject, ref, n=64))).fetchone() is not None

    def _drop_traces(self, subject, memory_ids, contact=None):
        n = 0
        for d in self.db.execute("SELECT event_id, contact_ref, memory_ids FROM w2_decisions WHERE subject_ref=?", (subject,)).fetchall():
            if (contact and d["contact_ref"] == contact) or set(json.loads(d["memory_ids"])) & memory_ids:
                self.db.execute("DELETE FROM w2_decisions WHERE subject_ref=? AND event_id=?", (subject, d["event_id"]))
                self.db.execute("DELETE FROM w2_feedback WHERE subject_ref=? AND event_id=?", (subject, d["event_id"]))
                self.db.execute("DELETE FROM w2_labels WHERE subject_ref=? AND event_id=?", (subject, d["event_id"]))
                n += 1
        return n

    def _receipt(self, subject, what, counts, now_ms):
        rid = f"del_{short_hash(subject, what, now_ms, dumps(counts))}"
        self.db.execute("INSERT OR REPLACE INTO w2_deletions VALUES(?,?,?,?,?)", (subject, rid, now_ms, what, dumps(counts)))
        return {"receipt_id": rid, "erased": what, "counts": counts, "erased_at_unix_ms": now_ms}

    def display_name(self, subject, contact):
        with self.lock:
            r = self.db.execute("SELECT name FROM w2_names WHERE subject_ref=? AND contact_ref=?", (subject, contact)).fetchone()
        return r["name"] if r else None

    def known_as(self, subject, contact):
        """(names only this contact has, names that could also mean someone else)."""
        with self.lock:
            people = self.db.execute("SELECT * FROM w2_names WHERE subject_ref=?", (subject,)).fetchall()
        me = next((p for p in people if p["contact_ref"] == contact), None)
        if not me:
            return [], []
        shared = any(p["norm"] == me["norm"] for p in people if p["contact_ref"] != contact)
        loose = [me["address_as"]] if me["address_as"] else []
        return ([], [me["name"], *loose]) if shared else ([me["name"]], loose)

    def erase_contact(self, subject, contact, now_ms, ledger=None):
        """Remove everything about one person from call memory. The caller must re-consolidate circle patterns
        afterwards. `ledger` holds the counts already erased from the evidence ledger, for the receipt."""
        with self.lock, self.db:
            ids = {r["memory_id"] for r in self.rows(subject, "contact_ref=?", (contact,))}
            # Facts keyed "last_tone.<contact>" are about the contact although the record has no contact field.
            facts = {r["memory_id"] for r in self.rows(subject, "record_type='semantic_fact'")
                     if json.loads(r["record"])["semantic_fact"]["fact_key"].partition(".")[2] == contact}
            ids |= facts
            circle_patterns = {r["memory_id"] for r in self.rows(subject, "record_type='behavior_pattern' AND source_ref LIKE ?", (LEARNED + "%",))}
            counts = {"traces": self._drop_traces(subject, ids | circle_patterns, contact)}
            for table in ("w2_records", "w2_calls", "w2_outcomes", "w2_names", "w2_replies", "w2_held", "w2_asks", "w2_unusual"):
                counts[table.removeprefix("w2_")] = self.db.execute(
                    f"DELETE FROM {table} WHERE subject_ref=? AND contact_ref=?", (subject, contact)).rowcount
            for mid in facts:
                counts["records"] += self.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND memory_id=?", (subject, mid)).rowcount
            self.db.execute("INSERT OR IGNORE INTO w2_erased VALUES(?,?)", (subject, short_hash(subject, contact, n=64)))
            return self._receipt(subject, "contact", counts | (ledger or {}), now_ms)

    def erase_record(self, subject, memory_id, now_ms):
        with self.lock, self.db:
            row = self.db.execute("SELECT * FROM w2_records WHERE subject_ref=? AND memory_id=?", (subject, memory_id)).fetchone()
            if not row:
                raise KeyError("memory not found")
            if row["record_type"] == "behavior_pattern" and row["source_ref"].startswith(LEARNED):
                raise ValueError("a learned habit is a summary; erase its episodes or the contact instead")
            counts = {"traces": self._drop_traces(subject, {memory_id}), "feedback": self.db.execute(
                "DELETE FROM w2_feedback WHERE subject_ref=? AND episode_id=?", (subject, memory_id)).rowcount}
            counts["records"] = self.db.execute("DELETE FROM w2_records WHERE subject_ref=? AND memory_id=?", (subject, memory_id)).rowcount
            return dict(row), self._receipt(subject, row["record_type"], counts, now_ms)
