"""Start from the phone's own call history, so memory is useful on day one.

Reads the XML that the "SMS Backup & Restore" Android app exports, or a CSV with the CallLog columns
number, name, type, date, duration. Runs on the device. Numbers are replaced by salted references and are
not stored. The log has no activity or reason, so imported episodes teach habits per person only.
"""
from __future__ import annotations
import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from .circles import circle_of, is_parent, relationship_from_label
from .learn import RESPONSE_WINDOW_MS, rebuild_all
from .persona_store import short_hash
from .personas import record
from .search import REPEAT_WINDOW_MS

INCOMING, OUTGOING, MISSED, REJECTED = 1, 2, 3, 5
MAX_ROWS = 3000                       # newest calls kept
MAX_BYTES = 50_000_000
_ADDRESS = set("papa pappa dad daddy appa baba bapu abba nanna mom mum mummy maa ma amma ammi aai bhai bhaiya bhaiyya anna didi akka".split())
UNSAVED = ("", "(unknown)", "unknown", "null", "private number")


def read(path):
    """-> [{number, name, type, date_ms}] sorted by time."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("call log is larger than 50 MB")
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() == ".xml":
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise ValueError("call log XML must not declare entities")
        rows = [e.attrib | {"name": e.attrib.get("contact_name", "")} for e in ET.fromstring(text).iter("call")]
    else:
        rows = list(csv.DictReader(text.splitlines()))
    out = []
    for r in rows:
        try:
            out.append({"number": re.sub(r"\D", "", r.get("number") or "")[-10:], "name": (r.get("name") or "").strip(),
                        "type": int(r["type"]), "date_ms": int(r["date"])})
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out, key=lambda r: r["date_ms"])[-MAX_ROWS:]


def import_calls(store, subject, rows, now_ms):
    """Create contacts and episodes from the log. Needs an active learning consent. Repeating it adds nothing."""
    consent = next(iter(store.consents(subject, ("retrieval", "prediction", "learning"), now_ms)), None)
    if not consent:
        raise PermissionError("learning consent is not active")
    salt = store.subject(subject)["salt"]
    people, counts = {}, {"calls_read": len(rows), "episodes": 0, "contacts": 0, "skipped": 0}
    by_number = {}
    for r in rows:                     # a row may carry a ready-made caller "ref" instead of a number
        by_number.setdefault(r.get("ref") or r["number"], []).append(r)
    with store.lock:
        for r in rows:
            if r["type"] not in (INCOMING, MISSED, REJECTED) or r["date_ms"] > now_ms:
                counts["skipped"] += r["type"] != OUTGOING
                continue
            who = r.get("ref") or r["number"]
            if r.get("ref"):
                ref = r["ref"] if r.get("saved") else None
            else:
                saved = r["name"].lower() not in UNSAVED and bool(r["number"])
                ref = f"c_{short_hash(salt, r['number'])}" if saved else None
            if ref and store.is_erased(subject, ref):
                counts["skipped"] += 1
                continue
            if ref and ref not in people:
                people[ref] = _contact(store, subject, ref, r["name"], consent, now_ms, r.get("relationship"))
                counts["contacts"] += 1
            relationship, circle = people[ref] if ref else ("unknown", 3)
            same = by_number[who] if who else [r]
            back = any(o["type"] == OUTGOING and 0 < o["date_ms"] - r["date_ms"] <= RESPONSE_WINDOW_MS for o in same)
            tries = sum(o["type"] in (MISSED, REJECTED) and 0 < r["date_ms"] - o["date_ms"] <= REPEAT_WINDOW_MS for o in same) + 1
            action = "answer_call" if r["type"] == INCOMING else "defer_call" if back else "decline_call" if r["type"] == REJECTED else "ignore_call"
            key = short_hash(salt, who, r["date_ms"])
            context = {"event_type": "incoming_call", "relationship": relationship, "channel": "phone_call", "activity": "unknown"}
            if ref:
                context["contact_ref"] = ref
            rec = record(f"log_{key}", "episode", {"episode_ref": f"log_{key}", "event_ref": f"log_{key}", "occurred_at_unix_ms": r["date_ms"],
                                                   "context": context, "actual_user_action": action, "outcome_ref": f"log_{key}"},
                         consent=consent, at_ms=now_ms, origin="observed", source="android_call_log", valid_from=r["date_ms"])
            store.put_record(subject, rec, circle=circle, engagement="unknown", persistence="insistent" if tries >= 3 else "again" if tries == 2 else "single", strain="unknown")
            counts["episodes"] += 1
        rebuild_all(store, subject, now_ms)
    guessed = {}
    for relationship, _ in people.values():
        guessed[relationship] = guessed.get(relationship, 0) + 1
    return counts | {"relationships_from_labels": guessed}


def _contact(store, subject, ref, name, consent, now_ms, label=None):
    row = store.rows(subject, "record_type='relationship' AND contact_ref=?", (ref,), limit=1)
    if row:                                            # never overwrite what the user already told us
        p = json.loads(row[0]["record"])["relationship"]
        return p["relationship"], circle_of(p["relationship"], p.get("closeness", "unknown"))
    relationship = relationship_from_label(name or label or "") or "other"
    # "Sharma Aunty" is a relative (level 2). Only mom and dad start at level 1; the user can mark anyone as close.
    closeness = "moderate" if relationship == "family" and not is_parent(name or label or "") else "unknown"
    store.put_record(subject, record(f"rel_{short_hash(subject, ref)}", "relationship", {"contact_ref": ref, "relationship": relationship, "relationship_source": "contact_label",
                                                                                         "closeness": closeness},
                                     consent=consent, at_ms=now_ms, origin="observed", source="android_contacts"))
    word = name.strip().split()[0].lower() if name.strip() else ""
    if name:
        store.set_name(subject, ref, name, name.strip().split()[0].title() if relationship == "family" and word in _ADDRESS else None)
    return relationship, circle_of(relationship, closeness)
