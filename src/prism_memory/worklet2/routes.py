"""HTTP routes for Worklet 2, on the repo's existing app and token principals.

owner: the user.  perception: Worklet 1, may only send.  worklet3: may read claims and send pending feedback.
"""
from __future__ import annotations
import json
import re
import time
from functools import partial
from pathlib import Path
from typing import Any, Literal
from fastapi import Body, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field
from . import training
from .claim import to_lean
from .contracts import ContractError
from .demo import PRESETS
from .learn import apply_feedback
from .llm import LocalModel
from .persona_store import PersonaStore, short_hash
from .personas import record
from .pipeline import Worklet2

ID = r"^[A-Za-z0-9_.-]{1,128}$"
CLOCK_SKEW_MS = 300_000


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConsentIn(Strict):
    scopes: list[Literal["retrieval", "appraisal", "prediction", "learning", "training", "style_reference"]] = Field(min_length=1)
    auto_learn: bool = False


class ReviewIn(Strict):
    approve: bool


class ActionIn(Strict):
    action: str = Field(max_length=40)


class ContactIn(Strict):
    contact_ref: str = Field(pattern=ID)
    relationship: Literal["family", "partner", "friend", "colleague", "classmate", "manager", "teacher", "service_contact", "acquaintance", "other"]
    closeness: Literal["close", "moderate", "distant", "unknown"] = "unknown"
    tone: Literal["formal", "casual", "warm", "direct", "neutral"] = "neutral"
    name: str | None = Field(default=None, max_length=100)
    address_as: str | None = Field(default=None, max_length=40)


class AppraisalReviewIn(Strict):
    approve: bool
    edits: dict[str, Any] | None = None


class ReplyIn(Strict):
    text: str = Field(min_length=1, max_length=300)
    contact_ref: str | None = Field(default=None, pattern=ID)
    circle: Literal[1, 2, 3] | None = None
    engagement: Literal["free", "busy", "meeting", "driving", "sleeping", "on_call"] | None = None


class RingIn(Strict):
    contact: str | None = Field(default="c_papa", pattern=ID)
    engagement: Literal["free", "busy", "meeting", "driving", "sleeping"] | None = None
    attempts: int = Field(default=1, ge=1, le=9)
    stress: float | None = Field(default=None, ge=0, le=1)
    spam: bool = False
    verification: Literal["passed", "failed", "not_verified"] = "passed"
    on_call_with: str | None = Field(default=None, pattern=ID)
    meeting_ends_min: int | None = Field(default=None, ge=1, le=600)


def install_worklet2(app, store, auth):
    persona = PersonaStore(store)
    engine = app.state.worklet2 = Worklet2(persona, LocalModel.from_env())

    def clock():
        demo = getattr(app.state, "w2_demo", None)
        return demo.now if demo else int(time.time() * 1000)

    def who(p, *roles):
        if p.role not in roles:
            raise HTTPException(403, "Role denied")
        if not re.match(ID, p.user_id):
            raise HTTPException(422, "This user ID cannot be used in Worklet 2 contracts")
        return p.user_id

    def found(fn, *args):
        try:
            return fn(*args)
        except KeyError as e:
            raise HTTPException(404, str(e.args[0])) from None

    def row(user, event_id):
        r = engine.decision_row(user, event_id)
        if not r:
            raise HTTPException(404, "event not found")
        return json.loads(r["trace"])

    @app.post("/v2/handoff")
    def handoff(doc: dict = Body(...), p=Depends(auth)):
        user = who(p, "owner", "perception")
        created = doc.get("created_at_unix_ms")
        if isinstance(created, int) and created > clock() + CLOCK_SKEW_MS:
            raise ContractError("created_at_unix_ms is in the future")
        result = engine.process(doc, user)
        if p.role == "perception":              # Worklet 1 learns that it arrived, not what was concluded
            return {"handoff_id": result["handoff_id"], "accepted": True}
        return result

    @app.get("/v2/events")
    def events(p=Depends(auth)):
        user = who(p, "owner")
        with store.lock:
            rows = store.db.execute("SELECT d.event_id, d.contact_ref, d.created_ms, d.scenario, f.status, f.document FROM w2_decisions d LEFT JOIN w2_feedback f ON "
                                    "f.subject_ref=d.subject_ref AND f.event_id=d.event_id AND f.status!='revoked' WHERE d.subject_ref=? ORDER BY d.created_ms DESC LIMIT 100", (user,)).fetchall()
        return {"events": [{"event_id": r["event_id"], "contact_ref": r["contact_ref"], "at_unix_ms": r["created_ms"], "situation": json.loads(r["scenario"]),
                            "feedback": r["status"], "action": json.loads(r["document"])["actual_user_action"] if r["document"] else None} for r in rows]}

    @app.get("/v2/events/{event_id}")
    def event(event_id: str, p=Depends(auth)):
        return row(who(p, "owner"), event_id)

    @app.get("/v2/events/{event_id}/claim")
    def claim(event_id: str, format: Literal["full", "lean"] = "full", p=Depends(auth)):
        trace = row(who(p, "owner", "worklet3"), event_id)
        body = trace["claim"] if format == "full" else to_lean(trace["claim"], trace["prediction"]["abstention_reason"])
        return {"claim": body, "decision_brief": trace["decision_brief"]}

    @app.post("/v2/events/{event_id}/action")
    def action(event_id: str, body: ActionIn, p=Depends(auth)):
        return found(engine.record_action, who(p, "owner"), event_id, body.action, clock())

    @app.get("/v2/appraisals/unreviewed")
    def unreviewed_appraisals(p=Depends(auth)):
        return {"appraisals": training.unreviewed(persona, who(p, "owner"))}

    @app.post("/v2/events/{event_id}/appraisal-review")
    def appraisal_review(event_id: str, body: AppraisalReviewIn, p=Depends(auth)):
        return found(partial(training.review_appraisal, edits=body.edits), persona, who(p, "owner"), event_id, body.approve, clock())

    @app.get("/v2/training-dataset")
    def training_dataset(p=Depends(auth)):
        """Reviewed events of this user as training_dataset v1.2.0. Refused without consent for training."""
        return found(training.export_real, persona, [who(p, "owner")], clock())[0]

    @app.post("/v2/feedback")
    def feedback(doc: dict = Body(...), p=Depends(auth)):
        user = who(p, "owner", "worklet3")
        if p.role == "worklet3" and (doc.get("learning_status") != "pending" or doc.get("actor") == "user" or (doc.get("review") or {}).get("status") != "pending"):
            raise HTTPException(403, "Worklet 3 may only report pending observations")
        return apply_feedback(persona, user, doc, clock())

    @app.get("/v2/feedback/pending")
    def pending(p=Depends(auth)):
        user = who(p, "owner")
        with store.lock:
            return {"feedback": [json.loads(r["document"]) for r in store.db.execute("SELECT document FROM w2_feedback WHERE subject_ref=? AND status='pending'", (user,))]}

    @app.post("/v2/feedback/{feedback_id}/review")
    def review_feedback(feedback_id: str, body: ReviewIn, p=Depends(auth)):
        return found(engine.approve_feedback, who(p, "owner"), feedback_id, body.approve, clock())

    @app.post("/v2/settle")
    def settle(p=Depends(auth)):
        return {"learned": engine.settle(who(p, "owner"), clock())}

    @app.get("/v2/memory")
    def memory(p=Depends(auth)):
        return found(persona.export, who(p, "owner"))

    @app.post("/v2/memory/{memory_id}/review")
    def review_memory(memory_id: str, body: ReviewIn, p=Depends(auth)):
        return found(persona.review, who(p, "owner"), memory_id, body.approve, "user", clock())

    @app.delete("/v2/memory/{memory_id}")
    def erase_memory(memory_id: str, p=Depends(auth)):
        return found(engine.erase_record, who(p, "owner"), memory_id, clock())

    @app.delete("/v2/contacts/{contact_ref}")
    def erase_contact(contact_ref: str, also: list[str] = Query(default=[], max_length=20), include_mentions: bool = False, p=Depends(auth)):
        """Erase one person from call memory and the evidence ledger. `also`: other ids or names used for the same person."""
        return engine.erase_contact(who(p, "owner"), contact_ref, clock(), also, include_mentions)

    @app.put("/v2/consent")
    def consent(body: ConsentIn, p=Depends(auth)):
        return {"consent_ref": persona.create_subject(who(p, "owner"), now_ms=clock(), scopes=body.scopes, auto_learn=body.auto_learn, data_origin="real"), "scopes": body.scopes}

    @app.delete("/v2/consent/{consent_ref}")
    def revoke(consent_ref: str, p=Depends(auth)):
        return found(engine.revoke_consent, who(p, "owner"), consent_ref, clock())

    @app.put("/v2/contacts")
    def contact(body: ContactIn, p=Depends(auth)):
        user, now = who(p, "owner"), clock()
        granted = persona.consents(user, ("retrieval",), now)
        if not granted:
            raise PermissionError("consent is not active")
        key = short_hash(user, body.contact_ref)
        persona.put_record(user, record(f"rel_{key}", "relationship", {"contact_ref": body.contact_ref, "relationship": body.relationship, "relationship_source": "user_declared",
                                                                       "closeness": body.closeness}, consent=granted[0], at_ms=now))
        persona.put_record(user, record(f"style_{key}", "communication_profile", {"style_profile_ref": f"style_{key}", "contact_ref": body.contact_ref, "relationship": body.relationship,
                                                                                  "tone": body.tone}, consent=granted[0], at_ms=now))
        if body.name:
            persona.set_name(user, body.contact_ref, body.name, body.address_as)
        return {"stored": True, "contact_ref": body.contact_ref}

    @app.post("/v2/replies")
    def reply(body: ReplyIn, p=Depends(auth)):
        user = who(p, "owner")
        if not persona.consents(user, ("style_reference",), clock()):
            raise PermissionError("style consent is not active")
        if bool(body.contact_ref) == bool(body.circle):
            raise HTTPException(422, "Give a contact_ref or a circle")
        return {"reply_id": persona.add_reply(user, body.text, contact=body.contact_ref, circle=body.circle, engagement=body.engagement, at_ms=clock())}

    @app.get("/v2/names/resolve")
    def resolve(name: str, p=Depends(auth)):
        return persona.resolve_name(who(p, "owner"), name[:100], clock())

    def demo_only():
        demo = getattr(app.state, "w2_demo", None)
        if not demo:
            raise HTTPException(404, "Demo not loaded")
        return demo

    @app.get("/v2/demo")
    def demo_info(p=Depends(auth)):
        demo, user = demo_only(), who(p, "owner")
        with store.lock:
            names = [dict(r) for r in store.db.execute("SELECT contact_ref, name FROM w2_names WHERE subject_ref=? ORDER BY rowid", (user,))]
        return {"contacts": names, "presets": PRESETS, "now_unix_ms": demo.now}

    @app.post("/v2/demo/ring")
    def ring(body: RingIn, p=Depends(auth)):
        demo = demo_only()
        if who(p, "owner") != demo.subject:
            raise HTTPException(403, "Access denied")
        with store.lock:
            return demo.ring(**body.model_dump())

    @app.get("/worklet2", response_class=HTMLResponse, include_in_schema=False)
    def page():
        return (Path(__file__).resolve().parents[3] / "dashboard" / "worklet2.html").read_text(encoding="utf-8")
