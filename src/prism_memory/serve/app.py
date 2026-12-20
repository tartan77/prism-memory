"""Inference engine: FastAPI endpoints for the Memory/Prediction/Learning block.
Standalone (no other worklet needed). Synthetic-data demo: no auth, in-memory state.
Prediction only ranks actions; it never authorises anything."""
import time
from functools import lru_cache
from typing import Literal, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field
from prism_memory.appraise.appraiser import appraise, predict
from prism_memory.predict.model import Memory, persona_summary
from prism_memory.predict.sim import Event, REL, ACT, POD, ACTIONS

Rel = Literal['family', 'friend', 'colleague', 'service', 'unknown']
Act = Literal['meeting', 'delivery', 'free', 'driving', 'sleeping']
Pod = Literal['morning', 'afternoon', 'evening', 'night']
Action = Literal['reply_now', 'wait', 'decline', 'propose_time']


class Snapshot(BaseModel):
    activity: str = Field(max_length=40); relationship: str = Field(max_length=40); counterpart: str = Field(default='', max_length=80)
    urgency: Literal['low', 'high'] = 'low'; part_of_day: str = Field(default='afternoon', max_length=20)


class MemoryIn(BaseModel):
    id: str = Field(max_length=64); text: str = Field(default='', max_length=300)
    relationship: Optional[str] = None; context: Optional[str] = None; urgency: Optional[Literal['low', 'high']] = None
    tendency: Action; strength: float = Field(ge=0, le=1)
    status: Literal['approved', 'pending', 'rejected', 'superseded', 'expired']


class AppraiseRequest(BaseModel):
    snapshot: Snapshot; memories: list[MemoryIn] = Field(max_length=200)


class EventIn(BaseModel):
    contact: str = Field(max_length=64); relationship: Rel; activity: Act; part_of_day: Pod
    timestamp_ms: Optional[int] = None


class FeedbackIn(EventIn):
    action: Action


def new_memory():
    return Memory(levels=('global', 'rel', 'rel_act'), contact=True, hl=30)    # config D from the benchmark


def make_app():
    app = FastAPI(title='PRISM Memory / Prediction / Learning', version='0.2')
    users: dict[str, Memory] = {}
    mem = lambda uid: users.setdefault(uid, new_memory())
    ev = lambda e, a=0: Event(e.timestamp_ms or int(time.time() * 1000), e.contact, e.relationship, e.activity, e.part_of_day, a)

    @lru_cache(maxsize=2048)
    def _cached(body: str):
        r = AppraiseRequest.model_validate_json(body); snap = r.snapshot.model_dump(); mems = [m.model_dump() for m in r.memories]
        a = appraise(snap, mems); ranked = predict(snap, a)
        return dict(claim=a['claim'], confidence=a['confidence'], evidence=a['evidence'], flags=a['flags'],
                    ranked_actions=[dict(action=x, confidence=p) for x, p in ranked], authorization='not_determined_by_memory')

    @app.get('/health')
    def health(): return {'status': 'ok', 'users': len(users)}

    @app.post('/v1/appraise-predict')
    def appraise_predict(r: AppraiseRequest):
        t = time.perf_counter(); out = dict(_cached(r.model_dump_json())); out['latency_ms'] = round((time.perf_counter() - t) * 1000, 3); return out

    @app.post('/v1/users/{uid}/predict')
    def user_predict(uid: str, e: EventIn):
        t = time.perf_counter(); m = mem(uid); ranked = m.ranked(ev(e))
        return dict(user_id=uid, ranked_actions=[dict(action=a, confidence=round(p, 3)) for a, p in ranked], authorization='not_determined_by_memory',
                    latency_ms=round((time.perf_counter() - t) * 1000, 3))

    @app.post('/v1/users/{uid}/feedback')
    def feedback(uid: str, f: FeedbackIn):
        mem(uid).update(ev(f, ACTIONS.index(f.action))); return {'user_id': uid, 'updated': True}

    @app.get('/v1/users/{uid}/summary')
    def summary(uid: str): return {'user_id': uid, 'summary': persona_summary(mem(uid))}

    return app


app = make_app()
