"""uvicorn prism_memory.serve.app_agent:app   -- same API as serve.app plus an LLM-agent route.
If LLM_MODEL is not configured the route answers with the rule-based appraiser and says so."""
import os
from fastapi import Request
from .app import make_app, AppraiseRequest
from prism_memory.agentic.agent import run_agent
from prism_memory.appraise.appraiser import appraise, predict


def _rules_response(snap, mems):
    a = appraise(snap, mems)
    return dict(claim=a['claim'], confidence=a['confidence'], evidence=a['evidence'], flags=a['flags'],
                ranked_actions=[dict(action=x, confidence=p) for x, p in predict(snap, a)], authorization='not_determined_by_memory')


def make_agent_app(client=None):
    app = make_app()
    if client is None and os.getenv('LLM_MODEL'):
        from prism_memory.llm.client import Client; client = Client()

    @app.post('/v1/agent/appraise-predict')
    def agent_route(r: AppraiseRequest):
        snap = r.snapshot.model_dump(); mems = [m.model_dump() for m in r.memories]
        if client is None:
            return dict(_rules_response(snap, mems), mode='rules_only', fallback_reason='LLM_MODEL not configured')
        out = run_agent(client, snap, mems); out.pop('messages_sent', None)           # do not echo prompts to callers
        return dict(out, ranked_actions=[dict(action=a, rank=i + 1) for i, a in enumerate(out['ranked_actions'])])
    return app


app = make_agent_app()
