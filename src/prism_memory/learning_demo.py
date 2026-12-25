"""Local persistent-learning demo UI (synthetic data only).

The page drives the real existing APIs: perception observations go through the
write workbench, statements through /v1/ingest/message, corrections through
/v1/feedback, policies through /v1/policies, and predictions through /v1/claim.
No mock LLM is used and memory still never authorizes an action.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, HTTPException
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parents[2]
AUTHORIZATION = 'not_determined_by_memory'

_DEMO_USER_TABLES = (
    'workbench_prior_basis',
    'events',
    'idempotency',
    'approvals',
    'policies',
    'audit',
    'questions',
    'erased_events',
    'tombstones',
    'quarantine',
    'sync_batches',
    'sync_events',
)


def reset_demo_user(store, user: str) -> dict:
    """Clear one user's demo rows in a dedicated local learning-demo store."""
    with store.lock, store.db:
        for table in _DEMO_USER_TABLES:
            store.db.execute(f'DELETE FROM {table} WHERE user_id=?', (user,))
        # rebuild clears derived tables (episodes/evidence/beliefs/search/outbox)
        # and increments the store revision without manufacturing new beliefs.
        store.rebuild(user)
    return {'reset': True, 'user_id': user, 'authorization': AUTHORIZATION}


def install_learning_demo(app, store, auth):
    @app.get('/learning-demo', response_class=HTMLResponse, include_in_schema=False)
    def learning_demo_page():
        return (ROOT / 'dashboard/learning_demo.html').read_text(encoding='utf-8')

    @app.post('/v1/learning-demo/reset', include_in_schema=False)
    def learning_demo_reset(p=Depends(auth)):
        if not getattr(app.state, 'learning_demo', False):
            raise HTTPException(404, 'Learning demo reset is not enabled')
        if not p.owner:
            raise HTTPException(403, 'Owner access required')
        return reset_demo_user(store, p.user_id)
