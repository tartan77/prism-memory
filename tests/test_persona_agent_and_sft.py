"""Tests for LLM-first multi-tool persona agent, FastAPI route, and SFT dataset export."""
import json
import os
from pathlib import Path
from fastapi.testclient import TestClient

from prism_memory.agentic.persona_agent import run_persona_agent
from prism_memory.api.app import create_app
from prism_memory.eval.finetune_export import export_sft
from prism_memory.eval.personas4 import RELATIONSHIPS, generate_personas4, seed_personas4
from prism_memory.policy.access import Principal
from prism_memory.storage.store import Store


class _TestOnlyStubLLM:
    """Strictly test-only stub to verify tool-loop & citation guardrails (never used in benchmarks)."""
    model = 'test-only-stub'

    def __init__(self, turns):
        self._turns = list(turns)
        self._i = 0

    def chat(self, messages):
        out = self._turns[self._i]
        self._i += 1
        return out


def test_persona_agent_executes_tools_and_blocks_hallucinated_citations():
    s = Store(':memory:')
    try:
        seed_personas4(s, generate_personas4(events_per_persona=24))
        p = Principal(user_id='aarav', role='owner', scopes=['general'], sensitivities=['general'])
        bs = s.scoped('beliefs', 'aarav', ['general'], ['general'])
        valid_id = next(b['id'] for b in bs if b['epistemic_status'] == 'active' and b['approval_status'] == 'approved')
        stub = _TestOnlyStubLLM([
            {'tool': 'get_persona_brief', 'args': {}},
            {'tool': 'query_entity_graph', 'args': {'node': 'counterpart:contact:mom'}},
            {'tool': 'propose_memory', 'args': {'predicate': 'likes_rain', 'value': 'yes', 'memory_type': 'preference'}},
            {'final': {
                'action': 'reply_now',
                'reply_as_persona': 'Hey Mom, picking up now!',
                'reasoning': 'Aarav always answers mom.',
                'cited_ids': [valid_id, 'FAKE_HALLUCINATED_ID'],
            }},
        ])
        res = run_persona_agent(stub, s, p, 'aarav', {'relationship': 'mom', 'activity': 'meeting', 'place': 'office'})
        assert res['mode'] == 'llm_agent'
        assert res['action'] == 'reply_now'
        assert res['cited_ids'] == [valid_id]
        assert res['invalid_citations_blocked'] == 1
        assert len(res['tool_calls']) == 3
        assert res['proposed_memories'][0]['approval_status'] == 'pending'
        assert res['authorization'] == 'not_determined_by_memory'
    finally:
        s.close()


def test_persona_agent_route_and_fallback():
    tok = 'agent-owner-tok'
    os.environ['PRISM_CLIENT_TOKENS'] = json.dumps({
        tok: {'user_id': 'meera', 'role': 'owner', 'scopes': ['general'], 'sensitivities': ['general']},
    })
    os.environ.pop('LLM_MODEL', None)
    s = Store(':memory:')
    try:
        seed_personas4(s, generate_personas4(events_per_persona=24))
        app = create_app(s)
        with TestClient(app) as client:
            assert client.post('/v1/agent/persona-respond', json={'user_id': 'meera', 'relationship': 'mom'}).status_code == 401
            r = client.post(
                '/v1/agent/persona-respond',
                headers={'Authorization': 'Bearer ' + tok},
                json={'user_id': 'meera', 'relationship': 'mom', 'activity': 'meeting', 'place': 'hospital'},
            )
            assert r.status_code == 200
            d = r.json()
            assert d['mode'] == 'memory_fallback'
            assert d['authorization'] == 'not_determined_by_memory'
            assert d['action'] in ('reply_now', 'wait', 'decline', 'propose_time')
    finally:
        s.close()


def test_export_sft_clean_chronological_split(tmp_path: Path):
    info = export_sft(tmp_path, events_per_persona=40)
    assert info['train_count'] == 128  # 4 * 32
    assert info['val_count'] == 32     # 4 * 8
    train_lines = [json.loads(x) for x in Path(info['train_path']).read_text(encoding='utf-8').splitlines()]
    val_lines = [json.loads(x) for x in Path(info['val_path']).read_text(encoding='utf-8').splitlines()]
    assert not ({r['id'] for r in train_lines} & {r['id'] for r in val_lines})
    assert {r['relationship'] for r in train_lines} == set(RELATIONSHIPS)
    assert {r['user_id'] for r in train_lines} == {'aarav', 'meera', 'kabir', 'ananya'}
    sample_asst = json.loads(train_lines[0]['messages'][2]['content'])
    assert sample_asst['authorization'] == 'not_determined_by_memory'
