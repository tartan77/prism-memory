"""Tests for LLM-first multi-tool persona agent, FastAPI route, and SFT dataset export."""
import json
import os
from pathlib import Path
from fastapi.testclient import TestClient

from prism_memory.agentic.persona_agent import run_persona_agent
from prism_memory.eval.persona_action_eval import evaluate_persona_actions, heldout_split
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
                'reply_as_persona': 'THIS SHOULD NEVER BE RETURNED OR DRAFTED',
                'reasoning': 'Aarav always answers mom.',
                'cited_ids': [valid_id, 'FAKE_HALLUCINATED_ID'],
            }},
        ])
        res = run_persona_agent(stub, s, p, 'aarav', {'relationship': 'mom', 'activity': 'meeting', 'place': 'office'})
        assert res['mode'] == 'llm_agent'
        assert res['action'] == 'reply_now'
        assert 'reply_as_persona' not in res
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
            assert client.post('/v1/agent/predict-action', json={'user_id': 'meera', 'relationship': 'mom'}).status_code == 401
            r = client.post(
                '/v1/agent/predict-action',
                headers={'Authorization': 'Bearer ' + tok},
                json={'user_id': 'meera', 'relationship': 'mom', 'activity': 'meeting', 'place': 'hospital', 'busy_state': 'busy'},
            )
            assert r.status_code == 200
            d = r.json()
            assert d['mode'] == 'memory_fallback'
            assert d['authorization'] == 'not_determined_by_memory'
            assert d['action'] in ('reply_now', 'wait', 'decline', 'propose_time')
            assert 'reply_as_persona' not in d
            # Deprecated route stays as a hidden compatibility alias.
            r2 = client.post(
                '/v1/agent/persona-respond',
                headers={'Authorization': 'Bearer ' + tok},
                json={'user_id': 'meera', 'relationship': 'mom'},
            )
            assert r2.status_code == 200 and 'reply_as_persona' not in r2.json()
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
    sample_user = json.loads(train_lines[0]['messages'][1]['content'])
    assert sample_user['memories'] and all('id' in m for m in sample_user['memories'])
    sample_asst = json.loads(train_lines[0]['messages'][2]['content'])
    assert sample_asst['authorization'] == 'not_determined_by_memory'
    assert 'reply_as_persona' not in sample_asst
    assert set(sample_asst) == {'action', 'reasoning', 'cited_ids', 'authorization'}


def test_persona_action_eval_is_held_out_and_action_only():
    data = generate_personas4(events_per_persona=40)
    split = heldout_split(data['personas'][0])
    assert len(split['train_interactions']) == 28
    assert len(split['test_interactions']) == 12
    assert split['cutoff_timestamp'] == split['test_interactions'][0]['timestamp']
    test_recs = {f"{split['user_id']}-ep-{r['event_index']:03d}" for r in split['test_interactions']}
    assert not ({e['recording_id'] for e in split['train_events']} & test_recs)

    res = evaluate_persona_actions(None, data, max_interactions_per_persona=4, write=False)
    m = res['metrics']
    assert res['scope'] == 'action_prediction_only_no_reply_text'
    assert m['total'] == 16
    assert m['action_only_scope_rate'] == 1.0
    assert m['authorization_invariant_rate'] == 1.0
    assert m['citation_validity_rate'] == 1.0
    assert m['valid_action_rate'] == 1.0
    assert 0.0 <= m['action_accuracy'] <= 1.0
    assert set(m['by_persona']) == {'aarav', 'meera', 'kabir', 'ananya'}
    assert set(m['by_relationship']) == set(RELATIONSHIPS)
    assert all('reply_as_persona' not in r for r in res['rows'])
    assert res['deterministic_baseline'] is None


class _ConstActionLLM:
    model = 'test-only-const-stub'

    def chat(self, messages):
        return {'final': {'action': 'reply_now', 'reasoning': 'stub', 'cited_ids': []}}


def test_persona_action_eval_runs_llm_and_deterministic_pair():
    data = generate_personas4(events_per_persona=40)
    res = evaluate_persona_actions(_ConstActionLLM(), data, max_interactions_per_persona=2, write=False)
    assert res['llm_used'] is True and res['model'] == 'test-only-const-stub'
    assert res['metrics']['total'] == 8
    assert res['metrics']['fallback_rate'] == 0.0
    assert res['metrics']['modes'] == {'llm_agent': 8}
    assert all(r['predicted_action'] == 'reply_now' for r in res['rows'])
    expected_acc = sum(r['expected_action'] == 'reply_now' for r in res['rows']) / len(res['rows'])
    assert abs(res['metrics']['action_accuracy'] - expected_acc) < 1e-9
    assert res['deterministic_baseline'] is not None
    assert res['delta_vs_deterministic_pp'] is not None


def test_persona_action_eval_direct_strategy_is_single_call_action_only():
    data = generate_personas4(events_per_persona=40)
    res = evaluate_persona_actions(
        _ConstActionLLM(), data, max_interactions_per_persona=2, strategy='direct', write=False
    )
    assert res['strategy'] == 'direct'
    assert res['metrics']['total'] == 8
    assert res['metrics']['fallback_rate'] == 0.0
    assert res['metrics']['modes'] == {'llm_direct': 8}
    assert res['metrics']['action_only_scope_rate'] == 1.0
    assert res['metrics']['citation_validity_rate'] == 1.0
    assert res['deterministic_baseline'] is not None


def test_proposed_notify_user_label_is_documented_but_not_enabled():
    from prism_memory.agentic.persona_agent import VALID_ACTIONS
    from prism_memory.eval.personas4 import ACTIONS

    assert ACTIONS == ('reply_now', 'wait', 'decline', 'propose_time')
    assert VALID_ACTIONS == ACTIONS
    assert 'notify_user' not in ACTIONS
    assert 'notify_user' not in VALID_ACTIONS

    schema_path = Path(__file__).resolve().parents[1] / 'contracts' / 'action_label_v2_proposed.schema.json'
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    assert schema['$id'] == 'prism.action_label.v2.proposed'
    assert schema['properties']['schema']['const'] == 'prism.action_label.v2.proposed'
    props = schema['properties']
    assert props['expected_action']['enum'] == ['reply_now', 'wait', 'decline', 'propose_time', 'notify_user']
    assert props['previous_action_space']['const'] == 'prism.persona_action_eval.v1'
    assert props['label_source']['const'] == 'explicit_human_annotation'
    assert props['label_version']['const'] == 'notify_user.v0'
    assert set(schema['required']) == {
        'schema', 'interaction_id', 'expected_action', 'previous_action_space',
        'notify_reason', 'label_source', 'label_version',
    }
    # notify_user annotations must explain the routing reason; other labels must not.
    rule = schema['allOf'][0]
    assert rule['if']['properties']['expected_action']['const'] == 'notify_user'
    assert rule['then']['required'] == ['notify_reason']
    assert rule['else']['properties']['notify_reason']['type'] == 'null'

    claim_contract = json.loads(
        (Path(__file__).resolve().parents[1] / 'contracts' / 'claim_v1.schema.json').read_text(encoding='utf-8')
    )
    assert 'notify_user' not in json.dumps(claim_contract)
