"""Tests for LLM-first multi-tool persona agent, FastAPI route, and SFT dataset export."""
import json
import os
from pathlib import Path
from fastapi.testclient import TestClient

from prism_memory.agentic.persona_agent import run_persona_agent
from prism_memory.eval.persona_action_eval import _seed_store, evaluate_persona_actions, heldout_split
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


def test_committed_training_files_are_action_only():
    data = Path(__file__).resolve().parents[1] / 'data'
    for name, count in (('sft_persona_train.jsonl', 512), ('sft_persona_val.jsonl', 128)):
        rows = [json.loads(x) for x in (data / name).read_text(encoding='utf-8').splitlines()]
        assert len(rows) == count
        for r in rows:
            assert 'write a short natural reply' not in r['messages'][0]['content']
            assert set(json.loads(r['messages'][2]['content'])) == {'action', 'reasoning', 'cited_ids', 'authorization'}


def test_training_briefs_do_not_see_validation_outcomes(tmp_path, monkeypatch):
    """Changing only what happens after the split must not change any brief."""
    from prism_memory.eval import finetune_export as F
    def briefs(folder):
        info = F.export_sft(folder, events_per_persona=40)
        return [json.loads(x)['messages'][1]['content'] for x in Path(info['train_path']).read_text(encoding='utf-8').splitlines()]
    before = briefs(tmp_path / 'a')
    data = generate_personas4(events_per_persona=40)
    for p in data['personas']:
        logs = sorted(p['interactions'], key=lambda x: (x['timestamp'], x['event_index']))
        later = {f"{p['user_id']}-ep-{x['event_index']:03d}" for x in logs[32:]}
        p['events'] = [e for e in p['events'] if e['recording_id'] not in later]
    monkeypatch.setattr(F, 'generate_personas4', lambda events_per_persona: data)
    assert briefs(tmp_path / 'b') == before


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


def test_persona_action_eval_checkpoint_resumes_completed_rows(tmp_path):
    data = generate_personas4(events_per_persona=40)
    cp = tmp_path / 'action_checkpoint.json'

    class CountingLLM:
        model = 'test-only-counting-stub'

        def __init__(self):
            self.calls = 0

        def chat(self, messages):
            self.calls += 1
            return {'final': {'action': 'reply_now', 'reasoning': 'stub', 'cited_ids': []}}

    first = CountingLLM()
    res1 = evaluate_persona_actions(
        first, data, max_interactions_per_persona=2, strategy='direct', write=False,
        checkpoint_path=cp, max_new_rows=3,
    )
    assert first.calls == 3
    assert res1['complete'] is False and res1['completed_rows'] == 3
    assert cp.exists()

    second = CountingLLM()
    res2 = evaluate_persona_actions(
        second, data, max_interactions_per_persona=2, strategy='direct', write=False,
        checkpoint_path=cp, max_new_rows=100,
    )
    assert second.calls == 5
    assert res2['complete'] is True and len(res2['rows']) == 8
    assert cp.exists()

    third = CountingLLM()
    res3 = evaluate_persona_actions(
        third, data, max_interactions_per_persona=2, strategy='direct', write=False,
        checkpoint_path=cp,
    )
    assert third.calls == 0
    assert res3['metrics'] == res2['metrics']
    assert res3['rows'] == res2['rows']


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


def test_ollama_native_client_path_can_disable_thinking(monkeypatch):
    from prism_memory.llm import client as llm_client

    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                'message': {'content': '{"action":"reply_now"}'},
                'prompt_eval_count': 11,
                'eval_count': 3,
            }

    def fake_post(url, json=None, timeout=None, headers=None):
        captured.update(url=url, json=json, timeout=timeout, headers=headers)
        return _Resp()

    monkeypatch.setenv('LLM_BASE_URL', 'http://localhost:11434/v1')
    monkeypatch.setenv('LLM_MODEL', 'qwen3:0.6b')
    monkeypatch.setenv('LLM_OLLAMA_NATIVE', '1')
    monkeypatch.setenv('LLM_THINK', 'false')
    monkeypatch.setattr(llm_client.httpx, 'post', fake_post)

    c = llm_client.Client()
    out = c.chat([{'role': 'user', 'content': 'Return action only.'}])
    assert out == {'action': 'reply_now'}
    assert captured['url'] == 'http://localhost:11434/api/chat'
    assert captured['json']['model'] == 'qwen3:0.6b'
    assert captured['json']['format'] == 'json'
    assert captured['json']['think'] is False
    assert captured['json']['options'] == {'temperature': 0}
    assert c.calls == 1 and c.tokens == 14


def test_context_conditioned_fallback_improves_action_busy_context_and_citations():
    from prism_memory.agentic.persona_agent import action_evidence_summary, memory_context_action_prediction

    # Full held-out 192-interaction leakage-free deterministic evaluation.
    res = evaluate_persona_actions(None, write=False)
    m = res['metrics']
    assert m['total'] == 192
    assert m['action_accuracy'] >= 0.64  # 124/192 measured; up from 108/192 (56.25%)
    assert m['cited_rate'] == 1.0
    assert m['citation_validity_rate'] == 1.0
    assert m['authorization_invariant_rate'] == 1.0
    assert m['action_only_scope_rate'] == 1.0

    data = generate_personas4()
    split = heldout_split(data['personas'][0])
    store = _seed_store(split)
    try:
        pid = split['user_id']
        principal = Principal(user_id=pid, role='owner', scopes=['general'], sensitivities=['general'])
        row = split['test_interactions'][0]
        ts = row['timestamp']
        with store.lock:
            approved = {
                b['id'] for b in store.scoped('beliefs', pid, principal.scopes, principal.sensitivities)
                if b.get('approval_status') == 'approved' and b.get('epistemic_status') == 'active'
            }
        busy_sit = {
            'relationship': 'delivery_person', 'activity': 'meeting', 'busy_state': 'busy',
            'place': 'office', 'part_of_day': 'morning', 'timestamp': ts,
        }
        free_sit = {
            'relationship': 'delivery_person', 'activity': 'free', 'busy_state': 'free',
            'place': 'office', 'part_of_day': 'morning', 'timestamp': ts,
        }
        for sit in (busy_sit, free_sit):
            sit['context'] = dict(sit)
        busy_pred = memory_context_action_prediction(store, principal, pid, busy_sit)
        free_pred = memory_context_action_prediction(store, principal, pid, free_sit)
        assert busy_pred is not None and free_pred is not None
        assert busy_pred['action'] == 'decline'
        assert free_pred['action'] == 'reply_now'
        assert busy_pred['belief']['id'] in approved
        assert free_pred['belief']['id'] in approved

        summary = action_evidence_summary(store, principal, pid, busy_sit)
        assert summary is not None
        assert summary['leading_action'] == busy_pred['action']
        assert summary['leading_belief_id'] == busy_pred['belief']['id']
        assert summary['leading_belief_id'] in approved
        assert summary['recent_evidence']
        assert all(r['belief_id'] in approved for r in summary['recent_evidence'])
        assert all(r['action'] in ('reply_now', 'wait', 'decline', 'propose_time') for r in summary['recent_evidence'])
    finally:
        store.close()
