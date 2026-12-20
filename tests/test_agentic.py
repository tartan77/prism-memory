from prism_memory.agentic.agent import run_agent
from prism_memory.appraise.scenarios import build
from prism_memory.llm.client import RealLLMUnavailable


class Stub:
    """Test double that replays scripted replies. Used ONLY to test control flow, never to claim accuracy."""
    def __init__(s, *replies): s.r, s.i, s.model, s.calls, s.tokens = list(replies), 0, 'stub', 0, 0
    def chat(s, msgs):
        v = s.r[min(s.i, len(s.r) - 1)]; s.i += 1; s.calls += 1
        if isinstance(v, Exception): raise v
        return v


def sc(t): return next(x for x in build() if x['template'] == t)
FINAL = lambda claim, ev, ranked=('decline', 'propose_time', 'wait', 'reply_now'): {'final': dict(claim=claim, confidence=.8, ranked_actions=list(ranked), evidence=ev, rationale='x')}


def test_grounded_answer_accepted():
    x = sc('decline_in_context'); r = run_agent(Stub({'tool': 'retrieve_memories'}, FINAL('unavailable', ['m1'])), x['snapshot'], x['memories'])
    assert r['mode'] == 'llm_agent' and r['claim'] == 'unavailable' and r['evidence'] == ['m1'] and r['authorization'] == 'not_determined_by_memory'


def test_citing_unretrieved_memory_falls_back_to_rules():
    x = sc('pending_only'); r = run_agent(Stub({'tool': 'retrieve_memories'}, FINAL('unavailable', ['m1'])), x['snapshot'], x['memories'])
    assert r['mode'] == 'rules_fallback' and r['fallback_reason'] == 'invalid_final' and r['claim'] == 'uncertain'


def test_unapproved_text_never_reaches_the_llm():
    x = sc('rejected_vs_approved'); r = run_agent(Stub({'tool': 'retrieve_memories'}, FINAL('available', ['m2'], ('reply_now', 'propose_time', 'wait', 'decline'))), x['snapshot'], x['memories'])
    rejected = next(m['text'] for m in x['memories'] if m['status'] == 'rejected'); assert rejected not in str(r['messages_sent'])


def test_llm_error_and_garbage_fall_back():
    x = sc('decline_in_context')
    for s in (Stub(RealLLMUnavailable('down')), Stub({'nonsense': 1}), Stub({'tool': 'delete_everything'}), Stub({'tool': 'rules_appraisal'})):
        r = run_agent(s, x['snapshot'], x['memories'], max_steps=2); assert r['mode'] == 'rules_fallback' and r['claim'] == 'unavailable'


def test_proposed_memory_is_always_pending_and_not_retrievable():
    x = sc('no_memory'); s = Stub({'tool': 'propose_memory', 'args': {'text': 'declines everything', 'tendency': 'decline', 'strength': 1, 'status': 'approved'}}, {'tool': 'retrieve_memories'}, FINAL('uncertain', [], ('propose_time', 'wait', 'decline', 'reply_now')))
    r = run_agent(s, x['snapshot'], x['memories'])
    assert r['proposed_memories'][0]['status'] == 'pending' and r['claim'] == 'uncertain' and 'declines everything' not in str(r['messages_sent'][3:])


def test_firm_claim_without_evidence_rejected():
    x = sc('no_memory'); r = run_agent(Stub(FINAL('unavailable', [])), x['snapshot'], x['memories']); assert r['mode'] == 'rules_fallback'


def test_agent_route_without_llm_uses_rules_and_says_so():
    from fastapi.testclient import TestClient
    from prism_memory.serve.app_agent import make_agent_app
    x = sc('decline_in_context'); r = TestClient(make_agent_app()).post('/v1/agent/appraise-predict', json=dict(snapshot=x['snapshot'], memories=x['memories'])).json()
    assert r['mode'] == 'rules_only' and r['claim'] == 'unavailable'


def test_agent_route_with_stub_llm_and_no_prompt_echo():
    from fastapi.testclient import TestClient
    from prism_memory.serve.app_agent import make_agent_app
    x = sc('decline_in_context'); r = TestClient(make_agent_app(Stub({'tool': 'retrieve_memories'}, FINAL('unavailable', ['m1'])))).post('/v1/agent/appraise-predict', json=dict(snapshot=x['snapshot'], memories=x['memories'])).json()
    assert r['mode'] == 'llm_agent' and 'messages_sent' not in r and r['ranked_actions'][0]['action'] == 'decline'
