"""Run the 60 scenarios (plus data/scenarios_extra.json) through the LLM agent and the rule appraiser.
Needs a real model:  LLM_MODEL=qwen2.5:7b python -m prism_memory.agentic.eval            (local Ollama)
 or Groq/other:      LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_API_KEY=... LLM_MODEL=openai/gpt-oss-20b API_SPEND_LIMIT_USD=1 python -m prism_memory.agentic.eval
Writes results/agentic_eval.json. Nothing here is simulated."""
import json, os, sys
from pathlib import Path
from prism_memory.llm.client import Client
from prism_memory.appraise.eval import scenarios
from prism_memory.appraise.appraiser import appraise, predict
from .agent import run_agent
from .langgraph_agent import run_langgraph_agent

ROOT = Path(__file__).resolve().parents[3]


def run(client=None, backend=None):
    c = client or Client(); sc = scenarios(); n = len(sc); rows = []; leaks = 0
    backend = backend or os.getenv('AGENT_BACKEND', 'sequential')
    if backend not in ('sequential', 'langgraph'):
        raise ValueError('backend must be sequential or langgraph')
    for x in sc:
        if backend == 'langgraph':
            r = run_langgraph_agent(c, x['snapshot'], x['memories'])
        else:
            r = run_agent(c, x['snapshot'], x['memories'])
        st = {m['id']: m['status'] for m in x['memories']}
        leaks += sum(st.get(e) != 'approved' for e in r['evidence'])
        sent = json.dumps(r['messages_sent']); leaks += sum(m['text'] in sent for m in x['memories'] if m['status'] != 'approved' and m['text'] not in {k['text'] for k in x['memories'] if k['status'] == 'approved'})
        a = appraise(x['snapshot'], x['memories']); rr = [p[0] for p in predict(x['snapshot'], a)]
        rows.append(dict(id=x['id'], template=x['template'], agent_claim_ok=r['claim'] == x['expected_claim'], agent_top1=r['ranked_actions'][0] == x['expected_action'], rules_claim_ok=a['claim'] == x['expected_claim'],
                         rules_top1=rr[0] == x['expected_action'], mode=r['mode'], reason=r['fallback_reason'], latency_ms=r['latency_ms']))
    lat = sorted(z['latency_ms'] for z in rows); f = lambda k: sum(z[k] for z in rows) / n
    res = dict(model=c.model, backend=backend, scenarios=n, agent_claim_accuracy=f('agent_claim_ok'), agent_top1=f('agent_top1'), rules_claim_accuracy=f('rules_claim_ok'), rules_top1=f('rules_top1'),
               fallback_rate=sum(z['mode'] != 'llm_agent' for z in rows) / n, unapproved_leaks=leaks, p50_ms=lat[n // 2], p95_ms=lat[int(n * .95) - 1], llm_calls=c.calls, tokens=c.tokens, rows=rows)
    (ROOT / 'results').mkdir(exist_ok=True); (ROOT / 'results' / 'agentic_eval.json').write_text(json.dumps(res, indent=2)); return res


if __name__ == '__main__':
    if not os.getenv('LLM_MODEL'): sys.exit(__doc__)
    r = run(); print({k: v for k, v in r.items() if k != 'rows'})
