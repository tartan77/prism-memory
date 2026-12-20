"""python -m prism_memory.serve.latency -> results/serve_latency.json (in-process TestClient, this machine only)"""
import json, time
import numpy as np
from pathlib import Path
from fastapi.testclient import TestClient
from .app import make_app
from prism_memory.appraise.eval import scenarios
from prism_memory.predict.sim import make_user, ACTIONS

ROOT = Path(__file__).resolve().parents[3]


def pct(x): return {k: round(float(np.percentile(x, q)), 3) for k, q in (('p50_ms', 50), ('p95_ms', 95), ('p99_ms', 99))}


def run(n=1000):
    c = TestClient(make_app()); sc = scenarios(); out = {}
    ev, _, _ = make_user(1, 'sudden')
    for e in ev[:1500]:
        c.post('/v1/users/u1/feedback', json=dict(contact=e.contact, relationship=e.rel, activity=e.act, part_of_day=e.pod, timestamp_ms=e.t, action=ACTIONS[e.action]))
    t = []
    for e in ev[1500:1500 + n]:
        s = time.perf_counter(); r = c.post('/v1/users/u1/predict', json=dict(contact=e.contact, relationship=e.rel, activity=e.act, part_of_day=e.pod, timestamp_ms=e.t)); t.append((time.perf_counter() - s) * 1000); assert r.status_code == 200
    out['user_predict (learned memory, after 1500 feedback events)'] = pct(t)
    for label, rep in (('appraise_predict cold (all distinct bodies)', False), ('appraise_predict repeated (cache hits)', True)):
        t = []; c2 = TestClient(make_app())
        for i in range(n):
            x = sc[i % len(sc)] if rep else sc[i % len(sc)]; body = dict(snapshot=dict(x['snapshot']), memories=x['memories'])
            if not rep: body['snapshot']['counterpart'] = f'caller-{i}'          # defeat the cache
            s = time.perf_counter(); r = c2.post('/v1/appraise-predict', json=body); t.append((time.perf_counter() - s) * 1000); assert r.status_code == 200
        out[label] = pct(t)
    res = dict(scope='in-process FastAPI TestClient, no network, no LLM; measures framework + logic only', requests_per_case=n, target_p95_ms=3000, results=out)
    (ROOT / 'results').mkdir(exist_ok=True); (ROOT / 'results' / 'serve_latency.json').write_text(json.dumps(res, indent=2)); return res


if __name__ == '__main__':
    for k, v in run()['results'].items(): print(f'{k:62s} {v}')
