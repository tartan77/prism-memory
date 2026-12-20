"""python -m prism_memory.predict.bench  -> results/predict_bench.json"""
import json, copy
import numpy as np
from pathlib import Path
from .sim import make_user, DAY
from .model import Memory, Routed

ROOT = Path(__file__).resolve().parents[3]
SYSTEMS = {
    'M0 no memory (global counts)': dict(levels=('global',)),
    'A flat (rel,activity) no decay': dict(levels=('rel_act',)),
    'B A + decay': dict(levels=('rel_act',), decay=True),
    'C hierarchy top-down + decay': dict(levels=('global', 'rel', 'rel_act'), decay=True),
    'D C + bottom-up contact (bidirectional)': dict(levels=('global', 'rel', 'rel_act'), contact=True, decay=True),
    'F router: contact OR pattern (hard choice)': dict(levels=('global', 'rel', 'rel_act'), router=True, decay=True),
    'E D + time-of-day level': dict(levels=('global', 'rel', 'rel_act', 'rel_act_pod'), contact=True, decay=True),
}
HLS = [14, 30, 60, 120]


def build(cfg, hl):
    kw = {k: v for k, v in cfg.items() if k not in ('decay', 'router')}
    if cfg.get('router'): kw.pop('contact', None); return Routed(**kw, hl=hl)
    return Memory(**kw, hl=hl)


def prequential(mk, ev, lo, hi, learn=True):
    m = mk; out = []
    for e in ev[:lo]: m.update(e)
    for e in ev[lo:hi]:
        out.append(m.predict(e))
        if learn: m.update(e)
    return out


def metrics(P, ys):
    P = np.array(P); ys = np.array(ys); top = P.argmax(1); conf = P.max(1)
    t3 = np.mean([y in np.argsort(-p)[:3] for p, y in zip(P, ys)])
    brier = np.mean(((P - np.eye(4)[ys]) ** 2).sum(1)); ece = 0.
    for b in range(10):
        s = (conf > b / 10) & (conf <= (b + 1) / 10)
        if s.any(): ece += s.mean() * abs((top[s] == ys[s]).mean() - conf[s].mean())
    return dict(top1=float((top == ys).mean()), top3=float(t3), brier=float(brier), ece=float(ece))


def tune(cfg, ev, split):
    if not cfg.get('decay'): return None
    a, b = int(split * .7), split
    return max(HLS, key=lambda h: np.mean(np.array(
        [p.argmax() for p in prequential(build(cfg, h), ev, a, b)]) == [e.action for e in ev[a:b]]))


def run(seeds=range(5)):
    rows = {n: [] for n in SYSTEMS}; correct = {n: [] for n in SYSTEMS}; drift = {n: [] for n in SYSTEMS}; hls = {n: [] for n in SYSTEMS}
    for seed in seeds:
        for ui, dr in enumerate(['sudden', 'gradual', 'none']):
            ev, cells, d0 = make_user(1000 * seed + ui, dr); split = int(len(ev) * .7); ys = [e.action for e in ev[split:]]
            for n, cfg in SYSTEMS.items():
                hl = tune(cfg, ev, split); hls[n].append(hl)
                m = build(cfg, hl)
                for mode in ('online', 'frozen'):
                    mm = copy.deepcopy(m) if mode == 'online' else m
                    P = prequential(mm, ev, split, len(ev), learn=(mode == 'online'))
                    if mode == 'online':
                        rows[n].append(metrics(P, ys)); correct[n].extend(int(p.argmax() == y) for p, y in zip(P, ys))
                    else:
                        drift[n].append(metrics(P, ys)['top1'])
                # drift-recovery: online accuracy on drifted cells, days 100..140 (inside test window)
                m2 = build(cfg, hl); P2 = prequential(m2, ev, split, len(ev)); idx = [i for i, e in enumerate(ev[split:]) if (e.rel, e.act) in cells and d0 <= e.t < d0 + 40 * DAY]
                rows[n][-1]['drift_acc'] = float(np.mean([P2[i].argmax() == ys[i] for i in idx])) if idx else None
    rng = np.random.default_rng(91); base = np.array(correct['A flat (rel,activity) no decay']); res = {}
    for n in SYSTEMS:
        r = rows[n]; d = {k: float(np.mean([x[k] for x in r])) for k in ('top1', 'top3', 'brier', 'ece')}
        dv = [x['drift_acc'] for x in r if x['drift_acc'] is not None]; d['drift_top1_sudden_gradual'] = float(np.mean(dv))
        d['frozen_top1'] = float(np.mean(drift[n])); d['online_gain_over_frozen_pp'] = (d['top1'] - d['frozen_top1']) * 100
        diff = np.array(correct[n]) - base; bs = rng.choice(diff, (2000, len(diff))).mean(1)
        d['gain_vs_A_pp'] = float(diff.mean() * 100); d['gain_vs_A_ci95_pp'] = [float(np.percentile(bs, 2.5) * 100), float(np.percentile(bs, 97.5) * 100)]
        d['half_lives'] = sorted({h for h in hls[n] if h}); res[n] = d
    out = {'scope': 'synthetic; 5 seeds x 3 users (sudden/gradual/no drift); last 30% of each timeline is the test; half-life tuned on the train tail only',
           'test_events': len(base), 'systems': res}
    (ROOT / 'results').mkdir(exist_ok=True); (ROOT / 'results' / 'predict_bench.json').write_text(json.dumps(out, indent=2)); return out


if __name__ == '__main__':
    o = run(); print(f"test events: {o['test_events']}")
    for n, d in o['systems'].items():
        print(f"{n:44s} top1 {d['top1']:.3f} top3 {d['top3']:.3f} brier {d['brier']:.3f} ece {d['ece']:.3f} drift {d['drift_top1_sudden_gradual']:.3f} frozen {d['frozen_top1']:.3f} gainA {d['gain_vs_A_pp']:+.2f}pp CI{[round(x,2) for x in d['gain_vs_A_ci95_pp']]}")
