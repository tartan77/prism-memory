"""python -m prism_memory.appraise.eval  -> results/appraise_eval.json"""
import json
from collections import defaultdict
from pathlib import Path
from .scenarios import build
from .appraiser import appraise, predict

ROOT = Path(__file__).resolve().parents[3]
SYSTEMS = {'no memory': dict(drop=True), 'naive memory (ignores status and context)': dict(gate=False, match=False), 'gated appraiser (approved + context-matched)': {}}


def scenarios():
    s = build(); extra = ROOT / 'data' / 'scenarios_extra.json'
    return s + (json.loads(extra.read_text()) if extra.exists() else [])


def run():
    sc = scenarios(); res = {}
    for name, cfg in SYSTEMS.items():
        ok = []; t1 = []; t2 = []; t3 = []; br = []; leak = 0; flags = defaultdict(lambda: [0, 0, 0]); per = defaultdict(list)
        for x in sc:
            mems = [] if cfg.get('drop') else x['memories']; st = {m['id']: m['status'] for m in x['memories']}
            a = appraise(x['snapshot'], mems, gate=cfg.get('gate', True), match=cfg.get('match', True)); r = [p[0] for p in predict(x['snapshot'], a)]
            c = a['claim'] == x['expected_claim']; ok.append(c); per[x['template']].append(c)
            t1.append(r[0] == x['expected_action']); t2.append(x['expected_action'] in r[:2]); t3.append(x['expected_action'] in r[:3]); br.append((a['confidence'] - c) ** 2)
            leak += sum(st[e] != 'approved' for e in a['evidence'])
            for f in ('conflict', 'missing'):
                e, g = f in x['expected_flags'], f in a['flags']; flags[f][0] += e and g; flags[f][1] += g; flags[f][2] += e
        n = len(sc); res[name] = dict(claim_accuracy=sum(ok) / n, top1=sum(t1) / n, top2=sum(t2) / n, top3=sum(t3) / n, claim_conf_brier=sum(br) / n, unapproved_memory_leaks=leak,
                                       conflict_flag_precision_recall=[flags['conflict'][0] / max(1, flags['conflict'][1]), flags['conflict'][0] / max(1, flags['conflict'][2])],
                                       missing_flag_precision_recall=[flags['missing'][0] / max(1, flags['missing'][1]), flags['missing'][0] / max(1, flags['missing'][2])],
                                       claim_accuracy_by_template={k: sum(v) / len(v) for k, v in per.items()})
    extra_note = ' plus 3 hand-authored scenarios in data/scenarios_extra.json' if (ROOT / 'data' / 'scenarios_extra.json').exists() else ''
    out = dict(scenarios=len(sc), note=f'labels written by hand in scenarios.py{extra_note}; rules and labels share one author, so treat as a floor check, not an independent score', systems=res)
    (ROOT / 'results').mkdir(exist_ok=True); (ROOT / 'results' / 'appraise_eval.json').write_text(json.dumps(out, indent=2)); return out


if __name__ == '__main__':
    o = run(); print('scenarios', o['scenarios'])
    for n, d in o['systems'].items():
        print(f"{n:46s} claim {d['claim_accuracy']:.3f} top1 {d['top1']:.3f} top2 {d['top2']:.3f} top3 {d['top3']:.3f} brier {d['claim_conf_brier']:.3f} leaks {d['unapproved_memory_leaks']} conflictPR {[round(v,2) for v in d['conflict_flag_precision_recall']]} missingPR {[round(v,2) for v in d['missing_flag_precision_recall']]}")
    print({k: round(v, 2) for k, v in o['systems']['naive memory (ignores status and context)']['claim_accuracy_by_template'].items() if v < 1})
