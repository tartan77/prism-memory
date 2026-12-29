"""Report generator: reads ONLY real files in results/. Zero invented or vendor scores."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _fmt_pct(v) -> str:
    return f'{v:.2%}' if isinstance(v, (int, float)) else 'N/A'


def generate() -> Path:
    out: list[str] = [
        '# PRISM Memory — measured evaluation',
        '',
        'Generated directly from real JSON files in `results/` via `prism report`. '
        'No vendor scores, paper scores, or mock LLM numbers are included.',
        '',
    ]

    # 1. Core frozen offline benchmark runs
    runs = []
    for p in sorted((ROOT / 'results').glob('*-offline-*.json')):
        runs.append((p, json.loads(p.read_text(encoding='utf-8'))))

    for p, d in runs:
        out.extend([
            f'## {d["run_id"]}',
            f'File: `results/{p.name}`; commit `{d["git_commit"]}`; dataset SHA-256 `{d["dataset_hash"]}`; config SHA-256 `{d["config_hash"]}`.',
            f'Answerer: {d["models"]["answerer"]}. Embedder: {d["models"]["embedder"]}.',
            '',
            '| System | Current accuracy | All accuracy | P@5 | Fixed P@5 | Max fixed P@5 | Recall@5 | F1 | MRR | Mean returned | p95 ms (small corpus) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for s, m in d['metrics'].items():
            out.append(
                f'| {s} | {m["current_accuracy"]:.2%} | {m["accuracy"]:.2%} | {m["precision_at_5"]:.2%} | '
                f'{m["fixed_precision_at_5"]:.2%} | {m["max_fixed_precision"]:.2%} | {m["recall_at_5"]:.2%} | '
                f'{m["f1"]:.2%} | {m["mrr"]:.3f} | {m["returned_mean"]:.2f} | {m["query_p95_ms"]:.2f} |'
            )
        c = d['comparison']
        m = d['metrics']['prism']
        out.extend([
            '',
            f'Comparison: {c["wording"]} **within this offline protocol**. Best comparator: `{c["best_baseline"]}`. '
            f'Absolute gain {c["gain_percentage_points"]:+.2f} pp; relative gain {c["relative_gain_percent"]:+.2f}%; '
            f'persona-cluster bootstrap 95% CI [{c["ci95_percentage_points"][0]:+.2f}, {c["ci95_percentage_points"][1]:+.2f}] pp; '
            f'paired exact McNemar p={c["mcnemar_p"]:.5f}. Current-state denominator: {m["current_questions"]}, all-question denominator: {m["questions"]}.',
            '',
            '| PRISM goal (frozen v0.1-offline) | Measured | Status |',
            '|---|---:|---|',
        ])
        for name, key, threshold in [('P@5', 'precision_at_5', 0.9), ('Recall@5', 'recall_at_5', 0.85), ('F1', 'f1', 0.85), ('MRR', 'mrr', 0.85)]:
            out.append(f'| {name} ≥ {threshold:.0%} | {m[key]:.2%} | {"MET" if m[key] >= threshold else "MISSED"} |')
        out.append('')

    # 2. Extended evaluation (ablations, calibration, reference validity, feedback gain, 10k latency, failure analysis)
    ext_files = sorted((ROOT / 'results').glob('extended-eval-*.json'))
    if ext_files:
        ep = max(ext_files, key=lambda x: x.stat().st_mtime)
        ed = json.loads(ep.read_text(encoding='utf-8'))
        out.extend([
            f'## Extended quantification & ablations (`{ed["run_id"]}`)',
            f'File: `results/{ep.name}`; split: `{ed["split"]}`; dataset SHA-256 `{ed["dataset_hash"]}`; config SHA-256 `{ed["config_hash"]}`.',
            f'Hardware: {ed["hardware"]["platform"]} ({ed["hardware"]["cpu_count"]} CPUs); Python {ed["hardware"]["python"].split()[0]}.',
            '',
            '### Component-by-component ablation study (test set, 300 Qs / 96 current-state)',
            '| Variant | Current acc | Δ Current (pp) | 95% CI (pp) | McNemar p | All acc | Δ All (pp) | P@5 | Recall@5 | F1 | MRR |',
            '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for vname, vm in ed['ablations'].items():
            dc = vm['vs_prism_full_current']
            da = vm['vs_prism_full_all']
            if vm.get('grounded_retrieval_only', True) is False:
                p5 = r5 = f1 = 'n/a*'
                mrr = 'n/a*'
            else:
                p5, r5 = f'{vm["precision_at_5"]:.2%}', f'{vm["recall_at_5"]:.2%}'
                f1, mrr = f'{vm["f1"]:.2%}', f'{vm["mrr"]:.3f}'
            out.append(
                f'| `{vname}` | {vm["current_accuracy"]:.2%} | {dc["delta_pp"]:+.2f} | '
                f'[{dc["ci95_pp"][0]:+.2f}, {dc["ci95_pp"][1]:+.2f}] | {dc["mcnemar_p"]:.4f} | '
                f'{vm["accuracy"]:.2%} | {da["delta_pp"]:+.2f} | {p5} | '
                f'{r5} | {f1} | {mrr} |'
            )
        if any(v.get('grounded_retrieval_only', True) is False for v in ed['ablations'].values()):
            out.extend(['', '`n/a*`: retrieval metrics are excluded when raw-evidence fallback rows are allowed to answer; raw fallback has no grounded belief id.'])
        if 'no_persona_memory' in ed['ablations']:
            note = ed['ablations']['no_persona_memory'].get('interpretation')
            if note:
                out.extend(['', f"Persona Memory ablation note: {note}"])
        out.extend(['', '### Accuracy by question type'])
        qtypes = sorted({t for d0 in ed['baseline_by_type'].values() for t in d0})
        out.append('| Question type | n | bm25 | hybrid | last_write | prism_full | prism + raw ep fallback |')
        out.append('|---|---:|---:|---:|---:|---:|---:|')
        for qt in qtypes:
            n_q = ed['baseline_by_type']['bm25'][qt]['count']
            out.append(
                f'| `{qt}` | {n_q} | {ed["baseline_by_type"]["bm25"][qt]["accuracy"]:.2%} | '
                f'{ed["baseline_by_type"]["hybrid"][qt]["accuracy"]:.2%} | '
                f'{ed["baseline_by_type"]["last_write"][qt]["accuracy"]:.2%} | '
                f'{ed["ablations"]["prism_full"]["by_type"][qt]["accuracy"]:.2%} | '
                f'{ed["ablations"]["with_raw_episode_fallback"]["by_type"][qt]["accuracy"]:.2%} |'
            )

        # Belief dynamics accuracy
        dyn = ed['hidden_truth_dynamics']
        out.extend([
            '',
            f'### Belief dynamics vs hidden ground truth ({dyn["correct_predicates"]}/{dyn["total_predicates"]} = {dyn["overall_accuracy"]:.2%})',
            '| Ground-truth pattern | Correct / Total | Accuracy | Errors (predicted decision) |',
            '|---|---:|---:|---|',
        ])
        for k, v in dyn['by_kind'].items():
            errs = ', '.join(f'{ek}:{ev}' for ek, ev in v['errors'].items()) or 'none'
            out.append(f'| `{k}` | {v["correct"]}/{v["total"]} | {v["accuracy"]:.2%} | {errs} |')

        # Calibration
        cal = ed['calibration']
        out.extend(['', '### Confidence calibration (fit on dev, evaluated on test)'])
        if 'raw' in cal:
            out.extend([
                f'Pairs: {cal["n_dev"]} dev / {cal["n_test"]} test (test positive base rate {cal["base_rate_test"]:.2%}).',
                '',
                '| Method | Brier score (↓) | ECE 10-bin (↓) |',
                '|---|---:|---:|',
                f'| Raw Beta posterior | {cal["raw"]["brier"]:.4f} | {cal["raw"]["ece"]:.4f} |',
                f'| Platt scaling (dev-fit) | {cal["platt"]["brier"]:.4f} | {cal["platt"]["ece"]:.4f} |',
                f'| Isotonic regression (dev-fit) | {cal["isotonic"]["brier"]:.4f} | {cal["isotonic"]["ece"]:.4f} |',
            ])
        else:
            out.append(f'Status: {cal.get("status", "NOT RUN")}')

        # Persona memory operational metrics
        rv = ed['reference_validity']
        fg = ed['feedback_gain']
        st = ed['storage_and_redundancy']
        lt = ed['latency_10k']
        out.extend([
            '',
            '### Operational & reliability metrics',
            '| Metric | Target | Measured | Status |',
            '|---|---:|---:|---|',
            f'| Memory-reference validity (full chain) | 100.00% | {rv["validity_rate"]:.2%} ({rv["valid_refs"]}/{rv["total_returned_refs"]}) | {"MET" if rv["validity_rate"] == 1.0 else "MISSED"} |',
            f'| Feedback gain (current-state, oracle correction) | > 0.00 pp | {fg["gain_pp"]:+.2f} pp ({fg["accuracy_before"]:.2%} → {fg["accuracy_after"]:.2%}) | {"MET" if fg["gain_pp"] > 0 else "MISSED"} |',
        ])
        if 'p95_ms' in lt:
            out.append(
                f'| Warm indexed retrieval p95 at {lt["n_memories"]:,} memories ({lt["n_queries"]} queries) | ≤ 500 ms | '
                f'{lt["p95_ms"]:.2f} ms (p50 {lt["p50_ms"]:.2f} ms, p99 {lt["p99_ms"]:.2f} ms; index build {lt.get("index_build_ms", "N/A")} ms) | {"MET" if lt["target_met"] else "MISSED"} |'
            )
            if 'uncached_rank_rebuild_p50_ms' in lt:
                out.append(
                    f'| Uncached per-query rebuild `rank()` p50 at {lt["n_memories"]:,} memories ({lt["uncached_rank_rebuild_n_queries"]} queries) | report | '
                    f'{lt["uncached_rank_rebuild_p50_ms"]:.2f} ms | DIAGNOSTIC |'
                )
        else:
            out.append('| Warm retrieval p95 at 10,000 memories | ≤ 500 ms | NOT RUN | NOT CERTIFIED |')
        out.extend([
            f'| Raw windows per 100 episodes | report | {st["raw_windows_per_100_episodes"]:.1f} | MEASURED |',
            f'| PRISM active beliefs per 100 episodes | report | {st["prism_beliefs_per_100_episodes"]:.1f} | MEASURED |',
            f'| Storage per 100 episodes (raw → PRISM beliefs) | report | {st["bytes_per_100_episodes_raw_windows"]:,} B → {st["bytes_per_100_episodes_prism_beliefs"]:,} B ({st["compression_ratio_vs_raw_windows"]:.1f}x smaller) | MEASURED |',
        ])

        # Failure analysis
        fa = ed['failure_analysis']
        out.extend([
            '',
            f'### Failure analysis (`prism_full`: {fa["total_errors"]} errors / {fa["total_questions"]} questions)',
            '| Error category | Count | Share of errors |',
            '|---|---:|---:|',
        ])
        for cat, cnt in fa['by_cause'].items():
            share = cnt / fa['total_errors'] if fa['total_errors'] else 0.0
            out.append(f'| `{cat}` | {cnt} | {share:.1%} |')
        out.append('')

    # 3. Companion blocks already measured in results/
    pb = ROOT / 'results' / 'predict_bench.json'
    if pb.exists():
        pbd = json.loads(pb.read_text(encoding='utf-8'))
        out.extend([
            '## Action prediction benchmark (`results/predict_bench.json`)',
            f'Scope: {pbd["scope"]} ({pbd["test_events"]:,} test events).',
            '',
            '| System | Top-1 | Top-3 | Brier (↓) | ECE (↓) | Drift Top-1 | Gain vs A (pp) | 95% CI (pp) |',
            '|---|---:|---:|---:|---:|---:|---:|---|',
        ])
        for name, sm in pbd['systems'].items():
            ci = sm['gain_vs_A_ci95_pp']
            out.append(
                f'| {name} | {sm["top1"]:.2%} | {sm["top3"]:.2%} | {sm["brier"]:.4f} | {sm["ece"]:.4f} | '
                f'{sm["drift_top1_sudden_gradual"]:.2%} | {sm["gain_vs_A_pp"]:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |'
            )
        out.append('')

    ae = ROOT / 'results' / 'appraise_eval.json'
    if ae.exists():
        aed = json.loads(ae.read_text(encoding='utf-8'))
        out.extend([
            '## Situation appraiser floor check (`results/appraise_eval.json`)',
            f'Note: {aed["note"]} ({aed["scenarios"]} scenarios).',
            '',
            '| System | Claim accuracy | Top-1 | Brier (↓) | Unapproved leaks | Conflict F1 (P/R) |',
            '|---|---:|---:|---:|---:|---|',
        ])
        for name, sm in aed['systems'].items():
            cp, cr = sm['conflict_flag_precision_recall']
            out.append(
                f'| {name} | {sm["claim_accuracy"]:.2%} | {sm["top1"]:.2%} | {sm["claim_conf_brier"]:.4f} | '
                f'{sm["unapproved_memory_leaks"]} | {cp:.2f} / {cr:.2f} |'
            )
        out.append('')

    pa_det = ROOT / 'results' / 'persona_action_eval_deterministic_memory_fallback.json'
    if pa_det.exists():
        pad = json.loads(pa_det.read_text(encoding='utf-8'))
        pm = pad['metrics']
        out.extend([
            '## Held-out 4-persona action prediction (`results/persona_action_eval_deterministic_memory_fallback.json`)',
            f"Scope: {pad['scope']}; split: {pad['split']}; test interactions: {pm['total']}.",
            '',
            '| System | Action accuracy | Citation validity | Cited rate | Authorization invariant | Action-only scope | Fallback rate | p50 latency (ms) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|',
            (
                f"| `deterministic_memory_fallback` | {pm['action_accuracy']:.2%} | "
                f"{pm['citation_validity_rate']:.2%} | {pm['cited_rate']:.2%} | "
                f"{pm['authorization_invariant_rate']:.2%} | {pm['action_only_scope_rate']:.2%} | "
                f"{pm['fallback_rate']:.2%} | {pm['latency_ms'].get('p50', 0.0):.2f} |"
            ),
            '',
            'Context-conditioned deterministic baseline: approved+active action beliefs only, '
            'relationship-matched evidence re-weighted by 14-day recency half-life, busy/free activity '
            'compatibility (mismatch weight 0.15), and part-of-day bonus (1.15). '
            'No reply text is requested or scored.',
            '',
        ])
        out.extend([
            '### Real small-model action-only runs',
            'Rows with 192 interactions are the full held-out split; smaller rows are CPU smokes. Models are local Ollama instantiations; any row above the 2B target is labeled as such.',
            '',
            '| Result file | Scope | Model | Rows | LLM/direct rows | Accuracy | Deterministic same-slice | Fallback | Citation validity | Action-only scope | p50 (s) | Wall (s) |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        action_paths = [p for p in (ROOT / 'results').glob('persona_action_eval_*.json')
                        if p.name != 'persona_action_eval_deterministic_memory_fallback.json']
        for path in sorted(action_paths):
            d = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(d.get('metrics'), dict) or 'action_accuracy' not in d['metrics']:
                continue
            mm = d['metrics']
            det = (d.get('deterministic_baseline') or {}).get('action_accuracy')
            llm_rows = (mm.get('modes') or {}).get('llm_agent', 0) + (mm.get('modes') or {}).get('llm_direct', 0)
            det_txt = f'{det:.2%}' if isinstance(det, (int, float)) else 'n/a'
            scope_txt = 'full 192' if mm['total'] == 192 else f"reduced smoke ({mm['total']})"
            model_txt = str(d.get('model') or '')
            if model_txt == 'gemma2:2b':
                model_txt += ' (2.6B, above <=2B target)'
            out.append(
                f"| `results/{path.name}` | {scope_txt} | `{model_txt}` | {mm['total']} | {llm_rows} | "
                f"{mm['action_accuracy']:.2%} | {det_txt} | {mm['fallback_rate']:.2%} | "
                f"{mm['citation_validity_rate']:.2%} | {mm['action_only_scope_rate']:.2%} | "
                f"{mm.get('latency_ms', {}).get('p50', 0.0) / 1000.0:.1f} | {d.get('wall_s', 0.0):.1f} |"
            )
        out.append('')

    # 3c. Dense Tier A runs (BGE-small + MiniLM + real local answerer)
    tier_a = []
    for path in sorted((ROOT / 'results').glob('*-A-*.json')):
        try:
            td = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            continue
        if td.get('tier') != 'A' or not isinstance(td.get('metrics'), dict):
            continue
        tier_a.append((path, td))
    if tier_a:
        best_by_split = {}
        for path, td in tier_a:
            qn = max((m.get('questions', 0) for m in td['metrics'].values() if isinstance(m, dict)), default=0)
            key = (td.get('split'), td.get('limit_per_persona'))
            prev = best_by_split.get(key)
            if prev is None or qn > prev[0] or (qn == prev[0] and path.stat().st_mtime > prev[1].stat().st_mtime):
                best_by_split[key] = (qn, path, td)
        for (split, lim), (qn, path, td) in sorted(best_by_split.items()):
            out.extend([
                f'## Dense Tier A run (`results/{path.name}`)',
                f"Split: `{split}`; per-persona limit: `{lim}`; scope: {td.get('scope')}; "
                f"answerer `{td.get('models', {}).get('answerer')}`; embedder/reranker: "
                f"{td.get('models', {}).get('embedder')} / {td.get('models', {}).get('reranker')}; "
                f"LLM calls: {td.get('llm_calls')}; elapsed: {td.get('elapsed_s', 0.0):.1f} s.",
                '',
                '| System | Questions | Accuracy | Current acc | P@5 | Recall@5 | MRR | p50 (ms) |',
                '|---|---:|---:|---:|---:|---:|---:|---:|',
            ])
            for name, sm in td['metrics'].items():
                out.append(
                    f"| `{name}` | {sm.get('questions', 0)} | {sm.get('accuracy', 0.0):.2%} | "
                    f"{sm.get('current_accuracy', 0.0):.2%} | {sm.get('precision_at_5', 0.0):.2f} | "
                    f"{sm.get('recall_at_5', 0.0):.2f} | {sm.get('mrr', 0.0):.2f} | "
                    f"{sm.get('query_p50_ms', 0.0):.1f} |"
                )
            out.append('')

    # 3d. Public conversational-memory benchmarks (reduced unofficial local harness)
    public_runs = []
    for path in sorted((ROOT / 'results').glob('public_bench_*.json')):
        try:
            pd = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            continue
        if isinstance(pd.get('metrics'), dict) and pd.get('rows'):
            public_runs.append((path, pd))
    for path, pd in sorted(public_runs, key=lambda x: x[0].name):
        out.extend([
            f'## Public conversational-memory benchmark, reduced unofficial run (`results/{path.name}`)',
            f"Scope: {pd.get('scope')}; benchmarks: {', '.join(pd.get('benchmarks', []))}; "
            f"limit_samples: {pd.get('limit_samples')}; LoCoMo questions/sample: {pd.get('questions_per_sample_locomo')}; "
            f"answerer: `{(pd.get('models') or {}).get('answerer')}`; judge: `{(pd.get('models') or {}).get('judge')}`; "
            f"wall: {pd.get('wall_s', 0.0):.1f} s.",
            '',
            '| System | Questions | Answer errors | Adapter errors | Retrieval hit rate | Answer acc (deterministic) | Answer acc (LLM judge) |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ])
        for name, sm in pd['metrics'].items():
            judge = sm.get('answer_accuracy_llm_judge')
            judge_txt = f'{judge:.2%}' if isinstance(judge, (int, float)) else 'n/a'
            adapter_errors = ((pd.get('system_meta') or {}).get(name) or {}).get('adapter_errors')
            adapter_txt = str(adapter_errors) if adapter_errors is not None else 'n/a'
            out.append(
                f"| `{name}` | {sm.get('questions', 0)} | {sm.get('errors', 0)} | {adapter_txt} | "
                f"{sm.get('retrieval_hit_rate', 0.0):.2%} | "
                f"{sm.get('answer_accuracy_deterministic', 0.0):.2%} | {judge_txt} |"
            )
        out.extend([
            '',
            'This is a reduced local run on public data with deterministic normalized answer matching '
            '(not an official LongMemEval/LoCoMo submission, and no official judge is claimed).',
            '',
        ])

    # 3e. Matched-protocol PRISM vs Mem0/A-MEM runs
    matched_runs = []
    for path in sorted((ROOT / 'results').glob('*-matched-*.json')):
        try:
            md = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            continue
        if isinstance(md.get('metrics'), dict) and md.get('rows'):
            matched_runs.append((path, md))
    if matched_runs:
        path, md = max(matched_runs, key=lambda x: x[0].stat().st_mtime)
        out.extend([
            f'## Matched-protocol PRISM vs Mem0/A-MEM run (`results/{path.name}`)',
            f"Scope: {md.get('scope')}; split: `{md.get('split')}`; personas: {', '.join(md.get('personas', []))}; "
            f"questions/persona: {md.get('questions_per_persona')}; answerer: "
            f"`{(md.get('models') or {}).get('answerer')}`; embedder: {((md.get('models') or {}).get('embedder'))}; "
            f"elapsed: {md.get('elapsed_s', 0.0):.1f} s.",
            '',
            '| System | Questions | Accuracy | Current acc | Retrieval hit rate | P@5 | Recall@5 | MRR | p50 (ms) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for name, sm in md['metrics'].items():
            out.append(
                f"| `{name}` | {sm.get('questions', 0)} | {sm.get('accuracy', 0.0):.2%} | "
                f"{sm.get('current_accuracy', 0.0):.2%} | {sm.get('retrieval_hit_rate', 0.0):.2%} | "
                f"{sm.get('precision_at_5', 0.0):.2f} | {sm.get('recall_at_5', 0.0):.2f} | "
                f"{sm.get('mrr', 0.0):.2f} | {sm.get('query_p50_ms', 0.0):.1f} |"
            )
        out.extend([
            '',
            'Reduced matched-protocol local comparison; it is not the full 300-question test split unless all '
            '12 personas x 25 questions were run.',
            '',
        ])

    # 3f. Real BGE-small + MiniLM cross-encoder retrieval diagnostic
    bge_path = ROOT / 'results' / 'retrieval_bge_test_full.json'
    if not bge_path.exists():
        candidates = sorted((ROOT / 'results').glob('retrieval_bge_*.json'),
                            key=lambda x: x.stat().st_mtime)
        bge_path = candidates[-1] if candidates else None
    if bge_path and bge_path.exists():
        bd = json.loads(bge_path.read_text(encoding='utf-8'))
        out.extend([
            f'## Retrieval diagnostic: lexical vs real BGE-small + MiniLM reranker (`results/{bge_path.name}`)',
            f"Scope: {bd.get('scope')}; split: `{bd.get('split')}`; limit/persona: `{bd.get('limit_per_persona')}`; "
            f"complete full 300: `{bd.get('complete_full_300')}`; embedder: `{(bd.get('models') or {}).get('embedder')}`; "
            f"reranker: `{(bd.get('models') or {}).get('reranker')}`; model load: {bd.get('model_load_s', 0.0):.1f} s; "
            f"elapsed: {bd.get('elapsed_s', 0.0):.1f} s.",
            '',
            '| System | Questions | Accuracy | Current acc | P@5 | Recall@5 | F1 | MRR | p50 ms | p95 ms | Reranker used |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for name, sm in bd['metrics'].items():
            out.append(
                f"| `{name}` | {sm.get('questions', 0)} | {sm.get('accuracy', 0.0):.2%} | "
                f"{sm.get('current_accuracy', 0.0):.2%} | {sm.get('precision_at_5', 0.0):.2%} | "
                f"{sm.get('recall_at_5', 0.0):.2%} | {sm.get('f1', 0.0):.2%} | {sm.get('mrr', 0.0):.3f} | "
                f"{sm.get('query_p50_ms', 0.0):.1f} | {sm.get('query_p95_ms', 0.0):.1f} | "
                f"{sm.get('reranker_used_rate', 0.0):.0%} |"
            )
        out.extend([
            '',
            'This is a retrieval/answer diagnostic under the shared deterministic closed-option rule, using real '
            '`BAAI/bge-small-en-v1.5` embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking; it is not the '
            'LLM Tier A benchmark and not an official score.',
            '',
        ])

    # 3g. Small-model action prediction through FastAPI
    fa_path = ROOT / 'results' / 'persona_action_fastapi_qwen3_06b_smoke.json'
    if fa_path.exists():
        fd = json.loads(fa_path.read_text(encoding='utf-8'))
        fm = fd.get('metrics', {})
        out.extend([
            f'## Action prediction through FastAPI (`results/{fa_path.name}`)',
            f"Scope: {fd.get('scope')}; model: `{fd.get('model')}`; rows: {fd.get('rows_total')}/{fd.get('expected_full_total')}; "
            f"complete full 192: `{fd.get('complete_full_192')}`; split: `{fd.get('split')}`.",
            '',
            '| Metric | Measured |',
            '|---|---:|',
            f"| Action accuracy | {fm.get('action_accuracy', 0.0):.2%} |",
            f"| Fallback rate | {fm.get('fallback_rate', 0.0):.2%} |",
            f"| Authorization invariant | {fm.get('authorization_invariant_rate', 0.0):.2%} |",
            f"| Action-only scope | {fm.get('action_only_scope_rate', 0.0):.2%} |",
            f"| HTTP wall p50 / p95 (ms) | {fm.get('http_wall_ms', {}).get('p50', 0.0):.1f} / {fm.get('http_wall_ms', {}).get('p95', 0.0):.1f} |",
            f"| Internal latency p50 / p95 (ms) | {fm.get('internal_latency_ms', {}).get('p50', 0.0):.1f} / {fm.get('internal_latency_ms', {}).get('p95', 0.0):.1f} |",
            '',
            f"Comparison note: {fd.get('comparison_note', '')}",
            '',
        ])

    # 3h. Dev-only rule-hard paraphrased free-text challenge
    pc_path = ROOT / 'results' / 'paraphrase_challenge_dev_qwen3_06b.json'
    if pc_path.exists():
        pc = json.loads(pc_path.read_text(encoding='utf-8'))
        pcm = pc.get('metrics') or {}
        out.extend([
            f'## Rule-hard paraphrase challenge, dev-only (`results/{pc_path.name}`)',
            f"Scope: {pc.get('scope')}; split: `{pc.get('split')}`; dataset: `{pc.get('dataset_path')}` "
            f"(sha256 `{str(pc.get('dataset_sha256', ''))[:16]}...`); complete: `{pc.get('complete')}`; "
            f"answerer: `{(pc.get('models') or {}).get('answerer')}`; embedder: `{(pc.get('models') or {}).get('embedder')}`; "
            f"reranker: `{(pc.get('models') or {}).get('reranker')}`; elapsed: {pc.get('elapsed_s', 0.0):.1f} s.",
            '',
            '| System | Questions | Accuracy | Delta vs rules_lexical (pp) | Answer in options | Abstain | Mean grounded docs | Total p50 ms | Total p95 ms | Retrieval p50 ms | LLM p50 ms | Fallback rate | Evidence valid |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for name, sm in pcm.items():
            if not sm.get('questions'):
                continue
            delta = sm.get('delta_vs_rules_lexical_pp')
            delta_txt = 'n/a' if delta is None else f'{delta:+.2f}'
            fb = sm.get('fallback_rate')
            fb_txt = 'n/a' if fb is None else f'{fb:.2%}'
            ev = sm.get('evidence_valid_rate')
            ev_txt = 'n/a' if ev is None else f'{ev:.2%}'
            latency = sm.get('latency_ms') or {}
            retrieval = sm.get('retrieval_ms') or {}
            total_p50 = (
                float(latency.get('p50', 0.0)) + float(retrieval.get('p50', 0.0))
                if latency.get('p50') is not None and retrieval.get('p50') is not None else None
            )
            total_p95 = (
                float(latency.get('p95', 0.0)) + float(retrieval.get('p95', 0.0))
                if latency.get('p95') is not None and retrieval.get('p95') is not None else None
            )
            total_p50_txt = f'{total_p50:.1f}' if total_p50 is not None else 'n/a'
            total_p95_txt = f'{total_p95:.1f}' if total_p95 is not None else 'n/a'
            ret_p50_txt = f"{float(retrieval['p50']):.1f}" if retrieval.get('p50') is not None else 'n/a'
            llm_p50_txt = f"{float(latency['p50']):.1f}" if latency.get('p50') is not None else 'n/a'
            out.append(
                f"| `{name}` | {sm.get('questions', 0)} | {sm.get('accuracy', 0.0):.2%} | "
                f"{delta_txt} | {sm.get('answer_in_options_rate', 0.0):.2%} | "
                f"{sm.get('abstain_rate', 0.0):.2%} | {sm.get('mean_grounded_returned', 0.0):.2f} | "
                f"{total_p50_txt} | {total_p95_txt} | {ret_p50_txt} | {llm_p50_txt} | "
                f"{fb_txt} | {ev_txt} |"
            )
        out.extend([
            '',
            'Dev-only paraphrase challenge: visible query text omits dataset predicate identifiers, while persona '
            'events, natural-language answers/options and timestamps are preserved from dev. It is not the frozen '
            'test protocol and no test-split data is used.',
            '',
        ])

    sl = ROOT / 'results' / 'serve_latency.json'
    if sl.exists():
        sld = json.loads(sl.read_text(encoding='utf-8'))
        out.extend([
            '## Inference API latency (`results/serve_latency.json`)',
            f'Scope: {sld["scope"]} ({sld["requests_per_case"]} requests/case; target p95 ≤ {sld["target_p95_ms"]} ms).',
            '',
            '| Endpoint case | p50 (ms) | p95 (ms) | p99 (ms) |',
            '|---|---:|---:|---:|',
        ])
        for case, vals in sld['results'].items():
            out.append(f'| {case} | {vals["p50_ms"]:.3f} | {vals["p95_ms"]:.3f} | {vals["p99_ms"]:.3f} |')
        out.append('')

    ag = ROOT / 'results' / 'agentic_eval.json'
    if ag.exists():
        agd = json.loads(ag.read_text(encoding='utf-8'))
        out.extend([
            f'## Real LLM agentic evaluation (`results/agentic_eval.json`, model `{agd["model"]}`)',
            f'Scenarios: {agd["scenarios"]}; agent claim acc: {agd["agent_claim_accuracy"]:.2%}; agent top-1: {agd["agent_top1"]:.2%}; '
            f'rules claim acc: {agd["rules_claim_accuracy"]:.2%}; fallback rate: {agd["fallback_rate"]:.2%}; '
            f'unapproved leaks: {agd["unapproved_leaks"]}; p50 {agd["p50_ms"]:.1f} ms / p95 {agd["p95_ms"]:.1f} ms; '
            f'LLM calls: {agd["llm_calls"]}, tokens: {agd["tokens"]}.',
        ])
        ag_rows = agd.get('rows') or []
        llm_rows = [r for r in ag_rows if r.get('mode') == 'llm_agent']
        if ag_rows:
            llm_claim = sum(bool(r.get('agent_claim_ok')) for r in llm_rows) / len(llm_rows) if llm_rows else 0.0
            llm_top1 = sum(bool(r.get('agent_top1')) for r in llm_rows) / len(llm_rows) if llm_rows else 0.0
            reasons = sorted({str(r.get('reason')) for r in ag_rows if r.get('mode') != 'llm_agent'})
            out.append(f'LLM-led rows: {len(llm_rows)}/{len(ag_rows)}; within those rows claim accuracy {llm_claim:.2%} and top-1 {llm_top1:.2%}. '
                       f'Fallback rows use the rule appraiser; fallback reasons observed: {", ".join(reasons) or "none"}. '
                       'This is a real local CPU model run, not a 7B/Qwen result.')
        out.append('')

    ami = ROOT / 'results' / 'ami2018_real_eval.json'
    if ami.exists():
        ad = json.loads(ami.read_text(encoding='utf-8'))
        comp = ad['episode_compression']
        out.extend([
            f'## Real public dataset: AMI 2018 notifications (`results/ami2018_real_eval.json`)',
            f'Protocol: {ad.get("protocol", "n/a")}',
            f'Users: {ad["users_evaluated"]}; raw rows loaded: {ad["total_raw_rows_loaded"]:,}; test events: {ad["total_test_events"]:,} '
            f'(quick-attend ≤120 s base rate {ad["positive_rate_quick_attend_120s"]:.2%}); '
            f'dataset SHA-256 `{ad["dataset_sha256"][:16]}…`.',
            f'Episode de-duplication on train split: {comp["train_raw_windows"]:,} raw notifications → {comp["train_episodes"]:,} episodes ({comp["ratio"]:.2f}x compression).',
            '',
            '| System | Top-1 accuracy | Brier (↓) | ECE 10-bin (↓) |',
            '|---|---:|---:|---:|',
        ])
        for name, sm in ad['systems'].items():
            out.append(f'| `{name}` | {sm["top1_accuracy"]:.2%} | {sm["brier"]:.4f} | {sm["ece"]:.4f} |')
        vsf = ad['prism_vs_flat_window_beta']
        bc = ad['best_comparator_vs_prism']
        out.extend([
            '',
            f'PRISM (`prism_episode_beta`) vs `flat_window_beta`: {vsf["delta_pp"]:+.2f} pp (user-cluster bootstrap 95% CI [{vsf["user_bootstrap_ci95_pp"][0]:+.2f}, {vsf["user_bootstrap_ci95_pp"][1]:+.2f}] pp).',
            f'**Best non-PRISM system: `{bc["best_comparator"]}` — PRISM delta {bc["delta_pp"]:+.2f} pp.**',
        ])
        if 'prism_vs_last_write' in ad:
            vlw = ad['prism_vs_last_write']
            out.append(f'PRISM vs `last_write`: {vlw["delta_pp"]:+.2f} pp (95% CI [{vlw["user_bootstrap_ci95_pp"][0]:+.2f}, {vlw["user_bootstrap_ci95_pp"][1]:+.2f}] pp).')
        if ad.get('half_life_days'):
            out.append('Half-life chosen on validation slice (days): ' + ', '.join(f'`{k}`: {v}' for k, v in ad['half_life_days'].items()) + '.')
        if 'ablation_steps' in ad:
            out.extend([
                '',
                '### AMI 2018 ablation ladder (each step adds one component)',
                '| Step (new row vs previous row) | Δ Top-1 (pp) | 95% CI (pp) |',
                '|---|---:|---|',
            ])
            for step, val in ad['ablation_steps'].items():
                ci = val['user_bootstrap_ci95_pp']
                out.append(f'| `{step}` | {val["delta_pp"]:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |')
            out.extend([
                '',
                'Reading note: this is an adapter-local replay predictor that uses the ledger `episodes()` grouping, not the full belief engine. '
                'The ladder separates contemporaneous context (time of day, screen state) from memory mechanics (decay, quality cap, episode grouping). '
                'On AMI 2018 the gain comes from screen state; episode grouping does not add accuracy, and the best non-PRISM row is whichever ablation step scores highest.',
                '',
            ])
        else:
            out.append('')

    p4 = ROOT / 'results' / 'personas4_eval.json'
    if p4.exists():
        pd = json.loads(p4.read_text(encoding='utf-8'))
        out.extend([
            f'## Rich 4-persona, 4-relationship benchmark (`results/personas4_eval.json`)',
            f'Personas: {pd["total_personas"]} (`aarav`, `meera`, `kabir`, `ananya`); relationships: {", ".join(pd["relationships"])}; '
            f'{pd["total_observations"]:,} observations → {pd["total_episodes"]:,} episodes; {pd["total_test_interactions"]} chronological test interactions.',
            '',
            '| System | Top-1 | Top-2 | Brier (↓) |',
            '|---|---:|---:|---:|',
        ])
        for name, sm in pd['systems'].items():
            out.append(f'| `{name}` | {sm["top1"]:.2%} | {sm["top2"]:.2%} | {sm["brier"]:.4f} |')
        out.extend([
            '',
            f'PRISM vs `flat_rel_no_decay`: {pd["prism_vs_flat_delta_pp"]:+.2f} pp; vs `M0_global_majority`: {pd["prism_vs_m0_delta_pp"]:+.2f} pp.',
            '',
            '| Persona | Profile | Observations | Episodes | Flat Top-1 | PRISM Top-1 |',
            '|---|---|---:|---:|---:|---:|',
        ])
        for uid, info in pd['per_persona'].items():
            out.append(f'| `{uid}` | {info["label"]} | {info["total_observations"]} | {info["total_episodes"]} | {info["flat_top1"]:.2%} | {info["prism_top1"]:.2%} |')
        out.append('')
        out.append('PRISM Top-1 accuracy by relationship: ' + ', '.join(f'`{k}`: {v:.2%}' for k, v in pd['prism_accuracy_by_relationship'].items()) + '.')
        out.append('')

    # 3b. External baseline smoke tests (not benchmark comparisons)
    smoke_status = {}
    for key, label in [('baseline_smoke_mem0.json', 'Mem0 OSS'), ('baseline_smoke_amem.json', 'A-MEM')]:
        sp = ROOT / 'results' / key
        if not sp.exists():
            continue
        sm = json.loads(sp.read_text(encoding='utf-8'))
        smoke_status[label] = sm.get('status')
        out.extend([
            f'## External baseline smoke test: {label} (`results/{key}`)',
            f'- Package/adapter: `{sm["package"]}` / `{sm["adapter"]}`; status: **{sm["status"]}**.',
            f'- Real model: `{sm["model"]}`; embedder: {sm["embedder"]}.',
            f'- Smoke size: {sm["smoke_items"]} items, {sm["adds_ok"]} adds ok, {sm["searches"]} searches, {sm["errors"]} adapter errors.',
            f'- Scope: {sm["scope"]}.',
            '- Observations: ' + ' '.join(sm.get('observations', [])),
            '',
        ])

    # 4. Honest NOT RUN items
    def _smoke_line(label, default):
        status = smoke_status.get(label)
        if status == 'smoke_passed':
            key = 'baseline_smoke_mem0.json' if label == 'Mem0 OSS' else 'baseline_smoke_amem.json'
            return f'5-item live smoke test passed (`results/{key}`).'
        if status:
            return f'smoke test status `{status}`.'
        return default
    has_public = bool(public_runs)
    has_matched = bool(matched_runs)
    has_external_public = any(
        any(k in (pd.get('metrics') or {}) for k in ('mem0', 'amem'))
        for _path, pd in public_runs
    )
    has_matched_external = False
    if matched_runs:
        newest_matched = max(matched_runs, key=lambda x: x[0].stat().st_mtime)[1]
        has_matched_external = any(k in newest_matched.get('metrics', {}) for k in ('mem0', 'amem'))
    external_note = (
        'Reduced local matched/public comparisons were run and are reported above, but the full matched '
        '300-question test-set comparison and official benchmark scores are `NOT RUN`.'
        if has_matched_external or has_external_public
        else 'Full matched-protocol benchmark comparison is `NOT RUN` (only 5-item live smoke tests were run; smoke tests are not accuracy benchmarks).'
    )
    dense_note = (
        'Measured in the main evaluator on the scope shown above; the full test-split Tier A run is `NOT RUN`.'
        if tier_a
        else '`NOT RUN` in the main offline eval runner (`sentence-transformers` is isolated in baseline venvs, not the slim root `.venv`).'
    )
    public_note = (
        'A reduced unofficial local run is reported above; official LongMemEval/LoCoMo scores and full datasets are `NOT RUN` (no official judge installed).'
        if has_public
        else '`NOT RUN` (public datasets and official judge not installed).'
    )
    out.extend([
        '## Not run / incomplete scopes (requires external packages, datasets, or live LLM endpoints)',
        '- **Mem0 OSS (`mem0ai[nlp]==2.2.1`)**: Adapter implemented at `baselines/mem0/adapter.py`; '
        + _smoke_line('Mem0 OSS', '`NOT RUN` (dedicated venv and real LLM/embedder not executed).') + ' ' + external_note,
        '- **A-MEM (`WujiangXu/A-mem-sys`)**: Adapter implemented at `baselines/amem/adapter.py`; '
        + _smoke_line('A-MEM', '`NOT RUN` (pinned commit repo and Chroma/LLM environment not executed).') + ' ' + external_note,
        '- **Dense BGE-small + MiniLM cross-encoder Tier A (LLM answerer)**: ' + dense_note
        + (' A real BGE+MiniLM retrieval diagnostic is reported above; it uses the deterministic answer rule and is not the LLM Tier A benchmark.' if bge_path and bge_path.exists() else ''),
        '- **Qwen2.5-7B live-LLM / QLoRA evaluation**: `NOT RUN` and superseded; no 7B result exists. Use the <=2B action-only workflow in `notebooks/PRISM_Small_Model_Action_Only.ipynb`.',
        '- **LongMemEval (reduced / S) and LoCoMo**: ' + public_note,
        '- **Demo video recordings**: `NOT RUN` (out of scope for this pass; script ready in `docs/DEMO_VIDEO_SCRIPT.md`).',
        '',
        '## Interpretation notes',
        '- The offline `hybrid` comparator is BM25 + lexical TF-IDF, not BGE + neural reranker; all offline systems share the exact same deterministic closed-option answer rule.',
        '- `configs/frozen.yaml` was not modified; the extended suite lives in a separate `extended-eval-*.json` artifact.',
        '- One question equals 0.33 pp out of 300 total questions, or 1.04 pp out of 96 current-state questions.',
        '- The synthetic PRISM-Persona dataset uses templated predicates and closed options; external public benchmarks and real Worklet 1 samples are still required before claiming real-world generalization.',
    ])

    p = ROOT / 'docs' / 'EVALUATION.md'
    p.write_text('\n'.join(out) + '\n', encoding='utf-8')
    return p
