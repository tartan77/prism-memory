# PRISM Memory — measured evaluation

Generated directly from real JSON files in `results/` via `prism report`. No vendor scores, paper scores, or mock LLM numbers are included.

## test-offline-75495095f7
File: `results/test-offline-75495095f7.json`; commit `f4a212c331120b7ca32716dd3ffe9a5cd03702f8`; dataset SHA-256 `318075b2a607d9ed49ebc36705144139fdc13831cc9cbdad7c8dcdfc4acab641`; config SHA-256 `5da094afb01a1ef1b45504cce13c3e393b4eaa5b906f09a237d88a2a345e9669`.
Answerer: deterministic shared closed-option rule; no LLM. Embedder: TF-IDF lexical fallback.

| System | Current accuracy | All accuracy | P@5 | Fixed P@5 | Max fixed P@5 | Recall@5 | F1 | MRR | Mean returned | p95 ms (small corpus) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 69.79% | 41.00% | 30.00% | 20.00% | 50.00% | 70.00% | 42.00% | 1.000 | 4.32 | 3.65 |
| hybrid | 70.83% | 41.67% | 36.25% | 26.25% | 50.00% | 76.25% | 49.14% | 1.000 | 4.32 | 12.93 |
| last_write | 67.71% | 37.67% | 83.98% | 50.00% | 50.00% | 100.00% | 91.29% | 0.977 | 2.84 | 2.91 |
| prism | 90.62% | 66.67% | 73.96% | 25.42% | 50.00% | 54.58% | 62.81% | 0.740 | 1.22 | 23.82 |

Comparison: improves **within this offline protocol**. Best comparator: `hybrid`. Absolute gain +19.79 pp; relative gain +27.94%; persona-cluster bootstrap 95% CI [+16.67, +22.92] pp; paired exact McNemar p=0.00055. Current-state denominator: 96, all-question denominator: 300.

| PRISM goal (frozen v0.1-offline) | Measured | Status |
|---|---:|---|
| P@5 ≥ 90% | 73.96% | MISSED |
| Recall@5 ≥ 85% | 54.58% | MISSED |
| F1 ≥ 85% | 62.81% | MISSED |
| MRR ≥ 85% | 73.96% | MISSED |

## test-offline-ce798b8733
File: `results/test-offline-ce798b8733.json`; commit `138c892d2f0a8a4e1ff72036f27a0e9f2835f589`; dataset SHA-256 `318075b2a607d9ed49ebc36705144139fdc13831cc9cbdad7c8dcdfc4acab641`; config SHA-256 `b53f4e7dc7380fc29b3e79482a710b6821644817936593cca99eef5cefaa9d82`.
Answerer: deterministic shared closed-option rule; no LLM. Embedder: TF-IDF lexical fallback.

| System | Current accuracy | All accuracy | P@5 | Fixed P@5 | Max fixed P@5 | Recall@5 | F1 | MRR | Mean returned | p95 ms (small corpus) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 67.71% | 40.00% | 30.00% | 20.00% | 50.00% | 70.00% | 42.00% | 1.000 | 4.32 | 5.09 |
| hybrid | 71.88% | 42.33% | 35.62% | 25.63% | 50.00% | 75.62% | 48.43% | 1.000 | 4.32 | 15.37 |
| last_write | 67.71% | 37.67% | 83.98% | 50.00% | 50.00% | 100.00% | 91.29% | 0.977 | 2.84 | 6.03 |
| prism | 89.58% | 66.33% | 73.15% | 24.72% | 50.00% | 53.61% | 61.87% | 0.736 | 1.24 | 20.98 |

Comparison: improves **within this offline protocol**. Best comparator: `hybrid`. Absolute gain +17.71 pp; relative gain +24.64%; persona-cluster bootstrap 95% CI [+14.58, +20.83] pp; paired exact McNemar p=0.00232. Current-state denominator: 96, all-question denominator: 300.

| PRISM goal (frozen v0.1-offline) | Measured | Status |
|---|---:|---|
| P@5 ≥ 90% | 73.15% | MISSED |
| Recall@5 ≥ 85% | 53.61% | MISSED |
| F1 ≥ 85% | 61.87% | MISSED |
| MRR ≥ 85% | 73.61% | MISSED |

## Extended quantification & ablations (`extended-eval-test-9511c701bb`)
File: `results/extended-eval-test-9511c701bb.json`; split: `test`; dataset SHA-256 `318075b2a607d9ed49ebc36705144139fdc13831cc9cbdad7c8dcdfc4acab641`; config SHA-256 `5da094afb01a1ef1b45504cce13c3e393b4eaa5b906f09a237d88a2a345e9669`.
Hardware: Windows-11-10.0.26300-SP0 (12 CPUs); Python 3.12.4.

### Component-by-component ablation study (test set, 300 Qs / 96 current-state)
| Variant | Current acc | Δ Current (pp) | 95% CI (pp) | McNemar p | All acc | Δ All (pp) | P@5 | Recall@5 | F1 | MRR |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `prism_full` | 90.62% | +0.00 | [+0.00, +0.00] | 1.0000 | 66.67% | +0.00 | 73.96% | 54.58% | 62.81% | 0.740 |
| `no_episode_grouping` | 88.54% | -2.08 | [-8.33, +4.17] | 0.7266 | 70.00% | +3.33 | 73.61% | 56.74% | 64.08% | 0.736 |
| `no_quality_missingness` | 87.50% | -3.12 | [-7.29, +1.04] | 0.3750 | 65.33% | -1.33 | 74.65% | 54.65% | 63.11% | 0.747 |
| `no_hypothesis_test_last_write` | 67.71% | -22.92 | [-28.12, -17.71] | 0.0001 | 37.67% | -29.00 | 83.98% | 100.00% | 91.29% | 0.977 |
| `no_decay` | 90.62% | +0.00 | [+0.00, +0.00] | 1.0000 | 66.67% | +0.00 | 73.96% | 54.58% | 62.81% | 0.740 |
| `no_routing` | 90.62% | +0.00 | [+0.00, +0.00] | 1.0000 | 66.67% | +0.00 | 73.96% | 54.58% | 62.81% | 0.740 |
| `with_superseded_and_candidates` | 90.62% | +0.00 | [-3.12, +3.12] | 1.0000 | 69.00% | +2.33 | 75.35% | 57.22% | 65.05% | 0.753 |
| `with_raw_episode_fallback` | 71.88% | -18.75 | [-21.88, -15.62] | 0.0009 | 43.00% | -23.67 | n/a* | n/a* | n/a* | n/a* |
| `no_persona_memory` | 90.62% | +0.00 | [+0.00, +0.00] | 1.0000 | 66.67% | +0.00 | 73.96% | 54.58% | 62.81% | 0.740 |

`n/a*`: retrieval metrics are excluded when raw-evidence fallback rows are allowed to answer; raw fallback has no grounded belief id.

Persona Memory ablation note: Persona Memory auxiliary views disabled; closed-option retrieval/answering does not consume them, so an unchanged score is the expected result.

### Accuracy by question type
| Question type | n | bm25 | hybrid | last_write | prism_full | prism + raw ep fallback |
|---|---:|---:|---:|---:|---:|---:|
| `bundle` | 108 | 0.00% | 0.00% | 0.00% | 33.33% | 0.00% |
| `context` | 24 | 66.67% | 66.67% | 45.83% | 62.50% | 62.50% |
| `current` | 96 | 69.79% | 70.83% | 67.71% | 90.62% | 71.88% |
| `past` | 60 | 46.67% | 48.33% | 41.67% | 83.33% | 55.00% |
| `unanswerable` | 12 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

### Belief dynamics vs hidden ground truth (45/60 = 75.00%)
| Ground-truth pattern | Correct / Total | Accuracy | Errors (predicted decision) |
|---|---:|---:|---|
| `changed` | 8/12 | 66.67% | keep:4 |
| `conditional` | 7/18 | 38.89% | keep:11 |
| `conditional_hidden` | 6/6 | 100.00% | none |
| `outlier` | 12/12 | 100.00% | none |
| `stable` | 12/12 | 100.00% | none |

### Confidence calibration (fit on dev, evaluated on test)
Pairs: 18 dev / 72 test (test positive base rate 95.83%).

| Method | Brier score (↓) | ECE 10-bin (↓) |
|---|---:|---:|
| Raw Beta posterior | 0.0461 | 0.1292 |
| Platt scaling (dev-fit) | 0.0315 | 0.0794 |
| Isotonic regression (dev-fit) | 0.0347 | 0.0417 |

### Operational & reliability metrics
| Metric | Target | Measured | Status |
|---|---:|---:|---|
| Memory-reference validity (full chain) | 100.00% | 100.00% (720/720) | MET |
| Feedback gain (current-state, oracle correction) | > 0.00 pp | +8.33 pp (90.62% → 98.96%) | MET |
| Warm indexed retrieval p95 at 10,000 memories (200 queries) | ≤ 500 ms | 7.23 ms (p50 6.38 ms, p99 7.62 ms; index build 334.09 ms) | MET |
| Uncached per-query rebuild `rank()` p50 at 10,000 memories (5 queries) | report | 535.59 ms | DIAGNOSTIC |
| Raw windows per 100 episodes | report | 311.4 | MEASURED |
| PRISM active beliefs per 100 episodes | report | 57.8 | MEASURED |
| Storage per 100 episodes (raw → PRISM beliefs) | report | 226,445 B → 27,987 B (8.1x smaller) | MEASURED |

### Failure analysis (`prism_full`: 100 errors / 300 questions)
| Error category | Count | Share of errors |
|---|---:|---:|
| `bundle_partial_abstention` | 72 | 72.0% |
| `current_unpromoted_or_contested` | 8 | 8.0% |
| `past_state_superseded_or_unpromoted` | 8 | 8.0% |
| `context_hidden_or_confounded` | 8 | 8.0% |
| `past_state_wrong_value` | 2 | 2.0% |
| `current_noise_or_confounded` | 1 | 1.0% |
| `context_wrong_branch` | 1 | 1.0% |

## Action prediction benchmark (`results/predict_bench.json`)
Scope: synthetic; 5 seeds x 3 users (sudden/gradual/no drift); last 30% of each timeline is the test; half-life tuned on the train tail only (11,340 test events).

| System | Top-1 | Top-3 | Brier (↓) | ECE (↓) | Drift Top-1 | Gain vs A (pp) | 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 no memory (global counts) | 34.54% | 82.35% | 0.7329 | 0.0166 | 31.06% | -12.63 | [-13.71, -11.54] |
| A flat (rel,activity) no decay | 47.17% | 89.35% | 0.6458 | 0.0455 | 39.91% | +0.00 | [+0.00, +0.00] |
| B A + decay | 48.19% | 89.48% | 0.6404 | 0.0418 | 45.29% | +1.02 | [+0.48, +1.58] |
| C hierarchy top-down + decay | 48.20% | 89.75% | 0.6362 | 0.0382 | 43.50% | +1.03 | [+0.47, +1.60] |
| D C + bottom-up contact (bidirectional) | 51.96% | 88.58% | 0.6153 | 0.0314 | 50.47% | +4.79 | [+3.76, +5.82] |
| F router: contact OR pattern (hard choice) | 51.06% | 87.80% | 0.6224 | 0.0339 | 49.32% | +3.89 | [+2.87, +4.97] |
| E D + time-of-day level | 52.63% | 88.32% | 0.6115 | 0.0332 | 51.44% | +5.46 | [+4.41, +6.51] |

## Situation appraiser floor check (`results/appraise_eval.json`)
Note: labels written by hand in scenarios.py plus 3 hand-authored scenarios in data/scenarios_extra.json; rules and labels share one author, so treat as a floor check, not an independent score (63 scenarios).

| System | Claim accuracy | Top-1 | Brier (↓) | Unapproved leaks | Conflict F1 (P/R) |
|---|---:|---:|---:|---:|---|
| no memory | 41.27% | 50.79% | 0.2425 | 0 | 0.00 / 0.00 |
| naive memory (ignores status and context) | 66.67% | 68.25% | 0.2660 | 16 | 0.33 / 1.00 |
| gated appraiser (approved + context-matched) | 100.00% | 100.00% | 0.1659 | 0 | 1.00 / 1.00 |

## Held-out 4-persona action prediction (`results/persona_action_eval_deterministic_memory_fallback.json`)
Scope: action_prediction_only_no_reply_text; split: chronological_70_30_train_only_store; test interactions: 192.

| System | Action accuracy | Citation validity | Cited rate | Authorization invariant | Action-only scope | Fallback rate | p50 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_memory_fallback` | 64.58% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 8.91 |

Context-conditioned deterministic baseline: approved+active action beliefs only, relationship-matched evidence re-weighted by 14-day recency half-life, busy/free activity compatibility (mismatch weight 0.15), and part-of-day bonus (1.15). No reply text is requested or scored.

### Real small-model action-only runs
Rows with 192 interactions are the full held-out split; smaller rows are CPU smokes. Models are local Ollama instantiations; any row above the 2B target is labeled as such.

| Result file | Scope | Model | Rows | LLM/direct rows | Accuracy | Deterministic same-slice | Fallback | Citation validity | Action-only scope | p50 (s) | Wall (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `results/persona_action_eval_qwen3_06b_direct_limit2.json` | reduced smoke (8) | `qwen3:0.6b` | 8 | 5 | 62.50% | 87.50% | 37.50% | 100.00% | 100.00% | 49.9 | 408.5 |
| `results/persona_action_eval_qwen3_06b_direct_limit4.json` | reduced smoke (16) | `qwen3:0.6b` | 16 | 16 | 81.25% | 81.25% | 0.00% | 100.00% | 100.00% | 28.9 | 530.6 |
| `results/persona_action_eval_qwen3_06b_full.json` | full 192 | `qwen3:0.6b` | 192 | 192 | 64.58% | 64.58% | 0.00% | 100.00% | 100.00% | 20.2 | 5484.9 |
| `results/persona_action_eval_smoke_gemma2_direct.json` | reduced smoke (4) | `gemma2:2b (2.6B, above <=2B target)` | 4 | 3 | 50.00% | 75.00% | 25.00% | 100.00% | 100.00% | 65.8 | 373.5 |
| `results/persona_action_eval_smoke_qwen3_06b_direct.json` | reduced smoke (4) | `qwen3:0.6b` | 4 | 2 | 50.00% | 75.00% | 50.00% | 100.00% | 100.00% | 56.9 | 203.9 |

## Dense Tier A run (`results/dev-A-09381740db.json`)
Split: `dev`; per-persona limit: `5`; scope: partial Tier A; external baselines absent; answerer `qwen3:0.6b`; embedder/reranker: BGE small and MiniLM cross-encoder / MiniLM; LLM calls: 72; elapsed: 315.3 s.

| System | Questions | Accuracy | Current acc | P@5 | Recall@5 | MRR | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 15 | 40.00% | 55.56% | 0.20 | 1.00 | 1.00 | 2.6 |
| `dense` | 15 | 33.33% | 44.44% | 0.20 | 1.00 | 1.00 | 1600.1 |
| `hybrid` | 15 | 33.33% | 44.44% | 0.20 | 1.00 | 1.00 | 2333.6 |
| `last_write` | 15 | 40.00% | 55.56% | 0.80 | 1.00 | 1.00 | 2.0 |
| `prism` | 15 | 26.67% | 33.33% | 0.10 | 0.33 | 0.33 | 179.5 |

## Public conversational-memory benchmark, reduced unofficial run (`results/public_bench_locomo_reduced.json`)
Scope: reduced unofficial local public benchmark; not an official benchmark submission; answer judge is deterministic normalized matching unless local llm judge flag is on; benchmarks: locomo; limit_samples: 1; LoCoMo questions/sample: 2; answerer: `qwen3:0.6b`; judge: `deterministic_normalized_match`; wall: 38.5 s.

| System | Questions | Answer errors | Adapter errors | Retrieval hit rate | Answer acc (deterministic) | Answer acc (LLM judge) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | 2 | 0 | n/a | 100.00% | 0.00% | n/a |
| `prism_retrieval` | 2 | 0 | n/a | 100.00% | 0.00% | n/a |

This is a reduced local run on public data with deterministic normalized answer matching (not an official LongMemEval/LoCoMo submission, and no official judge is claimed).

## Public conversational-memory benchmark, reduced unofficial run (`results/public_bench_longmemeval_reduced.json`)
Scope: reduced unofficial local public benchmark; not an official benchmark submission; answer judge is deterministic normalized matching unless local llm judge flag is on; benchmarks: longmemeval; limit_samples: 1; LoCoMo questions/sample: 1; answerer: `qwen3:0.6b`; judge: `deterministic_normalized_match`; wall: 626.2 s.

| System | Questions | Answer errors | Adapter errors | Retrieval hit rate | Answer acc (deterministic) | Answer acc (LLM judge) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | 1 | 0 | n/a | 100.00% | 0.00% | n/a |
| `prism_retrieval` | 1 | 0 | n/a | 100.00% | 0.00% | n/a |
| `mem0` | 1 | 0 | 2 | 0.00% | 0.00% | n/a |
| `amem` | 1 | 0 | 0 | 100.00% | 0.00% | n/a |

This is a reduced local run on public data with deterministic normalized answer matching (not an official LongMemEval/LoCoMo submission, and no official judge is claimed).

## Matched-protocol PRISM vs Mem0/A-MEM run (`results/test-matched-prism-reduced.json`)
Scope: reduced matched-protocol local comparison; same persona histories/questions/answerer and BGE-small embedder per system; not the full 300-question test split unless all 12 personas x 25 questions were run; split: `test`; personas: test-00; questions/persona: 3; answerer: `qwen3:0.6b`; embedder: BAAI/bge-small-en-v1.5 + cross-encoder/ms-marco-MiniLM-L-6-v2; elapsed: 43.8 s.

| System | Questions | Accuracy | Current acc | Retrieval hit rate | P@5 | Recall@5 | MRR | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 3 | 100.00% | 100.00% | 100.00% | 0.20 | 1.00 | 1.00 | 2.0 |
| `prism` | 3 | 100.00% | 100.00% | 66.67% | 0.15 | 0.67 | 0.67 | 420.1 |

Reduced matched-protocol local comparison; it is not the full 300-question test split unless all 12 personas x 25 questions were run.

## Retrieval diagnostic: lexical vs real BGE-small + MiniLM reranker (`results/retrieval_bge_test_full.json`)
Scope: retrieval/answer diagnostic on frozen offline protocol with shared deterministic answer rule; not LLM Tier A; split: `test`; limit/persona: `None`; complete full 300: `True`; embedder: `BAAI/bge-small-en-v1.5`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; model load: 8.9 s; elapsed: 94.4 s.

| System | Questions | Accuracy | Current acc | P@5 | Recall@5 | F1 | MRR | p50 ms | p95 ms | Reranker used |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_lexical` | 300 | 41.00% | 69.79% | 30.00% | 70.00% | 42.00% | 1.000 | 1.6 | 2.3 | 0% |
| `hybrid_lexical` | 300 | 41.67% | 70.83% | 36.25% | 76.25% | 49.14% | 1.000 | 7.4 | 8.6 | 0% |
| `prism_lexical` | 300 | 66.67% | 90.62% | 73.96% | 54.58% | 62.81% | 0.740 | 7.1 | 11.6 | 0% |
| `dense_bge` | 300 | 38.00% | 64.58% | 20.00% | 70.00% | 31.11% | 1.000 | 0.7 | 25.6 | 0% |
| `prism_bge_rerank` | 300 | 66.67% | 90.62% | 73.96% | 54.58% | 62.81% | 0.740 | 277.7 | 367.4 | 100% |

This is a retrieval/answer diagnostic under the shared deterministic closed-option rule, using real `BAAI/bge-small-en-v1.5` embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking; it is not the LLM Tier A benchmark and not an official score.

## Action prediction through FastAPI (`results/persona_action_fastapi_qwen3_06b_smoke.json`)
Scope: bounded held-out rows through FastAPI TestClient (in-process HTTP), action prediction only; model: `qwen3:0.6b`; rows: 8/192; complete full 192: `False`; split: `chronological_70_30_train_only_store`.

| Metric | Measured |
|---|---:|
| Action accuracy | 100.00% |
| Fallback rate | 0.00% |
| Authorization invariant | 100.00% |
| Action-only scope | 100.00% |
| HTTP wall p50 / p95 (ms) | 16933.1 / 19343.8 |
| Internal latency p50 / p95 (ms) | 16926.0 / 19319.6 |

Comparison note: Direct full 192-row artifact is results/persona_action_eval_qwen3_06b_full.json; this smoke verifies the FastAPI route and measures its added latency on a bounded slice.

## Rule-hard paraphrase challenge, dev-only (`results/paraphrase_challenge_dev_qwen3_06b.json`)
Scope: reduced dev-only paraphrase challenge on free-text queries; same persona events and closed-option answers as dev; not the frozen test protocol; split: `dev`; dataset: `data\paraphrase_dev.json` (sha256 `ce828093d34e499f...`); complete: `True`; answerer: `qwen3:0.6b`; embedder: `BAAI/bge-small-en-v1.5`; reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`; elapsed: 1018.0 s.

| System | Questions | Accuracy | Delta vs rules_lexical (pp) | Answer in options | Abstain | Mean grounded docs | Total p50 ms | Total p95 ms | Retrieval p50 ms | LLM p50 ms | Fallback rate | Evidence valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_lexical` | 75 | 22.67% | +0.00 | 64.00% | 100.00% | 0.92 | 12.2 | 29.8 | 12.2 | 0.0 | n/a | n/a |
| `rules_bge` | 75 | 22.67% | +0.00 | 64.00% | 100.00% | 0.63 | 761.6 | 1901.6 | 761.6 | 0.0 | n/a | n/a |
| `rag_lexical_llm` | 75 | 17.33% | -5.33 | 69.33% | 0.00% | 0.92 | 4163.9 | 4591.6 | 12.2 | 4151.7 | n/a | n/a |
| `rag_bge_llm` | 75 | 20.00% | -2.67 | 68.00% | 0.00% | 0.63 | 4674.6 | 6170.7 | 761.6 | 3913.0 | n/a | n/a |
| `small_model_no_rag` | 75 | 9.33% | -13.33 | 66.67% | 0.00% | 0.00 | 2954.5 | 3480.8 | 12.2 | 2942.4 | n/a | n/a |
| `langgraph_bge_agent` | 75 | 21.33% | -1.33 | 64.00% | 90.67% | 0.63 | 6725.5 | 9302.8 | 761.6 | 5963.9 | 90.67% | 100.00% |

Dev-only paraphrase challenge: visible query text omits dataset predicate identifiers, while persona events, natural-language answers/options and timestamps are preserved from dev. It is not the frozen test protocol and no test-split data is used.

## Inference API latency (`results/serve_latency.json`)
Scope: in-process FastAPI TestClient, no network, no LLM; measures framework + logic only (1000 requests/case; target p95 ≤ 3000 ms).

| Endpoint case | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| user_predict (learned memory, after 1500 feedback events) | 1.957 | 2.222 | 2.328 |
| appraise_predict cold (all distinct bodies) | 1.958 | 2.254 | 2.386 |
| appraise_predict repeated (cache hits) | 1.925 | 2.224 | 2.322 |

## Real LLM agentic evaluation (`results/agentic_eval.json`, model `gemma2:2b`)
Scenarios: 60; agent claim acc: 68.33%; agent top-1: 60.00%; rules claim acc: 100.00%; fallback rate: 45.00%; unapproved leaks: 0; p50 11938.0 ms / p95 18301.6 ms; LLM calls: 60, tokens: 19738.
LLM-led rows: 33/60; within those rows claim accuracy 42.42% and top-1 27.27%. Fallback rows use the rule appraiser; fallback reasons observed: invalid_final. This is a real local CPU model run, not a 7B/Qwen result.

## Real public dataset: AMI 2018 notifications (`results/ami2018_real_eval.json`)
Protocol: Per user, posting order: 50% warm-up, 20% half-life selection, 30% test. All systems learn online and only from labels known before the predicted notification was posted. Offline replay of the adapter predictor using the ledger episode grouping; not the belief engine.
Users: 12; raw rows loaded: 36,034; test events: 10,355 (quick-attend ≤120 s base rate 66.81%); dataset SHA-256 `214c40433a118eba…`.
Episode de-duplication on train split: 24,141 raw notifications → 10,881 episodes (2.22x compression).

| System | Top-1 accuracy | Brier (↓) | ECE 10-bin (↓) |
|---|---:|---:|---:|
| `M0_global_majority` | 67.62% | 0.2065 | 0.0382 |
| `last_write` | 67.38% | 0.3262 | 0.3262 |
| `flat_window_beta` | 69.87% | 0.1965 | 0.0348 |
| `plus_time_of_day` | 70.11% | 0.1937 | 0.0301 |
| `plus_screen_state` | 75.09% | 0.1700 | 0.0235 |
| `plus_decay` | 75.43% | 0.1689 | 0.0174 |
| `plus_quality_cap` | 75.43% | 0.1687 | 0.0154 |
| `prism_episode_beta` | 74.03% | 0.1813 | 0.0557 |

PRISM (`prism_episode_beta`) vs `flat_window_beta`: +4.16 pp (user-cluster bootstrap 95% CI [-1.98, +10.10] pp).
**Best non-PRISM system: `plus_decay` — PRISM delta -1.40 pp.**
PRISM vs `last_write`: +6.65 pp (95% CI [+4.39, +9.00] pp).
Half-life chosen on validation slice (days): `plus_decay`: 7.0, `plus_quality_cap`: 7.0, `prism_episode_beta`: 14.0.

### AMI 2018 ablation ladder (each step adds one component)
| Step (new row vs previous row) | Δ Top-1 (pp) | 95% CI (pp) |
|---|---:|---|
| `plus_time_of_day vs flat_window_beta` | +0.24 | [-0.81, +1.42] |
| `plus_screen_state vs plus_time_of_day` | +4.98 | [+0.58, +9.76] |
| `plus_decay vs plus_screen_state` | +0.34 | [-0.14, +0.68] |
| `plus_quality_cap vs plus_decay` | +0.00 | [+0.00, +0.00] |
| `prism_episode_beta vs plus_quality_cap` | -1.40 | [-3.48, +0.06] |

Reading note: this is an adapter-local replay predictor that uses the ledger `episodes()` grouping, not the full belief engine. The ladder separates contemporaneous context (time of day, screen state) from memory mechanics (decay, quality cap, episode grouping). On AMI 2018 the gain comes from screen state; episode grouping does not add accuracy, and the best non-PRISM row is whichever ablation step scores highest.

## Rich 4-persona, 4-relationship benchmark (`results/personas4_eval.json`)
Personas: 4 (`aarav`, `meera`, `kabir`, `ananya`); relationships: mom, delivery_person, friend, colleague; 948 observations → 692 episodes; 192 chronological test interactions.

| System | Top-1 | Top-2 | Brier (↓) |
|---|---:|---:|---:|
| `M0_global_majority` | 47.92% | 71.35% | 0.6427 |
| `last_write` | 46.35% | 71.35% | 0.9919 |
| `flat_rel_no_decay` | 54.17% | 75.00% | 0.5455 |
| `prism_rel_ctx_decay` | 64.58% | 80.21% | 0.5128 |

PRISM vs `flat_rel_no_decay`: +10.42 pp; vs `M0_global_majority`: +16.67 pp.

| Persona | Profile | Observations | Episodes | Flat Top-1 | PRISM Top-1 |
|---|---|---:|---:|---:|---:|
| `aarav` | Focused Minimalist Engineer | 237 | 173 | 47.92% | 62.50% |
| `meera` | Family-First Multitasking Doctor | 237 | 173 | 58.33% | 72.92% |
| `kabir` | Social Extrovert Freelancer | 237 | 173 | 68.75% | 72.92% |
| `ananya` | Boundary-Strict Research Lead | 237 | 173 | 41.67% | 50.00% |

PRISM Top-1 accuracy by relationship: `colleague`: 54.00%, `delivery_person`: 70.83%, `friend`: 56.25%, `mom`: 78.26%.

## External baseline smoke test: Mem0 OSS (`results/baseline_smoke_mem0.json`)
- Package/adapter: `mem0ai==2.2.1` / `baselines/mem0/adapter.py`; status: **smoke_passed**.
- Real model: `gemma2:2b`; embedder: fastembed BAAI/bge-small-en-v1.5 (ONNX, 384 dims).
- Smoke size: 5 items, 5 adds ok, 2 searches, 0 adapter errors.
- Scope: 5-item smoke test only; NOT a benchmark comparison.
- Observations: All 5 add commands and both search commands returned ok=true; stats errors=0. Search 'calls during meetings' returned ep-1 ('always declines calls during meetings when at work') plus an LLM-extracted related memory. Search 'mom calling' also returned ep-1 results rather than ep-2; no accuracy is claimed from this smoke test.

## External baseline smoke test: A-MEM (`results/baseline_smoke_amem.json`)
- Package/adapter: `agentic-memory (editable install from WujiangXu/A-mem-sys)` / `baselines/amem/adapter.py`; status: **smoke_passed**.
- Real model: `gemma2:2b`; embedder: sentence-transformers BAAI/bge-small-en-v1.5 (CPU).
- Smoke size: 5 items, 5 adds ok, 2 searches, 0 adapter errors.
- Scope: 5-item smoke test only; NOT a benchmark comparison.
- Observations: All 5 add commands, both search commands and stats returned ok=true; adapter errors=0 and empty_keyword_failures=0 (rate 0.0, exceeds_2pct_failure_gate=false). Search 'calls during meetings' returned ep-1 first (score 0.2446); search 'mom calling' returned ep-2 first (score 0.2537). A-MEM analyze_content produced keywords/context/tags via the local gemma2:2b model; no accuracy is claimed from this smoke test.

## Not run / incomplete scopes (requires external packages, datasets, or live LLM endpoints)
- **Mem0 OSS (`mem0ai[nlp]==2.2.1`)**: Adapter implemented at `baselines/mem0/adapter.py`; 5-item live smoke test passed (`results/baseline_smoke_mem0.json`). Reduced local matched/public comparisons were run and are reported above, but the full matched 300-question test-set comparison and official benchmark scores are `NOT RUN`.
- **A-MEM (`WujiangXu/A-mem-sys`)**: Adapter implemented at `baselines/amem/adapter.py`; 5-item live smoke test passed (`results/baseline_smoke_amem.json`). Reduced local matched/public comparisons were run and are reported above, but the full matched 300-question test-set comparison and official benchmark scores are `NOT RUN`.
- **Dense BGE-small + MiniLM cross-encoder Tier A (LLM answerer)**: Measured in the main evaluator on the scope shown above; the full test-split Tier A run is `NOT RUN`. A real BGE+MiniLM retrieval diagnostic is reported above; it uses the deterministic answer rule and is not the LLM Tier A benchmark.
- **Qwen2.5-7B live-LLM / QLoRA evaluation**: `NOT RUN` and superseded; no 7B result exists. Use the <=2B action-only workflow in `notebooks/PRISM_Small_Model_Action_Only.ipynb`.
- **LongMemEval (reduced / S) and LoCoMo**: A reduced unofficial local run is reported above; official LongMemEval/LoCoMo scores and full datasets are `NOT RUN` (no official judge installed).
- **Demo video recordings**: `NOT RUN` (out of scope for this pass; script ready in `docs/DEMO_VIDEO_SCRIPT.md`).

## Interpretation notes
- The offline `hybrid` comparator is BM25 + lexical TF-IDF, not BGE + neural reranker; all offline systems share the exact same deterministic closed-option answer rule.
- `configs/frozen.yaml` was not modified; the extended suite lives in a separate `extended-eval-*.json` artifact.
- One question equals 0.33 pp out of 300 total questions, or 1.04 pp out of 96 current-state questions.
- The synthetic PRISM-Persona dataset uses templated predicates and closed options; external public benchmarks and real Worklet 1 samples are still required before claiming real-world generalization.
