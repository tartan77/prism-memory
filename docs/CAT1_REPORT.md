# CAT-1 Report — PRISM Memory (Worklet 2)

## 1. Problem & Scope
The Trust-Aware Personal Digital Twin needs persistent, auditable persona memory built from noisy 30-second multimodal perception windows and explicit user statements. Worklet 2 owns **Persona Memory, Hybrid Retrieval, the Deterministic Inference Engine, the Inspectable Write Agent, and Evaluation** — never action authorization (`authorization: "not_determined_by_memory"`).

## 2. System Architecture
- **Ingestion & API (FastAPI + Pydantic v2):** Accepts provisional Worklet 1 JSON/Protobuf handoffs (`POST /v1/ingest/handoff`) and authenticated user statements (`POST /v1/ingest/message`), with 128 KiB request bounding, idempotency keys, and correlation IDs.
- **10-Node Write Agent (`src/prism_memory/agent/write.py`):** `consent_gate → normalise → episode → extract → validate → resolve → compare → decide → commit → audit`. Uses deterministic extraction for structured observations and quote-verified extraction (with quarantine on failure) for free text.
- **Episode Ledger & Belief Engine (`ledger/episodes.py`, `beliefs/math.py`, `beliefs/engine.py`):** Groups adjacent/overlapping windows into episodes (max 1 evidence unit/episode), weights by source reliability × quality × coverage × half-life decay (missing modalities capped at 0.67), computes Beta-posterior confidence, and runs a closed-form 3-way test comparing `stable`, `changed`, and `conditional` hypotheses with a temporal confounding check.
- **Inference Engine (`src/prism_memory/inference/engine.py`):** Five deterministic detectors — context-conditioned habits, circular-statistics time-of-day routines, frequent places, relationship patterns, and preference trends — plus `verify_hypothesis()` to reject unsupported LLM hypotheses.
- **Companion Prediction & Appraisal (`predict/`, `appraise/`, `serve/`, `agentic/`):** Hierarchical action predictor (Config E), gated situation appraiser, and guardrailed tool-calling LLM agent with automatic rule-based fallback.
- **Adaptive Schema:** Core fields fixed; open predicates start `proposed` and promote to `active` after 3 distinct episodes (verified across 5 unseen topics in `tests/test_extensions.py`). Full cross-worklet schema integration is deferred per supervisor guidance.

## 3. Candidate Novelty
See [NOVELTY.md](NOVELTY.md). Candidate combination (pending supervisor review and full-text audit): episode-level de-duplication of fixed-duration multimodal windows, quality/coverage/missingness-weighted Beta posteriors, closed-form 3-way model comparison with confounding check, and strict separation of evidence from action authority.

## 4. Measured Results (Generated from `results/` — see [EVALUATION.md](EVALUATION.md))

### 4.1 Primary Comparison (Frozen Offline Protocol, `results/test-offline-ce798b8733.json`)
- **PRISM current-state accuracy:** **89.58%** (96 Qs) | All questions: **66.33%** (300 Qs)
- **Best comparator (`hybrid` — BM25 + TF-IDF):** **71.88%** current-state | **42.33%** all
- **Gain:** **+17.71 pp absolute (+24.64% relative)**; persona-cluster bootstrap 95% CI **[+14.58, +20.83] pp**; paired exact McNemar **p = 0.00232** → **improves within this offline protocol** (exceeds the 0.2% threshold).
- **Action predictor (`results/predict_bench.json`, 11,340 test events):** Config E (hierarchical + contact + time-of-day + decay) achieves **52.63% Top-1** vs flat Config A **47.17%** (**+5.46 pp**, 95% CI **[+4.41, +6.51] pp**).

### 4.2 Extended Quantification & Ablations (`results/extended-eval-test-3d02d189f7.json`)
- On current post-audit code, `prism_full` scores **90.62%** current-state (87/96, +1 question vs archived frozen run due to the 2026-12-15 overlap/contributing-window fix).
- **3-way hypothesis test ablation:** replacing with last-write-wins drops current-state accuracy **-22.92 pp** (p = 0.0001).
- **Episode grouping ablation:** drops current-state **-2.08 pp** (and creates 120-window pseudo-replication inflation: 0.9879 vs 0.6255).
- **Quality/missingness weighting ablation:** drops current-state **-3.12 pp**.
- **Calibration (fit on dev, evaluated on test, n=72):** Platt lowers Brier **0.0461 → 0.0315**; Isotonic lowers 10-bin ECE **0.1292 → 0.0417**.
- **Belief dynamics vs hidden ground truth:** **75.00% (45/60)** — 100% on `stable`, `outlier`, and `conditional_hidden`; 66.67% on `changed`; 38.89% on `conditional` (conservative `keep` on noisy interleaved data).
- **Memory-reference validity (full chain):** **100.00% (383/383 refs, 300/300 queries)** — **MET**.
- **Feedback gain (authenticated correction propagation):** **90.62% → 98.96% (+8.33 pp)** — **MET**.
- **10,000-memory retrieval latency:** Warm indexed **p95 = 8.66 ms** (p50 6.65 ms, p99 9.46 ms; index build 415.27 ms) vs uncached rebuild p50 572.92 ms — **≤ 500 ms target MET**.
- **Inference API latency (`results/serve_latency.json`):** p95 **2.22–2.25 ms** (in-process TestClient).
- **Storage & redundancy:** **311.4 raw windows → 8.6 active beliefs per 100 episodes** (**70.0× compression**: 226,445 B → 3,234 B).
- **Verification:** **251/251 pytest tests pass** on Windows 11 / Python 3.12.4 (including 73 security tests, 7 Worklet 1 trap tests, exact math vectors, 3,000-sequence simulation, 5 inference detectors, 10-node write agent, and 5 unseen schema topics). Demo replay is byte-for-byte deterministic (`DEMO_REPLAY_IDENTICAL=True`).

## 5. Honest Limitations & Remaining Work
- **External baselines (`Mem0`, `A-MEM`):** Subprocess adapters are implemented (`baselines/mem0/adapter.py`, `baselines/amem/adapter.py`), but benchmark execution is **NOT RUN** pending dedicated venvs and real LLM/embedder endpoints.
- **Dense neural retrieval (BGE + MiniLM cross-encoder) & public benchmarks (`LongMemEval`, `LoCoMo`):** **NOT RUN** in the offline environment.
- **Frozen offline Recall@5 (53.61%), P@5 (73.15%), F1 (61.87%), MRR (0.736):** Missed 90%/85% targets largely because 72/100 errors are 5-predicate `bundle` partial abstentions (where all lexical baselines score 0.00%).
- **Worklet 1 official contract, independent human scenarios, and demo video recordings:** Pending team execution (scripts ready in [DEMO_VIDEO_SCRIPT.md](DEMO_VIDEO_SCRIPT.md)).
