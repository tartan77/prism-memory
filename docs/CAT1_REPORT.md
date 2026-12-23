# CAT-1 Report — PRISM Memory (Worklet 2)

## 1. Problem & Scope
The Trust-Aware Personal Digital Twin needs persistent, auditable persona memory built from noisy 30-second multimodal perception windows and explicit user statements. Worklet 2 owns **Persona Memory, Hybrid Retrieval, the Deterministic Inference Engine, the Inspectable Write Agent, and Evaluation** — never action authorization (`authorization: "not_determined_by_memory"`).

## 2. System Architecture
- **Ingestion & API (FastAPI + Pydantic v2):** Accepts provisional Worklet 1 JSON/Protobuf handoffs (`POST /v1/ingest/handoff`) and authenticated user statements (`POST /v1/ingest/message`), with 128 KiB request bounding, idempotency keys, and correlation IDs.
- **10-Node Write Agent (`src/prism_memory/agent/write.py`):** `consent_gate → normalise → episode → extract → validate → resolve → compare → decide → commit → audit`. Uses deterministic extraction for structured observations and quote-verified extraction (with quarantine on failure) for free text.
- **Episode Ledger & Belief Engine (`ledger/episodes.py`, `beliefs/math.py`, `beliefs/engine.py`):** Groups adjacent/overlapping windows into episodes (max 1 evidence unit/episode), weights by source reliability × quality × coverage × half-life decay (missing modalities capped at 0.67), computes Beta-posterior confidence, and runs a closed-form 3-way test comparing `stable`, `changed`, and `conditional` hypotheses with a temporal confounding check.
- **Inference Engine (`src/prism_memory/inference/engine.py`):** Five deterministic detectors — context-conditioned habits, circular-statistics time-of-day routines, frequent places, relationship patterns, and preference trends — plus `verify_hypothesis()` to reject unsupported LLM hypotheses.
- **Persona Memory Extensions (`src/prism_memory/inference/persona.py`):** 3-tier hierarchy (`current` / `short_term` / `long_term`), daily/weekly episodic rollups, entity co-occurrence graph with evidence IDs, grounded Persona Brief for LLM prompts, prediction-error surprise tracker, and borderline conditional candidates — exposed via `GET /v1/persona/{brief,graph,rollups,surprises}` and `GET /v1/personas`.
- **Companion Prediction & Appraisal (`predict/`, `appraise/`, `pipeline.py`, `serve/`, `agentic/`):** Hierarchical action predictor (Config E), gated situation appraiser, and **ledger-backed `POST /v1/claim` emitting the supplied Team 2 -> 3 lean contract `w2_to_w3.claim.v1` (v1.3.0-lean, `contracts/claim_v1.schema.json`)** that joins approved/active scoped beliefs to `appraise()` then `predict()`, with `evidence`, `memory` (belief/episode refs), `retrieved_memories`, ranked `predicted_user_actions`, non-authoritative `advisory`, and the extra invariant `authorization: not_determined_by_memory`. Also includes a guardrailed tool-calling LLM agent with automatic rule-based fallback, and an LLM-first multi-tool Persona Twin (`POST /v1/agent/persona-respond`, 6 tools, citation-ID guardrail) with a QLoRA SFT exporter (`prism export-sft`) and a Colab notebook for Qwen2.5-7B. The live-LLM path is coded and offline unit-tested; live-LLM evaluation is **NOT RUN** yet and no table here uses mock-LLM numbers.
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

### 4.3 Real Public Dataset: AMI 2018 Smartphone Notifications (`results/ami2018_real_eval.json`)
- **Protocol (corrected):** 12 users, 36,034 real notification rows loaded, **10,355 chronological test events** (per user: 50% warm-up, 20% half-life selection, 30% test). All systems learn online **only from labels that were already observable** before the notification being predicted was posted (delayed-label replay). This replaces the first draft, whose 75.48% was inflated by future-label leakage and by giving PRISM features the flat baseline never saw.
- **Scope:** adapter-local replay predictor that calls the ledger's `episodes()` function for grouping; it is **not** the full belief engine.
- **Corrected result:** `prism_episode_beta` **74.03%** Top-1 vs `flat_window_beta` **69.87%** (**+4.16 pp**, user-bootstrap 95% CI **[-1.98, +10.10] pp** — not statistically significant), vs `last_write` **67.38%** (**+6.65 pp**, CI [+4.39, +9.00]) and `M0_global_majority` **67.62%**.
- **Ablation ladder (each step adds one component):** +time-of-day **+0.24 pp** (CI [-0.81, +1.42]); +screen state **+4.98 pp** (CI [+0.58, +9.76]); +decay **+0.34 pp** (CI [-0.14, +0.68]); +quality cap **0.00 pp**; +episode grouping **-1.40 pp** (CI [-3.48, +0.06]).
- **Honest reading:** on AMI 2018 the edge comes from contemporaneous context (**screen state**), not from episode grouping; the strongest non-PRISM row is `plus_decay` / `plus_quality_cap` at **75.43%** (PRISM delta **-1.40 pp**). This dataset therefore does **not** support the episode-degree novelty claim; the synthetic ablation in §4.2 is where grouping helps.
- **Field semantics:** `interactive` behaves like an arrival-time capture (P(quick | interactive=1) = 79.2% vs 50.4% for 0; if captured at dismissal, quick attendance would force interactive=1 almost always), consistent with the dataset description of device state when the notification is issued. `screen_state=1` is Android's screen-OFF state.

### 4.4 Rich 4-Persona, 4-Relationship Benchmark (`results/personas4_eval.json`)
- 4 personas (`aarav`, `meera`, `kabir`, `ananya`) × 4 relationships (`mom`, `delivery_person`, `friend`, `colleague`); 948 observations → 692 episodes; 192 chronological test interactions; seeded into `runtime/prism.sqlite`.
- **PRISM 64.58% Top-1 / 80.21% Top-2** vs `flat_rel_no_decay` 54.17% (+10.42 pp), `M0_global_majority` 47.92% (+16.67 pp), `last_write` 46.35%.
- Caveat: synthetic data from one generator; it is a controlled consistency check, not independent real-world evidence.

### 4.5 Live LLM agentic evaluation & external baseline smoke tests
- **Real LLM agentic evaluation (`results/agentic_eval.json`, local Ollama `gemma2:2b`, CPU-only):** 60 scenarios. Agent claim accuracy **68.33%** (41/60), top-1 **60.00%** (36/60), rule-fallback claim accuracy **100.00%**; fallback rate **45.00%** (27/60, all `invalid_final`). On the 33 rows that stayed in `llm_agent` mode, claim accuracy was **42.42%** (14/33) and top-1 **27.27%** (9/33). Unapproved memory leaks: **0**. Latency p50 **11.9 s** / p95 **18.3 s**; 60 LLM calls, 19,738 tokens. This is a 2.6B model on CPU, not `qwen2.5:7b`; the LLM path is functioning live but its accuracy is weak, so the authored rule floor check remains the reliable baseline. No Qwen2.5-7B/QLoRA result exists.
- **Mem0 OSS smoke test (`results/baseline_smoke_mem0.json`):** `mem0ai==2.2.1` in a dedicated venv, FastEmbed `BAAI/bge-small-en-v1.5` (ONNX, 384 dims) + local Qdrant, local `gemma2:2b`. 5-item smoke: 5/5 adds ok, 2 searches, 0 adapter errors. Smoke only, **not a benchmark comparison**; the second query returned ep-1 rather than ep-2. The adapter's embedder provider was corrected from `huggingface` (which required `sentence-transformers`) to the installed `fastembed` ONNX stack.
- **A-MEM smoke test (`results/baseline_smoke_amem.json`):** pinned commit `f303dfc71e07bdc787f4bc135d4cea328ae30e99` (`WujiangXu/A-mem-sys`) editable install in a dedicated venv, `sentence-transformers` `BAAI/bge-small-en-v1.5` on CPU, in-memory ChromaDB in one fresh subprocess, local `gemma2:2b` via the OpenAI-compatible endpoint. 5-item smoke: 5/5 adds ok, 2 searches, 0 adapter errors, 0 empty-keyword `analyze_content` failures (`empty_keyword_rate` 0.0, `exceeds_2pct_failure_gate` false). Both queries' top hit was the matching episode (ep-1, ep-2). Smoke only, **not a benchmark comparison**.

### 4.6 Verification
- **280/280 pytest tests pass** on Windows 11 / Python 3.12.4 in a fresh repo `.venv` (including 73 security tests, 15 ledger->appraise->predict->`w2_to_w3.claim.v1` pipeline tests, no-future-label and fixture-run tests for AMI, 7 Worklet 1 trap tests, exact math vectors, 3,000-sequence simulation, 5 inference detectors, 10-node write agent, persona extensions, and agent/SFT tests). Demo replay is byte-for-byte deterministic (`DEMO_REPLAY_IDENTICAL=True`). OpenAPI: 28 paths.

## 5. Honest Limitations & Remaining Work
- **External baselines (`Mem0`, `A-MEM`):** Subprocess adapters are implemented (`baselines/mem0/adapter.py`, `baselines/amem/adapter.py`) and 5-item live smoke tests ran for both (`results/baseline_smoke_mem0.json`, `results/baseline_smoke_amem.json`), but a **full benchmark comparison is NOT RUN** (requires running a matched protocol and scoring, not just adapter I/O).
- **Live LLM / agentic evaluation:** A live 60-scenario run exists with local `gemma2:2b` (`results/agentic_eval.json`: 68.33% claim, 60.00% top-1, 45% rule fallback, 0 leaks). `qwen2.5:7b` was not pulled/run, the QLoRA notebook has no measured results, and the offline deterministic tables remain the primary evidence.
- **Cross-worklet contracts:** The ledger -> appraiser -> predictor path is implemented and authenticated at `POST /v1/claim`, emitting the supplied Team 2 -> 3 lean contract `w2_to_w3.claim.v1` (v1.3.0-lean). The standalone `serve/app.py` synthetic demo remains in-memory; the Worklet 1 perception handoff is still provisional in this repo and the Worklet 3 Stakes Gate is not integrated (schema integration deferred per supervisor guidance). No claim rows are used in §4's measured tables. `user_state`/`device_capabilities` are echoed metadata only, and notification content is not inspected (`sensitivity_flags.assessment_status: not_checked`).
- **Dense neural retrieval (BGE + MiniLM cross-encoder) & public conversational benchmarks (`LongMemEval`, `LoCoMo`):** **NOT RUN** in the offline environment.
- **Frozen offline Recall@5 (53.61%), P@5 (73.15%), F1 (61.87%), MRR (0.736):** Missed 90%/85% targets largely because 72/100 errors are 5-predicate `bundle` partial abstentions (where all lexical baselines score 0.00%).
- **Worklet 1 official contract, independent human scenarios, and demo video recordings:** Pending team execution (scripts ready in [DEMO_VIDEO_SCRIPT.md](DEMO_VIDEO_SCRIPT.md)).
