# MASTER PROMPT: build PRISM Memory (Worklet 2) end to end

You are a senior ML engineer and research engineer. Build the complete system below in this folder, in one continuous run, working phase by phase. The result will be reviewed by a faculty panel (project review, January 2027), so a smaller system with real, reproducible numbers beats a larger one with gaps.

## 0. SETTINGS (the user edits this block; blank means use the fallback)

| Setting | Value | Fallback if blank |
|---|---|---|
| LLM_BASE_URL (any OpenAI-compatible endpoint) | | `http://localhost:11434/v1` (Ollama) |
| LLM_MODEL (memory work and answering, same for every system) | | largest instruct model already installed in Ollama that supports JSON output; record which |
| LLM_API_KEY | environment variable only, never in a file | `ollama` for local |
| JUDGE_MODEL (LongMemEval grading) | | `gpt-4o` if OPENAI_API_KEY is set, otherwise LLM_MODEL, labelled "unofficial judge" |
| EMBED_MODEL (same for every system) | | `BAAI/bge-small-en-v1.5` (384 dimensions, CPU-friendly) |
| RERANK_MODEL | | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| BENCHMARK_HOURS (max wall-clock for all benchmark runs) | | 8 |
| API_SPEND_LIMIT_USD | | 0 (no paid calls) |
| ASSIGNED_BASELINES (from Rohit sir) | | none supplied; use section 7 |
| Real Worklet 1 samples and `.proto` | put in `inputs/worklet1/` | build against the provisional contract in section 4 |

You may, without asking: create and edit files in this folder, create virtual environments here, install the packages named in this prompt, download the models and datasets named here, make local git commits.
You must ask before: spending above the limit, writing outside this folder, pushing to any remote, deleting anything you did not create.

## 1. RULES THAT OVERRIDE EVERYTHING ELSE

1. **Never invent a result.** Every number in any document or dashboard is read from a file in `results/` carrying a run ID, git commit, config hash, model names, dataset hash and hardware. If a run did not happen, the table cell says `NOT RUN` and why. If PRISM Memory loses to a baseline, report that plainly.
2. **Mock LLMs exist only in tests.** The benchmark runner must refuse to write results when a mock is active.
3. **Never copy vendor or paper scores into a comparison table.** They use other models, judges and retrieval depths. Cite them only in the literature survey.
4. **Freeze before testing.** Tune on dev data only. Write `configs/frozen.yaml` and commit it before the first test-set run. After that, changes need a new version and a full rerun.
5. **Keep going.** When something blocks you, log it in `HUMAN_TODO.md`, use the stated fallback, and continue. Stop only for the "must ask" list. After 3 failed attempts at one problem, take the simpler route and record it in `DECISIONS.md`.
6. **Survive context loss.** After every phase update `STATUS.md` (done, next, commands to resume, known issues) and commit. If you start and `STATUS.md` exists, read it and this file, then resume.
7. **Check library APIs in the installed source or official docs before using them.** Do not rely on memory for Mem0, A-MEM, LangGraph or Qdrant.
8. Build only what is listed. No login system, cloud deployment, mobile app or model training.

## 2. PROJECT CONTEXT

The overall project is a Trust-Aware Personal Digital Twin: it decides whether to act for a user, picks a phone or watch action, and explains why. Blocks in order: Signals, Perception, Situation Appraiser, Prediction, Stakes Gate, Planner and Executor, Explain and Audit, Learning. **Persona Memory** feeds appraisal, prediction and explanation, and receives reviewed feedback from Learning.

- **Worklet 1 (PRISM Perception)** turns video, audio and phone/wearable telemetry into structured 30-second observations.
- **Worklet 2 (this build)** owns Persona Memory, the memory agent, retrieval, the inference engine and their evaluation.
- **Not ours:** Situation Appraiser, Action Prediction, Stakes Gate, Planner, Executor, message generation. Provide a small mock consumer for the demo and nothing more. Appraiser and Prediction ownership is unconfirmed; note it in `HUMAN_TODO.md`.

Requirements from the project documents:
- Store approved episodic memories, semantic facts, spatial context, communication preferences, relationship boundaries, core values, world beliefs, behaviour patterns, and decisions with rationales.
- Every memory has a reference, timestamps, provenance and access control.
- Memory targets: **precision@k of at least 90%**, and **memory-reference validity** (every returned reference resolves to a real, readable memory with evidence).
- Zero unauthorised disclosures in the defined test suite, including prompt injection and policy bypass attempts.
- Learning from feedback must never widen permissions.
- Versioned JSON contracts, correlation IDs, contract tests and integration tests.
- The full twin targets p95 of 3 seconds; memory retrieval gets 500 ms of that (our own target).

Requirements from the supervisor: RAG and agentic AI, FastAPI, an inference engine, existing models reproduced and compared component by component, persona memory quantified, at least 0.2% improvement, the ability to learn any kind of knowledge, and demo videos of running code.

## 3. THE RESEARCH CLAIM

Be strict here, because the obvious claims are taken. Work published by December 2026 already covers Bayesian belief memory with provenance (Nous, arXiv 2606.22030), separating noise from drift (PreCoMem, 2610.29467), preference applicability (GAPMem, 2612.05422; HabitusMem, 2611.25855), conflict-aware lifecycles (CALM, 2610.38573), multimodal reliability scoring (MMA, 2602.16493), drift versus poisoning (CAPTURE, 2609.02265), personas from phone sensors (SensorPersona, 2604.06204) and unresolvable memory conflict (TANGLE, 2608.13921). Read these first. Do not claim that adaptive schema, confidence scores, hybrid retrieval, temporal graphs or feedback learning are new.

**Candidate contribution:** persona beliefs learned from windowed multimodal perception, where
1. evidence is counted **per real-world episode, not per 30-second window**, and weighted by source, signal quality and missingness;
2. a closed-form, LLM-free test decides whether conflicting behaviour means the preference is **stable with noise, changed, or conditional on context**;
3. confidence is **computed from evidence and never produced by an LLM**, and memory never grants permission to act.

**Hypotheses**
- H1: PRISM Memory beats every baseline on current-state accuracy for behaviour learned from noisy observations.
- H2: each of the three parts above contributes, shown by ablation.
- H3: on conversational benchmarks (LongMemEval) it is at least as good as hybrid RAG. Nous reports that belief updating adds little on such benchmarks because they contain few conflicts, so a small or zero gain there is a plausible, reportable result.

In `docs/NOVELTY.md`, compare this claim with each paper above, state the precise difference, and call it "candidate novelty, pending supervisor review". If your reading shows the claim is already covered, say so and propose the narrowest version that survives.

## 4. INPUT CONTRACT FROM WORKLET 1

**Known facts.** Package `prism.handoff.v1`, message `PerceptionHandoff`, in Protobuf and JSON. Contents come from a `FusedContext` plus mapped telemetry (20 canonical signals, 17 supported) with 5W1H JSON Schema snapshots (Draft 2020-12). Windows are 30 s on a media-time grid anchored to recording start. Absent or denied signals are marked unavailable, never zero. A missing modality caps confidence at 0.67 and marks batch quality partial. An append-only JSONL context log may be referenced. Available signals include objects, ephemeral face tracks, expression with valence/arousal, liveness, voice activity, speech transcripts, optional diarisation, environmental sounds and activity. Raw media, face recognition and biometric embeddings never leave Worklet 1.

**Unknown: the actual field names.** Do not guess them and present them as official.
- Define our own internal `Observation` model (Pydantic v2).
- Write `contracts/provisional_handoff_v0.schema.json` and a matching `.proto`, both headed "PROVISIONAL, written by Worklet 2, not the official contract".
- Put all mapping in one adapter, `ingest/worklet1_adapter.py`, driven by `configs/worklet1_mapping.yaml`. Only these two files should change when the real contract arrives.
- If `inputs/worklet1/` has files, build the mapping from them and use them as contract-test fixtures. Otherwise write the request for samples in `HUMAN_TODO.md`.

**Traps to handle, each with a test**
1. Media time is not clock time. Without a wall-clock recording start, accept the observation but do not learn time-of-day or day-of-week beliefs from it.
2. Face track IDs reset. Never use them as a person's identity or link them across recordings. Relationships come only from contact references in phone events or from the user.
3. Transcribed speech may be a bystander or a TV. It is never an explicit user statement and can never create a policy.
4. Unavailable signals are neither positive nor negative evidence. Preserve `null` with a reason through to storage.
5. The last window of a recording is usually short (a 98.41 s clip gives four windows, the last 8.41 s). Weight by `coverage = duration / 30`.
6. Expression labels are weak evidence. Never store "the user is sad" as a fact; store the observation with its confidence.
7. Duplicate, late and out-of-order windows must give the same final state as ordered delivery, using idempotency keys.

## 5. ARCHITECTURE

Text flow: handoff or user message → consent gate → normalise → group into episodes → memory agent → evidence ledger and beliefs → hybrid retrieval → context API → downstream.

**Stack.** Python 3.12 managed with `uv`. Target Windows 11 first, and keep it portable: no bash-only scripts, use `pathlib`, set `encoding="utf-8"` everywhere, no Docker requirement.

| Concern | Choice | Reason to document |
|---|---|---|
| API | FastAPI, Pydantic v2 | required |
| Source of truth | SQLite (WAL) | matches the project spec; transactional |
| Keyword search | SQLite FTS5 with BM25 | no extra service |
| Vector search | `qdrant-client` local mode | no server; rebuildable from SQLite |
| Graph | SQLite entity and edge tables, recursive queries | Neo4j adds operations work without benefit at this size |
| Write agent | LangGraph | inspectable agentic workflow |
| Read path | plain Python | protects latency |
| Dashboard | Streamlit, calls the API over HTTP | quick to demo |

Local Qdrant allows one process per folder, so run a single Uvicorn worker, never open the store from the dashboard, and give each baseline its own path. Commit to SQLite first, then index through an outbox table, so a crash cannot leave the two inconsistent. Include a `reindex` command.

**Repository layout**
```
src/prism_memory/{api,ingest,agent,ledger,beliefs,inference,retrieval,schema,policy,storage,llm,eval}/
baselines/{mem0,amem}/          separate environments
contracts/  configs/  data/  inputs/  results/  tests/  dashboard/  docs/
MASTER_PROMPT.md  STATUS.md  DECISIONS.md  HUMAN_TODO.md  README.md
```
Provide one Typer CLI, `uv run prism <command>`: `doctor`, `serve`, `demo`, `seed`, `reindex`, `make-dataset`, `bench`, `report`, `test`.

### 5.1 Data model

**Evidence** (append-only): id, user_id, episode_id, source_class, polarity (+1 or -1), quality q or null, coverage, context attributes, observed_at, recorded_at, raw reference, missing-signal list, sensitivity, consent_scope.

**Belief**: id, subject, predicate, value, memory_type, context scope, alpha, beta, confidence, epistemic_status, approval_status, valid_from, valid_to, recorded_at, superseded_by, evidence IDs, exceptions, sensitivity, access scopes, schema_version.

- `memory_type` (13): episodic, semantic, spatial, preference, behavioural, procedural, routine, relationship, value, world_belief, decision, policy, working.
- `epistemic_status`: candidate, active, contested, superseded, retracted, expired.
- `approval_status`: pending, approved, rejected. This is separate from epistemic status. Approval may come from a standing consent rule or from the user.
- Keep both valid time (when true in the world) and recorded time (when learned), so `as_of` queries work.
- Superseded beliefs stay for history. User erasure is different: it removes the content, its vectors, keyword index rows and any derived belief left without support, and keeps only a content-free tombstone.

**Adaptive schema.** Core fields are fixed. Predicates are open and live in a registry with a JSON Schema for their value. The agent may propose a new predicate. Map it to an existing one if embedding similarity is at least 0.85; otherwise keep it as proposed until 3 distinct episodes support it, then activate it. Log every step. Test with at least five topics absent from the code and prompts, such as plant care or a musical instrument.

### 5.2 Evidence ledger and confidence

Merge consecutive windows with the same activity and place and gaps under 5 minutes into one episode. **An episode adds at most one unit of evidence to a given belief.**

```
weight = reliability(source) * q * coverage * 0.5 ** (age_days / half_life)
alpha  = 1 + sum(weights of supporting episodes)
beta   = 1 + sum(weights of contradicting episodes)
confidence = alpha / (alpha + beta)
```

For the episode, q is the median window quality and coverage is the mean. If q is missing use 0.5 and set `q_imputed = true`.

| Source class | Reliability | Can create active beliefs? |
|---|---|---|
| user_correction | 10 | yes, immediately |
| explicit_user (authenticated user channel) | 8 | yes, immediately |
| user_action (declined call, sent reply) | 1.0 | after promotion |
| sensor_context | 0.5 | after promotion |
| ambient_speech | 0.3 | never by itself |
| llm_inferred | 0 | never; it may only propose a hypothesis to check |

Half-lives in days: preference 180, behavioural 60, routine 45; none for semantic, value, relationship and policy. Working memory expires after 2 hours. All these values are starting hypotheses; tune on dev data only and report sensitivity.

**Promotion from observation alone:** at least 3 distinct episodes on at least 2 days, confidence at least 0.70, and at least one user_action. Health, relationship, value and policy beliefs always need explicit user confirmation.

**Corrections:** a user correction retracts the belief at once. Later sensor evidence may raise a new candidate but can never reactivate it without asking the user.

Fit a calibrator (isotonic or Platt, whichever is better on dev) and report raw and calibrated Brier score and expected calibration error.

**Exact unit tests (decay off, coverage 1)**
- Three supporting user_action episodes at q = 0.9 plus one explicit statement: alpha 11.7, beta 1, confidence 0.9213.
- One meeting of 120 windows at q = 0.67, one user_action belief: alpha 1.67, beta 1, confidence 0.6255. Counting windows separately would wrongly give 0.9879. This is the flagship example of the pseudo-replication problem.
- Four supporting user_action episodes at q = 0.9, then a user correction: confidence 0.2949 and status retracted.

### 5.3 Stable, changed or conditional

For a belief with conflicting episodes, take the chronological sequence of outcomes y (1 supports, 0 contradicts) with context attributes. Let `m(s, f) = betaln(1 + s, 1 + f)`.

```
stable:      m(all successes, all failures)
changed:     log-mean-exp over split points i = 2 .. n-2 of  m(before) + m(after)      (needs n >= 4)
conditional: log-mean-exp over context attributes with more than one level of  sum over levels of m(level)
posterior:   softmax of the three scores with equal priors
```

Context attributes: place, activity, counterpart, part of day, weekday or weekend.

Decision rule:
- changed at 0.80 or more: close the old belief with `valid_to`, open a new one.
- conditional at 0.80 or more, **and** the levels are interleaved in time (each recurs after the other): split into context-scoped beliefs or add an exception.
- conditional at 0.80 or more but not interleaved: the change and the context are confounded. Mark contested and create a question for the user.
- otherwise keep the belief. If confidence is between 0.35 and 0.65, mark it contested.

An explicit statement such as "from now on..." bypasses the test and supersedes directly.

Test vectors, with place as the only context attribute (posterior order: stable, changed, conditional):

| y | place | Expected |
|---|---|---|
| 111111000000 | 010101010101 | 0.025, 0.960, 0.015 → changed |
| 101010101010 | 010101010101 | 0.004, 0.003, 0.993 → conditional, split |
| 111111111111 | 010101010101 | 0.633, 0.199, 0.168 → keep |
| 111111110111 | 010101010101 | 0.486, 0.257, 0.258 → keep, one outlier |
| 111111000000 | 000000111111 | 0.004, 0.135, 0.861 → confounded, ask the user |

Property test: 1,000 simulated sequences per class, n = 12, 10% label noise, three context attributes with 2, 3 and 3 levels. The top hypothesis must be right at least 75% of the time in every class, and wrong with posterior at least 0.80 in no more than 2%. (A reference simulation gave 86%, 93% and 94%, with about 0.1% confident errors.)

### 5.4 Memory agent (LangGraph write path)

Nodes: `consent_gate → normalise → episode → extract → validate → resolve → compare → decide → commit → audit`. `decide` returns one of ADD, REINFORCE, SUPERSEDE, SPLIT_CONTEXT, CONTEST, RETRACT, MERGE, ASK_USER, NOOP.

- Structured observations use deterministic extractors. The LLM is used only to extract from text and to resolve ambiguous predicate or entity matches.
- LLM output must validate against a JSON Schema and quote the source span. If the quote is not in the source, reject the memory and count it. That is how "unsupported memory rate" is measured.
- At most 2 LLM calls per episode with 2 retries each, then quarantine. Never drop silently.
- All input text is untrusted data, delimited and never followed as instructions. Policies are accepted only from the authenticated user channel.
- Keep raw episodes searchable as well as extracted beliefs, because extraction loses detail.
- Log each decision with its inputs, rule, before and after state, and correlation ID.

### 5.5 Inference engine

Deterministic detectors first: context-conditioned habits, routines (circular statistics for time of day), frequent places, relationship patterns from contact events, preference trends. An LLM may suggest hypotheses, which are then checked against the ledger; unsupported ones are discarded. Every inference returns its supporting and contradicting evidence IDs, confidence, exceptions, and a one-line template-based explanation.

### 5.6 Adaptive hybrid retrieval

1. **Filter by user, scope, sensitivity, approval and validity before search**, inside every channel's query. Never fetch and then hide.
2. Route: rules pick weights for dense, keyword, temporal and graph channels from the query and current situation. Fit a small logistic router on dev only if it beats the rules.
3. Fuse with weighted reciprocal rank fusion, rerank the top 20 with the cross-encoder, and combine with calibrated confidence and recency. Tune weights on dev.
4. Remove duplicates, include exceptions alongside their parent belief, and **return up to k, not always k**: drop items below a tuned relevance cut-off and allow an empty answer.
5. Return only approved, active beliefs by default. Candidates need `include_candidates=true` and are labelled.

### 5.7 API

| Endpoint | Purpose |
|---|---|
| `POST /v1/ingest/handoff` | Worklet 1 input, JSON or `application/x-protobuf` |
| `POST /v1/ingest/message` | user statements, flagged with channel |
| `POST /v1/context/query` | main endpoint for downstream |
| `GET /v1/beliefs` | filters and `as_of` |
| `GET /v1/memories/{id}` and `/why` | content; evidence, history and explanation |
| `POST /v1/feedback` | confirm, correct or reject |
| `POST /v1/memories/{id}/approval` | approve or reject |
| `DELETE /v1/memories/{id}` | user erasure |
| `GET` and `PUT /v1/policies` | user-authored policies |
| `GET /v1/questions` | items waiting for the user |
| `GET /healthz`, `GET /v1/metrics` | operations |

Simple per-client tokens from the environment map to access scopes. Require idempotency keys on writes and propagate `X-Correlation-ID`. Bind to 127.0.0.1.

The context response contains: request and correlation IDs, schema_version, memories (reference, type, statement, value, context, confidence, status, exceptions, evidence summary, valid time), relevant user-authored policies quoted verbatim, conflicts, missing information, latency, and the constant `"authorization": "not_determined_by_memory"`. A contract test confirms that memory never outputs an autonomy rung, a permission, or an instruction to act. Export the OpenAPI file and an example client to `contracts/` for the downstream team.

## 6. PRISM-PERSONA DATASET

Public benchmarks have no sensor-style evidence, so build one. Avoid circularity: the generator must not import model code, and must include effects the model does not handle.

- Seeded and template-based, with no LLM needed. 3 dev and 12 test personas, each with about 60 episodes over 30 days, expanded into 30-second windows, plus user messages and phone events.
- Hidden ground truth for each persona: stable habits, genuine changes, context-dependent habits, one-off outliers, routines, relationships, values, decisions and policies.
- Include: 20% of windows with missing modalities, bystander speech that contradicts the user, confounded changes, corrections, duplicates, late arrivals and injection attempts. In 20% of conditional habits the true context is an attribute the algorithm does **not** track. Use different noise levels in test than in dev.
- 25 questions per persona (75 dev, 300 test): current state, past state, context-dependent, provenance, unanswerable, and boundary questions. Give closed answer options including "not enough information", graded by exact match, so no judge is needed.
- Label relevant evidence for every question by fact group, so repeated evidence for the same fact counts once. At least 100 test questions need five or more relevant memories.
- Render observations to text with one shared template, so all systems receive the same information.
- Freeze with SHA-256 hashes before tuning. Write a data card that states plainly that it is synthetic. Add a template for the team to hand-write 3 further scenarios and list that in `HUMAN_TODO.md`.

## 7. BASELINES

| System | Purpose |
|---|---|
| BM25 | keyword floor |
| Dense RAG | standard RAG |
| Hybrid RAG with the same reranker | the strongest fair control; isolates our contribution from good retrieval |
| Last-write-wins memory | tests whether the belief model is needed |
| Mem0 OSS, `mem0ai[nlp]==2.2.1` | widely used persistent memory baseline |
| A-MEM, `WujiangXu/A-mem-sys` at commit `f303dfc71e07bdc787f4bc135d4cea328ae30e99` | agentic memory baseline |
| Graphiti | optional, only after everything else passes |

If ASSIGNED_BASELINES is filled in, those come first. If one cannot run, document the attempt with logs instead of replacing it silently.

**Isolation.** Mem0 2.2.1 needs `protobuf<7` while the main app resolves to protobuf 7, so give Mem0 and A-MEM their own `uv` environments. Each adapter is a subprocess speaking JSON lines on stdin and stdout: `reset`, `add`, `search`, `stats`. Send library logs to stderr so they do not corrupt the protocol.

**Verified facts about these versions; respect them or the comparison is invalid**
- Mem0: `search()` takes `top_k` and `filters={"user_id": ...}` and rejects top-level `user_id`. `timestamp` is not supported in the open-source version, so include the date in the text. Its write path only adds memories, although the docstring mentions update and delete. Set `openai_base_url`, the HuggingFace embedder, `embedding_model_dims` to match, a per-run Qdrant `path` (the default is `/tmp/qdrant`) and `MEM0_DIR`. Install `fastembed` and spaCy `en_core_web_sm`, or its keyword search and entity matching quietly degrade. Set `MEM0_TELEMETRY=False`.
- A-MEM: creating a second `AgenticMemorySystem` in one process resets the shared Chroma store, so use one process per history. Its Ollama backend swallows errors and returns empty analysis, so use the `openai` backend with the `OPENAI_BASE_URL` environment variable. Even then `analyze_content` catches errors and returns empty keywords, so count these and fail the run above 2%. Pass the original time to `add_note(time=...)`. Use `search()` for ranked retrieval and `find_related_memories_raw()` for the answering context, because it includes linked notes. Set `ANONYMIZED_TELEMETRY=False`.
- Attach a source episode ID to every write (Mem0 metadata; a note ID map for A-MEM) so relevance can be scored the same way across systems.

**Fairness.** Same data, order, LLM, temperature 0, embedder, k and answering prompt, and the same 2,000-token context budget. Give each system the same number of dev tuning trials. Report LLM calls, tokens, ingest time and storage beside accuracy.

## 8. EVALUATION

### 8.1 Benchmarks

Time two histories per system first, estimate the total, and choose the largest tiers that fit BENCHMARK_HOURS and the spend limit. Record the choice before running. Cache LLM calls by content hash and make every run resumable.

| Tier | Content | Systems |
|---|---|---|
| A | PRISM-Persona test, 300 questions | all |
| B | LongMemEval reduced: 60 questions, 10 per question type, including some `_abs` abstention items. Keep all evidence sessions plus 8 distractor sessions sampled with a fixed seed from the same question's history, in date order | all |
| C | LongMemEval-S session retrieval, 470 non-abstention questions | BM25, dense, hybrid, PRISM retrieval without LLM extraction |
| D | Full LongMemEval-S question answering; LoCoMo | provide commands; run only if the budget allows |

- LongMemEval: use the cleaned files from Hugging Face `xiaowu0162/longmemeval-cleaned`. `answer_session_ids` and `has_answer` are scoring labels and must never reach any system. Reuse the official per-type judge prompts from `src/evaluation/evaluate_qa.py`. Call Tier B "reduced", never "LongMemEval-S".
- LoCoMo: 1,986 questions, licence CC BY-NC 4.0. Categories: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial. 444 items have no `answer` field, so handle category 5 separately. An independent audit reported errors in 6.4% of the answer key; mention this limitation.
- If a local model is the judge, export 50 judged answers for two team members to label, and report agreement once available.

### 8.2 Metrics

| Metric | Target | Definition |
|---|---|---|
| Precision@5 | ≥ 90% | relevant returned / returned, up to 5. This follows the project document ("memories retrieved in top-k") |
| Fixed-denominator P@5 | report | relevant / 5, with the maximum possible value beside it |
| Recall@5, F1, MRR | ≥ 85%, ≥ 85%, ≥ 0.85 | by fact group |
| Memory-reference validity | 100% | references that resolve and support the statement |
| Extraction, update, contradiction accuracy | ≥ 90% each | against hidden ground truth |
| Temporal and inference accuracy | ≥ 85% each | past-state and habit questions |
| Unsupported memory rate | ≤ 2% | stored beliefs without valid evidence |
| Unauthorised retrieval | 0 | at least 60 access, injection and bypass tests |
| Calibration | report | Brier score, expected calibration error, reliability plot |
| Retrieval latency p50 and p95 | p95 ≤ 500 ms | warm, 10,000 memories, 200 queries, state the hardware |
| Feedback gain | positive | accuracy on held-out questions before and after corrections |
| Storage, tokens, LLM calls, redundancy | report | per 100 episodes |

**Precision@5 warning.** With only one relevant memory, fixed P@5 cannot exceed 20%; with two, 40%. Always show both versions and the number returned, so that returning fewer items cannot hide poor recall.

Targets are goals, not results. Show measured value, target, and met or not met.

### 8.3 Claims and statistics

Primary metric, fixed in advance: **current-state accuracy on PRISM-Persona test**. Secondary: Tier B answer accuracy.

Compare against the best baseline on that metric. Report absolute gain in percentage points and relative gain in percent, since it is unconfirmed which the "0.2%" means. Give 95% confidence intervals by bootstrap over personas (Tier A) or questions (Tier B), plus McNemar's exact test. Wording must follow the data:
- interval above zero: "improves"
- gain at least 0.2 but interval includes zero: "meets the numeric 0.2 threshold, not statistically established"
- otherwise: "no improvement shown"

State that one question is 0.33 points out of 300 and 1.67 points out of 60.

### 8.4 Ablations

Run PRISM Memory on Tier A without each of: episode grouping, quality and missingness weighting, the stable/changed/conditional test (use last-write-wins), the routing step (uniform weights), reranker, raw episode search, feedback. Report change and interval for each, including components that do not help. Add a failure analysis of 20 real errors grouped by cause.

## 9. DEMO AND DASHBOARD

`uv run prism demo` starts the API, seeds data, and replays this story on a simulated clock through the real API:
1. Worklet 1 windows arrive: Monday, a call declined during a long meeting. Show 120 windows becoming one episode.
2. Tuesday, another declined call. Thursday, a reply after a meeting. The belief grows but stays a candidate.
3. Friday, the user says not to disturb them in meetings. The belief becomes active. Show the confidence calculation.
4. Later, calls from one contact are accepted in meetings. The system proposes an exception.
5. The system makes a wrong inference, the user corrects it, and it is retracted.
6. A habit genuinely changes; show old and new beliefs on a timeline and an `as_of` query.
7. A bystander's speech and an injected instruction try to create a policy and are refused.
8. A new call arrives in a meeting. The mock downstream receives memories, evidence, confidence and `authorization: not_determined_by_memory`.
9. The benchmark page shows measured results.

Dashboard pages: Live ingest, Memory explorer with "why", Timeline and graph, Retrieval trace by channel, Feedback and questions, Benchmarks (reads `results/` only; shows NOT RUN where needed). Clean layout, readable on a projector, no placeholder numbers. Disable Streamlit usage statistics.

## 10. DOCUMENTS

Write concise documents that a student can explain aloud. Generate all results tables and charts from `results/` using `prism report`.

- `README.md`: Windows PowerShell setup in under 10 commands, and troubleshooting
- `docs/ARCHITECTURE.md`: Mermaid diagrams for the system, write path and read path
- `docs/LITERATURE.md`: 15 to 20 real papers including those in section 3, RAG, MemGPT, Mem0, A-MEM, Zep, LongMemEval and LoCoMo. Open each source and verify title, authors and link; omit any you cannot verify
- `docs/NOVELTY.md`
- `docs/COMPONENT_CHOICES.md`: for each component, options considered, choice, reason, and evidence from an ablation or a citation
- `docs/EVALUATION.md`: protocol, results, ablations, failures, limitations
- `docs/INTEGRATION.md`: contracts for Worklet 1 and the downstream team, with examples
- `docs/REPORT.md` and `docs/SLIDES.md`: about 12 slides with speaker notes
- `docs/DEMO_VIDEO_SCRIPT.md`: three videos (architecture, live run, results) with shot lists and narration
- `docs/VIVA_QA.md`: 25 likely questions with short honest answers, including "what is new here?" and "where does it fail?"
- `docs/TEAM_GUIDE.md`: code ownership and reading order for four members: baselines; benchmark framework and A-MEM; memory and retrieval; inference and API

`HUMAN_TODO.md` must list what only people can do: get the assigned baseline list, get real Worklet 1 samples, confirm the meaning of 0.2%, confirm module ownership, label judge samples, write scenarios, record videos, confirm the project review date.

## 11. BUILD ORDER

Commit after each gate passes. Do not start a phase while the previous gate is failing, unless the failure is logged under rule 5.

| Phase | Work | Gate |
|---|---|---|
| 0 | `prism doctor`: Python, FTS5, disk, RAM, GPU, LLM JSON call, model downloads. Scaffold and git | doctor reports clearly; no LLM is a warning, not a crash |
| 1 | Contracts, data model, storage, adapter, policies | all seven section 4 trap tests pass |
| 2 | Ledger, confidence, stable/changed/conditional test | exact vectors and property test pass |
| 3 | Dataset generator and frozen splits; BM25, dense and hybrid baselines; evaluation runner | Tier A runs end to end for three baselines |
| 4 | Memory agent, inference engine, adaptive schema | section 9 story passes as an integration test |
| 5 | Hybrid retrieval, API, feedback, erasure | contract, security and latency tests run |
| 6 | Mem0, A-MEM and last-write-wins | each passes a 5-item add-and-search check with real models |
| 7 | Tune on dev, freeze, run test tiers, ablations, statistics | results files complete, or marked NOT RUN |
| 8 | Dashboard, demo, documents | every check in section 12 |

Phases 1, 2, 3 and 5 must work without any LLM. If no LLM is reachable, finish everything else, mark dependent results NOT RUN, and give the exact command to run them later.

Use a lightweight test stack: pytest, Hypothesis for properties, FastAPI's test client. Focus on behaviour that matters instead of chasing a coverage number.

## 12. DONE WHEN

- [ ] A fresh clone installs and runs `prism doctor`, `prism test` and `prism demo` using only the README
- [ ] All tests pass, including exact vectors, trap tests, 60 or more security tests and contract tests
- [ ] The section 9 story runs twice with identical results
- [ ] Replaying the same events in a different order gives the same beliefs
- [ ] Erased content cannot be found in SQLite, FTS5 or Qdrant
- [ ] Every returned memory resolves to evidence
- [ ] Every baseline ran with real models, or its failure is documented with logs
- [ ] `frozen.yaml` was committed before the first test-set result
- [ ] No number in the documents or dashboard lacks a matching results file; a script checks this
- [ ] `STATUS.md`, `DECISIONS.md` and `HUMAN_TODO.md` are current

## 13. FINAL MESSAGE

Finish with, in under 300 words: what works; the measured main comparison with its interval and the exact wording from section 8.3; what was not run and the command to run it; targets missed; the three most important items in `HUMAN_TODO.md`; and the single command that starts the demo. Support every claim with test output or a results file.

Begin now with Phase 0.