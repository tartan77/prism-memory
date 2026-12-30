# PRISM Memory architecture

```mermaid
flowchart LR
  W1[Provisional Worklet 1 JSON or Protobuf] --> A[Scope and consent gate]
  U[Authenticated user] --> A
  A --> N[Normalize observation]
  N --> E[Episode grouping]
  E --> L[Evidence ledger / SQLite WAL]
  L --> B[Bayesian beliefs and lifecycle]
  B --> R[Scoped keyword + lexical vector retrieval]
  R --> C[FastAPI context response]
  C --> D[Mock downstream consumer]
  U --> F[Feedback and approval]
  F --> L
  C --> X[No authorization from memory]
```

```mermaid
flowchart LR
  A[Consent] --> B[Normalize] --> C[Episode] --> D[Extract structured claims or real LLM text]
  D --> E[Validate source and quotes] --> F[Resolve predicate] --> G[Compare hypotheses] --> H[Decide status] --> I[Commit transaction] --> J[Audit]
```

```mermaid
flowchart TD
  Q[Authenticated query] --> S[User scope sensitivity approval validity]
  S --> F[FTS5 BM25]
  S --> V[TF-IDF lexical fallback]
  S --> T[Temporal and context channels]
  F --> W[Weighted RRF]
  V --> W
  T --> W
  W --> E[Evidence resolution]
  E --> C[Context and exceptions]
```

The core write orchestration is deterministic Python with SQLite projections and authorized in-memory FTS5/TF-IDF ranking. An optional compiled LangGraph agent (`agentic/langgraph_agent.py`) and optional real BGE-small + MiniLM cross-encoder retrieval (`retrieval/bge.py`) are implemented with lexical/rules fallback and unit tests; lexical retrieval and the deterministic rules path remain the default. Local Qdrant is not implemented The outbox is persisted, but a vector consumer is not implemented. Episode rebuild is intentionally simple and inefficient for large histories. The graph is represented by evidence and context references, not a full graph query engine.

## Read-only extended memory block (`GET /v1/memory-block`, `prism memory-view`)
`src/prism_memory/memory_block.py` builds a derived, read-only projection over the existing normalized ledger tables — it does **not** alter the database schema or persist new fields. Each memory record extends the native belief fields with `memory_id`, `record_type`, `summary`, `tier` (`current` ≤ 2 h or working / `short_term` ≤ 7 d / `long_term` for timeless types `semantic`, `policy`, `value`, `relationship` or age > 7 d), `age_seconds`/`age_days`, `confidence`/`alpha`/`beta`, `polarity`, `epistemic_status`/`approval_status`, `evidence_count`/`supporting_count`/`contradicting_count`, dominant `source_class`, `detectors`, `ttl_s`/`expires_at` for working memory, `valid_from`/`valid_to`, `conflicts_with`, `context_scope`, `exceptions`, `scope`, `sensitivity`, `relationship`/`relationship_level`/`effective_relationship_level`, and anomaly detail. Policies are included as rule records.

Relationship levels are derived from the relationship label/counterpart on evidence and beliefs using one fixed vocabulary, matched as whole normalized labels (ignoring case, spaces and hyphens): **L1** inner circle (`mom`, `dad`, `close friend`; affection 1.0, high trust, long-term protected), **L2** extended circle (`friend`, `school_friend`, `colleague`, `relative`; affection 0.25, medium trust, long-term protected), **L3** unknown/service (`family_doctor`, `delivery_partner`, `unknown`; no affection, verify first, promote only by explicit user), **L4** spam/hostile (`spam`, `scam`; negative affection, untrusted, never stored as a relationship). `delivery_person` maps to `delivery_partner`; any other value becomes `unknown` (L3).

**Anomaly protection:** transient negative interaction evidence (fight/conflict/negative polarity or an unapproved withdrawal such as a declined/missed call) tied to an L1/L2 relationship is marked `anomaly: true` with `long_term_memory_affected: false` and `relationship_memory_changed: false`; it does not change the stable `relationship_level` or `effective_relationship_level`, and is reported as short-term/current anomaly metadata only. Approved routine behaviour (e.g. an established `wait` pattern) is not treated as an anomaly. The underlying belief engine already treats `relationship`/`value`/`policy` as `SENSITIVE_TYPES`, so inferred/negative contradictions stay candidate/pending unless an authenticated explicit user statement or correction retracts or changes the relationship; only such explicit evidence sets `relationship_memory_changed: true` (with `changed_by: explicit_user`) and allows the effective level to change/drop. The projection never writes to or mutates the stored long-term belief.

`GET /v1/memory-block` mirrors `/v1/beliefs` authentication (`owner`/`reader` roles, user check, scope/sensitivity filtering): reader sees only approved+active beliefs in their scopes/sensitivities, owner additionally sees candidates/contested/retracted; optional `as_of` replays beliefs and evidence up to a timezone-aware timestamp; `GET /v1/persona/*` remain unchanged. Every response keeps the invariant `authorization: not_determined_by_memory`, `view: read_only_projection`, `store_persisted: false`. `prism memory-view --db ... --out ...` writes a self-contained filterable `memory_view.html` with relationship-level, anomaly, memory, and policy tables. The old `sampri` Worklet-2 viewer/DB was used only as visual inspiration and is untouched.

## Claim pipeline (`POST /v1/claim`, `w2_to_w3.claim.v1`)
`src/prism_memory/pipeline.py` joins the authenticated ledger to the rule-based situation appraiser and action predictor. For a request `{user_id, snapshot, event?, user_state?, device_capabilities?, data_origin?, action_horizon_ms?, handoff_id?}` it reads only approved + active beliefs (and their evidence) inside the token's scopes/sensitivities, maps action-tendency beliefs (`call_action_<relationship>` or explicit `context_scope.relationship`; `memory_type` behavioural/routine; positive polarity; value in `reply_now`/`wait`/`decline`/`propose_time`) whose `context_scope` fully matches the snapshot, runs `appraise()` then `predict()`, logs a minimal `CLAIM` audit row, and returns the Team 2 -> 3 lean schema document (`contracts/claim_v1.schema.json`, `contract_version` `1.3.0-lean`): identifiers, `snapshot_ref`, `event`, `sender`, object-shaped `claim` and `confidence`, `user_state`, `prediction_status`/`action_horizon_ms`/`predicted_user_actions`/`prediction_confidence`, `device_capabilities`, non-authoritative `advisory`, plus optional `evidence`, `memory` (belief and episode refs) and `retrieved_memories` (`behavior_pattern` records with provenance). Internal action labels are mapped onto the schema `ActionEnum` by event type. Extra top-level fields keep the project invariant `authorization: not_determined_by_memory` and add `flags`, `appraisal_outcome` and `latency_ms`. Caller-supplied memories and unknown fields are rejected; prompt/notification content is not analyzed, so `sensitivity_flags.assessment_status` is `not_checked`. The standalone `serve/app.py` `/v1/appraise-predict` endpoint remains a synthetic in-memory demo, and the claim response is not yet integrated with a Worklet 3 Stakes Gate.

## Action-prediction agent (`POST /v1/agent/predict-action`)
`src/prism_memory/agentic/persona_agent.py` is an LLM-first, multi-tool action predictor over the same authorized memory tools. Its scope is strictly **what action** the user would most likely take (`reply_now`, `wait`, `decline`, `propose_time`); it does **not** draft or choose reply wording, which belongs to the downstream action block. The old `/v1/agent/persona-respond` path remains a hidden compatibility alias with the same action-only response. `src/prism_memory/eval/persona_action_eval.py` (`prism eval-persona-actions`) evaluates held-out 4-persona action prediction on a chronological 70/30 split with a train-only Store (no test-event leakage), reporting action accuracy, citation validity, authorization invariant, action-only scope, fallback rate, confusion matrix, and latency. `src/prism_memory/eval/finetune_export.py` exports action-only SFT targets (no reply text).

## Offline capture and online sync (`POST /v1/sync/batch`, `prism sync-push`)
`src/prism_memory/sync/queue.py` provides `OfflineQueue`, a local SQLite `pending_events` store that survives restarts and emits pending events in `(occurred_at, client_seq)` order. `src/prism_memory/sync/client.py` (`SyncClient`, CLI `prism sync-push` / `prism sync-status`) builds a deterministic content-keyed batch and sends it with the owner bearer token. On success, synced local payloads are cleared; conflicts retain their payload for review.

`POST /v1/sync/batch` (owner role only) accepts a bounded batch of strict events (`message`, `observation`, `approval`, `erase`, `feedback`, `policy`). Before applying anything it validates every payload, user ID, scope/sensitivity/consent, and checks that no source event was already erased. Events are replayed chronologically even if transmitted out of order. Batch retries with the same `Idempotency-Key` and body return the cached response (`replayed: true`); different bodies under that key return 409. Individual `client_event_id` replays are deduplicated through `sync_events`. Domain conflicts (for example approving a retracted/superseded/missing memory) are returned as per-event `conflict` results rather than silently succeeding or failing the whole batch; the local queue keeps them durable for review (`conflicts()`, `reopen_conflicts()`). Erasures create tombstones, purge sync caches, and cause replay of erased source events to fail with 403. Every response keeps `authorization: not_determined_by_memory`; sync never authorizes an action. The endpoint shares the existing 128 KiB request-body bound.

A runnable offline-to-online demo is in `scripts/demo_offline_sync.py` (temporary SQLite files + in-memory server; no network). The action label definitions and the proposed-but-not-enabled `notify_user` schema are documented in `docs/ACTION_SPACE.md`.

A minimal stdlib-only local offline capture UI lives in `src/prism_memory/sync/capture_ui.py` (`scripts/offline_capture_ui.py`).
