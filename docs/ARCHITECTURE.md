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

The code uses a deterministic Python write orchestration, SQLite projections, and authorized in-memory FTS5/TF-IDF ranking. LangGraph, local Qdrant and neural reranking are target architecture, not certified components. The outbox is persisted, but a vector consumer is not implemented. Episode rebuild is intentionally simple and inefficient for large histories. The graph is represented by evidence and context references, not a full graph query engine.

## Claim pipeline (`POST /v1/claim`, `w2_to_w3.claim.v1`)
`src/prism_memory/pipeline.py` joins the authenticated ledger to the rule-based situation appraiser and action predictor. For a request `{user_id, snapshot, event?, user_state?, device_capabilities?, data_origin?, action_horizon_ms?, handoff_id?}` it reads only approved + active beliefs (and their evidence) inside the token's scopes/sensitivities, maps action-tendency beliefs (`call_action_<relationship>` or explicit `context_scope.relationship`; `memory_type` behavioural/routine; positive polarity; value in `reply_now`/`wait`/`decline`/`propose_time`) whose `context_scope` fully matches the snapshot, runs `appraise()` then `predict()`, logs a minimal `CLAIM` audit row, and returns the Team 2 -> 3 lean schema document (`contracts/claim_v1.schema.json`, `contract_version` `1.3.0-lean`): identifiers, `snapshot_ref`, `event`, `sender`, object-shaped `claim` and `confidence`, `user_state`, `prediction_status`/`action_horizon_ms`/`predicted_user_actions`/`prediction_confidence`, `device_capabilities`, non-authoritative `advisory`, plus optional `evidence`, `memory` (belief and episode refs) and `retrieved_memories` (`behavior_pattern` records with provenance). Internal action labels are mapped onto the schema `ActionEnum` by event type. Extra top-level fields keep the project invariant `authorization: not_determined_by_memory` and add `flags`, `appraisal_outcome` and `latency_ms`. Caller-supplied memories and unknown fields are rejected; prompt/notification content is not analyzed, so `sensitivity_flags.assessment_status` is `not_checked`. The standalone `serve/app.py` `/v1/appraise-predict` endpoint remains a synthetic in-memory demo, and the claim response is not yet integrated with a Worklet 3 Stakes Gate.
