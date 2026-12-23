# Integration contracts
Worklet 1: actual `prism.handoff.v1.PerceptionHandoff` has not been wired into this repo. `contracts/provisional_handoff_v0.schema.json` and `.proto` are deliberately provisional. Map actual JSON names in `configs/worklet1_mapping.yaml` and `ingest/worklet1_adapter.py` after samples arrive. Protobuf currently wraps the provisional JSON in google.protobuf.Struct, not the official wire format. Consent and explicit identity policy require confirmation with Worklet 1. A newer shared `prism_handoff` schema/proto (v1.4, canonical social evidence) is present in the team's shared `sampri/new` material, but schema integration remains deferred per supervisor guidance.

Downstream: read `contracts/openapi.json` and `contracts/example_client.py`. Use `POST /v1/context/query` with authenticated bearer token, user ID, query, current context and optional as_of. Writes require `Idempotency-Key`; responses carry `X-Correlation-ID`. Scope/sensitivity are enforced before retrieval. The response has the invariant `authorization: not_determined_by_memory`. Policy content is quoted, never interpreted as permission. The real Stakes Gate must make all action decisions independently.

## Ledger -> appraise -> predict: `w2_to_w3.claim.v1`
`POST /v1/claim` joins the SQLite ledger to the gated situation appraiser and action predictor (`src/prism_memory/pipeline.py`). The response follows the team's supplied Team 2 -> 3 lean claim schema (title "PRISM Claim V1 (lean, standalone)", `contract_version` `1.3.0-lean`), copied verbatim to `contracts/claim_v1.schema.json`. The schema allows extra top-level fields; this service adds `authorization`, `flags`, `appraisal_outcome` and `latency_ms`.

Request body (authenticated bearer token; token user must match `user_id`; `Idempotency-Key` is not required because the call is read-only apart from one audit row):

```json
{
  "user_id": "aarav",
  "snapshot": {
    "activity": "meeting",
    "relationship": "colleague",
    "counterpart": "Priya",
    "urgency": "low",
    "part_of_day": "morning"
  },
  "event": {
    "event_id": "evt-1",
    "event_type": "incoming_call",
    "channel": "phone_call",
    "received_timestamp": "2026-12-01T09:00:00Z"
  },
  "data_origin": "synthetic"
}
```

`snapshot` requires `activity` and `relationship`; optional `counterpart`, `urgency` (`low` default, `medium`, `high`, `unknown`), `part_of_day`, and `place`/`weekday`, which let context-scoped beliefs match their full `context_scope` (unknown scope attributes never match). Optional blocks: `event` (`event_id` generated if absent; `event_type` defaults to `manual_query`; `channel`, `received_timestamp`, `expires_at`, `repeat_count`, `repeat_window_seconds`, `source_app`, `notification_category`, `notification_priority`), `user_state` (`availability`, `screen_state`, `ringer_mode` default `unknown`; optional `interruptibility`, `location_category`, `foreground_app`), and `device_capabilities` (`watch_haptic`/`smartthings` null by default, `call_screening_role` `unknown`). Also optional: `data_origin` (`synthetic` default, `real`, `mixed`), `action_horizon_ms` (default 20000), and `handoff_id` (snapshot reference; generated `snap_*` if absent). `user_state` and `device_capabilities` are echoed into the claim but are not inputs to the deterministic appraiser today. Unknown fields, including caller-supplied `memories`, are rejected with 422.

The pipeline reads only **approved + active** beliefs (and their evidence) inside the principal's scopes/sensitivities. It maps action-tendency beliefs (`memory_type` in `behavioural`/`routine`, positive `asserted_polarity`, value in `reply_now`/`wait`/`decline`/`propose_time`, predicate `call_action_<relationship>` or an explicit `context_scope.relationship`) into the appraiser's memory shape, runs `appraise()` then `predict()`, and maps the internal actions onto the schema's `ActionEnum` by event type: call-like/generic events use `answer_call`/`defer_call`/`decline_call`/`propose_time`, `incoming_message` uses `reply_message`/`defer_message`/`ignore_message`/`propose_time`, and notification events use `open_notification`/`defer_notification`/`dismiss_notification`/`propose_time`. The response includes:
- Required contract blocks: identifiers, `snapshot_ref`, `event`, `sender` (relationship normalized to the schema enum; resolution/verification `unknown`), `claim` (grounded text, `request_type` `call_attempt` for call events else `unknown`, `urgency`, and `sensitivity_flags` with `assessment_status: not_checked` because notification content is not analyzed), `user_state`, `confidence` (`claim` is the uncalibrated deterministic appraisal confidence), `prediction_status: predicted`, `action_horizon_ms`, `predicted_user_actions`, `prediction_confidence` (top-action probability, uncalibrated), `device_capabilities`, and `advisory` (`suggested_action` = top action, `authoritative: false`).
- Optional contract blocks that are computed: `appraisal_id`, `retrieval_id`, `evidence` (cited ledger evidence rows, `field_path` `ledger.evidence.<predicate>.value`, quality as `confidence`, timestamps as UTC), `memory` (cited belief IDs plus episode references with mapped `user_action`), and `retrieved_memories` (`record_type: behavior_pattern`, ranked by approved belief confidence, with nested provenance fields `predicate`, `value`, `statement`, `confidence`, `scope`, `sensitivity`, `context_scope`, `evidence_ids`, `episode_ids`). `claim_support`, `signal_availability` and independent `predictions` are not computed and are omitted.
- Extra diagnostic fields: `authorization: not_determined_by_memory` (project invariant), `flags` (`missing`/`conflict`), `appraisal_outcome` (`available`/`unavailable`/`uncertain`), and `latency_ms`.

The rule predictor always emits a ranked distribution, so `prediction_status` is `predicted` with four actions; with no applicable memory the rule puts `propose_time` first. `confidence.claim` and `prediction_confidence.value` are explicitly uncalibrated, and every response remains advisory only. Correlation IDs are restricted to `[A-Za-z0-9_.-]{1,128}` so the header and body satisfy the contract `Id` pattern. One `CLAIM` audit row records the claim/prediction IDs, outcome, flags, cited memory IDs and top action (never statement text). The response shape is covered by `tests/test_claim_pipeline.py` (schema validation, scope/sensitivity, pending/rejected exclusion, conflict, context scope, seeded 4-persona ledger, audit row, read-only projection, and OpenAPI export).

The older standalone `serve/app.py` endpoint `POST /v1/appraise-predict` is a synthetic in-memory demo and is not ledger-backed; `prism serve` exposes the authenticated service with `POST /v1/claim`. The claim contract is the supplied Team 2 -> 3 lean schema; no Worklet 3 Stakes Gate is integrated, and the official Worklet 1 handoff is still not wired into ingestion.

Example provisional JSON: `{"event_id":"e1","user_id":"demo-persona","recording_id":"r1","recording_start":"2026-12-01T09:00:00Z","media_start_s":0,"duration_s":30,"activity":"meeting","place":"office","quality":0.67,"consent":true,"claims":[{"predicate":"decline_meeting_calls","value":"yes","source_class":"user_action","polarity":1,"quality":0.67}]}`. Claims are the provisional mapped input; real deterministic extraction from Worklet 1 signals still needs the official contract. No raw media, biometric embeddings or face recognition are required.
