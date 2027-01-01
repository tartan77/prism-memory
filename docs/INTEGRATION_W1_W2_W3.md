# Worklet 1 + 2 + 3, end to end

## Run it
- Windows: double-click `RUN_INTEGRATION.bat`.
- Anywhere: `pip install -r requirements-integration.txt`, then `PYTHONPATH=src python -m prism_memory.integration.run_demo`
- Tests: `python -m pytest tests/test_integration.py`
- Dashboard (replay + JSON export): `PYTHONPATH=src python -m uvicorn prism_memory.integration.api:app --port 8030`, open `http://127.0.0.1:8030/`.
- With a running Worklet 1 hub: `PYTHONPATH=src python -m prism_memory.integration.live --hub-db <hub sqlite file> --user <name> --consent`
- Real Worklet 3 endpoint (optional): set `PRISM_W3_URL` (and `PRISM_W3_TOKEN` if needed). The adapter posts Worklet 2's claim, prediction and options, validates the reply, and falls back to the stand-in on timeout or invalid output.

## What is real and what is not
| Part | State |
|---|---|
| Worklet 1 hub (ingest, storage, 30 s windows, new optional signals) | Real code, copied into `worklet1/` |
| Phone events in the demo | Made up, same shape as the Android app sends |
| Connector W1 -> W2 (`integration/w1_bridge.py`) | New; carries call detail fields and validates them against handoff v1.4 |
| Worklet 2 | Real code; short-term call memory now keeps duration, answered time, earlier-call counts and callback speed |
| Worklet 3 (`integration/w3_adapter.py`) | HTTP adapter with strict validation + fallback; stand-in (`w3_standin.py`) when no URL is configured. Real Stakes Gate code has not been shared |
| Android app on a real phone | Not built or tested here; Kotlin changes are unverified |

The connector reads the hub's windows. It does not use the hub's language-model summary.

## The three demos
- `RUN_DEMO.bat`: the four-user screen for the memory block rules (Day 0 options, held unusual actions, "Has something changed?").
- `RUN_INTEGRATION.bat`: the three worklets joined, in the terminal. It now also shows a strong habit changing and the app asking "Has something changed?" (yes answer shown).
- Integration dashboard (`/` via the API module): W1 signals -> W1 interpretation -> handoff -> W2 claim/prediction -> W3 action/offer, with missing/stale indicators and JSON export. Replay mode is synthetic; live mode reads an existing hub database.

## Joined ask flow
`integration/ask.py` implements the prompt in the joined flow (persisted in `w2_asks`):
- prompt only after the same unusual action repeats (threshold from `policy.ASK_AFTER_REPEATS`) within 14 days;
- a recent prompt is not repeated while unanswered or already answered;
- **yes**: promote held occurrences and store the new behaviour as an explicit high-priority `value_preference`;
- **no**: keep the old habit and exclude the repeats in the ask window from the habit;
- **no answer**: continue the normal hold/repeat rules and do not ask again soon.

`live.once()` appends `ASK ...` lines for pending prompts; `live.reply_to_ask(...)` records the answer. `run_demo` shows the yes path.

## Call detail carried into Worklet 2
`CallEvent` (optional, backward-compatible fields): `started_at_unix_ms`, `answered_at_unix_ms`, `ended_at_unix_ms`, `duration_ms`, `earlier_calls_24h`, `earlier_missed_24h`, `calls_back_ref`, `time_to_response_ms`, `detection_source`.

- `earlier_calls_24h` / `earlier_missed_24h` raise appraisal urgency when someone keeps trying.
- `called_back_ref` on an outgoing call becomes an outcome for the earlier incoming call, with callback speed (`called_back_fast` / `called_back_slow`).
- Answered duration records `answered_short` / `answered_long` outcome labels. These are observed detail/hints only; the four predicted action labels stay fixed.
- `OutcomeObservation` gained matching optional fields.

## What Worklet 1 now sends (optional)
| signal_name | value |
|---|---|
| `dnd_state` | `true` / `false`, on change and when collection starts |
| `ringer_mode` | `"normal"` / `"vibrate"` / `"silent"`, same |
| `call_history` | once: `{"entries": [{"caller_ref", "direction": "incoming"/"outgoing", "status": "answered"/"missed"/"declined", "started_at_unix_ms", "caller_is_contact"}]}` |

The hub validates and derives features for all three. Everything works without them.

Android changes made (not built/tested here):
- `CallIngest` accepts an `onUrgent` callback; the app wires it to `UploadScheduler.enqueueImmediate`, so ringing is uploaded at once instead of waiting for the 30 s tick/batch.
- Caller names are whitespace-normalised before hashing.
- `PhoneCollectors` emits `dnd_state` and `ringer_mode` on start and on change broadcasts; `DisclosureCatalog` VERSION is 4 and lists both signals.
- Still not implemented on Android: opt-in export of the full `call_history` signal, and reading the raw call log for it with caller refs.

## Needed from Worklet 1
1. Confirm the ringing upload fires on the target phone (the callback is wired but the app was not run here).
2. Optional signals above; `call_history` export still needs an Android implementation.
3. Activity from motion is only walking or still. "Meeting" or "commuting" comes only from the user's check-in.

## Needed from Worklet 3
Their code, or their input and output format. Today the adapter posts `{claim, prediction, options, authorization}` and accepts
`{action_id, event_id, level, offer, why}`, where `R0` lets it ring and `R1` offers one tap. The adapter never authorizes an action:
every decision keeps `authorization: not_determined_by_memory`. Set `PRISM_W3_URL` to use it; otherwise the stand-in runs.

## Caller ID
A placeholder: Worklet 1's `caller_ref` (keyed hash of the saved name or shown number), now whitespace/case-normalised. `integration/caller_id.py` also accepts a stable key (`contact_ref`, `person_ref`, `caller_key`, `stable_contact_key`) or an explicit alias map for renames/re-imports. Known weakness remains: two saved contacts with the same name collide, and renaming a contact starts a new history unless aliased. Stored memory would need re-mapping after a key change.

## Known weak points
- One past call can give a confident guess (about 80%). Treat early numbers as rough; the predictor was checked on synthetic users only.
- Signals go stale: motion 5 min, screen 10 min, check-in 2 h, Do Not Disturb and ringer 12 h.
- Heart rate is received but not turned into stress. Stress comes from the check-in only.
- Android Kotlin changes (ringing upload, DND/ringer, catalog version) were not compiled or instrumented in this environment.
- Full call-history export on Android is not implemented yet; history can be sent by tests/tools using the documented shape.
