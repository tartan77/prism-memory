# Python Module Guide: `perception_engine` and `prism_sensor`

This guide describes the Python code under `src/perception_engine/` and `src/prism_sensor/`, what each module does, and how data moves through them. Android application code is outside this guide.

## Runtime flow

```text
Android batch
  -> prism_sensor.server (pairing, auth, HTTP API)
  -> ingest (schema/privacy checks and event parsing)
  -> ingest_store (persist events and session progress)
  -> window_processor (close ready time windows)
  -> pipeline (event quality, features, specialist interpreters)
  -> semantic reasoner (observations, prompt, model, output validation)
  -> ingest_store (save window result)
  -> /latest, /results, /stream APIs
```

1. The hub starts from `prism_sensor.server`. It creates a TLS identity, store, processor, and FastAPI app. Unless `--no-mdns` is supplied, it also advertises the hub on the LAN.
2. A phone pairs through `/api/v1/pair` and receives a bearer token. It posts event batches to `/api/v1/sensor/batches` using that token.
3. The server bounds and decodes the request, checks the batch and privacy restrictions with `ingest`, persists accepted events, and notifies the window processor.
4. The processor waits for a window to close, loads that window's events (and any still-active carried events), then calls the sensor pipeline.
5. The sensor pipeline validates each event, makes window features and signal entries, and invokes the Android interpreter aggregator. The interpreter aggregator runs specialists for signals that are available and labels absent signals as missing.
6. The semantic reasoner converts interpreter outputs to safe observations, adds temporal context, asks the configured Ollama model for JSON, then validates the answer. If reasoning is skipped or rejected, it creates a schema-shaped fallback with uncertainty and missing-signal details.
7. The processor stores the sensor payload and semantic result. API routes return compact latest results, paged results, completeness data, or a live event stream.

## Design ideology and interpretation rules

The system is built around conservative, evidence-linked interpretation. The goal is to describe what the incoming signals support while keeping uncertainty visible. It is not designed to diagnose a person or claim their private intent.

- **Observed signal before interpretation:** Raw event validation and deterministic specialist rules produce the basic facts. Semantic reasoning combines those facts; it should not override them with a more dramatic story.
- **Missing means unknown:** A signal that did not arrive is listed as missing/unavailable. It is not treated as proof that the corresponding activity did not happen. A specialist with no usable signal returns `state="unknown"` and `status="unavailable"`.
- **Evidence must be traceable:** An output evidence item names a signal and source interpreter. The semantic validator rejects evidence for a signal that the named interpreter did not emit.
- **Privacy by minimization:** The ingest boundary rejects known raw sensitive fields (for example message bodies, notification text, raw package names, phone numbers, and SSIDs). The observation builder filters sensitive key names and truncates nested strings/lists. The prompt also bars reproduction of private identifiers and content.
- **No unsupported mental or clinical claims:** The current output validator requires emotion to stay null, its alternatives empty, confidence zero, and intensity `unknown`. Physiology is reported as measurements, without clinical interpretation or stress inference. Sleep is not confirmed from inactivity alone; movement does not determine a travel mode.
- **Separate evidence from possible context:** The schema has contextual fields, but context and triggers must remain qualified and alternative explanations should be retained. Sensor patterns do not establish a user's task, productivity, distraction, or intention.
- **Rules own facts in light mode:** Light reasoning derives a fixed set of facts and confidence values from specialist outputs. The small model may only phrase those facts; a word-based fidelity check rejects sentences that add, remove, or alter fact-bearing words, and the code falls back to a rule-written sentence.
- **Confidence is not calibrated probability:** The code uses hand-set confidence constants and upstream activity confidence. They are heuristic ranking/strength indicators, not statistical probabilities measured against labeled ground truth.

## Formulas and thresholds in the implementation

### Window assignment and event quality

For window duration `W` seconds, an event at Unix time `t` is assigned to the UTC-aligned window:

```text
window_start = floor(t / W) * W
window_end   = window_start + W
```

The default is `W = 30` seconds. Events are ordered by `(event_timestamp, event_id)` before grouping. Carried events (for example a call that began earlier and has not ended) are passed to interpreters, but are excluded from the current window's normal `signals` and derived features.

Quality validation is rule-based:

- Any denied/restricted permission maps to `permission_denied`; a pre-marked non-valid quality status is preserved.
- An event timestamp more than 5 minutes after its receive timestamp is invalid.
- Accelerometer and gyroscope values must be finite 3-vectors; orientation must be a finite 3- or 4-vector. Units must match the signal's allowed units.
- Numeric values must be finite and use the expected unit. Heart rate outside `[20, 250]` is marked low quality; battery outside `[0, 100]` is invalid; negative steps are invalid.
- Foreground usage duration and event counts must be nonnegative; calls need a call reference and status; self-reports must be nonempty objects.

These are data-quality checks, not medical plausibility ranges or learned anomaly detection.

### Derived features

For valid samples `x_1 ... x_n` of each vector axis, the pipeline computes:

```text
axis_mean = (sum x_i) / n
axis_std  = sqrt(sum((x_i - axis_mean)^2) / n)   # population standard deviation
magnitude_i = sqrt(x_i^2 + y_i^2 + z_i^2)
magnitude_mean = (sum magnitude_i) / n
```

For other supported numeric signals it records `mean`, `min`, and `max`. This includes numeric physiology/telemetry fields supported by the pipeline; it does not imply a health conclusion. Foreground usage is accumulated as:

```text
duration_seconds = sum(duration_s) + sum(foreground_ms / 1000)
```

Screen interactions, app switches, and notification metadata are counts. A numeric event contributes its value; a dictionary contributes its first recognized count field (`count`, `unlock_count`, or `switch_count`), falling back to one event when the dictionary has no count field.

Call features deduplicate valid call status events by `call_ref`, then count unique calls and missed calls. If durations exist, `call_duration_s = sum(duration_ms) / 1000`. Features retain sample counts, invalid/missing sample counts, source, quality, and source event IDs.

### Completeness metrics

For an active IMU signal and window, expected samples are:

```text
expected_n = max(1, sampling_rate_hz * window_seconds)
signal_coverage = min(1, valid_sample_count / expected_n)
window_coverage = average(coverage of active accelerometer/gyroscope streams)
```

The default rate is `20 Hz` when an event does not provide one, so a 30-second stream expects 600 samples. Explicitly unavailable, denied, or restricted IMU signals are excluded. A window counts as meeting the target when `window_coverage >= 0.80`.

Across active windows:

```text
continuous_stream_coverage = average(window_coverage)
transport_integrity = received_event_count / (received_event_count + logged_drop_count)
availability_accounting_pct = accounted_expected_signal_count / expected_signal_count
```

`meets_80pct_target` requires at least one window, mean stream coverage of at least 0.80, and availability accounting for every expected Tier 1 signal. Transport integrity is reported separately and is not included in that boolean expression. If there are no active coverage windows, stream coverage is `1.0` when there is any processed window, otherwise `0.0`.

### Specialist decision rules and confidence values

These are the current implemented rules, not general claims about what a sensor can prove.

| Interpreter | Current state rules and formulas |
|---|---|
| Movement | Chooses the highest-confidence non-stationary activity label when one exists; otherwise chooses the highest-confidence activity label. That label gets its supplied confidence or `0.65` if absent. If no chosen label, positive latest steps or any step-detector event yields `walking_or_step_motion` at `0.65`; otherwise significant motion yields `movement_detected` at `0.45`; accelerometer-only data yields `movement_data_available` with no confidence; activity summary alone yields `step_summary_available` with no confidence. |
| Device usage | Latest screen values `on/interactive/unlocked/true` => `screen_active`; `off/non_interactive/locked/false` => `screen_inactive`; otherwise evidence => `device_interaction_detected`; no evidence => `unknown`. Confidence is `0.7` when any screen value exists, else `0.45` when other evidence exists, else null. Per-category app seconds are summed; the LightReasoner can mention only the highest non-`other` category with at least 5 seconds. |
| Communication | Call status events are merged by `call_ref`; an already recorded end timestamp is retained when a later duplicate lacks it. Live states take precedence in order `in_call`, incoming ringing, outgoing dialing; otherwise latest merged call status wins. Confidence uses `status_confidence` or `0.65`. Call-state-only evidence => `0.65`; communication app/personal notification evidence => `0.4`; generic notification evidence => `0.4`; no evidence => null. |
| Physiology | For each available numeric signal, reports latest, sample count, min, and max. It does not calculate stress, emotion, or clinical status; confidence is null. |
| Sleep/rest | Explicit positive-duration sleep summary or a latest sleep label in `{asleep, sleeping, sleep}` => `sleep_recorded`, confidence `0.8`. Otherwise `rest_candidate` at `0.35` only if screen is off/locked/noninteractive/false and there is step/activity data with no nonzero steps and all provided activity dictionaries say stationary. Else state is unknown and confidence null. |
| Mobility | Evidence is whether location/location-context exists, latest network state, and count of significant-motion events. Location evidence => `location_context_available`; otherwise motion => `mobility_event_detected`; else unknown. Confidence is null; raw coordinates and travel mode are not emitted/classified. |
| Environment | Reports latest, sample count, min, and max for each present numeric environment signal; reports latest occupancy signal. Occupancy present => `occupancy_signal_available`; else numeric measurements => `environmental_measurements_available`; else unknown. Confidence is null and light/noise do not imply a person is present. |

The constants above are deliberately explicit and easy to inspect. Except where a phone-provided confidence is reused, they have not been learned or calibrated against a labeled dataset.

### Missing-signal calculation

Each specialist declares a `SIGNALS` set. Let `A` be the set of signals with at least one event whose availability is `available` and whose quality is not one of `invalid`, `stale`, `permission_denied`, `missing`, or `not_supported`. For module `m`, the output is:

```text
missing(m) = sorted(SIGNALS(m) - A)
```

The interpreter aggregator runs a module only when `SIGNALS(m) ∩ A` is nonempty. Therefore a signal can be listed missing for a module while that module still runs from another signal it supports. `unavailable_signals` in the normalized sensor payload is a different list: it records named signals that did arrive but whose event quality was non-valid.

### Light semantic mode

The light path extracts facts in a fixed priority order: communication, sleep/rest, movement, screen state, then app category. It skips unavailable/unknown states and generic movement states (`movement_data_available`, `step_summary_available`). Each fact carries the corresponding interpreter confidence clamped to `[0, 1]`:

```text
fact_confidence = min(1, max(0, float(interpreter_confidence or 0)))
```

The first fact becomes `primary_activity`; following facts become `secondary_activities`. The same first fact confidence is used for activity confidence and overall confidence. No facts means the fallback semantic result. The LLM is called only when there is more than one fact; a remembered identical fact tuple reuses its prior sentence. A candidate sentence is accepted when its normalized fact-bearing word set and screen-on/off assertion match the rule sentence. Otherwise deterministic rule text is returned. This is a word-set check, not a full semantic entailment test, so it cannot reliably detect every relationship swap between facts.

### Full semantic mode and response validation

The full reasoner sends current safe observations and recent windows to the model. The prompt says not to infer feelings, diagnoses, tasks, productivity, transport mode, or sleep from weak signals. The validator then enforces the output shape and checks:

- exact top-level and nested key sets and correct primitive types;
- confidence numbers are finite and in `[0, 1]` (booleans are rejected as numbers);
- start/end are timezone-aware ISO-8601 values in increasing order; duration is replaced with the actual interval length;
- emotion fields are fixed to unknown/null/empty/zero until explicit emotional self-report exists;
- baseline cannot be marked available without history, and deviations must reference evidence;
- every evidence signal must exist in the referenced interpreter's emitted evidence;
- missing signal entries must carry `status="missing"` and identify module, reason, and signal;
- memory candidates require historical windows and `requires_confirmation=true`.

Validation failures, unavailable LLMs, and reasoning exceptions produce a conservative semantic fallback rather than dropping the processed window.

### Rule-based suggestions

Suggestion constants are encoded in `suggestions.py`:

- Missed-call prompts consider calls from the previous 2 hours, grouped by caller. Three or more unanswered missed calls yields a repeated-call prompt (`0.6` for saved contact, `0.3` otherwise); a saved contact with a missed call yields a callback prompt using the call's status confidence or `0.5`.
- The walking prompt requires both of the last two windows to say state exactly `walking` and `screen_active`. Its confidence is `min(movement_confidence, device_confidence)` for those windows.
- The break prompt sums social, entertainment, and games app seconds across the last 20 minutes and fires at 15 minutes or more, if the current window has some leisure time. Its confidence is fixed at `0.5`.
- Suggestions are skipped if the window is more than the configured maximum LLM lag behind current time; suggestions themselves are deterministic and do not call the LLM.

## `src/prism_sensor/`

| Module/file | Responsibility and how it works |
|---|---|
| `__init__.py` | Re-exports common event models, ingest helpers, and `SensorPipeline` for package users. |
| `availability.py` | Defines signal availability states and an `AvailabilityManager` for tracking availability information. This is a support API for representing whether a signal is available, denied, unsupported, or unknown. |
| `buffer.py` | Implements a bounded in-memory `EventBuffer`. The pipeline can append events and drain them for processing; capacity limits prevent unbounded growth. |
| `models.py` | Defines shared enums and dataclasses for `SensorEvent`, derived `Feature`, source, quality, and permission states. It also parses timestamps and serializes event data. |
| `ingest.py` | Loads the Android ingest JSON schema, splits batches into event records, validates event and batch fields, rejects raw sensitive fields when configured, and calculates signal completeness metrics. |
| `android_ingest.schema.json` | JSON Schema contract for incoming Android batch data. `ingest.py` uses it at the HTTP trust boundary. |
| `pipeline.py` | Validates event quality and units, groups events into fixed time windows, builds aggregate features and signal records, accounts for dropped events, and calls `AndroidActivityInterpreter`. Its result contains window-level sensor data and specialist interpretations. |
| `payload.py` | Validates the normalized sensor payload against `sensor_payload.schema.json` and serializes it as JSON. |
| `sensor_payload.schema.json` | Contract for the normalized sensor window payload produced by the pipeline. |
| `semantic_interpretation.py` | Normalizes semantic responses and exposes both the full schema-shaped semantic payload and legacy summary fields used by API clients. |
| `window_processor.py` | Coordinates window lifecycle: finds closed or idle windows, loads events, runs `SensorPipeline`, calculates suggestions, invokes the semantic reasoner, records status, and saves the result. It runs processing away from the async server loop and emits updates to stream listeners. |
| `ingest_store.py` | SQLite persistence for batches, events, device bearer-token hashes, session progress, carried events, calls, and processed window results. It supports duplicate handling and querying historical windows. |
| `server.py` | FastAPI application and executable hub entry point. Provides health, pairing, batch ingestion, windows, completeness, latest-result, results, and server-sent event stream routes. Applies bearer auth and bounded gzip request decoding. |
| `discovery.py` | Chooses LAN addresses and registers a DNS-SD/mDNS service (`_prism-hub._tcp.local.`) with hub ID, TLS fingerprint, auth type, and version TXT properties. |
| `tls.py` | Creates or reuses a local TLS certificate and private key, manages certificate renewal, and computes the SPKI SHA-256 pin used by the phone for pinned HTTPS. |
| `suggestions.py` | Produces deterministic, rule-based user suggestions from calls and recent windows. Suggestions are not generated by the language model. |
| `cli.py` | Command-line utility for reading an event batch, validating it, processing it through `SensorPipeline`, and printing serialized payload/completeness output. |
| `payload.py` | Also contains the JSON dump helper used by the CLI; validation is performed before output. |

## `src/perception_engine/interpreters/android/`

### Shared entry point and helpers

| Module/file | Responsibility and how it works |
|---|---|
| `__init__.py` | Exports the Android activity aggregator and the seven specialist interpreter classes. |
| `activity_interpreter.py` | `AndroidActivityInterpreter` groups events, computes which signals have valid and available input, runs each applicable specialist, and returns observations plus a `missing_signals` list. A specialist with no usable input is represented as unavailable rather than as a negative finding. `validate_signal_presence` creates one missing entry for each expected signal absent from the current window. |
| `common.py` | Shared functions for grouping events by signal, extracting values and numbers/counts, checking event quality, and building standard observation dictionaries. |

### Specialist interpreters

| Module/file | Responsibility and typical input |
|---|---|
| `movement_interpreter.py` | Interprets movement and stillness from activity-recognition labels and movement-related signals such as steps and IMU summaries. |
| `device_usage_interpreter.py` | Interprets screen interaction, foreground app usage categories/durations, and app switching. It works from category-level usage data rather than needing app content. |
| `communication_interpreter.py` | Summarizes communication and call events, merging multiple status updates for a call and deriving call-state observations without exposing message bodies. |
| `physiology_interpreter.py` | Reports available physiological measurements such as heart rate, HRV, skin temperature, EDA, oxygen saturation, and respiration rate. It explicitly avoids clinical or emotion/stress conclusions. |
| `sleep_rest_interpreter.py` | Uses explicit sleep records/summaries and supporting screen, activity, step, and heart-rate signals. Inactivity alone is only a low-confidence rest candidate, not confirmation of sleep. |
| `mobility_interpreter.py` | Reports whether location context, network connectivity, or significant motion events are present. It does not output raw coordinates or classify travel mode. |
| `environment_interpreter.py` | Summarizes supported occupancy, light, noise, humidity, and ambient-temperature measurements when supplied. It does not infer presence from light or noise alone. |

The specialists return structured observations with a factor, state, status, confidence where available, and evidence tied to input signals. They do not fill absent input with guessed values.

## `src/perception_engine/interpreters/android/semantic/`

| Module/file | Responsibility and how it works |
|---|---|
| `__init__.py` | Exposes `AndroidSemanticReasoner`, its config, and `LightReasoner`. |
| `android_semantic_reasoner.py` | Full semantic orchestration. Builds safe current observations, obtains temporal history, constructs model messages, calls the LLM client, validates output, tracks reasoning status, and builds a conservative fallback on insufficient data or failure. |
| `observation_builder.py` | Converts the specialist output map to a consistent observation list with source-module IDs. Filters private keys and bounds nested values; records unavailable modules and missing signals. It states that missing data is unknown rather than negative evidence. |
| `temporal_context.py` | Holds a bounded, time-limited history of prior observation windows and supplies that history to reasoning. |
| `prompt_builder.py` | Builds system/user messages from current observations and past context. Tells the model to use only available evidence and return the required semantic JSON. |
| `llm_client.py` | Calls the configured Ollama `/api/generate` endpoint with JSON mode and timeout/error handling. |
| `output_validator.py` | Validates required semantic fields, types, confidence ranges, timestamps, references to available evidence, and allowed uncertainty/missing-signal content. Invalid model output raises `OutputValidationError`. |
| `light_reasoner.py` | Optional lightweight reasoning path. Extracts a limited set of supported facts from interpreter outputs, asks a smaller model to phrase them as one sentence, checks that the sentence remains faithful to those facts, and falls back to rule-written wording if it does not. |

## Supporting files

- `src/perception_engine/data/synthetic_android_interpreter_outputs.json` is sample interpreter output used by the semantic test runner.
- `src/perception_engine/run_semantic_test.py` runs the semantic reasoning path against sample input for manual inspection.
- `schemas/prism_semantic_interpretation.schema.json` is the public semantic response contract used for the structured interpretation format.
- `tests/` contains Python tests for discovery and end-to-end pipeline integration.

## Configuration notes

- The hub's `--reasoning light` path (default) asks a smaller model to phrase a limited set of rule-derived facts; `--reasoning full` asks the configured larger model for the complete semantic structure. `--no-llm` disables model calls.
- The CLI defaults to `qwen2.5:1.5b` for light reasoning and `qwen3.5:9b` for full reasoning. The direct `ReasonerConfig` default is `qwen3.5:9b`; use `--llm-model` or pass a config to override these defaults.
- `--no-mdns` disables LAN advertisement while leaving manual pairing available.
