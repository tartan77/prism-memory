# PRISM: JSON Output

For every 30-second window, the hub produces one JSON result. It says what the user appears to be doing, how sure the system is, what evidence supports it, and what data was missing.

**In one line:** sensor events in → one explained, checked JSON result out.

The example below was produced by running the real hub code on **sample input**: a user walking with the screen on, using a social app. It is not a recording of a real person. The full output is in [example_output.json](example_output.json).

## 1. From signal to JSON

| Step | Example |
|---|---|
| 1. Phone sends events | `activity_recognition`: walking, 0.85, 38 steps; `screen_state`: on; `foreground_app_usage`: social, 22 s |
| 2. Interpreters state the facts | movement: `walking` (0.85); device usage: `screen_active` (0.7) |
| 3. Facts are put into words | "Walking, screen on, using social apps." |
| 4. Fixed rules add a suggestion | "You are walking with the screen on. Look up while you walk." |
| 5. The phone receives the JSON | Shown on the app's live card |

## 2. The JSON (shortened)

This is what the phone gets from `/api/v1/sessions/{session_id}/latest`. The live stream sends the same format.

```json
{
  "window_start": "2026-12-30T10:00:30Z",
  "window_end": "2026-12-30T10:01:00Z",
  "reasoning_status": "not_completed",
  "summary": "Walking, screen on, using social apps.",
  "factors": {
    "movement":      { "state": "walking",       "status": "observed",    "confidence": 0.85 },
    "device_usage":  { "state": "screen_active", "status": "observed",    "confidence": 0.7 },
    "communication": { "state": "unknown",       "status": "unavailable", "confidence": null }
  },
  "suggestions": [
    {
      "kind": "look_up",
      "text": "You are walking with the screen on. Look up while you walk.",
      "confidence": 0.7
    }
  ],
  "semantic": {
    "schema_version": "1.0",
    "source": "android_perception",
    "activity_understanding": {
      "primary_activity": "Walking, screen on, using social apps.",
      "secondary_activities": ["screen on", "using social apps"],
      "activity_category": "walking",
      "confidence": 0.85,
      "reasoning": "Stated by the rule-based interpreters."
    },
    "emotional_understanding": {
      "possible_emotion": null,
      "confidence": 0,
      "intensity": "unknown",
      "reasoning": "Emotion is not inferred from the available sensor signals."
    },
    "evidence": [
      {
        "signal": "activity_recognition",
        "observation": "{'latest': 'walking', 'steps': 38}",
        "source_module": "movement_interpreter"
      }
    ],
    "uncertainty": {
      "level": "moderate",
      "missing_signals": [
        {
          "signal": "heart_rate",
          "source_module": "physiology",
          "status": "missing",
          "reason": "No valid event for this signal arrived in the window."
        }
      ]
    },
    "overall_confidence": 0.85
  }
}
```

## 3. What each part means

**Top level: a compact view for the phone**

| Field | Meaning |
|---|---|
| `summary` | One sentence for the user |
| `reasoning_status` | Whether the language model's answer was used (see section 4) |
| `factors` | Result of each of the 7 interpreters |
| `suggestions` | Advice from fixed rules, not from the language model |

**`semantic`: the full result for other PRISM components**

| Field | Meaning |
|---|---|
| `time_window` | Start, end and length |
| `activity_understanding` | Main activity, other activities, category, confidence |
| `emotional_understanding` | Always empty for now: PRISM does not guess emotions from sensors |
| `behavioural_understanding` | Behaviour patterns; empty in light mode |
| `contextual_interpretation` | Context, possible trigger, other explanations |
| `baseline_comparison` | Comparison with earlier behaviour; not available in this example |
| `evidence` | Which signal and interpreter each fact came from |
| `uncertainty` | What was missing, and why |
| `memory_candidates` | Patterns that may be worth remembering; empty here |
| `overall_confidence` | 0 to 1 |

## 4. Why it can be trusted

- **Every claim has evidence.** `evidence` points back to the signal behind it.
- **Missing means unknown.** No heart-rate data is reported as missing, not as "normal".
- **The language model cannot change the facts.** In light mode it only words them, and a check compares its sentence with the facts.
- **The format is fixed.** This example passes validation against `schemas/prism_semantic_interpretation.schema.json`.

**The example shows this check working.** The small model often wrote:

> "The user is walking while using social apps on the screen."

It sounds fine, but it drops a fact: the screen is on. The hub rejected it and used the rule-written sentence instead. That is why `reasoning_status` is `not_completed`. The window's result is still complete and correct.

## 5. Current limits

- Confidence values are set by hand or come from the phone's activity cue. They are not measured accuracy.
- The missing-signals list is long, because it includes sensors the phone does not have, such as ECG.
- The wording check compares words, so it can reject a sentence that is nearly right.
