# Phone data collected for interpretation

This list reflects the Android phone collectors and the current interpreter wiring in `src/perception_engine/interpreters/android/`. It separates data the phone records from data a specialist interpreter currently reads.

## Phone signals sent into the sensor pipeline

| Signal | Data recorded by Android | Interpreter use today |
|---|---|---|
| `accelerometer` | X, Y, Z acceleration in m/s², sampled at about 20 Hz | Movement interpreter counts samples and reports movement data available. |
| `gyroscope` | X, Y, Z angular velocity in rad/s, sampled at about 20 Hz | Declared as a movement signal, but the current movement logic does not read its values. |
| `device_orientation` | Phone rotation quaternion `[x, y, z, w]`, sampled at about 10 Hz | Declared as a movement signal, but the current movement logic does not read its values. |
| `activity_recognition` | Activity label, confidence, source, and step count for the window, derived from Android step detector and significant-motion sensors | Movement interpreter reads the activity event. It does not currently extract `step_count_window` from that event. |
| `screen_state` | Whether the display is on or off | Device-usage interpreter reads the latest state. Sleep/rest interpreter also reads it as one clue; screen-off alone does not confirm sleep. |
| `screen_interaction` | Screen-unlock event and count | Device-usage interpreter counts unlock events. |
| `foreground_app_usage` | App category, pseudonymous package HMAC, foreground duration, foreground milliseconds, and launch count | Device-usage interpreter counts usage records. Raw package names are not stored in the event. |
| `app_switches` | Previous and next app categories, pseudonymous package HMACs, and switch count | Device-usage interpreter counts switches. |
| `network_connectivity` | Connection state such as Wi-Fi, cellular, Ethernet, connected, or disconnected | Mobility interpreter can include the latest state as evidence. By itself it does not produce a mobility classification. |
| `battery_level` | Battery percentage | Collected, but not read by a current specialist interpreter. |
| `charging_state` | Whether the phone is charging or full | Collected, but not read by a current specialist interpreter. |
| `self_report` | Structured check-in: mood, energy, stress ratings (1–5), activity tag, and social context | Stored and sent in the sensor pipeline, but not currently mapped to a specialist interpreter. |

Sensor availability, event timestamps, quality, permission state, and source-device reference accompany the signal records as metadata.

## Interpreter inputs not currently collected as phone signals

The interpreter code also accepts these signal types, but the Android phone collectors do not currently emit them:

- **Communication:** `call_event`, `call_state`, `notification_event`, `communication_app_event`.
- **Physiology:** `heart_rate`, `hrv`, `ecg`, `eda`, skin/body temperature, oxygen saturation, EMG, respiration rate, and BVP. `heart_rate` may arrive from the wearable integration, not the phone collectors.
- **Sleep/rest:** explicit sleep records/states/summaries and wearable sleep; heart rate and step count are also accepted inputs.
- **Mobility:** location/location context and significant-motion events. The phone emits `activity_recognition`, not the interpreter's `significant_motion` signal.
- **Environment:** occupancy, light, noise, humidity, and ambient temperature.

## How the data reaches semantic reasoning

`SensorPipeline` validates and aggregates phone events into windows, then calls `AndroidActivityInterpreter`. That entry point invokes the specialist interpreters above when their declared signals are available. `AndroidSemanticReasoner` receives those specialist outputs, not the raw phone sensor stream. Signals with no matching specialist may be present in the pipeline payload without becoming semantic observations.
