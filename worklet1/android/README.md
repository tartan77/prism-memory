# PRISM Android Sensor Collector

Sensor collector app (`org.prism.sensor`) for Android 15 and newer (`targetSdk = 36`, `compileSdk = 36`; `minSdk = 26`, so it also installs on older versions), using AGP `8.13.2`, Kotlin `2.2.10`, and JDK 17.

## Build & Verify

```sh
./gradlew :app:assembleDebug :app:testDebugUnitTest :app:lintDebug --no-daemon
```

To run Android instrumentation tests (`SqliteEventStore` + `AndroidKeyStore`) on an unlocked device over USB:

```sh
./gradlew :app:connectedDebugAndroidTest --no-daemon
```

## Implemented Architecture

- **Typed ForegroundService (`CollectionForegroundService`):** Runs continuously after the Activity leaves the foreground using `foregroundServiceType="specialUse"`, persistent notification controls (`Pause` / `Resume` / `Check-in` / `Stop`), `onTimeout()` flush, hardware FIFO batching (`maxReportLatencyUs`), and 30-second monotonic-to-UTC clock re-anchoring (`ClockAnchor`).
- **On-Device Privacy Gate (`OnDevicePrivacyFilter`):** Strips sensitive fields in RAM before disk persistence, pseudonymizes `package_name` via `ApplicationInfo.category` + `AndroidKeyStore` HMAC-SHA256 (`deviceRef` + package token), excludes raw text, and keeps `SelfReportActivity` structured with no free-text PII.
- **Consent & Master Switch (`ConsentActivity`, `ConsentStore`):** Nothing is collected or uploaded until the participant accepts the disclosure (`DisclosureCatalog`). Turning collection off in Settings stops all collection and uploads and deletes stored notification content.
- **Notifications (`NotificationCollectorService` + `NotificationIngest`):** With notification access granted, titles and text are stored only on the phone, encrypted with an `AndroidKeyStore` AES-GCM key and limited to the newest 500 (`SqliteRawContentStore`). Only a derived `notification_event` (label, system category, HMAC package token) enters the upload queue. This runs independently of recording sessions.
- **Calls (`CallTracker` + `CallIngest`):** Live call notifications from dialers and VoIP apps become `call_event` records (ringing, dialing, answered, missed, declined, with duration). The caller's name is kept only on the phone, encrypted and limited to the newest 500 calls (`CallHistoryStore`), and is shown on the home screen; the upload carries an HMAC (`caller_ref`), how often that caller rang in the last 24 hours, and which missed call an outgoing call returns. Missed and declined are inferred, so they carry a lower `status_confidence`, unless the participant switches on **Call history** (`READ_CALL_LOG`, `CallLogReader`), which confirms the outcome and adds `caller_is_contact`. Numbers are never read from the call log.
- **Interrupted calls:** If Android closes the app during a call, the call is continued if its notification is still showing when the listener reconnects. Otherwise it is completed from the phone's call history, on reconnect or when the call's notification disappears; that needs Call history switched on. The end time is then approximate if the end was not seen, because the history leaves out ringing time. Calls never seen, cut off in their first 2 seconds, or missing from the call history (most VoIP calls) are not recovered.
- **Bounded Priority Storage (`SqliteEventStore` + `DropTracker`):** SQLite WAL queue. Motion readings are stored in blocks of up to 250 and every other event on its own, gzipped and then encrypted with an `AndroidKeyStore` AES-GCM key (`EventBlock`). Only the time, session, signal type and size stay readable. Capped at 150 MB of stored data with priority eviction (`ACKED` -> oldest `HIGH_RATE_IMU` -> `DEAD_LETTER`, preserving `CRITICAL` self-reports/heartbeats/drop tombstones) and explicit `drop_report` accounting.
- **Collectors:**
  - Continuous/OS callbacks (`PhoneCollectors`): `accelerometer` (`m/s^2`), `gyroscope` (`rad/s`), `device_orientation` (`TYPE_ROTATION_VECTOR` quaternion `[x,y,z,w]`), `screen_state`, `screen_interaction` (unlocks), `battery_level`, `charging_state`, and `network_connectivity`.
  - Usage & Activity (`UsageStatsCollector`, `ActivityCollector`): `foreground_app_usage` / `app_switches` via `UsageStatsManager` and AOSP `activity_recognition` via `TYPE_STEP_DETECTOR` / `TYPE_SIGNIFICANT_MOTION`.
  - Optional Wearable (`WearableSourceAdapter` + `WearableSyncWorker`): `HealthConnectClient` incremental `ChangesToken` sync for `HeartRateRecord`, `SleepSessionRecord`, and `StepsRecord` tagged with original intervals and `source_type="wearable"`.
- **Transport & Export:**
  - **Local export fallback (`BatchExporter`):** `.jsonl.gz` export to `getExternalFilesDir("exports")` (for `adb pull`) or SAF (`ACTION_CREATE_DOCUMENT`), ingestible offline via `python -m prism_sensor.cli`.
  - **LAN Hub sync (`HubDiscoveryManager` + `PinnedHttpClient` + `BatchUploadWorker`):** Discovers `_prism-hub._tcp.` via `NsdManager` (paired with `discovery.py`), pairs via `prism://pair?...` URI or manual host/PIN, verifies TLS SPKI SHA-256 pinning, and uploads gzipped `prism.android.ingest.v1` batches with idempotent server ACKs.

## Start the Python Ingest Hub

```sh
PYTHONPATH=src python -m prism_sensor.server --port 8443
```

The server logs the pairing PIN, SPKI SHA-256 pin, and `prism://pair?...` URI to paste into the app (or use `adb reverse tcp:8443 tcp:8443` with host `127.0.0.1` when USB-tethered).

## Sideloaded Permissions (Android 15+)

- **Runtime permissions:** `POST_NOTIFICATIONS` and `ACTIVITY_RECOGNITION` (prompted from **MainActivity**).
- **Special App Access (`PACKAGE_USAGE_STATS`):** For sideloaded APKs on Android 15 and newer, open **App Info -> 3-dot menu -> Allow restricted settings**, then enable **Usage Access**.
- **Notification access:** Optional; enable it from the app's Settings tab. Sideloaded APKs may need **Allow restricted settings** first.
- **Battery:** Grant **Unrestricted / Ignore battery optimizations** from the in-app button for multi-hour background Doze soak tests.
