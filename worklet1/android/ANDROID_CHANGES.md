# PRISM Android 15 App — Summary of Changes

Commit: `45efcd8` (`feat(android): implement Android 15 foreground collector, privacy filter, and hub sync`) — `40` files in `android/`.

## 1. Build, Manifest & Android 15 Configuration

- **Build & Toolchain:** Fixed the Kotlin Gradle plugin (`2.2.10`) in [`build.gradle.kts`](build.gradle.kts), added pinned dependencies (`core-ktx`, `activity-ktx`, `appcompat`, `work-runtime-ktx`, `kotlinx-coroutines-android`, `okhttp`, `health.connect:connect-client`, JUnit/MockWebServer/AndroidX test libs) in [`app/build.gradle.kts`](app/build.gradle.kts), and added the Gradle wrapper ([`gradlew`](gradlew), [`gradlew.bat`](gradlew.bat), `gradle/wrapper/`).
- **Manifest & Security:** Updated [`AndroidManifest.xml`](app/src/main/AndroidManifest.xml) with:
  - Permissions: `INTERNET`, `ACCESS_WIFI_STATE`, `CHANGE_WIFI_MULTICAST_STATE`, `POST_NOTIFICATIONS`, `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_SPECIAL_USE`, `ACTIVITY_RECOGNITION`, `PACKAGE_USAGE_STATS`, `REQUEST_IGNORE_BATTERY_OPTIMIZATIONS`, and Health Connect read permissions (`READ_HEART_RATE`, `READ_SLEEP`, `READ_STEPS`, `READ_EXERCISE`, `READ_HEALTH_DATA_IN_BACKGROUND`).
  - Security & resources: `usesCleartextTraffic="false"`, [`network_security_config.xml`](app/src/main/res/xml/network_security_config.xml), and [`strings.xml`](app/src/main/res/values/strings.xml).

## 2. Background Collection Lifecycle & Clock Anchoring

- **Typed Foreground Service:** Added [`CollectionForegroundService.kt`](app/src/main/java/org/prism/sensor/service/CollectionForegroundService.kt) (`foregroundServiceType="specialUse"`), decoupling collection from `MainActivity.onStop()`, with persistent notification controls (`Pause` / `Resume` / `Check-in` / `Stop`), `onTimeout()` FIFO flush, 30-second `session_heartbeat` events, and guarded `pause`/`resume`/`stop` service helpers.
- **Clock Drift Guard:** Added [`ClockAnchor.kt`](app/src/main/java/org/prism/sensor/clock/ClockAnchor.kt) to re-anchor `elapsedRealtimeNanos` against wall-clock UTC every 30 seconds and track clock drift.

## 3. Persistent Priority Storage, Drop Telemetry & Privacy Gate

- **SQLite WAL Store:** Replaced RAM-only buffering with [`SqliteEventStore.kt`](app/src/main/java/org/prism/sensor/storage/SqliteEventStore.kt), [`LocalEventStore.kt`](app/src/main/java/org/prism/sensor/storage/LocalEventStore.kt), and [`DropTracker.kt`](app/src/main/java/org/prism/sensor/storage/DropTracker.kt):
  - 150 MB WAL cap with `cachedTotalBytes` O(1) size accounting and `appendBatch()`.
  - Priority eviction (`ACKED` -> oldest `HIGH_RATE_IMU` -> `DEAD_LETTER`, preserving `CRITICAL` records such as self-reports, heartbeats, and drop tombstones).
  - Chunked `leaseNextBatch()` and explicit `drop_report` tombstones.
- **On-Device Privacy Filter:** Added [`OnDevicePrivacyFilter.kt`](app/src/main/java/org/prism/sensor/privacy/OnDevicePrivacyFilter.kt), [`DeviceIdentity.kt`](app/src/main/java/org/prism/sensor/model/DeviceIdentity.kt), and [`SensorEventRecord.kt`](app/src/main/java/org/prism/sensor/model/SensorEventRecord.kt) to strip sensitive text/titles before persistence and pseudonymize `deviceRef` and `package_name` via `ApplicationInfo.category` + `AndroidKeyStore` HMAC-SHA256.

## 4. Collectors, Self-Report & Optional Wearable

- **Core Phone Collectors:** Upgraded [`PhoneCollectors.kt`](app/src/main/java/org/prism/sensor/PhoneCollectors.kt) with micro-batched `accelerometer` (`m/s^2`), `gyroscope` (`rad/s`), `device_orientation` (`TYPE_ROTATION_VECTOR` quaternion `[x,y,z,w]`), `screen_state`, `screen_interaction` (unlocks), `battery_level`, `charging_state`, initial/transition `network_connectivity`, and `ContextCompat.registerReceiver(..., RECEIVER_NOT_EXPORTED)`.
- **Usage & AOSP Activity:** Added [`UsageStatsCollector.kt`](app/src/main/java/org/prism/sensor/collectors/UsageStatsCollector.kt) + [`UsageEventAggregator.kt`](app/src/main/java/org/prism/sensor/collectors/UsageEventAggregator.kt) (`foreground_app_usage`, `app_switches`) and [`ActivityCollector.kt`](app/src/main/java/org/prism/sensor/collectors/ActivityCollector.kt) (`TYPE_STEP_DETECTOR` + `TYPE_SIGNIFICANT_MOTION`).
- **Self-Report & Health Connect:** Added [`SelfReportActivity.kt`](app/src/main/java/org/prism/sensor/ui/SelfReportActivity.kt) (structured dropdown check-ins tagged `source_type="self_report"`), [`HealthConnectRationaleActivity.kt`](app/src/main/java/org/prism/sensor/ui/HealthConnectRationaleActivity.kt), [`WearableSourceAdapter.kt`](app/src/main/java/org/prism/sensor/wearable/WearableSourceAdapter.kt), and [`WearableSyncWorker.kt`](app/src/main/java/org/prism/sensor/wearable/WearableSyncWorker.kt) (`ChangesToken` sync for heart rate, sleep, and steps).

## 5. Hub Sync, Local Export & Control UI

- **LAN Discovery & SPKI-Pinned Upload:** Added [`HubDiscoveryManager.kt`](app/src/main/java/org/prism/sensor/network/HubDiscoveryManager.kt) (`NsdManager` for `_prism-hub._tcp.`), [`PairingConfig.kt`](app/src/main/java/org/prism/sensor/network/PairingConfig.kt) (synchronized `AndroidKeyStore`-backed credential store + `prism://pair?...` URI parser), [`PinnedHttpClient.kt`](app/src/main/java/org/prism/sensor/network/PinnedHttpClient.kt) (OkHttp TLS SPKI SHA-256 pinning + gzipped batches), and [`BatchUploadWorker.kt`](app/src/main/java/org/prism/sensor/network/BatchUploadWorker.kt) (`WorkManager` retries, idempotent ACKs, 4xx dead-lettering).
- **Offline Export & UI:** Added [`BatchExporter.kt`](app/src/main/java/org/prism/sensor/export/BatchExporter.kt) (`.jsonl.gz` export to `getExternalFilesDir("exports")` or SAF), [`SensorAppContainer.kt`](app/src/main/java/org/prism/sensor/SensorAppContainer.kt), updated [`MainActivity.kt`](app/src/main/java/org/prism/sensor/MainActivity.kt) (edge-to-edge UI, Android 15 Restricted Settings guidance, permissions, export, pairing, and live availability/queue readout), and updated [`README.md`](README.md).

## 6. Tests & Verification

- **JVM Unit Tests (16 passing):** Added `ClockAnchorTest`, `OnDevicePrivacyFilterTest`, `PairingAndPinnedHttpClientTest`, `PriorityStoreAndExportTest`, `SensorEventContractTest`, and `UsageEventAggregatorTest` under `app/src/test/java/org/prism/sensor/`; `./gradlew :app:assembleDebug :app:testDebugUnitTest :app:lintDebug --no-daemon` passed.
- **Instrumentation Tests (compiled, pending hardware run):** Added [`SqliteAndKeystoreInstrumentedTest.kt`](app/src/androidTest/java/org/prism/sensor/SqliteAndKeystoreInstrumentedTest.kt) (requires running `./gradlew :app:connectedDebugAndroidTest --no-daemon` on an unlocked Android 15 phone).

## 7. Consent, On-Device Notifications & Assistant Home

- **Consent gate:** Added `ConsentActivity`, `ConsentStore`, `CollectionGate`, and `DisclosureCatalog`. Collection, check-ins, Health Connect sync, and uploads all require accepted consent and the master switch. After upgrading, recording stays off until consent is accepted.
- **Notification listener:** Added `NotificationCollectorService`, `NotificationIngest`, and `NotificationLabeler`. Raw title/text stays on the phone in the encrypted `SqliteRawContentStore`; only a derived `notification_event` is queued for upload. Turning collection off deletes the raw content, and an interrupted deletion resumes on the next start.
- **Listener rebind:** Accepting consent reconnects the listener when notification access had been granted beforehand.
- **UI:** Added the assistant home, the privacy page, and three-tab navigation. Hub `suggestions` are shown when the hub provides them.
- **Tests:** Added JVM tests for consent, disclosure, notification ingest, raw storage, check-in gating, and suggestions, plus instrumentation tests for encrypted storage.

## 8. Call Detection

- **Call events:** Added `CallTracker` and `CallIngest`. `NotificationCollectorService` now reads live call notifications, which were previously dropped as ongoing, and queues one `call_event` per status change. No new permissions.
- **Consent version:** `DisclosureCatalog.VERSION` is now 2. Participants who accepted earlier are asked again, and nothing is collected until they accept.
- **Tests:** Added `CallTrackerTest` and `CallIngestTest`; extended the consent and disclosure tests. Real dialer and VoIP notifications still need checking on a phone.

## 9. Media Removal & Reliability Fixes

- **Media removed:** The app no longer observes audio, video or media playback. `media_playback_state` and `media_metadata` are gone from the collectors, privacy filter, disclosure and UI. Apps in Android's audio and video categories are now reported as `other`.
- **HTTP clients:** `PinnedHttpClient` reuses one client per hub instead of leaking threads and sockets on every request.
- **Export:** `BatchExporter` pages through the whole queue. It previously stopped at 50,000 events, about 17 minutes of recording.
- **Queue stats:** Counting no longer reads the whole event table on the main thread.
- **Service restarts:** A refused background restart no longer crashes the app, and Resume or Pause buttons left over from a dead process now work.
- **Uploads:** Overlapping upload jobs no longer resend the same batch.
- **Steps:** The step counter no longer loses steps when read while being updated.
- **Health Connect:** Data types granted after the first sync are now synced.
- **Logs:** An invalid pairing link no longer puts the pairing PIN in the log.
- **Activity recognition:** Step sensing now starts within one 30-second window of the permission being granted. It previously stayed off for the whole recording if the prompt was answered after recording began.
- **Sampling rate:** Accelerometer, gyroscope and orientation are thinned to the 20, 20 and 10 readings per second they are labelled with. Android delivers faster when another app asks for more.
- **Caller ID:** The first event of a call is held for up to 2 seconds, so it carries the contact the dialer fills in just after posting. Previously one call could have two `caller_ref` values. Event times are unchanged.

## 10. Caller Names & Call History

- **Names on the phone:** `CallHistoryStore` keeps each call with its caller name, encrypted, in the raw-content database (now version 2). The home screen shows recent callers. Names are never queued, exported or uploaded, and turning collection off deletes them.
- **Call history (optional):** With `READ_CALL_LOG` granted and the switch on in Privacy & data, `CallLogReader` confirms whether a call was missed, declined or answered. It never reads the number.
- **New `call_event` fields:** `caller_is_contact`, `earlier_calls_24h`, `earlier_missed_24h`, `calls_back_ref` and `time_to_response_ms`. The hub stores them, but its call interpreter does not use them yet.
- **Consent version:** `DisclosureCatalog.VERSION` is now 3, so participants are asked again.
- **Google Play:** Call log access is limited to default phone and assistant apps, so a Play release would need to drop this permission or get an exception.
- **Listener after re-consent:** The notification listener now stays bound and ignores everything until collection is allowed. It used to unbind itself, which on Android 17 could leave it bound but muted after consent was accepted again, losing every notification and call.

## 11. Reliable Call Endings

- **While the phone sleeps:** `NotificationCollectorService` holds a short partial wake lock during the 2 and 5 second waits before a call status is saved. Handler delays stop while the CPU sleeps. `WAKE_LOCK` is now declared; WorkManager already added it to the built app.
- **Interrupted calls:** On reconnect, `NotificationCollectorService.restoreCalls` reads the call notifications still showing and continues those calls under their stored `call_ref`, matched by person. `CallIngest.recover` then completes the other unfinished calls from the call history. It also runs 5 seconds after a reconnect or after a call notification disappears, after consent is accepted and after Call history is switched on. Calls the history does not settle stay unfinished.
- **Matching:** A call history entry is never used for two calls, and a call seen connected is never changed to another outcome. If the history contradicts it, the event keeps `detection_source` "notification", a lower confidence and no duration. A stored call already in the history is over, so a later call from the same person is not merged into it. With Call history off that cannot be checked, so two calls from one person can be merged if the app was closed in between (within 2 minutes while ringing or dialing, 4 hours if connected).
- **Pausing during a call:** Turning collection off and on again during a call does not go looking for that call. It is only seen again if the dialer updates its notification.
- **Recovered events:** They have no `package_hmac`. `ended_at_unix_ms` is when the notification disappeared if that was seen, otherwise call history start plus duration, which leaves out ringing time.
- **Stable event ID for endings:** A call's final event has an ID derived from `call_ref` and is queued before the call is marked finished, so a crash in between cannot lose or duplicate it.
- **Tests:** Extended `CallTrackerTest`, `CallIngestTest` and `SqliteAndKeystoreInstrumentedTest`.

## 12. Compressed & Encrypted Queue

- **Blocks:** [`EventBlock.kt`](app/src/main/java/org/prism/sensor/storage/EventBlock.kt) groups up to 250 motion readings into one row, gzipped and then encrypted (encrypted data does not compress). In a simulation on 5.7 minutes of real motion data this was 8.1 times smaller. All other events keep a row each, encrypted the same way, so duplicate event IDs are still ignored.
- **Saving:** `PhoneCollectors` saves motion readings once a second instead of every 250 ms. A crash loses at most about one second that is not saved yet.
- **Uploads and exports are unchanged:** Blocks are unpacked first, so the hub receives the same JSON. If the hub leaves any event of a block unanswered, the whole block is sent again and the hub ignores the repeats.
- **Upgrade:** Database version 2 adds columns only. Events already in the queue stay as plain JSON until they are uploaded or evicted.
- **Failures:** If the Keystore cannot encrypt, the event is dropped and counted as `encryption_failed` rather than stored readable. Rows that can no longer be decrypted are set aside as `DEAD_LETTER` so they do not block the queue.
- **Not encrypted:** The time, session ID, signal type and size of each row, and exported files.
- **Tests:** `EventBlockTest`, and four new queue tests in `SqliteAndKeystoreInstrumentedTest`.

## 13. Uploads Empty the Queue

- **No batch limit:** An upload run used to stop after 20 batches (10,000 events) and wait for the next 30-second tick. [`QueueUploader.kt`](app/src/main/java/org/prism/sensor/network/QueueUploader.kt) now sends until the queue is empty. WorkManager ends a run after 10 minutes; the next run goes on from there.
- **When it stops early:** Collection is turned off, the hub is disconnected or changed, the hub cannot be reached, it leaves events unanswered, or it has refused 20 batches in one run (refused batches are given up for good).
- **Tests:** `QueueUploaderTest`.
