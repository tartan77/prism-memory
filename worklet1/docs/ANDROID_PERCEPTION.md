# PRISM: Android Perception

The Android app senses what is happening on and around the phone, removes private details, stores the result encrypted, and sends it to the PRISM hub. The hub turns it into a short description of the user's situation every 30 seconds.

**In one line:** collect → remove private data → encrypt and store → upload → interpret.

## 1. Architecture

```mermaid
flowchart TD
    subgraph PHONE["Android phone"]
        S["Signal sources<br/>motion sensors, screen, battery, network,<br/>apps, calls, notifications, check-ins, Health Connect"]
        C["Collectors<br/>recording runs in a foreground service"]
        P["Privacy filter<br/>removes raw text, scrambles app IDs"]
        Q[("Upload queue<br/>SQLite, gzip + AES-256-GCM")]
        R[("On-device only store<br/>notification text, caller names<br/>encrypted")]
        U["Upload worker<br/>WorkManager + OkHttp"]
        UI["App screen<br/>live summary and suggestions"]
    end
    subgraph HUB["PRISM hub (laptop, same network)"]
        W["Validate and group<br/>into 30-second windows"]
        I["Interpreters<br/>movement, device use, communication,<br/>mobility, physiology, sleep/rest"]
        M["Semantic summary<br/>rules + small local LLM"]
    end
    S --> C --> P --> Q --> U
    C -. "private content stays here" .-> R
    U -- "HTTPS, pinned certificate" --> W --> I --> M
    M -- "live stream (SSE)" --> UI
```

| Layer | What it does | Main classes |
|---|---|---|
| Consent | Nothing is collected until the user agrees | `ConsentActivity`, `ConsentStore` |
| Collection | Reads sensors and system events | `CollectionForegroundService`, `PhoneCollectors`, `UsageStatsCollector`, `ActivityCollector`, `NotificationCollectorService`, `WearableSourceAdapter` |
| Privacy | Cleans each event before it is saved to the queue | `OnDevicePrivacyFilter` |
| Storage | Encrypted queue with a size limit | `SqliteEventStore`, `SqliteRawContentStore` |
| Transport | Finds the hub, pairs, uploads | `HubDiscoveryManager`, `PinnedHttpClient`, `BatchUploadWorker` |
| UI | Controls, live summary, check-ins | `MainScreen`, `SelfReportActivity` |

## 2. Technology and why

| Technology | Used for | Why |
|---|---|---|
| Kotlin + coroutines | Whole app | Native access to Android sensors; simple background work |
| Jetpack Compose + Material 3 | UI | Modern Android UI with less code |
| Foreground service | Continuous recording | Keeps recording when the app is not on screen |
| SensorManager with hardware batching | Motion sensors | The sensor can hold readings for up to 5 s, so the phone wakes less often |
| UsageStatsManager | App usage | Official Android source for app use |
| NotificationListenerService | Notifications and calls | Covers both phone and internet calls that show a notification |
| Health Connect | Wearable data | One interface for many watch brands |
| SQLite (write-ahead logging) | Local storage | Works offline and survives restarts |
| Android Keystore, AES-256-GCM | Encryption | The key cannot be exported from the Keystore |
| HMAC-SHA256 | Scrambling app and caller IDs | Repeats can be recognised without revealing who or what |
| WorkManager | Uploads | Retries by itself when the network fails |
| OkHttp, TLS with certificate pinning | Hub connection | The phone talks only to the hub it was paired with |
| mDNS (NsdManager) | Finding the hub | No need to type an IP address |

Supports Android 8.0 and newer (`minSdk 26`, `targetSdk 36`).

## 3. Signals collected and why

### Motion

| Signal | Data | Rate | Why |
|---|---|---|---|
| `accelerometer` | X, Y, Z in m/s² | ~20 Hz | Shows movement |
| `gyroscope` | X, Y, Z in rad/s | ~20 Hz | Shows rotation and handling of the phone |
| `device_orientation` | Quaternion `[x, y, z, w]` | ~10 Hz | Shows how the phone is held or placed |
| `activity_recognition` | Still, on foot or walking; confidence; steps | Every 30 s, and on significant motion | Direct activity cue |

### Phone use and state

| Signal | Data | When | Why |
|---|---|---|---|
| `screen_state` | On or off | On change | Is the phone in use? |
| `screen_interaction` | Unlock | On unlock | Shows deliberate use |
| `foreground_app_usage` | App category, time used, launches | Every 30 s | What kind of activity: social, work, games |
| `app_switches` | From and to category | Every 30 s | A cue for focus or frequent switching |
| `battery_level`, `charging_state` | Percent; charging or not | On change | Device context |
| `network_connectivity` | Wi-Fi, cellular, ethernet, offline | On change | Weak hint about place or movement |

### Communication

| Signal | Data | Why |
|---|---|---|
| `notification_event` | Type (message, promo, reminder, other), category | Shows interruptions without reading the content on the hub |
| `call_event` | Ringing, dialing, answered, missed, declined; duration; repeat calls | Shows whether the user is in a call, and supports "call back" suggestions |

### User and wearable (optional)

| Signal | Data | Why |
|---|---|---|
| `self_report` | Mood, energy, stress (1 to 5), activity, company | The user's own view of their state |
| `heart_rate` | bpm | Physical state |
| `sleep_summary` | Start, end, length, number of stages | Rest |
| `activity_summary` | Steps and time period | Movement from the watch |

Wearable data comes from Health Connect, synced about every 30 minutes.

### System health

| Signal | Why |
|---|---|
| `session_heartbeat` | Shows that recording is still running |
| `drop_report` | Records what was lost if storage filled up, so gaps are not hidden |

**Not collected:** location, microphone, camera, phone numbers from the call log, Wi-Fi names.

## 4. How signals are stored

Every signal uses the same event format (example):

```json
{
  "event_id": "…",
  "session_id": "…",
  "signal_name": "accelerometer",
  "source_type": "phone",
  "event_timestamp": "2026-01-01T10:00:00Z",
  "received_timestamp": "2026-01-01T10:00:01Z",
  "value": [0.12, 9.78, 0.31],
  "unit": "m/s^2",
  "sampling_rate_hz": 20.0,
  "quality_status": "valid",
  "permission_state": "not_required",
  "schema_version": "prism.android.ingest.v1"
}
```

**Steps**

1. The privacy filter cleans the event in memory.
2. Motion readings are grouped into blocks of up to 250. Other events are stored one by one.
3. The JSON is compressed with gzip, then encrypted with AES-256-GCM.
4. It is saved as a row in SQLite. Only details such as time, session, signal type and size stay readable.

**Two separate databases**

| Database | Holds | Leaves the phone? | Limit |
|---|---|---|---|
| `prism_sensor_queue.db` | Cleaned events waiting for upload | Yes | 150 MB |
| `prism_raw_content.db` | Notification title and text, caller names | **Never** | Newest 500 notifications and 500 calls |

**Upload states:** `PENDING` → `IN_FLIGHT` → `ACKED`. Rejected events become `DEAD_LETTER`. If the network fails, events return to `PENDING`.

**When the queue is full**, uploaded and rejected events are deleted first, then the oldest motion data, then standard events. Check-ins, heartbeats and drop reports are never evicted.

## 5. From phone to hub

1. The app finds the hub on the local network and pairs using a 6-digit PIN.
2. While recording, it starts an upload about every 30 seconds if data is waiting. A 15-minute background job is the backup.
3. Batches hold up to about 500 events, sent gzipped over HTTPS.
4. The hub confirms each event. Events sent twice are ignored.
5. The hub sends its summary and suggestions back to the app live.

Without a hub, data can be exported as a `.jsonl.gz` file.

## 6. Privacy

- Collection starts only after consent. One switch stops everything and deletes stored notification and call content.
- Notification text and caller names never leave the phone.
- App names are replaced by a category and a scrambled ID.
- Data is encrypted on the phone and in transit.

## 7. Current limits

- Battery, charging and check-in data reach the hub but no interpreter uses them yet.
- Missed and declined calls are inferred, with lower confidence, unless the user turns on Call history.
- Activity recognition covers still, on foot and walking only. It does not detect driving or cycling.
