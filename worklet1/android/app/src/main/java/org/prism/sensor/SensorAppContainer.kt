package org.prism.sensor

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import org.prism.sensor.clock.ClockAnchor
import org.prism.sensor.collectors.CallIngest
import org.prism.sensor.collectors.CallLogReader
import org.prism.sensor.collectors.NotificationIngest
import org.prism.sensor.consent.ConsentStore
import org.prism.sensor.export.BatchExporter
import org.prism.sensor.model.DeviceIdentity
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SelfReportInput
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.network.AndroidKeystorePreferencesBackend
import org.prism.sensor.network.DiscoveredHub
import org.prism.sensor.network.HubDiscoveryManager
import org.prism.sensor.network.LatestConclusion
import org.prism.sensor.network.PairedHubConfig
import org.prism.sensor.network.PairingConfigStore
import org.prism.sensor.network.PinnedHttpClient
import org.prism.sensor.privacy.AndroidKeyStoreHmacProvider
import org.prism.sensor.privacy.AndroidKeystoreAesCipher
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.LocalEventStore
import org.prism.sensor.storage.QueueStats
import org.prism.sensor.storage.SqliteEventStore
import org.prism.sensor.storage.SqliteRawContentStore
import org.prism.sensor.wearable.WearableSourceAdapter
import java.time.Instant
import java.util.UUID

enum class CollectionStatus {
    STOPPED,
    COLLECTING,
    PAUSED,
}

/** Latest hub conclusion and when the phone received it; a null conclusion means "waiting". */
data class LatestSnapshot(val conclusion: LatestConclusion?, val receivedAtMs: Long)

data class CollectorUiState(
    val status: CollectionStatus = CollectionStatus.STOPPED,
    val sessionId: String? = null,
    val deviceRef: String = "",
    val queueStats: QueueStats = QueueStats(0, 0, 0, 0, 0L, 0L),
    val clockDriftMs: Double = 0.0,
    val heartbeatSeq: Long = 0L,
    val availability: List<SignalAvailability> = emptyList(),
    val pairedHub: PairedHubConfig? = null,
    val discoveredHubs: List<DiscoveredHub> = emptyList(),
    val queueCapacityBytes: Long = SqliteEventStore.DEFAULT_MAX_BYTES,
    /** Latest sync/pairing outcome; null until anything has happened. */
    val lastSyncMessage: String? = null,
    /** Wall-clock time of [lastSyncMessage]. */
    val lastSyncAtMs: Long? = null,
    /** Hub's newest processed window for the active session; null when not polling. */
    val latest: LatestSnapshot? = null,
)

/**
 * Next UI state after a hub result for [sessionId] arrives. Results for a session that is no
 * longer recording (late callbacks after pause/stop) are dropped, and an empty response after
 * a real result keeps the last thing shown (e.g. the hub restarted).
 */
fun applyLatest(
    state: CollectorUiState,
    sessionId: String,
    conclusion: LatestConclusion?,
    receivedAtMs: Long,
): CollectorUiState {
    if (state.status != CollectionStatus.COLLECTING || state.sessionId != sessionId) return state
    if (conclusion == null && state.latest?.conclusion != null) return state
    return state.copy(latest = LatestSnapshot(conclusion, receivedAtMs))
}

/** Queues a manually entered record only if collection is allowed; null when it was not queued. */
fun appendIfAllowed(mayCollect: Boolean, store: LocalEventStore, record: () -> SensorEventRecord): SensorEventRecord? {
    if (!mayCollect) return null
    return record().also { store.append(it) }
}

class SensorAppContainer private constructor(context: Context) {
    private val appContext = context.applicationContext

    val hmacProvider = AndroidKeyStoreHmacProvider()
    val privacyFilter = OnDevicePrivacyFilter(hmacProvider)
    val deviceIdentity = DeviceIdentity(appContext, hmacProvider)
    val deviceRef: String = deviceIdentity.deviceRef

    val consentStore = ConsentStore(appContext.getSharedPreferences("prism_consent", Context.MODE_PRIVATE))
    val clockAnchor = ClockAnchor()
    val availability = AvailabilityManager()
    val store = SqliteEventStore(appContext, AndroidKeystoreAesCipher("prism_queue_aes_v1"), sourceDeviceId = deviceRef)
    val exporter = BatchExporter(store, availability, clockAnchor, deviceRef, privacyFilter.mode)

    val pairingStore = PairingConfigStore(AndroidKeystorePreferencesBackend(appContext))
    val httpClient = PinnedHttpClient()
    val wearableAdapter = WearableSourceAdapter(appContext, store, availability, privacyFilter)

    val rawContentStore = SqliteRawContentStore(appContext, AndroidKeystoreAesCipher())

    /** Session for events captured while no foreground session is recording; stable across restarts. */
    val backgroundSessionId: String by lazy {
        val prefs = appContext.getSharedPreferences("prism_session", Context.MODE_PRIVATE)
        prefs.getString("background_session_id", null)
            ?: "bg_${UUID.randomUUID().toString().take(12)}".also {
                prefs.edit().putString("background_session_id", it).apply()
            }
    }

    private fun currentSessionId(): String {
        val current = state.value
        return current.sessionId?.takeIf { current.status == CollectionStatus.COLLECTING } ?: backgroundSessionId
    }

    val notificationIngest = NotificationIngest(
        rawStore = rawContentStore,
        store = store,
        filter = privacyFilter,
        sessionProvider = ::currentSessionId,
        enabled = { consentStore.mayCollect },
        isPurgePending = { consentStore.purgePending },
        setPurgePending = { consentStore.purgePending = it },
    )

    val callLogReader = CallLogReader(appContext) { consentStore.callLogEnabled }

    val callIngest = CallIngest(
        store = store,
        filter = privacyFilter,
        hmac = hmacProvider,
        sessionProvider = ::currentSessionId,
        enabled = { consentStore.mayCollect },
        history = rawContentStore,
        callLog = callLogReader::find,
        onUrgent = { UploadScheduler.enqueueImmediate(appContext) },
    )

    private val _state = MutableStateFlow(
        CollectorUiState(deviceRef = deviceRef, queueCapacityBytes = store.maxBytes)
    )
    val state: StateFlow<CollectorUiState> = _state.asStateFlow()

    val discoveryManager = HubDiscoveryManager(appContext) { hubs ->
        val current = pairingStore.load()
        if (current != null) {
            val match = hubs.firstOrNull { it.hubId == current.hubId }
            if (match != null && (match.host != current.host || match.port != current.port)) {
                pairingStore.updateDiscoveredAddress(match.hubId, match.host, match.port)
            }
        }
        _state.update { it.copy(
            discoveredHubs = hubs,
            pairedHub = pairingStore.load(),
        ) }
    }

    init {
        // Queued before anything can ingest, so it runs ahead of any new write.
        notificationIngest.resumePendingPurge()
        availability.update(SignalAvailability("self_report", "available", "not_required"))
        refreshState()
    }

    fun updateServiceState(status: CollectionStatus, sessionId: String?, heartbeatSeq: Long) {
        _state.update { it.copy(
            status = status,
            sessionId = sessionId,
            heartbeatSeq = heartbeatSeq,
            queueStats = store.stats(),
            clockDriftMs = clockAnchor.currentSnapshot().driftMs,
            availability = availability.snapshot(),
            pairedHub = pairingStore.load(),
        ) }
    }

    /** Called from network threads; ignored once [sessionId] is no longer the one recording. */
    fun publishLatest(sessionId: String, conclusion: LatestConclusion?, receivedAtMs: Long) {
        _state.update { applyLatest(it, sessionId, conclusion, receivedAtMs) }
    }

    fun clearLatest() {
        _state.update { it.copy(latest = null) }
    }

    fun recordSyncOutcome(message: String) {
        _state.update { it.copy(lastSyncMessage = message, lastSyncAtMs = System.currentTimeMillis()) }
    }

    /** Null, with nothing queued, while collection is off. */
    fun submitSelfReport(input: SelfReportInput): SensorEventRecord? {
        val activeSession = _state.value.sessionId ?: "manual_checkin"
        val rec = appendIfAllowed(consentStore.mayCollect, store) {
            privacyFilter.sanitizeEvent(
            SensorEventRecord(
                sessionId = activeSession,
                signalName = "self_report",
                eventTime = Instant.now(),
                value = input.toValueMap(),
                unit = "structured_report",
                sourceType = "self_report",
                sourceDeviceId = deviceRef,
                permissionState = "not_required",
                priorityTier = PriorityTier.CRITICAL,
            )
            )
        } ?: return null
        availability.update(SignalAvailability("self_report", "available", "not_required"))
        refreshState()
        return rec
    }

    fun refreshState() {
        _state.update { it.copy(
            queueStats = store.stats(),
            clockDriftMs = clockAnchor.currentSnapshot().driftMs,
            availability = availability.snapshot(),
            pairedHub = pairingStore.load(),
        ) }
    }

    companion object {
        @Volatile
        private var instance: SensorAppContainer? = null

        fun get(context: Context): SensorAppContainer {
            return instance ?: synchronized(this) {
                instance ?: SensorAppContainer(context).also { instance = it }
            }
        }
    }
}
