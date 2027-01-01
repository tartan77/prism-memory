package org.prism.sensor.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.CompletableDeferred
import org.prism.sensor.network.LatestConclusion
import org.prism.sensor.network.StreamBackoff
import android.util.Log
import org.prism.sensor.ui.LiveConclusionFormat
import org.prism.sensor.CollectionStatus
import org.prism.sensor.MainActivity
import org.prism.sensor.PhoneCollectors
import org.prism.sensor.R
import org.prism.sensor.SensorAppContainer
import org.prism.sensor.collectors.ActivityCollector
import org.prism.sensor.collectors.UsageStatsCollector
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.network.UploadScheduler
import org.prism.sensor.ui.SelfReportActivity
import org.prism.sensor.wearable.WearableSyncWorker
import java.time.Instant
import java.util.UUID

class CollectionForegroundService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private lateinit var container: SensorAppContainer
    private var phoneCollectors: PhoneCollectors? = null
    private var usageCollector: UsageStatsCollector? = null
    private var activityCollector: ActivityCollector? = null
    private var tickerJob: Job? = null
    private var pollJob: Job? = null

    private var status: CollectionStatus = CollectionStatus.STOPPED
    private var sessionId: String? = null
    private var sessionStartedMs: Long = 0L
    private var heartbeatSeq: Long = 0L

    override fun onCreate() {
        super.onCreate()
        container = SensorAppContainer.get(applicationContext)
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Covers restarts by the system and stale notification actions, not just the UI.
        if (intent?.action != ACTION_STOP && !container.consentStore.mayCollect) {
            // A startForegroundService() caller requires startForeground() before we stop; a
            // background restart may refuse it, which is fine because we are stopping anyway.
            ensureForeground()
            stopCollectionAndSelf()
            return START_NOT_STICKY
        }
        when (intent?.action) {
            ACTION_STOP -> {
                stopCollectionAndSelf()
                return START_NOT_STICKY
            }

            ACTION_PAUSE -> {
                if (status == CollectionStatus.STOPPED) {
                    // A stale notification button after the process died: nothing is running to pause.
                    stopCollectionAndSelf()
                    return START_NOT_STICKY
                }
                pauseCollection()
                return START_STICKY
            }

            // Resume after the process died starts a new session instead of idling in the foreground.
            ACTION_START, ACTION_RESUME, null -> {
                if (!ensureForeground()) {
                    stopCollectionAndSelf()
                    return START_NOT_STICKY
                }
                if (status == CollectionStatus.STOPPED) {
                    startCollection()
                } else if (status == CollectionStatus.PAUSED) {
                    resumeCollection()
                }
                return START_STICKY
            }
        }
        return START_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        // Android 15 graceful FGS timeout handler: flush FIFO and record heartbeat before stopping.
        phoneCollectors?.flush()
        emitHeartbeat(timeoutTriggered = true)
        stopCollectionAndSelf()
        super.onTimeout(startId, fgsType)
    }

    override fun onDestroy() {
        stopCollectorsOnly()
        tickerJob?.cancel()
        pollJob?.cancel()
        scope.cancel()
        container.updateServiceState(CollectionStatus.STOPPED, null, heartbeatSeq)
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    /** False if Android refuses, which it may when it restarts the service in the background (12+). */
    private fun ensureForeground(): Boolean = try {
        ServiceCompat.startForeground(
            this,
            NOTIFICATION_ID,
            buildNotification(),
            if (Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0,
        )
        true
    } catch (e: IllegalStateException) {
        Log.w(TAG, "foreground start refused: ${e.javaClass.simpleName}")
        false
    }

    private fun startCollection() {
        val sid = "sess_${UUID.randomUUID().toString().take(12)}"
        sessionId = sid
        sessionStartedMs = System.currentTimeMillis()
        heartbeatSeq = 0L
        status = CollectionStatus.COLLECTING

        startCollectors(sid)
        startTicker()
        container.clearLatest()
        startLatestPolling()
        UploadScheduler.schedulePeriodic(applicationContext)
        WearableSyncWorker.schedule(applicationContext)
        scope.launch { container.wearableAdapter.refreshAvailability() }
        emitHeartbeat(timeoutTriggered = false)
        updateNotification()
        container.updateServiceState(status, sessionId, heartbeatSeq)
    }

    private fun pauseCollection() {
        if (status != CollectionStatus.COLLECTING) return
        status = CollectionStatus.PAUSED
        tickerJob?.cancel()
        tickerJob = null
        pollJob?.cancel()
        pollJob = null
        stopCollectorsOnly()
        emitHeartbeat(timeoutTriggered = false)
        uploadPendingNow()
        updateNotification()
        container.updateServiceState(status, sessionId, heartbeatSeq)
    }

    private fun resumeCollection() {
        if (status != CollectionStatus.PAUSED) return
        val sid = sessionId ?: "sess_${UUID.randomUUID().toString().take(12)}"
        sessionId = sid
        status = CollectionStatus.COLLECTING
        startCollectors(sid)
        startTicker()
        startLatestPolling()
        emitHeartbeat(timeoutTriggered = false)
        updateNotification()
        container.updateServiceState(status, sessionId, heartbeatSeq)
    }

    private fun stopCollectionAndSelf() {
        tickerJob?.cancel()
        tickerJob = null
        pollJob?.cancel()
        pollJob = null
        stopCollectorsOnly()
        uploadPendingNow()
        status = CollectionStatus.STOPPED
        sessionId = null
        container.updateServiceState(status, null, heartbeatSeq)
        // After the state says STOPPED, so a late stream callback can no longer refill it.
        container.clearLatest()
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun startCollectors(sid: String) {
        val pc = PhoneCollectors(
            context = applicationContext,
            sessionId = sid,
            store = container.store,
            availability = container.availability,
            clockAnchor = container.clockAnchor,
            privacyFilter = container.privacyFilter,
            sourceDeviceId = container.deviceRef,
        )
        pc.start()
        phoneCollectors = pc

        val uc = UsageStatsCollector(
            context = applicationContext,
            privacyFilter = container.privacyFilter,
            store = container.store,
            availability = container.availability,
            sourceDeviceId = container.deviceRef,
        )
        uc.start()
        usageCollector = uc

        val ac = ActivityCollector(
            context = applicationContext,
            store = container.store,
            availability = container.availability,
            clockAnchor = container.clockAnchor,
            privacyFilter = container.privacyFilter,
            sourceDeviceId = container.deviceRef,
        )
        ac.start(sid)
        activityCollector = ac
    }

    private fun stopCollectorsOnly() {
        phoneCollectors?.stop()
        phoneCollectors = null
        activityCollector?.stop()
        activityCollector = null
        usageCollector = null
    }

    private fun startTicker() {
        tickerJob?.cancel()
        tickerJob = scope.launch {
            while (isActive) {
                delay(TICK_INTERVAL_MS)
                val sid = sessionId ?: continue
                if (status != CollectionStatus.COLLECTING) continue
                phoneCollectors?.flush()
                container.clockAnchor.reanchor()
                usageCollector?.pollAndEmit(sid)
                activityCollector?.onWindowTick(sid)
                emitHeartbeat(timeoutTriggered = false)
                container.updateServiceState(status, sid, heartbeatSeq)
                updateNotification()
                if (container.pairingStore.load() != null && container.store.stats().pendingCount > 0) {
                    UploadScheduler.enqueueImmediate(applicationContext)
                }
            }
        }
    }

    /** Sends what the collectors just flushed, so the hub can close the last window promptly. */
    private fun uploadPendingNow() {
        if (!container.consentStore.mayCollect) return
        if (container.pairingStore.load() != null && container.store.stats().pendingCount > 0) {
            UploadScheduler.enqueueImmediate(applicationContext)
        }
    }

    /**
     * Keeps the live card current while recording: listens on the hub's event stream, and
     * while the stream is down polls every [POLL_INTERVAL_MS] and retries with backoff.
     */
    private fun startLatestPolling() {
        pollJob?.cancel()
        pollJob = scope.launch {
            val backoff = StreamBackoff()
            while (isActive) {
                val sid = sessionId
                val cfg = container.pairingStore.load()
                if (sid != null && cfg != null && status == CollectionStatus.COLLECTING) {
                    val openedAt = System.currentTimeMillis()
                    val closed = CompletableDeferred<Throwable?>()
                    val source = container.httpClient.openLatestStream(
                        cfg,
                        sid,
                        onResult = { publishLatest(sid, it) },
                        onClosed = { closed.complete(it) },
                    )
                    try {
                        closed.await()?.let { Log.w(TAG, "live stream closed: ${it.message}") }
                    } finally {
                        source.cancel()
                    }
                    if (System.currentTimeMillis() - openedAt >= StreamBackoff.HEALTHY_STREAM_MS) backoff.reset()
                }
                val retryAt = System.currentTimeMillis() + backoff.next()
                while (isActive && System.currentTimeMillis() < retryAt) {
                    pollLatestOnce()
                    delay(minOf(POLL_INTERVAL_MS, (retryAt - System.currentTimeMillis()).coerceAtLeast(0L)))
                }
            }
        }
    }

    private fun publishLatest(sid: String, latest: LatestConclusion?) {
        // A stream opened before disconnecting can still deliver; do not bring cleared results back.
        if (container.pairingStore.load() == null) return
        val before = container.state.value.latest?.conclusion
        container.publishLatest(sid, latest, System.currentTimeMillis())
        if (latest != null && latest != before) updateNotification()
    }

    private suspend fun pollLatestOnce() {
        val sid = sessionId ?: return
        if (status != CollectionStatus.COLLECTING) return
        val cfg = container.pairingStore.load() ?: return
        try {
            publishLatest(sid, withContext(Dispatchers.IO) { container.httpClient.fetchLatest(cfg, sid) })
        } catch (ex: Exception) {
            // Keep showing the previous result; the next poll retries.
            Log.w(TAG, "latest poll failed: ${ex.message}")
        }
    }

    private fun emitHeartbeat(timeoutTriggered: Boolean) {
        val sid = sessionId ?: return
        heartbeatSeq += 1L
        val anchor = container.clockAnchor.currentSnapshot()
        val stats = container.store.stats()
        val uptimeS = ((System.currentTimeMillis() - sessionStartedMs) / 1000L).coerceAtLeast(0L)
        val rec = SensorEventRecord(
            sessionId = sid,
            signalName = "session_heartbeat",
            eventTime = Instant.now(),
            value = mapOf(
                "seq" to heartbeatSeq,
                "status" to status.name.lowercase(),
                "clock_drift_ms" to anchor.driftMs,
                "pending_events" to stats.pendingCount,
                "total_dropped" to stats.totalDropped,
                "uptime_s" to uptimeS,
                "timeout_triggered" to timeoutTriggered,
            ),
            unit = "heartbeat",
            sourceType = "phone",
            sourceDeviceId = container.deviceRef,
            permissionState = "not_required",
            priorityTier = PriorityTier.CRITICAL,
        )
        container.store.append(container.privacyFilter.sanitizeEvent(rec))
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            val mgr = getSystemService(NotificationManager::class.java) ?: return
            val channel = NotificationChannel(
                CHANNEL_ID,
                getString(R.string.fgs_channel_name),
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = getString(R.string.fgs_channel_description)
                setShowBadge(false)
            }
            mgr.createNotificationChannel(channel)
        }
    }

    private fun updateNotification() {
        val mgr = getSystemService(NotificationManager::class.java) ?: return
        mgr.notify(NOTIFICATION_ID, buildNotification())
    }

    private fun buildNotification(): Notification {
        val mainIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val selfReportIntent = PendingIntent.getActivity(
            this,
            1,
            Intent(this, SelfReportActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, CollectionForegroundService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val pauseResumeIntent = PendingIntent.getService(
            this,
            3,
            Intent(this, CollectionForegroundService::class.java).setAction(
                if (status == CollectionStatus.COLLECTING) ACTION_PAUSE else ACTION_RESUME
            ),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val stats = container.store.stats()
        val stateLabel = when (status) {
            CollectionStatus.COLLECTING -> getString(R.string.status_recording)
            CollectionStatus.PAUSED -> getString(R.string.status_paused)
            CollectionStatus.STOPPED -> getString(R.string.status_off)
        }
        val waiting = stats.pendingCount + stats.inFlightCount
        val contentText = if (waiting == 0) {
            getString(R.string.notif_all_synced, stateLabel)
        } else {
            resources.getQuantityString(
                R.plurals.notif_waiting,
                waiting,
                stateLabel,
                String.format(java.util.Locale.getDefault(), "%,d", waiting),
            )
        }

        val liveSummary = if (status == CollectionStatus.COLLECTING) {
            LiveConclusionFormat.notificationSummary(container.state.value.latest?.conclusion)
        } else {
            null
        }

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_prism)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(liveSummary ?: contentText)
            .setSubText(if (liveSummary != null) contentText else null)
            .setContentIntent(mainIntent)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .addAction(
                0,
                getString(if (status == CollectionStatus.COLLECTING) R.string.action_pause else R.string.action_resume),
                pauseResumeIntent,
            )
            .addAction(0, getString(R.string.action_check_in), selfReportIntent)
            .addAction(0, getString(R.string.action_stop), stopIntent)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "prism_sensor_collection"
        private const val NOTIFICATION_ID = 1001
        /** Heartbeat + clock re-anchor cadence. */
        const val TICK_INTERVAL_MS = 30_000L
        /** Fallback poll cadence for the live card while the event stream is down. */
        const val POLL_INTERVAL_MS = 15_000L
        private const val TAG = "PrismService"

        const val ACTION_START = "org.prism.sensor.action.START"
        const val ACTION_PAUSE = "org.prism.sensor.action.PAUSE"
        const val ACTION_RESUME = "org.prism.sensor.action.RESUME"
        const val ACTION_STOP = "org.prism.sensor.action.STOP"

        fun start(context: Context) {
            val intent = Intent(context, CollectionForegroundService::class.java).setAction(ACTION_START)
            if (Build.VERSION.SDK_INT >= 26) context.startForegroundService(intent) else context.startService(intent)
        }

        fun pause(context: Context) {
            try {
                context.startService(Intent(context, CollectionForegroundService::class.java).setAction(ACTION_PAUSE))
            } catch (_: IllegalStateException) {
            }
        }

        fun resume(context: Context) {
            val intent = Intent(context, CollectionForegroundService::class.java).setAction(ACTION_RESUME)
            if (Build.VERSION.SDK_INT >= 26) context.startForegroundService(intent) else context.startService(intent)
        }

        fun stop(context: Context) {
            val intent = Intent(context, CollectionForegroundService::class.java).setAction(ACTION_STOP)
            try {
                context.startService(intent)
            } catch (_: IllegalStateException) {
                context.stopService(Intent(context, CollectionForegroundService::class.java))
            }
        }
    }
}
