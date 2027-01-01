package org.prism.sensor.collectors

import android.app.Notification
import android.app.Person
import android.content.ComponentName
import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import android.util.Log
import androidx.core.os.BundleCompat
import org.prism.sensor.SensorAppContainer
import org.prism.sensor.SignalAvailability

/**
 * Bound by the system once the user grants notification access, independently of the foreground
 * collection service. Extraction only: the consent gate and privacy split live in [NotificationIngest].
 */
class NotificationCollectorService : NotificationListenerService() {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val container by lazy { SensorAppContainer.get(applicationContext) }

    override fun onNotificationPosted(sbn: StatusBarNotification) {
        // Our own ongoing collection notification is re-posted on every tick; it is not a signal.
        if (sbn.packageName == packageName) return
        // Checked before reading anything from the notification.
        if (!container.consentStore.mayCollect) return
        try {
            val notification = sbn.notification
            val extras = notification.extras
            // Live calls are usually ongoing, so handle them before those are dropped. Never stored as content.
            if (trackCall(sbn)) return
            // Ongoing, group-summary and determinate-progress posts repeat and would evict real messages.
            if (notification.flags and (Notification.FLAG_ONGOING_EVENT or Notification.FLAG_GROUP_SUMMARY) != 0) return
            if (extras.getInt(Notification.EXTRA_PROGRESS_MAX, 0) > 0) return

            val source = sbn.packageName
            val title = extras.getCharSequence(Notification.EXTRA_TITLE)?.toString()
            val text = extras.getCharSequence(Notification.EXTRA_TEXT)?.toString()
            val category = notification.category
            val postTimeMs = sbn.postTime
            if (category == Notification.CATEGORY_MISSED_CALL) {
                container.notificationIngest.execute { guarded("call") { container.callIngest.onMissedCall(postTimeMs) } }
            }
            // Keystore and SQLite work stays off the main thread.
            container.notificationIngest.execute {
                guarded("ingest") { container.notificationIngest.onPosted(source, title, text, category, postTimeMs) }
            }
        } catch (e: Exception) {
            logFailure("extraction", e)
        }
    }

    /**
     * Picks up calls after a time without the listener: first continues those still showing, then completes the
     * others from the call history. Call it on the main thread.
     */
    private fun restoreCalls() {
        if (!container.consentStore.mayCollect) return
        guarded("restore") {
            for (sbn in activeNotifications) guarded("restore") { trackCall(sbn, reconnecting = true) }
        }
        container.notificationIngest.execute { guarded("recover") { container.callIngest.recover() } }
    }

    /** True if [sbn] is a live call, which is reported as a call event instead of a notification. */
    private fun trackCall(sbn: StatusBarNotification, reconnecting: Boolean = false): Boolean {
        val notification = sbn.notification
        val extras = notification.extras
        if (!isCall(notification)) return false
        val (phase, confidence) = classifyCall(
            extras.getInt(Notification.EXTRA_CALL_TYPE, 0),
            hasFullScreenIntent = notification.fullScreenIntent != null,
            showsTimer = extras.getBoolean(Notification.EXTRA_SHOW_CHRONOMETER, false),
        ) ?: return false
        // Person does not exist on the oldest supported versions, so it must not be touched there.
        val personName = if (Build.VERSION.SDK_INT >= 31) {
            BundleCompat.getParcelable(extras, Notification.EXTRA_CALL_PERSON, Person::class.java)?.name
        } else {
            null
        }
        val caller = (personName?.takeIf { it.isNotBlank() } ?: extras.getCharSequence(Notification.EXTRA_TITLE))?.toString()
        val key = sbn.key
        val source = sbn.packageName
        val postTimeMs = sbn.postTime
        val awake = stayAwake(CallTracker.IDENTIFY_MS)
        onIngestThread(awake) {
            if (container.callIngest.onPosted(key, source, phase, confidence, caller, postTimeMs, reconnecting)) {
                later(CallTracker.IDENTIFY_MS, awake) { container.callIngest.settle(System.currentTimeMillis()) }
            } else {
                awake.release()
            }
        }
        return true
    }

    private fun isCall(notification: Notification) =
        notification.extras.getInt(Notification.EXTRA_CALL_TYPE, 0) != 0 || notification.category == Notification.CATEGORY_CALL

    override fun onNotificationRemoved(sbn: StatusBarNotification) {
        val key = sbn.key
        val removedAtMs = System.currentTimeMillis()
        guarded("removal") {
            if (!container.consentStore.mayCollect) {
                forgetCalls()
                return
            }
            val looksLikeCall = isCall(sbn.notification)
            val awake = if (looksLikeCall) stayAwake(CallTracker.SETTLE_MS) else null
            onIngestThread(awake) {
                if (container.callIngest.onRemoved(key, removedAtMs, looksLikeCall)) {
                    later(CallTracker.SETTLE_MS, awake ?: stayAwake(CallTracker.SETTLE_MS)) {
                        container.callIngest.afterRemoval(removedAtMs, System.currentTimeMillis())
                    }
                } else {
                    awake?.release()
                }
            }
        }
    }

    /**
     * Handler delays stop while the CPU sleeps, so a call's result would be saved late. Each wait has its own
     * lock, released when its work is done; the timeout is only a fallback.
     */
    private fun stayAwake(waitMs: Long): PowerManager.WakeLock =
        getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "prism:call")
            .apply {
                setReferenceCounted(false)
                acquire(waitMs + AWAKE_MARGIN_MS)
            }

    /** Runs [task], which must release [awake] or pass it to [later]. Releases it if [task] fails. */
    private fun onIngestThread(awake: PowerManager.WakeLock?, task: () -> Unit) {
        container.notificationIngest.execute {
            try {
                task()
            } catch (e: Exception) {
                awake?.release()
                logFailure("call", e)
            }
        }
    }

    private fun later(delayMs: Long, awake: PowerManager.WakeLock, task: () -> Unit) {
        mainHandler.postDelayed({
            onIngestThread(awake) {
                task()
                awake.release()
            }
        }, delayMs)
    }

    /** Removals are not delivered while disconnected, so open calls could never be resolved. */
    private fun forgetCalls() = guarded("clear") {
        container.notificationIngest.execute { container.callIngest.clear() }
    }

    override fun onListenerConnected() {
        // Stay bound even while we may not collect; [onNotificationPosted] then ignores everything. Unbinding
        // is not safe: requestUnbind() mutes this instance at once, and if the system keeps it bound, a later
        // requestRebind() changes nothing and no notification ever arrives again.
        guarded("connect") { report("available", "granted") }
        connected = this
        restoreCalls()
        // A call that ended just before may not be in the call history yet.
        if (container.consentStore.mayCollect) {
            guarded("recover") {
                later(CallTracker.SETTLE_MS, stayAwake(CallTracker.SETTLE_MS)) { container.callIngest.recover() }
            }
        }
    }

    override fun onDestroy() {
        connected = null
        forgetCalls()
        super.onDestroy()
    }

    override fun onListenerDisconnected() {
        connected = null
        forgetCalls()
        // Disconnects also happen on app update or rebind, so this is not evidence of revoked access.
        guarded("disconnect") { report("conditional", "unknown", "Notification listener disconnected") }
    }

    private fun report(status: String, permissionState: String, reason: String? = null) {
        container.availability.update(SignalAvailability("notification_event", status, permissionState, reason))
        container.refreshState()
    }

    /** A storage or Keystore failure must not crash the listener. */
    private inline fun guarded(step: String, block: () -> Unit) {
        try {
            block()
        } catch (e: Exception) {
            logFailure(step, e)
        }
    }

    /** Type only: no notification content in logcat. */
    private fun logFailure(step: String, e: Exception) {
        Log.w(TAG, "notification $step failed: ${e.javaClass.simpleName}")
    }

    companion object {
        private const val TAG = "PrismNotifications"
        private const val AWAKE_MARGIN_MS = 10_000L

        /** Set and read on the main thread only. */
        private var connected: NotificationCollectorService? = null

        /** For when collection or the call history becomes allowed while the listener is already connected. */
        fun restoreCalls() {
            connected?.restoreCalls()
        }

        /** Asks the system to bind the listener if it is not bound; has no effect if it is. */
        fun reattach(context: Context) {
            requestRebind(ComponentName(context, NotificationCollectorService::class.java))
        }
    }
}
