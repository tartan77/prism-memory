package org.prism.sensor.collectors

import android.util.Log
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.LocalEventStore
import org.prism.sensor.storage.RawContentStore
import org.prism.sensor.storage.RawNotification
import java.time.Instant
import java.util.concurrent.Executor
import java.util.concurrent.Executors

/**
 * Privacy split for a posted notification: raw content goes to [rawStore] (on-device only),
 * a minimized `notification_event` goes to [store] (the upload path).
 */
class NotificationIngest(
    private val rawStore: RawContentStore,
    private val store: LocalEventStore,
    private val filter: OnDevicePrivacyFilter,
    private val sessionProvider: () -> String,
    private val enabled: () -> Boolean,
    /** Must run tasks one at a time, in submission order: ingest and purge rely on that. */
    private val executor: Executor = sharedExecutor,
    /** Persisted record of an unfinished purge, so it outlives the process. */
    private val isPurgePending: () -> Boolean = { false },
    private val setPurgePending: (Boolean) -> Unit = {},
) {
    /** Queues [task] behind earlier ingest and purge work. */
    fun execute(task: () -> Unit) = executor.execute(task)

    /**
     * Queues the raw-content deletion behind pending ingest and clears the pending flag
     * once it succeeds. The caller must have already recorded the pending flag durably
     * (via [org.prism.sensor.consent.ConsentStore.disableAndMarkPurge]) so the purge is
     * retried after process death; a failed delete leaves the flag set for the next start.
     */
    fun queuePurge() {
        execute {
            try {
                rawStore.purgeAll()
                setPurgePending(false)
            } catch (e: Exception) {
                Log.w("PrismNotifications", "raw purge failed: ${e.javaClass.simpleName}")
            }
        }
    }

    /** Call on app start: finishes a purge the previous process did not. */
    fun resumePendingPurge() {
        if (isPurgePending()) queuePurge()
    }

    fun onPosted(packageName: String, title: String?, text: String?, category: String?, postTimeMs: Long): Boolean {
        if (!enabled()) return false
        val label = NotificationLabeler.label(title.orEmpty(), text.orEmpty(), category)
        rawStore.insert(
            RawNotification(
                packageName = packageName,
                postTimeMs = postTimeMs,
                title = title.orEmpty(),
                text = text.orEmpty(),
                category = category,
                label = label,
            ),
        )

        val derived = filter.sanitizeEvent(
            SensorEventRecord(
                sessionId = sessionProvider(),
                signalName = "notification_event",
                eventTime = Instant.ofEpochMilli(postTimeMs),
                // category is set by the posting app and may hold anything, so only known constants are uploaded.
                value = mapOf("label" to label, "category" to (category?.takeIf { it in ANDROID_CATEGORIES } ?: "other")),
                unit = "event",
                metadata = mapOf("package_name" to packageName),
                priorityTier = PriorityTier.STANDARD,
            ),
        )
        // Rebuild the metadata from scratch so only package_hmac can leave with the derived
        // event, independent of whatever sanitizeEvent produced — a deliberate backstop on the
        // raw/derived boundary, not a duplicate of the filter. pseudonymizePackage also covers
        // dotless system names such as "android" that the filter leaves untouched.
        val (_, token) = filter.pseudonymizePackage(packageName, "other")
        store.append(derived.copy(metadata = mapOf("package_hmac" to token)))
        return true
    }

    private companion object {
        /** Single thread keeps arrival order; process-wide so it survives listener rebinds. */
        val sharedExecutor: Executor = Executors.newSingleThreadExecutor()

        /** Values of the `android.app.Notification.CATEGORY_*` constants. */
        val ANDROID_CATEGORIES = setOf(
            "alarm", "call", "email", "err", "event", "location_sharing", "missed_call", "msg",
            "navigation", "progress", "promo", "recommendation", "reminder", "service", "social",
            "status", "stopwatch", "sys", "transport", "voicemail", "workout",
        )
    }
}
