package org.prism.sensor.collectors

import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import java.time.Instant

data class RawUsageEventSample(
    val packageName: String,
    val appCategory: String,
    val eventType: Int,
    val timestampMs: Long,
)

data class UsageAggregationResult(
    val records: List<SensorEventRecord>,
    val nextCursorMs: Long,
)

/**
 * Pure-JVM stateful UsageEvents cursor aggregator.
 * Maps raw package names through [OnDevicePrivacyFilter] in RAM so no raw package name ever
 * enters [SensorEventRecord] or persistent storage.
 */
class UsageEventAggregator(
    private val privacyFilter: OnDevicePrivacyFilter,
) {
    private var activePackage: String? = null
    private var activeCategory: String = "other"
    private var activeSinceMs: Long = 0L

    fun processEvents(
        sessionId: String,
        sourceDeviceId: String?,
        events: List<RawUsageEventSample>,
        windowEndMs: Long,
    ): UsageAggregationResult {
        val ordered = events.sortedBy { it.timestampMs }
        val durationsMs = LinkedHashMap<String, Long>()
        val categories = LinkedHashMap<String, String>()
        val launches = LinkedHashMap<String, Int>()
        val switchRecords = ArrayList<SensorEventRecord>()

        var maxSeenEventTs = 0L
        for (ev in ordered) {
            if (ev.timestampMs > maxSeenEventTs) maxSeenEventTs = ev.timestampMs
            when (ev.eventType) {
                EVENT_ACTIVITY_RESUMED -> {
                    val prevPkg = activePackage
                    val prevCat = activeCategory
                    if (prevPkg != null && ev.timestampMs > activeSinceMs) {
                        durationsMs[prevPkg] = (durationsMs[prevPkg] ?: 0L) + (ev.timestampMs - activeSinceMs)
                        categories[prevPkg] = prevCat
                    }
                    if (prevPkg != null && prevPkg != ev.packageName) {
                        val (fromCat, fromTok) = privacyFilter.pseudonymizePackage(prevPkg, prevCat)
                        val (toCat, toTok) = privacyFilter.pseudonymizePackage(ev.packageName, ev.appCategory)
                        switchRecords.add(
                            privacyFilter.sanitizeEvent(
                                SensorEventRecord(
                                    sessionId = sessionId,
                                    signalName = "app_switches",
                                    eventTime = Instant.ofEpochMilli(ev.timestampMs),
                                    value = mapOf(
                                        "from_category" to fromCat,
                                        "to_category" to toCat,
                                        "from_pkg_hmac" to fromTok,
                                        "to_pkg_hmac" to toTok,
                                        "count" to 1,
                                    ),
                                    unit = "count",
                                    sourceType = "phone",
                                    sourceDeviceId = sourceDeviceId,
                                    permissionState = "granted",
                                    priorityTier = PriorityTier.STANDARD,
                                )
                            )
                        )
                    }
                    launches[ev.packageName] = (launches[ev.packageName] ?: 0) + 1
                    categories[ev.packageName] = ev.appCategory
                    activePackage = ev.packageName
                    activeCategory = ev.appCategory
                    activeSinceMs = ev.timestampMs
                }

                EVENT_ACTIVITY_PAUSED, EVENT_ACTIVITY_STOPPED -> {
                    if (activePackage == ev.packageName && ev.timestampMs >= activeSinceMs) {
                        durationsMs[ev.packageName] = (durationsMs[ev.packageName] ?: 0L) + (ev.timestampMs - activeSinceMs)
                        categories[ev.packageName] = ev.appCategory
                        activePackage = null
                        activeSinceMs = ev.timestampMs
                    }
                }
            }
        }

        // Credit ongoing foreground session up to windowEndMs and advance activeSinceMs.
        val ongoing = activePackage
        if (ongoing != null && windowEndMs > activeSinceMs) {
            durationsMs[ongoing] = (durationsMs[ongoing] ?: 0L) + (windowEndMs - activeSinceMs)
            categories[ongoing] = activeCategory
            activeSinceMs = windowEndMs
        }

        val out = ArrayList<SensorEventRecord>()
        val usageTime = Instant.ofEpochMilli(windowEndMs)
        for ((pkg, fgMs) in durationsMs) {
            if (fgMs <= 0L && (launches[pkg] ?: 0) <= 0) continue
            val (cleanCat, token) = privacyFilter.pseudonymizePackage(pkg, categories[pkg] ?: "other")
            out.add(
                privacyFilter.sanitizeEvent(
                    SensorEventRecord(
                        sessionId = sessionId,
                        signalName = "foreground_app_usage",
                        eventTime = usageTime,
                        value = mapOf(
                            "app_category" to cleanCat,
                            "package_hmac" to token,
                            "duration_s" to (fgMs / 1000.0),
                            "foreground_ms" to fgMs,
                            "launch_count" to (launches[pkg] ?: 0),
                        ),
                        unit = "s",
                        sourceType = "phone",
                        sourceDeviceId = sourceDeviceId,
                        permissionState = "granted",
                        priorityTier = PriorityTier.STANDARD,
                    )
                )
            )
        }
        out.addAll(switchRecords)
        val nextCursor = if (maxSeenEventTs > 0L) maxOf(windowEndMs, maxSeenEventTs + 1L) else windowEndMs
        return UsageAggregationResult(records = out, nextCursorMs = nextCursor)
    }

    fun reset() {
        activePackage = null
        activeCategory = "other"
        activeSinceMs = 0L
    }

    companion object {
        const val EVENT_ACTIVITY_RESUMED = 1   // UsageEvents.Event.ACTIVITY_RESUMED / MOVE_TO_FOREGROUND
        const val EVENT_ACTIVITY_PAUSED = 2    // UsageEvents.Event.ACTIVITY_PAUSED / MOVE_TO_BACKGROUND
        const val EVENT_ACTIVITY_STOPPED = 23  // UsageEvents.Event.ACTIVITY_STOPPED
    }
}
