package org.prism.sensor.collectors

import android.app.AppOpsManager
import android.app.usage.UsageEvents
import android.app.usage.UsageStatsManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Process
import org.prism.sensor.AvailabilityManager
import org.prism.sensor.SignalAvailability
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.LocalEventStore
import java.util.concurrent.ConcurrentHashMap

class UsageStatsCollector(
    private val context: Context,
    private val privacyFilter: OnDevicePrivacyFilter,
    private val store: LocalEventStore,
    private val availability: AvailabilityManager,
    private val sourceDeviceId: String? = null,
) {
    private val appContext = context.applicationContext
    private val usageStatsManager = appContext.getSystemService(UsageStatsManager::class.java)
    private val appOpsManager = appContext.getSystemService(AppOpsManager::class.java)
    private val packageManager = appContext.packageManager
    private val aggregator = UsageEventAggregator(privacyFilter)
    private val categoryCache = ConcurrentHashMap<String, String>()
    private var lastCursorMs: Long = 0L

    fun hasUsageAccess(): Boolean {
        if (appOpsManager == null) return false
        val mode = if (Build.VERSION.SDK_INT >= 29) {
            appOpsManager.unsafeCheckOpNoThrow(
                AppOpsManager.OPSTR_GET_USAGE_STATS,
                Process.myUid(),
                appContext.packageName,
            )
        } else {
            @Suppress("DEPRECATION")
            appOpsManager.checkOpNoThrow(
                AppOpsManager.OPSTR_GET_USAGE_STATS,
                Process.myUid(),
                appContext.packageName,
            )
        }
        return mode == AppOpsManager.MODE_ALLOWED
    }

    fun start(nowMs: Long = System.currentTimeMillis()) {
        aggregator.reset()
        lastCursorMs = nowMs
        refreshAvailability()
    }

    fun refreshAvailability(): Boolean {
        if (usageStatsManager == null) {
            val missing = SignalAvailability("foreground_app_usage", "not_available", "not_required", "UsageStatsManager unavailable")
            availability.update(missing)
            availability.update(missing.copy(signalName = "app_switches"))
            return false
        }
        val granted = hasUsageAccess()
        if (granted) {
            availability.update(SignalAvailability("foreground_app_usage", "available", "granted"))
            availability.update(SignalAvailability("app_switches", "available", "granted"))
        } else {
            val reason = "PACKAGE_USAGE_STATS not granted (sideloaded APKs on Android 15+ require App Info -> Allow restricted settings first)"
            availability.update(SignalAvailability("foreground_app_usage", "conditional", "denied", reason))
            availability.update(SignalAvailability("app_switches", "conditional", "denied", reason))
        }
        return granted
    }

    fun pollAndEmit(sessionId: String, nowMs: Long = System.currentTimeMillis()): Int {
        if (!refreshAvailability()) return 0
        val mgr = usageStatsManager ?: return 0
        val startMs = if (lastCursorMs in 1 until nowMs) lastCursorMs else (nowMs - 30_000L).coerceAtLeast(0L)
        val events = ArrayList<RawUsageEventSample>()
        try {
            val ue = mgr.queryEvents(startMs, nowMs)
            val event = UsageEvents.Event()
            while (ue.hasNextEvent()) {
                ue.getNextEvent(event)
                val pkg = event.packageName ?: continue
                if (event.eventType == UsageEventAggregator.EVENT_ACTIVITY_RESUMED ||
                    event.eventType == UsageEventAggregator.EVENT_ACTIVITY_PAUSED ||
                    event.eventType == UsageEventAggregator.EVENT_ACTIVITY_STOPPED
                ) {
                    events.add(
                        RawUsageEventSample(
                            packageName = pkg,
                            appCategory = resolveCategory(pkg),
                            eventType = event.eventType,
                            timestampMs = event.timeStamp,
                        )
                    )
                }
            }
        } catch (se: SecurityException) {
            val reason = se.message ?: "UsageStats SecurityException"
            availability.update(SignalAvailability("foreground_app_usage", "conditional", "restricted", reason))
            availability.update(SignalAvailability("app_switches", "conditional", "restricted", reason))
            return 0
        }

        val res = aggregator.processEvents(sessionId, sourceDeviceId, events, nowMs)
        lastCursorMs = res.nextCursorMs
        var written = 0
        for (rec in res.records) {
            if (store.append(rec)) written++
        }
        return written
    }

    private fun resolveCategory(packageName: String): String {
        return categoryCache.getOrPut(packageName) {
            try {
                val info = if (Build.VERSION.SDK_INT >= 33) {
                    packageManager.getApplicationInfo(packageName, PackageManager.ApplicationInfoFlags.of(0L))
                } else {
                    @Suppress("DEPRECATION")
                    packageManager.getApplicationInfo(packageName, 0)
                }
                OnDevicePrivacyFilter.mapAndroidAppCategory(info.category)
            } catch (_: Throwable) {
                "other"
            }
        }
    }
}
