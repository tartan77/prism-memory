package org.prism.sensor.storage

import org.prism.sensor.model.DropStatsSnapshot
import org.prism.sensor.model.INGEST_SCHEMA_VERSION
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import java.time.Instant
import java.util.LinkedHashMap

class DropTracker {
    private val lock = Any()
    private var totalDropped: Long = 0L
    private var windowDropped: Int = 0
    private val byReason = LinkedHashMap<String, Long>()
    private var lastDropStartMs: Long? = null
    private var lastDropEndMs: Long? = null

    fun loadPersisted(total: Long, reasonCounts: Map<String, Long>) = synchronized(lock) {
        totalDropped = total
        byReason.clear()
        byReason.putAll(reasonCounts)
    }

    fun recordDrops(
        reason: String,
        count: Int,
        startMs: Long,
        endMs: Long,
        sessionId: String = "system",
        sourceDeviceId: String? = null,
    ): SensorEventRecord? = synchronized(lock) {
        if (count <= 0) return null
        totalDropped += count
        windowDropped += count
        byReason[reason] = (byReason[reason] ?: 0L) + count
        lastDropStartMs = minOf(lastDropStartMs ?: startMs, startMs)
        lastDropEndMs = maxOf(lastDropEndMs ?: endMs, endMs)
        SensorEventRecord(
            sessionId = sessionId.ifBlank { "system" },
            signalName = "drop_report",
            eventTime = Instant.ofEpochMilli(endMs),
            value = mapOf(
                "drop_reason" to reason,
                "dropped_count" to count,
                "drop_start_ms" to startMs,
                "drop_end_ms" to endMs,
            ),
            unit = "report",
            sourceType = "phone",
            sourceDeviceId = sourceDeviceId,
            permissionState = "not_required",
            schemaVersion = INGEST_SCHEMA_VERSION,
            priorityTier = PriorityTier.CRITICAL,
        )
    }

    fun consumeWindowDrops(consumedCount: Int) = synchronized(lock) {
        if (consumedCount > 0) {
            windowDropped = (windowDropped - consumedCount).coerceAtLeast(0)
        }
    }

    fun snapshotAndResetWindow(): DropStatsSnapshot = synchronized(lock) {
        val snap = DropStatsSnapshot(
            totalDropped = totalDropped,
            windowDroppedCount = windowDropped,
            droppedByReason = LinkedHashMap(byReason),
            lastDropStartMs = lastDropStartMs,
            lastDropEndMs = lastDropEndMs,
        )
        windowDropped = 0
        snap
    }

    fun peekSnapshot(): DropStatsSnapshot = synchronized(lock) {
        DropStatsSnapshot(
            totalDropped = totalDropped,
            windowDroppedCount = windowDropped,
            droppedByReason = LinkedHashMap(byReason),
            lastDropStartMs = lastDropStartMs,
            lastDropEndMs = lastDropEndMs,
        )
    }
}
