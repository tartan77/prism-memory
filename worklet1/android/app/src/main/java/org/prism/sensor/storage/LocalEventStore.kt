package org.prism.sensor.storage

import org.json.JSONObject
import org.prism.sensor.model.SensorEventRecord
import java.util.UUID

data class QueueStats(
    val pendingCount: Int,
    val inFlightCount: Int,
    val ackedCount: Int,
    val deadLetterCount: Int,
    val totalBytes: Long,
    val totalDropped: Long,
)

data class StoredEventRow(
    val eventId: String,
    val sessionId: String,
    val signalName: String,
    val priorityRank: Int,
    val eventTimestampMs: Long,
    val payloadJson: String,
    val byteSize: Long,
)

data class LeasedBatch(
    val batchId: String,
    val batchSeq: Long,
    val sessionId: String,
    val events: List<JSONObject>,
)

/** An event not yet uploaded, with its queue position. */
data class PendingEvent(val seq: Long, val json: JSONObject)

interface LocalEventStore {
    fun append(record: SensorEventRecord): Boolean
    fun appendBatch(records: List<SensorEventRecord>): Int {
        var inserted = 0
        for (r in records) {
            if (append(r)) inserted++
        }
        return inserted
    }
    /** Events stored together stay together, so a batch can exceed [maxEvents] if its first block does. */
    fun leaseNextBatch(maxEvents: Int = 500, maxBytes: Long = 512 * 1024): LeasedBatch?
    fun markBatchResult(batchId: String, ackedIds: Collection<String>, rejectedIds: Collection<String>)
    fun requeueBatch(batchId: String)
    fun requeueStaleInFlight()
    fun snapshotPending(limit: Int = 1000): List<JSONObject> = pendingAfter(0L, limit).map { it.json }

    /**
     * At least [limit] events not yet uploaded, or all there are, oldest first, queued after position [afterSeq].
     * Events stored together share a position and are never split, so there can be more than [limit].
     */
    fun pendingAfter(afterSeq: Long, limit: Int): List<PendingEvent>
    fun stats(): QueueStats
    fun nextBatchSeq(): Long
    fun dropTracker(): DropTracker
}

/**
 * Pure-JVM bounded priority store used for unit tests and lightweight in-memory verification.
 * Mirrors SqliteEventStore's exact priority eviction and idempotent lease/ack semantics.
 */
class InMemoryPriorityStore(
    private val maxBytes: Long = 50L * 1024L * 1024L,
    private val tracker: DropTracker = DropTracker(),
    private val sourceDeviceId: String? = null,
) : LocalEventStore {
    private enum class State { PENDING, IN_FLIGHT, ACKED, DEAD_LETTER }

    private data class Entry(
        val seq: Long,
        val row: StoredEventRow,
        var state: State = State.PENDING,
        var batchId: String? = null,
    )

    private val lock = Any()
    private val entries = ArrayList<Entry>()
    private val ids = HashSet<String>()
    private var totalBytes: Long = 0L
    private var batchSeq: Long = 0L
    private var lastSeq: Long = 0L

    override fun append(record: SensorEventRecord): Boolean = synchronized(lock) {
        appendBatchLocked(listOf(record)) == 1
    }

    override fun appendBatch(records: List<SensorEventRecord>): Int = synchronized(lock) {
        if (records.isEmpty()) return 0
        appendBatchLocked(records)
    }

    private fun appendBatchLocked(records: List<SensorEventRecord>): Int {
        var inserted = 0
        var overflowCount = 0
        var overflowMinTs = Long.MAX_VALUE
        var overflowMaxTs = Long.MIN_VALUE
        var overflowSessionId: String? = null

        for (record in records) {
            if (record.eventId in ids) continue
            val json = record.toJson().toString()
            val bytes = json.toByteArray(Charsets.UTF_8).size.toLong()
            evictIfNeeded(bytes, record.sessionId)
            if (totalBytes + bytes > maxBytes && record.priorityTier != org.prism.sensor.model.PriorityTier.CRITICAL) {
                val tsMs = record.eventTime.toEpochMilli()
                overflowCount++
                overflowMinTs = minOf(overflowMinTs, tsMs)
                overflowMaxTs = maxOf(overflowMaxTs, tsMs)
                if (overflowSessionId == null) overflowSessionId = record.sessionId
                continue
            }
            addEntry(record, json, bytes)
            inserted++
        }
        if (overflowCount > 0) {
            val tombstone = tracker.recordDrops(
                reason = "buffer_cap_overflow",
                count = overflowCount,
                startMs = overflowMinTs,
                endMs = overflowMaxTs,
                sessionId = overflowSessionId ?: "system",
                sourceDeviceId = sourceDeviceId,
            )
            if (tombstone != null && tombstone.eventId !in ids) {
                val tJson = tombstone.toJson().toString()
                val tBytes = tJson.toByteArray(Charsets.UTF_8).size.toLong()
                if (totalBytes + tBytes <= maxBytes) {
                    addEntry(tombstone, tJson, tBytes)
                }
            }
        }
        return inserted
    }

    private fun addEntry(
        record: SensorEventRecord,
        json: String = record.toJson().toString(),
        bytes: Long = json.toByteArray(Charsets.UTF_8).size.toLong(),
    ) {
        val entry = Entry(
            seq = ++lastSeq,
            row = StoredEventRow(
                eventId = record.eventId,
                sessionId = record.sessionId,
                signalName = record.signalName,
                priorityRank = record.priorityTier.rank,
                eventTimestampMs = record.eventTime.toEpochMilli(),
                payloadJson = json,
                byteSize = bytes,
            ),
        )
        entries.add(entry)
        ids.add(record.eventId)
        totalBytes += bytes
    }

    private fun evictIfNeeded(incomingBytes: Long) {
        if (totalBytes + incomingBytes <= maxBytes) return
        evictIfNeeded(incomingBytes, fallbackSessionId = "system")
    }

    private fun evictIfNeeded(incomingBytes: Long, fallbackSessionId: String) {
        if (totalBytes + incomingBytes <= maxBytes) return

        // 1. Purge already-acknowledged and dead-letter rows first.
        for (evictState in listOf(State.ACKED, State.DEAD_LETTER)) {
            val iter = entries.iterator()
            while (totalBytes + incomingBytes > maxBytes && iter.hasNext()) {
                val e = iter.next()
                if (e.state == evictState) {
                    totalBytes -= e.row.byteSize
                    ids.remove(e.row.eventId)
                    iter.remove()
                }
            }
            if (totalBytes + incomingBytes <= maxBytes) return
        }

        // 2. Evict lowest priority PENDING rows (HIGH_RATE_IMU = 1, then STANDARD = 2). Never evict CRITICAL (3).
        // Reserve ~768B headroom for the drop_report tombstone so totalBytes remains <= maxBytes.
        val targetWithTombstone = incomingBytes + 768L
        var droppedCount = 0
        var minTs = Long.MAX_VALUE
        var maxTs = Long.MIN_VALUE
        var victimSessionId: String? = null
        for (tierRank in listOf(1, 2)) {
            val it = entries.iterator()
            while (totalBytes + targetWithTombstone > maxBytes && it.hasNext()) {
                val e = it.next()
                if (e.state == State.PENDING && e.row.priorityRank == tierRank) {
                    totalBytes -= e.row.byteSize
                    ids.remove(e.row.eventId)
                    droppedCount++
                    minTs = minOf(minTs, e.row.eventTimestampMs)
                    maxTs = maxOf(maxTs, e.row.eventTimestampMs)
                    if (victimSessionId == null) victimSessionId = e.row.sessionId
                    it.remove()
                }
            }
        }
        if (droppedCount > 0) {
            val tombstone = tracker.recordDrops(
                reason = "buffer_cap_eviction",
                count = droppedCount,
                startMs = minTs,
                endMs = maxTs,
                sessionId = victimSessionId ?: fallbackSessionId,
                sourceDeviceId = sourceDeviceId,
            )
            if (tombstone != null && tombstone.eventId !in ids) {
                val tJson = tombstone.toJson().toString()
                val tBytes = tJson.toByteArray(Charsets.UTF_8).size.toLong()
                if (totalBytes + tBytes <= maxBytes) {
                    addEntry(tombstone, tJson, tBytes)
                }
            }
        }
    }

    override fun leaseNextBatch(maxEvents: Int, maxBytes: Long): LeasedBatch? = synchronized(lock) {
        val pending = entries.filter { it.state == State.PENDING }
        if (pending.isEmpty()) return null
        val targetSession = pending.first().row.sessionId
        val selected = ArrayList<JSONObject>()
        var accBytes = 0L
        val bId = UUID.randomUUID().toString()
        for (e in pending) {
            if (e.row.sessionId != targetSession) continue
            if (selected.isNotEmpty() && (selected.size >= maxEvents || accBytes + e.row.byteSize > maxBytes)) break
            e.state = State.IN_FLIGHT
            e.batchId = bId
            selected.add(JSONObject(e.row.payloadJson))
            accBytes += e.row.byteSize
        }
        if (selected.isEmpty()) return null
        batchSeq += 1
        LeasedBatch(batchId = bId, batchSeq = batchSeq, sessionId = targetSession, events = selected)
    }

    override fun markBatchResult(batchId: String, ackedIds: Collection<String>, rejectedIds: Collection<String>) = synchronized(lock) {
        val ackSet = ackedIds.toSet()
        val rejSet = rejectedIds.toSet()
        for (e in entries) {
            if (e.batchId != batchId) continue
            when (e.row.eventId) {
                in ackSet -> e.state = State.ACKED
                in rejSet -> e.state = State.DEAD_LETTER
                else -> {
                    e.state = State.PENDING
                    e.batchId = null
                }
            }
        }
    }

    override fun requeueBatch(batchId: String) = synchronized(lock) {
        for (e in entries) {
            if (e.batchId == batchId && e.state == State.IN_FLIGHT) {
                e.state = State.PENDING
                e.batchId = null
            }
        }
    }

    override fun requeueStaleInFlight() = synchronized(lock) {
        for (e in entries) {
            if (e.state == State.IN_FLIGHT) {
                e.state = State.PENDING
                e.batchId = null
            }
        }
    }

    override fun pendingAfter(afterSeq: Long, limit: Int): List<PendingEvent> = synchronized(lock) {
        entries.asSequence()
            .filter { it.seq > afterSeq && (it.state == State.PENDING || it.state == State.IN_FLIGHT) }
            .take(limit)
            .map { PendingEvent(it.seq, JSONObject(it.row.payloadJson)) }
            .toList()
    }

    override fun stats(): QueueStats = synchronized(lock) {
        QueueStats(
            pendingCount = entries.count { it.state == State.PENDING },
            inFlightCount = entries.count { it.state == State.IN_FLIGHT },
            ackedCount = entries.count { it.state == State.ACKED },
            deadLetterCount = entries.count { it.state == State.DEAD_LETTER },
            totalBytes = totalBytes,
            totalDropped = tracker.peekSnapshot().totalDropped,
        )
    }

    override fun nextBatchSeq(): Long = synchronized(lock) {
        batchSeq += 1
        batchSeq
    }

    override fun dropTracker(): DropTracker = tracker
}
