package org.prism.sensor.storage

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.util.Log
import org.json.JSONObject
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.KeystoreCipher
import java.util.UUID
import javax.crypto.AEADBadTagException

/**
 * Upload queue. Each row holds one event, or a block of motion readings, compressed and then encrypted.
 * Rows from before version 2 hold one event as plain JSON and are still read until they are uploaded or evicted.
 */
class SqliteEventStore(
    context: Context,
    private val cipher: KeystoreCipher,
    val maxBytes: Long = DEFAULT_MAX_BYTES,
    dbName: String = "prism_sensor_queue.db",
    private val sourceDeviceId: String? = null,
) : SQLiteOpenHelper(context.applicationContext, dbName, null, 2), LocalEventStore {

    private val lock = Any()
    private val tracker = DropTracker()
    private var cachedTotalBytes: Long = 0L

    init {
        setWriteAheadLoggingEnabled(true)
        loadPersistedDrops()
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                session_id TEXT NOT NULL,
                signal_name TEXT NOT NULL,
                priority_rank INTEGER NOT NULL,
                event_timestamp_ms INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                byte_size INTEGER NOT NULL,
                state TEXT NOT NULL,
                batch_id TEXT,
                created_at_ms INTEGER NOT NULL,
                payload_enc BLOB,
                event_count INTEGER NOT NULL DEFAULT 1,
                end_timestamp_ms INTEGER
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_events_state_prio ON events(state, priority_rank, seq)")
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_events_batch ON events(batch_id)")
        createCountIndex(db)
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS meta_kv (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("ALTER TABLE events ADD COLUMN payload_enc BLOB")
        db.execSQL("ALTER TABLE events ADD COLUMN event_count INTEGER NOT NULL DEFAULT 1")
        db.execSQL("ALTER TABLE events ADD COLUMN end_timestamp_ms INTEGER")
        createCountIndex(db)
    }

    /** Lets [stats] count events without reading their payloads. */
    private fun createCountIndex(db: SQLiteDatabase) =
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_events_state_count ON events(state, event_count)")

    private fun loadPersistedDrops() = synchronized(lock) {
        val db = readableDatabase
        cachedTotalBytes = queryTotalBytes(db)
        val total = getMetaLong(db, "total_dropped", 0L)
        val reasonsJson = getMetaString(db, "dropped_by_reason", "{}")
        val obj = JSONObject(reasonsJson)
        val map = LinkedHashMap<String, Long>()
        for (k in obj.keys()) {
            map[k] = obj.optLong(k, 0L)
        }
        tracker.loadPersisted(total, map)
    }

    override fun append(record: SensorEventRecord): Boolean = synchronized(lock) {
        appendBatchLocked(listOf(record)) == 1
    }

    override fun appendBatch(records: List<SensorEventRecord>): Int = synchronized(lock) {
        if (records.isEmpty()) return 0
        appendBatchLocked(records)
    }

    private fun appendBatchLocked(records: List<SensorEventRecord>): Int {
        val db = writableDatabase
        var inserted = 0
        var overflowCount = 0
        var overflowMinTs = Long.MAX_VALUE
        var overflowMaxTs = Long.MIN_VALUE
        var overflowSessionId: String? = null

        db.beginTransaction()
        try {
            for (block in blocksOf(records)) {
                val sessionId = block[0].sessionId
                val startMs = block.minOf { it.eventTime.toEpochMilli() }
                val endMs = block.maxOf { it.eventTime.toEpochMilli() }
                val sealed = seal(block)
                if (sealed == null) {
                    // Never stored readable instead. No tombstone either: it could not be encrypted.
                    tracker.recordDrops("encryption_failed", block.size, startMs, endMs, sessionId, sourceDeviceId)
                    persistDropTrackerMeta(db)
                    continue
                }
                val bytes = sealed.size.toLong()
                if (cachedTotalBytes + bytes > maxBytes) {
                    evictLocked(db, cachedTotalBytes + bytes - maxBytes, sessionId)
                }
                if (cachedTotalBytes + bytes > maxBytes && block[0].priorityTier != PriorityTier.CRITICAL) {
                    overflowCount += block.size
                    overflowMinTs = minOf(overflowMinTs, startMs)
                    overflowMaxTs = maxOf(overflowMaxTs, endMs)
                    if (overflowSessionId == null) overflowSessionId = sessionId
                    continue
                }
                if (insertBlock(db, block, sealed)) inserted += block.size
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
                persistDropTrackerMeta(db)
                insertTombstone(db, tombstone)
            }
            db.setTransactionSuccessful()
            return inserted
        } finally {
            db.endTransaction()
        }
    }

    /** Null if the Keystore refuses; a second attempt covers a passing failure. */
    private fun seal(block: List<SensorEventRecord>): ByteArray? {
        val packed = packEvents(block.map { it.toJson().toString() })
        repeat(2) {
            try {
                return cipher.encryptBytes(packed)
            } catch (e: Exception) {
                Log.w(TAG, "event encryption failed: ${e.javaClass.simpleName}")
            }
        }
        return null
    }

    /**
     * The events of a row, or null if they can never be read again, because the key was lost or the row is damaged.
     * Other Keystore failures are thrown, since a later attempt may succeed.
     */
    private fun open(payloadJson: String, sealed: ByteArray?): List<JSONObject>? {
        if (sealed == null) return listOf(JSONObject(payloadJson))
        return try {
            unpackEvents(cipher.decryptBytes(sealed))
        } catch (e: AEADBadTagException) {
            Log.w(TAG, "event row unreadable: ${e.javaClass.simpleName}")
            null
        }
    }

    private fun insertTombstone(db: SQLiteDatabase, tombstone: SensorEventRecord?) {
        val block = listOf(tombstone ?: return)
        val sealed = seal(block) ?: return
        if (cachedTotalBytes + sealed.size <= maxBytes) insertBlock(db, block, sealed)
    }

    private fun insertBlock(db: SQLiteDatabase, block: List<SensorEventRecord>, sealed: ByteArray): Boolean {
        val first = block[0]
        val cv = ContentValues().apply {
            put("event_id", first.eventId)
            put("session_id", first.sessionId)
            put("signal_name", if (block.size == 1) first.signalName else "motion_block")
            put("priority_rank", first.priorityTier.rank)
            put("event_timestamp_ms", block.minOf { it.eventTime.toEpochMilli() })
            put("end_timestamp_ms", block.maxOf { it.eventTime.toEpochMilli() })
            put("payload_json", "")
            put("payload_enc", sealed)
            put("event_count", block.size)
            put("byte_size", sealed.size.toLong())
            put("state", "PENDING")
            putNull("batch_id")
            put("created_at_ms", System.currentTimeMillis())
        }
        val rowId = db.insertWithOnConflict("events", null, cv, SQLiteDatabase.CONFLICT_IGNORE)
        if (rowId == -1L) return false
        cachedTotalBytes += sealed.size
        return true
    }

    private fun persistDropTrackerMeta(db: SQLiteDatabase) {
        val snap = tracker.peekSnapshot()
        putMeta(db, "total_dropped", snap.totalDropped.toString())
        val reasonObj = JSONObject()
        snap.droppedByReason.forEach { (k, v) -> reasonObj.put(k, v) }
        putMeta(db, "dropped_by_reason", reasonObj.toString())
    }

    private class Victim(val seq: Long, val bytes: Long, val startMs: Long, val endMs: Long, val events: Int)

    private fun evictLocked(db: SQLiteDatabase, bytesToFreeInitial: Long, fallbackSessionId: String) {
        var remaining = bytesToFreeInitial
        // 1. Delete ACKED then DEAD_LETTER events oldest-first.
        for (evictState in listOf("ACKED", "DEAD_LETTER")) {
            val freed = deleteByStateOrder(db, evictState, priorityRank = null, targetFree = remaining)
            cachedTotalBytes = (cachedTotalBytes - freed).coerceAtLeast(0L)
            remaining -= freed
            if (remaining <= 0L) return
        }

        // 2. Delete PENDING HIGH_RATE_IMU (rank 1), then STANDARD (rank 2). Never evict CRITICAL (rank 3).
        // Reserve ~768B headroom for the drop_report tombstone so totalBytes remains <= maxBytes.
        remaining += 768L
        var droppedCount = 0
        var minTs = Long.MAX_VALUE
        var maxTs = Long.MIN_VALUE
        var victimSessionId: String? = null
        for (rank in listOf(1, 2)) {
            if (remaining <= 0L) break
            val victims = ArrayList<Victim>()
            db.rawQuery(
                "SELECT seq, byte_size, event_timestamp_ms, COALESCE(end_timestamp_ms, event_timestamp_ms), event_count, session_id FROM events WHERE state='PENDING' AND priority_rank=? ORDER BY seq ASC",
                arrayOf(rank.toString()),
            ).use { cur ->
                var acc = 0L
                while (cur.moveToNext() && acc < remaining) {
                    val v = Victim(cur.getLong(0), cur.getLong(1), cur.getLong(2), cur.getLong(3), cur.getInt(4))
                    if (victimSessionId == null) victimSessionId = cur.getString(5)
                    victims.add(v)
                    acc += v.bytes
                }
            }
            if (victims.isNotEmpty()) {
                val maxSeq = victims.last().seq
                db.delete("events", "state='PENDING' AND priority_rank=? AND seq<=?", arrayOf(rank.toString(), maxSeq.toString()))
                for (v in victims) {
                    cachedTotalBytes = (cachedTotalBytes - v.bytes).coerceAtLeast(0L)
                    remaining -= v.bytes
                    droppedCount += v.events
                    minTs = minOf(minTs, v.startMs)
                    maxTs = maxOf(maxTs, v.endMs)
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
            persistDropTrackerMeta(db)
            insertTombstone(db, tombstone)
        }
    }

    private fun deleteByStateOrder(db: SQLiteDatabase, state: String, priorityRank: Int?, targetFree: Long): Long {
        var freed = 0L
        var maxSeq = -1L
        val sql = if (priorityRank == null) {
            "SELECT seq, byte_size FROM events WHERE state=? ORDER BY seq ASC"
        } else {
            "SELECT seq, byte_size FROM events WHERE state=? AND priority_rank=? ORDER BY seq ASC"
        }
        val args = if (priorityRank == null) arrayOf(state) else arrayOf(state, priorityRank.toString())
        db.rawQuery(sql, args).use { cur ->
            while (cur.moveToNext() && freed < targetFree) {
                maxSeq = cur.getLong(0)
                freed += cur.getLong(1)
            }
        }
        if (maxSeq >= 0) {
            if (priorityRank == null) {
                db.delete("events", "state=? AND seq<=?", arrayOf(state, maxSeq.toString()))
            } else {
                db.delete("events", "state=? AND priority_rank=? AND seq<=?", arrayOf(state, priorityRank.toString(), maxSeq.toString()))
            }
        }
        return freed
    }

    override fun leaseNextBatch(maxEvents: Int, maxBytes: Long): LeasedBatch? = synchronized(lock) {
        val db = writableDatabase
        db.beginTransaction()
        try {
            var targetSession: String? = null
            db.rawQuery("SELECT session_id FROM events WHERE state='PENDING' ORDER BY seq ASC LIMIT 1", null).use { c ->
                if (c.moveToFirst()) targetSession = c.getString(0)
            }
            val session = targetSession ?: return null
            val seqs = ArrayList<Long>()
            val unreadable = ArrayList<Long>()
            val events = ArrayList<JSONObject>()
            var accBytes = 0L
            db.rawQuery(
                "SELECT seq, payload_json, payload_enc FROM events WHERE state='PENDING' AND session_id=? ORDER BY seq ASC LIMIT ?",
                arrayOf(session, maxEvents.toString()),
            ).use { cur ->
                while (cur.moveToNext()) {
                    val seq = cur.getLong(0)
                    val row = open(cur.getString(1), if (cur.isNull(2)) null else cur.getBlob(2))
                    if (row == null) {
                        unreadable.add(seq)
                        continue
                    }
                    // The limit is on what is sent, which is not compressed yet.
                    val sz = row.sumOf { it.toString().length.toLong() }
                    if (events.isNotEmpty() && (events.size + row.size > maxEvents || accBytes + sz > maxBytes)) break
                    seqs.add(seq)
                    events.addAll(row)
                    accBytes += sz
                    if (events.size >= maxEvents) break
                }
            }
            // Set aside, or they would block the queue for good.
            for (seq in unreadable) {
                db.execSQL("UPDATE events SET state='DEAD_LETTER' WHERE seq=?", arrayOf<Any>(seq))
            }
            if (seqs.isEmpty()) {
                db.setTransactionSuccessful()
                return null
            }
            val bId = UUID.randomUUID().toString()
            val nextSeq = getMetaLong(db, "batch_seq", 0L) + 1L
            putMeta(db, "batch_seq", nextSeq.toString())
            val cv = ContentValues().apply {
                put("state", "IN_FLIGHT")
                put("batch_id", bId)
            }
            for (chunk in seqs.chunked(200)) {
                val placeholders = chunk.joinToString(",") { "?" }
                db.update("events", cv, "seq IN ($placeholders)", chunk.map { it.toString() }.toTypedArray())
            }
            db.setTransactionSuccessful()
            LeasedBatch(batchId = bId, batchSeq = nextSeq, sessionId = session, events = events)
        } finally {
            db.endTransaction()
        }
    }

    override fun markBatchResult(batchId: String, ackedIds: Collection<String>, rejectedIds: Collection<String>) = synchronized(lock) {
        val db = writableDatabase
        db.beginTransaction()
        try {
            val acked = ackedIds.toSet()
            val done = acked + rejectedIds
            // Collected first: changing rows while reading them can make the cursor skip some.
            val results = ArrayList<Pair<Long, String>>()
            db.rawQuery(
                "SELECT seq, event_id, event_count, payload_json, payload_enc FROM events WHERE batch_id=? AND state='IN_FLIGHT'",
                arrayOf(batchId),
            ).use { cur ->
                while (cur.moveToNext()) {
                    val ids = if (cur.getInt(2) == 1) {
                        listOf(cur.getString(1))
                    } else {
                        open(cur.getString(3), cur.getBlob(4)).orEmpty().map { it.getString("event_id") }
                    }
                    // A block is sent again whole if any of its events got no answer; the hub ignores repeats.
                    val state = when {
                        ids.any { it !in done } -> "PENDING"
                        ids.any { it in acked } -> "ACKED"
                        else -> "DEAD_LETTER"
                    }
                    results.add(cur.getLong(0) to state)
                }
            }
            for ((seq, state) in results) {
                val cv = ContentValues().apply {
                    put("state", state)
                    if (state == "PENDING") putNull("batch_id")
                }
                db.update("events", cv, "seq=?", arrayOf(seq.toString()))
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    override fun requeueBatch(batchId: String) = synchronized(lock) {
        val cv = ContentValues().apply {
            put("state", "PENDING")
            putNull("batch_id")
        }
        writableDatabase.update("events", cv, "batch_id=? AND state='IN_FLIGHT'", arrayOf(batchId))
        Unit
    }

    override fun requeueStaleInFlight() = synchronized(lock) {
        val cv = ContentValues().apply {
            put("state", "PENDING")
            putNull("batch_id")
        }
        writableDatabase.update("events", cv, "state='IN_FLIGHT'", null)
        Unit
    }

    override fun pendingAfter(afterSeq: Long, limit: Int): List<PendingEvent> = synchronized(lock) {
        val out = ArrayList<PendingEvent>()
        var after = afterSeq
        var rows: Int
        do {
            rows = 0
            readableDatabase.rawQuery(
                // The unary plus keeps SQLite on the seq order instead of sorting the state index for every page.
                "SELECT seq, payload_json, payload_enc FROM events WHERE seq > ? AND +state IN ('PENDING', 'IN_FLIGHT') ORDER BY seq ASC LIMIT ?",
                arrayOf(after.toString(), ROWS_PER_READ.toString()),
            ).use { cur ->
                while (out.size < limit && cur.moveToNext()) {
                    rows++
                    after = cur.getLong(0)
                    open(cur.getString(1), if (cur.isNull(2)) null else cur.getBlob(2)).orEmpty()
                        .mapTo(out) { PendingEvent(after, it) }
                }
            }
            // Unreadable rows add nothing, so a short result alone does not mean the end.
        } while (out.size < limit && rows == ROWS_PER_READ)
        out
    }

    override fun stats(): QueueStats = synchronized(lock) {
        val db = readableDatabase
        var pending = 0
        var inFlight = 0
        var acked = 0
        var dead = 0
        // Counts come from an index alone. Summing byte_size here would read the whole queue
        // (up to 150 MB), and this runs on the main thread.
        db.rawQuery("SELECT state, SUM(event_count) FROM events GROUP BY state", null).use { cur ->
            while (cur.moveToNext()) {
                val st = cur.getString(0)
                val cnt = cur.getInt(1)
                when (st) {
                    "PENDING" -> pending = cnt
                    "IN_FLIGHT" -> inFlight = cnt
                    "ACKED" -> acked = cnt
                    "DEAD_LETTER" -> dead = cnt
                }
            }
        }
        QueueStats(pending, inFlight, acked, dead, cachedTotalBytes, tracker.peekSnapshot().totalDropped)
    }

    override fun nextBatchSeq(): Long = synchronized(lock) {
        val db = writableDatabase
        val next = getMetaLong(db, "batch_seq", 0L) + 1L
        putMeta(db, "batch_seq", next.toString())
        next
    }

    override fun dropTracker(): DropTracker = tracker

    private fun queryTotalBytes(db: SQLiteDatabase): Long {
        db.rawQuery("SELECT COALESCE(SUM(byte_size), 0) FROM events", null).use { cur ->
            return if (cur.moveToFirst()) cur.getLong(0) else 0L
        }
    }

    private fun getMetaLong(db: SQLiteDatabase, key: String, defaultVal: Long): Long =
        getMetaString(db, key, defaultVal.toString()).toLongOrNull() ?: defaultVal

    private fun getMetaString(db: SQLiteDatabase, key: String, defaultVal: String): String {
        db.rawQuery("SELECT v FROM meta_kv WHERE k=?", arrayOf(key)).use { cur ->
            return if (cur.moveToFirst()) cur.getString(0) else defaultVal
        }
    }

    private fun putMeta(db: SQLiteDatabase, key: String, value: String) {
        val cv = ContentValues().apply {
            put("k", key)
            put("v", value)
        }
        db.insertWithOnConflict("meta_kv", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    companion object {
        private const val TAG = "PrismQueue"
        private const val ROWS_PER_READ = 100

        /** Default WAL budget before priority eviction kicks in. */
        const val DEFAULT_MAX_BYTES: Long = 150L * 1024L * 1024L
    }
}
