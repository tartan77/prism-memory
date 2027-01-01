package org.prism.sensor.storage

import org.json.JSONObject
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import java.io.ByteArrayOutputStream
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream

/**
 * Splits [records] into groups that are stored as one row each, in order. Motion readings are almost identical
 * text, so they compress far better together. Every other event stays alone: its row is unique by event ID,
 * and it is uploaded, evicted and rejected on its own.
 */
fun blocksOf(records: List<SensorEventRecord>): List<List<SensorEventRecord>> {
    val blocks = ArrayList<MutableList<SensorEventRecord>>()
    for (r in records) {
        val last = blocks.lastOrNull()
        val joins = last != null && last.size < MAX_BLOCK_EVENTS &&
            r.priorityTier == PriorityTier.HIGH_RATE_IMU && last[0].priorityTier == PriorityTier.HIGH_RATE_IMU &&
            r.sessionId == last[0].sessionId
        if (joins) last.add(r) else blocks.add(mutableListOf(r))
    }
    return blocks
}

/** One JSON object per line, gzipped. JSON escapes line breaks, so a line is always a whole event. */
fun packEvents(events: List<String>): ByteArray {
    val out = ByteArrayOutputStream()
    GZIPOutputStream(out).use { it.write(events.joinToString("\n").toByteArray(Charsets.UTF_8)) }
    return out.toByteArray()
}

fun unpackEvents(packed: ByteArray): List<JSONObject> =
    GZIPInputStream(packed.inputStream()).bufferedReader(Charsets.UTF_8).useLines { lines -> lines.map(::JSONObject).toList() }

/** Two full blocks fill one upload batch. */
const val MAX_BLOCK_EVENTS = 250
