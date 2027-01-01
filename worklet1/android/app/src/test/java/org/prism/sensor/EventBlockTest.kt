package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.storage.blocksOf
import org.prism.sensor.storage.packEvents
import org.prism.sensor.storage.unpackEvents
import java.time.Instant

class EventBlockTest {
    private fun event(signal: String, i: Int = 0, session: String = "s1", value: Any = listOf(0.1, i * 0.01, 9.8)) =
        SensorEventRecord(session, signal, Instant.ofEpochMilli(1_000L + i * 50), value, "u")

    @Test
    fun `only motion readings of one session share a block, up to the limit and in order`() {
        val records = (0 until 260).map { event(if (it % 2 == 0) "accelerometer" else "gyroscope", it) } +
            event("call_event") + event("call_event") +
            event("accelerometer", 300) + event("accelerometer", 301, session = "s2")
        val blocks = blocksOf(records)
        assertEquals(listOf(250, 10, 1, 1, 1, 1), blocks.map { it.size })
        assertEquals(records, blocks.flatten())
        assertTrue(blocksOf(emptyList()).isEmpty())
    }

    @Test
    fun `packing is lossless, including line breaks and other scripts, and much smaller`() {
        val events = (0 until 250).map { event("accelerometer", it).toJson().toString() } +
            event("note", value = "line one\nline two\r\u2028 \u0928\u092e\u0938\u094d\u0924\u0947 \ud83d\ude42").toJson().toString()
        val packed = packEvents(events)
        assertEquals(events, unpackEvents(packed).map { it.toString() })
        assertTrue("got ${packed.size}", packed.size * 5 < events.sumOf { it.length })
    }
}
