package org.prism.sensor

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.clock.ClockAnchor
import org.prism.sensor.export.BatchExporter
import org.prism.sensor.model.INGEST_SCHEMA_VERSION
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SelfReportInput
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.storage.InMemoryPriorityStore
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.time.Instant
import java.util.zip.GZIPInputStream

class PriorityStoreAndExportTest {

    @Test
    fun priorityEvictionProtectsCriticalRecordsAndEmitsDropReportInSession() {
        val store = InMemoryPriorityStore(maxBytes = 4_500L)
        val ts = Instant.parse("2026-12-14T10:00:00Z")

        val selfReport = SensorEventRecord(
            sessionId = "sess-flood",
            signalName = "self_report",
            eventTime = ts,
            value = SelfReportInput(4, 3, 2, "focused_work", "alone").toValueMap(),
            unit = "structured_report",
            sourceType = "self_report",
            priorityTier = PriorityTier.CRITICAL,
        )
        assertTrue(store.append(selfReport))

        // Flood high-rate IMU events beyond 4.5 KB byte cap.
        for (i in 0 until 80) {
            store.append(
                SensorEventRecord(
                    sessionId = "sess-flood",
                    signalName = "accelerometer",
                    eventTime = ts.plusMillis(i * 50L),
                    value = listOf(0.1, 0.2, 9.81),
                    unit = "m/s^2",
                    samplingRateHz = 20.0,
                    priorityTier = PriorityTier.HIGH_RATE_IMU,
                )
            )
        }

        val stats = store.stats()
        assertTrue("Store must respect byte cap (got ${stats.totalBytes})", stats.totalBytes <= 4_500L)
        assertTrue("Drops must be tracked when byte cap is exceeded", stats.totalDropped > 0)

        val pending = store.snapshotPending(limit = 500)
        val signalNames = pending.map { it.getString("signal_name") }.toSet()
        assertTrue("CRITICAL self_report must survive IMU eviction", "self_report" in signalNames)
        assertTrue("drop_report tombstone must be emitted", "drop_report" in signalNames)

        val dropObj = pending.first { it.getString("signal_name") == "drop_report" }
        assertEquals("sess-flood", dropObj.getString("session_id"))
        assertTrue(dropObj.getJSONObject("value").getInt("dropped_count") > 0)
    }

    @Test
    fun leaseAckDeadLetterAndExportGzipJsonlRoundTrip() {
        val store = InMemoryPriorityStore(maxBytes = 512_000L)
        val ts = Instant.parse("2026-12-14T10:00:00Z")
        val e1 = SensorEventRecord("sess-exp", "accelerometer", ts, listOf(0.0, 0.0, 9.81), "m/s^2")
        val e2 = SensorEventRecord("sess-exp", "screen_state", ts.plusSeconds(1), true, "boolean")
        val e3 = SensorEventRecord("sess-exp", "battery_level", ts.plusSeconds(2), 85.0, "percent")
        store.append(e1)
        store.append(e2)
        store.append(e3)

        // Lease 2 events, ack e1, dead-letter e2, leave e3 pending.
        val leased = store.leaseNextBatch(maxEvents = 2)
        assertNotNull(leased)
        assertEquals(2, leased!!.events.size)
        store.markBatchResult(leased.batchId, ackedIds = listOf(e1.eventId), rejectedIds = listOf(e2.eventId))

        val stats = store.stats()
        assertEquals(1, stats.ackedCount)
        assertEquals(1, stats.deadLetterCount)
        assertEquals(1, stats.pendingCount)

        // Export remaining pending events to gzipped JSONL.
        val avail = AvailabilityManager().apply {
            update(SignalAvailability("battery_level", "available", "not_required"))
        }
        val exporter = BatchExporter(store, avail, ClockAnchor(), "dev_test_01")
        val baos = ByteArrayOutputStream()
        val exportRes = exporter.exportToStream(baos, gzip = true)
        assertEquals(1, exportRes.batchCount)
        assertEquals(1, exportRes.eventCount)

        val decompressed = GZIPInputStream(ByteArrayInputStream(baos.toByteArray())).bufferedReader().readText().trim()
        val envelope = JSONObject(decompressed)
        assertEquals(INGEST_SCHEMA_VERSION, envelope.getString("schema_version"))
        assertEquals("dev_test_01", envelope.getString("device_ref"))
        assertEquals("sess-exp", envelope.getString("session_id"))
        assertTrue(envelope.getJSONObject("privacy_policy").getBoolean("raw_text_stripped"))
        assertEquals(1, envelope.getJSONArray("events").length())
        assertEquals(e3.eventId, envelope.getJSONArray("events").getJSONObject(0).getString("event_id"))
    }

    @Test
    fun multiChunkExportDoesNotMultiplyWindowDropsAndConsumePreservesConcurrentDrops() {
        val tracker = org.prism.sensor.storage.DropTracker()
        val store = InMemoryPriorityStore(maxBytes = 512_000L, tracker = tracker, sourceDeviceId = "dev_test_02")
        val ts = Instant.parse("2026-12-14T10:00:00Z")

        val tombstone = tracker.recordDrops("buffer_cap_eviction", 5, ts.toEpochMilli(), ts.toEpochMilli(), "sess-multi", "dev_test_02")
        assertNotNull(tombstone)
        assertEquals("dev_test_02", tombstone!!.sourceDeviceId)
        store.append(tombstone)

        val batch = (1..5).map { idx ->
            SensorEventRecord("sess-multi", "screen_state", ts.plusSeconds(idx.toLong()), idx % 2 == 0, "boolean")
        }
        assertEquals(5, store.appendBatch(batch))

        val exporter = BatchExporter(store, AvailabilityManager(), ClockAnchor(), "dev_test_02")
        val baos = ByteArrayOutputStream()
        val res = exporter.exportToStream(baos, gzip = true, chunkSize = 2)
        assertEquals(3, res.batchCount)
        assertEquals(6, res.eventCount)

        val lines = GZIPInputStream(ByteArrayInputStream(baos.toByteArray())).bufferedReader().readLines()
        assertEquals(3, lines.size)
        val chunkDrops = lines.map { JSONObject(it).getJSONObject("drop_stats").getInt("window_dropped_count") }
        assertEquals(listOf(5, 0, 0), chunkDrops)

        // Concurrent drop while upload is in-flight must survive consumeWindowDrops(5).
        val snapBefore = tracker.peekSnapshot()
        assertEquals(5, snapBefore.windowDroppedCount)
        tracker.recordDrops("buffer_cap_eviction", 3, ts.toEpochMilli(), ts.plusSeconds(10).toEpochMilli(), "sess-multi", "dev_test_02")
        tracker.consumeWindowDrops(snapBefore.windowDroppedCount)
        assertEquals(3, tracker.peekSnapshot().windowDroppedCount)
        assertEquals(8L, tracker.peekSnapshot().totalDropped)
    }

    @Test
    fun exportWritesEveryPendingEventAcrossPages() {
        val store = InMemoryPriorityStore()
        val ts = Instant.parse("2026-12-14T10:00:00Z")
        val total = BatchExporter.PAGE_SIZE * 2 + 1
        store.appendBatch((0 until total).map {
            SensorEventRecord("sess-${it % 2}", "screen_state", ts.plusMillis(it.toLong()), true, "boolean")
        })
        val baos = ByteArrayOutputStream()
        val res = BatchExporter(store, AvailabilityManager(), ClockAnchor(), "dev_test_03").exportToStream(baos)
        assertEquals(total, res.eventCount)
        val ids = GZIPInputStream(ByteArrayInputStream(baos.toByteArray())).bufferedReader().readLines().flatMap { line ->
            val events = JSONObject(line).getJSONArray("events")
            (0 until events.length()).map { events.getJSONObject(it).getString("event_id") }
        }
        assertEquals(total, ids.toSet().size)
    }

    @Test
    fun strictCapDropsIncomingLowPriorityInsteadOfOverflowingCriticalQueue() {
        val store = InMemoryPriorityStore(maxBytes = 1_500L, sourceDeviceId = "dev_cap")
        val ts = Instant.parse("2026-12-14T10:00:00Z")
        // Fill most of the 1500B cap with CRITICAL self_report records.
        for (i in 0 until 3) {
            store.append(
                SensorEventRecord(
                    sessionId = "sess-cap",
                    signalName = "self_report",
                    eventTime = ts.plusSeconds(i.toLong()),
                    value = SelfReportInput(3, 3, 3, "resting", "alone").toValueMap(),
                    unit = "structured_report",
                    sourceType = "self_report",
                    priorityTier = PriorityTier.CRITICAL,
                )
            )
        }
        val accepted = store.append(
            SensorEventRecord(
                sessionId = "sess-cap",
                signalName = "accelerometer",
                eventTime = ts.plusSeconds(10),
                value = listOf(0.0, 0.0, 9.81),
                unit = "m/s^2",
                priorityTier = PriorityTier.HIGH_RATE_IMU,
            )
        )
        assertEquals(false, accepted)
        assertTrue(store.stats().totalDropped >= 1L)
    }
}
