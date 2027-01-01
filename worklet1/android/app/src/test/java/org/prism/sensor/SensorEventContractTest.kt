package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import org.prism.sensor.model.INGEST_SCHEMA_VERSION
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SelfReportInput
import org.prism.sensor.model.SensorEventRecord
import java.time.Instant

class SensorEventContractTest {

    @Test
    fun validatesSelfReportBoundsAndEmitsIngestSchemaFields() {
        val sr = SelfReportInput(5, 4, 2, "focused_work", "alone")
        val rec = SensorEventRecord(
            sessionId = "sess-1",
            signalName = "self_report",
            eventTime = Instant.parse("2026-12-14T10:00:00Z"),
            value = sr.toValueMap(),
            unit = "structured_report",
            sourceType = "self_report",
            sourceDeviceId = "dev_abc",
            permissionState = "not_required",
        )
        assertEquals(PriorityTier.CRITICAL, rec.priorityTier)
        val json = rec.toJson()
        assertEquals(INGEST_SCHEMA_VERSION, json.getString("schema_version"))
        assertEquals("self_report", json.getString("source_type"))
        assertEquals("dev_abc", json.getString("source_device_id"))
        assertEquals(5, json.getJSONObject("value").getInt("mood_1_5"))

        assertThrows(IllegalArgumentException::class.java) {
            SelfReportInput(6, 3, 2, "focused_work", "alone")
        }
        assertThrows(IllegalArgumentException::class.java) {
            SelfReportInput(3, 3, 2, "unknown_tag", "alone")
        }
    }
}
