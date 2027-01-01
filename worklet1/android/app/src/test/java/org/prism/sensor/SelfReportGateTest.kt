package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.storage.InMemoryPriorityStore

class SelfReportGateTest {
    private val store = InMemoryPriorityStore()
    private val record = SensorEventRecord(sessionId = "s", signalName = "self_report", eventTime = java.time.Instant.EPOCH, value = 1, unit = "structured_report")

    @Test
    fun `check-in is not queued while collection is off`() {
        assertNull(appendIfAllowed(mayCollect = false, store = store) { record })
        assertEquals(0, store.stats().pendingCount)
    }

    @Test
    fun `check-in is queued while collection is on`() {
        assertEquals(record, appendIfAllowed(mayCollect = true, store = store) { record })
        assertEquals(1, store.stats().pendingCount)
    }
}
