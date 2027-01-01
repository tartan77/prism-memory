package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Test
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.network.BatchUploadResult
import org.prism.sensor.network.MAX_REJECTED_PER_RUN
import org.prism.sensor.network.UploadEnd
import org.prism.sensor.network.uploadQueue
import org.prism.sensor.storage.InMemoryPriorityStore
import org.prism.sensor.storage.LeasedBatch
import java.io.IOException
import java.time.Instant

class QueueUploaderTest {
    private val store = InMemoryPriorityStore()
    private var sent = 0

    private fun queue(events: Int) = store.appendBatch(
        List(events) { SensorEventRecord(sessionId = "s", signalName = "battery_level", eventTime = Instant.EPOCH, value = it, unit = "percent") },
    )

    private fun ids(batch: LeasedBatch) = batch.events.map { it.getString("event_id") }

    private fun accepted(batch: LeasedBatch, ids: List<String> = ids(batch)) =
        BatchUploadResult.Accepted(batch.batchId, ids, emptyList(), emptyList())

    private fun upload(keepGoing: () -> Boolean = { true }, answer: (LeasedBatch) -> BatchUploadResult) =
        uploadQueue(store, keepGoing) { sent++; answer(it) }

    @Test
    fun `sends everything, beyond the old limit of 20 batches`() {
        queue(12_300)
        assertEquals(UploadEnd.DONE, upload { accepted(it) })
        assertEquals(25, sent)
        assertEquals(0, store.stats().pendingCount)
        assertEquals(12_300, store.stats().ackedCount)
    }

    @Test
    fun `stops between batches when told to`() {
        queue(2_000)
        assertEquals(UploadEnd.DONE, upload({ sent < 2 }) { accepted(it) })
        assertEquals(1_000, store.stats().pendingCount)
        assertEquals(0, store.stats().inFlightCount)
    }

    @Test
    fun `events the hub does not answer are kept and not sent in a loop`() {
        queue(700)
        assertEquals(UploadEnd.RETRY, upload { accepted(it, ids(it).drop(1)) })
        assertEquals(1, sent)
        assertEquals(201, store.stats().pendingCount)
    }

    @Test
    fun `a hub that refuses everything does not empty the queue`() {
        queue(15_000)
        assertEquals(UploadEnd.DONE, upload { BatchUploadResult.RejectedClientError(400, "") })
        assertEquals(MAX_REJECTED_PER_RUN, sent)
        assertEquals(5_000, store.stats().pendingCount)
    }

    @Test
    fun `nothing is lost when the hub is away or the pairing is no longer valid`() {
        queue(600)
        assertEquals(UploadEnd.RETRY, upload { throw IOException("no route") })
        assertEquals(UploadEnd.RETRY, upload { BatchUploadResult.TransientError(503, "") })
        assertEquals(UploadEnd.UNAUTHORIZED, upload { BatchUploadResult.Unauthorized(401, "") })
        assertEquals(3, sent)
        assertEquals(600, store.stats().pendingCount)
    }
}
