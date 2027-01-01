package org.prism.sensor.network

import org.prism.sensor.storage.LeasedBatch
import org.prism.sensor.storage.LocalEventStore

enum class UploadEnd { DONE, RETRY, UNAUTHORIZED }

/** Rejected batches are given up for good, so a hub that refuses everything must not get the whole queue. */
const val MAX_REJECTED_PER_RUN = 20

/**
 * Sends batches until the queue is empty, [keepGoing] turns false or the hub stops accepting them.
 * [keepGoing] is asked before every batch, as emptying a long queue can take minutes.
 */
fun uploadQueue(
    store: LocalEventStore,
    keepGoing: () -> Boolean,
    onResult: (LeasedBatch, BatchUploadResult) -> Unit = { _, _ -> },
    send: (LeasedBatch) -> BatchUploadResult,
): UploadEnd {
    var rejected = 0
    while (keepGoing()) {
        val batch = store.leaseNextBatch(maxEvents = 500, maxBytes = 512 * 1024) ?: return UploadEnd.DONE
        val result = try {
            send(batch)
        } catch (t: Throwable) {
            BatchUploadResult.TransientError(0, t.toString())
        }
        val ids = batch.events.mapNotNull { it.optString("event_id", "").takeIf(String::isNotEmpty) }
        val end = when (result) {
            is BatchUploadResult.Accepted -> {
                val acked = result.ackedEventIds + result.duplicateEventIds
                store.markBatchResult(batch.batchId, acked, result.rejectedEventIds)
                // Events without an answer are queued again: going on now would send them forever.
                val answered = acked.toSet() + result.rejectedEventIds
                if (answered.containsAll(ids)) null else UploadEnd.RETRY
            }

            is BatchUploadResult.RejectedClientError -> {
                // Dead-letter poison payloads so they do not block valid queued telemetry.
                store.markBatchResult(batch.batchId, emptyList(), ids)
                if (++rejected < MAX_REJECTED_PER_RUN) null else UploadEnd.DONE
            }

            is BatchUploadResult.Unauthorized -> {
                store.requeueBatch(batch.batchId)
                UploadEnd.UNAUTHORIZED
            }

            is BatchUploadResult.TransientError -> {
                store.requeueBatch(batch.batchId)
                UploadEnd.RETRY
            }
        }
        onResult(batch, result)
        if (end != null) return end
    }
    return UploadEnd.DONE
}
