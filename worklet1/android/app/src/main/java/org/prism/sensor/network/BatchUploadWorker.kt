package org.prism.sensor.network

import android.util.Log
import org.prism.sensor.R
import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.prism.sensor.SensorAppContainer
import org.prism.sensor.model.BatchEnvelopeBuilder
import java.util.concurrent.TimeUnit

class BatchUploadWorker(
    appContext: Context,
    params: WorkerParameters,
) : CoroutineWorker(appContext, params) {

    /** The periodic and immediate jobs can overlap; a second run would requeue and resend the first one's batch. */
    override suspend fun doWork(): Result = uploadLock.withLock { upload() }

    private fun upload(): Result {
        val container = SensorAppContainer.get(applicationContext)
        if (!container.consentStore.mayCollect) return Result.success()
        val config = container.pairingStore.load() ?: return Result.success()
        val store = container.store
        store.requeueStaleInFlight()

        val outcome = { text: Int -> container.recordSyncOutcome(applicationContext.getString(text)) }
        var batches = 0
        var windowDrops = 0
        val end = uploadQueue(
            store,
            // The switch can be turned off, or the hub disconnected or changed, while a run is in progress.
            // WorkManager stops a run after 10 minutes; the next one goes on from there.
            keepGoing = { !isStopped && container.consentStore.mayCollect && container.pairingStore.load() == config },
            onResult = { batch, result ->
                when (result) {
                    is BatchUploadResult.Accepted -> {
                        store.dropTracker().consumeWindowDrops(windowDrops)
                        outcome(R.string.sync_ok)
                    }
                    is BatchUploadResult.RejectedClientError -> {
                        Log.w(TAG, "Batch ${batch.batchSeq} dead-lettered (${result.code}): ${result.detail}")
                        outcome(R.string.sync_rejected)
                    }
                    is BatchUploadResult.Unauthorized -> {
                        Log.w(TAG, "Upload unauthorized (${result.code}): ${result.detail}")
                        outcome(R.string.sync_unauthorized)
                    }
                    is BatchUploadResult.TransientError -> {
                        Log.w(TAG, "Transient upload error (${result.code}): ${result.detail}")
                        outcome(R.string.sync_retry)
                    }
                }
                if (++batches % BATCHES_PER_REFRESH == 0) container.refreshState()
            },
        ) { batch ->
            val drops = store.dropTracker().peekSnapshot()
            windowDrops = drops.windowDroppedCount
            container.httpClient.uploadBatch(
                config,
                BatchEnvelopeBuilder.build(
                    batchId = batch.batchId,
                    batchSeq = batch.batchSeq,
                    deviceRef = config.deviceRef,
                    sessionId = batch.sessionId,
                    sentAtUnixMs = System.currentTimeMillis(),
                    clockAnchor = container.clockAnchor.currentSnapshot(),
                    pseudonymMode = container.privacyFilter.mode,
                    availabilitySnapshot = container.availability.snapshot(),
                    dropStats = drops,
                    eventsJson = batch.events,
                ),
            )
        }

        container.refreshState()
        return when (end) {
            UploadEnd.DONE -> Result.success()
            UploadEnd.RETRY -> Result.retry()
            UploadEnd.UNAUTHORIZED -> Result.failure()
        }
    }

    companion object {
        private const val TAG = "PrismUpload"
        private const val BATCHES_PER_REFRESH = 20
        private val uploadLock = Mutex()
    }
}

object UploadScheduler {
    private const val PERIODIC_WORK_NAME = "prism_periodic_batch_upload"
    private const val IMMEDIATE_WORK_NAME = "prism_immediate_batch_upload"

    fun schedulePeriodic(context: Context) {
        val constraints = Constraints.Builder()
            .setRequiredNetworkType(NetworkType.CONNECTED)
            .build()
        val req = PeriodicWorkRequestBuilder<BatchUploadWorker>(15, TimeUnit.MINUTES)
            .setConstraints(constraints)
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 30, TimeUnit.SECONDS)
            .build()
        WorkManager.getInstance(context.applicationContext)
            .enqueueUniquePeriodicWork(PERIODIC_WORK_NAME, ExistingPeriodicWorkPolicy.KEEP, req)
    }

    fun cancel(context: Context) {
        val work = WorkManager.getInstance(context.applicationContext)
        work.cancelUniqueWork(PERIODIC_WORK_NAME)
        work.cancelUniqueWork(IMMEDIATE_WORK_NAME)
    }

    fun enqueueImmediate(context: Context) {
        val constraints = Constraints.Builder()
            .setRequiredNetworkType(NetworkType.CONNECTED)
            .build()
        val req = OneTimeWorkRequestBuilder<BatchUploadWorker>()
            .setConstraints(constraints)
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 15, TimeUnit.SECONDS)
            .build()
        WorkManager.getInstance(context.applicationContext)
            .enqueueUniqueWork(IMMEDIATE_WORK_NAME, ExistingWorkPolicy.KEEP, req)
    }
}
