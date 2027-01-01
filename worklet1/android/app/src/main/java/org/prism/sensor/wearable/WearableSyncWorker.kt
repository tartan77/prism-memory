package org.prism.sensor.wearable

import org.prism.sensor.R
import android.content.Context
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import org.prism.sensor.SensorAppContainer
import java.util.concurrent.TimeUnit

class WearableSyncWorker(
    appContext: Context,
    params: WorkerParameters,
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val container = SensorAppContainer.get(applicationContext)
        if (!container.consentStore.mayCollect) return Result.success()
        val sessionId = container.state.value.sessionId ?: "wearable_background_sync"
        val synced = container.wearableAdapter.syncChanges(sessionId)
        if (synced > 0) {
            container.recordSyncOutcome(applicationContext.getString(R.string.sync_hc_done))
        }
        container.refreshState()
        return Result.success()
    }

    companion object {
        private const val WORK_NAME = "prism_health_connect_periodic_sync"

        fun cancel(context: Context) {
            WorkManager.getInstance(context.applicationContext).cancelUniqueWork(WORK_NAME)
        }

        fun schedule(context: Context) {
            val req = PeriodicWorkRequestBuilder<WearableSyncWorker>(30, TimeUnit.MINUTES)
                .setConstraints(Constraints.Builder().build())
                .build()
            WorkManager.getInstance(context.applicationContext)
                .enqueueUniquePeriodicWork(WORK_NAME, ExistingPeriodicWorkPolicy.KEEP, req)
        }
    }
}
