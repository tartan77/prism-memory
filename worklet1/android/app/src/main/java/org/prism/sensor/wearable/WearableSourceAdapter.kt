package org.prism.sensor.wearable

import android.content.Context
import androidx.health.connect.client.HealthConnectClient
import androidx.health.connect.client.changes.UpsertionChange
import androidx.health.connect.client.permission.HealthPermission
import androidx.health.connect.client.records.HeartRateRecord
import androidx.health.connect.client.records.SleepSessionRecord
import androidx.health.connect.client.records.StepsRecord
import androidx.health.connect.client.request.ChangesTokenRequest
import androidx.health.connect.client.request.ReadRecordsRequest
import androidx.health.connect.client.time.TimeRangeFilter
import org.prism.sensor.AvailabilityManager
import org.prism.sensor.SignalAvailability
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.LocalEventStore
import java.time.Instant
import java.time.temporal.ChronoUnit

class WearableSourceAdapter(
    context: Context,
    private val store: LocalEventStore,
    private val availability: AvailabilityManager,
    private val privacyFilter: OnDevicePrivacyFilter,
) {
    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences("prism_health_connect_sync", Context.MODE_PRIVATE)

    val requiredPermissions: Set<String> = setOf(
        HealthPermission.getReadPermission(HeartRateRecord::class),
        HealthPermission.getReadPermission(SleepSessionRecord::class),
        HealthPermission.getReadPermission(StepsRecord::class),
        HealthPermission.PERMISSION_READ_HEALTH_DATA_IN_BACKGROUND,
    )

    fun sdkStatus(): Int = HealthConnectClient.getSdkStatus(appContext)

    suspend fun refreshAvailability(): Boolean {
        return when (sdkStatus()) {
            HealthConnectClient.SDK_UNAVAILABLE -> {
                markAll("not_available", "not_required", "Health Connect SDK unavailable on this device")
                false
            }
            HealthConnectClient.SDK_UNAVAILABLE_PROVIDER_UPDATE_REQUIRED -> {
                markAll("conditional", "denied", "Health Connect provider update required")
                false
            }
            else -> {
                try {
                    val client = HealthConnectClient.getOrCreate(appContext)
                    val granted = client.permissionController.getGrantedPermissions()
                    val hrOk = HealthPermission.getReadPermission(HeartRateRecord::class) in granted
                    val sleepOk = HealthPermission.getReadPermission(SleepSessionRecord::class) in granted
                    val stepsOk = HealthPermission.getReadPermission(StepsRecord::class) in granted
                    availability.update(
                        SignalAvailability(
                            "heart_rate",
                            if (hrOk) "available" else "conditional",
                            if (hrOk) "granted" else "denied",
                            if (hrOk) null else "Health Connect READ_HEART_RATE not granted",
                        )
                    )
                    availability.update(
                        SignalAvailability(
                            "sleep_summary",
                            if (sleepOk) "available" else "conditional",
                            if (sleepOk) "granted" else "denied",
                            if (sleepOk) null else "Health Connect READ_SLEEP not granted",
                        )
                    )
                    availability.update(
                        SignalAvailability(
                            "activity_summary",
                            if (stepsOk) "available" else "conditional",
                            if (stepsOk) "granted" else "denied",
                            if (stepsOk) null else "Health Connect READ_STEPS not granted",
                        )
                    )
                    hrOk || sleepOk || stepsOk
                } catch (t: Throwable) {
                    markAll("conditional", "unknown", t.message ?: "Health Connect permission query failed")
                    false
                }
            }
        }
    }

    suspend fun syncChanges(sessionId: String): Int {
        if (!refreshAvailability()) return 0
        val client = HealthConnectClient.getOrCreate(appContext)
        val granted = client.permissionController.getGrantedPermissions()
        val recordTypes = buildSet {
            if (HealthPermission.getReadPermission(HeartRateRecord::class) in granted) add(HeartRateRecord::class)
            if (HealthPermission.getReadPermission(SleepSessionRecord::class) in granted) add(SleepSessionRecord::class)
            if (HealthPermission.getReadPermission(StepsRecord::class) in granted) add(StepsRecord::class)
        }
        if (recordTypes.isEmpty()) return 0

        var token: String = prefs.getString(KEY_CHANGES_TOKEN, null).orEmpty()
        val typeNames = recordTypes.mapNotNullTo(HashSet()) { it.simpleName }
        val tokenTypes = prefs.getStringSet(KEY_TOKEN_TYPES, null).orEmpty()
        // A token only covers the types it was created for, so permissions granted or revoked later need a new one.
        if (token.isBlank() || tokenTypes != typeNames) {
            token = client.getChangesToken(ChangesTokenRequest(recordTypes = recordTypes))
            prefs.edit().putString(KEY_CHANGES_TOKEN, token).putStringSet(KEY_TOKEN_TYPES, typeNames).apply()
            // Read the last 24h once for the new types so already-synced wearable summaries arrive immediately.
            return backfillRecent(client, sessionId, recordTypes.filterTo(HashSet()) { it.simpleName !in tokenTypes })
        }

        var count = 0
        var hasMore = true
        while (hasMore) {
            val response = client.getChanges(token)
            if (response.changesTokenExpired) {
                token = client.getChangesToken(ChangesTokenRequest(recordTypes = recordTypes))
                prefs.edit().putString(KEY_CHANGES_TOKEN, token).apply()
                return count + backfillRecent(client, sessionId, recordTypes)
            }
            for (change in response.changes) {
                if (change is UpsertionChange) {
                    count += emitRecord(sessionId, change.record)
                }
            }
            token = response.nextChangesToken
            prefs.edit().putString(KEY_CHANGES_TOKEN, token).apply()
            hasMore = response.hasMore
        }
        return count
    }

    private suspend fun backfillRecent(
        client: HealthConnectClient,
        sessionId: String,
        recordTypes: Set<kotlin.reflect.KClass<out androidx.health.connect.client.records.Record>>,
    ): Int {
        val end = Instant.now()
        val start = end.minus(24, ChronoUnit.HOURS)
        val filter = TimeRangeFilter.between(start, end)
        var count = 0
        if (HeartRateRecord::class in recordTypes) {
            val res = client.readRecords(ReadRecordsRequest(HeartRateRecord::class, timeRangeFilter = filter))
            for (rec in res.records) count += emitRecord(sessionId, rec)
        }
        if (SleepSessionRecord::class in recordTypes) {
            val res = client.readRecords(ReadRecordsRequest(SleepSessionRecord::class, timeRangeFilter = filter))
            for (rec in res.records) count += emitRecord(sessionId, rec)
        }
        if (StepsRecord::class in recordTypes) {
            val res = client.readRecords(ReadRecordsRequest(StepsRecord::class, timeRangeFilter = filter))
            for (rec in res.records) count += emitRecord(sessionId, rec)
        }
        return count
    }

    private fun emitRecord(sessionId: String, record: androidx.health.connect.client.records.Record): Int {
        val originPkg = record.metadata.dataOrigin.packageName
        val (_, originHmac) = privacyFilter.pseudonymizePackage(originPkg, "health_fitness")
        val wearableId = "wearable_$originHmac"
        var emitted = 0

        when (record) {
            is HeartRateRecord -> {
                for (sample in record.samples) {
                    val ev = privacyFilter.sanitizeEvent(
                        SensorEventRecord(
                            sessionId = sessionId,
                            signalName = "heart_rate",
                            eventTime = sample.time,
                            value = sample.beatsPerMinute.toDouble(),
                            unit = "bpm",
                            sourceType = "wearable",
                            sourceDeviceId = wearableId,
                            permissionState = "granted",
                            priorityTier = PriorityTier.STANDARD,
                            metadata = mapOf(
                                "delayed_sync" to true,
                                "provider_start_time" to record.startTime.toString(),
                                "provider_end_time" to record.endTime.toString(),
                                "provider_origin_hmac" to originHmac,
                            ),
                        )
                    )
                    if (store.append(ev)) emitted++
                }
            }

            is SleepSessionRecord -> {
                val durationS = ChronoUnit.SECONDS.between(record.startTime, record.endTime).coerceAtLeast(0L)
                val ev = privacyFilter.sanitizeEvent(
                    SensorEventRecord(
                        sessionId = sessionId,
                        signalName = "sleep_summary",
                        eventTime = record.endTime,
                        value = mapOf(
                            "duration_s" to durationS,
                            "stage_count" to record.stages.size,
                            "provider_start_time" to record.startTime.toString(),
                            "provider_end_time" to record.endTime.toString(),
                        ),
                        unit = "summary",
                        sourceType = "wearable",
                        sourceDeviceId = wearableId,
                        permissionState = "granted",
                        priorityTier = PriorityTier.STANDARD,
                        metadata = mapOf(
                            "delayed_sync" to true,
                            "provider_start_time" to record.startTime.toString(),
                            "provider_end_time" to record.endTime.toString(),
                            "provider_origin_hmac" to originHmac,
                        ),
                    )
                )
                if (store.append(ev)) emitted++
            }

            is StepsRecord -> {
                val ev = privacyFilter.sanitizeEvent(
                    SensorEventRecord(
                        sessionId = sessionId,
                        signalName = "activity_summary",
                        eventTime = record.endTime,
                        value = mapOf(
                            "steps_count" to record.count,
                            "provider_start_time" to record.startTime.toString(),
                            "provider_end_time" to record.endTime.toString(),
                        ),
                        unit = "summary",
                        sourceType = "wearable",
                        sourceDeviceId = wearableId,
                        permissionState = "granted",
                        priorityTier = PriorityTier.STANDARD,
                        metadata = mapOf(
                            "delayed_sync" to true,
                            "provider_start_time" to record.startTime.toString(),
                            "provider_end_time" to record.endTime.toString(),
                            "provider_origin_hmac" to originHmac,
                        ),
                    )
                )
                if (store.append(ev)) emitted++
            }
        }
        return emitted
    }

    private fun markAll(status: String, permState: String, reason: String) {
        listOf("heart_rate", "sleep_summary", "activity_summary").forEach { sig ->
            availability.update(SignalAvailability(sig, status, permState, reason))
        }
    }

    companion object {
        private const val KEY_CHANGES_TOKEN = "hc_changes_token_v1"
        private const val KEY_TOKEN_TYPES = "hc_changes_token_types"
    }
}
