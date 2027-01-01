package org.prism.sensor.model

import org.json.JSONArray
import org.json.JSONObject
import org.prism.sensor.SignalAvailability
import java.time.Instant
import java.util.UUID

const val INGEST_SCHEMA_VERSION = "prism.android.ingest.v1"

enum class PriorityTier(val rank: Int) {
    CRITICAL(3),       // self_report, drop_report, session_heartbeat, availability
    STANDARD(2),       // screen, app_usage, battery, network, activity, wearable
    HIGH_RATE_IMU(1),  // accelerometer, gyroscope, device_orientation
}

enum class PackagePseudonymMode(val wireValue: String) {
    HMAC_SHA256_CATEGORY("hmac_sha256_category"),
    CATEGORY_ONLY("category_only"),
}

data class ClockAnchorSnapshot(
    val elapsedRealtimeNs: Long,
    val wallTimeMs: Long,
    val driftMs: Double,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("elapsed_realtime_ns", elapsedRealtimeNs)
        .put("wall_time_ms", wallTimeMs)
        .put("drift_ms", if (driftMs.isFinite()) driftMs else 0.0)
}

data class DropStatsSnapshot(
    val totalDropped: Long,
    val windowDroppedCount: Int,
    val droppedByReason: Map<String, Long>,
    val lastDropStartMs: Long? = null,
    val lastDropEndMs: Long? = null,
) {
    fun toJson(): JSONObject {
        val reasonObj = JSONObject()
        droppedByReason.forEach { (k, v) -> reasonObj.put(k, v) }
        val obj = JSONObject()
            .put("total_dropped", totalDropped)
            .put("window_dropped_count", windowDroppedCount)
            .put("dropped_by_reason", reasonObj)
        if (lastDropStartMs != null) obj.put("last_drop_start_ms", lastDropStartMs)
        if (lastDropEndMs != null) obj.put("last_drop_end_ms", lastDropEndMs)
        return obj
    }
}

data class SelfReportInput(
    val mood1To5: Int,
    val energy1To5: Int,
    val stress1To5: Int,
    val activityTag: String,
    val socialContext: String,
) {
    init {
        require(mood1To5 in SCALE_RANGE) { "mood1To5 must be in $SCALE_RANGE" }
        require(energy1To5 in SCALE_RANGE) { "energy1To5 must be in $SCALE_RANGE" }
        require(stress1To5 in SCALE_RANGE) { "stress1To5 must be in $SCALE_RANGE" }
        require(activityTag in ALLOWED_ACTIVITY_TAGS) { "Unsupported activityTag: $activityTag" }
        require(socialContext in ALLOWED_SOCIAL_CONTEXTS) { "Unsupported socialContext: $socialContext" }
    }

    fun toValueMap(): Map<String, Any> = mapOf(
        "mood_1_5" to mood1To5,
        "energy_1_5" to energy1To5,
        "stress_1_5" to stress1To5,
        "activity_tag" to activityTag,
        "social_context" to socialContext,
    )

    companion object {
        /** Likert bounds for mood / energy / stress. */
        val SCALE_RANGE = 1..5

        val ALLOWED_ACTIVITY_TAGS = setOf(
            "focused_work",
            "meeting",
            "commuting",
            "resting",
            "exercising",
            "socializing",
            "chores",
            "other",
        )
        val ALLOWED_SOCIAL_CONTEXTS = setOf(
            "alone",
            "with_colleagues",
            "with_family_friends",
            "in_public",
            "other",
        )
    }
}

data class SensorEventRecord(
    val sessionId: String,
    val signalName: String,
    val eventTime: Instant,
    val value: Any,
    val unit: String,
    val sourceType: String = "phone",
    val sourceDeviceId: String? = null,
    val samplingRateHz: Double? = null,
    val permissionState: String = "granted",
    val qualityStatus: String = "valid",
    val eventId: String = UUID.randomUUID().toString(),
    val receivedTime: Instant = Instant.now(),
    val schemaVersion: String = INGEST_SCHEMA_VERSION,
    val metadata: Map<String, Any?> = emptyMap(),
    val priorityTier: PriorityTier = defaultPriorityFor(signalName),
) {
    fun toJson(): JSONObject {
        val obj = JSONObject()
            .put("event_id", eventId)
            .put("session_id", sessionId)
            .put("signal_name", signalName)
            .put("source_type", sourceType)
            .put("event_timestamp", eventTime.toString())
            .put("received_timestamp", receivedTime.toString())
            .put("value", value.toJsonValue())
            .put("unit", unit)
            .put("quality_status", qualityStatus)
            .put("permission_state", permissionState)
            .put("schema_version", schemaVersion)
        if (!sourceDeviceId.isNullOrBlank()) {
            obj.put("source_device_id", sourceDeviceId)
        }
        if (samplingRateHz != null && samplingRateHz.isFinite() && samplingRateHz > 0.0) {
            obj.put("sampling_rate_hz", samplingRateHz)
        }
        if (metadata.isNotEmpty()) {
            obj.put("metadata", metadata.toJsonValue())
        }
        return obj
    }

    companion object {
        fun defaultPriorityFor(signalName: String): PriorityTier = when (signalName) {
            "self_report", "drop_report", "session_heartbeat" -> PriorityTier.CRITICAL
            "accelerometer", "gyroscope", "device_orientation" -> PriorityTier.HIGH_RATE_IMU
            else -> PriorityTier.STANDARD
        }
    }
}

object BatchEnvelopeBuilder {
    fun build(
        batchId: String,
        batchSeq: Long,
        deviceRef: String,
        sessionId: String,
        sentAtUnixMs: Long,
        clockAnchor: ClockAnchorSnapshot,
        pseudonymMode: PackagePseudonymMode,
        availabilitySnapshot: List<SignalAvailability>,
        dropStats: DropStatsSnapshot,
        eventsJson: List<JSONObject>,
    ): JSONObject {
        val policyObj = JSONObject()
            .put("policy_version", "1.0.0")
            .put("package_pseudonym_mode", pseudonymMode.wireValue)
            .put("raw_text_stripped", true)
            .put(
                "applied_redactions",
                JSONArray(listOf("package_hmac_sha256", "raw_text_stripped")),
            )

        val availArray = JSONArray()
        for (a in availabilitySnapshot) {
            val item = JSONObject()
                .put("signal_name", a.signalName)
                .put("status", a.status)
                .put("permission_state", a.permissionState)
            if (a.reason != null) {
                item.put("reason", a.reason)
            }
            availArray.put(item)
        }

        val eventsArray = JSONArray()
        for (ev in eventsJson) {
            eventsArray.put(ev)
        }

        return JSONObject()
            .put("schema_version", INGEST_SCHEMA_VERSION)
            .put("batch_id", batchId)
            .put("batch_seq", batchSeq)
            .put("device_ref", deviceRef)
            .put("session_id", sessionId)
            .put("sent_at_unix_ms", sentAtUnixMs)
            .put("clock_anchor", clockAnchor.toJson())
            .put("privacy_policy", policyObj)
            .put("availability_snapshot", availArray)
            .put("drop_stats", dropStats.toJson())
            .put("events", eventsArray)
    }
}

private fun Any?.toJsonValue(): Any = when (this) {
    null -> JSONObject.NULL
    is JSONObject, is JSONArray -> this
    is Map<*, *> -> {
        val obj = JSONObject()
        for ((k, v) in this) {
            if (k != null) obj.put(k.toString(), v.toJsonValue())
        }
        obj
    }
    is Iterable<*> -> {
        val arr = JSONArray()
        for (item in this) arr.put(item.toJsonValue())
        arr
    }
    is Double -> if (isFinite()) this else JSONObject.NULL
    is Float -> if (isFinite()) toDouble() else JSONObject.NULL
    else -> this
}
