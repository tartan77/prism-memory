package org.prism.sensor

import org.json.JSONArray
import org.json.JSONObject
import java.time.Instant
import java.util.UUID

data class Event(
    val sessionId: String,
    val signalName: String,
    val eventTime: Instant,
    val value: Any,
    val unit: String,
    val sourceType: String = "phone",
    val permissionState: String = "granted",
    val qualityStatus: String = "valid",
    val eventId: String = UUID.randomUUID().toString(),
    val receivedTime: Instant = Instant.now(),
    val schemaVersion: String = "prism.perception.sensor.v1",
) {
    fun toJson(): JSONObject = JSONObject()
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
}

private fun Any.toJsonValue(): Any = when (this) {
    is List<*> -> JSONArray(this)
    is Double -> if (isFinite()) this else JSONObject.NULL
    is Float -> if (isFinite()) toDouble() else JSONObject.NULL
    else -> this
}
