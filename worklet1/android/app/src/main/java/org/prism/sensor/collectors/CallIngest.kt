package org.prism.sensor.collectors

import android.provider.CallLog
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.HmacProvider
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.CallHistoryStore
import org.prism.sensor.storage.CallRecord
import org.prism.sensor.storage.LocalEventStore
import java.time.Instant
import java.util.UUID
import kotlin.math.abs

/**
 * Queues a `call_event` per call status change and keeps the caller's name in [history], on the phone only:
 * the upload carries just its hash. Run every method on [NotificationIngest]'s executor.
 */
class CallIngest(
    private val store: LocalEventStore,
    private val filter: OnDevicePrivacyFilter,
    private val hmac: HmacProvider,
    private val sessionProvider: () -> String,
    private val enabled: () -> Boolean,
    private val history: CallHistoryStore,
    /** The call history entry for a finished call, given its start time and direction. */
    private val callLog: (Long, String) -> CallLogEntry? = { _, _ -> null },
    /** Called after a ringing event is queued so the phone can upload without waiting for the 15-minute batch. */
    private val onUrgent: () -> Unit = {},
) {
    /** Names by caller ref for calls in progress; memory only. Drops the least recently used, not the first added. */
    private val names = object : LinkedHashMap<String, String>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, String>) = size > MAX_NAMES
    }

    private val tracker = CallTracker(
        newRef = { "call_${UUID.randomUUID().toString().replace("-", "").take(16)}" },
        emit = ::store,
        resume = ::storedCall,
    )

    /** True if [settle] should be called after [CallTracker.IDENTIFY_MS]. For [reconnecting], see [CallTracker.onPosted]. */
    fun onPosted(
        key: String, packageName: String, phase: CallPhase, confidence: Double,
        caller: String?, atMs: Long, reconnecting: Boolean = false,
    ): Boolean {
        var waiting = false
        ifEnabled {
            // Normalise case and whitespace so "Alice  Smith" and "alice smith" share one caller ref.
            val name = caller?.trim()?.replace(Regex("\\s+"), " ").orEmpty()
            val callerRef = name.takeIf { it.isNotEmpty() }?.let { "c_${hmac.hmacSha256Hex("caller:${it.lowercase()}").take(16)}" }
            if (callerRef != null) names[callerRef] = name
            waiting = tracker.onPosted(key, packageName, phase, confidence, callerRef, atMs, reconnecting)
        }
        return waiting
    }

    fun onMissedCall(atMs: Long) = ifEnabled { tracker.onMissedCall(atMs) }

    /**
     * True if [afterRemoval] should be called after [CallTracker.SETTLE_MS]: for every followed call, even if its
     * last update no longer [looksLikeCall], and for a call the tracker does not know, which started before a restart.
     */
    fun onRemoved(key: String, atMs: Long, looksLikeCall: Boolean = false): Boolean {
        var waiting = false
        ifEnabled { waiting = tracker.onRemoved(key, atMs) || looksLikeCall }
        return waiting
    }

    fun settle(nowMs: Long) = ifEnabled { tracker.settle(nowMs) }

    fun afterRemoval(removedAtMs: Long, nowMs: Long) {
        settle(nowMs)
        recover(removedAtMs)
    }

    /**
     * Completes stored calls that lost their ending because the listener was not running, using the call history.
     * A call it does not settle stays unfinished rather than being guessed. [removedAtMs] is when a call
     * notification disappeared, if that is why this runs.
     */
    fun recover(removedAtMs: Long? = null) = ifEnabled {
        for (call in history.unfinishedCalls()) {
            if (isFollowing(call.callRef)) continue
            val log = logEntry(call.callRef, call.startedAtMs, call.direction) ?: continue
            val logged = statusOf(log) ?: "dialing".takeIf { log.type == CallLog.Calls.OUTGOING_TYPE } ?: continue
            // Leaves out the ringing time, which the call history does not record.
            val estimatedEnd = log.atMs + log.durationMs
            val endedAtMs = removedAtMs
                ?.takeIf { it - estimatedEnd in -END_TOLERANCE_MS..MAX_RINGING_MS }
                ?: maxOf(estimatedEnd, call.startedAtMs)
            // As on the live path, a call seen connected stays answered, but then the history does not confirm it.
            val conflict = call.status == "answered" && logged != "answered"
            val ended = call.copy(
                status = if (conflict) call.status else logged,
                endedAtMs = endedAtMs,
                isContact = log.isContact,
            )
            if (conflict) {
                queue(ended, "notification", CONFLICT_CONFIDENCE, endedAtMs)
            } else {
                queue(ended, "call_log", 1.0, endedAtMs, durationMs = log.durationMs)
            }
            history.finishCall(ended.callRef, ended.status, endedAtMs, log.isContact)
        }
    }

    fun clear() {
        tracker.clear()
        names.clear()
    }

    /** Turning collection off also forgets calls in progress. */
    private inline fun ifEnabled(block: () -> Unit) {
        if (enabled()) block() else clear()
    }

    private fun store(u: CallUpdate) {
        val log = if (u.endedAtMs != null) logEntry(u.callRef, u.startedAtMs, u.direction) else null
        // The call history knows how a call ended; the notification can only suggest it. A call we saw
        // connect needs no correction.
        val loggedStatus = if (u.answeredAtMs != null) {
            null
        } else {
            // Still connected after a restart: the history can only add the duration.
            log?.let(::statusOf)?.takeIf { u.status != "answered" || it == "answered" }
        }
        val status = loggedStatus ?: u.status
        val durationMs = if (loggedStatus == "answered") log?.durationMs else u.durationMs
        val call = CallRecord(
            callRef = u.callRef,
            callerRef = u.callerRef,
            callerName = u.callerRef?.let { names[it] }.orEmpty(),
            direction = u.direction,
            status = status,
            startedAtMs = u.startedAtMs,
            endedAtMs = u.endedAtMs,
            isContact = log?.isContact ?: earlierCalls(u.callRef, u.callerRef, u.startedAtMs).firstNotNullOfOrNull { it.isContact },
        )
        // An ending is queued before the call is marked finished: if the app dies in between, [recover] queues
        // it again under the same event ID, which the queue and the hub ignore.
        if (call.endedAtMs == null) history.saveCall(call)
        val ringing = call.endedAtMs == null && call.status == "ringing"
        queue(
            call,
            source = if (loggedStatus != null) "call_log" else "notification",
            confidence = if (loggedStatus != null) 1.0 else u.confidence,
            atMs = u.atMs,
            answeredAtMs = u.answeredAtMs,
            durationMs = durationMs,
            packageName = u.packageName,
        )
        if (call.endedAtMs != null) history.saveCall(call)
        if (ringing) onUrgent()
    }

    /** The history entry for a call, unless another stored call started closer to it: then the entry is that call's. */
    private fun logEntry(callRef: String, startedAtMs: Long, direction: String): CallLogEntry? =
        callLog(startedAtMs, direction)?.takeIf { entry ->
            val distance = abs(entry.atMs - startedAtMs)
            history.callsBetween(entry.atMs - distance, entry.atMs + distance).none {
                it.callRef != callRef && entry.fits(it.direction) && abs(entry.atMs - it.startedAtMs) < distance
            }
        }

    /** The unfinished call that a call from the same person, still showing after a reconnect, continues. */
    private fun storedCall(callerRef: String, phase: CallPhase, atMs: Long): CallRecord? = history.unfinishedCalls().firstOrNull {
        val ageMs = atMs - it.startedAtMs
        val possible = when (phase) {
            CallPhase.RINGING -> it.status == "ringing" && ageMs <= MAX_RINGING_MS
            CallPhase.DIALING -> it.status == "answered" || ageMs <= MAX_RINGING_MS
            CallPhase.ACTIVE -> true
        }
        it.callerRef == callerRef && possible && ageMs in 0..RESUME_WINDOW_MS && !isFollowing(it.callRef) &&
            // In the history already, so it is over and this is a new call.
            logEntry(it.callRef, it.startedAtMs, it.direction) == null
    }

    private fun isFollowing(callRef: String) = tracker.isFollowing(callRef)

    /** Other calls with the same person in the day before this one, newest first. */
    private fun earlierCalls(callRef: String, callerRef: String?, startedAtMs: Long): List<CallRecord> = callerRef
        ?.let { history.callsWith(it, startedAtMs - PATTERN_WINDOW_MS) }.orEmpty()
        .filter { it.callRef != callRef && it.startedAtMs < startedAtMs }

    /** Queues [call] for upload, without its name. */
    private fun queue(
        call: CallRecord,
        source: String,
        confidence: Double,
        atMs: Long,
        answeredAtMs: Long? = null,
        durationMs: Long? = null,
        packageName: String? = null,
    ) {
        val value = buildMap<String, Any> {
            put("call_ref", call.callRef)
            put("detection_source", source)
            put("direction", call.direction)
            put("status", call.status)
            put("status_confidence", confidence)
            call.callerRef?.let { put("caller_ref", it) }
            call.isContact?.let { put("caller_is_contact", it) }
            put("started_at_unix_ms", call.startedAtMs)
            answeredAtMs?.let { put("answered_at_unix_ms", it) }
            call.endedAtMs?.let { put("ended_at_unix_ms", it) }
            durationMs?.let { put("duration_ms", it) }
            val earlier = earlierCalls(call.callRef, call.callerRef, call.startedAtMs)
            if (call.callerRef != null) {
                val incoming = earlier.filter { it.direction == "incoming" }
                put("earlier_calls_24h", incoming.size)
                put("earlier_missed_24h", incoming.count { it.status == "missed" })
            }
            if (call.direction == "outgoing") {
                // Calling back: the last contact with this person was a call from them that went unanswered.
                earlier.firstOrNull()?.takeIf { it.direction == "incoming" && it.status in UNANSWERED }?.let {
                    put("calls_back_ref", it.callRef)
                    put("time_to_response_ms", (call.startedAtMs - (it.endedAtMs ?: it.startedAtMs)).coerceAtLeast(0))
                }
            }
        }
        val eventId = if (call.endedAtMs != null) {
            UUID.nameUUIDFromBytes("call_ended:${call.callRef}".toByteArray())
        } else {
            UUID.randomUUID()
        }
        store.append(
            SensorEventRecord(
                sessionId = sessionProvider(),
                signalName = "call_event",
                eventTime = Instant.ofEpochMilli(atMs),
                value = value,
                unit = "event",
                eventId = eventId.toString(),
                metadata = packageName
                    ?.let { mapOf("package_hmac" to filter.pseudonymizePackage(it, "other").second) }.orEmpty(),
            ),
        )
    }

    /** Null when the entry does not settle the outcome (blocked, voicemail, unanswered outgoing). */
    private fun statusOf(entry: CallLogEntry): String? = when (entry.type) {
        CallLog.Calls.MISSED_TYPE -> "missed"
        CallLog.Calls.REJECTED_TYPE -> "declined"
        CallLog.Calls.INCOMING_TYPE -> "answered"
        CallLog.Calls.OUTGOING_TYPE -> "answered".takeIf { entry.durationMs > 0 }
        else -> null
    }

    private companion object {
        const val MAX_NAMES = 20
        const val PATTERN_WINDOW_MS = 24 * 60 * 60 * 1_000L
        const val RESUME_WINDOW_MS = 4 * 60 * 60 * 1_000L
        const val END_TOLERANCE_MS = 2_000L
        const val CONFLICT_CONFIDENCE = 0.7
        const val MAX_RINGING_MS = 2 * 60 * 1_000L
        val UNANSWERED = setOf("missed", "declined")
    }
}
