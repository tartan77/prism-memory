package org.prism.sensor.collectors

import org.prism.sensor.storage.CallRecord

/** What a live call notification says about its call. */
enum class CallPhase { RINGING, DIALING, ACTIVE }

/** One status change of a call. Statuses and directions are lower-case names from the handoff contract. */
data class CallUpdate(
    val callRef: String,
    val packageName: String,
    val status: String,
    val direction: String,
    val confidence: Double,
    val callerRef: String?,
    val atMs: Long,
    val startedAtMs: Long,
    val answeredAtMs: Long?,
    val endedAtMs: Long?,
    val durationMs: Long?,
)

/**
 * Phase and confidence for a call notification, or null if it is not a live call.
 * [callType] is `Notification.EXTRA_CALL_TYPE` (0 when absent, as on older dialers).
 */
fun classifyCall(callType: Int, hasFullScreenIntent: Boolean, showsTimer: Boolean): Pair<CallPhase, Double>? = when {
    callType == 1 || callType == 3 -> CallPhase.RINGING to 1.0 // incoming, screening
    callType == 2 && showsTimer -> CallPhase.ACTIVE to 1.0
    callType == 2 -> CallPhase.DIALING to 0.6 // ongoing, but not visibly connected yet
    showsTimer -> CallPhase.ACTIVE to 0.7
    hasFullScreenIntent -> CallPhase.RINGING to 0.7
    else -> null
}

/**
 * Turns call notification posts and removals into one [CallUpdate] per status change.
 * Not thread-safe: call it from a single thread.
 */
class CallTracker(
    private val newRef: () -> String,
    private val emit: (CallUpdate) -> Unit,
    /** The stored call that a call still showing after a reconnect continues, by caller, phase and time. */
    private val resume: (String, CallPhase, Long) -> CallRecord? = { _, _, _ -> null },
) {
    private class Call(
        val ref: String,
        val packageName: String,
        val direction: String,
        val startedAtMs: Long,
        var key: String,
        var phase: CallPhase,
        var confidence: Double,
        var callerRef: String?,
    ) {
        var answeredAtMs: Long? = null
        /** The first status is held back for [IDENTIFY_MS]; false until it has been emitted. */
        var opened = false
        /** Answered while the listener was not running, so the time it was answered is not known. */
        var answerMissed = false
        /** Set while we wait to learn how, or whether, the call really ended. */
        var removedAtMs: Long? = null
        var missed = false

        fun removedWithin(ms: Long, now: Long) = removedAtMs.let { it == null || now - it <= ms }
    }

    private val calls = ArrayList<Call>()

    fun isFollowing(callRef: String): Boolean = calls.any { it.ref == callRef }

    /**
     * True if a new call is being held back until [settle], to be called [IDENTIFY_MS] later.
     * [reconnecting] marks a notification that was already showing when the listener connected.
     */
    fun onPosted(
        key: String, packageName: String, phase: CallPhase, confidence: Double,
        callerRef: String?, atMs: Long, reconnecting: Boolean = false,
    ): Boolean {
        settle(atMs)
        if (reconnecting && callerRef != null && calls.none { it.key == key }) {
            resume(callerRef, phase, atMs)?.let {
                resume(it, key, packageName, phase, confidence, atMs)
                return calls.any { call -> !call.opened }
            }
        }
        if (phase == CallPhase.RINGING) {
            onRinging(key, packageName, confidence, callerRef, atMs)
        } else {
            onOngoing(key, packageName, phase, confidence, callerRef, atMs)
        }
        return calls.any { !it.opened }
    }

    private fun onRinging(key: String, packageName: String, confidence: Double, callerRef: String?, atMs: Long) {
        val same = calls.lastOrNull {
            it.phase == CallPhase.RINGING && it.key == key && it.removedWithin(REPOST_MS, atMs)
        }
        if (same != null) {
            same.removedAtMs = null
            same.callerRef = callerRef ?: same.callerRef
            return
        }
        open(key, packageName, CallPhase.RINGING, "incoming", confidence, callerRef, atMs)
    }

    private fun onOngoing(key: String, packageName: String, phase: CallPhase, confidence: Double, callerRef: String?, atMs: Long) {
        val ongoing = calls.lastOrNull { it.phase != CallPhase.RINGING && it.key == key && it.removedAtMs == null }
        // Apps may replace the ringing notification with a new one when the call is answered.
        val swapWindow = if (phase == CallPhase.ACTIVE) SETTLE_MS else REPOST_MS
        val ringing = calls.lastOrNull { it.phase == CallPhase.RINGING && it.key == key && it.removedAtMs == null }
            ?: calls.lastOrNull {
                it.phase == CallPhase.RINGING && it.packageName == packageName && it.removedWithin(swapWindow, atMs)
            }.takeIf { ongoing == null }

        if (ringing != null) {
            val backToFirstCall = ongoing != null && callerRef != null &&
                callerRef == ongoing.callerRef && callerRef != ringing.callerRef
            if (backToFirstCall) {
                ringing.removedAtMs = atMs
                return
            }
            ringing.key = key
            ringing.callerRef = callerRef ?: ringing.callerRef
            answer(ringing, 1.0, atMs)
            return
        }

        val current = ongoing ?: calls.lastOrNull {
            it.phase == phase && it.packageName == packageName && it.callerRef == callerRef &&
                it.removedAtMs != null && it.removedWithin(REPOST_MS, atMs)
        }
        if (current != null) {
            current.removedAtMs = null
            current.key = key
            current.callerRef = callerRef ?: current.callerRef
            if (current.phase == CallPhase.DIALING && phase == CallPhase.ACTIVE) answer(current, confidence, atMs)
            return
        }

        // Connected before we saw it ring or dial: the direction cannot be known.
        val direction = if (phase == CallPhase.DIALING) "outgoing" else "unspecified"
        open(key, packageName, phase, direction, confidence, callerRef, atMs)
    }

    /** A missed-call notification. It may come from another package, so it is matched by time, not by app. */
    fun onMissedCall(atMs: Long) {
        settle(atMs)
        val ringing = calls.filter { it.phase == CallPhase.RINGING && it.startedAtMs <= atMs }
        val removed = ringing.lastOrNull { it.removedAtMs != null }
        if (removed != null) {
            removed.missed = true
            finish(removed)
        } else {
            ringing.firstOrNull()?.missed = true
        }
    }

    /** True if a call is now waiting for [settle], to be called [SETTLE_MS] later. */
    fun onRemoved(key: String, atMs: Long): Boolean {
        settle(atMs)
        var waiting = false
        for (call in calls.filter { it.key == key && it.removedAtMs == null }) {
            call.removedAtMs = atMs
            if (call.missed) finish(call) else waiting = true
        }
        return waiting
    }

    /** Reports new calls older than [IDENTIFY_MS] and ends calls whose notification has been gone for [SETTLE_MS]. */
    fun settle(nowMs: Long) {
        calls.filter { nowMs - it.startedAtMs >= IDENTIFY_MS }.forEach(::reportOpening)
        calls.filter { call -> call.removedAtMs?.let { nowMs - it >= SETTLE_MS } == true }.forEach(::finish)
    }

    /** Forgets open calls without reporting them. */
    fun clear() = calls.clear()

    private fun open(
        key: String, packageName: String, phase: CallPhase, direction: String,
        confidence: Double, callerRef: String?, atMs: Long,
    ) {
        val call = Call(newRef(), packageName, direction, atMs, key, phase, confidence, callerRef)
        if (phase == CallPhase.ACTIVE) call.answeredAtMs = atMs
        calls.add(call)
    }

    private fun resume(
        stored: CallRecord, key: String, packageName: String, phase: CallPhase, confidence: Double, atMs: Long,
    ) {
        // "Ongoing" without a timer also describes a connected call on hold. It can only still be dialing if
        // that is how it was last seen.
        val now = if (phase == CallPhase.DIALING && stored.status != "dialing") CallPhase.ACTIVE else phase
        val call = Call(
            stored.callRef, packageName, stored.direction, stored.startedAtMs, key, now, confidence, stored.callerRef,
        )
        call.opened = true
        call.answerMissed = now == CallPhase.ACTIVE
        calls.add(call)
        if (now == CallPhase.ACTIVE && stored.status != "answered") report(call, "answered", confidence, atMs)
    }

    private fun reportOpening(call: Call) {
        if (call.opened) return
        call.opened = true
        report(call, STATUS.getValue(call.phase), call.confidence, call.startedAtMs)
    }

    private fun answer(call: Call, confidence: Double, atMs: Long) {
        reportOpening(call)
        call.phase = CallPhase.ACTIVE
        call.confidence = confidence
        call.removedAtMs = null
        call.answeredAtMs = atMs
        report(call, "answered", confidence, atMs)
    }

    private fun finish(call: Call) {
        calls.remove(call)
        val endedAt = call.removedAtMs ?: return
        reportOpening(call)
        val (status, confidence) = when {
            call.phase != CallPhase.RINGING -> STATUS.getValue(call.phase) to call.confidence
            call.missed -> "missed" to 0.8
            else -> "declined" to 0.5
        }
        report(call, status, confidence, endedAt, endedAt)
    }

    private fun report(call: Call, status: String, confidence: Double, atMs: Long, endedAtMs: Long? = null) = emit(
        CallUpdate(
            callRef = call.ref,
            packageName = call.packageName,
            status = status,
            direction = call.direction,
            confidence = confidence,
            callerRef = call.callerRef,
            atMs = atMs,
            startedAtMs = call.startedAtMs,
            answeredAtMs = call.answeredAtMs,
            endedAtMs = endedAtMs,
            durationMs = endedAtMs?.takeIf { !call.answerMissed }
                ?.let { end -> call.answeredAtMs?.let { (end - it).coerceAtLeast(0) } ?: 0L },
        ),
    )

    companion object {
        /** How long a vanished call notification may still turn out to be answered or missed. */
        const val SETTLE_MS = 5_000L

        /**
         * Dialers post a call at once and fill in the contact name a moment later. Waiting this long gives
         * every event of the call the same caller.
         */
        const val IDENTIFY_MS = 2_000L

        /** A notification removed and posted again this quickly is the same call. */
        private const val REPOST_MS = 1_500L

        private val STATUS = mapOf(
            CallPhase.RINGING to "ringing",
            CallPhase.DIALING to "dialing",
            CallPhase.ACTIVE to "answered",
        )
    }
}
