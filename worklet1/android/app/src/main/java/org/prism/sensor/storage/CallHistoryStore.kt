package org.prism.sensor.storage

/**
 * One call with the caller as shown on the phone. Stays on-device: [callerName] is a contact name or number
 * and must never reach the upload path.
 */
data class CallRecord(
    val callRef: String,
    val callerRef: String?,
    val callerName: String,
    val direction: String,
    val status: String,
    val startedAtMs: Long,
    val endedAtMs: Long?,
    /** Saved contact or not; null when unknown. */
    val isContact: Boolean?,
)

interface CallHistoryStore {
    /** Adds the call, or replaces the earlier version with the same [CallRecord.callRef]. */
    fun saveCall(call: CallRecord)

    /** Calls without an end time, newest first, without their names. */
    fun unfinishedCalls(): List<CallRecord>

    /** Calls started from [fromMs] to [toMs], newest first, without their names. */
    fun callsBetween(fromMs: Long, toMs: Long): List<CallRecord>

    /** Records how a stored call ended and leaves its other fields alone, in particular the caller's name. */
    fun finishCall(callRef: String, status: String, endedAtMs: Long, isContact: Boolean)

    /** Calls with [callerRef] started at or after [sinceMs], newest first, without their names. */
    fun callsWith(callerRef: String, sinceMs: Long): List<CallRecord>

    /** Newest first, with names. */
    fun recentCalls(limit: Int): List<CallRecord>
}

/** Pure-JVM store for unit tests. */
class InMemoryCallHistoryStore : CallHistoryStore {
    private val calls = LinkedHashMap<String, CallRecord>()

    @Synchronized
    override fun saveCall(call: CallRecord) {
        calls[call.callRef] = call
    }

    @Synchronized
    override fun unfinishedCalls(): List<CallRecord> =
        recentCalls(Int.MAX_VALUE).filter { it.endedAtMs == null }.map { it.copy(callerName = "") }

    @Synchronized
    override fun callsBetween(fromMs: Long, toMs: Long): List<CallRecord> =
        recentCalls(Int.MAX_VALUE).filter { it.startedAtMs in fromMs..toMs }.map { it.copy(callerName = "") }

    @Synchronized
    override fun finishCall(callRef: String, status: String, endedAtMs: Long, isContact: Boolean) {
        calls.computeIfPresent(callRef) { _, call -> call.copy(status = status, endedAtMs = endedAtMs, isContact = isContact) }
    }

    @Synchronized
    override fun callsWith(callerRef: String, sinceMs: Long): List<CallRecord> =
        recentCalls(Int.MAX_VALUE).filter { it.callerRef == callerRef && it.startedAtMs >= sinceMs }.map { it.copy(callerName = "") }

    @Synchronized
    override fun recentCalls(limit: Int): List<CallRecord> = calls.values.sortedByDescending { it.startedAtMs }.take(limit)
}
