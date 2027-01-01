package org.prism.sensor.ui

import org.prism.sensor.storage.CallRecord

/** One caller's latest call, and how many of their calls in a row went unanswered if that one was missed. */
data class CallSummary(val latest: CallRecord, val missedInARow: Int)

/** One entry per caller, newest first. [calls] must be newest first. */
fun summarizeCalls(calls: List<CallRecord>, limit: Int): List<CallSummary> = calls
    .groupBy { it.callerRef ?: it.callRef }
    .values.take(limit)
    .map { byCaller -> CallSummary(byCaller.first(), byCaller.takeWhile { it.status == "missed" }.size) }
