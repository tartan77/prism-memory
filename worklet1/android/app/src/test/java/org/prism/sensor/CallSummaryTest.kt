package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Test
import org.prism.sensor.storage.CallRecord
import org.prism.sensor.ui.summarizeCalls

class CallSummaryTest {
    private var ref = 0
    private fun call(caller: String?, status: String) =
        CallRecord("call_${ref++}", caller, caller.orEmpty(), "incoming", status, 0L, null, null)

    @Test
    fun `calls are grouped by caller and only missed calls in a row are counted`() {
        val newestFirst = listOf(
            call("rahul", "missed"), call("asha", "answered"), call("rahul", "missed"),
            call("asha", "missed"), call("rahul", "answered"), call("rahul", "missed"),
        )
        val summary = summarizeCalls(newestFirst, limit = 3)
        assertEquals(listOf("rahul" to 2, "asha" to 0), summary.map { it.latest.callerName to it.missedInARow })
    }

    @Test
    fun `callers without a ref are not merged and the limit holds`() {
        assertEquals(3, summarizeCalls(List(5) { call(null, "missed") }, limit = 3).size)
    }
}
