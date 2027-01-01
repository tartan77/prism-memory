package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.collectors.CallPhase
import org.prism.sensor.collectors.CallTracker
import org.prism.sensor.collectors.CallUpdate
import org.prism.sensor.collectors.classifyCall
import org.prism.sensor.storage.CallRecord

class CallTrackerTest {
    private val out = mutableListOf<CallUpdate>()
    private var nextRef = 0
    private var stored: CallRecord? = null
    private val tracker = CallTracker(newRef = { "call_${nextRef++}" }, emit = { out.add(it) }, resume = { _, _, _ -> stored })

    private fun post(phase: CallPhase, at: Long, key: String = "k", caller: String? = "alice", pkg: String = "dialer", reconnecting: Boolean = false) =
        tracker.onPosted(key, pkg, phase, 1.0, caller, at, reconnecting)

    private fun statuses() = out.map { it.status }

    @Test
    fun `answered incoming call reports ringing, answered, then end and duration`() {
        post(CallPhase.RINGING, 1_000)
        post(CallPhase.ACTIVE, 4_000)
        tracker.onRemoved("k", 64_000)
        tracker.settle(69_000)
        assertEquals(listOf("ringing", "answered", "answered"), statuses())
        assertEquals(1, out.map { it.callRef }.toSet().size)
        assertTrue(out.all { it.direction == "incoming" })
        assertNull(out[1].endedAtMs)
        assertEquals(64_000L, out[2].endedAtMs)
        assertEquals(60_000L, out[2].durationMs)
    }

    @Test
    fun `reposts and a title changing from number to name do not duplicate the call`() {
        post(CallPhase.RINGING, 1_000, caller = "number")
        post(CallPhase.RINGING, 1_500, caller = "alice")
        post(CallPhase.ACTIVE, 4_000)
        post(CallPhase.ACTIVE, 5_000)
        assertEquals(listOf("ringing", "answered"), statuses())
    }

    @Test
    fun `every event carries the name that arrives just after the call is first posted`() {
        for (phase in listOf(CallPhase.RINGING, CallPhase.DIALING)) {
            out.clear()
            assertTrue(post(phase, 1_000, caller = "number"))
            assertTrue(post(phase, 1_400, caller = "alice"))
            tracker.settle(2_999)
            assertTrue(out.isEmpty())
            tracker.settle(3_000)
            assertEquals(1_000L, out.single().atMs)
            assertTrue(!post(CallPhase.ACTIVE, 9_000))
            tracker.onRemoved("k", 20_000)
            tracker.settle(25_000)
            assertEquals(3, out.size)
            assertEquals(setOf<String?>("alice"), out.map { it.callerRef }.toSet())
        }
    }

    @Test
    fun `a call answered before the name settles still reports ringing first`() {
        post(CallPhase.RINGING, 1_000, caller = "number")
        tracker.onRemoved("k", 1_900)
        post(CallPhase.ACTIVE, 1_950, caller = "alice")
        assertEquals(listOf("ringing", "answered"), statuses())
        assertEquals(listOf(1_000L, 1_950L), out.map { it.atMs })
        assertEquals(setOf<String?>("alice"), out.map { it.callerRef }.toSet())
    }

    @Test
    fun `missed notification after removal means missed`() {
        post(CallPhase.RINGING, 1_000)
        tracker.onRemoved("k", 30_000)
        assertEquals(listOf("ringing"), statuses())
        tracker.onMissedCall(30_500)
        tracker.settle(60_000)
        assertEquals(listOf("ringing", "missed"), statuses())
        assertEquals(30_000L, out.last().endedAtMs)
        assertEquals(0L, out.last().durationMs)
    }

    @Test
    fun `missed notification before removal means missed`() {
        post(CallPhase.RINGING, 1_000)
        tracker.onMissedCall(29_900)
        tracker.onRemoved("k", 30_000)
        assertEquals(listOf("ringing", "missed"), statuses())
    }

    @Test
    fun `no missed notification means declined with low confidence`() {
        post(CallPhase.RINGING, 1_000)
        tracker.onRemoved("k", 5_000)
        tracker.settle(9_999)
        assertEquals(listOf("ringing"), statuses())
        tracker.settle(10_000)
        assertEquals("declined", out.last().status)
        assertEquals(0.5, out.last().confidence, 0.0)
    }

    @Test
    fun `active notification under a new key answers the same call`() {
        post(CallPhase.RINGING, 1_000, key = "ring")
        tracker.onRemoved("ring", 4_000)
        post(CallPhase.ACTIVE, 6_000, key = "talk")
        tracker.settle(20_000)
        assertEquals(listOf("ringing", "answered"), statuses())
        assertEquals(1, out.map { it.callRef }.toSet().size)
    }

    @Test
    fun `outgoing call reports dialing, answered and duration`() {
        post(CallPhase.DIALING, 1_000)
        post(CallPhase.ACTIVE, 5_000)
        tracker.onRemoved("k", 15_000)
        tracker.settle(20_000)
        assertEquals(listOf("dialing", "answered", "answered"), statuses())
        assertTrue(out.all { it.direction == "outgoing" })
        assertEquals(10_000L, out.last().durationMs)
    }

    @Test
    fun `unanswered outgoing call ends as dialing with zero duration`() {
        post(CallPhase.DIALING, 1_000)
        tracker.onRemoved("k", 15_000)
        tracker.settle(20_000)
        assertEquals(listOf("dialing", "dialing"), statuses())
        assertEquals(0L, out.last().durationMs)
    }

    @Test
    fun `call first seen connected has unknown direction`() {
        post(CallPhase.ACTIVE, 1_000)
        tracker.settle(3_000)
        assertEquals("unspecified", out.single().direction)
    }

    @Test
    fun `call waiting on one key answers the second call and keeps the first`() {
        post(CallPhase.ACTIVE, 1_000, caller = "alice")
        post(CallPhase.RINGING, 5_000, caller = "bob")
        post(CallPhase.ACTIVE, 7_000, caller = "bob")
        assertEquals(listOf("answered", "ringing", "answered"), statuses())
        assertNotEquals(out[0].callRef, out[1].callRef)
        assertEquals(out[1].callRef, out[2].callRef)
    }

    @Test
    fun `call waiting declined returns to the first call`() {
        post(CallPhase.ACTIVE, 1_000, caller = "alice")
        post(CallPhase.RINGING, 5_000, caller = "bob")
        post(CallPhase.ACTIVE, 7_000, caller = "alice")
        tracker.settle(12_000)
        assertEquals(listOf("answered", "ringing", "declined"), statuses())
        assertEquals(out[1].callRef, out[2].callRef)
    }

    @Test
    fun `second call soon after a declined one is separate`() {
        post(CallPhase.RINGING, 1_000)
        tracker.onRemoved("k", 5_000)
        post(CallPhase.RINGING, 8_000)
        tracker.settle(10_000)
        assertEquals(listOf("ringing", "ringing", "declined"), statuses())
        assertEquals(out[0].callRef, out[2].callRef)
        assertNotEquals(out[0].callRef, out[1].callRef)
    }

    @Test
    fun `clear forgets open calls silently`() {
        post(CallPhase.RINGING, 1_000)
        tracker.settle(3_000)
        tracker.clear()
        tracker.onRemoved("k", 5_000)
        tracker.settle(60_000)
        assertEquals(listOf("ringing"), statuses())
    }

    @Test
    fun `missed or removed with no open call is ignored`() {
        tracker.onMissedCall(1_000)
        assertTrue(!tracker.onRemoved("k", 1_000))
        assertTrue(out.isEmpty())
    }

    @Test
    fun `classification prefers the declared call type`() {
        assertEquals(CallPhase.RINGING to 1.0, classifyCall(1, false, false))
        assertEquals(CallPhase.DIALING to 0.6, classifyCall(2, false, false))
        assertEquals(CallPhase.ACTIVE to 1.0, classifyCall(2, false, true))
        assertEquals(CallPhase.RINGING to 1.0, classifyCall(3, false, false))
        assertEquals(CallPhase.ACTIVE to 0.7, classifyCall(0, true, true))
        assertEquals(CallPhase.RINGING to 0.7, classifyCall(0, true, false))
        assertNull(classifyCall(0, false, false))
    }

    private fun stored(status: String, direction: String = "incoming") =
        CallRecord("call_old", "alice", "", direction, status, 1_000, null, null)

    @Test
    fun `a call answered while the listener was away continues the stored one`() {
        stored = stored("ringing")
        post(CallPhase.ACTIVE, 60_000, reconnecting = true)
        post(CallPhase.ACTIVE, 61_000)
        assertTrue(tracker.isFollowing("call_old"))
        tracker.onRemoved("k", 90_000)
        tracker.settle(95_000)
        assertEquals(listOf("answered", "answered"), statuses())
        assertTrue(out.all { it.callRef == "call_old" && it.direction == "incoming" && it.startedAtMs == 1_000L })
        assertEquals(90_000L, out.last().endedAtMs)
        assertNull("the answer time was missed, so the duration is unknown", out.last().durationMs)
        assertTrue(!tracker.isFollowing("call_old"))
    }

    @Test
    fun `a call still ringing or dialing after a reconnect continues and is then answered normally`() {
        for ((phase, status) in listOf(CallPhase.RINGING to "ringing", CallPhase.DIALING to "dialing")) {
            out.clear()
            stored = stored(status)
            post(phase, 5_000, reconnecting = true)
            assertTrue(out.isEmpty())
            post(CallPhase.ACTIVE, 8_000)
            tracker.onRemoved("k", 20_000)
            tracker.settle(25_000)
            assertEquals(listOf("answered", "answered"), statuses())
            assertTrue(out.all { it.callRef == "call_old" })
            assertEquals(12_000L, out.last().durationMs)
        }
    }

    @Test
    fun `an answered call on hold after a reconnect stays answered and is not reported again`() {
        stored = stored("answered")
        post(CallPhase.DIALING, 60_000, reconnecting = true)
        tracker.settle(70_000)
        assertTrue(out.isEmpty())
        tracker.onRemoved("k", 90_000)
        tracker.settle(95_000)
        assertEquals("answered", out.single().status)
    }

    @Test
    fun `only a call already showing at a reconnect continues a stored one`() {
        stored = stored("answered")
        post(CallPhase.RINGING, 60_000, key = "a")
        post(CallPhase.ACTIVE, 60_000, key = "b", pkg = "other")
        tracker.settle(70_000)
        assertEquals(2, out.size)
        assertTrue(out.none { it.callRef == "call_old" })
    }
}
