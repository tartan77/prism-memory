package org.prism.sensor

import org.junit.Assert.assertEquals
import android.provider.CallLog
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.collectors.CallIngest
import org.prism.sensor.collectors.CallLogEntry
import org.prism.sensor.collectors.CallPhase
import org.prism.sensor.collectors.isSavedContact
import org.prism.sensor.collectors.matchCallLog
import org.prism.sensor.privacy.InMemoryHmacProvider
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.InMemoryCallHistoryStore
import org.prism.sensor.storage.InMemoryPriorityStore

class CallIngestTest {
    private val store = InMemoryPriorityStore()
    private val hmac = InMemoryHmacProvider("k".toByteArray())
    private val history = InMemoryCallHistoryStore()
    private var logged = emptyList<CallLogEntry>()
    private var enabled = true
    private val ingest = CallIngest(
        store, OnDevicePrivacyFilter(hmac), hmac, { "session-1" }, { enabled }, history,
        callLog = { atMs, direction -> matchCallLog(logged, atMs, direction) },
    )

    private fun ring(caller: String? = "Alice Smith", at: Long = 1_000, key: String = "0|com.example.dialer|1") =
        ingest.onPosted(key, "com.example.dialer", CallPhase.RINGING, 1.0, caller, at)

    @Test
    fun `event has contract fields and no caller or package text`() {
        ring()
        ingest.settle(3_000)
        val event = store.snapshotPending().single()
        assertEquals("call_event", event.getString("signal_name"))
        assertEquals("session-1", event.getString("session_id"))
        val value = event.getJSONObject("value")
        assertEquals("ringing", value.getString("status"))
        assertEquals("incoming", value.getString("direction"))
        assertEquals("notification", value.getString("detection_source"))
        assertEquals(1_000L, value.getLong("started_at_unix_ms"))
        assertTrue(value.getString("caller_ref").startsWith("c_"))
        assertFalse(value.has("ended_at_unix_ms"))
        assertTrue(event.getJSONObject("metadata").getString("package_hmac").startsWith("pkg_"))
        val json = event.toString()
        for (raw in listOf("Alice", "Smith", "com.example.dialer")) assertFalse(raw, json.contains(raw))
    }

    @Test
    fun `same caller gets the same ref and a blank caller gets none`() {
        ring(at = 1_000, key = "a")
        ring(at = 2_000, key = "b", caller = " alice smith ")
        ring(at = 3_000, key = "c", caller = " ")
        ingest.settle(5_000)
        val values = store.snapshotPending().map { it.getJSONObject("value") }.sortedBy { it.getLong("started_at_unix_ms") }
        assertEquals(values[0].getString("caller_ref"), values[1].getString("caller_ref"))
        assertFalse(values[2].has("caller_ref"))
    }

    @Test
    fun `turning collection off mid call sends nothing more, even after turning it back on`() {
        ring()
        ingest.settle(3_000)
        enabled = false
        ingest.onRemoved("0|com.example.dialer|1", 5_000)
        enabled = true
        ingest.settle(60_000)
        assertEquals(1, store.stats().pendingCount)
    }

    @Test
    fun `nothing is recorded while collection is off`() {
        enabled = false
        ring()
        assertEquals(0, store.stats().pendingCount)
    }

    private fun values() = store.snapshotPending().map { it.getJSONObject("value") }

    /** An incoming call that stops ringing after five seconds, reported once settled. */
    private fun unanswered(caller: String, at: Long, key: String) {
        ring(caller, at, key)
        ingest.onRemoved(key, at + 5_000)
        ingest.settle(at + 10_000)
    }

    @Test
    fun `the name is kept on the phone and never queued for upload`() {
        logged = listOf(CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = true))
        unanswered("Alice Smith", 1_000, "a")
        assertEquals("Alice Smith", history.recentCalls(10).single().callerName)
        val queued = store.snapshotPending().joinToString().lowercase()
        for (raw in listOf("alice", "smith")) assertFalse(raw, queued.contains(raw))
    }

    @Test
    fun `a returning caller keeps their name when someone new calls at the same time`() {
        // Alice is the oldest of the 20 names held in memory.
        unanswered("Alice Smith", at = 1_000, key = "alice1")
        for (i in 1..19) unanswered("Caller $i", at = i * 20_000L, key = "other$i")
        ring("Alice Smith", at = 500_000, key = "alice2")
        ring("New Person", at = 501_000, key = "new")
        ingest.onRemoved("alice2", 505_000)
        ingest.settle(510_000)
        assertEquals("Alice Smith", history.recentCalls(100).single { it.startedAtMs == 500_000L }.callerName)
    }

    @Test
    fun `call history replaces the guess about how a call ended`() {
        logged = listOf(
            CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = true),
            CallLogEntry(CallLog.Calls.REJECTED_TYPE, 100_000, 0, isContact = false),
        )
        unanswered("Alice", 1_500, "a")
        unanswered("Bob", 100_500, "b")
        val ended = values().filter { it.has("ended_at_unix_ms") }
        assertEquals(listOf("missed", "declined"), ended.map { it.getString("status") })
        assertEquals(listOf(true, false), ended.map { it.getBoolean("caller_is_contact") })
        assertTrue(ended.all { it.getDouble("status_confidence") == 1.0 && it.getString("detection_source") == "call_log" })
    }

    @Test
    fun `without call history the outcome stays a guess`() {
        unanswered("Alice", 1_000, "a")
        val end = values().last()
        assertEquals("declined", end.getString("status"))
        assertEquals(0.5, end.getDouble("status_confidence"), 0.0)
        assertEquals("notification", end.getString("detection_source"))
        assertFalse(end.has("caller_is_contact"))
    }

    @Test
    fun `call history does not overrule a call seen connected, and fills in one that was not`() {
        logged = listOf(CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = true))
        ring("Alice", 1_000, "a")
        ingest.onPosted("a", "com.example.dialer", CallPhase.ACTIVE, 1.0, "Alice", 4_000)
        ingest.onRemoved("a", 10_000)
        ingest.settle(15_000)
        assertEquals("answered", values().last().getString("status"))
        assertEquals(6_000L, values().last().getLong("duration_ms"))

        logged = listOf(CallLogEntry(CallLog.Calls.OUTGOING_TYPE, 50_000, 30_000, isContact = true))
        ingest.onPosted("b", "com.example.dialer", CallPhase.DIALING, 0.6, "Bob", 50_000)
        ingest.onRemoved("b", 90_000)
        ingest.settle(95_000)
        assertEquals("answered", values().last().getString("status"))
        assertEquals(30_000L, values().last().getLong("duration_ms"))
    }

    @Test
    fun `repeated and returned calls are described without naming anyone`() {
        logged = listOf(1_000L, 100_000L).map { CallLogEntry(CallLog.Calls.MISSED_TYPE, it, 0, isContact = true) }
        unanswered("Alice", 1_000, "a")
        unanswered("Alice", 100_000, "b")
        val second = values().last()
        assertEquals(1, second.getInt("earlier_calls_24h"))
        assertEquals(1, second.getInt("earlier_missed_24h"))

        fun dial(caller: String, at: Long, key: String) {
            ingest.onPosted(key, "com.example.dialer", CallPhase.DIALING, 0.6, caller, at)
            ingest.settle(at + 2_000)
        }
        dial("Bob", 200_000, "c")
        assertFalse(values().last().has("calls_back_ref"))
        dial("Alice", 300_000, "d")
        assertEquals(second.getString("call_ref"), values().last().getString("calls_back_ref"))
        assertEquals(195_000L, values().last().getLong("time_to_response_ms"))
        assertTrue(values().last().getBoolean("caller_is_contact"))
        dial("Alice", 400_000, "e")
        assertFalse("already called back", values().last().has("calls_back_ref"))
    }

    @Test
    fun `no name is kept while collection is off`() {
        enabled = false
        unanswered("Alice", 1_000, "a")
        assertTrue(history.recentCalls(10).isEmpty())
    }

    @Test
    fun `call history entries match by time and direction`() {
        val missed = CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = false)
        val dialed = CallLogEntry(CallLog.Calls.OUTGOING_TYPE, 3_000, 0, isContact = false)
        val entries = listOf(missed, dialed)
        assertEquals(missed, matchCallLog(entries, 3_000, "incoming"))
        assertEquals(dialed, matchCallLog(entries, 1_000, "outgoing"))
        assertEquals(dialed, matchCallLog(entries, 2_900, "unspecified"))
        assertNull(matchCallLog(entries, 60_000, "incoming"))
    }

    @Test
    fun `only saved contacts count as contacts`() {
        assertTrue(isSavedContact("Alice", "content://com.android.contacts/contacts/lookup/123/4"))
        assertFalse(isSavedContact("Pizza Place", "content://com.android.contacts/contacts/lookup/encoded?directory=5"))
        assertFalse(isSavedContact(null, null))
    }

    /** The app dies and starts again: calls in progress and names in memory are gone, stored ones remain. */
    private fun restart() = ingest.clear()

    private fun interrupted(phase: CallPhase = CallPhase.RINGING, caller: String = "Alice Smith", at: Long = 1_000) {
        ingest.onPosted("k", "com.example.dialer", phase, 1.0, caller, at)
        ingest.settle(at + 2_000)
        restart()
    }

    @Test
    fun `an interrupted call is completed once from the call history and keeps its name`() {
        interrupted()
        logged = listOf(CallLogEntry(CallLog.Calls.INCOMING_TYPE, 1_200, 30_000, isContact = true))
        ingest.recover()
        ingest.recover()
        val (start, end) = values()
        assertEquals(2, values().size)
        for (field in listOf("call_ref", "caller_ref")) assertEquals(start.getString(field), end.getString(field))
        assertEquals("answered", end.getString("status"))
        assertEquals("call_log", end.getString("detection_source"))
        assertEquals(30_000L, end.getLong("duration_ms"))
        assertEquals("estimated from the call history", 31_200L, end.getLong("ended_at_unix_ms"))
        assertFalse(store.snapshotPending().last().toString().contains("package_hmac"))
        assertEquals("Alice Smith", history.recentCalls(10).single().callerName)
        val queued = store.snapshotPending().joinToString().lowercase()
        for (raw in listOf("alice", "smith")) assertFalse(raw, queued.contains(raw))
    }

    @Test
    fun `an interrupted call ends when its notification was seen to disappear`() {
        interrupted()
        logged = listOf(CallLogEntry(CallLog.Calls.INCOMING_TYPE, 1_000, 30_000, isContact = true))
        ingest.recover(removedAtMs = 39_000)
        assertEquals(39_000L, values().last().getLong("ended_at_unix_ms"))

        interrupted(caller = "Bob", at = 1_000_000)
        logged = listOf(CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000_000, 0, isContact = false))
        ingest.recover(removedAtMs = 9_000_000)
        assertEquals("another call's notification", 1_000_000L, values().last().getLong("ended_at_unix_ms"))
        assertEquals("missed", values().last().getString("status"))
    }

    @Test
    fun `an interrupted call the history does not settle stays unfinished`() {
        interrupted()
        ingest.recover()
        for (type in listOf(CallLog.Calls.BLOCKED_TYPE, CallLog.Calls.VOICEMAIL_TYPE)) {
            logged = listOf(CallLogEntry(type, 1_000, 0, isContact = false))
            ingest.recover()
        }
        assertEquals(1, values().size)
        assertNull(history.recentCalls(10).single().endedAtMs)
    }

    @Test
    fun `an interrupted outgoing call nobody answered ends as dialing`() {
        interrupted(CallPhase.DIALING)
        logged = listOf(CallLogEntry(CallLog.Calls.OUTGOING_TYPE, 1_000, 0, isContact = true))
        ingest.recover()
        assertEquals("dialing", values().last().getString("status"))
        assertEquals(0L, values().last().getLong("duration_ms"))
    }

    @Test
    fun `recovery skips calls in progress and does nothing while collection is off`() {
        logged = listOf(CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = true))
        ring()
        ingest.settle(3_000)
        ingest.recover()
        assertEquals(1, values().size)
        enabled = false
        ingest.recover()
        assertEquals(1, values().size)
    }

    @Test
    fun `an ending queued just before a crash is not queued twice`() {
        logged = listOf(CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = true))
        unanswered("Alice", 1_000, "a")
        // The crash came before the stored call was marked finished.
        history.saveCall(history.recentCalls(1).single().copy(status = "ringing", endedAtMs = null))
        ingest.recover()
        val ids = store.snapshotPending().map { it.getString("event_id") }
        assertEquals(2, ids.toSet().size)
        assertEquals(6_000L, values().last { it.has("ended_at_unix_ms") }.getLong("ended_at_unix_ms"))
    }

    /** What the listener does on connecting while [caller]'s call is showing. */
    private fun reconnect(phase: CallPhase, caller: String, at: Long, key: String = "k") {
        ingest.onPosted(key, "com.example.dialer", phase, 1.0, caller, at, reconnecting = true)
        ingest.recover()
    }

    private fun refs() = values().map { it.getString("call_ref") }.toSet()

    @Test
    fun `a call still ringing when the app returns stays one call and is counted once`() {
        interrupted()
        reconnect(CallPhase.RINGING, "Alice Smith", 7_000)
        logged = listOf(CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = true))
        assertTrue(ingest.onRemoved("k", 20_000, looksLikeCall = true))
        ingest.afterRemoval(20_000, 25_000)
        assertEquals(1, refs().size)
        assertEquals(listOf("ringing", "missed"), values().map { it.getString("status") })
        assertEquals(1, history.recentCalls(10).size)
        assertEquals("Alice Smith", history.recentCalls(10).single().callerName)
    }

    @Test
    fun `a connected call that outlived a restart gets its duration from the history and is never downgraded`() {
        for ((type, seconds) in listOf(CallLog.Calls.INCOMING_TYPE to 50L, CallLog.Calls.MISSED_TYPE to null)) {
            val at = if (seconds == null) 5_000_000L else 1_000L
            interrupted(at = at)
            reconnect(CallPhase.ACTIVE, "Alice Smith", at + 5_000)
            logged = listOf(CallLogEntry(type, at, (seconds ?: 0) * 1_000, isContact = true))
            ingest.onRemoved("k", at + 60_000, looksLikeCall = true)
            ingest.afterRemoval(at + 60_000, at + 65_000)
            assertEquals("answered", values().last().getString("status"))
            assertEquals(seconds?.times(1_000), (values().last().opt("duration_ms") as Number?)?.toLong())
        }
    }

    @Test
    fun `overlapping calls each continue their own record`() {
        ingest.onPosted("a", "com.example.dialer", CallPhase.ACTIVE, 1.0, "Alice", 1_000)
        ingest.onPosted("b", "com.example.dialer", CallPhase.RINGING, 1.0, "Bob", 30_000)
        ingest.settle(32_000)
        restart()
        val before = refs()
        reconnect(CallPhase.ACTIVE, "Alice", 40_000, "a")
        reconnect(CallPhase.RINGING, "Bob", 40_000, "b")
        ingest.settle(50_000)
        assertEquals(2, before.size)
        assertEquals(before, refs())
    }

    @Test
    fun `old calls and other people's calls are not continued`() {
        interrupted()
        reconnect(CallPhase.ACTIVE, "Bob", 60_000, "b")
        ingest.settle(70_000)
        assertEquals(2, refs().size)
        reconnect(CallPhase.RINGING, "Alice Smith", 1_000 + 2 * 60 * 1_000L + 1, "c")
        ingest.settle(1_000_000)
        assertEquals("rings for at most two minutes", 3, refs().size)
        restart()
        reconnect(CallPhase.ACTIVE, "Alice Smith", 20_000_000, "d")
        ingest.settle(20_010_000)
        assertEquals("connected for at most four hours", 4, refs().size)
    }

    @Test
    fun `one history entry never settles two calls`() {
        logged = listOf(CallLogEntry(CallLog.Calls.OUTGOING_TYPE, 1_000, 0, isContact = true))
        ingest.onPosted("a", "com.example.dialer", CallPhase.DIALING, 0.6, "Alice", 1_100)
        ingest.settle(3_100)
        ingest.onRemoved("a", 4_000)
        ingest.settle(9_000)
        // The redial connects, then the app dies. Its own entry is only written when it ends.
        ingest.onPosted("b", "com.example.dialer", CallPhase.DIALING, 0.6, "Alice", 9_100)
        ingest.settle(11_100)
        restart()
        val queued = values().size
        ingest.recover()
        assertEquals(queued, values().size)
        logged = logged + CallLogEntry(CallLog.Calls.OUTGOING_TYPE, 9_000, 30_000, isContact = true)
        ingest.recover()
        assertEquals("answered", values().last().getString("status"))
        assertEquals(30_000L, values().last().getLong("duration_ms"))
    }

    @Test
    fun `a followed call is settled even if its last update no longer looks like a call`() {
        ring(key = "a")
        ingest.settle(3_000)
        assertTrue(ingest.onRemoved("a", 5_000, looksLikeCall = false))
        ingest.afterRemoval(5_000, 10_000)
        assertEquals(5_000L, values().last().getLong("ended_at_unix_ms"))
        assertFalse(ingest.onRemoved("chat message", 11_000, looksLikeCall = false))
        assertTrue("a call from before a restart", ingest.onRemoved("unknown", 11_000, looksLikeCall = true))
        enabled = false
        assertFalse(ingest.onRemoved("unknown", 12_000, looksLikeCall = true))
    }

    @Test
    fun `a second call from the same person is not merged into one that already ended`() {
        for ((phase, type) in listOf(CallPhase.RINGING to CallLog.Calls.MISSED_TYPE, CallPhase.ACTIVE to CallLog.Calls.INCOMING_TYPE)) {
            val at = if (phase == CallPhase.RINGING) 1_000L else 50_000_000L
            val before = refs()
            interrupted(at = at)
            val first = (refs() - before).single()
            logged = listOf(CallLogEntry(type, at, 0, isContact = true))
            reconnect(phase, "Alice Smith", at + 60_000)
            ingest.settle(at + 62_000)
            assertEquals(2, (refs() - before).size)
            assertEquals(1, values().count { it.getString("call_ref") == first && it.has("ended_at_unix_ms") })
            restart()
        }
    }

    @Test
    fun `calling someone back does not mark their old call as answered`() {
        interrupted()
        val old = refs().single()
        reconnect(CallPhase.DIALING, "Alice Smith", 1_000 + 2 * 60 * 1_000L + 1)
        ingest.settle(1_000_000)
        assertEquals(listOf("ringing"), values().filter { it.getString("call_ref") == old }.map { it.getString("status") })
        assertEquals("outgoing", values().last().getString("direction"))
    }

    @Test
    fun `a history entry that contradicts a connected call is not reported as confirmation`() {
        interrupted(CallPhase.ACTIVE)
        logged = listOf(CallLogEntry(CallLog.Calls.MISSED_TYPE, 1_000, 0, isContact = true))
        ingest.recover()
        val end = values().last()
        assertTrue(end.has("ended_at_unix_ms"))
        assertEquals("answered", end.getString("status"))
        assertEquals("notification", end.getString("detection_source"))
        assertEquals(0.7, end.getDouble("status_confidence"), 0.0)
        assertFalse(end.has("duration_ms"))
    }
}
