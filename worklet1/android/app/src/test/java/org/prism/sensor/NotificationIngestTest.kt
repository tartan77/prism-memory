package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.collectors.NotificationIngest
import org.prism.sensor.collectors.NotificationLabeler
import org.prism.sensor.privacy.InMemoryHmacProvider
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.InMemoryPriorityStore
import org.prism.sensor.storage.InMemoryRawContentStore
import org.prism.sensor.storage.RawContentStore
import org.prism.sensor.storage.RawNotification

class NotificationIngestTest {
    private val rawStore = InMemoryRawContentStore()
    private val store = InMemoryPriorityStore()
    private val filter = OnDevicePrivacyFilter(InMemoryHmacProvider("k".toByteArray()))

    private fun ingest(enabled: Boolean = true) =
        NotificationIngest(rawStore, store, filter, { "session-1" }, { enabled })

    private fun derived() = store.snapshotPending().single()

    @Test
    fun `onPosted stores raw with title and text`() {
        assertTrue(ingest().onPosted("com.example.chat", "Hi", "see you", "msg", 1000L))
        val raw = rawStore.recent().first()
        assertEquals("Hi", raw.title)
        assertEquals("see you", raw.text)
        assertEquals("com.example.chat", raw.packageName)
        assertEquals("message", raw.label)
        assertEquals(1000L, raw.postTimeMs)
    }

    @Test
    fun `derived event has NO forbidden raw fields`() {
        ingest().onPosted("com.example.chat", "SecretTitle", "SecretBody", "msg", 1000L)
        val json = derived().toString()
        assertTrue(json.contains("package_hmac"))
        for (forbidden in listOf(
            "package_name", "notification_title", "notification_body",
            "SecretTitle", "SecretBody", "com.example.chat",
        )) {
            assertFalse(forbidden, json.contains(forbidden))
        }
    }

    @Test
    fun `dotless package name is pseudonymized too`() {
        ingest().onPosted("android", "t", "b", null, 1000L)
        val meta = derived().getJSONObject("metadata")
        assertEquals(setOf("package_hmac"), meta.keys().asSequence().toSet())
        assertTrue(meta.getString("package_hmac").startsWith("pkg_"))
    }

    @Test
    fun `derived event carries label and category`() {
        ingest().onPosted("com.example.chat", "Hi", "yo", "msg", 1000L)
        val event = derived()
        assertEquals("notification_event", event.getString("signal_name"))
        assertEquals("event", event.getString("unit"))
        assertEquals("session-1", event.getString("session_id"))
        assertEquals("1970-01-01T00:00:01Z", event.getString("event_timestamp"))
        assertEquals("message", event.getJSONObject("value").getString("label"))
        assertEquals("msg", event.getJSONObject("value").getString("category"))
    }

    @Test
    fun `app defined category does not leave the device`() {
        ingest().onPosted("com.example.chat", "Hi", "yo", "Alice: call me", 1000L)
        assertEquals("other", derived().getJSONObject("value").getString("category"))
        assertEquals("Alice: call me", rawStore.recent().first().category)
    }

    @Test
    fun `null title and text does not crash and still emits`() {
        assertTrue(ingest().onPosted("com.example.chat", null, null, null, 1000L))
        assertEquals(1, rawStore.count())
        assertEquals(1, store.stats().pendingCount)
        assertEquals("other", derived().getJSONObject("value").getString("category"))
    }

    @Test
    fun `disabled ingest drops the event`() {
        assertFalse(ingest(enabled = false).onPosted("com.example.chat", "Hi", "yo", "msg", 1000L))
        assertEquals(0, rawStore.count())
        assertEquals(0, store.stats().pendingCount)
    }

    @Test
    fun `purge runs after queued ingest so no queued write survives it`() {
        val queue = ArrayDeque<Runnable>()
        var enabled = true
        val ingest = NotificationIngest(rawStore, store, filter, { "session-1" }, { enabled }, { queue.add(it) })
        // An ingest already queued and still allowed to write when it runs.
        ingest.execute { ingest.onPosted("com.example.chat", "Hi", "yo", "msg", 1000L) }
        ingest.queuePurge()
        while (queue.isNotEmpty()) queue.removeFirst().run()
        assertEquals(0, rawStore.count())

        // An ingest that runs after master off writes nothing.
        enabled = false
        ingest.queuePurge()
        ingest.execute { ingest.onPosted("com.example.chat", "Hi", "yo", "msg", 2000L) }
        while (queue.isNotEmpty()) queue.removeFirst().run()
        assertEquals(0, rawStore.count())
    }

    @Test
    fun `queuePurge clears the pending flag and deletes on success`() {
        var pending = true
        rawStore.insert(RawNotification(packageName = "p", postTimeMs = 1L, title = "t", text = "b", category = null, label = "other"))
        NotificationIngest(rawStore, store, filter, { "session-1" }, { false }, { it.run() }, { pending }, { pending = it })
            .queuePurge()
        assertEquals(0, rawStore.count())
        assertFalse(pending)
    }

    @Test
    fun `purge lost to process death is completed on next start`() {
        var pending = false
        val lost = ArrayDeque<Runnable>()
        rawStore.insert(RawNotification(packageName = "p", postTimeMs = 1L, title = "t", text = "b", category = null, label = "other"))
        val ingest = NotificationIngest(rawStore, store, filter, { "session-1" }, { false }, { lost.add(it) }, { pending }, { pending = it })
        // The production off path records the flag durably (ConsentStore.disableAndMarkPurge)
        // before queuing the deletion; mirror that here.
        pending = true
        ingest.queuePurge()
        // The process dies here: the queued purge never runs, but the request is recorded.
        assertTrue(pending)
        assertEquals(1, rawStore.count())

        NotificationIngest(rawStore, store, filter, { "session-1" }, { false }, { it.run() }, { pending }, { pending = it })
            .resumePendingPurge()
        assertEquals(0, rawStore.count())
        assertFalse(pending)
    }

    @Test
    fun `failed purge stays pending`() {
        var pending = true
        val broken = object : RawContentStore by rawStore {
            override fun purgeAll() = throw IllegalStateException("disk")
        }
        NotificationIngest(broken, store, filter, { "session-1" }, { false }, { it.run() }, { pending }, { pending = it })
            .queuePurge()
        assertTrue(pending)
    }

    @Test
    fun `labeler classifies message, reminder, promo and other`() {
        assertEquals("message", NotificationLabeler.label("Bob", "50% off?", "msg"))
        assertEquals("promo", NotificationLabeler.label("Big SALE", "today", null))
        assertEquals("promo", NotificationLabeler.label("Shop", "20% off", null))
        assertEquals("reminder", NotificationLabeler.label("Reminder", "water", null))
        assertEquals("reminder", NotificationLabeler.label("Bill", "due tomorrow", null))
        assertEquals("reminder", NotificationLabeler.label("Standup", "Meeting at 10", null))
        assertEquals("other", NotificationLabeler.label("Download", "complete", null))
        assertEquals("other", NotificationLabeler.label("Residue", "wholesale", null))
    }
}
