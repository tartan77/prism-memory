package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.storage.InMemoryRawContentStore
import org.prism.sensor.storage.RawNotification

class RawContentStoreTest {

    private fun note(i: Int) = RawNotification(
        packageName = "com.example.chat",
        postTimeMs = 1_000L + i,
        title = "title $i",
        text = "text $i",
        category = "msg",
        label = "Chat",
    )

    @Test
    fun `recent returns newest first`() {
        val store = InMemoryRawContentStore()
        listOf(1, 3, 2).forEach { store.insert(note(it)) }
        assertEquals(listOf("title 3", "title 2", "title 1"), store.recent().map { it.title })
    }

    @Test
    fun `recent respects limit`() {
        val store = InMemoryRawContentStore()
        (1..5).forEach { store.insert(note(it)) }
        assertEquals(listOf("title 5", "title 4"), store.recent(limit = 2).map { it.title })
    }

    @Test
    fun `insert past maxRows evicts oldest`() {
        val maxRows = 10
        val store = InMemoryRawContentStore(maxRows)
        // Newest timestamps go in first, so timestamp-order eviction would keep the wrong rows.
        (maxRows + 4 downTo 0).forEach { store.insert(note(it)) }
        assertEquals(maxRows, store.count())
        assertEquals((maxRows - 1 downTo 0).map { "title $it" }, store.recent(limit = 100).map { it.title })
    }

    @Test
    fun `equal post times return latest insert first`() {
        val store = InMemoryRawContentStore()
        store.insert(note(1).copy(title = "first"))
        store.insert(note(1).copy(title = "second"))
        assertEquals(listOf("second", "first"), store.recent().map { it.title })
    }

    @Test(expected = IllegalArgumentException::class)
    fun `recent rejects negative limit even when empty`() {
        InMemoryRawContentStore().recent(limit = -1)
    }

    @Test
    fun `purgeAll empties store`() {
        val store = InMemoryRawContentStore()
        store.insert(note(1))
        store.purgeAll()
        assertEquals(0, store.count())
        assertTrue(store.recent().isEmpty())
    }
}
