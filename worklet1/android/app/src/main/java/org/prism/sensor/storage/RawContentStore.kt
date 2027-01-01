package org.prism.sensor.storage

import java.util.UUID

/** Raw notification content. Stays on-device: never hand this to the network upload path. */
data class RawNotification(
    val id: String = UUID.randomUUID().toString(),
    val packageName: String,
    val postTimeMs: Long,
    val title: String,
    val text: String,
    val category: String?,
    val label: String,
)

interface RawContentStore {
    fun insert(n: RawNotification)

    /** Newest first by [RawNotification.postTimeMs]. */
    fun recent(limit: Int = 20): List<RawNotification>
    fun count(): Int
    fun purgeAll()
}

/** Pure-JVM bounded store for unit tests. Mirrors SqliteRawContentStore's ordering and FIFO trim. */
class InMemoryRawContentStore(private val maxRows: Int = 500) : RawContentStore {
    private val rows = ArrayDeque<RawNotification>()

    @Synchronized
    override fun insert(n: RawNotification) {
        rows.addLast(n)
        while (rows.size > maxRows) rows.removeFirst()
    }

    @Synchronized
    override fun recent(limit: Int): List<RawNotification> {
        require(limit >= 0) { "limit must be >= 0" }
        return rows.asReversed().sortedByDescending { it.postTimeMs }.take(limit)
    }

    @Synchronized
    override fun count(): Int = rows.size

    @Synchronized
    override fun purgeAll() = rows.clear()
}
