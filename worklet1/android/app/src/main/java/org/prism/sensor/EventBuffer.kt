package org.prism.sensor

import java.util.ArrayDeque

class EventBuffer(private val capacity: Int = 10_000) {
    private val events = ArrayDeque<Event>(capacity)
    private val ids = HashSet<String>()

    init { require(capacity > 0) }

    @Synchronized
    fun append(event: Event): Boolean {
        if (!ids.add(event.eventId)) return false
        if (events.size == capacity) ids.remove(events.removeFirst().eventId)
        events.addLast(event)
        return true
    }

    @Synchronized
    fun snapshot(): List<Event> = events.toList()

    @Synchronized
    fun clear() {
        events.clear()
        ids.clear()
    }

    @Synchronized
    fun size(): Int = events.size
}
