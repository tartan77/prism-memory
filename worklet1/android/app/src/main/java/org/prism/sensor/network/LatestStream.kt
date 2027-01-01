package org.prism.sensor.network

/** Reconnect delay for the live stream: 5 s doubling to a 60 s cap; reset after a healthy stream. */
class StreamBackoff(
    private val initialMs: Long = 5_000L,
    private val maxMs: Long = 60_000L,
) {
    private var nextMs = initialMs

    fun next(): Long {
        val current = nextMs
        nextMs = (nextMs * 2).coerceAtMost(maxMs)
        return current
    }

    fun reset() {
        nextMs = initialMs
    }

    companion object {
        /** A stream that stayed open this long counts as healthy. */
        const val HEALTHY_STREAM_MS = 60_000L
    }
}
