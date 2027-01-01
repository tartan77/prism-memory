package org.prism.sensor.collectors

/**
 * Thins a sensor stream to one sample per [periodNs] on average. Android treats the requested rate as a hint
 * and delivers faster whenever another app asks the same sensor for more.
 */
class SampleRateLimiter(private val periodNs: Long) {
    private var nextDueNs: Long? = null

    /** True if the sample taken at [timestampNs] should be kept. Call from one thread, in time order. */
    fun accept(timestampNs: Long): Boolean {
        val due = nextDueNs
        if (due == null || timestampNs - due > periodNs) {
            // First sample, or the first after a gap: restart the schedule instead of catching up in a burst.
            nextDueNs = timestampNs + periodNs
            return true
        }
        // Allow some jitter, so a sensor already running at the right rate is not thinned further.
        if (timestampNs < due - periodNs / 4) return false
        nextDueNs = due + periodNs
        return true
    }
}
