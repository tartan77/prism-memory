package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.collectors.SampleRateLimiter

class SampleRateLimiterTest {
    private val ms = 1_000_000L

    /** Samples kept out of ten seconds delivered every [stepUs] microseconds, limited to 20 per second. */
    private fun keptIn10s(stepUs: Long): Int {
        val limiter = SampleRateLimiter(50 * ms)
        return (0 until 10_000_000L step stepUs).count { limiter.accept(it * 1_000) }
    }

    @Test
    fun fasterDeliveryIsThinnedToTheRequestedRate() {
        for (stepUs in listOf(2_500L, 10_000L, 20_000L, 47_900L)) {
            assertEquals("step $stepUs us", 200.0, keptIn10s(stepUs).toDouble(), 2.0)
        }
    }

    @Test
    fun deliveryAtOrBelowTheRequestedRateIsUntouched() {
        assertEquals(200, keptIn10s(50_000))
        assertEquals(100, keptIn10s(100_000))
    }

    @Test
    fun jitterAroundTheRequestedRateDropsNothing() {
        val limiter = SampleRateLimiter(50 * ms)
        for (i in 0 until 200L) {
            val jitter = if (i % 2 == 0L) 5 * ms else -5 * ms
            assertTrue("sample $i", limiter.accept(100 * ms + i * 50 * ms + jitter))
        }
    }

    @Test
    fun aGapDoesNotCauseABurst() {
        val limiter = SampleRateLimiter(50 * ms)
        limiter.accept(0)
        val start = 60_000 * ms
        // One second at 100 per second. The jitter allowance can let the next period's sample in just before it ends.
        val kept = (0 until 100L).count { limiter.accept(start + it * 10 * ms) }
        assertTrue("kept $kept", kept in 20..21)
    }
}
