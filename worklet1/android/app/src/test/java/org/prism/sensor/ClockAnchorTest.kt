package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.clock.ClockAnchor
import kotlin.math.abs

class ClockAnchorTest {

    @Test
    fun normalConversionTracksMonotonicDeltaAccurately() {
        var elapsedNs = 10_000_000_000L
        var wallMs = 1_700_000_000_000L
        val anchor = ClockAnchor(
            elapsedNsProvider = { elapsedNs },
            wallMsProvider = { wallMs },
        )

        elapsedNs += 500_000_000L
        wallMs += 500L
        val instant = anchor.sensorTimestampToInstant(elapsedNs)
        assertEquals(wallMs, instant.toEpochMilli())
    }

    @Test
    fun reanchorsAutomaticallyAfterDeepSleepOrNtpJump() {
        var elapsedNs = 1_000_000_000L
        var wallMs = 1_700_000_000_000L
        val anchor = ClockAnchor(
            elapsedNsProvider = { elapsedNs },
            wallMsProvider = { wallMs },
        )

        // Simulate 10-minute wall jump without corresponding monotonic progress (exceeds 2-min threshold).
        elapsedNs += 10_000_000L
        wallMs += 600_000L

        val instant = anchor.sensorTimestampToInstant(elapsedNs)
        assertTrue("Re-anchored instant should stay within 1s of current wall clock", abs(instant.toEpochMilli() - wallMs) <= 1_000L)
        assertTrue("Drift should reflect the 10-minute jump", anchor.currentSnapshot().driftMs > 500_000.0)
    }

    @Test
    fun explicitReanchorUpdatesSnapshot() {
        var elapsedNs = 5_000_000_000L
        var wallMs = 1_700_000_000_000L
        val anchor = ClockAnchor(
            elapsedNsProvider = { elapsedNs },
            wallMsProvider = { wallMs },
        )
        elapsedNs += 1_000_000_000L
        wallMs += 1_250L
        val snap = anchor.reanchor()
        assertEquals(wallMs, snap.wallTimeMs)
        assertEquals(250.0, snap.driftMs, 0.01)
    }
}
