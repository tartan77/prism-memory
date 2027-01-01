package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Test
import org.prism.sensor.network.LatestConclusion

class LatestStateReducerTest {

    private fun conclusion(summary: String) = LatestConclusion(
        "2026-12-15T04:30:00Z", "2026-12-15T04:30:30Z", "completed", summary,
        emptyList(), emptyMap(), "2026-12-15T04:31:05Z", 0,
    )

    private val recording = CollectorUiState(status = CollectionStatus.COLLECTING, sessionId = "s1")

    @Test
    fun appliesResultForActiveSession() {
        val out = applyLatest(recording, "s1", conclusion("a"), 10L)
        assertEquals("a", out.latest!!.conclusion!!.summary)
        assertEquals(10L, out.latest!!.receivedAtMs)
        assertEquals(CollectionStatus.COLLECTING, out.status)
    }

    @Test
    fun dropsResultAfterPauseStopOrSessionChange() {
        val paused = recording.copy(status = CollectionStatus.PAUSED)
        assertSame(paused, applyLatest(paused, "s1", conclusion("late"), 10L))
        val stopped = CollectionUiStateStopped()
        assertNull(applyLatest(stopped, "s1", conclusion("late"), 10L).latest)
        val otherSession = recording.copy(sessionId = "s2")
        assertSame(otherSession, applyLatest(otherSession, "s1", conclusion("late"), 10L))
    }

    @Test
    fun emptyResponseKeepsPreviousResult() {
        val shown = applyLatest(recording, "s1", conclusion("a"), 10L)
        assertSame(shown, applyLatest(shown, "s1", null, 20L))
        val waiting = applyLatest(recording, "s1", null, 20L)
        assertNull(waiting.latest!!.conclusion)
    }

    private fun CollectionUiStateStopped() = CollectorUiState(status = CollectionStatus.STOPPED, sessionId = null)
}
