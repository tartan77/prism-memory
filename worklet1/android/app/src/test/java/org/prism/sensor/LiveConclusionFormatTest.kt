package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Test
import org.prism.sensor.network.LatestConclusion
import org.prism.sensor.ui.LiveCardFooter
import org.prism.sensor.ui.LiveConclusionFormat
import java.time.ZoneOffset

class LiveConclusionFormatTest {

    private fun conclusion(status: String, summary: String = "Phone is stationary.") = LatestConclusion(
        windowStart = "2026-12-15T04:30:00Z",
        windowEnd = "2026-12-15T04:30:30Z",
        reasoningStatus = status,
        summary = summary,
        inferences = emptyList(),
        factors = emptyMap(),
        processedAt = "2026-12-15T04:31:05Z",
        pendingWindows = 0,
    )

    @Test
    fun footerKindFollowsReasoningStatus() {
        assertEquals(LiveCardFooter.WAITING, LiveConclusionFormat.footer(null))
        assertEquals(LiveCardFooter.AI_REASONED, LiveConclusionFormat.footer(conclusion("completed")))
        assertEquals(LiveCardFooter.RULES_ONLY, LiveConclusionFormat.footer(conclusion("not_completed")))
        assertEquals(LiveCardFooter.CATCHING_UP, LiveConclusionFormat.footer(conclusion("skipped_backlog")))
    }

    @Test
    fun confidenceDotsRoundToFour() {
        assertEquals(0, LiveConclusionFormat.confidenceDots(null))
        assertEquals(0, LiveConclusionFormat.confidenceDots(0.0))
        assertEquals(2, LiveConclusionFormat.confidenceDots(0.55))
        assertEquals(3, LiveConclusionFormat.confidenceDots(0.7))
        assertEquals(4, LiveConclusionFormat.confidenceDots(1.0))
        assertEquals(4, LiveConclusionFormat.confidenceDots(7.0))
    }

    @Test
    fun windowRangeUsesLocalTime() {
        assertEquals("04:30:00–04:30:30", LiveConclusionFormat.windowRange(conclusion("completed"), ZoneOffset.UTC))
        assertEquals("10:00:00–10:00:30", LiveConclusionFormat.windowRange(conclusion("completed"), ZoneOffset.ofHoursMinutes(5, 30)))
        assertEquals("", LiveConclusionFormat.windowRange(conclusion("completed").copy(windowStart = "bad"), ZoneOffset.UTC))
    }

    @Test
    fun notificationSummaryTruncatesTo80() {
        assertEquals(null, LiveConclusionFormat.notificationSummary(null))
        assertEquals(null, LiveConclusionFormat.notificationSummary(conclusion("completed", summary = "  ")))
        assertEquals("Short.", LiveConclusionFormat.notificationSummary(conclusion("completed", summary = "Short.")))
        val long = "x".repeat(100)
        val out = LiveConclusionFormat.notificationSummary(conclusion("completed", summary = long))!!
        assertEquals(80, out.length)
        assertEquals('…', out.last())
    }
}
