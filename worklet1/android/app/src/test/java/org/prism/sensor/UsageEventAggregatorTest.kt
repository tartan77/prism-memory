package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.collectors.RawUsageEventSample
import org.prism.sensor.collectors.UsageEventAggregator
import org.prism.sensor.privacy.InMemoryHmacProvider
import org.prism.sensor.privacy.OnDevicePrivacyFilter

class UsageEventAggregatorTest {

    @Test
    fun computesAppDurationsAndSwitchEventsWithZeroRawPackageNames() {
        val filter = OnDevicePrivacyFilter(InMemoryHmacProvider("usage-test-secret".toByteArray()))
        val aggregator = UsageEventAggregator(filter)
        val t0 = 1_700_000_000_000L

        val events = listOf(
            RawUsageEventSample("com.google.android.gm", "productivity", UsageEventAggregator.EVENT_ACTIVITY_RESUMED, t0),
            RawUsageEventSample("com.whatsapp", "social", UsageEventAggregator.EVENT_ACTIVITY_RESUMED, t0 + 10_000L),
            RawUsageEventSample("com.whatsapp", "social", UsageEventAggregator.EVENT_ACTIVITY_PAUSED, t0 + 25_000L),
        )

        val result = aggregator.processEvents("sess-usage-1", "dev_123", events, windowEndMs = t0 + 30_000L)
        val usageRecords = result.records.filter { it.signalName == "foreground_app_usage" }
        val switchRecords = result.records.filter { it.signalName == "app_switches" }

        assertEquals(2, usageRecords.size)
        assertEquals(1, switchRecords.size)

        val totalMs = usageRecords.sumOf { ((it.value as Map<*, *>)["foreground_ms"] as Number).toLong() }
        assertEquals(25_000L, totalMs)

        val serialized = result.records.joinToString("\n") { it.toJson().toString() }
        assertFalse(serialized.contains("com.google.android.gm"))
        assertFalse(serialized.contains("com.whatsapp"))
        assertTrue(serialized.contains("productivity"))
        assertTrue(serialized.contains("social"))
    }

    @Test
    fun ongoingForegroundAppAcrossEmptyWindowDoesNotInflateLaunchCountOrSkipWindowEnd() {
        val filter = OnDevicePrivacyFilter(InMemoryHmacProvider("usage-test-secret".toByteArray()))
        val aggregator = UsageEventAggregator(filter)
        val t0 = 1_700_000_000_000L

        val w1 = aggregator.processEvents(
            "sess-usage-2",
            "dev_123",
            listOf(RawUsageEventSample("com.Slack", "productivity", UsageEventAggregator.EVENT_ACTIVITY_RESUMED, t0)),
            windowEndMs = t0 + 30_000L,
        )
        val u1 = w1.records.first { it.signalName == "foreground_app_usage" }.value as Map<*, *>
        assertEquals(1, u1["launch_count"])
        assertEquals(30_000L, u1["foreground_ms"])

        // Next 30s window has no new events; app remains in foreground -> launch_count must be 0, cursor == windowEndMs.
        val w2 = aggregator.processEvents("sess-usage-2", "dev_123", emptyList(), windowEndMs = t0 + 60_000L)
        assertEquals(t0 + 60_000L, w2.nextCursorMs)
        val u2 = w2.records.first { it.signalName == "foreground_app_usage" }.value as Map<*, *>
        assertEquals(0, u2["launch_count"])
        assertEquals(30_000L, u2["foreground_ms"])
    }
}
