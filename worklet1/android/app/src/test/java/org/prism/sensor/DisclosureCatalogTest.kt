package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.consent.Destination
import org.prism.sensor.consent.DisclosureCatalog

class DisclosureCatalogTest {

    @Test
    fun `catalog covers every collector signal`() {
        val missing = COLLECTED_SIGNALS - DisclosureCatalog.signalNames()
        assertTrue("Undisclosed signals: $missing", missing.isEmpty())
    }

    @Test
    fun `every entry has non-blank whatCollected and retention`() {
        DisclosureCatalog.entries.forEach {
            assertTrue(it.signalName, it.whatCollected.isNotBlank())
            assertTrue(it.signalName, it.retention.isNotBlank())
        }
    }

    @Test
    fun `notifications disclose both the on-device raw content and the derived upload`() {
        assertEquals(
            setOf(Destination.ON_DEVICE_ONLY, Destination.DERIVED_TO_HUB),
            DisclosureCatalog.entries.filter { it.signalName == "notification_event" }.map { it.destination }.toSet(),
        )
    }

    @Test
    fun `calls disclose both the on-device name and the derived upload`() {
        assertEquals(
            setOf(Destination.ON_DEVICE_ONLY, Destination.DERIVED_TO_HUB),
            DisclosureCatalog.entries.filter { it.signalName == "call_event" }.map { it.destination }.toSet(),
        )
    }

    @Test
    fun `nothing about audio, video or media is collected`() {
        val media = DisclosureCatalog.signalNames().filter { name -> listOf("media", "audio", "video").any { it in name } }
        assertEquals(emptyList<String>(), media)
    }

    private companion object {
        val COLLECTED_SIGNALS = setOf(
            "notification_event", "call_event", "accelerometer", "gyroscope", "device_orientation", "screen_state",
            "screen_interaction", "battery_level", "charging_state", "network_connectivity",
            "dnd_state", "ringer_mode",
            "foreground_app_usage", "app_switches", "activity_recognition",
            "self_report",
            // Also emitted by this build: Health Connect sync and queue/session bookkeeping.
            "heart_rate", "sleep_summary", "activity_summary", "session_heartbeat", "drop_report",
        )
    }
}
