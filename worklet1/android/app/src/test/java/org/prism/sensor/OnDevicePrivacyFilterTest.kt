package org.prism.sensor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.model.PackagePseudonymMode
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.InMemoryHmacProvider
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import java.time.Instant

class OnDevicePrivacyFilterTest {

    private val hmac = InMemoryHmacProvider("test-secret-key-32-bytes-minimum".toByteArray())

    @Test
    fun pseudonymizesPackageNamesDeterministicallyWithoutLeakingRawPackage() {
        val filter = OnDevicePrivacyFilter(hmac, PackagePseudonymMode.HMAC_SHA256_CATEGORY)
        val (category1, tok1) = filter.pseudonymizePackage("com.whatsapp", "Social")
        val (category2, tok2) = filter.pseudonymizePackage("com.whatsapp", "Social")
        val (_, tok3) = filter.pseudonymizePackage("com.slack", "Productivity")

        assertEquals("social", category1)
        assertEquals("social", category2)
        assertTrue(tok1.startsWith("pkg_"))
        assertEquals(20, tok1.length)
        assertEquals(tok1, tok2)
        assertNotEquals(tok1, tok3)
        assertFalse(tok1.contains("whatsapp"))
    }

    @Test
    fun categoryOnlyModeSuppressesPackageHash() {
        val filter = OnDevicePrivacyFilter(hmac, PackagePseudonymMode.CATEGORY_ONLY)
        val (cat, tok) = filter.pseudonymizePackage("com.whatsapp", "Social")
        assertEquals("social", cat)
        assertEquals("category_only", tok)
    }

    @Test
    fun stripsForbiddenRawKeysAndPseudonymizesAccidentalPackageFields() {
        val filter = OnDevicePrivacyFilter(hmac, PackagePseudonymMode.HMAC_SHA256_CATEGORY)
        val dirty = SensorEventRecord(
            sessionId = "s1",
            signalName = "foreground_app_usage",
            eventTime = Instant.parse("2026-12-14T10:00:00Z"),
            value = mapOf(
                "package_name" to "com.whatsapp.messenger",
                "track_title" to "Secret Song",
                "artist" to "Secret Artist",
                "notification_body" to "Meet at 5pm",
                "free_text" to "private note",
                "ssid" to "CorpWiFi",
                "duration_s" to 12.5,
            ),
            unit = "s",
            metadata = mapOf(
                "raw_package_name" to "com.whatsapp.messenger",
                "from_package" to "com.google.android.gm",
                "safe_key" to "ok",
            ),
        )

        val clean = filter.sanitizeEvent(dirty)
        val jsonStr = clean.toJson().toString()
        assertFalse(jsonStr.contains("com.whatsapp"))
        assertFalse(jsonStr.contains("com.google.android.gm"))
        assertFalse(jsonStr.contains("Secret Song"))
        assertFalse(jsonStr.contains("Secret Artist"))
        assertFalse(jsonStr.contains("Meet at 5pm"))
        assertFalse(jsonStr.contains("private note"))
        assertFalse(jsonStr.contains("CorpWiFi"))
        assertTrue(jsonStr.contains("package_hmac"))
        assertTrue(jsonStr.contains("from_pkg_hmac"))
        assertTrue(jsonStr.contains("safe_key"))
    }
}
