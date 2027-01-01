package org.prism.sensor

import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.prism.sensor.network.LatestConclusion
import org.prism.sensor.network.PairedHubConfig
import org.prism.sensor.network.PinnedHttpClient

class LatestConclusionClientTest {

    private val latestBody = """
        {"session_id":"sess 1","window_start":"2026-12-15T04:30:00Z","window_end":"2026-12-15T04:30:30Z",
         "reasoning_status":"completed","summary":"Phone is stationary.",
         "inferences":[{"label":"stationary","confidence":0.7,"description":"Low motion variance."}],
         "factors":{"movement":{"state":"stationary","status":"observed","confidence":0.55},
                    "media":{"state":"unknown","status":"unavailable","confidence":null}},
         "uncertainties":[],"processed_at":"2026-12-15T04:31:05Z","pending_windows":1}
    """.trimIndent()

    private fun withServer(vararg responses: MockResponse, block: (MockWebServer, PairedHubConfig) -> Unit) {
        val cert = HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build()
        val pin = PinnedHttpClient.spkiSha256Base64(cert.certificate)
        MockWebServer().use { server ->
            server.useHttps(HandshakeCertificates.Builder().heldCertificate(cert).build().sslSocketFactory(), false)
            responses.forEach { server.enqueue(it) }
            server.start()
            val cfg = PairedHubConfig("hub-01", "127.0.0.1", server.port, pin, "tok_123", "dev_001", 1L)
            block(server, cfg)
        }
    }

    @Test
    fun fetchLatestParses200() = withServer(MockResponse().setResponseCode(200).setBody(latestBody)) { server, cfg ->
        val latest = PinnedHttpClient().fetchLatest(cfg, "sess 1")!!
        assertEquals("Phone is stationary.", latest.summary)
        assertEquals("completed", latest.reasoningStatus)
        assertEquals("2026-12-15T04:30:00Z", latest.windowStart)
        assertEquals(1, latest.pendingWindows)
        assertEquals("stationary", latest.inferences.single().label)
        assertEquals(0.7, latest.inferences.single().confidence!!, 1e-9)
        assertEquals("stationary", latest.factors.getValue("movement").state)
        assertEquals(2, latest.factors.size)
        val req = server.takeRequest()
        assertEquals("Bearer tok_123", req.getHeader("Authorization"))
        assertEquals("/api/v1/sessions/sess%201/latest", req.path)
    }

    @Test
    fun fetchLatestReturnsNullOn204() = withServer(MockResponse().setResponseCode(204)) { _, cfg ->
        assertNull(PinnedHttpClient().fetchLatest(cfg, "s1"))
    }

    @Test
    fun fetchLatestThrowsOn500() = withServer(MockResponse().setResponseCode(500).setBody("boom")) { _, cfg ->
        try {
            PinnedHttpClient().fetchLatest(cfg, "s1")
            fail("expected IllegalStateException")
        } catch (ex: IllegalStateException) {
            assertTrue(ex.message!!.contains("500"))
        }
    }

    @Test
    fun fromJsonToleratesNullConfidence() {
        val latest = LatestConclusion.fromJson(JSONObject(latestBody))
        assertNull(latest.factors.getValue("media").confidence)
        assertEquals("unavailable", latest.factors.getValue("media").status)
    }
}
