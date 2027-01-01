package org.prism.sensor

import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.network.LatestConclusion
import org.prism.sensor.network.PairedHubConfig
import org.prism.sensor.network.PinnedHttpClient
import org.prism.sensor.network.StreamBackoff
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class LatestStreamTest {

    private fun withServer(response: MockResponse, block: (MockWebServer, PairedHubConfig) -> Unit) {
        val cert = HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build()
        val pin = PinnedHttpClient.spkiSha256Base64(cert.certificate)
        MockWebServer().use { server ->
            server.useHttps(HandshakeCertificates.Builder().heldCertificate(cert).build().sslSocketFactory(), false)
            server.enqueue(response)
            server.start()
            block(server, PairedHubConfig("hub-01", "127.0.0.1", server.port, pin, "tok_123", "dev_001", 1L))
        }
    }

    @Test
    fun streamDeliversWindowResult() {
        val body = ": keep-alive\n\nevent: window_result\n" +
            "data: {\"window_start\":\"2026-12-15T04:30:00Z\",\"window_end\":\"2026-12-15T04:30:30Z\"," +
            "\"reasoning_status\":\"completed\",\"summary\":\"Phone is stationary.\",\"inferences\":[],\"factors\":{}," +
            "\"processed_at\":\"2026-12-15T04:31:05Z\",\"pending_windows\":0}\n\n"
        withServer(MockResponse().setHeader("Content-Type", "text/event-stream").setBody(body)) { server, cfg ->
            val got = AtomicReference<LatestConclusion>()
            val latch = CountDownLatch(1)
            val source = PinnedHttpClient().openLatestStream(cfg, "s1", onResult = {
                got.set(it)
                latch.countDown()
            }, onClosed = {})
            assertTrue(latch.await(5, TimeUnit.SECONDS))
            source.cancel()
            assertEquals("Phone is stationary.", got.get().summary)
            val req = server.takeRequest()
            assertEquals("/api/v1/sessions/s1/stream", req.path)
            assertEquals("Bearer tok_123", req.getHeader("Authorization"))
        }
    }

    @Test
    fun streamFailureCallsOnClosed() {
        withServer(MockResponse().setResponseCode(500).setBody("boom")) { _, cfg ->
            val error = AtomicReference<Throwable?>()
            val latch = CountDownLatch(1)
            PinnedHttpClient().openLatestStream(cfg, "s1", onResult = {}, onClosed = {
                error.set(it)
                latch.countDown()
            })
            assertTrue(latch.await(5, TimeUnit.SECONDS))
            assertNotNull(error.get())
        }
    }

    @Test
    fun backoffDoublesToCapAndResets() {
        val b = StreamBackoff()
        assertEquals(listOf(5_000L, 10_000L, 20_000L, 40_000L, 60_000L, 60_000L), List(6) { b.next() })
        b.reset()
        assertEquals(5_000L, b.next())
    }
}
