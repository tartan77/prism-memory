package org.prism.sensor

import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.prism.sensor.clock.ClockAnchor
import org.prism.sensor.model.BatchEnvelopeBuilder
import org.prism.sensor.model.PackagePseudonymMode
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.network.BatchUploadResult
import org.prism.sensor.network.InMemoryKeyValueBackend
import org.prism.sensor.network.PairingConfigStore
import org.prism.sensor.network.PairingUriParser
import org.prism.sensor.network.PinnedHttpClient
import org.prism.sensor.storage.DropTracker
import java.io.ByteArrayInputStream
import java.security.cert.CertificateException
import java.time.Instant
import java.util.zip.GZIPInputStream
import javax.net.ssl.SSLHandshakeException

class PairingAndPinnedHttpClientTest {

    @Test
    fun parsesPairingUriAndPersistsConfig() {
        val uri = "prism://pair?hub_id=hub-01&host=192.168.1.42&port=8443&tls_fp=abc%2B123%2F%3D&pin=654321"
        val parsed = PairingUriParser.parse(uri)
        assertEquals("hub-01", parsed.hubId)
        assertEquals("192.168.1.42", parsed.host)
        assertEquals(8443, parsed.port)
        assertEquals("abc+123/=", parsed.tlsSpkiSha256)
        assertEquals("654321", parsed.pin)

        val store = PairingConfigStore(InMemoryKeyValueBackend())
        val client = PinnedHttpClient()
        val cert = HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build()
        val pin = PinnedHttpClient.spkiSha256Base64(cert.certificate)
        assertTrue(pin.isNotEmpty())

        val serverCerts = HandshakeCertificates.Builder().heldCertificate(cert).build()
        MockWebServer().use { server ->
            server.useHttps(serverCerts.sslSocketFactory(), false)
            server.enqueue(
                MockResponse().setResponseCode(200).setBody(
                    JSONObject()
                        .put("hub_id", "hub-01")
                        .put("device_ref", "dev_001")
                        .put("token", "tok_secret_123")
                        .put("tls_spki_sha256", pin)
                        .toString()
                )
            )
            server.start()

            val cfg = client.pair("127.0.0.1", server.port, pin, "dev_001", "654321")
            store.save(cfg)
            assertNotNull(store.load())
            assertEquals("tok_secret_123", store.load()!!.bearerToken)

            store.updateDiscoveredAddress("hub-01", "192.168.1.99", 9443)
            assertEquals("192.168.1.99", store.load()!!.host)
            assertEquals(9443, store.load()!!.port)

            store.clear()
            assertNull(store.load())
        }
    }

    @Test
    fun rejectsMismatchedTlsSpkiPinAndUploadsGzipBatchWhenPinMatches() {
        val cert = HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build()
        val realPin = PinnedHttpClient.spkiSha256Base64(cert.certificate)
        val wrongCert = HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build()
        val wrongPin = PinnedHttpClient.spkiSha256Base64(wrongCert.certificate)

        val serverCerts = HandshakeCertificates.Builder().heldCertificate(cert).build()
        MockWebServer().use { server ->
            server.useHttps(serverCerts.sslSocketFactory(), false)
            server.enqueue(MockResponse().setResponseCode(200).setBody("""{"status":"ok"}"""))
            server.enqueue(
                MockResponse().setResponseCode(200).setBody(
                    JSONObject()
                        .put("batch_id", "b-1")
                        .put("acked_event_ids", JSONArray(listOf("ev-1")))
                        .put("duplicate_event_ids", JSONArray())
                        .put("rejected_event_ids", JSONArray())
                        .toString()
                )
            )
            server.enqueue(MockResponse().setResponseCode(401).setBody("unauthorized"))
            server.start()

            val client = PinnedHttpClient()

            // Negative security test: mismatched SPKI pin must fail TLS handshake.
            try {
                client.checkHealth("127.0.0.1", server.port, wrongPin)
                fail("Expected TLS pin mismatch exception")
            } catch (ex: Exception) {
                assertTrue(
                    "Unexpected exception type: ${ex::class.java.name}",
                    ex is SSLHandshakeException || ex is CertificateException || ex.cause is CertificateException,
                )
            }

            // Positive test: matching SPKI pin passes health and gzipped batch upload.
            val health = client.checkHealth("127.0.0.1", server.port, realPin)
            assertEquals("ok", health.getString("status"))
            server.takeRequest() // consume health request

            val cfg = org.prism.sensor.network.PairedHubConfig(
                hubId = "hub-01",
                host = "127.0.0.1",
                port = server.port,
                tlsSpkiSha256 = realPin,
                bearerToken = "tok_123",
                deviceRef = "dev_001",
                pairedAtMs = 1L,
            )
            val ev = SensorEventRecord("s1", "screen_state", Instant.parse("2026-12-14T10:00:00Z"), true, "boolean", eventId = "ev-1")
            val env = BatchEnvelopeBuilder.build(
                batchId = "b-1",
                batchSeq = 1L,
                deviceRef = "dev_001",
                sessionId = "s1",
                sentAtUnixMs = 1_700_000_000_000L,
                clockAnchor = ClockAnchor().currentSnapshot(),
                pseudonymMode = PackagePseudonymMode.HMAC_SHA256_CATEGORY,
                availabilitySnapshot = emptyList(),
                dropStats = DropTracker().peekSnapshot(),
                eventsJson = listOf(ev.toJson()),
            )
            val res = client.uploadBatch(cfg, env)
            assertTrue(res is BatchUploadResult.Accepted)
            assertEquals(listOf("ev-1"), (res as BatchUploadResult.Accepted).ackedEventIds)

            val recorded = server.takeRequest()
            assertEquals("Bearer tok_123", recorded.getHeader("Authorization"))
            assertEquals("gzip", recorded.getHeader("Content-Encoding"))
            val bodyJson = JSONObject(GZIPInputStream(ByteArrayInputStream(recorded.body.readByteArray())).bufferedReader().readText())
            assertEquals("b-1", bodyJson.getString("batch_id"))

            val unauth = client.uploadBatch(cfg, env)
            assertTrue(unauth is BatchUploadResult.Unauthorized)
        }
    }

    @Test
    fun reusesOneClientPerHubPin() {
        val http = PinnedHttpClient()
        val pin = java.util.Base64.getEncoder().encodeToString(ByteArray(32))
        assertSame(http.pinnedClient(pin), http.pinnedClient("sha256/$pin"))
    }
}
