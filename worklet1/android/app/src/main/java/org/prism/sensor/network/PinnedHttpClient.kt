package org.prism.sensor.network

import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.sse.EventSource
import okhttp3.sse.EventSourceListener
import okhttp3.sse.EventSources
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.Base64
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.zip.GZIPOutputStream
import javax.net.ssl.SSLContext
import javax.net.ssl.X509TrustManager

sealed class BatchUploadResult {
    data class Accepted(
        val batchId: String,
        val ackedEventIds: List<String>,
        val duplicateEventIds: List<String>,
        val rejectedEventIds: List<String>,
    ) : BatchUploadResult()

    data class Unauthorized(val code: Int, val detail: String) : BatchUploadResult()
    data class RejectedClientError(val code: Int, val detail: String) : BatchUploadResult()
    data class TransientError(val code: Int, val detail: String) : BatchUploadResult()
}

class PinnedHttpClient {

    private val clients = ConcurrentHashMap<String, OkHttpClient>()

    /** One client per pin: each client owns threads and pooled sockets, so building one per request leaks them. */
    fun pinnedClient(tlsSpkiSha256: String): OkHttpClient =
        clients.computeIfAbsent(normalizePin(tlsSpkiSha256), ::buildPinnedOkHttp)

    private fun buildPinnedOkHttp(cleanPin: String): OkHttpClient {
        val expectedDigest = Base64.getDecoder().decode(cleanPin)

        val trustManager = object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                throw CertificateException("Client auth not supported")
            }

            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                if (chain.isNullOrEmpty()) throw CertificateException("Empty server certificate chain")
                val leaf = chain[0]
                leaf.checkValidity()
                val actualDigest = MessageDigest.getInstance("SHA-256").digest(leaf.publicKey.encoded)
                if (!MessageDigest.isEqual(actualDigest, expectedDigest)) {
                    val actualB64 = Base64.getEncoder().encodeToString(actualDigest)
                    throw CertificateException("SPKI SHA-256 pin mismatch: expected=$cleanPin actual=$actualB64")
                }
            }

            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        }

        val sslContext = SSLContext.getInstance("TLS")
        sslContext.init(null, arrayOf(trustManager), SecureRandom())

        // Strict SPKI SHA-256 pinning is enforced in PinningTrustManager.checkServerTrusted(),
        // and OkHttp's default OkHostnameVerifier enforces SAN matching for host/IP.
        return OkHttpClient.Builder()
            .sslSocketFactory(sslContext.socketFactory, trustManager)
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(20, TimeUnit.SECONDS)
            .writeTimeout(20, TimeUnit.SECONDS)
            .build()
    }

    fun checkHealth(host: String, port: Int, tlsSpkiSha256: String): JSONObject {
        val client = pinnedClient(tlsSpkiSha256)
        val formattedHost = if (host.contains(':') && !host.startsWith("[")) "[$host]" else host
        val req = Request.Builder()
            .url("https://$formattedHost:$port/api/v1/health")
            .get()
            .build()
        client.newCall(req).execute().use { resp ->
            val body = resp.body?.string().orEmpty()
            if (!resp.isSuccessful) {
                throw IllegalStateException("Health check failed (${resp.code}): $body")
            }
            return JSONObject(body)
        }
    }

    fun pair(
        host: String,
        port: Int,
        tlsSpkiSha256: String,
        deviceRef: String,
        pin: String,
    ): PairedHubConfig {
        val client = pinnedClient(tlsSpkiSha256)
        val formattedHost = if (host.contains(':') && !host.startsWith("[")) "[$host]" else host
        val payload = JSONObject()
            .put("device_ref", deviceRef)
            .put("pin", pin)
            .toString()
        val req = Request.Builder()
            .url("https://$formattedHost:$port/api/v1/pair")
            .post(payload.toRequestBody(JSON_MEDIA_TYPE))
            .build()
        client.newCall(req).execute().use { resp ->
            val bodyStr = resp.body?.string().orEmpty()
            if (!resp.isSuccessful) {
                throw IllegalStateException("Pairing failed (${resp.code}): $bodyStr")
            }
            val json = JSONObject(bodyStr)
            return PairedHubConfig(
                hubId = json.getString("hub_id"),
                host = host,
                port = port,
                tlsSpkiSha256 = normalizePin(tlsSpkiSha256),
                bearerToken = json.getString("token"),
                deviceRef = json.optString("device_ref", deviceRef),
                pairedAtMs = System.currentTimeMillis(),
            )
        }
    }

    fun uploadBatch(config: PairedHubConfig, batchJson: JSONObject): BatchUploadResult {
        val client = pinnedClient(config.tlsSpkiSha256)
        val gzBytes = gzipBytes(batchJson.toString().toByteArray(Charsets.UTF_8))
        val req = Request.Builder()
            .url("${config.baseUrl()}/api/v1/sensor/batches")
            .header("Authorization", "Bearer ${config.bearerToken}")
            .header("Content-Encoding", "gzip")
            .post(gzBytes.toRequestBody(JSON_MEDIA_TYPE))
            .build()

        client.newCall(req).execute().use { resp ->
            val bodyStr = resp.body?.string().orEmpty()
            return when {
                resp.isSuccessful -> {
                    val obj = JSONObject(bodyStr)
                    BatchUploadResult.Accepted(
                        batchId = obj.optString("batch_id", batchJson.optString("batch_id")),
                        ackedEventIds = obj.optJSONArray("acked_event_ids").toStringList(),
                        duplicateEventIds = obj.optJSONArray("duplicate_event_ids").toStringList(),
                        rejectedEventIds = obj.optJSONArray("rejected_event_ids").toStringList(),
                    )
                }
                resp.code == 401 || resp.code == 403 -> BatchUploadResult.Unauthorized(resp.code, bodyStr)
                resp.code in 400..499 -> BatchUploadResult.RejectedClientError(resp.code, bodyStr)
                else -> BatchUploadResult.TransientError(resp.code, bodyStr)
            }
        }
    }

    /** Newest processed window for [sessionId]; null while the hub has none yet (204). */
    fun fetchLatest(config: PairedHubConfig, sessionId: String): LatestConclusion? {
        val client = pinnedClient(config.tlsSpkiSha256)
        val url = config.baseUrl().toHttpUrl().newBuilder()
            .addPathSegments("api/v1/sessions")
            .addPathSegment(sessionId)
            .addPathSegment("latest")
            .build()
        val req = Request.Builder()
            .url(url)
            .header("Authorization", "Bearer ${config.bearerToken}")
            .get()
            .build()
        client.newCall(req).execute().use { resp ->
            return when {
                resp.code == 204 -> null
                resp.isSuccessful -> LatestConclusion.fromJson(JSONObject(resp.body?.string().orEmpty()))
                else -> throw IllegalStateException("Latest fetch failed (${resp.code})")
            }
        }
    }

    /**
     * Opens the hub's server-sent event stream of processed windows for [sessionId].
     * [onClosed] runs once, with null on a clean close or the failure otherwise.
     */
    fun openLatestStream(
        config: PairedHubConfig,
        sessionId: String,
        onResult: (LatestConclusion) -> Unit,
        onClosed: (Throwable?) -> Unit,
    ): EventSource {
        val client = pinnedClient(config.tlsSpkiSha256).newBuilder()
            // Hub sends a keep-alive every 15 s; three missed ones means the stream is dead.
            .readTimeout(45, TimeUnit.SECONDS)
            .build()
        val url = config.baseUrl().toHttpUrl().newBuilder()
            .addPathSegments("api/v1/sessions")
            .addPathSegment(sessionId)
            .addPathSegment("stream")
            .build()
        val req = Request.Builder()
            .url(url)
            .header("Authorization", "Bearer ${config.bearerToken}")
            .header("Accept", "text/event-stream")
            .build()
        val listener = object : EventSourceListener() {
            override fun onEvent(eventSource: EventSource, id: String?, type: String?, data: String) {
                if (type != "window_result") return
                runCatching { LatestConclusion.fromJson(JSONObject(data)) }.onSuccess(onResult)
            }

            override fun onClosed(eventSource: EventSource) = onClosed(null)

            override fun onFailure(eventSource: EventSource, t: Throwable?, response: Response?) {
                onClosed(t ?: IllegalStateException("Stream failed (${response?.code})"))
            }
        }
        return EventSources.createFactory(client).newEventSource(req, listener)
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        fun normalizePin(raw: String): String {
            val trimmed = raw.trim()
            return if (trimmed.startsWith("sha256/", ignoreCase = true)) {
                trimmed.substring(7)
            } else {
                trimmed
            }
        }

        fun spkiSha256Base64(cert: X509Certificate): String {
            val digest = MessageDigest.getInstance("SHA-256").digest(cert.publicKey.encoded)
            return Base64.getEncoder().encodeToString(digest)
        }

        private fun gzipBytes(input: ByteArray): ByteArray {
            val baos = ByteArrayOutputStream()
            GZIPOutputStream(baos).use { it.write(input) }
            return baos.toByteArray()
        }

        private fun JSONArray?.toStringList(): List<String> {
            if (this == null) return emptyList()
            val out = ArrayList<String>(length())
            for (i in 0 until length()) {
                val s = optString(i, "")
                if (s.isNotEmpty()) out.add(s)
            }
            return out
        }
    }
}
