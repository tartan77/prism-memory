package org.prism.sensor.network

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.net.URI
import java.net.URLDecoder
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

data class PairingUriPayload(
    val hubId: String,
    val host: String,
    val port: Int,
    val tlsSpkiSha256: String,
    val pin: String,
)

data class PairedHubConfig(
    val hubId: String,
    val host: String,
    val port: Int,
    val tlsSpkiSha256: String,
    val bearerToken: String,
    val deviceRef: String,
    val pairedAtMs: Long,
) {
    fun baseUrl(): String {
        val formattedHost = if (host.contains(':') && !host.startsWith("[")) "[$host]" else host
        return "https://$formattedHost:$port"
    }
}

object PairingUriParser {
    /** Hub ingest port used when a pairing link or manual entry omits one. */
    const val DEFAULT_PORT = 8443

    /** Digits in the hub-issued pairing PIN. */
    const val PIN_LENGTH = 6

    fun parse(rawUri: String): PairingUriPayload {
        val trimmed = rawUri.trim()
        require(trimmed.startsWith("prism://pair")) { "Pairing URI must start with prism://pair" }
        val uri = URI(trimmed)
        val query = uri.rawQuery ?: throw IllegalArgumentException("Missing pairing query parameters")
        val params = LinkedHashMap<String, String>()
        for (pair in query.split("&")) {
            val idx = pair.indexOf('=')
            if (idx <= 0) continue
            val k = URLDecoder.decode(pair.substring(0, idx), "UTF-8")
            val v = URLDecoder.decode(pair.substring(idx + 1), "UTF-8")
            params[k] = v
        }
        val hubId = params["hub_id"]?.trim().orEmpty()
        val host = params["host"]?.trim().orEmpty()
        val port = params["port"]?.toIntOrNull() ?: DEFAULT_PORT
        val tlsFp = params["tls_fp"]?.trim().orEmpty()
        val pin = params["pin"]?.trim().orEmpty()
        require(hubId.isNotEmpty()) { "hub_id is required" }
        require(host.isNotEmpty()) { "host is required" }
        require(port in 1..65535) { "port must be in 1..65535" }
        require(tlsFp.isNotEmpty()) { "tls_fp is required" }
        require(pin.isNotEmpty()) { "pin is required" }
        return PairingUriPayload(hubId = hubId, host = host, port = port, tlsSpkiSha256 = tlsFp, pin = pin)
    }
}

interface KeyValueBackend {
    fun putString(key: String, value: String)
    fun getString(key: String): String?
    fun remove(key: String)
}

class AndroidKeystorePreferencesBackend(
    context: Context,
    prefsName: String = "prism_pairing_secure_prefs",
    private val keyAlias: String = "prism_pairing_aes_gcm_v1",
) : KeyValueBackend {
    private val lock = Any()
    private val prefs = context.applicationContext.getSharedPreferences(prefsName, Context.MODE_PRIVATE)

    private fun getOrCreateAesKey(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val existing = ks.getKey(keyAlias, null) as? SecretKey
        if (existing != null) return existing
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        gen.init(
            KeyGenParameterSpec.Builder(
                keyAlias,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build()
        )
        return gen.generateKey()
    }

    override fun putString(key: String, value: String) = synchronized(lock) {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, getOrCreateAesKey())
        val iv = cipher.iv
        val ciphertext = cipher.doFinal(value.toByteArray(Charsets.UTF_8))
        val encoded = Base64.encodeToString(iv, Base64.NO_WRAP) + ":" + Base64.encodeToString(ciphertext, Base64.NO_WRAP)
        prefs.edit().putString(key, encoded).apply()
    }

    override fun getString(key: String): String? = synchronized(lock) {
        val raw = prefs.getString(key, null) ?: return null
        val parts = raw.split(":", limit = 2)
        if (parts.size != 2) return null
        return try {
            val iv = Base64.decode(parts[0], Base64.NO_WRAP)
            val ciphertext = Base64.decode(parts[1], Base64.NO_WRAP)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, getOrCreateAesKey(), GCMParameterSpec(128, iv))
            String(cipher.doFinal(ciphertext), Charsets.UTF_8)
        } catch (_: Throwable) {
            null
        }
    }

    override fun remove(key: String) = synchronized(lock) {
        prefs.edit().remove(key).apply()
    }
}

class InMemoryKeyValueBackend : KeyValueBackend {
    private val map = LinkedHashMap<String, String>()
    override fun putString(key: String, value: String) { map[key] = value }
    override fun getString(key: String): String? = map[key]
    override fun remove(key: String) { map.remove(key) }
}

class PairingConfigStore(
    private val backend: KeyValueBackend,
) {
    private val lock = Any()
    @Volatile private var cacheInitialized = false
    @Volatile private var cached: PairedHubConfig? = null

    fun save(config: PairedHubConfig) = synchronized(lock) {
        backend.putString("hub_id", config.hubId)
        backend.putString("host", config.host)
        backend.putString("port", config.port.toString())
        backend.putString("tls_fp", config.tlsSpkiSha256)
        backend.putString("bearer_token", config.bearerToken)
        backend.putString("device_ref", config.deviceRef)
        backend.putString("paired_at_ms", config.pairedAtMs.toString())
        cached = config
        cacheInitialized = true
    }

    fun updateDiscoveredAddress(hubId: String, host: String, port: Int): PairedHubConfig? = synchronized(lock) {
        val current = loadLocked() ?: return null
        if (current.hubId != hubId) return current
        val updated = current.copy(host = host, port = port)
        save(updated)
        return updated
    }

    fun load(): PairedHubConfig? {
        if (cacheInitialized) return cached
        return synchronized(lock) { loadLocked() }
    }

    private fun loadLocked(): PairedHubConfig? {
        if (cacheInitialized) return cached
        val hubId = backend.getString("hub_id")
        val host = backend.getString("host")
        val port = backend.getString("port")?.toIntOrNull()
        val tlsFp = backend.getString("tls_fp")
        val token = backend.getString("bearer_token")
        val deviceRef = backend.getString("device_ref")
        val pairedAt = backend.getString("paired_at_ms")?.toLongOrNull() ?: 0L
        val loaded = if (hubId != null && host != null && port != null && tlsFp != null && token != null && deviceRef != null) {
            PairedHubConfig(hubId, host, port, tlsFp, token, deviceRef, pairedAt)
        } else {
            null
        }
        cached = loaded
        cacheInitialized = true
        return loaded
    }

    fun clear() = synchronized(lock) {
        listOf("hub_id", "host", "port", "tls_fp", "bearer_token", "device_ref", "paired_at_ms").forEach {
            backend.remove(it)
        }
        cached = null
        cacheInitialized = true
    }
}
