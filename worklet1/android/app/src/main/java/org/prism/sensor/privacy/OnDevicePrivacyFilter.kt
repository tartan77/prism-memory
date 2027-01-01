package org.prism.sensor.privacy

import android.content.pm.ApplicationInfo
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import org.prism.sensor.model.PackagePseudonymMode
import org.prism.sensor.model.SensorEventRecord
import java.security.KeyStore
import javax.crypto.KeyGenerator
import javax.crypto.Mac
import javax.crypto.SecretKey
import javax.crypto.spec.SecretKeySpec

fun interface HmacProvider {
    fun hmacSha256Hex(input: String): String
}

class InMemoryHmacProvider(secretBytes: ByteArray) : HmacProvider {
    private val key = SecretKeySpec(secretBytes.copyOf(), "HmacSHA256")

    override fun hmacSha256Hex(input: String): String {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(key)
        return mac.doFinal(input.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }
    }
}

class AndroidKeyStoreHmacProvider(
    private val alias: String = "prism_pkg_hmac_v1",
) : HmacProvider {
    private val lock = Any()

    private fun getOrCreateKey(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val existing = ks.getKey(alias, null) as? SecretKey
        if (existing != null) return existing
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_HMAC_SHA256, "AndroidKeyStore")
        gen.init(
            KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_SIGN)
                .build()
        )
        return gen.generateKey()
    }

    override fun hmacSha256Hex(input: String): String = synchronized(lock) {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(getOrCreateKey())
        mac.doFinal(input.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }
    }
}

class OnDevicePrivacyFilter(
    private val hmacProvider: HmacProvider,
    val mode: PackagePseudonymMode = PackagePseudonymMode.HMAC_SHA256_CATEGORY,
) {
    fun pseudonymizePackage(packageName: String, appCategory: String): Pair<String, String> {
        val cleanCategory = appCategory.trim().lowercase().ifEmpty { "other" }
        val token = when (mode) {
            PackagePseudonymMode.CATEGORY_ONLY -> "category_only"
            PackagePseudonymMode.HMAC_SHA256_CATEGORY -> "pkg_${hmacProvider.hmacSha256Hex(packageName).take(16)}"
        }
        return cleanCategory to token
    }

    fun sanitizeEvent(record: SensorEventRecord): SensorEventRecord {
        val cleanValue = sanitizeValue(record.value) ?: emptyMap<String, Any>()
        val cleanMeta = sanitizeMap(record.metadata)
        return record.copy(value = cleanValue, metadata = cleanMeta)
    }

    private fun sanitizeValue(value: Any?): Any? = when (value) {
        is Map<*, *> -> sanitizeMap(value)
        is List<*> -> value.map { sanitizeValue(it) }
        else -> value
    }

    private fun sanitizeMap(input: Map<*, *>): Map<String, Any?> {
        val out = LinkedHashMap<String, Any?>()
        for ((k, v) in input) {
            val key = k?.toString() ?: continue
            val lower = key.trim().lowercase()
            if (lower in FORBIDDEN_RAW_KEYS) continue
            if ((lower == "package_name" || lower == "from_package" || lower == "to_package" || lower == "app_package") &&
                v is String && v.contains('.')
            ) {
                val (_, token) = pseudonymizePackage(v, "other")
                val outKey = when (lower) {
                    "from_package" -> "from_pkg_hmac"
                    "to_package" -> "to_pkg_hmac"
                    else -> "package_hmac"
                }
                out[outKey] = token
                continue
            }
            out[key] = sanitizeValue(v)
        }
        return out
    }

    companion object {
        val FORBIDDEN_RAW_KEYS = setOf(
            "raw_package_name",
            "track_title",
            "artist",
            "album",
            "notification_title",
            "notification_body",
            "message_body",
            "sms_body",
            "keystrokes",
            "free_text",
            "phone_number",
            "email",
            "ssid",
            "bssid",
        )

        fun mapAndroidAppCategory(category: Int): String = when (category) {
            ApplicationInfo.CATEGORY_GAME -> "games"
            ApplicationInfo.CATEGORY_IMAGE -> "entertainment"
            ApplicationInfo.CATEGORY_SOCIAL -> "social"
            ApplicationInfo.CATEGORY_NEWS -> "news"
            ApplicationInfo.CATEGORY_MAPS -> "travel"
            ApplicationInfo.CATEGORY_PRODUCTIVITY -> "productivity"
            ApplicationInfo.CATEGORY_ACCESSIBILITY -> "utilities"
            else -> "other"
        }
    }
}
