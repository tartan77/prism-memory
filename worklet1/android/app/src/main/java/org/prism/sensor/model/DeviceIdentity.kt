package org.prism.sensor.model

import android.content.Context
import org.prism.sensor.privacy.HmacProvider
import java.util.UUID

class DeviceIdentity(
    context: Context,
    private val hmacProvider: HmacProvider,
) {
    private val prefs = context.applicationContext.getSharedPreferences("prism_device_identity", Context.MODE_PRIVATE)

    val deviceRef: String by lazy {
        val existing = prefs.getString("device_ref", null)
        if (!existing.isNullOrBlank()) return@lazy existing
        val seed = prefs.getString("install_seed", null) ?: UUID.randomUUID().toString().also {
            prefs.edit().putString("install_seed", it).apply()
        }
        val derived = "dev_${hmacProvider.hmacSha256Hex(seed).take(16)}"
        prefs.edit().putString("device_ref", derived).apply()
        derived
    }
}
