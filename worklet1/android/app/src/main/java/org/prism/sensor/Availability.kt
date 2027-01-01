package org.prism.sensor

data class SignalAvailability(
    val signalName: String,
    val status: String,
    val permissionState: String,
    val reason: String? = null,
)

class AvailabilityManager {
    private val signals = mutableMapOf<String, SignalAvailability>()

    @Synchronized
    fun update(value: SignalAvailability) { signals[value.signalName] = value }

    @Synchronized
    fun get(name: String) = signals[name] ?: SignalAvailability(
        name, "not_yet_verified", "unknown", "No source adapter reported availability"
    )

    @Synchronized
    fun snapshot(): List<SignalAvailability> = signals.values.sortedBy { it.signalName }
}
