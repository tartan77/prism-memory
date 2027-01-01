package org.prism.sensor.consent

/** Where a disclosed item ends up. DERIVED_TO_HUB covers everything that leaves the phone. */
enum class Destination { ON_DEVICE_ONLY, DERIVED_TO_HUB }

data class SignalDisclosure(
    val signalName: String,
    val whatCollected: String,
    val destination: Destination,
    val retention: String,
)

/**
 * The single list of everything this build can collect; the consent screen renders it.
 * Add or change an entry whenever a collector does. Pure Kotlin so it is unit-testable.
 */
object DisclosureCatalog {
    /**
     * Raise when something new is collected, so participants are asked again.
     * 2: added calls. 3: caller names kept on the phone, optional call history.
     * 4: added Do Not Disturb state and ringer mode.
     */
    const val VERSION = 4

    private const val QUEUE =
        "Queued on this phone (up to 150 MB, uploaded and lower-priority data is " +
            "removed first when full), including after upload. " +
            "The study team manages how long the hub keeps its copy."

    private fun hub(signalName: String, whatCollected: String, retention: String = QUEUE) =
        SignalDisclosure(signalName, whatCollected, Destination.DERIVED_TO_HUB, retention)

    val entries: List<SignalDisclosure> = listOf(
        SignalDisclosure(
            "notification_event",
            "The title and text of notifications from your apps, with the app name, time, category and type. " +
                "Title and text are stored encrypted. Pausing or stopping recording does not stop this: only " +
                "turning collection off in Settings, Privacy & data, or removing notification access does.",
            Destination.ON_DEVICE_ONLY,
            "The newest 500 notifications; older ones are deleted. All are deleted when you turn collection off.",
        ),
        hub(
            "notification_event",
            "For each notification: its time, a type (message, promo, reminder or other), the system category " +
                "and a scrambled app ID. Never the title or text.",
        ),
        SignalDisclosure(
            "call_event",
            "The caller's name or number as your phone shows it, with the time and outcome of each call, so PRISM can " +
                "show you who called. The name or number is stored encrypted and is never sent.",
            Destination.ON_DEVICE_ONLY,
            "The newest 500 calls; older ones are deleted. All are deleted when you turn collection off.",
        ),
        hub(
            "call_event",
            "For phone and internet calls that show a notification: when they ring, are answered, missed, " +
                "declined or end, how long they last, a scrambled app ID and a scrambled caller ID that shows when " +
                "the same caller calls again. Also how often they called in the last 24 hours and whether you called " +
                "back. If you switch on Call history: whether the caller is a saved contact, and a more exact outcome. " +
                "Never the caller's name or number, and never call audio.",
        ),
        hub(
            "device_and_session_id",
            "Sent along with your data: a pseudonymous reference for this phone and a session ID, so readings " +
                "can be grouped together. Not your name or phone number.",
        ),
        hub("accelerometer", "Raw motion sensor readings, about 20 per second."),
        hub("gyroscope", "Raw rotation sensor readings, about 20 per second."),
        hub("device_orientation", "Which way the phone is tilted and facing, about 10 times per second."),
        hub("screen_state", "When the screen turns on or off."),
        hub("screen_interaction", "When you unlock the phone."),
        hub("battery_level", "Battery percentage."),
        hub("charging_state", "Whether the phone is charging."),
        hub("dnd_state", "Whether Do Not Disturb is on."),
        hub("ringer_mode", "Ringer mode: normal, vibrate or silent."),
        hub("network_connectivity", "Connection type: Wi-Fi, mobile, ethernet or offline. No network names."),
        hub(
            "foreground_app_usage",
            "With Usage access: how long and how often apps are used, by category and scrambled app ID.",
        ),
        hub(
            "app_switches",
            "With Usage access: when you move between apps, by category and scrambled app ID.",
        ),
        hub(
            "activity_recognition",
            "With Physical activity permission: whether you are still, on foot or walking, and step counts.",
        ),
        hub(
            "self_report",
            "Only what you enter in a check-in: mood, energy, stress, activity and who you are with.",
        ),
        hub(
            "heart_rate",
            "If you connect Health Connect: heart rate readings with their times and a scrambled source app ID. " +
                "The first sync includes the previous 24 hours.",
        ),
        hub(
            "sleep_summary",
            "If you connect Health Connect: sleep start and end, length and number of stages.",
        ),
        hub(
            "activity_summary",
            "If you connect Health Connect: step counts and the time period they cover.",
        ),
        hub("session_heartbeat", "App health while recording: status, running time, clock drift and queue counts."),
        hub("drop_report", "How many readings were discarded because the phone's queue was full, and when."),
    )

    fun signalNames(): Set<String> = entries.mapTo(LinkedHashSet()) { it.signalName }
}
