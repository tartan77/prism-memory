package org.prism.sensor.consent

import android.content.SharedPreferences

/** Whether the participant accepted the disclosure, and the master collection switch. */
class ConsentStore(private val prefs: SharedPreferences) {
    /** True only for the current [DisclosureCatalog.VERSION]: new kinds of data need a new acceptance. */
    var accepted: Boolean
        get() = prefs.getBoolean(KEY_ACCEPTED, false) && acceptedVersion >= DisclosureCatalog.VERSION
        set(value) = prefs.edit()
            .putBoolean(KEY_ACCEPTED, value)
            .putInt(KEY_VERSION, DisclosureCatalog.VERSION)
            .apply()

    /** The participant accepted before, but what is collected has changed since. */
    val acceptedOlderVersion: Boolean
        get() = prefs.getBoolean(KEY_ACCEPTED, false) && !accepted

    // Version 1 did not record a version.
    private val acceptedVersion: Int
        get() = prefs.getInt(KEY_VERSION, 1)

    /** Master switch. On by default once [accepted], off before that. */
    var collectionEnabled: Boolean
        get() = accepted && prefs.getBoolean(KEY_ENABLED, true)
        // commit, not apply: "off" must survive the process being killed right after the tap.
        set(value) {
            prefs.edit().putBoolean(KEY_ENABLED, value).commit()
        }

    val mayCollect: Boolean
        get() = shouldCollect(accepted, collectionEnabled)

    /** Optional: use the phone's call history to confirm how calls ended. Off until switched on. */
    var callLogEnabled: Boolean
        get() = prefs.getBoolean(KEY_CALL_LOG, false)
        set(value) = prefs.edit().putBoolean(KEY_CALL_LOG, value).apply()

    /** A requested raw-content purge that has not finished yet. */
    var purgePending: Boolean
        get() = prefs.getBoolean(KEY_PURGE_PENDING, false)
        set(value) {
            prefs.edit().putBoolean(KEY_PURGE_PENDING, value).commit()
        }

    /**
     * Turn the master switch off and record an owed raw-content purge in a single
     * durable write. Doing both in one [commit] closes the window where a process
     * death between two separate commits could leave collection off with stored
     * raw content but no pending purge, which [resumePendingPurge] would then skip.
     */
    fun disableAndMarkPurge() {
        prefs.edit()
            .putBoolean(KEY_ENABLED, false)
            .putBoolean(KEY_PURGE_PENDING, true)
            .commit()
    }

    private companion object {
        const val KEY_ACCEPTED = "accepted"
        const val KEY_VERSION = "accepted_version"
        const val KEY_ENABLED = "collection_enabled"
        const val KEY_CALL_LOG = "call_log_enabled"
        const val KEY_PURGE_PENDING = "purge_pending"
    }
}
