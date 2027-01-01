package org.prism.sensor

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.consent.ConsentStore

class ConsentStoreTest {
    private val prefs = FakePrefs()
    private val store = ConsentStore(prefs)

    @Test
    fun `collection is off until accepted`() {
        assertFalse(store.collectionEnabled)
        assertFalse(store.mayCollect)
        store.accepted = true
        assertTrue(store.collectionEnabled)
        assertTrue(store.mayCollect)
    }

    @Test
    fun `acceptance of an older disclosure must be renewed and keeps the off switch`() {
        // What version 1 wrote: no disclosure version.
        prefs.map["accepted"] = true
        prefs.map["collection_enabled"] = false
        assertFalse(store.accepted)
        assertTrue(store.acceptedOlderVersion)
        assertFalse(store.mayCollect)

        store.accepted = true
        assertTrue(store.accepted)
        assertFalse(store.acceptedOlderVersion)
        assertFalse("a switch turned off stays off", store.mayCollect)
    }

    @Test
    fun `disableAndMarkPurge turns off and records the purge in a single commit`() {
        store.accepted = true
        prefs.commits = 0

        store.disableAndMarkPurge()

        // Both must be durable so a crash can't leave collection off with raw content
        // stored but no pending purge for resumePendingPurge() to finish.
        assertFalse(store.collectionEnabled)
        assertTrue(store.purgePending)
        assertEquals("both keys written atomically", 1, prefs.commits)
    }
}

/** Minimal in-memory [SharedPreferences], counting commits, so no Robolectric is needed. */
private class FakePrefs : SharedPreferences {
    val map = HashMap<String, Any?>()
    var commits = 0

    override fun getAll(): MutableMap<String, *> = map
    override fun getString(key: String?, defValue: String?): String? = map[key] as? String ?: defValue

    @Suppress("UNCHECKED_CAST")
    override fun getStringSet(key: String?, defValues: MutableSet<String?>?): MutableSet<String?>? =
        map[key] as? MutableSet<String?> ?: defValues

    override fun getInt(key: String?, defValue: Int): Int = map[key] as? Int ?: defValue
    override fun getLong(key: String?, defValue: Long): Long = map[key] as? Long ?: defValue
    override fun getFloat(key: String?, defValue: Float): Float = map[key] as? Float ?: defValue
    override fun getBoolean(key: String?, defValue: Boolean): Boolean = map[key] as? Boolean ?: defValue
    override fun contains(key: String?): Boolean = map.containsKey(key)
    override fun edit(): SharedPreferences.Editor = FakeEditor(this)
    override fun registerOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}
    override fun unregisterOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}
}

private class FakeEditor(private val prefs: FakePrefs) : SharedPreferences.Editor {
    private val staged = HashMap<String, Any?>()
    private val removed = HashSet<String>()
    private var cleared = false

    override fun putString(key: String?, value: String?) = stage(key, value)
    override fun putStringSet(key: String?, values: MutableSet<String?>?) = stage(key, values)
    override fun putInt(key: String?, value: Int) = stage(key, value)
    override fun putLong(key: String?, value: Long) = stage(key, value)
    override fun putFloat(key: String?, value: Float) = stage(key, value)
    override fun putBoolean(key: String?, value: Boolean) = stage(key, value)

    override fun remove(key: String?): SharedPreferences.Editor {
        if (key != null) removed.add(key)
        return this
    }

    override fun clear(): SharedPreferences.Editor {
        cleared = true
        return this
    }

    override fun commit(): Boolean {
        flush()
        prefs.commits++
        return true
    }

    override fun apply() = flush()

    private fun stage(key: String?, value: Any?): SharedPreferences.Editor {
        if (key != null) staged[key] = value
        return this
    }

    private fun flush() {
        if (cleared) prefs.map.clear()
        removed.forEach { prefs.map.remove(it) }
        prefs.map.putAll(staged)
    }
}
