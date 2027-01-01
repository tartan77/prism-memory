package org.prism.sensor.collectors

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.provider.CallLog
import android.util.Log
import androidx.core.content.ContextCompat
import kotlin.math.abs

/** What the phone's call history says about one call. Deliberately has no number. */
data class CallLogEntry(val type: Int, val atMs: Long, val durationMs: Long, val isContact: Boolean)

/** The entry for a call that a notification showed starting at [startedAtMs], or null if none is close enough. */
fun matchCallLog(entries: List<CallLogEntry>, startedAtMs: Long, direction: String): CallLogEntry? = entries
    .filter { abs(it.atMs - startedAtMs) <= CallLogReader.MATCH_WINDOW_MS }
    .filter { it.fits(direction) }
    .minByOrNull { abs(it.atMs - startedAtMs) }

fun CallLogEntry.fits(direction: String): Boolean =
    direction == "unspecified" || (direction == "outgoing") == (type == CallLog.Calls.OUTGOING_TYPE)

/** Reads the call history, only while the participant has switched it on and granted the permission. */
class CallLogReader(context: Context, private val enabled: () -> Boolean) {
    private val appContext = context.applicationContext

    fun hasPermission(): Boolean =
        ContextCompat.checkSelfPermission(appContext, Manifest.permission.READ_CALL_LOG) == PackageManager.PERMISSION_GRANTED

    fun find(startedAtMs: Long, direction: String): CallLogEntry? {
        if (!enabled() || !hasPermission()) return null
        return try {
            matchCallLog(entriesAround(startedAtMs), startedAtMs, direction)
        } catch (e: Exception) {
            // Providers differ between phones; the call is still reported from its notification.
            Log.w("PrismCalls", "call log read failed: ${e.javaClass.simpleName}")
            null
        }
    }

    private fun entriesAround(atMs: Long): List<CallLogEntry> {
        // The number is never requested, so it cannot be stored or sent by mistake.
        val columns = arrayOf(
            CallLog.Calls.TYPE, CallLog.Calls.DATE, CallLog.Calls.DURATION,
            CallLog.Calls.CACHED_NAME, CallLog.Calls.CACHED_LOOKUP_URI,
        )
        return appContext.contentResolver.query(
            CallLog.Calls.CONTENT_URI,
            columns,
            "${CallLog.Calls.DATE} BETWEEN ? AND ?",
            arrayOf((atMs - MATCH_WINDOW_MS).toString(), (atMs + MATCH_WINDOW_MS).toString()),
            null,
        )?.use { cur ->
            buildList {
                while (cur.moveToNext()) {
                    add(
                        CallLogEntry(
                            type = cur.getInt(0),
                            atMs = cur.getLong(1),
                            durationMs = cur.getLong(2) * 1_000,
                            isContact = isSavedContact(cur.getString(3), cur.getString(4)),
                        ),
                    )
                }
            }
        }.orEmpty()
    }

    companion object {
        /** The log records when the call was created, the notification when it appeared. */
        const val MATCH_WINDOW_MS = 10_000L
    }
}

/** Caller ID services also fill in a name, but for people who are not contacts the lookup link is an "encoded" one. */
fun isSavedContact(cachedName: String?, lookupUri: String?): Boolean =
    !cachedName.isNullOrBlank() && lookupUri?.contains("/encoded") != true
