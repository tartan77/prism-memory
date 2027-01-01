package org.prism.sensor.storage

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.util.Log
import org.prism.sensor.privacy.KeystoreCipher
import java.security.GeneralSecurityException

/** Encrypted on-device store: notification title and text and caller names are only ever written as ciphertext. */
class SqliteRawContentStore(
    context: Context,
    private val cipher: KeystoreCipher,
    private val maxRows: Int = 500,
    dbName: String = "prism_raw_content.db",
) : SQLiteOpenHelper(context.applicationContext, dbName, null, 2), RawContentStore, CallHistoryStore {

    private val lock = Any()

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS raw_notifications (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL,
                package_name TEXT NOT NULL,
                post_time_ms INTEGER NOT NULL,
                title_enc BLOB NOT NULL,
                text_enc BLOB NOT NULL,
                category TEXT,
                label TEXT NOT NULL
            )
            """.trimIndent()
        )
        createCalls(db)
    }

    /** Version 2 added calls. */
    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = createCalls(db)

    private fun createCalls(db: SQLiteDatabase) = db.execSQL(
        """
        CREATE TABLE IF NOT EXISTS raw_calls (
            call_ref TEXT PRIMARY KEY,
            caller_ref TEXT,
            caller_name_enc BLOB NOT NULL,
            direction TEXT NOT NULL,
            status TEXT NOT NULL,
            started_at_ms INTEGER NOT NULL,
            ended_at_ms INTEGER,
            is_contact INTEGER
        )
        """.trimIndent()
    )

    override fun insert(n: RawNotification): Unit = synchronized(lock) {
        val cv = ContentValues().apply {
            put("id", n.id)
            put("package_name", n.packageName)
            put("post_time_ms", n.postTimeMs)
            put("title_enc", cipher.encrypt(n.title))
            put("text_enc", cipher.encrypt(n.text))
            put("category", n.category)
            put("label", n.label)
        }
        val db = writableDatabase
        db.beginTransaction()
        try {
            db.insertOrThrow("raw_notifications", null, cv)
            db.execSQL(
                "DELETE FROM raw_notifications WHERE seq NOT IN " +
                    "(SELECT seq FROM raw_notifications ORDER BY seq DESC LIMIT $maxRows)",
            )
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    /** Rows that fail to decrypt (e.g. the Keystore key was lost) are skipped and do not count toward [limit]. */
    override fun recent(limit: Int): List<RawNotification> = synchronized(lock) {
        require(limit >= 0) { "limit must be >= 0" }
        val out = ArrayList<RawNotification>()
        // No SQL LIMIT: skipped rows must not use up the slots of readable ones. The table is capped at maxRows.
        readableDatabase.rawQuery(
            "SELECT id, package_name, post_time_ms, title_enc, text_enc, category, label " +
                "FROM raw_notifications ORDER BY post_time_ms DESC, seq DESC",
            null,
        ).use { cur ->
            while (out.size < limit && cur.moveToNext()) {
                try {
                    out.add(
                        RawNotification(
                            id = cur.getString(0),
                            packageName = cur.getString(1),
                            postTimeMs = cur.getLong(2),
                            title = cipher.decrypt(cur.getBlob(3)),
                            text = cipher.decrypt(cur.getBlob(4)),
                            category = if (cur.isNull(5)) null else cur.getString(5),
                            label = cur.getString(6),
                        ),
                    )
                } catch (e: GeneralSecurityException) {
                    Log.w("SqliteRawContentStore", "Skipping undecryptable row", e)
                } catch (e: IllegalArgumentException) {
                    // A blob too short to hold an IV is rejected before decryption.
                    Log.w("SqliteRawContentStore", "Skipping malformed row", e)
                } catch (e: IndexOutOfBoundsException) {
                    Log.w("SqliteRawContentStore", "Skipping malformed row", e)
                }
            }
        }
        out
    }

    override fun count(): Int = synchronized(lock) {
        readableDatabase.rawQuery("SELECT COUNT(*) FROM raw_notifications", null).use { cur ->
            if (cur.moveToFirst()) cur.getInt(0) else 0
        }
    }

    override fun purgeAll(): Unit = synchronized(lock) {
        writableDatabase.delete("raw_notifications", null, null)
        writableDatabase.delete("raw_calls", null, null)
    }

    override fun saveCall(call: CallRecord): Unit = synchronized(lock) {
        val cv = ContentValues().apply {
            put("call_ref", call.callRef)
            put("caller_ref", call.callerRef)
            put("caller_name_enc", cipher.encrypt(call.callerName))
            put("direction", call.direction)
            put("status", call.status)
            put("started_at_ms", call.startedAtMs)
            put("ended_at_ms", call.endedAtMs)
            put("is_contact", call.isContact?.let { if (it) 1 else 0 })
        }
        val db = writableDatabase
        db.insertWithOnConflict("raw_calls", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        db.execSQL(
            "DELETE FROM raw_calls WHERE call_ref NOT IN " +
                "(SELECT call_ref FROM raw_calls ORDER BY started_at_ms DESC LIMIT $maxRows)",
        )
    }

    override fun unfinishedCalls(): List<CallRecord> = synchronized(lock) {
        readableDatabase.rawQuery(
            "SELECT $CALL_COLUMNS FROM raw_calls WHERE ended_at_ms IS NULL ORDER BY started_at_ms DESC",
            null,
        ).use { cur -> buildList { while (cur.moveToNext()) add(readCall(cur, callerName = "")) } }
    }

    override fun callsBetween(fromMs: Long, toMs: Long): List<CallRecord> = synchronized(lock) {
        readableDatabase.rawQuery(
            "SELECT $CALL_COLUMNS FROM raw_calls WHERE started_at_ms BETWEEN ? AND ? ORDER BY started_at_ms DESC",
            arrayOf(fromMs.toString(), toMs.toString()),
        ).use { cur -> buildList { while (cur.moveToNext()) add(readCall(cur, callerName = "")) } }
    }

    override fun finishCall(callRef: String, status: String, endedAtMs: Long, isContact: Boolean): Unit = synchronized(lock) {
        val cv = ContentValues().apply {
            put("status", status)
            put("ended_at_ms", endedAtMs)
            put("is_contact", if (isContact) 1 else 0)
        }
        writableDatabase.update("raw_calls", cv, "call_ref = ?", arrayOf(callRef))
    }

    override fun callsWith(callerRef: String, sinceMs: Long): List<CallRecord> = synchronized(lock) {
        readableDatabase.rawQuery(
            "SELECT $CALL_COLUMNS FROM raw_calls WHERE caller_ref = ? AND started_at_ms >= ? ORDER BY started_at_ms DESC",
            arrayOf(callerRef, sinceMs.toString()),
        ).use { cur -> buildList { while (cur.moveToNext()) add(readCall(cur, callerName = "")) } }
    }

    override fun recentCalls(limit: Int): List<CallRecord> = synchronized(lock) {
        val out = ArrayList<CallRecord>()
        readableDatabase.rawQuery("SELECT $CALL_COLUMNS FROM raw_calls ORDER BY started_at_ms DESC", null).use { cur ->
            while (out.size < limit && cur.moveToNext()) {
                try {
                    out.add(readCall(cur, cipher.decrypt(cur.getBlob(7))))
                } catch (e: GeneralSecurityException) {
                    Log.w("SqliteRawContentStore", "Skipping undecryptable call", e)
                } catch (e: IllegalArgumentException) {
                    Log.w("SqliteRawContentStore", "Skipping malformed call", e)
                }
            }
        }
        out
    }

    private fun readCall(cur: Cursor, callerName: String) = CallRecord(
        callRef = cur.getString(0),
        callerRef = cur.getString(1),
        callerName = callerName,
        direction = cur.getString(2),
        status = cur.getString(3),
        startedAtMs = cur.getLong(4),
        endedAtMs = if (cur.isNull(5)) null else cur.getLong(5),
        isContact = if (cur.isNull(6)) null else cur.getInt(6) == 1,
    )

    private companion object {
        const val CALL_COLUMNS =
            "call_ref, caller_ref, direction, status, started_at_ms, ended_at_ms, is_contact, caller_name_enc"
    }
}
