package org.prism.sensor

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.prism.sensor.network.PairedHubConfig
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SelfReportInput
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.network.AndroidKeystorePreferencesBackend
import org.prism.sensor.network.PairingConfigStore
import org.prism.sensor.privacy.AndroidKeystoreAesCipher
import org.prism.sensor.privacy.AndroidKeyStoreHmacProvider
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.CallRecord
import org.prism.sensor.storage.RawNotification
import org.prism.sensor.storage.SqliteEventStore
import org.prism.sensor.storage.SqliteRawContentStore
import java.security.KeyStore
import java.time.Instant

@RunWith(AndroidJUnit4::class)
class SqliteAndKeystoreInstrumentedTest {

    private fun withQueue(maxBytes: Long = 1_000_000L, test: (Context, String, () -> SqliteEventStore, String) -> Unit) {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val dbName = "prism_test_queue_${System.nanoTime()}.db"
        val alias = "prism_test_queue_${System.nanoTime()}"
        val opened = ArrayList<SqliteEventStore>()
        try {
            test(ctx, dbName, {
                SqliteEventStore(ctx, AndroidKeystoreAesCipher(alias), maxBytes, dbName, "dev_sql_01").also(opened::add)
            }, alias)
        } finally {
            opened.forEach { it.close() }
            ctx.deleteDatabase(dbName)
            KeyStore.getInstance("AndroidKeyStore").apply { load(null) }.deleteEntry(alias)
        }
    }

    private fun motion(count: Int, from: Int = 0) = (from until from + count).map { i ->
        SensorEventRecord(
            sessionId = "sess-sql",
            signalName = "accelerometer",
            eventTime = Instant.parse("2026-12-14T10:00:00Z").plusMillis(i * 50L),
            value = listOf(i * 0.001, -0.2, 9.81),
            unit = "m/s^2",
            sourceDeviceId = "dev_sql_01",
            samplingRateHz = 20.0,
        )
    }

    private fun screen(id: String) = SensorEventRecord(
        sessionId = "sess-sql", signalName = "screen_state", eventTime = Instant.parse("2026-12-14T10:01:00Z"),
        value = true, unit = "boolean", eventId = id,
    )

    private fun ids(events: List<org.json.JSONObject>) = events.map { it.getString("event_id") }

    @Test
    fun queueStoresMotionInSmallEncryptedBlocksAndReturnsItUnchanged() = withQueue { ctx, dbName, open, _ ->
        val records = motion(500) + screen("screen-1")
        assertEquals(501, open().appendBatch(records))
        assertFalse("the same event is not queued twice", open().append(screen("screen-1")))

        val store = open()
        assertEquals(501, store.stats().pendingCount)
        val expected = records.map { it.toJson().toString() }
        val plainBytes = expected.sumOf { it.length }
        val storedBytes = store.stats().totalBytes
        assertTrue("$plainBytes bytes took $storedBytes", storedBytes * 5 < plainBytes)
        assertEquals(expected, store.snapshotPending(10_000).map { it.toString() })
        assertEquals("a block is never split", 250, store.pendingAfter(0L, 10).size)

        for (suffix in listOf("", "-wal")) {
            val file = ctx.getDatabasePath(dbName + suffix)
            if (file.exists()) assertFalse(String(file.readBytes(), Charsets.ISO_8859_1).contains("event_timestamp\""))
        }

        val first = store.leaseNextBatch()!!
        assertEquals(expected.take(500), first.events.map { it.toString() })
        // One reading got no answer, so its block goes again and the other block is done.
        store.markBatchResult(first.batchId, ids(first.events).drop(1), emptyList())
        assertEquals(250, store.stats().ackedCount)
        assertEquals(251, store.stats().pendingCount)
        val second = store.leaseNextBatch()!!
        assertEquals(expected.take(250) + expected.last(), second.events.map { it.toString() })
        store.markBatchResult(second.batchId, emptyList(), ids(second.events))
        assertEquals(251, store.stats().deadLetterCount)
        assertNull(store.leaseNextBatch())
    }

    @Test
    fun evictingABlockCountsEveryReadingInIt() = withQueue(maxBytes = 25_000L) { _, _, open, _ ->
        val store = open()
        for (i in 0 until 8) store.appendBatch(motion(250, from = i * 250))
        val stats = store.stats()
        assertTrue(stats.totalBytes <= 25_000L)
        val motionLeft = store.snapshotPending(10_000).count { it.getString("signal_name") == "accelerometer" }
        assertTrue(stats.totalDropped > 0)
        assertEquals(2_000L, motionLeft + stats.totalDropped)
    }

    @Test
    fun rowsThatCanNoLongerBeReadDoNotBlockTheQueue() = withQueue { _, _, open, alias ->
        open().appendBatch(motion(10))
        KeyStore.getInstance("AndroidKeyStore").apply { load(null) }.deleteEntry(alias)
        val store = open()
        store.append(screen("after"))
        assertEquals(listOf("after"), ids(store.snapshotPending()))
        assertEquals(listOf("after"), ids(store.leaseNextBatch()!!.events))
        assertEquals(10, store.stats().deadLetterCount)
    }

    @Test
    fun queueFromVersion1IsKeptAndStillUploads() = withQueue { ctx, dbName, open, _ ->
        val old = screen("old").toJson().toString()
        ctx.openOrCreateDatabase(dbName, Context.MODE_PRIVATE, null).use { db ->
            db.execSQL(
                "CREATE TABLE events (seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE, " +
                    "session_id TEXT NOT NULL, signal_name TEXT NOT NULL, priority_rank INTEGER NOT NULL, " +
                    "event_timestamp_ms INTEGER NOT NULL, payload_json TEXT NOT NULL, byte_size INTEGER NOT NULL, " +
                    "state TEXT NOT NULL, batch_id TEXT, created_at_ms INTEGER NOT NULL)",
            )
            db.execSQL("CREATE TABLE meta_kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            db.execSQL(
                "INSERT INTO events (event_id, session_id, signal_name, priority_rank, event_timestamp_ms, payload_json, " +
                    "byte_size, state, created_at_ms) VALUES ('old', 'sess-sql', 'screen_state', 2, 1, ?, ?, 'PENDING', 1)",
                arrayOf<Any>(old, old.length),
            )
            db.version = 1
        }
        val store = open()
        assertFalse(store.append(screen("old")))
        store.appendBatch(motion(3))
        assertEquals(4, store.stats().pendingCount)
        val leased = store.leaseNextBatch()!!
        assertEquals(old, leased.events.first().toString())
        store.markBatchResult(leased.batchId, ids(leased.events), emptyList())
        assertEquals(4, store.stats().ackedCount)
    }

    @Test
    fun sqliteStorePriorityEvictionBatchInsertAndLeaseRoundTrip() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val dbName = "prism_test_${System.currentTimeMillis()}.db"
        ctx.deleteDatabase(dbName)
        val alias = "prism_test_queue_${System.nanoTime()}"
        val store = SqliteEventStore(ctx, AndroidKeystoreAesCipher(alias), 4_500L, dbName, "dev_sql_01")
        try {
            val ts = Instant.parse("2026-12-14T10:00:00Z")
            val sr = SensorEventRecord(
                sessionId = "sess-sql",
                signalName = "self_report",
                eventTime = ts,
                value = SelfReportInput(4, 4, 2, "focused_work", "alone").toValueMap(),
                unit = "structured_report",
                sourceType = "self_report",
                sourceDeviceId = "dev_sql_01",
                priorityTier = PriorityTier.CRITICAL,
            )
            assertTrue(store.append(sr))

            val imuBatch = (0 until 200).map { i ->
                SensorEventRecord(
                    sessionId = "sess-sql",
                    signalName = "accelerometer",
                    eventTime = ts.plusMillis(i * 50L),
                    value = listOf(0.1, 0.2, 9.81),
                    unit = "m/s^2",
                    sourceDeviceId = "dev_sql_01",
                    samplingRateHz = 20.0,
                    priorityTier = PriorityTier.HIGH_RATE_IMU,
                )
            }
            // Small batches, so that the cap is reached by several rows.
            imuBatch.chunked(20).forEach(store::appendBatch)

            val stats = store.stats()
            assertTrue("SQLite store must respect byte cap (got ${stats.totalBytes})", stats.totalBytes <= 4_500L)
            assertTrue("SQLite store must record evictions", stats.totalDropped > 0L)

            val pending = store.snapshotPending(limit = 500)
            val names = pending.map { it.getString("signal_name") }.toSet()
            assertTrue("self_report must survive SQLite eviction", "self_report" in names)
            assertTrue("drop_report must exist in SQLite store", "drop_report" in names)

            val leased = store.leaseNextBatch(maxEvents = 5, maxBytes = 512 * 1024)
            assertNotNull(leased)
            assertTrue(leased!!.events.isNotEmpty())
            val firstId = leased.events.first().getString("event_id")
            store.markBatchResult(leased.batchId, ackedIds = listOf(firstId), rejectedIds = emptyList())
            assertEquals(1, store.stats().ackedCount)
        } finally {
            store.close()
            ctx.deleteDatabase(dbName)
            KeyStore.getInstance("AndroidKeyStore").apply { load(null) }.deleteEntry(alias)
        }
    }

    @Test
    fun androidKeyStoreHmacAndEncryptedPairingStoreRoundTrip() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val hmac = AndroidKeyStoreHmacProvider("prism_test_hmac_${System.currentTimeMillis()}")
        val filter = OnDevicePrivacyFilter(hmac)
        val (cat, tok1) = filter.pseudonymizePackage("com.whatsapp", "Social")
        val (_, tok2) = filter.pseudonymizePackage("com.whatsapp", "Social")
        assertEquals("social", cat)
        assertEquals(tok1, tok2)
        assertTrue(tok1.startsWith("pkg_"))

        val prefsName = "prism_test_prefs_${System.currentTimeMillis()}"
        val backend = AndroidKeystorePreferencesBackend(ctx, prefsName = prefsName, keyAlias = "prism_test_aes_${System.currentTimeMillis()}")
        val pairingStore = PairingConfigStore(backend)
        val cfg = PairedHubConfig(
            hubId = "hub-test",
            host = "192.168.1.50",
            port = 8443,
            tlsSpkiSha256 = "abc123pin=",
            bearerToken = "tok_secret_xyz",
            deviceRef = "dev_sql_01",
            pairedAtMs = 123456789L,
        )
        pairingStore.save(cfg)

        // Fresh PairingConfigStore instance forces decryption from SharedPreferences + AndroidKeyStore.
        val reloaded = PairingConfigStore(backend).load()
        assertNotNull(reloaded)
        assertEquals("tok_secret_xyz", reloaded!!.bearerToken)
        assertEquals("192.168.1.50", reloaded.host)
        ctx.deleteSharedPreferences(prefsName)
    }

    @Test
    fun rawContentStoreEncryptDecryptRoundTrip() = withRawStoreFixture { ctx, dbName, alias ->
        SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(alias), dbName = dbName).use { store ->
            val note = rawNote(1).copy(title = "Alex Secret", text = "see you at 5")
            store.insert(note)

            assertEquals(listOf(note), store.recent())
            store.readableDatabase.rawQuery("SELECT title_enc, text_enc FROM raw_notifications", null).use { cur ->
                assertTrue(cur.moveToFirst())
                val title = String(cur.getBlob(0), Charsets.ISO_8859_1)
                val text = String(cur.getBlob(1), Charsets.ISO_8859_1)
                assertTrue("title must not be stored in plaintext", "Alex Secret" !in title)
                assertTrue("text must not be stored in plaintext", "see you at 5" !in text)
            }
        }
    }

    @Test
    fun rawContentStoreTrimsOldestInsertAndPurges() = withRawStoreFixture { ctx, dbName, alias ->
        SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(alias), maxRows = 3, dbName = dbName).use { store ->
            // Newest timestamps go in first: trim must follow insertion order, not timestamp order.
            (5 downTo 1).forEach { store.insert(rawNote(it)) }

            assertEquals(3, store.count())
            assertEquals(listOf("title 3", "title 2", "title 1"), store.recent().map { it.title })

            store.purgeAll()
            assertEquals(0, store.count())
            assertTrue(store.recent().isEmpty())
        }
    }

    @Test
    fun rawContentStoreSkipsRowsItCannotDecrypt() = withRawStoreFixture { ctx, dbName, alias ->
        val otherAlias = "${alias}_other"
        try {
            SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(alias), dbName = dbName).use { store ->
                store.insert(rawNote(2))
                store.insert(rawNote(3))
            }
            SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(otherAlias), dbName = dbName).use { store ->
                store.insert(rawNote(1))

                // The unreadable rows are newer, and must not use up the limit.
                assertEquals(listOf("title 1"), store.recent(limit = 1).map { it.title })
                assertEquals(3, store.count())
            }
        } finally {
            deleteKey(otherAlias)
        }
    }

    @Test
    fun callNamesAreEncryptedReplacedTrimmedAndPurged() = withRawStoreFixture { ctx, dbName, alias ->
        SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(alias), maxRows = 2, dbName = dbName).use { store ->
            fun call(i: Int, status: String = "missed") =
                CallRecord("call_$i", "c_same", "Alex Secret", "incoming", status, 1_000L + i, null, true)
            store.saveCall(call(1))
            store.saveCall(call(2, "ringing"))
            store.saveCall(call(2))
            assertEquals(listOf(call(2), call(1)), store.recentCalls(10))
            store.readableDatabase.rawQuery("SELECT caller_name_enc FROM raw_calls", null).use { cur ->
                while (cur.moveToNext()) assertTrue("Alex Secret" !in String(cur.getBlob(0), Charsets.ISO_8859_1))
            }

            store.saveCall(call(3))
            assertEquals(listOf(call(3), call(2)), store.recentCalls(10))
            assertEquals(listOf(call(3).copy(callerName = "")), store.callsWith("c_same", sinceMs = 1_003))

            store.purgeAll()
            assertTrue(store.recentCalls(10).isEmpty())
        }
    }

    @Test
    fun rawContentStoreUpgradesFromVersion1WithoutLosingNotifications() = withRawStoreFixture { ctx, dbName, alias ->
        SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(alias), dbName = dbName).use { store ->
            store.insert(rawNote(1))
            store.writableDatabase.execSQL("DROP TABLE raw_calls")
            store.writableDatabase.version = 1
        }
        SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(alias), dbName = dbName).use { store ->
            assertEquals(listOf(rawNote(1).title), store.recent().map { it.title })
            assertTrue(store.recentCalls(10).isEmpty())
        }
    }

    private fun rawNote(i: Int) = RawNotification(
        packageName = "com.example.chat",
        postTimeMs = 1_000L + i,
        title = "title $i",
        text = "text $i",
        category = null,
        label = "Chat",
    )

    private fun withRawStoreFixture(block: (Context, String, String) -> Unit) {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        val stamp = System.nanoTime()
        val dbName = "prism_raw_test_$stamp.db"
        val alias = "prism_test_raw_aes_$stamp"
        try {
            block(ctx, dbName, alias)
        } finally {
            ctx.deleteDatabase(dbName)
            deleteKey(alias)
        }
    }

    private fun deleteKey(alias: String) {
        KeyStore.getInstance("AndroidKeyStore").apply { load(null) }.deleteEntry(alias)
    }

    @Test
    fun finishingAnInterruptedCallKeepsItsEncryptedName() = withRawStoreFixture { ctx, dbName, alias ->
        SqliteRawContentStore(ctx, AndroidKeystoreAesCipher(alias), dbName = dbName).use { store ->
            val open = CallRecord("call_1", "c_same", "Alex Secret", "incoming", "ringing", 1_000L, null, null)
            store.saveCall(open)
            store.saveCall(open.copy(callRef = "call_2", startedAtMs = 2_000L, endedAtMs = 3_000L))
            assertEquals(listOf(open.copy(callerName = "")), store.unfinishedCalls())

            assertEquals(listOf("call_2", "call_1"), store.callsBetween(1_000L, 2_000L).map { it.callRef })
            assertEquals(listOf("call_1"), store.callsBetween(500L, 1_999L).map { it.callRef })

            store.finishCall("call_1", "answered", 9_000L, isContact = true)
            assertTrue(store.unfinishedCalls().isEmpty())
            assertEquals(
                open.copy(status = "answered", endedAtMs = 9_000L, isContact = true),
                store.recentCalls(10).single { it.callRef == "call_1" },
            )
        }
    }
}
