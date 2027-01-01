package org.prism.sensor.export

import android.content.Context
import org.prism.sensor.AvailabilityManager
import org.prism.sensor.clock.ClockAnchor
import org.prism.sensor.model.BatchEnvelopeBuilder
import org.prism.sensor.model.PackagePseudonymMode
import org.prism.sensor.storage.LocalEventStore
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.io.OutputStreamWriter
import java.util.UUID
import java.util.zip.GZIPOutputStream

data class ExportResult(
    val batchCount: Int,
    val eventCount: Int,
    val outputPath: String?,
)

class BatchExporter(
    private val store: LocalEventStore,
    private val availability: AvailabilityManager,
    private val clockAnchor: ClockAnchor,
    private val deviceRef: String,
    private val pseudonymMode: PackagePseudonymMode = PackagePseudonymMode.HMAC_SHA256_CATEGORY,
) {
    fun exportToAppExternalDir(context: Context): ExportResult {
        val dir = context.getExternalFilesDir("exports")
            ?: File(context.filesDir, "exports")
        if (!dir.exists()) dir.mkdirs()
        val outFile = File(dir, "prism_export_${System.currentTimeMillis()}.jsonl.gz")
        FileOutputStream(outFile).use { fos ->
            val res = exportToStream(fos, gzip = true)
            return res.copy(outputPath = outFile.absolutePath)
        }
    }

    fun exportToStream(
        outputStream: OutputStream,
        gzip: Boolean = true,
        chunkSize: Int = 500,
    ): ExportResult {
        // Paged, so a long offline recording is exported in full without loading it all into memory.
        var page = store.pendingAfter(0L, PAGE_SIZE)
        val availSnap = availability.snapshot()
        val anchorSnap = clockAnchor.currentSnapshot()
        val dropSnap = store.dropTracker().peekSnapshot()
        val nowMs = System.currentTimeMillis()

        val rawStream: OutputStream = if (gzip) GZIPOutputStream(outputStream) else outputStream
        var batchesWritten = 0
        var eventsWritten = 0

        BufferedWriter(OutputStreamWriter(rawStream, Charsets.UTF_8)).use { writer ->
            if (page.isEmpty()) {
                val env = BatchEnvelopeBuilder.build(
                    batchId = UUID.randomUUID().toString(),
                    batchSeq = store.nextBatchSeq(),
                    deviceRef = deviceRef,
                    sessionId = "empty_export",
                    sentAtUnixMs = nowMs,
                    clockAnchor = anchorSnap,
                    pseudonymMode = pseudonymMode,
                    availabilitySnapshot = availSnap,
                    dropStats = dropSnap,
                    eventsJson = emptyList(),
                )
                writer.write(env.toString())
                writer.newLine()
                batchesWritten = 1
            } else {
                var firstChunk = true
                while (page.isNotEmpty()) {
                    val bySession = page.map { it.json }.groupBy { it.optString("session_id", "default_session") }
                    for ((sessionId, sessionEvents) in bySession) {
                        for (chunk in sessionEvents.chunked(chunkSize)) {
                            val chunkDrops = if (firstChunk) dropSnap else dropSnap.copy(windowDroppedCount = 0)
                            firstChunk = false
                            val env = BatchEnvelopeBuilder.build(
                                batchId = UUID.randomUUID().toString(),
                                batchSeq = store.nextBatchSeq(),
                                deviceRef = deviceRef,
                                sessionId = sessionId,
                                sentAtUnixMs = nowMs,
                                clockAnchor = anchorSnap,
                                pseudonymMode = pseudonymMode,
                                availabilitySnapshot = availSnap,
                                dropStats = chunkDrops,
                                eventsJson = chunk,
                            )
                            writer.write(env.toString())
                            writer.newLine()
                            batchesWritten++
                            eventsWritten += chunk.size
                        }
                    }
                    // A short page is the end; do not chase events recorded during the export.
                    page = if (page.size < PAGE_SIZE) emptyList() else store.pendingAfter(page.last().seq, PAGE_SIZE)
                }
            }
            writer.flush()
        }
        return ExportResult(batchCount = batchesWritten, eventCount = eventsWritten, outputPath = null)
    }

    companion object {
        const val PAGE_SIZE = 2_000
    }
}
