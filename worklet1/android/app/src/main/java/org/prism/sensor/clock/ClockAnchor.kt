package org.prism.sensor.clock

import android.os.SystemClock
import org.prism.sensor.model.ClockAnchorSnapshot
import java.time.Instant
import kotlin.math.abs

class ClockAnchor(
    private val elapsedNsProvider: () -> Long = { SystemClock.elapsedRealtimeNanos() },
    private val wallMsProvider: () -> Long = { System.currentTimeMillis() },
) {
    private val lock = Any()
    private var anchorElapsedNs: Long = elapsedNsProvider()
    private var anchorWallMs: Long = wallMsProvider()
    private var lastDriftMs: Double = 0.0

    fun reanchor(): ClockAnchorSnapshot = synchronized(lock) {
        val nowElapsed = elapsedNsProvider()
        val nowWall = wallMsProvider()
        val expectedWall = anchorWallMs + (nowElapsed - anchorElapsedNs) / 1_000_000.0
        lastDriftMs = nowWall - expectedWall
        anchorElapsedNs = nowElapsed
        anchorWallMs = nowWall
        ClockAnchorSnapshot(anchorElapsedNs, anchorWallMs, lastDriftMs)
    }

    fun currentSnapshot(): ClockAnchorSnapshot = synchronized(lock) {
        ClockAnchorSnapshot(anchorElapsedNs, anchorWallMs, lastDriftMs)
    }

    fun sensorTimestampToInstant(sensorTimestampNs: Long): Instant = synchronized(lock) {
        val deltaMs = (sensorTimestampNs - anchorElapsedNs) / 1_000_000L
        val estimatedWallMs = anchorWallMs + deltaMs
        val currentWallMs = wallMsProvider()
        // If deep sleep or NTP jump causes > 2 minutes skew, re-anchor immediately to avoid 5-minute pipeline rejection.
        if (abs(currentWallMs - estimatedWallMs) > 120_000L) {
            val nowElapsed = elapsedNsProvider()
            val expectedWall = anchorWallMs + (nowElapsed - anchorElapsedNs) / 1_000_000.0
            lastDriftMs = currentWallMs - expectedWall
            anchorElapsedNs = nowElapsed
            anchorWallMs = currentWallMs
            val correctedMs = anchorWallMs + (sensorTimestampNs - anchorElapsedNs) / 1_000_000L
            return Instant.ofEpochMilli(correctedMs.coerceAtMost(currentWallMs + 1_000L))
        }
        Instant.ofEpochMilli(estimatedWallMs)
    }
}
