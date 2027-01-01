package org.prism.sensor.collectors

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.TriggerEvent
import android.hardware.TriggerEventListener
import android.os.Build
import androidx.core.content.ContextCompat
import org.prism.sensor.AvailabilityManager
import org.prism.sensor.SignalAvailability
import org.prism.sensor.clock.ClockAnchor
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.LocalEventStore
import java.time.Instant
import java.util.concurrent.atomic.AtomicInteger

/**
 * Pure-AOSP activity recognition collector (GMS-free) using TYPE_STEP_DETECTOR and
 * TYPE_SIGNIFICANT_MOTION behind Android's ACTIVITY_RECOGNITION runtime permission.
 */
class ActivityCollector(
    private val context: Context,
    private val store: LocalEventStore,
    private val availability: AvailabilityManager,
    private val clockAnchor: ClockAnchor,
    private val privacyFilter: OnDevicePrivacyFilter,
    private val sourceDeviceId: String? = null,
) {
    private val appContext = context.applicationContext
    private val sensorManager = appContext.getSystemService(SensorManager::class.java)
    @Volatile private var active = false
    private var stopped = false
    @Volatile private var currentSessionId: String = ""
    // Written by the sensor callback, read and reset by the ticker on another thread.
    private val stepCountInWindow = AtomicInteger()
    @Volatile private var lastMotionTsMs: Long = 0L
    private var stepListenerRegistered = false

    private val stepListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            if (!active) return
            stepCountInWindow.incrementAndGet()
            lastMotionTsMs = clockAnchor.sensorTimestampToInstant(event.timestamp).toEpochMilli()
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private val sigMotionSensor: Sensor? by lazy {
        sensorManager?.getDefaultSensor(Sensor.TYPE_SIGNIFICANT_MOTION)
    }

    private val sigMotionListener = object : TriggerEventListener() {
        override fun onTrigger(event: TriggerEvent?) {
            if (!active) return
            lastMotionTsMs = System.currentTimeMillis()
            emitCue(currentSessionId, activity = "on_foot", confidence = 0.65, source = "aosp_significant_motion")
            sigMotionSensor?.let { sensorManager?.requestTriggerSensor(this, it) }
        }
    }

    fun hasPermission(): Boolean {
        if (Build.VERSION.SDK_INT < 29) return true
        return ContextCompat.checkSelfPermission(
            appContext,
            Manifest.permission.ACTIVITY_RECOGNITION,
        ) == PackageManager.PERMISSION_GRANTED
    }

    @Synchronized
    fun start(sessionId: String) {
        if (stopped) return
        currentSessionId = sessionId
        stepCountInWindow.set(0)
        if (!hasPermission()) {
            availability.update(
                SignalAvailability(
                    "activity_recognition",
                    "conditional",
                    "denied",
                    "ACTIVITY_RECOGNITION runtime permission denied",
                )
            )
            return
        }
        val stepSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR)
        val sigSensor = sigMotionSensor
        if (stepSensor == null && sigSensor == null) {
            availability.update(
                SignalAvailability(
                    "activity_recognition",
                    "not_available",
                    "granted",
                    "No hardware step detector or significant motion sensor",
                )
            )
            return
        }
        active = true
        stepSensor?.let {
            stepListenerRegistered = sensorManager?.registerListener(
                stepListener,
                it,
                SensorManager.SENSOR_DELAY_NORMAL,
                5_000_000,
            ) == true
        }
        sigSensor?.let {
            sensorManager?.requestTriggerSensor(sigMotionListener, it)
        }
        availability.update(SignalAvailability("activity_recognition", "available", "granted"))
    }

    @Synchronized
    fun onWindowTick(sessionId: String, nowMs: Long = System.currentTimeMillis()) {
        if (!hasPermission()) return
        if (!active) {
            // The permission can be granted after recording starts: Start opens the prompt and does not wait for it.
            start(sessionId)
            return
        }
        val steps = stepCountInWindow.getAndSet(0)
        val label = when {
            steps >= 12 -> "walking"
            steps >= 1 -> "on_foot"
            nowMs - lastMotionTsMs < 35_000L -> "on_foot"
            else -> "stationary"
        }
        val conf = when {
            steps >= 12 -> 0.85
            steps >= 1 -> 0.72
            else -> 0.75
        }
        emitCue(sessionId, label, conf, if (steps > 0) "aosp_step_detector" else "aosp_idle_window", steps)
    }

    /** Final: the service creates a new collector for each recording, and a late tick must not restart this one. */
    @Synchronized
    fun stop() {
        stopped = true
        active = false
        if (stepListenerRegistered) {
            sensorManager?.unregisterListener(stepListener)
            stepListenerRegistered = false
        }
        sigMotionSensor?.let { sensorManager?.cancelTriggerSensor(sigMotionListener, it) }
    }

    private fun emitCue(
        sessionId: String,
        activity: String,
        confidence: Double,
        source: String,
        stepCount: Int = 0,
    ) {
        if (sessionId.isBlank()) return
        val rec = privacyFilter.sanitizeEvent(
            SensorEventRecord(
                sessionId = sessionId,
                signalName = "activity_recognition",
                eventTime = Instant.now(),
                value = mapOf(
                    "activity" to activity,
                    "confidence" to confidence,
                    "source" to source,
                    "step_count_window" to stepCount,
                ),
                unit = "state",
                sourceType = "phone",
                sourceDeviceId = sourceDeviceId,
                permissionState = if (Build.VERSION.SDK_INT >= 29) "granted" else "not_required",
                priorityTier = PriorityTier.STANDARD,
            )
        )
        store.append(rec)
    }
}
