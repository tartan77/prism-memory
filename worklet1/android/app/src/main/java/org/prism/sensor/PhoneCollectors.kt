package org.prism.sensor

import android.app.NotificationManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import androidx.core.content.ContextCompat
import org.prism.sensor.clock.ClockAnchor
import org.prism.sensor.collectors.SampleRateLimiter
import org.prism.sensor.model.PriorityTier
import org.prism.sensor.model.SensorEventRecord
import org.prism.sensor.privacy.OnDevicePrivacyFilter
import org.prism.sensor.storage.LocalEventStore
import org.prism.sensor.storage.MAX_BLOCK_EVENTS
import java.time.Instant

class PhoneCollectors(
    private val context: Context,
    private val sessionId: String,
    private val store: LocalEventStore,
    private val availability: AvailabilityManager,
    private val clockAnchor: ClockAnchor,
    private val privacyFilter: OnDevicePrivacyFilter,
    private val sourceDeviceId: String? = null,
) {
    private val appContext = context.applicationContext
    private val sensorManager = appContext.getSystemService(SensorManager::class.java)
    private val connectivityManager = appContext.getSystemService(ConnectivityManager::class.java)
    private val powerManager = appContext.getSystemService(PowerManager::class.java)
    private val notificationManager = appContext.getSystemService(NotificationManager::class.java)
    private val audioManager = appContext.getSystemService(AudioManager::class.java)

    @Volatile private var active = false
    private var receiverRegistered = false
    private var callbackRegistered = false
    @Volatile private var lastNetworkState: String? = null
    @Volatile private var lastDnd: Boolean? = null
    @Volatile private var lastRingerMode: String? = null

    private var sensorThread: HandlerThread? = null
    private var sensorHandler: Handler? = null
    private val sensorBatchLock = Any()
    private val pendingSensorBatch = ArrayList<SensorEventRecord>(64)
    private var sensorFlushScheduled = false
    private val flushSensorBatchRunnable = Runnable { flushPendingSensorBatch() }

    // Only used on the sensor thread.
    private val rateLimiters = mapOf(
        Sensor.TYPE_ACCELEROMETER to SampleRateLimiter(IMU_PERIOD_US * 1_000L),
        Sensor.TYPE_GYROSCOPE to SampleRateLimiter(IMU_PERIOD_US * 1_000L),
        Sensor.TYPE_ROTATION_VECTOR to SampleRateLimiter(ORIENTATION_PERIOD_US * 1_000L),
    )

    private val sensorListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            if (!active || rateLimiters[event.sensor.type]?.accept(event.timestamp) == false) return
            val eventTime = clockAnchor.sensorTimestampToInstant(event.timestamp)
            val rec = when (event.sensor.type) {
                Sensor.TYPE_ACCELEROMETER -> SensorEventRecord(
                    sessionId = sessionId,
                    signalName = "accelerometer",
                    eventTime = eventTime,
                    value = listOf(
                        event.values[0].toDouble(),
                        event.values[1].toDouble(),
                        event.values[2].toDouble(),
                    ),
                    unit = "m/s^2",
                    sourceType = "phone",
                    sourceDeviceId = sourceDeviceId,
                    samplingRateHz = 20.0,
                    permissionState = "not_required",
                    priorityTier = PriorityTier.HIGH_RATE_IMU,
                )

                Sensor.TYPE_GYROSCOPE -> SensorEventRecord(
                    sessionId = sessionId,
                    signalName = "gyroscope",
                    eventTime = eventTime,
                    value = listOf(
                        event.values[0].toDouble(),
                        event.values[1].toDouble(),
                        event.values[2].toDouble(),
                    ),
                    unit = "rad/s",
                    sourceType = "phone",
                    sourceDeviceId = sourceDeviceId,
                    samplingRateHz = 20.0,
                    permissionState = "not_required",
                    priorityTier = PriorityTier.HIGH_RATE_IMU,
                )

                Sensor.TYPE_ROTATION_VECTOR -> {
                    val quat = FloatArray(4)
                    SensorManager.getQuaternionFromVector(quat, event.values)
                    // SensorManager returns [w, x, y, z]; PRISM contract uses [x, y, z, w].
                    SensorEventRecord(
                        sessionId = sessionId,
                        signalName = "device_orientation",
                        eventTime = eventTime,
                        value = listOf(
                            quat[1].toDouble(),
                            quat[2].toDouble(),
                            quat[3].toDouble(),
                            quat[0].toDouble(),
                        ),
                        unit = "quaternion",
                        sourceType = "phone",
                        sourceDeviceId = sourceDeviceId,
                        samplingRateHz = 10.0,
                        permissionState = "not_required",
                        priorityTier = PriorityTier.HIGH_RATE_IMU,
                    )
                }

                else -> null
            }
            if (rec != null) {
                enqueueSensorRecord(rec)
            }
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private val stateReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (!active || intent == null) return
            when (intent.action) {
                Intent.ACTION_SCREEN_ON, Intent.ACTION_SCREEN_OFF -> {
                    appendRecord(
                        SensorEventRecord(
                            sessionId = sessionId,
                            signalName = "screen_state",
                            eventTime = Instant.now(),
                            value = intent.action == Intent.ACTION_SCREEN_ON,
                            unit = "boolean",
                            sourceType = "phone",
                            sourceDeviceId = sourceDeviceId,
                            permissionState = "not_required",
                            priorityTier = PriorityTier.STANDARD,
                        )
                    )
                }

                Intent.ACTION_USER_PRESENT -> {
                    appendRecord(
                        SensorEventRecord(
                            sessionId = sessionId,
                            signalName = "screen_interaction",
                            eventTime = Instant.now(),
                            value = mapOf("event" to "unlock", "count" to 1),
                            unit = "count",
                            sourceType = "phone",
                            sourceDeviceId = sourceDeviceId,
                            permissionState = "not_required",
                            priorityTier = PriorityTier.STANDARD,
                        )
                    )
                }

                Intent.ACTION_BATTERY_CHANGED -> emitBatteryFromIntent(intent)
                "android.app.action.INTERRUPTION_FILTER_CHANGED", AudioManager.RINGER_MODE_CHANGED_ACTION ->
                    emitDndAndRinger()
            }
        }
    }

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) = refreshNetworkState()
        override fun onCapabilitiesChanged(network: Network, networkCapabilities: NetworkCapabilities) = refreshNetworkState()
        override fun onLost(network: Network) = refreshNetworkState()
        override fun onUnavailable() = emitNetworkState("disconnected")
    }

    fun start() {
        if (active) return
        active = true
        clockAnchor.reanchor()

        val ht = HandlerThread("prism-sensor-io").apply { start() }
        sensorThread = ht
        val handler = Handler(ht.looper)
        sensorHandler = handler

        val accel = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        val gyro = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        val rot = sensorManager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)

        // Hardware FIFO batching: 50ms period (~20Hz) with up to 5s maxReportLatencyUs to reduce wakeups.
        val accelOk = accel?.let { sensorManager?.registerListener(sensorListener, it, IMU_PERIOD_US, 5_000_000, handler) == true } ?: false
        val gyroOk = gyro?.let { sensorManager?.registerListener(sensorListener, it, IMU_PERIOD_US, 5_000_000, handler) == true } ?: false
        val rotOk = rot?.let { sensorManager?.registerListener(sensorListener, it, ORIENTATION_PERIOD_US, 5_000_000, handler) == true } ?: false

        availability.update(
            SignalAvailability(
                "accelerometer",
                when {
                    accel == null -> "not_available"
                    accelOk -> "available"
                    else -> "conditional"
                },
                "not_required",
                when {
                    accel == null -> "No hardware accelerometer"
                    !accelOk -> "Accelerometer listener registration failed"
                    else -> null
                },
            )
        )
        availability.update(
            SignalAvailability(
                "gyroscope",
                when {
                    gyro == null -> "not_available"
                    gyroOk -> "available"
                    else -> "conditional"
                },
                "not_required",
                when {
                    gyro == null -> "No hardware gyroscope"
                    !gyroOk -> "Gyroscope listener registration failed"
                    else -> null
                },
            )
        )
        availability.update(
            SignalAvailability(
                "device_orientation",
                when {
                    rot == null -> "not_available"
                    rotOk -> "available"
                    else -> "conditional"
                },
                "not_required",
                when {
                    rot == null -> "No hardware rotation vector sensor"
                    !rotOk -> "Rotation vector listener registration failed"
                    else -> null
                },
            )
        )

        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_BATTERY_CHANGED)
            addAction(Intent.ACTION_SCREEN_ON)
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_USER_PRESENT)
            addAction("android.app.action.INTERRUPTION_FILTER_CHANGED")
            addAction(AudioManager.RINGER_MODE_CHANGED_ACTION)
        }
        registerStateReceiver(filter, handler)
        receiverRegistered = true

        availability.update(SignalAvailability("screen_state", "available", "not_required"))
        availability.update(SignalAvailability("screen_interaction", "available", "not_required"))
        availability.update(SignalAvailability("battery_level", "available", "not_required"))
        availability.update(SignalAvailability("charging_state", "available", "not_required"))
        availability.update(SignalAvailability("dnd_state", "available", "not_required"))
        availability.update(SignalAvailability("ringer_mode", "available", "not_required"))

        // Initial screen interactive state
        val screenOn = powerManager?.isInteractive == true
        appendRecord(
            SensorEventRecord(
                sessionId = sessionId,
                signalName = "screen_state",
                eventTime = Instant.now(),
                value = screenOn,
                unit = "boolean",
                sourceType = "phone",
                sourceDeviceId = sourceDeviceId,
                permissionState = "not_required",
                priorityTier = PriorityTier.STANDARD,
            )
        )

        // Initial sticky battery state
        @Suppress("DEPRECATION")
        val stickyBattery = if (Build.VERSION.SDK_INT >= 33) {
            appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED), Context.RECEIVER_NOT_EXPORTED)
        } else {
            appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }
        if (stickyBattery != null) emitBatteryFromIntent(stickyBattery)

        // Initial Do Not Disturb and ringer mode; both are also re-read on changes.
        emitDndAndRinger()

        // Initial network state + callback (handles offline at start explicitly!)
        try {
            lastNetworkState = null
            refreshNetworkState()
            val req = NetworkRequest.Builder()
                .addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
                .build()
            connectivityManager?.registerNetworkCallback(req, networkCallback)
            callbackRegistered = true
            availability.update(SignalAvailability("network_connectivity", "available", "granted"))
        } catch (e: SecurityException) {
            availability.update(SignalAvailability("network_connectivity", "conditional", "denied", e.message))
        }
    }

    fun flush() {
        if (!active) return
        try {
            sensorManager?.flush(sensorListener)
        } catch (_: Throwable) {
        }
        flushPendingSensorBatch()
    }

    fun stop() {
        if (!active) return
        flush()
        active = false
        sensorManager?.unregisterListener(sensorListener)
        flushPendingSensorBatch()
        if (receiverRegistered) {
            try {
                appContext.unregisterReceiver(stateReceiver)
            } catch (_: IllegalArgumentException) {
            }
            receiverRegistered = false
        }
        if (callbackRegistered) {
            try {
                connectivityManager?.unregisterNetworkCallback(networkCallback)
            } catch (_: IllegalArgumentException) {
            }
            callbackRegistered = false
        }
        sensorThread?.quitSafely()
        sensorThread = null
        sensorHandler = null
    }

    private fun emitBatteryFromIntent(intent: Intent) {
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
        if (level >= 0 && scale > 0) {
            appendRecord(
                SensorEventRecord(
                    sessionId = sessionId,
                    signalName = "battery_level",
                    eventTime = Instant.now(),
                    value = 100.0 * level / scale,
                    unit = "percent",
                    sourceType = "phone",
                    sourceDeviceId = sourceDeviceId,
                    permissionState = "not_required",
                    priorityTier = PriorityTier.STANDARD,
                )
            )
        }
        val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
        if (status != -1) {
            val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
                status == BatteryManager.BATTERY_STATUS_FULL
            appendRecord(
                SensorEventRecord(
                    sessionId = sessionId,
                    signalName = "charging_state",
                    eventTime = Instant.now(),
                    value = charging,
                    unit = "boolean",
                    sourceType = "phone",
                    sourceDeviceId = sourceDeviceId,
                    permissionState = "not_required",
                    priorityTier = PriorityTier.STANDARD,
                )
            )
        }
    }

    private fun emitDndAndRinger() {
        if (!active) return
        try {
            val dnd = notificationManager?.currentInterruptionFilter?.let {
                it != NotificationManager.INTERRUPTION_FILTER_ALL
            }
            if (dnd != null && dnd != lastDnd) {
                lastDnd = dnd
                appendRecord(
                    SensorEventRecord(
                        sessionId = sessionId,
                        signalName = "dnd_state",
                        eventTime = Instant.now(),
                        value = dnd,
                        unit = "boolean",
                        sourceType = "phone",
                        sourceDeviceId = sourceDeviceId,
                        permissionState = "not_required",
                        priorityTier = PriorityTier.STANDARD,
                    )
                )
            }
            val ringer = when (audioManager?.ringerMode) {
                AudioManager.RINGER_MODE_SILENT -> "silent"
                AudioManager.RINGER_MODE_VIBRATE -> "vibrate"
                AudioManager.RINGER_MODE_NORMAL -> "normal"
                else -> null
            }
            if (ringer != null && ringer != lastRingerMode) {
                lastRingerMode = ringer
                appendRecord(
                    SensorEventRecord(
                        sessionId = sessionId,
                        signalName = "ringer_mode",
                        eventTime = Instant.now(),
                        value = ringer,
                        unit = "state",
                        sourceType = "phone",
                        sourceDeviceId = sourceDeviceId,
                        permissionState = "not_required",
                        priorityTier = PriorityTier.STANDARD,
                    )
                )
            }
        } catch (e: SecurityException) {
            availability.update(SignalAvailability("dnd_state", "conditional", "denied", e.message))
        }
    }

    private fun refreshNetworkState() {
        if (!active) return
        val cm = connectivityManager
        val activeNet = cm?.activeNetwork
        val caps = if (activeNet != null) cm.getNetworkCapabilities(activeNet) else null
        val state = when {
            caps == null || !caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) -> "disconnected"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "wifi"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "cellular"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> "ethernet"
            else -> "connected"
        }
        emitNetworkState(state)
    }

    private fun emitNetworkState(state: String) {
        if (!active) return
        if (lastNetworkState == state) return
        lastNetworkState = state
        appendRecord(
            SensorEventRecord(
                sessionId = sessionId,
                signalName = "network_connectivity",
                eventTime = Instant.now(),
                value = state,
                unit = "state",
                sourceType = "phone",
                sourceDeviceId = sourceDeviceId,
                permissionState = "granted",
                priorityTier = PriorityTier.STANDARD,
            )
        )
    }

    private fun enqueueSensorRecord(record: SensorEventRecord) {
        val sanitized = privacyFilter.sanitizeEvent(record)
        var toFlushNow: List<SensorEventRecord>? = null
        synchronized(sensorBatchLock) {
            pendingSensorBatch.add(sanitized)
            if (pendingSensorBatch.size >= MAX_BLOCK_EVENTS) {
                toFlushNow = ArrayList(pendingSensorBatch)
                pendingSensorBatch.clear()
                sensorFlushScheduled = false
            } else if (!sensorFlushScheduled) {
                sensorFlushScheduled = true
                sensorHandler?.postDelayed(flushSensorBatchRunnable, SENSOR_FLUSH_MS)
            }
        }
        toFlushNow?.let { store.appendBatch(it) }
    }

    private fun flushPendingSensorBatch() {
        val batch: List<SensorEventRecord> = synchronized(sensorBatchLock) {
            sensorFlushScheduled = false
            if (pendingSensorBatch.isEmpty()) return
            ArrayList(pendingSensorBatch).also { pendingSensorBatch.clear() }
        }
        store.appendBatch(batch)
    }

    private fun appendRecord(record: SensorEventRecord) {
        store.append(privacyFilter.sanitizeEvent(record))
    }

    private fun registerStateReceiver(filter: IntentFilter, handler: Handler) {
        ContextCompat.registerReceiver(
            appContext,
            stateReceiver,
            filter,
            null,
            handler,
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
    }

    private companion object {
        const val IMU_PERIOD_US = 50_000
        const val ORIENTATION_PERIOD_US = 100_000

        /** Readings saved together compress far better; a crash loses at most this much that is not saved yet. */
        const val SENSOR_FLUSH_MS = 1_000L
    }
}
