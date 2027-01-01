package org.prism.sensor

import android.Manifest
import android.app.AppOpsManager
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.Process
import android.provider.Settings
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.SnackbarHostState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.health.connect.client.HealthConnectClient
import androidx.health.connect.client.PermissionController
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.prism.sensor.collectors.NotificationCollectorService
import org.prism.sensor.network.PairingUriParser
import org.prism.sensor.network.UploadScheduler
import org.prism.sensor.service.CollectionForegroundService
import org.prism.sensor.storage.CallRecord
import org.prism.sensor.storage.RawNotification
import org.prism.sensor.ui.ConsentActivity
import org.prism.sensor.ui.HealthConnectState
import org.prism.sensor.ui.MainActions
import org.prism.sensor.ui.MainScreen
import org.prism.sensor.network.DiscoveredHub
import org.prism.sensor.ui.PermissionSnapshot
import org.prism.sensor.ui.SelfReportActivity
import org.prism.sensor.ui.theme.PrismTheme
import org.prism.sensor.wearable.WearableSyncWorker

class MainActivity : ComponentActivity(), MainActions {

    private lateinit var container: SensorAppContainer
    private val snackbar = SnackbarHostState()
    private var permissions by mutableStateOf(PermissionSnapshot())
    /** Last known Health Connect grant (needs a suspend query, so cached here). */
    private var hcGranted = false
    private var connecting by mutableStateOf(false)
    /** Mirrors [org.prism.sensor.consent.ConsentStore.collectionEnabled] for the UI. */
    private var collectionOn by mutableStateOf(false)

    private val runtimePermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) {
        container.refreshState()
        refreshPermissions()
    }

    private val callLogPermLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        container.consentStore.callLogEnabled = granted
        if (granted) NotificationCollectorService.restoreCalls()
        if (!granted) notify(getString(R.string.msg_call_log_denied))
        refreshPermissions()
    }

    private val safExportLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("application/gzip")
    ) { uri ->
        if (uri != null) {
            lifecycleScope.launch(Dispatchers.IO) {
                try {
                    val res = contentResolver.openOutputStream(uri)?.use { out ->
                        container.exporter.exportToStream(out, gzip = true)
                    }
                    notify(getString(R.string.msg_export_done))
                } catch (t: Throwable) {
                    Log.w(TAG, "Export failed", t)
                    notify(getString(R.string.msg_export_failed))
                }
            }
        }
    }

    private val healthConnectPermLauncher = registerForActivityResult(
        PermissionController.createRequestPermissionResultContract()
    ) {
        lifecycleScope.launch {
            hcGranted = container.wearableAdapter.refreshAvailability()
            container.refreshState()
            refreshPermissions()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        container = SensorAppContainer.get(applicationContext)
        if (!container.consentStore.accepted) {
            startActivity(Intent(this, ConsentActivity::class.java))
            finish()
            return
        }
        refreshPermissions()

        setContent {
            PrismTheme {
                val state by container.state.collectAsStateWithLifecycle()
                MainScreen(
                    state = state,
                    permissions = permissions,
                    collectionEnabled = collectionOn,
                    connecting = connecting,
                    snackbarHostState = snackbar,
                    actions = this,
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        container.refreshState()
        refreshPermissions()
        lifecycleScope.launch {
            hcGranted = container.wearableAdapter.refreshAvailability()
            container.refreshState()
            refreshPermissions()
        }
    }

    override fun onStop() {
        // Collection runs in CollectionForegroundService and must NOT stop when MainActivity leaves foreground.
        container.discoveryManager.stopDiscovery()
        super.onStop()
    }

    // ------------------------------------------------------------ MainActions

    override fun startCollection() {
        if (!container.consentStore.collectionEnabled) {
            notify(getString(R.string.msg_collection_off))
            return
        }
        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestRuntimePermissions()
        }
        CollectionForegroundService.start(this)
    }

    override fun pauseOrResume() {
        when (container.state.value.status) {
            CollectionStatus.COLLECTING -> CollectionForegroundService.pause(this)
            CollectionStatus.PAUSED -> CollectionForegroundService.resume(this)
            CollectionStatus.STOPPED -> Unit
        }
    }

    override fun stopCollection() = CollectionForegroundService.stop(this)

    override fun openCheckIn() {
        if (!container.consentStore.mayCollect) {
            notify(getString(R.string.msg_collection_off))
            return
        }
        startActivity(Intent(this, SelfReportActivity::class.java))
    }

    override fun requestRuntimePermissions() {
        val perms = buildList {
            if (Build.VERSION.SDK_INT >= 33) add(Manifest.permission.POST_NOTIFICATIONS)
            if (Build.VERSION.SDK_INT >= 29) add(Manifest.permission.ACTIVITY_RECOGNITION)
        }
        if (perms.isNotEmpty()) runtimePermLauncher.launch(perms.toTypedArray())
    }

    override fun openUsageAccess() = startActivity(Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS))

    override fun openAppInfo() {
        startActivity(
            Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                data = Uri.fromParts("package", packageName, null)
            }
        )
    }

    override fun requestBatteryExemption() {
        try {
            startActivity(
                Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS).apply {
                    data = Uri.fromParts("package", packageName, null)
                }
            )
        } catch (_: Throwable) {
            startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
        }
    }

    override fun connectHealthConnect() {
        when (container.wearableAdapter.sdkStatus()) {
            HealthConnectClient.SDK_AVAILABLE ->
                healthConnectPermLauncher.launch(container.wearableAdapter.requiredPermissions)
            HealthConnectClient.SDK_UNAVAILABLE_PROVIDER_UPDATE_REQUIRED ->
                notify(getString(R.string.msg_hc_update))
            else -> notify(getString(R.string.msg_hc_unavailable))
        }
    }

    override fun exportData() {
        safExportLauncher.launch(getString(R.string.export_filename, System.currentTimeMillis()))
    }

    override fun searchHubs() {
        container.discoveryManager.startDiscovery()
        notify(getString(R.string.msg_searching))
    }

    override fun connectToHub(hub: DiscoveredHub, pin: String) {
        pair(hub.host, hub.port, hub.tlsSpkiSha256, pin)
    }

    override fun connectWithLink(link: String) {
        val parsed = try {
            PairingUriParser.parse(link)
        } catch (t: Throwable) {
            // Type only: the message can contain the link, which holds the pairing PIN.
            Log.w(TAG, "Invalid pairing link: ${t.javaClass.simpleName}")
            notify(getString(R.string.msg_invalid_link))
            return
        }
        pair(parsed.host, parsed.port, parsed.tlsSpkiSha256, parsed.pin)
    }

    override fun syncNow() {
        if (!container.consentStore.mayCollect) {
            notify(getString(R.string.msg_collection_off))
            return
        }
        UploadScheduler.enqueueImmediate(applicationContext)
        notify(getString(R.string.msg_syncing))
    }

    override fun disconnect() {
        container.pairingStore.clear()
        container.clearLatest()
        container.refreshState()
        notify(getString(R.string.msg_disconnected))
    }

    override fun openNotificationAccess() = startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS))

    override fun setCollectionEnabled(enabled: Boolean) {
        collectionOn = enabled
        if (enabled) {
            container.consentStore.collectionEnabled = true
            NotificationCollectorService.reattach(this)
            // Notifications are captured without a recording session, so uploads resume now;
            // Health Connect sync resumes with the next recording, as it starts there.
            if (container.pairingStore.load() != null) UploadScheduler.schedulePeriodic(applicationContext)
        } else {
            // Turn off and record the owed purge atomically, so a process death during the
            // teardown below can never leave raw content stored with no pending purge. The
            // off flag lands before the deletion is queued, and ingest checks it, so nothing
            // can be written after the purge.
            container.consentStore.disableAndMarkPurge()
            container.notificationIngest.queuePurge()
            container.notificationIngest.execute { container.callIngest.clear() }
            CollectionForegroundService.stop(this)
            UploadScheduler.cancel(applicationContext)
            WearableSyncWorker.cancel(applicationContext)
        }
    }

    override fun recentNotifications(): List<RawNotification> = container.rawContentStore.recent(RECENT_SHOWN)

    override fun recentCalls(): List<CallRecord> = container.rawContentStore.recentCalls(RECENT_CALLS_READ)

    override fun setCallLogEnabled(enabled: Boolean) {
        if (enabled && !container.callLogReader.hasPermission()) {
            callLogPermLauncher.launch(Manifest.permission.READ_CALL_LOG)
            return
        }
        container.consentStore.callLogEnabled = enabled
        if (enabled) NotificationCollectorService.restoreCalls()
        refreshPermissions()
    }

    // ------------------------------------------------------------ internals

    private fun pair(host: String, port: Int, tlsFp: String, pin: String) {
        connecting = true
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val cfg = container.httpClient.pair(host, port, tlsFp, container.deviceRef, pin)
                container.pairingStore.save(cfg)
                container.recordSyncOutcome(getString(R.string.sync_connected_outcome))
                container.refreshState()
                withContext(Dispatchers.Main) {
                    if (container.consentStore.mayCollect) {
                        UploadScheduler.schedulePeriodic(applicationContext)
                        UploadScheduler.enqueueImmediate(applicationContext)
                    }
                }
                notify(getString(R.string.msg_connected, cfg.hubId))
            } catch (t: Throwable) {
                // Technical detail goes to logcat for the study team, not the participant.
                Log.w(TAG, "Pairing failed", t)
                container.recordSyncOutcome(getString(R.string.sync_connect_failed_outcome))
                notify(getString(R.string.msg_connect_failed))
            } finally {
                withContext(Dispatchers.Main) { connecting = false }
            }
        }
    }

    private fun notify(message: String) {
        lifecycleScope.launch(Dispatchers.Main) {
            snackbar.currentSnackbarData?.dismiss()
            snackbar.showSnackbar(message)
        }
    }

    private fun refreshPermissions() {
        val notifOk = Build.VERSION.SDK_INT < 33 ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        val actOk = Build.VERSION.SDK_INT < 29 ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.ACTIVITY_RECOGNITION) == PackageManager.PERMISSION_GRANTED
        val pm = getSystemService(PowerManager::class.java)
        collectionOn = container.consentStore.collectionEnabled
        permissions = PermissionSnapshot(
            notificationAccess = packageName in NotificationManagerCompat.getEnabledListenerPackages(this),
            callLog = container.consentStore.callLogEnabled && container.callLogReader.hasPermission(),
            notifications = notifOk,
            activityRecognition = actOk,
            usageAccess = hasUsageStatsPermission(),
            batteryExempt = pm?.isIgnoringBatteryOptimizations(packageName) == true,
            healthConnect = when (container.wearableAdapter.sdkStatus()) {
                HealthConnectClient.SDK_AVAILABLE -> HealthConnectState.AVAILABLE
                HealthConnectClient.SDK_UNAVAILABLE_PROVIDER_UPDATE_REQUIRED -> HealthConnectState.UPDATE_REQUIRED
                else -> HealthConnectState.UNAVAILABLE
            },
            healthConnectGranted = hcGranted,
        )
    }

    private fun hasUsageStatsPermission(): Boolean {
        val appOps = getSystemService(AppOpsManager::class.java) ?: return false
        val mode = if (Build.VERSION.SDK_INT >= 29) {
            appOps.unsafeCheckOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), packageName)
        } else {
            @Suppress("DEPRECATION")
            appOps.checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), packageName)
        }
        return mode == AppOpsManager.MODE_ALLOWED
    }

    private companion object {
        const val TAG = "PrismMain"
        const val RECENT_SHOWN = 3

        /** Enough to group several calls from the same person. */
        const val RECENT_CALLS_READ = 20
    }
}
