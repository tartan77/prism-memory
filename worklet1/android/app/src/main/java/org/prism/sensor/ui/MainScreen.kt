package org.prism.sensor.ui

import android.text.format.DateUtils
import android.text.format.Formatter
import androidx.activity.compose.BackHandler
import androidx.annotation.StringRes
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Call
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import org.prism.sensor.CollectionStatus
import org.prism.sensor.CollectorUiState
import org.prism.sensor.R
import org.prism.sensor.network.DiscoveredHub
import org.prism.sensor.network.PairingUriParser
import org.prism.sensor.storage.CallRecord
import org.prism.sensor.storage.RawNotification
import org.prism.sensor.ui.components.BigHeader
import org.prism.sensor.ui.components.CodeInput
import org.prism.sensor.ui.components.IconBadge
import org.prism.sensor.ui.components.InfoCard
import org.prism.sensor.ui.components.LinkButton
import org.prism.sensor.ui.components.ListRow
import org.prism.sensor.ui.components.PillButton
import org.prism.sensor.ui.components.PrismCard
import org.prism.sensor.ui.components.PrismIcons
import org.prism.sensor.ui.components.PrismSwitch
import org.prism.sensor.ui.components.RowDivider
import org.prism.sensor.ui.components.SectionHeader
import org.prism.sensor.ui.components.SyncIllustration
import org.prism.sensor.ui.theme.Prism
import java.util.Locale

/** Queue fill fraction at which the storage line turns into a warning. */
private const val STORAGE_WARN_FRACTION = 0.8f

@Immutable
data class PermissionSnapshot(
    val notifications: Boolean = false,
    val activityRecognition: Boolean = false,
    val usageAccess: Boolean = false,
    val batteryExempt: Boolean = false,
    val healthConnect: HealthConnectState = HealthConnectState.UNAVAILABLE,
    /** At least one Health Connect read permission is granted. */
    val healthConnectGranted: Boolean = false,
    val notificationAccess: Boolean = false,
    /** Call history is switched on and permitted. */
    val callLog: Boolean = false,
) {
    private val required get() = listOf(notifications && activityRecognition, usageAccess, batteryExempt)
    val requiredGranted: Int get() = required.count { it }
    val requiredTotal: Int get() = required.size
    val missing: Int get() = requiredTotal - requiredGranted
}

enum class HealthConnectState { AVAILABLE, UPDATE_REQUIRED, UNAVAILABLE }

/** Every side effect the UI can trigger; implemented by MainActivity. */
interface MainActions {
    fun startCollection()
    fun pauseOrResume()
    fun stopCollection()
    fun openCheckIn()
    fun requestRuntimePermissions()
    fun openUsageAccess()
    fun openAppInfo()
    fun requestBatteryExemption()
    fun connectHealthConnect()
    fun exportData()
    fun searchHubs()
    fun connectToHub(hub: DiscoveredHub, pin: String)
    fun connectWithLink(link: String)
    fun syncNow()
    fun disconnect()
    fun openNotificationAccess()
    /** The master switch. Turning it off stops capture and deletes the stored notification content. */
    fun setCollectionEnabled(enabled: Boolean)
    /** Reads and decrypts on-device content; call off the main thread. */
    fun recentNotifications(): List<RawNotification>
    /** Same as [recentNotifications], for calls. */
    fun recentCalls(): List<CallRecord>
    fun setCallLogEnabled(enabled: Boolean)
}

private enum class Tab(@StringRes val label: Int, val icon: ImageVector) {
    HOME(R.string.tab_home, PrismIcons.Home),
    SYNC(R.string.tab_sync, PrismIcons.Sync),
    SETTINGS(R.string.tab_settings, Icons.Filled.Settings),
}

@Composable
fun MainScreen(
    state: CollectorUiState,
    permissions: PermissionSnapshot,
    collectionEnabled: Boolean,
    connecting: Boolean,
    snackbarHostState: SnackbarHostState,
    actions: MainActions,
) {
    var tabIndex by rememberSaveable { mutableIntStateOf(0) }
    var privacyOpen by rememberSaveable { mutableStateOf(false) }
    val tab = Tab.entries[tabIndex]
    val goTo: (Tab) -> Unit = {
        tabIndex = it.ordinal
        privacyOpen = false
    }
    BackHandler(enabled = privacyOpen) { privacyOpen = false }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = { SnackbarHost(snackbarHostState) },
        bottomBar = {
            NavigationBar(containerColor = MaterialTheme.colorScheme.background, tonalElevation = 0.dp) {
                Tab.entries.forEachIndexed { i, t ->
                    NavigationBarItem(
                        selected = i == tabIndex,
                        onClick = { goTo(t) },
                        icon = { Icon(t.icon, contentDescription = null) },
                        label = { Text(stringResource(t.label), style = MaterialTheme.typography.labelMedium) },
                        colors = NavigationBarItemDefaults.colors(
                            indicatorColor = Prism.colors.navIndicator,
                            selectedIconColor = MaterialTheme.colorScheme.primary,
                            selectedTextColor = MaterialTheme.colorScheme.onSurface,
                            unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                            unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant,
                        ),
                    )
                }
            }
        },
    ) { padding ->
        AnimatedContent(
            targetState = tab to privacyOpen,
            transitionSpec = { fadeIn() togetherWith fadeOut() },
            label = "tab",
            modifier = Modifier.padding(padding),
        ) { (current, privacy) ->
            LazyColumn(
                modifier = Modifier.fillMaxSize().statusBarsPadding(),
                contentPadding = PaddingValues(start = 14.dp, end = 14.dp, bottom = 24.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                when (current) {
                    Tab.HOME -> home(state, permissions, collectionEnabled, actions, goTo)
                    Tab.SYNC -> sync(state, connecting, actions)
                    Tab.SETTINGS -> if (privacy) {
                        privacyPage(permissions, collectionEnabled, actions) { privacyOpen = false }
                    } else {
                        settings(permissions, actions) { privacyOpen = true }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- Home

private fun LazyListScope.home(
    state: CollectorUiState,
    permissions: PermissionSnapshot,
    collectionEnabled: Boolean,
    actions: MainActions,
    goTo: (Tab) -> Unit,
) {
    item {
        BigHeader(
            stringResource(R.string.app_name),
            stringResource(if (collectionEnabled) R.string.home_header_sub else R.string.home_header_sub_off),
            height = 160.dp,
        )
    }
    item {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            LastMessageCard(
                collectionEnabled = collectionEnabled,
                accessGranted = permissions.notificationAccess,
                recentNotifications = actions::recentNotifications,
                onOpenAccess = actions::openNotificationAccess,
            )
            RecentCallsCard(collectionEnabled, actions::recentCalls)
        }
    }
    item { SuggestionCard(state.latest?.conclusion?.suggestions.orEmpty()) }
    item {
        PrismCard {
            ListRow(
                title = stringResource(R.string.home_checkin_title),
                supporting = stringResource(if (collectionEnabled) R.string.home_checkin_body else R.string.msg_collection_off),
                icon = PrismIcons.Mood,
                badgeColor = Prism.colors.badgeYellow,
                onClick = if (collectionEnabled) actions::openCheckIn else null,
                trailing = if (collectionEnabled) ({ Chevron() }) else null,
            )
        }
    }

    if (permissions.missing > 0) {
        item {
            PrismCard {
                ListRow(
                    title = stringResource(R.string.home_setup_title),
                    supporting = pluralStringResource(R.plurals.home_setup_body, permissions.missing, permissions.missing),
                    icon = Icons.Filled.Info,
                    badgeColor = Prism.colors.badgeOrange,
                    onClick = { goTo(Tab.SETTINGS) },
                    trailing = { Chevron() },
                )
            }
        }
    }

    item { RecordingRow(state.status, actions) }
    item { DataCard(state, actions, goTo) }
}

/** Sensor recording control: deliberately small, the assistant cards lead. */
@Composable
private fun RecordingRow(status: CollectionStatus, actions: MainActions) {
    val on = status != CollectionStatus.STOPPED
    PrismCard {
        ListRow(
            title = stringResource(R.string.home_switch_title),
            supporting = stringResource(
                when (status) {
                    CollectionStatus.COLLECTING -> R.string.home_switch_on
                    CollectionStatus.PAUSED -> R.string.home_switch_paused
                    CollectionStatus.STOPPED -> R.string.home_switch_off
                },
            ),
            trailing = {
                PrismSwitch(
                    checked = on,
                    onCheckedChange = { if (it) actions.startCollection() else actions.stopCollection() },
                )
            },
        )
        if (on) {
            RowDivider()
            Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                LinkButton(
                    stringResource(if (status == CollectionStatus.PAUSED) R.string.action_resume else R.string.action_pause_recording),
                    onClick = actions::pauseOrResume,
                )
            }
        }
    }
}

@Composable
private fun DataCard(state: CollectorUiState, actions: MainActions, goTo: (Tab) -> Unit) {
    val context = LocalContext.current
    val q = state.queueStats
    val waiting = q.pendingCount + q.inFlightCount
    val paired = state.pairedHub != null
    val fraction = if (state.queueCapacityBytes > 0) {
        (q.totalBytes.toFloat() / state.queueCapacityBytes).coerceIn(0f, 1f)
    } else {
        0f
    }
    val c = Prism.colors

    PrismCard {
        if (waiting == 0) {
            ListRow(
                title = stringResource(R.string.home_all_synced),
                supporting = lastSyncText(state),
                icon = Icons.Filled.Check,
                badgeColor = c.badgeGreen,
            )
        } else {
            ListRow(
                title = pluralStringResource(R.plurals.home_waiting, waiting, fmtCount(waiting)),
                supporting = stringResource(if (paired) R.string.home_waiting_paired else R.string.home_waiting_unpaired),
                icon = PrismIcons.Sync,
                badgeColor = c.badgeBlue,
                onClick = if (paired) actions::syncNow else ({ goTo(Tab.SYNC) }),
                trailing = { if (paired) Icon(Icons.Filled.Refresh, null, tint = MaterialTheme.colorScheme.onSurfaceVariant) else Chevron() },
            )
        }
        RowDivider()
        Row(
            Modifier.fillMaxWidth().padding(vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            IconBadge(PrismIcons.Storage, c.badgePurple)
            Column(Modifier.weight(1f)) {
                Text(stringResource(R.string.home_storage_title), style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(8.dp))
                LinearProgressIndicator(
                    progress = { fraction },
                    modifier = Modifier.fillMaxWidth().height(6.dp),
                    color = if (fraction > STORAGE_WARN_FRACTION) c.warn else c.accentBright,
                    trackColor = c.divider,
                    strokeCap = StrokeCap.Round,
                    gapSize = 0.dp,
                    drawStopIndicator = {},
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    if (fraction > STORAGE_WARN_FRACTION) {
                        stringResource(R.string.home_storage_full)
                    } else {
                        stringResource(
                            R.string.home_storage,
                            Formatter.formatShortFileSize(context, q.totalBytes),
                            Formatter.formatShortFileSize(context, state.queueCapacityBytes),
                        )
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = if (fraction > STORAGE_WARN_FRACTION) c.warn else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        if (q.deadLetterCount > 0) {
            Text(
                stringResource(R.string.home_sync_problem),
                style = MaterialTheme.typography.bodySmall,
                color = c.warn,
                modifier = Modifier.padding(bottom = 12.dp),
            )
        }
    }
}

@Composable
private fun lastSyncText(state: CollectorUiState): String =
    if (state.lastSyncMessage != null && state.lastSyncAtMs != null) {
        stringResource(
            R.string.home_last_synced,
            state.lastSyncMessage,
            DateUtils.getRelativeTimeSpanString(state.lastSyncAtMs, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS)
                .toString().lowercase(Locale.getDefault()),
        )
    } else {
        stringResource(R.string.home_never_synced)
    }

// ---------------------------------------------------------------- Sync

private fun LazyListScope.sync(state: CollectorUiState, connecting: Boolean, actions: MainActions) {
    val paired = state.pairedHub
    item {
        BigHeader(
            stringResource(R.string.tab_sync),
            if (paired != null) stringResource(R.string.sync_header_connected, paired.hubId) else stringResource(R.string.sync_header_not_connected),
            height = 160.dp,
        )
    }
    item { SyncIllustration(connected = paired != null) }

    if (paired != null) {
        item { ConnectedCard(paired.hubId, actions) }
        return
    }

    item {
        SectionHeader(stringResource(R.string.sync_section_nearby)) {
            LinkButton(stringResource(R.string.action_search), onClick = actions::searchHubs)
        }
    }
    item { NearbyHubs(state.discoveredHubs, connecting, actions) }
    item { LinkPrompt(connecting, actions) }
}

@Composable
private fun ConnectedCard(hubName: String, actions: MainActions) {
    var confirm by remember { mutableStateOf(false) }
    PrismCard(contentPadding = PaddingValues(20.dp)) {
        Text(stringResource(R.string.sync_connected_body, hubName), style = MaterialTheme.typography.bodyMedium)
        Spacer(Modifier.height(16.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            PillButton(
                stringResource(R.string.action_sync_now),
                onClick = actions::syncNow,
                modifier = Modifier.weight(1f),
                leading = { Icon(PrismIcons.Sync, null, Modifier.size(18.dp)) },
            )
            LinkButton(stringResource(R.string.action_disconnect), onClick = { confirm = true })
        }
    }
    if (confirm) {
        AlertDialog(
            onDismissRequest = { confirm = false },
            title = { Text(stringResource(R.string.sync_disconnect_title, hubName)) },
            text = { Text(stringResource(R.string.sync_disconnect_body)) },
            confirmButton = {
                TextButton(onClick = {
                    confirm = false
                    actions.disconnect()
                }) { Text(stringResource(R.string.action_disconnect)) }
            },
            dismissButton = { TextButton(onClick = { confirm = false }) { Text(stringResource(R.string.action_cancel)) } },
        )
    }
}

@Composable
private fun NearbyHubs(hubs: List<DiscoveredHub>, connecting: Boolean, actions: MainActions) {
    var selected by remember { mutableStateOf<DiscoveredHub?>(null) }
    PrismCard {
        if (hubs.isEmpty()) {
            Text(
                stringResource(R.string.sync_searching),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(vertical = 16.dp),
            )
        } else {
            hubs.forEachIndexed { i, h ->
                ListRow(
                    title = h.hubId,
                    supporting = stringResource(R.string.sync_hub_tap_to_connect),
                    icon = PrismIcons.Hub,
                    badgeColor = Prism.colors.badgeBlue,
                    onClick = if (connecting) null else ({ selected = h }),
                    trailing = { Chevron() },
                )
                if (i != hubs.lastIndex) RowDivider()
            }
        }
    }
    selected?.let { hub ->
        PinDialog(
            hubName = hub.hubId,
            onDismiss = { selected = null },
            onConfirm = { pin ->
                selected = null
                actions.connectToHub(hub, pin)
            },
        )
    }
}

@Composable
private fun PinDialog(hubName: String, onDismiss: () -> Unit, onConfirm: (String) -> Unit) {
    val pinLength = PairingUriParser.PIN_LENGTH
    var pin by rememberSaveable { mutableStateOf("") }
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        title = { Text(stringResource(R.string.sync_pin_title, hubName)) },
        text = {
            Column {
                Text(stringResource(R.string.sync_pin_body, pinLength))
                Spacer(Modifier.height(16.dp))
                CodeInput(
                    value = pin,
                    length = pinLength,
                    onValueChange = { pin = it },
                    label = stringResource(R.string.sync_pin_label),
                )
            }
        },
        confirmButton = {
            TextButton(onClick = { onConfirm(pin) }, enabled = pin.length == pinLength) {
                Text(stringResource(R.string.action_connect))
            }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.action_cancel)) } },
    )
}

@Composable
private fun LinkPrompt(connecting: Boolean, actions: MainActions) {
    var open by remember { mutableStateOf(false) }
    var link by rememberSaveable { mutableStateOf("") }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
        Text(stringResource(R.string.sync_have_link), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        LinkButton(stringResource(R.string.sync_paste_it), onClick = { open = true })
    }
    if (connecting) {
        Text(
            stringResource(R.string.sync_connecting),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.fillMaxWidth(),
            textAlign = TextAlign.Center,
        )
    }
    if (open) {
        AlertDialog(
            onDismissRequest = { open = false },
            containerColor = MaterialTheme.colorScheme.surfaceContainer,
            title = { Text(stringResource(R.string.sync_link_title)) },
            text = {
                OutlinedTextField(
                    value = link,
                    onValueChange = { link = it },
                    label = { Text(stringResource(R.string.sync_link_label)) },
                    supportingText = { Text(stringResource(R.string.sync_link_support)) },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(autoCorrectEnabled = false),
                    modifier = Modifier.fillMaxWidth(),
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        open = false
                        actions.connectWithLink(link.trim())
                    },
                    enabled = !connecting && link.isNotBlank(),
                ) { Text(stringResource(R.string.action_connect)) }
            },
            dismissButton = { TextButton(onClick = { open = false }) { Text(stringResource(R.string.action_cancel)) } },
        )
    }
}

// ---------------------------------------------------------------- Settings

private fun LazyListScope.settings(p: PermissionSnapshot, actions: MainActions, openPrivacy: () -> Unit) {
    item {
        BigHeader(
            stringResource(R.string.tab_settings),
            if (p.missing == 0) {
                stringResource(R.string.settings_progress_all)
            } else {
                pluralStringResource(R.plurals.settings_progress_left, p.missing, p.missing)
            },
            height = 160.dp,
        )
    }
    item { SectionHeader(stringResource(R.string.settings_progress_title)) }
    item {
        val c = Prism.colors
        PrismCard {
            PermissionRow(
                R.string.perm_runtime_title,
                R.string.perm_runtime_body,
                PrismIcons.Bell,
                c.badgeBlue,
                p.notifications && p.activityRecognition,
                actions::requestRuntimePermissions,
            )
            RowDivider()
            PermissionRow(R.string.perm_usage_title, R.string.perm_usage_body, PrismIcons.Apps, c.badgeOrange, p.usageAccess, actions::openUsageAccess)
            RowDivider()
            PermissionRow(
                R.string.perm_battery_title,
                R.string.perm_battery_body,
                PrismIcons.Battery,
                c.badgeGreen,
                p.batteryExempt,
                actions::requestBatteryExemption,
            )
            RowDivider()
            when (p.healthConnect) {
                HealthConnectState.UNAVAILABLE -> ListRow(
                    title = stringResource(R.string.perm_hc_title),
                    supporting = stringResource(R.string.msg_hc_unavailable),
                    icon = Icons.Filled.Favorite,
                    badgeColor = c.badgeGrey,
                )
                else -> PermissionRow(
                    R.string.perm_hc_title,
                    if (p.healthConnect == HealthConnectState.UPDATE_REQUIRED) R.string.msg_hc_update else R.string.perm_hc_body,
                    Icons.Filled.Favorite,
                    c.badgePink,
                    p.healthConnectGranted,
                    actions::connectHealthConnect,
                )
            }
        }
    }

    if (!p.usageAccess) {
        item {
            PrismCard(contentPadding = PaddingValues(20.dp)) {
                Text(stringResource(R.string.restricted_title), style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(4.dp))
                Text(stringResource(R.string.restricted_body), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(8.dp))
                LinkButton(stringResource(R.string.action_open_app_settings), onClick = actions::openAppInfo, modifier = Modifier.padding(start = 0.dp))
            }
        }
    }

    item { SectionHeader(stringResource(R.string.settings_section_data)) }
    item {
        PrismCard {
            ListRow(
                title = stringResource(R.string.export_title),
                supporting = stringResource(R.string.export_body),
                icon = PrismIcons.Download,
                badgeColor = Prism.colors.badgePurple,
                onClick = actions::exportData,
                trailing = { Chevron() },
            )
        }
    }
    item {
        PrismCard {
            ListRow(
                title = stringResource(R.string.privacy_page_title),
                supporting = stringResource(R.string.privacy_page_body),
                icon = PrismIcons.Shield,
                badgeColor = Prism.colors.badgeBlue,
                onClick = openPrivacy,
                trailing = { Chevron() },
            )
        }
    }
}

// ---------------------------------------------------------------- Privacy & data

private fun LazyListScope.privacyPage(
    p: PermissionSnapshot,
    collectionEnabled: Boolean,
    actions: MainActions,
    onBack: () -> Unit,
) {
    item {
        BigHeader(
            stringResource(R.string.privacy_page_title),
            null,
            height = 140.dp,
            leading = { LinkButton(stringResource(R.string.action_back), onClick = onBack) },
        )
    }
    item {
        InfoCard(
            title = stringResource(R.string.privacy_title),
            body = stringResource(R.string.privacy_body),
            icon = PrismIcons.Shield,
        )
    }
    item {
        var confirmOff by rememberSaveable { mutableStateOf(false) }
        if (confirmOff) {
            AlertDialog(
                onDismissRequest = { confirmOff = false },
                title = { Text(stringResource(R.string.master_off_title)) },
                text = { Text(stringResource(R.string.master_off_body)) },
                confirmButton = {
                    TextButton(onClick = {
                        confirmOff = false
                        actions.setCollectionEnabled(false)
                    }) { Text(stringResource(R.string.master_off_confirm)) }
                },
                dismissButton = {
                    TextButton(onClick = { confirmOff = false }) { Text(stringResource(R.string.action_cancel)) }
                },
            )
        }
        PrismCard {
            ListRow(
                title = stringResource(R.string.master_switch_title),
                supporting = stringResource(
                    if (collectionEnabled) R.string.master_switch_on else R.string.master_switch_off,
                ),
                trailing = {
                    PrismSwitch(
                        checked = collectionEnabled,
                        onCheckedChange = { if (it) actions.setCollectionEnabled(true) else confirmOff = true },
                    )
                },
            )
            RowDivider()
            PermissionRow(
                R.string.perm_listener_title,
                R.string.perm_listener_body,
                PrismIcons.Bell,
                Prism.colors.badgeBlue,
                p.notificationAccess,
                actions::openNotificationAccess,
            )
            RowDivider()
            PermissionRow(
                R.string.perm_call_log_title,
                R.string.perm_call_log_body,
                Icons.Filled.Call,
                Prism.colors.badgeGreen,
                p.callLog,
            ) { actions.setCallLogEnabled(!p.callLog) }
        }
    }
    item { DisclosureSections() }
}

/**
 * Permission row with a switch. Android won't let an app grant itself permissions, so
 * flipping the switch opens the matching system screen; the switch shows the real state.
 */
@Composable
private fun PermissionRow(
    @StringRes title: Int,
    @StringRes supporting: Int,
    icon: ImageVector,
    badge: Color,
    granted: Boolean,
    onOpen: () -> Unit,
) {
    ListRow(
        title = stringResource(title),
        supporting = stringResource(supporting),
        icon = icon,
        badgeColor = badge,
        onClick = onOpen,
        trailing = { PrismSwitch(checked = granted, onCheckedChange = { onOpen() }) },
    )
}

// ---------------------------------------------------------------- shared

@Composable
private fun Chevron() {
    Icon(Icons.Filled.KeyboardArrowRight, contentDescription = null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
}

/** Fallback display text for a snake_case id that has no friendly mapping. */
internal fun humanize(id: String): String =
    id.split('_').joinToString(" ") { w -> w.replaceFirstChar { it.titlecase(Locale.getDefault()) } }

private fun fmtCount(n: Int): String = String.format(Locale.getDefault(), "%,d", n)
