package org.prism.sensor.ui

import android.text.format.DateUtils
import android.util.Log
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Call
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.KeyboardArrowRight
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.prism.sensor.R
import org.prism.sensor.network.SuggestionItem
import org.prism.sensor.storage.CallRecord
import org.prism.sensor.storage.RawNotification
import org.prism.sensor.ui.components.ListRow
import org.prism.sensor.ui.components.PrismCard
import org.prism.sensor.ui.components.PrismIcons
import org.prism.sensor.ui.components.RowDivider
import org.prism.sensor.ui.theme.Prism
import kotlin.math.roundToInt

private const val REFRESH_MS = 3_000L

/** Re-reads on-device content while the screen is visible; null while off or until the first read finishes. */
@Composable
private fun <T> polled(collectionEnabled: Boolean, read: () -> List<T>): List<T>? {
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    // null while the first read is running, so the empty state does not flash.
    val rows by produceState<List<T>?>(null, collectionEnabled, lifecycle) {
        value = null
        if (!collectionEnabled) return@produceState
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            while (true) {
                // Keystore decryption stays off the main thread; a storage failure keeps the last list.
                withContext(Dispatchers.IO) {
                    runCatching(read)
                        // Type only: no content in logcat.
                        .onFailure { Log.w("PrismNotifications", "recent read failed: ${it.javaClass.simpleName}") }
                        .getOrNull()
                }?.let { value = it }
                delay(REFRESH_MS)
            }
        }
    }
    return rows
}

/** Who called lately, by name. Read from the encrypted on-device store; shows nothing until there is a call. */
@Composable
fun RecentCallsCard(collectionEnabled: Boolean, recentCalls: () -> List<CallRecord>) {
    val calls = polled(collectionEnabled, recentCalls)?.let { summarizeCalls(it, CALLERS_SHOWN) }
    if (calls.isNullOrEmpty()) return
    PrismCard {
        calls.forEachIndexed { i, call ->
            if (i > 0) RowDivider()
            val latest = call.latest
            val outcome = when {
                call.missedInARow > 0 ->
                    pluralStringResource(R.plurals.call_missed, call.missedInARow, call.missedInARow)
                latest.direction == "outgoing" -> stringResource(R.string.call_outgoing)
                latest.status == "declined" -> stringResource(R.string.call_declined)
                latest.status == "answered" -> stringResource(R.string.call_answered)
                else -> stringResource(R.string.call_incoming)
            }
            val time = DateUtils.getRelativeTimeSpanString(
                latest.startedAtMs, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS,
            )
            ListRow(
                title = latest.callerName.ifBlank { stringResource(R.string.call_unknown) },
                supporting = "$outcome\n$time",
                icon = Icons.Filled.Call,
                badgeColor = if (call.missedInARow > 0) Prism.colors.badgeOrange else Prism.colors.badgeGreen,
            )
        }
    }
}

private const val CALLERS_SHOWN = 3

/** The newest notifications, read from the encrypted on-device store while the screen is visible. */
@Composable
fun LastMessageCard(
    collectionEnabled: Boolean,
    accessGranted: Boolean,
    recentNotifications: () -> List<RawNotification>,
    onOpenAccess: () -> Unit,
) {
    val messages = polled(collectionEnabled, recentNotifications)

    PrismCard {
        val shown = messages.orEmpty()
        when {
            !collectionEnabled -> ListRow(
                title = stringResource(R.string.last_message_title),
                supporting = stringResource(R.string.last_message_off),
                icon = PrismIcons.Bell,
                badgeColor = Prism.colors.badgeGrey,
            )
            !accessGranted -> ListRow(
                title = stringResource(R.string.last_message_title),
                supporting = stringResource(R.string.last_message_needs_access),
                icon = Icons.Filled.Info,
                badgeColor = Prism.colors.badgeOrange,
                onClick = onOpenAccess,
                trailing = {
                    Icon(Icons.Filled.KeyboardArrowRight, null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
                },
            )
            shown.isEmpty() -> ListRow(
                title = stringResource(R.string.last_message_title),
                supporting = messages?.let { stringResource(R.string.last_message_empty) },
                icon = PrismIcons.Bell,
                badgeColor = Prism.colors.badgeBlue,
            )
            else -> shown.forEachIndexed { i, n ->
                if (i > 0) RowDivider()
                val time = DateUtils.getRelativeTimeSpanString(
                    n.postTimeMs, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS,
                ).toString()
                ListRow(
                    title = n.title.ifBlank { stringResource(R.string.last_message_title) },
                    supporting = listOf(n.text.take(MAX_TEXT_CHARS), time).filter { it.isNotBlank() }.joinToString("\n"),
                    icon = PrismIcons.Bell,
                    badgeColor = Prism.colors.badgeBlue,
                )
            }
        }
    }
}

private const val MAX_TEXT_CHARS = 160

/** Hub suggestions, each labelled as a guess with its confidence. */
@Composable
fun SuggestionCard(suggestions: List<SuggestionItem>) {
    PrismCard {
        if (suggestions.isEmpty()) {
            ListRow(
                title = stringResource(R.string.suggestion_empty_title),
                supporting = stringResource(R.string.suggestion_empty_body),
                icon = PrismIcons.Hub,
                badgeColor = Prism.colors.badgeGrey,
            )
        } else {
            suggestions.forEachIndexed { i, s ->
                if (i > 0) RowDivider()
                ListRow(
                    title = s.text,
                    supporting = s.confidence
                        ?.let { stringResource(R.string.suggestion_guess, (it.coerceIn(0.0, 1.0) * 100).roundToInt()) }
                        ?: stringResource(R.string.suggestion_guess_unknown),
                    icon = PrismIcons.Hub,
                    badgeColor = Prism.colors.badgePurple,
                )
            }
        }
    }
}
