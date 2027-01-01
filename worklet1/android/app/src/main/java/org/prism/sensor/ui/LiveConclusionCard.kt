package org.prism.sensor.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import org.prism.sensor.LatestSnapshot
import org.prism.sensor.R
import org.prism.sensor.network.FactorState
import org.prism.sensor.network.LatestConclusion
import org.prism.sensor.ui.components.PrismCard
import org.prism.sensor.ui.components.RowDivider
import org.prism.sensor.ui.components.SectionHeader
import org.prism.sensor.ui.theme.Prism
import org.prism.sensor.ui.theme.PrismTheme
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter

enum class LiveCardFooter { WAITING, AI_REASONED, RULES_ONLY, CATCHING_UP }

/** Pure formatting for the live card and the notification, kept out of Compose for unit tests. */
object LiveConclusionFormat {
    private const val MAX_DOTS = 4
    private const val NOTIFICATION_MAX = 80
    private val TIME = DateTimeFormatter.ofPattern("HH:mm:ss")

    fun footer(conclusion: LatestConclusion?): LiveCardFooter = when (conclusion?.reasoningStatus) {
        null -> LiveCardFooter.WAITING
        "completed" -> LiveCardFooter.AI_REASONED
        "skipped_backlog" -> LiveCardFooter.CATCHING_UP
        else -> LiveCardFooter.RULES_ONLY
    }

    fun confidenceDots(confidence: Double?): Int =
        if (confidence == null || confidence.isNaN()) 0 else Math.round(confidence * MAX_DOTS).toInt().coerceIn(0, MAX_DOTS)

    fun windowRange(conclusion: LatestConclusion, zone: ZoneId = ZoneId.systemDefault()): String = try {
        val start = Instant.parse(conclusion.windowStart).atZone(zone)
        val end = Instant.parse(conclusion.windowEnd).atZone(zone)
        "${TIME.format(start)}–${TIME.format(end)}"
    } catch (_: Exception) {
        ""
    }

    fun notificationSummary(conclusion: LatestConclusion?): String? {
        val text = conclusion?.summary?.trim().orEmpty()
        if (text.isEmpty()) return null
        return if (text.length <= NOTIFICATION_MAX) text else text.take(NOTIFICATION_MAX - 1) + "…"
    }
}

@Composable
fun LiveConclusionCard(snapshot: LatestSnapshot?) {
    val conclusion = snapshot?.conclusion
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(snapshot?.receivedAtMs) {
        while (true) {
            now = System.currentTimeMillis()
            delay(1_000)
        }
    }
    SectionHeader(stringResource(R.string.live_title)) {
        if (conclusion != null) {
            Text(
                LiveConclusionFormat.windowRange(conclusion),
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
    PrismCard(contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 20.dp, vertical = 16.dp)) {
        if (conclusion == null) {
            Text(
                stringResource(R.string.live_waiting),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            return@PrismCard
        }
        Text(
            conclusion.summary.ifBlank { stringResource(R.string.live_no_summary) },
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onSurface,
        )
        if (conclusion.factors.isNotEmpty()) {
            Spacer(Modifier.height(12.dp))
            conclusion.factors.forEach { (name, factor) -> FactorRow(name, factor) }
        }
        Spacer(Modifier.height(8.dp))
        RowDivider()
        Spacer(Modifier.height(8.dp))
        val ageSeconds = ((now - (snapshot?.receivedAtMs ?: now)) / 1000).coerceAtLeast(0)
        Text(
            when (LiveConclusionFormat.footer(conclusion)) {
                LiveCardFooter.AI_REASONED -> stringResource(R.string.live_footer_ai, ageSeconds)
                LiveCardFooter.RULES_ONLY -> stringResource(R.string.live_footer_rules)
                LiveCardFooter.CATCHING_UP -> stringResource(R.string.live_footer_catching_up)
                LiveCardFooter.WAITING -> stringResource(R.string.live_waiting)
            },
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun FactorRow(name: String, factor: FactorState) {
    val available = factor.status != "unavailable" && factor.state.isNotBlank() && factor.state != "unknown"
    Row(
        Modifier.fillMaxWidth().padding(vertical = 3.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            name.replace('_', ' '),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.width(110.dp),
        )
        Text(
            if (available) factor.state.replace('_', ' ') else "—",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.weight(1f),
        )
        if (available) {
            val filled = LiveConclusionFormat.confidenceDots(factor.confidence)
            Row(horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                repeat(4) { i ->
                    Box(
                        Modifier.size(7.dp).clip(CircleShape).background(
                            if (i < filled) MaterialTheme.colorScheme.primary else Prism.colors.divider,
                        ),
                    )
                }
            }
        }
    }
}

private fun previewConclusion(status: String) = LatestConclusion(
    windowStart = "2026-12-15T04:30:00Z",
    windowEnd = "2026-12-15T04:30:30Z",
    reasoningStatus = status,
    summary = "Walking outdoors, phone in pocket",
    inferences = emptyList(),
    factors = linkedMapOf(
        "movement" to FactorState("walking", "observed", 0.7),
        "communication" to FactorState("unknown", "unavailable", null),
    ),
    processedAt = "2026-12-15T04:31:05Z",
    pendingWindows = 0,
)

@Preview(showBackground = true)
@Composable
private fun LiveCardAiPreview() = PrismTheme {
    androidx.compose.foundation.layout.Column {
        LiveConclusionCard(LatestSnapshot(previewConclusion("completed"), System.currentTimeMillis() - 20_000))
    }
}

@Preview(showBackground = true)
@Composable
private fun LiveCardRulesPreview() = PrismTheme {
    androidx.compose.foundation.layout.Column { LiveConclusionCard(LatestSnapshot(previewConclusion("not_completed"), 0L)) }
}

@Preview(showBackground = true)
@Composable
private fun LiveCardBacklogPreview() = PrismTheme {
    androidx.compose.foundation.layout.Column { LiveConclusionCard(LatestSnapshot(previewConclusion("skipped_backlog"), 0L)) }
}

@Preview(showBackground = true)
@Composable
private fun LiveCardWaitingPreview() = PrismTheme {
    androidx.compose.foundation.layout.Column { LiveConclusionCard(LatestSnapshot(null, 0L)) }
}
