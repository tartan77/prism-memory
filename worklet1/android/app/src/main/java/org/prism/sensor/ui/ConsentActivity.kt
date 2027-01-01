package org.prism.sensor.ui

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import org.prism.sensor.MainActivity
import org.prism.sensor.R
import org.prism.sensor.SensorAppContainer
import org.prism.sensor.collectors.NotificationCollectorService
import org.prism.sensor.consent.Destination
import org.prism.sensor.consent.DisclosureCatalog
import org.prism.sensor.ui.components.BigHeader
import org.prism.sensor.ui.components.LinkButton
import org.prism.sensor.ui.components.ListRow
import org.prism.sensor.ui.components.PillButton
import org.prism.sensor.ui.components.PrismCard
import org.prism.sensor.ui.components.RowDivider
import org.prism.sensor.ui.components.SectionHeader
import org.prism.sensor.ui.theme.PrismTheme

/** First-launch terms screen. Nothing is collected until the participant accepts. */
class ConsentActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val consent = SensorAppContainer.get(applicationContext).consentStore

        val updated = consent.acceptedOlderVersion

        setContent {
            PrismTheme {
                ConsentScreen(
                    updated = updated,
                    onAccept = {
                        consent.accepted = true
                        // Normally already bound; this covers a listener the system had dropped.
                        NotificationCollectorService.reattach(this)
                        NotificationCollectorService.restoreCalls()
                        startActivity(Intent(this, MainActivity::class.java))
                        finish()
                    },
                    onDecline = ::finishAffinity,
                )
            }
        }
    }
}

@Composable
private fun ConsentScreen(updated: Boolean, onAccept: () -> Unit, onDecline: () -> Unit) {
    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            Surface(color = MaterialTheme.colorScheme.background) {
                Column(
                    Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 16.dp, vertical = 8.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    PillButton(
                        text = stringResource(R.string.consent_accept),
                        onClick = onAccept,
                        modifier = Modifier.fillMaxWidth().height(52.dp),
                    )
                    LinkButton(stringResource(R.string.consent_decline), onClick = onDecline)
                }
            }
        },
    ) { padding ->
        Column(
            Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 14.dp),
        ) {
            BigHeader(
                stringResource(if (updated) R.string.consent_heading_updated else R.string.consent_heading),
                stringResource(if (updated) R.string.consent_subheading_updated else R.string.consent_subheading),
                height = 170.dp,
            )
            DisclosureSections()
            Spacer(Modifier.height(24.dp))
        }
    }
}

/** Renders [DisclosureCatalog]; shared by the consent screen and the Settings privacy page. */
@Composable
internal fun DisclosureSections() {
    Column {
        Destination.entries.forEach { destination ->
            SectionHeader(
                stringResource(
                    when (destination) {
                        Destination.ON_DEVICE_ONLY -> R.string.consent_section_on_device
                        Destination.DERIVED_TO_HUB -> R.string.consent_section_hub
                    },
                ),
            )
            PrismCard {
                DisclosureCatalog.entries.filter { it.destination == destination }.forEachIndexed { i, entry ->
                    if (i > 0) RowDivider()
                    ListRow(
                        title = humanize(entry.signalName),
                        supporting = entry.whatCollected + "\n" +
                            stringResource(R.string.consent_kept, entry.retention),
                    )
                }
            }
        }
    }
}
