package org.prism.sensor.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import org.prism.sensor.R
import org.prism.sensor.ui.components.IconBadge
import org.prism.sensor.ui.components.ListRow
import org.prism.sensor.ui.components.PrismCard
import org.prism.sensor.ui.components.PrismIcons
import org.prism.sensor.ui.components.RowDivider
import org.prism.sensor.ui.components.BigHeader
import org.prism.sensor.ui.components.PillButton
import org.prism.sensor.ui.theme.Prism
import org.prism.sensor.ui.theme.PrismTheme

class HealthConnectRationaleActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            PrismTheme {
                Surface(color = MaterialTheme.colorScheme.background, modifier = Modifier.fillMaxSize()) {
                    Column(
                        Modifier
                            .safeDrawingPadding()
                            .verticalScroll(rememberScrollState())
                            .padding(horizontal = 14.dp, vertical = 20.dp),
                    ) {
                        Spacer(Modifier.height(24.dp))
                        IconBadge(Icons.Filled.Favorite, Prism.colors.badgePink, Modifier.align(Alignment.CenterHorizontally), size = 56.dp)
                        BigHeader(stringResource(R.string.hc_rationale_title), stringResource(R.string.health_connect_rationale), height = 170.dp)
                        PrismCard {
                            ListRow(stringResource(R.string.hc_read_only_title), supporting = stringResource(R.string.hc_read_only_body), icon = PrismIcons.Download, badgeColor = Prism.colors.badgeBlue)
                            RowDivider()
                            ListRow(stringResource(R.string.hc_research_title), supporting = stringResource(R.string.hc_research_body), icon = PrismIcons.Signals, badgeColor = Prism.colors.badgePurple)
                            RowDivider()
                            ListRow(stringResource(R.string.hc_encrypted_title), supporting = stringResource(R.string.hc_encrypted_body), icon = PrismIcons.Shield, badgeColor = Prism.colors.badgeGreen)
                            RowDivider()
                            ListRow(stringResource(R.string.hc_revoke_title), supporting = stringResource(R.string.hc_revoke_body), icon = PrismIcons.Key, badgeColor = Prism.colors.badgeOrange)
                        }
                        Spacer(Modifier.height(24.dp))
                        PillButton(stringResource(R.string.action_got_it), onClick = ::finish, modifier = Modifier.fillMaxWidth().height(52.dp))
                    }
                }
            }
        }
    }
}
