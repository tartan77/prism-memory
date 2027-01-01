package org.prism.sensor.ui

import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.annotation.StringRes
import androidx.compose.ui.res.stringResource
import org.prism.sensor.R
import org.prism.sensor.SensorAppContainer
import org.prism.sensor.model.SelfReportInput
import org.prism.sensor.ui.components.BigHeader
import org.prism.sensor.ui.components.PillButton
import org.prism.sensor.ui.components.PrismCard
import org.prism.sensor.ui.components.PrismIcons
import org.prism.sensor.ui.theme.PrismTheme

class SelfReportActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val container = SensorAppContainer.get(applicationContext)

        setContent {
            PrismTheme {
                CheckInScreen(
                    onClose = ::finish,
                    onSubmit = { input ->
                        val saved = container.submitSelfReport(input) != null
                        val message = if (saved) R.string.msg_checkin_saved else R.string.msg_collection_off
                        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
                        finish()
                    },
                )
            }
        }
    }
}

@Composable
private fun CheckInScreen(onClose: () -> Unit, onSubmit: (SelfReportInput) -> Unit) {
    val activities = remember { SelfReportInput.ALLOWED_ACTIVITY_TAGS.toList() }
    val socialContexts = remember { SelfReportInput.ALLOWED_SOCIAL_CONTEXTS.toList() }

    // Start every scale at its midpoint so no answer is pre-biased.
    val mid = (SelfReportInput.SCALE_RANGE.first + SelfReportInput.SCALE_RANGE.last) / 2
    var mood by rememberSaveable { mutableIntStateOf(mid) }
    var energy by rememberSaveable { mutableIntStateOf(mid) }
    var stress by rememberSaveable { mutableIntStateOf(mid) }
    var activity by rememberSaveable { mutableStateOf<String?>(null) }
    var social by rememberSaveable { mutableStateOf<String?>(null) }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,

        bottomBar = {
            Surface(color = MaterialTheme.colorScheme.background) {
                PillButton(
                    text = stringResource(if (activity == null || social == null) R.string.checkin_incomplete else R.string.checkin_save),
                    onClick = {
                        onSubmit(
                            SelfReportInput(
                                mood1To5 = mood,
                                energy1To5 = energy,
                                stress1To5 = stress,
                                activityTag = activity!!,
                                socialContext = social!!,
                            )
                        )
                    },
                    enabled = activity != null && social != null,
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .padding(16.dp)
                        .height(52.dp),
                )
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
                stringResource(R.string.checkin_heading),
                stringResource(R.string.checkin_subheading),
                height = 170.dp,
                leading = {
                    IconButton(onClick = onClose) { Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.cd_close)) }
                },
            )

            PrismCard(contentPadding = PaddingValues(20.dp)) {
                ScaleQuestion(R.string.checkin_mood, mood, R.string.checkin_mood_low, R.string.checkin_mood_high) { mood = it }
                Spacer(Modifier.height(20.dp))
                ScaleQuestion(R.string.checkin_energy, energy, R.string.checkin_energy_low, R.string.checkin_energy_high) { energy = it }
                Spacer(Modifier.height(20.dp))
                ScaleQuestion(R.string.checkin_stress, stress, R.string.checkin_stress_low, R.string.checkin_stress_high) { stress = it }
            }

            Spacer(Modifier.height(12.dp))
            PrismCard(contentPadding = PaddingValues(20.dp)) {
                QuestionTitle(stringResource(R.string.checkin_activity_question))
                ChipGroup(activities, activity, isSocial = false) { activity = it }
                Spacer(Modifier.height(16.dp))
                QuestionTitle(stringResource(R.string.checkin_social_question))
                ChipGroup(socialContexts, social, isSocial = true) { social = it }
            }

            Spacer(Modifier.height(16.dp))
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 4.dp)) {
                Icon(PrismIcons.Shield, null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.padding(start = 8.dp))
                Text(
                    stringResource(R.string.checkin_privacy_note),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun QuestionTitle(text: String) {
    Text(text, style = MaterialTheme.typography.titleMedium)
    Spacer(Modifier.height(10.dp))
}

/** Five-segment rating control with endpoint anchors. */
@Composable
private fun ScaleQuestion(
    @StringRes titleRes: Int,
    value: Int,
    @StringRes lowRes: Int,
    @StringRes highRes: Int,
    onChange: (Int) -> Unit,
) {
    val title = stringResource(titleRes)
    val range = SelfReportInput.SCALE_RANGE
    val max = range.last
    Text(title, style = MaterialTheme.typography.titleMedium)
    Spacer(Modifier.height(10.dp))
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        range.forEach { n ->
            val selected = n == value
            val scaleCd = stringResource(R.string.checkin_scale_cd, title, n, max)
            Box(
                Modifier
                    .size(52.dp)
                    .clip(CircleShape)
                    .background(if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceContainerHighest)
                    .clickable(role = Role.RadioButton) { onChange(n) }
                    .semantics {
                        this.selected = selected
                        contentDescription = scaleCd
                    },
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    "$n",
                    style = MaterialTheme.typography.titleLarge,
                    color = if (selected) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface,
                )
            }
        }
    }
    Spacer(Modifier.height(6.dp))
    Row {
        Text(stringResource(lowRes), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
        Text(stringResource(highRes), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun ChipGroup(options: List<String>, selected: String?, isSocial: Boolean, onSelect: (String) -> Unit) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        options.forEach { opt ->
            FilterChip(
                selected = opt == selected,
                onClick = { onSelect(opt) },
                label = { Text(choiceLabel(opt, isSocial)) },
                shape = CircleShape,
                border = null,
                modifier = Modifier.height(36.dp),
                colors = FilterChipDefaults.filterChipColors(
                    containerColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                    labelColor = MaterialTheme.colorScheme.onSurface,
                    selectedContainerColor = MaterialTheme.colorScheme.primary,
                    selectedLabelColor = MaterialTheme.colorScheme.onPrimary,
                ),
            )
        }
    }
}

/** Participant-facing label for a check-in choice id; unknown ids fall back to title case. */
@Composable
private fun choiceLabel(id: String, isSocial: Boolean): String = when (id) {
    "focused_work" -> stringResource(R.string.act_focused_work)
    "meeting" -> stringResource(R.string.act_meeting)
    "commuting" -> stringResource(R.string.act_commuting)
    "resting" -> stringResource(R.string.act_resting)
    "exercising" -> stringResource(R.string.act_exercising)
    "socializing" -> stringResource(R.string.act_socializing)
    "chores" -> stringResource(R.string.act_chores)
    "alone" -> stringResource(R.string.soc_alone)
    "with_colleagues" -> stringResource(R.string.soc_with_colleagues)
    "with_family_friends" -> stringResource(R.string.soc_with_family_friends)
    "in_public" -> stringResource(R.string.soc_in_public)
    // "other" appears in both lists with different wording.
    "other" -> stringResource(if (isSocial) R.string.soc_other else R.string.act_other)
    else -> humanize(id)
}
