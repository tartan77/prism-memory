package org.prism.sensor.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.prism.sensor.R

/**
 * PRISM design system, in a One UI–inspired style: light grey ground, big rounded
 * white cards, one bright blue accent, and colourful rounded-square icon badges.
 *
 * Text-bearing blues are a shade darker than the bright accent so they meet WCAG 4.5:1.
 */

// ---------------------------------------------------------------- font

/** Noto Sans variable font (SIL OFL 1.1, licence in assets/licenses), one instance per weight. */
@OptIn(androidx.compose.ui.text.ExperimentalTextApi::class)
private fun noto(weight: FontWeight) = Font(
    resId = R.font.noto_sans,
    weight = weight,
    variationSettings = FontVariation.Settings(FontVariation.weight(weight.weight)),
)

val NotoSans = FontFamily(
    noto(FontWeight.Normal),
    noto(FontWeight.Medium),
    noto(FontWeight.SemiBold),
    noto(FontWeight.Bold),
)

// ---------------------------------------------------------------- colour

/** Tokens Material's scheme does not model. */
@Immutable
data class PrismColors(
    /** Bright accent for switches, progress and illustrations (not for text). */
    val accentBright: Color,
    /** Tint behind illustrations and the privacy card. */
    val accentSoft: Color,
    /** Selected bottom-tab pill. */
    val navIndicator: Color,
    val divider: Color,
    val ok: Color,
    val warn: Color,
    // Icon-badge fills (white glyph on top).
    val badgeBlue: Color,
    val badgeOrange: Color,
    val badgeGreen: Color,
    val badgePurple: Color,
    val badgePink: Color,
    val badgeTeal: Color,
    val badgeIndigo: Color,
    val badgeYellow: Color,
    val badgeGrey: Color,
)

private val Badges = PrismColors(
    accentBright = Color(0xFF0381FE),
    accentSoft = Color(0xFFEAF3FF),
    navIndicator = Color(0xFFDCEBFF),
    divider = Color(0xFFEFEFF2),
    ok = Color(0xFF15803D),
    warn = Color(0xFFC2410C),
    badgeBlue = Color(0xFF3E91FF),
    badgeOrange = Color(0xFFFF8A3D),
    badgeGreen = Color(0xFF34B27B),
    badgePurple = Color(0xFF8E6CFF),
    badgePink = Color(0xFFEC5F8B),
    badgeTeal = Color(0xFF29B6C6),
    badgeIndigo = Color(0xFF5C6BC0),
    badgeYellow = Color(0xFFF5A524),
    badgeGrey = Color(0xFF8E8E93),
)

private val LightExtras = Badges

private val DarkExtras = Badges.copy(
    accentBright = Color(0xFF3E91FF),
    accentSoft = Color(0xFF14243A),
    navIndicator = Color(0xFF1E3A5F),
    divider = Color(0xFF2A2A2D),
    ok = Color(0xFF5BD08F),
    warn = Color(0xFFFF9F5A),
)

private val LightColors = lightColorScheme(
    primary = Color(0xFF0072DE),
    onPrimary = Color.White,
    primaryContainer = Color(0xFFDCEBFF),
    onPrimaryContainer = Color(0xFF00305F),
    secondary = Color(0xFF0066CC),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFDCEBFF),
    onSecondaryContainer = Color(0xFF00305F),
    background = Color(0xFFF4F4F6),
    onBackground = Color(0xFF111111),
    surface = Color(0xFFF4F4F6),
    onSurface = Color(0xFF111111),
    surfaceVariant = Color(0xFFE9E9EC),
    onSurfaceVariant = Color(0xFF6E6E73),
    surfaceContainerLowest = Color.White,
    surfaceContainerLow = Color(0xFFF4F4F6),
    surfaceContainer = Color.White,
    surfaceContainerHigh = Color.White,
    surfaceContainerHighest = Color(0xFFF4F4F6),
    outline = Color(0xFFD1D1D6),
    outlineVariant = Color(0xFFEFEFF2),
    error = Color(0xFFD32F2F),
    onError = Color.White,
)

private val DarkColors = darkColorScheme(
    primary = Color(0xFF3E91FF),
    onPrimary = Color.White,
    primaryContainer = Color(0xFF1E3A5F),
    onPrimaryContainer = Color(0xFFDCEBFF),
    secondary = Color(0xFF6AA9FF),
    onSecondary = Color(0xFF00203F),
    secondaryContainer = Color(0xFF1E3A5F),
    onSecondaryContainer = Color(0xFFDCEBFF),
    background = Color(0xFF000000),
    onBackground = Color(0xFFF2F2F2),
    surface = Color(0xFF000000),
    onSurface = Color(0xFFF2F2F2),
    surfaceVariant = Color(0xFF2A2A2D),
    onSurfaceVariant = Color(0xFFA1A1A6),
    surfaceContainerLowest = Color(0xFF171717),
    surfaceContainerLow = Color(0xFF000000),
    surfaceContainer = Color(0xFF171717),
    surfaceContainerHigh = Color(0xFF232325),
    surfaceContainerHighest = Color(0xFF2A2A2D),
    outline = Color(0xFF48484A),
    outlineVariant = Color(0xFF2A2A2D),
    error = Color(0xFFFF6B6B),
    onError = Color.Black,
)

val LocalPrismColors = staticCompositionLocalOf { LightExtras }

// ---------------------------------------------------------------- type & shape

private val PrismTypography = Typography(
    displaySmall = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.Medium, fontSize = 32.sp, lineHeight = 40.sp),
    headlineMedium = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.Medium, fontSize = 28.sp, lineHeight = 34.sp),
    headlineSmall = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.SemiBold, fontSize = 22.sp, lineHeight = 28.sp),
    titleLarge = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.SemiBold, fontSize = 18.sp, lineHeight = 24.sp),
    titleMedium = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.Medium, fontSize = 16.sp, lineHeight = 22.sp),
    titleSmall = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.SemiBold, fontSize = 13.sp, lineHeight = 18.sp),
    bodyLarge = TextStyle(fontFamily = NotoSans, fontSize = 16.sp, lineHeight = 22.sp),
    bodyMedium = TextStyle(fontFamily = NotoSans, fontSize = 15.sp, lineHeight = 21.sp),
    bodySmall = TextStyle(fontFamily = NotoSans, fontSize = 13.sp, lineHeight = 18.sp),
    labelLarge = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.SemiBold, fontSize = 15.sp, lineHeight = 20.sp),
    labelMedium = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.Medium, fontSize = 12.sp, lineHeight = 16.sp),
    labelSmall = TextStyle(fontFamily = NotoSans, fontWeight = FontWeight.Medium, fontSize = 11.sp, lineHeight = 14.sp),
)

private val PrismShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(14.dp),
    medium = RoundedCornerShape(20.dp),
    large = RoundedCornerShape(26.dp),
    extraLarge = RoundedCornerShape(28.dp),
)

@Composable
fun PrismTheme(darkTheme: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalPrismColors provides if (darkTheme) DarkExtras else LightExtras) {
        MaterialTheme(
            colorScheme = if (darkTheme) DarkColors else LightColors,
            typography = PrismTypography,
            shapes = PrismShapes,
            content = content,
        )
    }
}

object Prism {
    val colors: PrismColors
        @Composable get() = LocalPrismColors.current
}
