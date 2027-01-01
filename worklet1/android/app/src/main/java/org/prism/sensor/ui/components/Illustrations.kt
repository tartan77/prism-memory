package org.prism.sensor.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.material3.MaterialTheme
import org.prism.sensor.ui.theme.Prism

/** Phone joined to the study hub by a dotted link; the link shows a check once [connected]. */
@Composable
fun SyncIllustration(connected: Boolean, modifier: Modifier = Modifier) {
    val c = Prism.colors
    val card = MaterialTheme.colorScheme.surfaceContainer
    Canvas(
        modifier
            .fillMaxWidth()
            .height(132.dp)
            .clip(androidx.compose.foundation.shape.RoundedCornerShape(26.dp)),
    ) {
        drawRect(c.accentSoft)
        val cy = size.height / 2
        val phone = Offset(size.width / 2 - 92.dp.toPx(), cy)
        val hub = Offset(size.width / 2 + 88.dp.toPx(), cy - 4.dp.toPx())
        drawPhone(phone, c.accentBright, card, dotColor = c.badgeYellow)
        // Hub: a small server box on a stand.
        val bw = 68.dp.toPx(); val bh = 44.dp.toPx()
        val tl = Offset(hub.x - bw / 2, hub.y - bh / 2 - 6.dp.toPx())
        drawRoundRect(card, tl, Size(bw, bh), CornerRadius(8.dp.toPx()))
        drawRoundRect(c.accentBright, tl, Size(bw, bh), CornerRadius(8.dp.toPx()), style = Stroke(3.dp.toPx()))
        drawRoundRect(c.accentSoft, tl + Offset(10.dp.toPx(), 10.dp.toPx()), Size(48.dp.toPx(), 6.dp.toPx()), CornerRadius(3.dp.toPx()))
        drawRoundRect(c.badgeGreen, tl + Offset(10.dp.toPx(), 22.dp.toPx()), Size(30.dp.toPx(), 6.dp.toPx()), CornerRadius(3.dp.toPx()))
        val baseY = tl.y + bh
        drawLine(c.accentBright, Offset(hub.x - 8.dp.toPx(), baseY), Offset(hub.x - 8.dp.toPx(), baseY + 8.dp.toPx()), 3.dp.toPx(), StrokeCap.Round)
        drawLine(c.accentBright, Offset(hub.x + 8.dp.toPx(), baseY), Offset(hub.x + 8.dp.toPx(), baseY + 8.dp.toPx()), 3.dp.toPx(), StrokeCap.Round)
        drawLine(c.accentBright, Offset(hub.x - 16.dp.toPx(), baseY + 12.dp.toPx()), Offset(hub.x + 16.dp.toPx(), baseY + 12.dp.toPx()), 3.dp.toPx(), StrokeCap.Round)
        // Link.
        val start = Offset(phone.x + 34.dp.toPx(), cy)
        val end = Offset(hub.x - bw / 2 - 8.dp.toPx(), cy)
        drawLine(
            c.badgeBlue,
            start,
            end,
            3.dp.toPx(),
            StrokeCap.Round,
            pathEffect = PathEffect.dashPathEffect(floatArrayOf(2.dp.toPx(), 10.dp.toPx())),
        )
        val mid = Offset((start.x + end.x) / 2, cy)
        if (connected) {
            drawCircle(c.badgeGreen, 11.dp.toPx(), mid)
            drawCheck(mid, 5.dp.toPx(), Color.White)
        } else {
            drawCircle(c.accentBright, 7.dp.toPx(), mid)
        }
    }
}

private fun DrawScope.drawPhone(center: Offset, stroke: Color, fill: Color, dotColor: Color? = null) {
    val w = 56.dp.toPx(); val h = 92.dp.toPx()
    val tl = Offset(center.x - w / 2, center.y - h / 2)
    drawRoundRect(fill, tl, Size(w, h), CornerRadius(14.dp.toPx()))
    drawRoundRect(stroke, tl, Size(w, h), CornerRadius(14.dp.toPx()), style = Stroke(3.dp.toPx()))
    drawRoundRect(stroke.copy(alpha = 0.3f), Offset(center.x - 8.dp.toPx(), tl.y + 7.dp.toPx()), Size(16.dp.toPx(), 4.dp.toPx()), CornerRadius(2.dp.toPx()))
    if (dotColor != null) drawCircle(dotColor, 9.dp.toPx(), center)
}

private fun DrawScope.drawCheck(center: Offset, r: Float, color: Color) {
    val path = Path().apply {
        moveTo(center.x - r, center.y)
        lineTo(center.x - r * 0.25f, center.y + r * 0.75f)
        lineTo(center.x + r, center.y - r * 0.7f)
    }
    drawPath(path, color, style = Stroke(r * 0.5f, cap = StrokeCap.Round, join = StrokeJoin.Round))
}
