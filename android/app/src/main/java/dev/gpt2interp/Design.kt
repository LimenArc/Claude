@file:OptIn(androidx.compose.ui.text.ExperimentalTextApi::class)

package dev.gpt2interp

import android.view.HapticFeedbackConstants
import android.view.View
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// ================================================================ type
/** Inter (variable: weight 100-900, optical size 14-32) and JetBrains Mono (variable weight), bundled in res/font. */
object Type {
    private fun inter(w: Int, opsz: Float) = Font(R.font.inter_var, FontWeight(w),
        variationSettings = FontVariation.Settings(FontVariation.weight(w), FontVariation.Setting("opsz", opsz)))
    private fun mono(w: Int) = Font(R.font.mono_var, FontWeight(w), variationSettings = FontVariation.Settings(FontVariation.weight(w)))
    /** Text sizes: optical size 14 (open, sturdy). */
    val Sans = FontFamily(inter(400, 14f), inter(500, 14f), inter(600, 14f), inter(700, 14f))
    /** Headlines: optical size 32 (tighter, sharper) at real variable weights. */
    val Display = FontFamily(inter(500, 32f), inter(600, 32f), inter(700, 32f), inter(800, 32f))
    val Mono = FontFamily(mono(400), mono(500), mono(600), mono(700))

    val hero = TextStyle(fontFamily = Display, fontWeight = FontWeight(700), fontSize = 44.sp, lineHeight = 46.sp, letterSpacing = (-1.8).sp, color = Fold.Ink)
    val title1 = TextStyle(fontFamily = Display, fontWeight = FontWeight(700), fontSize = 30.sp, lineHeight = 34.sp, letterSpacing = (-1.0).sp, color = Fold.Ink)
    val title2 = TextStyle(fontFamily = Display, fontWeight = FontWeight(600), fontSize = 21.sp, lineHeight = 26.sp, letterSpacing = (-0.5).sp, color = Fold.Ink)
    val title3 = TextStyle(fontFamily = Sans, fontWeight = FontWeight(600), fontSize = 17.sp, lineHeight = 22.sp, letterSpacing = (-0.2).sp, color = Fold.Ink)
    val body = TextStyle(fontFamily = Sans, fontWeight = FontWeight(400), fontSize = 16.sp, lineHeight = 24.sp, letterSpacing = (-0.1).sp, color = Fold.Ink)
    val callout = TextStyle(fontFamily = Sans, fontWeight = FontWeight(400), fontSize = 14.sp, lineHeight = 20.sp, color = Fold.Ink2)
    val caption = TextStyle(fontFamily = Sans, fontWeight = FontWeight(500), fontSize = 12.sp, lineHeight = 16.sp, color = Fold.Ink3)
    /** Small all-caps labels over sections and stats. */
    val over = TextStyle(fontFamily = Mono, fontWeight = FontWeight(500), fontSize = 10.5.sp, letterSpacing = 1.6.sp, color = Fold.Ink3)
    val num = TextStyle(fontFamily = Mono, fontWeight = FontWeight(600), fontSize = 20.sp, letterSpacing = (-0.4).sp, color = Fold.Ink)
    val code = TextStyle(fontFamily = Mono, fontWeight = FontWeight(400), fontSize = 12.sp, lineHeight = 17.sp, color = Fold.Ink2)
}

// ================================================================ spacing (4-point scale)
object Sp {
    val x1 = 4.dp; val x2 = 8.dp; val x3 = 12.dp; val x4 = 16.dp; val x5 = 20.dp; val x6 = 24.dp
    val x8 = 32.dp; val x10 = 40.dp; val x12 = 48.dp; val x16 = 64.dp
}

/** Colours of the web: full attention violet, linear attention (Gated DeltaNet) cyan, attribution gold. */
object WebInk {
    val Attn = Color(0xFFA78BFF)
    val Linear = Color(0xFF3EE0F0)
    val Gold = Color(0xFFFFC46B)
    val Neg = Color(0xFFFF6FAE)
    val Spine = Color(0xFFDDE6FF)
    fun kind(k: Int) = if (k == 0) Attn else Linear
}

// ================================================================ surfaces
/**
 * A raised glass panel: a faint top-lit fill, a hairline that is brighter on top (light from above), and optional
 * coloured edge light. Depth comes from the fill gradient and a soft dark halo drawn behind.
 */
fun Modifier.panel(shape: Shape = RoundedCornerShape(24.dp), lit: Color? = null, depth: Boolean = true): Modifier =
    (if (depth) drawBehind {
        drawRoundRect(Brush.radialGradient(listOf(Color.Black.copy(alpha = .45f), Color.Transparent),
            center = Offset(size.width / 2, size.height * .62f), radius = maxOf(size.width, size.height) * .75f),
            topLeft = Offset(-24f, -10f), size = Size(size.width + 48f, size.height + 44f), cornerRadius = CornerRadius(60f))
    } else Modifier)
        .clip(shape)
        .background(Brush.verticalGradient(listOf(Color(0xFF151B2E).copy(alpha = .86f), Color(0xFF0B0F1C).copy(alpha = .86f))), shape)
        .border(1.dp, Brush.verticalGradient(
            if (lit != null) listOf(lit.copy(alpha = .75f), lit.copy(alpha = .18f), Color.White.copy(alpha = .04f))
            else listOf(Color.White.copy(alpha = .16f), Color.White.copy(alpha = .05f), Color.White.copy(alpha = .03f))), shape)

/** A thin raised chip surface. */
fun Modifier.chip(selected: Boolean = false, accent: Color = Fold.Cyan): Modifier {
    val shape = RoundedCornerShape(50)
    return clip(shape)
        .background(if (selected) accent.copy(alpha = .16f) else Color.White.copy(alpha = .05f), shape)
        .border(1.dp, if (selected) accent.copy(alpha = .55f) else Color.White.copy(alpha = .09f), shape)
}

// ================================================================ haptics
class Haptics(private val view: View) {
    /** A light tick: selection, a word tapped, a layer picked. */
    fun tick() { view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK) }
    /** A firmer confirm: send, download started. */
    fun confirm() { view.performHapticFeedback(if (android.os.Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.CONFIRM else HapticFeedbackConstants.VIRTUAL_KEY) }
}

@Composable
fun rememberHaptics(): Haptics { val v = LocalView.current; return remember(v) { Haptics(v) } }

// ================================================================ buttons
/** Main action: a gradient pill that sinks slightly when pressed. */
@Composable
fun PrimaryButton(label: String, modifier: Modifier = Modifier, enabled: Boolean = true, small: Boolean = false, onClick: () -> Unit) {
    val src = remember { MutableInteractionSource() }
    val pressed by src.collectIsPressedAsState()
    val sc by animateFloatAsState(if (pressed) .96f else 1f, spring(Spring.DampingRatioMediumBouncy, Spring.StiffnessMedium), label = "press")
    val h = rememberHaptics()
    val shape = RoundedCornerShape(50)
    Box(modifier.graphicsLayer { scaleX = sc; scaleY = sc; alpha = if (enabled) 1f else .4f }
        .drawBehind {
            drawRoundRect(Brush.horizontalGradient(listOf(Fold.Cyan.copy(alpha = .35f), Fold.Violet.copy(alpha = .35f))),
                topLeft = Offset(8f, 14f), size = Size(size.width - 16f, size.height), cornerRadius = CornerRadius(size.height))
        }
        .clip(shape).background(Brush.horizontalGradient(listOf(Color(0xFF52E6F2), Color(0xFF9B87FF), Color(0xFFFFA86B))), shape)
        .border(1.dp, Brush.verticalGradient(listOf(Color.White.copy(alpha = .55f), Color.White.copy(alpha = .0f))), shape)
        .clickable(src, null, enabled) { h.confirm(); onClick() }
        .padding(horizontal = if (small) 18.dp else 26.dp, vertical = if (small) 10.dp else 15.dp),
        contentAlignment = Alignment.Center) {
        Text(label, style = Type.title3.copy(color = Color(0xFF071018), fontSize = if (small) 14.sp else 16.sp, fontWeight = FontWeight(650)), maxLines = 1)
    }
}

/** Secondary action: glass pill with an optional leading glyph. */
@Composable
fun QuietButton(label: String, modifier: Modifier = Modifier, glyph: Glyph? = null, accent: Color = Fold.Ink, selected: Boolean = false,
                enabled: Boolean = true, onClick: () -> Unit) {
    val src = remember { MutableInteractionSource() }
    val pressed by src.collectIsPressedAsState()
    val sc by animateFloatAsState(if (pressed) .95f else 1f, spring(Spring.DampingRatioMediumBouncy, Spring.StiffnessMedium), label = "press")
    val h = rememberHaptics()
    Row(modifier.graphicsLayer { scaleX = sc; scaleY = sc; alpha = if (enabled) 1f else .4f }.chip(selected, if (accent == Fold.Ink) Fold.Cyan else accent)
        .clickable(src, null, enabled) { h.tick(); onClick() }.padding(horizontal = 14.dp, vertical = 9.dp),
        verticalAlignment = Alignment.CenterVertically) {
        if (glyph != null) { GlyphIcon(glyph, if (selected) accent.takeIf { it != Fold.Ink } ?: Fold.Cyan else Fold.Ink2, 16.dp); Spacer(Modifier.width(7.dp)) }
        Text(label, style = Type.callout.copy(color = if (selected) Fold.Ink else Fold.Ink2, fontWeight = FontWeight(550)), maxLines = 1)
    }
}

/** A round icon button (composer, toolbars). */
@Composable
fun RoundGlyph(glyph: Glyph, label: String, modifier: Modifier = Modifier, lit: Boolean = false, enabled: Boolean = true, size: Dp = 44.dp, onClick: () -> Unit) {
    val src = remember { MutableInteractionSource() }
    val pressed by src.collectIsPressedAsState()
    val sc by animateFloatAsState(if (pressed) .9f else 1f, spring(Spring.DampingRatioMediumBouncy, Spring.StiffnessMedium), label = "press")
    val h = rememberHaptics()
    Box(modifier.size(size).graphicsLayer { scaleX = sc; scaleY = sc; alpha = if (enabled) 1f else .35f }.clip(RoundedCornerShape(50))
        .background(if (lit) Brush.linearGradient(listOf(Color(0xFF52E6F2), Color(0xFF9B87FF))) else Brush.linearGradient(listOf(Color.White.copy(alpha = .08f), Color.White.copy(alpha = .04f))))
        .border(1.dp, if (lit) Color.White.copy(alpha = .35f) else Color.White.copy(alpha = .1f), RoundedCornerShape(50))
        .clickable(src, null, enabled, onClickLabel = label) { h.tick(); onClick() },
        contentAlignment = Alignment.Center) {
        GlyphIcon(glyph, if (lit) Color(0xFF071018) else Fold.Ink, size * .44f)
    }
}

// ================================================================ glyphs (drawn, no icon font, no emoji)
enum class Glyph { Send, Stop, Mic, Speaker, SpeakerOff, Plus, Back, Close, Check, Chevron, Clock, Sliders, Eye, Layers, Spark, Link, Download, Folder, Gear, Phone, Share, Cube, Flask, Agent, Expand }

@Composable
fun GlyphIcon(g: Glyph, color: Color, size: Dp = 20.dp, modifier: Modifier = Modifier) {
    Canvas(modifier.size(size)) { drawGlyph(g, color) }
}

fun DrawScope.drawGlyph(g: Glyph, color: Color) {
    val w = size.width; val s = w / 24f
    val st = Stroke(width = 1.9f * s, cap = StrokeCap.Round, join = StrokeJoin.Round)
    fun p(vararg pts: Float, close: Boolean = false) {
        val path = Path(); path.moveTo(pts[0] * s, pts[1] * s)
        var i = 2; while (i < pts.size) { path.lineTo(pts[i] * s, pts[i + 1] * s); i += 2 }
        if (close) path.close(); drawPath(path, color, style = st)
    }
    fun c(x: Float, y: Float, r: Float, fill: Boolean = false) = if (fill) drawCircle(color, r * s, Offset(x * s, y * s)) else drawCircle(color, r * s, Offset(x * s, y * s), style = st)
    when (g) {
        Glyph.Send -> { p(12f, 19f, 12f, 5f); p(6f, 11f, 12f, 5f, 18f, 11f) }
        Glyph.Stop -> drawRoundRect(color, Offset(7f * s, 7f * s), Size(10f * s, 10f * s), CornerRadius(2.5f * s))
        Glyph.Mic -> { drawRoundRect(color, Offset(9f * s, 3f * s), Size(6f * s, 11f * s), CornerRadius(3f * s), style = st); p(5.5f, 11f, 5.5f, 11.5f); p(18.5f, 11f, 18.5f, 11.5f)
            val a = Path(); a.moveTo(5.5f * s, 11.5f * s); a.cubicTo(5.5f * s, 19f * s, 18.5f * s, 19f * s, 18.5f * s, 11.5f * s); drawPath(a, color, style = st); p(12f, 17.5f, 12f, 21f) }
        Glyph.Speaker, Glyph.SpeakerOff -> { p(4f, 9.5f, 8f, 9.5f, 12.5f, 5.5f, 12.5f, 18.5f, 8f, 14.5f, 4f, 14.5f, close = true)
            if (g == Glyph.Speaker) { val a = Path(); a.moveTo(16f * s, 8.5f * s); a.quadraticBezierTo(18.5f * s, 12f * s, 16f * s, 15.5f * s); drawPath(a, color, style = st)
                val b = Path(); b.moveTo(18.8f * s, 6f * s); b.quadraticBezierTo(22.5f * s, 12f * s, 18.8f * s, 18f * s); drawPath(b, color, style = st) }
            else { p(16f, 9.5f, 21f, 14.5f); p(21f, 9.5f, 16f, 14.5f) } }
        Glyph.Plus -> { p(12f, 5f, 12f, 19f); p(5f, 12f, 19f, 12f) }
        Glyph.Back -> p(15f, 5f, 8f, 12f, 15f, 19f)
        Glyph.Chevron -> p(9f, 5f, 16f, 12f, 9f, 19f)
        Glyph.Close -> { p(6f, 6f, 18f, 18f); p(18f, 6f, 6f, 18f) }
        Glyph.Check -> p(5f, 12.5f, 10f, 17.5f, 19f, 7f)
        Glyph.Clock -> { c(12f, 12f, 8.5f); p(12f, 7.5f, 12f, 12f, 15.5f, 14f) }
        Glyph.Sliders -> { p(5f, 7f, 19f, 7f); p(5f, 12f, 19f, 12f); p(5f, 17f, 19f, 17f); c(9f, 7f, 2f, true); c(15f, 12f, 2f, true); c(8f, 17f, 2f, true) }
        Glyph.Eye -> { val a = Path(); a.moveTo(2.5f * s, 12f * s); a.quadraticBezierTo(12f * s, 2.5f * s, 21.5f * s, 12f * s); a.quadraticBezierTo(12f * s, 21.5f * s, 2.5f * s, 12f * s); drawPath(a, color, style = st); c(12f, 12f, 3f) }
        Glyph.Layers -> { p(12f, 4f, 21f, 8.5f, 12f, 13f, 3f, 8.5f, close = true); p(3f, 12.5f, 12f, 17f, 21f, 12.5f); p(3f, 16.5f, 12f, 21f, 21f, 16.5f) }
        Glyph.Spark -> { p(12f, 3f, 12f, 8f); p(12f, 16f, 12f, 21f); p(3f, 12f, 8f, 12f); p(16f, 12f, 21f, 12f); c(12f, 12f, 1.6f, true); p(6f, 6f, 8.5f, 8.5f); p(15.5f, 15.5f, 18f, 18f); p(18f, 6f, 15.5f, 8.5f); p(8.5f, 15.5f, 6f, 18f) }
        Glyph.Link -> { drawRoundRect(color, Offset(3f * s, 8.5f * s), Size(10f * s, 7f * s), CornerRadius(3.5f * s), style = st); drawRoundRect(color, Offset(11f * s, 8.5f * s), Size(10f * s, 7f * s), CornerRadius(3.5f * s), style = st) }
        Glyph.Download -> { p(12f, 4f, 12f, 15f); p(7f, 10.5f, 12f, 15.5f, 17f, 10.5f); p(5f, 19.5f, 19f, 19.5f) }
        Glyph.Folder -> p(3f, 7f, 3f, 19f, 21f, 19f, 21f, 9f, 11.5f, 9f, 9.5f, 6f, 3f, 6f, close = true)
        Glyph.Gear -> { c(12f, 12f, 3f); for (i in 0 until 8) { val a = i * Math.PI / 4; val x0 = 12f + 6.5f * Math.cos(a).toFloat(); val y0 = 12f + 6.5f * Math.sin(a).toFloat()
            val x1 = 12f + 9f * Math.cos(a).toFloat(); val y1 = 12f + 9f * Math.sin(a).toFloat(); p(x0, y0, x1, y1) }; c(12f, 12f, 6.5f) }
        Glyph.Phone -> { drawRoundRect(color, Offset(7f * s, 3f * s), Size(10f * s, 18f * s), CornerRadius(2.5f * s), style = st); p(11f, 18f, 13f, 18f) }
        Glyph.Share -> { p(12f, 3.5f, 12f, 14.5f); p(8f, 7.5f, 12f, 3.5f, 16f, 7.5f); p(7f, 11f, 5f, 11f, 5f, 20.5f, 19f, 20.5f, 19f, 11f, 17f, 11f) }
        Glyph.Cube -> { p(12f, 3f, 20f, 7.5f, 20f, 16.5f, 12f, 21f, 4f, 16.5f, 4f, 7.5f, close = true); p(4f, 7.5f, 12f, 12f, 20f, 7.5f); p(12f, 12f, 12f, 21f) }
        Glyph.Flask -> { p(9.5f, 3f, 9.5f, 9.5f, 4.5f, 19f, 5.5f, 21f, 18.5f, 21f, 19.5f, 19f, 14.5f, 9.5f, 14.5f, 3f); p(8f, 3f, 16f, 3f); p(7f, 15f, 17f, 15f) }
        Glyph.Agent -> { c(12f, 8.5f, 4f); val a = Path(); a.moveTo(4f * s, 20.5f * s); a.cubicTo(5f * s, 14f * s, 19f * s, 14f * s, 20f * s, 20.5f * s); drawPath(a, color, style = st) }
        Glyph.Expand -> { p(4f, 9f, 4f, 4f, 9f, 4f); p(15f, 4f, 20f, 4f, 20f, 9f); p(20f, 15f, 20f, 20f, 15f, 20f); p(9f, 20f, 4f, 20f, 4f, 15f) }
    }
}

// ================================================================ tabs
/** Text tabs with a gradient bar that glides to the selected one. */
@Composable
fun TabBar(items: List<String>, selected: Int, modifier: Modifier = Modifier, onSelect: (Int) -> Unit) {
    val h = rememberHaptics()
    BoxWithConstraints(modifier.fillMaxWidth().height(46.dp)) {
        val w = maxWidth / items.size
        val x by animateDpAsState(w * selected, spring(Spring.DampingRatioLowBouncy, Spring.StiffnessMediumLow), label = "tab")
        Row(Modifier.fillMaxWidth()) {
            items.forEachIndexed { i, s ->
                Box(Modifier.weight(1f).height(46.dp).clickable(remember { MutableInteractionSource() }, null) { if (i != selected) { h.tick(); onSelect(i) } },
                    contentAlignment = Alignment.Center) {
                    val a by animateFloatAsState(if (i == selected) 1f else .55f, tween(220), label = "ta")
                    Text(s, style = Type.title3.copy(fontSize = 15.sp, color = Fold.Ink.copy(alpha = a), fontWeight = FontWeight(if (i == selected) 650 else 500)))
                }
            }
        }
        Box(Modifier.offset(x = x + w * .3f, y = 42.dp).width(w * .4f).height(3.dp).clip(RoundedCornerShape(50)).background(Fold.gradH))
    }
}

// ================================================================ data
/** A smooth line with a soft fill under it. Values are drawn relative to their own max (or [max]). */
@Composable
fun Sparkline(values: List<Float>, color: Color, modifier: Modifier = Modifier, max: Float? = null) {
    Canvas(modifier) {
        if (values.size < 2) { drawLine(color.copy(alpha = .25f), Offset(0f, size.height - 1f), Offset(size.width, size.height - 1f), 1.dp.toPx()); return@Canvas }
        val top = (max ?: values.max()).coerceAtLeast(1e-3f)
        val n = values.size
        fun pt(i: Int) = Offset(size.width * i / (n - 1), size.height - 2f - (size.height - 4f) * (values[i] / top).coerceIn(0f, 1f))
        val line = Path(); line.moveTo(pt(0).x, pt(0).y)
        for (i in 1 until n) { val a = pt(i - 1); val b = pt(i); val mx = (a.x + b.x) / 2; line.cubicTo(mx, a.y, mx, b.y, b.x, b.y) }
        val fill = Path(); fill.addPath(line); fill.lineTo(size.width, size.height); fill.lineTo(0f, size.height); fill.close()
        drawPath(fill, Brush.verticalGradient(listOf(color.copy(alpha = .32f), color.copy(alpha = 0f))))
        drawPath(line, color, style = Stroke(1.6.dp.toPx(), cap = StrokeCap.Round))
        drawCircle(color, 2.6.dp.toPx(), pt(n - 1))
        drawCircle(color.copy(alpha = .25f), 6.dp.toPx(), pt(n - 1))
    }
}

/** A label over a big monospaced number, with an optional sparkline. */
@Composable
fun Stat(label: String, value: String, unit: String = "", modifier: Modifier = Modifier, spark: List<Float>? = null, color: Color = Fold.Cyan, sparkMax: Float? = null) {
    Column(modifier) {
        Text(label.uppercase(), style = Type.over, maxLines = 1)
        Row(verticalAlignment = Alignment.Bottom, modifier = Modifier.padding(top = 3.dp)) {
            Text(value, style = Type.num, maxLines = 1)
            if (unit.isNotEmpty()) Text(" $unit", style = Type.caption.copy(color = Fold.Ink2), modifier = Modifier.padding(bottom = 3.dp), maxLines = 1)
        }
        if (spark != null) Sparkline(spark, color, Modifier.padding(top = 6.dp).fillMaxWidth().height(22.dp), sparkMax)
    }
}

/** Section label used across the app. */
@Composable
fun Overline(text: String, modifier: Modifier = Modifier, color: Color = Fold.Ink3) =
    Text(text.uppercase(), style = Type.over.copy(color = color), modifier = modifier)

/** A small coloured dot plus text, for legends. */
@Composable
fun Legend(color: Color, text: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(8.dp).clip(RoundedCornerShape(50)).background(color))
        Spacer(Modifier.width(6.dp))
        Text(text, style = Type.caption.copy(color = Fold.Ink2))
    }
}

/** Centered empty-state line. */
@Composable
fun Hint(text: String, modifier: Modifier = Modifier) =
    Text(text, style = Type.callout, textAlign = TextAlign.Center, modifier = modifier)

@Suppress("unused") private val keepArrangement = Arrangement.Center
