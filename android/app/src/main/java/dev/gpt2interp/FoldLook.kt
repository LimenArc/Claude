package dev.gpt2interp

import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/** The Fold Lab look (same palette as the iPhone page): deep night background, glass panels, cyan-violet-orange light. */
object Fold {
    val Bg = Color(0xFF070A14)
    val Ink = Color(0xFFE8EBF4)
    val Ink2 = Color(0xFFA3ABC0)
    val Ink3 = Color(0xFF6C748A)
    val Glass = Color(0x0BFFFFFF)
    val Glass2 = Color(0x14FFFFFF)
    val Line = Color(0x17FFFFFF)
    val Cyan = Color(0xFF3EE0F0)
    val Violet = Color(0xFF9B7BFF)
    val Orange = Color(0xFFFF9F5A)
    val Pink = Color(0xFFFF6FAE)
    val Green = Color(0xFF5EE6A8)
    val grad: Brush get() = Brush.linearGradient(listOf(Cyan, Violet, Orange))
    val gradH: Brush get() = Brush.horizontalGradient(listOf(Cyan, Violet, Orange))
}

/** A frosted panel with a hairline edge (or a lit gradient edge). */
fun Modifier.glass(shape: Shape = RoundedCornerShape(22.dp), lit: Boolean = false): Modifier =
    clip(shape).background(Fold.Bg.copy(alpha = .5f), shape).background(Fold.Glass, shape).border(1.dp, if (lit) Brush.linearGradient(listOf(Fold.Cyan.copy(alpha = .55f),
        Fold.Violet.copy(alpha = .35f), Fold.Orange.copy(alpha = .45f))) else SolidColor(Fold.Line), shape)

/** Slow coloured light drifting behind everything. */
@Composable
fun Aurora(modifier: Modifier = Modifier) {
    val tr = rememberInfiniteTransition(label = "aurora")
    val t by tr.animateFloat(0f, 1f, infiniteRepeatable(tween(26_000, easing = FastOutSlowInEasing), RepeatMode.Reverse), label = "t")
    Canvas(modifier.fillMaxSize()) {
        val m = maxOf(size.width, size.height)
        fun blob(c: Color, x: Float, y: Float, a: Float, phase: Float) {
            val k = ((t + phase) % 1f) * 2f * PI.toFloat()
            val o = Offset(x + m * .06f * sin(k), y + m * .04f * cos(k))
            val r = m * .5f
            drawCircle(Brush.radialGradient(listOf(c.copy(alpha = a), c.copy(alpha = a * .35f), Color.Transparent), o, r), r, o)
        }
        blob(Color(0xFF1D8FD8), size.width * .05f, size.height * .02f, .34f, 0f)
        blob(Color(0xFF6C3FE0), size.width * 1.0f, size.height * .40f, .32f, .33f)
        blob(Color(0xFFE0703A), size.width * .15f, size.height * 1.05f, .20f, .66f)
    }
}

/**
 * A faint field of neurons and their connections. With [progress], that share of them is lit,
 * so the brain visibly "arrives" while the model downloads; without it a slow wave runs through.
 */
@Composable
fun NeuronField(progress: Float?, modifier: Modifier = Modifier) {
    val pts = remember {
        val r = java.util.Random(7)
        List(46) { floatArrayOf(r.nextFloat(), r.nextFloat(), r.nextFloat() * 6.28f) }.sortedBy { it[0] * .7f + it[1] * .3f }
    }
    val tr = rememberInfiniteTransition(label = "neurons")
    val t by tr.animateFloat(0f, 6.2832f, infiniteRepeatable(tween(14_000, easing = LinearEasing)), label = "t")
    val shown by animateFloatAsState(progress ?: 0f, tween(800), label = "lit")
    Canvas(modifier.fillMaxSize()) {
        val w = size.width; val h = size.height
        val pos = pts.map { Offset(it[0] * w + 10.dp.toPx() * sin(t + it[2]), it[1] * h + 8.dp.toPx() * cos(t * .8f + it[2])) }
        fun lit(i: Int): Float = if (progress != null) (if (i < shown * pts.size) 1f else 0f)
            else ((sin(t * 2f - pts[i][0] * 7f) + 1f) / 2f).let { it * it * it }
        fun col(i: Int): Color = lerpColor(Fold.Cyan, Fold.Violet, pts[i][0]).let { if (pts[i][1] > .75f) lerpColor(it, Fold.Orange, (pts[i][1] - .75f) * 3f) else it }
        val reach = minOf(w, h) * .26f
        for (i in pos.indices) for (j in i + 1 until pos.size) {
            val d = hypot(pos[i].x - pos[j].x, pos[i].y - pos[j].y)
            if (d > reach) continue
            val f = 1f - d / reach
            val l = minOf(lit(i), lit(j))
            drawLine(if (l > 0f) col(i).copy(alpha = .05f + .22f * f * l) else Fold.Ink.copy(alpha = .035f * f), pos[i], pos[j], 1.dp.toPx())
        }
        for (i in pos.indices) {
            val l = lit(i)
            if (l > .05f) drawCircle(Brush.radialGradient(listOf(col(i).copy(alpha = .45f * l), Color.Transparent), pos[i], 9.dp.toPx()), 9.dp.toPx(), pos[i])
            drawCircle(if (l > .05f) col(i).copy(alpha = .5f + .5f * l) else Fold.Ink3.copy(alpha = .35f), (1.6f + 1.2f * l).dp.toPx(), pos[i])
        }
    }
}

private fun lerpColor(a: Color, b: Color, f: Float): Color {
    val k = f.coerceIn(0f, 1f)
    return Color(a.red + (b.red - a.red) * k, a.green + (b.green - a.green) * k, a.blue + (b.blue - a.blue) * k, a.alpha + (b.alpha - a.alpha) * k)
}

/** The Fold Lab orb: two orbiting rings and a breathing core. With [progress], the outer ring fills as a gradient arc. */
@Composable
fun Orb(progress: Float?, modifier: Modifier = Modifier) {
    val tr = rememberInfiniteTransition(label = "orb")
    val spin by tr.animateFloat(0f, 360f, infiniteRepeatable(tween(9_000, easing = LinearEasing)), label = "spin")
    val spin2 by tr.animateFloat(360f, 0f, infiniteRepeatable(tween(6_000, easing = LinearEasing)), label = "spin2")
    val pulse by tr.animateFloat(1f, .86f, infiniteRepeatable(tween(1_600, easing = FastOutSlowInEasing), RepeatMode.Reverse), label = "pulse")
    val shown by animateFloatAsState(progress ?: 0f, tween(700), label = "arc")
    Canvas(modifier) {
        val r = size.minDimension / 2f
        val c = center
        val thin = 1.5.dp.toPx()
        // soft halo
        drawCircle(Brush.radialGradient(listOf(Fold.Violet.copy(alpha = .22f), Color.Transparent), c, r * 1.25f), r * 1.25f, c)
        if (progress != null) {
            val sw = 5.dp.toPx(); val rr = r - sw
            drawCircle(Fold.Glass2, rr, c, style = Stroke(sw))
            rotate(-90f, c) {
                drawArc(Brush.sweepGradient(listOf(Fold.Cyan, Fold.Violet, Fold.Orange, Fold.Cyan), c), 0f, 360f * shown.coerceIn(0.002f, 1f), false,
                    Offset(c.x - rr, c.y - rr), Size(rr * 2, rr * 2), style = Stroke(sw, cap = StrokeCap.Round))
            }
            val a = (-90f + 360f * shown) * PI.toFloat() / 180f
            val head = Offset(c.x + rr * cos(a), c.y + rr * sin(a))
            drawCircle(Brush.radialGradient(listOf(Color.White, Fold.Violet.copy(alpha = .55f), Color.Transparent), head, sw * 3.2f), sw * 3.2f, head)
        } else {
            rotate(spin, c) { drawOval(Fold.Cyan.copy(alpha = .55f), Offset(c.x - r * .96f, c.y - r), Size(r * 1.92f, r * 2f), style = Stroke(thin)) }
        }
        val r2 = r * .80f
        rotate(spin2, c) { drawOval(Fold.Violet.copy(alpha = .6f), Offset(c.x - r2 * .96f, c.y - r2), Size(r2 * 1.92f, r2 * 2f), style = Stroke(thin)) }
        val cr = r * .52f * pulse
        val hl = Offset(c.x - cr * .3f, c.y - cr * .4f)
        drawCircle(Brush.radialGradient(0f to Color.White, .30f to Fold.Violet, .62f to Fold.Cyan, .78f to Color.Transparent,
            center = hl, radius = cr * 1.35f), cr, c)
    }
}

/** A gradient progress bar with a moving sheen. [progress] null = working, amount unknown. */
@Composable
fun GradientBar(progress: Float?, modifier: Modifier = Modifier, track: Color = Fold.Glass2) {
    val tr = rememberInfiniteTransition(label = "bar")
    val sheen by tr.animateFloat(-.3f, 1.3f, infiniteRepeatable(tween(1_800, easing = LinearEasing)), label = "sheen")
    val shown by animateFloatAsState(progress ?: 1f, tween(600), label = "fill")
    val shape = RoundedCornerShape(50)
    Box(modifier.fillMaxWidth().height(8.dp).clip(shape).background(track, shape)) {
        Box(Modifier.fillMaxHeight().fillMaxWidth(shown.coerceIn(0.01f, 1f)).clip(shape).background(Fold.gradH, shape)
            .then(if (progress == null) Modifier.background(Color.Black.copy(alpha = .35f)) else Modifier))
        Canvas(Modifier.fillMaxSize()) {
            val x = size.width * sheen
            drawRect(Brush.horizontalGradient(listOf(Color.Transparent, Color.White.copy(alpha = .35f), Color.Transparent), x - 40.dp.toPx(), x + 40.dp.toPx()))
        }
    }
}

/** Download speed (bytes per second), smoothed, from a task's byte count. */
@Composable
fun rememberSpeed(bytes: () -> Long): Float {
    var speed by remember { mutableFloatStateOf(0f) }
    LaunchedEffect(Unit) {
        var lastB = -1L; var lastT = 0L
        while (true) {
            val b = bytes(); val now = System.nanoTime()
            if (lastB in 1..b && now > lastT) {
                val inst = (b - lastB) / ((now - lastT) / 1e9f)
                speed = if (speed <= 0f) inst else speed * .7f + inst * .3f
            } else if (b <= 0L) speed = 0f
            lastB = b; lastT = now
            delay(1000)
        }
    }
    return speed
}

/** "18.4 MB/s · about 3 min left" (empty until the speed is known). */
fun speedLine(speed: Float, done: Long, total: Long): String {
    if (speed <= 1f || total <= 0L) return ""
    val left = ((total - done).coerceAtLeast(0L) / speed).toLong()
    val eta = when { left < 45 -> "under a minute left"; left < 90 * 60 -> "about ${(left + 30) / 60} min left"; else -> "about %.1f h left".format(left / 3600f) }
    return "%.1f MB/s · %s".format(speed / 1e6f, eta)
}

/** A Material card dressed as glass, for lists that already use Card. */
@Composable
fun GlassCard(modifier: Modifier = Modifier, content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    androidx.compose.material3.Card(modifier, shape = RoundedCornerShape(22.dp),
        colors = androidx.compose.material3.CardDefaults.cardColors(containerColor = Fold.Glass, contentColor = Fold.Ink),
        border = androidx.compose.foundation.BorderStroke(1.dp, Fold.Line), content = content)
}
