package dev.gpt2interp

import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import android.graphics.Color as AColor

private const val NL = 12
private const val NN = 3072
private const val K = 48  // glowing neurons per layer

/** The strongest neurons of one token and the real wiring between neighbouring layers. */
class WebGraph(
    val acts: List<FloatArray>,
    val active: Array<IntArray>,  // [layer] -> top-K neuron ids
    val eLayer: IntArray, val eFrom: IntArray, val eTo: IntArray,
    val eW: FloatArray,           // contribution, scaled to [-1, 1]
) {
    val nl: Int get() = acts.size
    val nn: Int get() = acts[0].size
}

/**
 * Edge weight = activation of the source neuron × (its output direction · LayerNorm gain · input weights of the
 * target neuron). That is how much the source pushes the target's input, through the residual stream.
 */
suspend fun buildWebGraph(acts: List<FloatArray>, connect: suspend (Int, IntArray, Int, IntArray) -> FloatArray): WebGraph {
    val nl = acts.size
    val active = Array(nl) { L -> Sampling.topK(acts[L], K) }
    val el = ArrayList<Int>(); val ef = ArrayList<Int>(); val et = ArrayList<Int>(); val ew = ArrayList<Float>()
    for (L in 0 until nl - 1) {
        val a = active[L]
        val b = active[L + 1]
        val w = connect(L, a, L + 1, b)
        if (w.size != a.size * b.size) continue
        val c = FloatArray(w.size) { acts[L][a[it / b.size]] * w[it] }
        var mx = 1e-6f
        for (v in c) mx = max(mx, abs(v))
        for (j in b.indices) {
            val col = FloatArray(a.size) { abs(c[it * b.size + j]) }
            for (i in Sampling.topK(col, 3)) {
                val v = c[i * b.size + j] / mx
                if (abs(v) < 0.08f) continue
                el += L; ef += a[i]; et += b[j]; ew += v
            }
        }
    }
    return WebGraph(acts, active, el.toIntArray(), ef.toIntArray(), et.toIntArray(), ew.toFloatArray())
}

/** Fixed 3D position of every neuron (any model shape): layer 0 on a small inner shell, the last layer outside. */
private object WebGeo {
    private val cache = HashMap<Long, FloatArray>()
    fun pos(nl: Int, nn: Int): FloatArray = synchronized(cache) {
        cache.getOrPut(nl.toLong() shl 32 or nn.toLong()) {
            val p = FloatArray(nl * nn * 3)
            for (L in 0 until nl) for (n in 0 until nn) {
                val i = ((n.toLong() * 1543) % nn).toInt()
                val y = 1f - 2f * (i + 0.5f) / nn
                val r = sqrt(1f - y * y)
                val phi = i * 2.399963f + L * 0.9f
                val h = ((n.toLong() * 2654435761L + L * 97L) ushr 7 and 1023L).toFloat() / 1023f
                val rad = (0.14f + 0.86f * (L + 1) / nl) * (0.93f + 0.14f * h)
                val o = (L * nn + n) * 3
                p[o] = cos(phi) * r * rad; p[o + 1] = y * rad; p[o + 2] = sin(phi) * r * rad
            }
            p
        }
    }
    // Layer colours: violet in the centre → blue → teal → gold on the outside.
    fun layerColor(L: Int, nl: Int): Int = AColor.HSVToColor(floatArrayOf(275f - L * 253f / maxOf(1, nl - 1), 0.7f, 1f))
}

// ---------------------------------------------------------------- rendering
private const val SEG = 10  // line segments per curved fibre

/** Fibre colours by strength, like a heat-map of signal: deep blue → blue → teal → orange → red. */
private val FIBRE_RGB = arrayOf(
    intArrayOf(70, 60, 200), intArrayOf(40, 110, 255), intArrayOf(40, 200, 220), intArrayOf(255, 145, 45), intArrayOf(255, 70, 45))
private val FIBRE_ALPHA = intArrayOf(45, 75, 130, 200, 240)

private fun fibreBucket(w: Float): Int = when {
    w < 0f -> 0
    w < 0.3f -> 1
    w < 0.55f -> 2
    w < 0.8f -> 3
    else -> 4
}

private class WebPaints(px: Float) {
    private fun dot(a: Int, r: Int, g: Int, b: Int, w: Float) = Paint().apply {
        color = AColor.argb(a, r, g, b); strokeWidth = w; strokeCap = Paint.Cap.ROUND; isAntiAlias = true
    }
    val stars = arrayOf(dot(50, 120, 150, 255, 1.6f * px), dot(105, 170, 200, 255, 2.1f * px), dot(200, 255, 170, 90, 2.8f * px))
    val dust = arrayOf(dot(40, 90, 190, 255, 1.6f * px), dot(90, 110, 210, 255, 2f * px), dot(150, 150, 230, 255, 2.4f * px))
    val glow = Paint().apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; isAntiAlias = true }
    val fibre = Paint().apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; isAntiAlias = true }
    val pulse = dot(245, 255, 240, 200, 3.6f * px)
    val fill = Paint().apply { isAntiAlias = true; style = Paint.Style.FILL }
    val ring = Paint().apply { isAntiAlias = true; style = Paint.Style.STROKE; strokeWidth = 1.2f * px }
    val sel = Paint().apply { isAntiAlias = true; style = Paint.Style.STROKE; strokeWidth = 2f * px; color = AColor.WHITE }
    val leader = Paint().apply { isAntiAlias = true; strokeWidth = 1f * px; color = AColor.argb(170, 60, 210, 225) }
    val tag = Paint().apply { isAntiAlias = true; style = Paint.Style.FILL; color = AColor.argb(225, 47, 190, 205) }
    val tagText = Paint().apply { isAntiAlias = true; color = AColor.rgb(4, 20, 26); textSize = 10.5f * px; typeface = android.graphics.Typeface.MONOSPACE }
    val hud = Paint().apply { isAntiAlias = true; color = AColor.argb(235, 235, 245, 255); textSize = 13f * px; letterSpacing = 0.12f }
    val hudCyan = Paint().apply { isAntiAlias = true; color = AColor.argb(220, 70, 205, 220); textSize = 10.5f * px; typeface = android.graphics.Typeface.MONOSPACE }
    val hudFaint = Paint().apply { isAntiAlias = true; color = AColor.argb(130, 200, 215, 235); textSize = 10f * px; typeface = android.graphics.Typeface.MONOSPACE }
    val number = Paint().apply { isAntiAlias = true; color = AColor.argb(235, 255, 255, 255); textSize = 10.5f * px; typeface = android.graphics.Typeface.MONOSPACE }
}

/** Curved 3D fibres for every link: a quadratic Bézier bowed outward, sampled into SEG+1 points. */
private fun fibreGeometry(g: WebGraph): FloatArray {
    val p = WebGeo.pos(g.nl, g.nn)
    val NN = g.nn
    val out = FloatArray(g.eW.size * (SEG + 1) * 3)
    for (e in g.eW.indices) {
        val a = (g.eLayer[e] * NN + g.eFrom[e]) * 3
        val b = ((g.eLayer[e] + 1) * NN + g.eTo[e]) * 3
        val mx = (p[a] + p[b]) / 2; val my = (p[a + 1] + p[b + 1]) / 2; val mz = (p[a + 2] + p[b + 2]) / 2
        val len = sqrt((p[b] - p[a]).let { it * it } + (p[b + 1] - p[a + 1]).let { it * it } + (p[b + 2] - p[a + 2]).let { it * it })
        val ml = sqrt(mx * mx + my * my + mz * mz).coerceAtLeast(1e-4f)
        val h1 = ((e * 2654435761L) ushr 9 and 1023L).toFloat() / 1023f
        val h2 = ((e * 40503L + 7) ushr 3 and 1023L).toFloat() / 1023f
        val h3 = ((e * 97L + 13) * 2246822519L ushr 11 and 1023L).toFloat() / 1023f
        val bow = (0.25f + 0.55f * h1) * len
        val cx = mx + mx / ml * bow + (h2 - 0.5f) * 0.5f * len
        val cy = my + my / ml * bow + (h3 - 0.5f) * 0.5f * len
        val cz = mz + mz / ml * bow + (h1 - 0.5f) * 0.5f * len
        for (s in 0..SEG) {
            val t = s / SEG.toFloat(); val u = 1 - t
            val o = (e * (SEG + 1) + s) * 3
            out[o] = u * u * p[a] + 2 * u * t * cx + t * t * p[b]
            out[o + 1] = u * u * p[a + 1] + 2 * u * t * cy + t * t * p[b + 1]
            out[o + 2] = u * u * p[a + 2] + 2 * u * t * cz + t * t * p[b + 2]
        }
    }
    return out
}

/** Clusters of faint space dust behind the network (fixed, seeded). */
private val DUST: FloatArray by lazy {
    val r = java.util.Random(7)
    val pts = FloatArray(700 * 3)
    var i = 0
    repeat(35) {
        val cx = r.nextFloat(); val cy = r.nextFloat(); val sp = 0.02f + 0.05f * r.nextFloat()
        repeat(20) {
            pts[i++] = (cx + r.nextGaussian().toFloat() * sp).coerceIn(0f, 1f)
            pts[i++] = (cy + r.nextGaussian().toFloat() * sp).coerceIn(0f, 1f)
            pts[i++] = r.nextFloat() * 6.28f
        }
    }
    pts
}

/** selected = layer * 3072 + neuron, or -1. onTap(layer, neuron) when a glowing neuron is tapped. */
@Composable
fun NeuralWeb(graph: WebGraph?, ablated: Set<Int>, selected: Int, caption: String, onTap: (Int, Int) -> Unit = { _, _ -> }) {
    var t by remember { mutableFloatStateOf(0f) }
    LaunchedEffect(Unit) {
        var start = -1L
        while (true) withFrameNanos { if (start < 0) start = it; t = (it - start) / 1e9f }
    }
    var yaw by remember { mutableFloatStateOf(0f) }
    var pitch by remember { mutableFloatStateOf(0.35f) }
    var zoom by remember { mutableFloatStateOf(1f) }
    val changedAt = remember(graph) { floatArrayOf(-1f) }
    val NL = graph?.nl ?: 12
    val NN = graph?.nn ?: 3072
    val stride = maxOf(1, NL * NN / 36864)  // big models: draw a sample of the neurons as stars
    val proj = remember(NL, NN) { FloatArray(NL * NN * 3) }
    val starPts = remember(NL, NN) { Array(3) { FloatArray((NL * NN / stride + NL + 1) * 2) } }
    val dustPts = remember { Array(3) { FloatArray(700 * 2) } }
    val counts = remember { IntArray(3) }
    val hit = remember(NL) { FloatArray(NL * K * 2) }
    val fibre3d = remember(graph) { graph?.let { fibreGeometry(it) } ?: FloatArray(0) }
    val nE = graph?.eW?.size ?: 0
    val fibrePts = remember(graph) { Array(5) { FloatArray(max(4, nE * SEG * 4)) } }
    val fibreProj = remember(graph) { FloatArray(max(2, nE * (SEG + 1) * 2)) }
    val pulsePts = remember(graph) { FloatArray(max(2, nE * 2)) }
    val tagged = remember(graph) {  // the 9 most active glowing neurons get HUD tags
        graph?.let { g -> (0 until NL * K).sortedByDescending { q -> g.acts[q / K][g.active[q / K][q % K]] }.take(7) } ?: emptyList()
    }
    val density = androidx.compose.ui.platform.LocalDensity.current.density
    val paints = remember(density) { WebPaints(density) }

    Canvas(
        Modifier.fillMaxWidth().aspectRatio(0.95f).clip(RoundedCornerShape(16.dp))
            .pointerInput(graph) {
                detectTapGestures { off ->
                    val g = graph ?: return@detectTapGestures
                    var best = -1
                    var bd = 56f * 56f
                    for (q in 0 until NL * K) {
                        val dx = hit[q * 2] - off.x
                        val dy = hit[q * 2 + 1] - off.y
                        if (dx * dx + dy * dy < bd) { bd = dx * dx + dy * dy; best = q }
                    }
                    if (best >= 0) onTap(best / K, g.active[best / K][best % K])
                }
            }
            .pointerInput(Unit) {
                detectTransformGestures { _, pan, z, _ ->
                    yaw += pan.x * 0.006f
                    pitch = (pitch + pan.y * 0.006f).coerceIn(-1.4f, 1.4f)
                    zoom = (zoom * z).coerceIn(0.5f, 5f)
                }
            },
    ) {
        val tt = t
        drawRect(Brush.radialGradient(listOf(Color(0xFF0C1630), Color(0xFF02030A)), center = center, radius = size.maxDimension * 0.8f))
        val g = graph
        val px = density
        drawIntoCanvas { canvas ->
            val nc = canvas.nativeCanvas
            // ---- drifting space dust ----
            val dc = IntArray(3)
            for (i in 0 until 700) {
                val tw = sin(tt * 0.9f + DUST[i * 3 + 2])
                val b = if (tw > 0.5f) 2 else if (tw > -0.3f) 1 else 0
                dustPts[b][dc[b]++] = DUST[i * 3] * size.width
                dustPts[b][dc[b]++] = DUST[i * 3 + 1] * size.height
            }
            for (b in 0 until 3) nc.drawPoints(dustPts[b], 0, dc[b], paints.dust[b])
            if (g == null) {
                nc.drawText("WIRING UP THE NETWORK…", 20f * px, 32f * px, paints.hud)
                return@drawIntoCanvas
            }
            if (changedAt[0] < 0) changedAt[0] = tt

            // ---- 3D projection (slow automatic spin + your rotation and zoom) ----
            val ya = yaw + tt * 0.06f
            val cyw = cos(ya); val syw = sin(ya); val cp = cos(pitch); val sp = sin(pitch)
            val s = min(size.width, size.height) * 0.40f * zoom
            val cx = size.width / 2f; val cy = size.height / 2f; val camD = 3.2f
            fun project(src: FloatArray, o: Int, dst: FloatArray, d: Int, depth: Boolean) {
                val x = src[o]; val y = src[o + 1]; val z = src[o + 2]
                val x1 = x * cyw + z * syw
                val z1 = -x * syw + z * cyw
                val y2 = y * cp - z1 * sp
                val z2 = y * sp + z1 * cp
                val f = camD / (camD - z2)
                dst[d] = cx + x1 * f * s; dst[d + 1] = cy + y2 * f * s
                if (depth) dst[d + 2] = z2
            }
            val p = WebGeo.pos(NL, NN)
            for (L in 0 until NL) {
                var n = 0
                while (n < NN) { val q = L * NN + n; project(p, q * 3, proj, q * 3, true); n += stride }
                for (k in 0 until K) { val q = L * NN + g.active[L][k]; project(p, q * 3, proj, q * 3, true) }
            }

            // ---- all 36,864 neurons as faint stars; weakly firing ones warm ----
            counts.fill(0)
            for (L in 0 until NL) {
                val a = g.acts[L]
                for (n in 0 until NN step stride) {
                    val o = (L * NN + n) * 3
                    val b = if (a[n] > 0.3f) 2 else if (proj[o + 2] > 0f) 1 else 0
                    starPts[b][counts[b]++] = proj[o]; starPts[b][counts[b]++] = proj[o + 1]
                }
            }
            for (b in 0 until 3) nc.drawPoints(starPts[b], 0, counts[b], paints.stars[b])

            // ---- curved fibres, coloured by signal strength, each drawn as a soft glow + a fine bright line ----
            for (q in 0 until nE * (SEG + 1)) project(fibre3d, q * 3, fibreProj, q * 2, false)
            val fc = IntArray(5)
            var pc = 0
            for (e in 0 until nE) {
                val b = fibreBucket(g.eW[e])
                val arr = fibrePts[b]
                val base = e * (SEG + 1) * 2
                for (k in 0 until SEG) {
                    arr[fc[b]++] = fibreProj[base + k * 2]; arr[fc[b]++] = fibreProj[base + k * 2 + 1]
                    arr[fc[b]++] = fibreProj[base + k * 2 + 2]; arr[fc[b]++] = fibreProj[base + k * 2 + 3]
                }
                if (g.eW[e] > 0.2f) {  // a pulse of light travelling outward along the fibre
                    val ph = (tt * 0.45f + e * 0.6180339f) % 1f * SEG
                    val k = ph.toInt().coerceAtMost(SEG - 1); val fr = ph - k
                    val o = base + k * 2
                    pulsePts[pc++] = fibreProj[o] + (fibreProj[o + 2] - fibreProj[o]) * fr
                    pulsePts[pc++] = fibreProj[o + 1] + (fibreProj[o + 3] - fibreProj[o + 1]) * fr
                }
            }
            for (b in 0 until 5) {
                if (fc[b] == 0) continue
                val rgb = FIBRE_RGB[b]
                paints.glow.color = AColor.argb(FIBRE_ALPHA[b] / 5, rgb[0], rgb[1], rgb[2])
                paints.glow.strokeWidth = (3f + b) * px
                nc.drawLines(fibrePts[b], 0, fc[b], paints.glow)
                paints.fibre.color = AColor.argb(FIBRE_ALPHA[b], rgb[0], rgb[1], rgb[2])
                paints.fibre.strokeWidth = (0.55f + 0.3f * b) * px
                nc.drawLines(fibrePts[b], 0, fc[b], paints.fibre)
            }
            if (pc > 0) nc.drawPoints(pulsePts, 0, pc, paints.pulse)

            // ---- glowing neurons: halo, ring, bright core; a wave runs outward when the token changes ----
            for (L in 0 until NL) {
                val wave = exp(-((tt - changedAt[0] - 0.07f * L) / 0.09f).let { it * it })
                val col = WebGeo.layerColor(L, NL)
                for (k in 0 until K) {
                    val n = g.active[L][k]
                    val o = (L * NN + n) * 3
                    val sx = proj[o]; val sy = proj[o + 1]
                    hit[(L * K + k) * 2] = sx; hit[(L * K + k) * 2 + 1] = sy
                    val v = (g.acts[L][n] / 3f).coerceIn(0f, 1f)
                    val f = camD / (camD - proj[o + 2])
                    val r = (1.6f + 3.6f * sqrt(v)) * f * min(zoom, 2f) * px * 0.75f
                    val c = if ((L * NN + n) in ablated) AColor.rgb(0, 230, 118) else col
                    paints.fill.color = c
                    paints.fill.alpha = (14 + 90 * wave + 22 * v).toInt().coerceAtMost(255)
                    nc.drawCircle(sx, sy, r * (2.4f + 2f * wave), paints.fill)
                    if (v > 0.5f) { paints.ring.color = c; paints.ring.alpha = 170; nc.drawCircle(sx, sy, r * 1.5f, paints.ring) }
                    paints.fill.color = AColor.WHITE
                    paints.fill.alpha = (110 + 145 * v).toInt()
                    nc.drawCircle(sx, sy, r * 0.55f, paints.fill)
                    if (L * NN + n == selected) nc.drawCircle(sx, sy, r * 1.35f + 7f * px, paints.sel)
                }
            }

            // ---- HUD tags on the most active neurons (and the selected one) ----
            val tags = tagged + listOfNotNull((0 until NL * K).firstOrNull { q -> (q / K) * NN + g.active[q / K][q % K] == selected })
            val placed = ArrayList<FloatArray>()
            for (q in tags.distinct()) {
                val L = q / K; val n = g.active[L][q % K]
                val sx = hit[q * 2]; val sy = hit[q * 2 + 1]
                val label = "L$L·N$n  ${"%.2f".format(g.acts[L][n])}"
                val w = paints.tagText.measureText(label) + 8f * px
                val dir = if (sx < cx) -1f else 1f
                var x0 = if (dir > 0) sx + 30f * px else sx - 30f * px - w
                x0 = x0.coerceIn(6f * px, size.width - w - 6f * px)
                val y0 = (sy - 26f * px).coerceIn(72f * px, size.height - 52f * px)
                val box = floatArrayOf(x0 - 3f * px, y0 - 3f * px, x0 + w + 3f * px, y0 + 17f * px)
                if (placed.any { it[0] < box[2] && box[0] < it[2] && it[1] < box[3] && box[1] < it[3] }) continue
                placed += box
                val ax = if (x0 > sx) x0 else x0 + w
                nc.drawLine(sx, sy, ax, y0 + 7f * px, paints.leader)
                nc.drawRect(x0, y0, x0 + w, y0 + 14f * px, paints.tag)
                nc.drawText(label, x0 + 4f * px, y0 + 10.5f * px, paints.tagText)
            }

            // ---- corner HUD ----
            nc.drawText("NEURAL NETWORK", 18f * px, 28f * px, paints.hud)
            nc.drawText(caption, 18f * px, 46f * px, paints.hudCyan)
            nc.drawText("${NL * NN} NEURONS · ${NL * K} ACTIVE · $nE LINKS", 18f * px, 61f * px, paints.hudFaint)
            val strong = g.eW.count { it > 0.35f }
            nc.drawText("STRONG ${"%.0f".format(100f * strong / max(1, nE))}%", size.width - 104f * px, 28f * px, paints.hudCyan)
            nc.drawText("CORE = L0 · EDGE = L11", 18f * px, size.height - 30f * px, paints.hudFaint)
            nc.drawText("DRAG TO SPIN · PINCH TO ZOOM · TAP A NODE", 18f * px, size.height - 15f * px, paints.hudFaint)
        }
    }
}

/** Internals → Web: the selected token's whole network, with Play to watch it change token by token. */
@Composable
fun WebScreen(vm: AppViewModel, r: InternalsResult) {
    val n = r.ids.size
    val pos = if (vm.selPos in 0 until n) vm.selPos else n - 1
    var playing by remember { mutableStateOf(false) }
    val acts = remember(r, pos) { List(NL) { L -> r.mlp[L].copyOfRange(pos * NN, (pos + 1) * NN) } }
    var graph by remember { mutableStateOf<WebGraph?>(null) }
    LaunchedEffect(acts) { graph = vm.buildWeb(acts) }
    LaunchedEffect(playing) {
        if (!playing) return@LaunchedEffect
        for (p in 0 until n) { vm.selPos = p; delay(1600) }
        playing = false
    }
    val ablated = vm.interventions.filterIsInstance<Iv.Neuron>().map { it.layer * NN + it.neuron }.toSet()
    val sel = if (vm.selNeuron >= 0) vm.selLayer * NN + vm.selNeuron else -1

    NeuralWeb(graph, ablated, sel, "\"${visible(r.tokens[pos])}\"  (token $pos)") { L, nIdx ->
        vm.selLayer = L
        vm.selectNeuron(nIdx)
    }
    Spacer(Modifier.height(8.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onClick = { playing = !playing }) { Text(if (playing) "■ Stop" else "▶ Play through prompt") }
    }
    Text("Every faint dot is one of the 36,864 MLP neurons. Glowing nodes are the 48 strongest in each layer. " +
        "Lines are their real wiring (one neuron's output weights × the next layer's input weights), orange = " +
        "excites, blue = inhibits, with light flowing outward. Tap a glowing node.", style = MaterialTheme.typography.bodySmall)
    Spacer(Modifier.height(6.dp))
    TokenChips(r.tokens, pos) { vm.selPos = it; playing = false }
    if (vm.selNeuron in 0 until NN) {
        val L = vm.selLayer
        val nIdx = vm.selNeuron
        Spacer(Modifier.height(8.dp))
        Text("Neuron L$L N$nIdx = ${"%.2f".format(acts[L][nIdx])} on this token", style = MaterialTheme.typography.titleSmall)
        if (vm.neuronTokens.isNotEmpty()) {
            Text("When it fires it pushes the output toward: " + vm.neuronTokens.joinToString("  ") { "\"${visible(it)}\"" })
        }
        Button(onClick = { vm.toggleNeuron(L, nIdx) }) {
            Text(if (vm.isNeuronAblated(L, nIdx)) "Turn neuron back on" else "Switch this neuron off")
        }
    }
}
