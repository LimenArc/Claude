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
private const val K = 40  // glowing neurons per layer

/** The strongest neurons of one token and the real wiring between neighbouring layers. */
class WebGraph(
    val acts: List<FloatArray>,
    val active: Array<IntArray>,  // [layer] -> top-K neuron ids
    val eLayer: IntArray, val eFrom: IntArray, val eTo: IntArray,
    val eW: FloatArray,           // contribution, scaled to [-1, 1]
)

/**
 * Edge weight = activation of the source neuron × (its output direction · LayerNorm gain · input weights of the
 * target neuron). That is how much the source pushes the target's input, through the residual stream.
 */
suspend fun buildWebGraph(eng: Engine, acts: List<FloatArray>): WebGraph {
    val active = Array(NL) { L -> Sampling.topK(acts[L], K) }
    val el = ArrayList<Int>(); val ef = ArrayList<Int>(); val et = ArrayList<Int>(); val ew = ArrayList<Float>()
    for (L in 0 until NL - 1) {
        val a = active[L]
        val b = active[L + 1]
        val w = eng.connect(L, a, L + 1, b)
        if (w.size != a.size * b.size) continue
        val c = FloatArray(w.size) { acts[L][a[it / b.size]] * w[it] }
        var mx = 1e-6f
        for (v in c) mx = max(mx, abs(v))
        for (j in b.indices) {
            val col = FloatArray(a.size) { abs(c[it * b.size + j]) }
            for (i in Sampling.topK(col, 3)) {
                val v = c[i * b.size + j] / mx
                if (abs(v) < 0.04f) continue
                el += L; ef += a[i]; et += b[j]; ew += v
            }
        }
    }
    return WebGraph(acts, active, el.toIntArray(), ef.toIntArray(), et.toIntArray(), ew.toFloatArray())
}

/** Fixed 3D position of every neuron: layer 0 on a small inner shell, layer 11 on the outer shell. */
private object WebGeo {
    val pos: FloatArray by lazy {
        val p = FloatArray(NL * NN * 3)
        for (L in 0 until NL) for (n in 0 until NN) {
            val i = (n * 1543) % NN
            val y = 1f - 2f * (i + 0.5f) / NN
            val r = sqrt(1f - y * y)
            val phi = i * 2.399963f + L * 0.9f
            val h = ((n.toLong() * 2654435761L + L * 97L) ushr 7 and 1023L).toFloat() / 1023f
            val rad = (0.14f + 0.86f * (L + 1) / NL) * (0.93f + 0.14f * h)
            val o = (L * NN + n) * 3
            p[o] = cos(phi) * r * rad; p[o + 1] = y * rad; p[o + 2] = sin(phi) * r * rad
        }
        p
    }
    // Layer colours: violet in the centre → blue → teal → gold on the outside.
    val layerColor = IntArray(NL) { L -> AColor.HSVToColor(floatArrayOf(275f - L * 23f, 0.7f, 1f)) }
}

private class WebPaints {
    private fun dot(a: Int, r: Int, g: Int, b: Int, w: Float) = Paint().apply {
        color = AColor.argb(a, r, g, b); strokeWidth = w; strokeCap = Paint.Cap.ROUND; isAntiAlias = true
    }
    val stars = arrayOf(dot(55, 140, 160, 255, 2f), dot(120, 185, 200, 255, 2.6f), dot(190, 255, 175, 95, 3.4f))
    val edge = Paint().apply { strokeWidth = 1.5f; isAntiAlias = true; style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }
    val pulse = dot(240, 255, 246, 215, 5f)
    val fill = Paint().apply { isAntiAlias = true; style = Paint.Style.FILL }
    val ring = Paint().apply { isAntiAlias = true; style = Paint.Style.STROKE; strokeWidth = 3f; color = AColor.WHITE }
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
    val proj = remember { FloatArray(NL * NN * 3) }
    val starPts = remember { Array(3) { FloatArray(NL * NN * 2) } }
    val counts = remember { IntArray(3) }
    val hit = remember { FloatArray(NL * K * 2) }
    val edgePts = remember(graph) { Array(6) { FloatArray(max(4, (graph?.eW?.size ?: 0) * 4)) } }
    val pulsePts = remember(graph) { FloatArray(max(2, (graph?.eW?.size ?: 0) * 2)) }
    val paints = remember { WebPaints() }
    val tm = rememberTextMeasurer()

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
        drawRect(Brush.radialGradient(listOf(Color(0xFF161D3A), Color(0xFF04050B)), center = center, radius = size.maxDimension * 0.75f))
        val g = graph
        if (g == null) {
            drawText(tm, "Wiring up the web…", topLeft = Offset(24f, 24f), style = TextStyle(color = Color.White, fontSize = 14.sp))
            return@Canvas
        }
        if (changedAt[0] < 0) changedAt[0] = tt

        // ---- project every neuron (slow automatic spin + your rotation and zoom) ----
        val ya = yaw + tt * 0.07f
        val cyw = cos(ya); val syw = sin(ya); val cp = cos(pitch); val sp = sin(pitch)
        val s = min(size.width, size.height) * 0.42f * zoom
        val cx = size.width / 2f; val cy = size.height / 2f; val camD = 3.2f
        val p = WebGeo.pos
        for (q in 0 until NL * NN) {
            val o = q * 3
            val x = p[o]; val y = p[o + 1]; val z = p[o + 2]
            val x1 = x * cyw + z * syw
            val z1 = -x * syw + z * cyw
            val y2 = y * cp - z1 * sp
            val z2 = y * sp + z1 * cp
            val f = camD / (camD - z2)
            proj[o] = cx + x1 * f * s; proj[o + 1] = cy + y2 * f * s; proj[o + 2] = z2
        }

        drawIntoCanvas { canvas ->
            val nc = canvas.nativeCanvas
            // ---- all 36,864 neurons as stars: far, near, and weakly firing (warm) ----
            counts.fill(0)
            for (L in 0 until NL) {
                val a = g.acts[L]
                for (n in 0 until NN) {
                    val o = (L * NN + n) * 3
                    val b = if (a[n] > 0.3f) 2 else if (proj[o + 2] > 0f) 1 else 0
                    val arr = starPts[b]
                    arr[counts[b]++] = proj[o]; arr[counts[b]++] = proj[o + 1]
                }
            }
            for (b in 0 until 3) nc.drawPoints(starPts[b], 0, counts[b], paints.stars[b])

            // ---- wiring: orange excites, blue inhibits; brighter = stronger ----
            val ec = IntArray(6)
            var pc = 0
            for (e in g.eW.indices) {
                val oa = (g.eLayer[e] * NN + g.eFrom[e]) * 3
                val ob = ((g.eLayer[e] + 1) * NN + g.eTo[e]) * 3
                val w = g.eW[e]
                val bucket = (if (w > 0) 0 else 3) + if (abs(w) > 0.6f) 2 else if (abs(w) > 0.25f) 1 else 0
                val arr = edgePts[bucket]
                arr[ec[bucket]++] = proj[oa]; arr[ec[bucket]++] = proj[oa + 1]
                arr[ec[bucket]++] = proj[ob]; arr[ec[bucket]++] = proj[ob + 1]
                if (w > 0.2f) {  // a pulse of light travelling outward along strong excitatory links
                    val ph = (tt * 0.55f + e * 0.6180339f) % 1f
                    pulsePts[pc++] = proj[oa] + (proj[ob] - proj[oa]) * ph
                    pulsePts[pc++] = proj[oa + 1] + (proj[ob + 1] - proj[oa + 1]) * ph
                }
            }
            val alphas = intArrayOf(45, 100, 190)
            for (b in 0 until 6) {
                if (ec[b] == 0) continue
                val al = alphas[b % 3]
                paints.edge.color = if (b < 3) AColor.argb(al, 255, 150, 60) else AColor.argb(al, 80, 195, 255)
                paints.edge.strokeWidth = 1.2f + (b % 3) * 0.9f
                nc.drawLines(edgePts[b], 0, ec[b], paints.edge)
            }
            if (pc > 0) nc.drawPoints(pulsePts, 0, pc, paints.pulse)

            // ---- the glowing neurons; a wave of light runs outward when the token changes ----
            for (L in 0 until NL) {
                val wave = exp(-((tt - changedAt[0] - 0.07f * L) / 0.09f).let { it * it })
                val col = WebGeo.layerColor[L]
                for (k in 0 until K) {
                    val n = g.active[L][k]
                    val o = (L * NN + n) * 3
                    val sx = proj[o]; val sy = proj[o + 1]
                    hit[(L * K + k) * 2] = sx; hit[(L * K + k) * 2 + 1] = sy
                    val v = g.acts[L][n]
                    val f = camD / (camD - proj[o + 2])
                    val r = (2.5f + 6f * sqrt((v / 3f).coerceIn(0f, 1f))) * f * min(zoom, 2f)
                    val off = (L * NN + n) in ablated
                    val c = if (off) AColor.rgb(0, 230, 118) else col
                    paints.fill.color = c
                    paints.fill.alpha = (40 + 120 * wave).toInt().coerceAtMost(255)
                    nc.drawCircle(sx, sy, r * (3f + 2f * wave), paints.fill)
                    paints.fill.alpha = 235
                    nc.drawCircle(sx, sy, r, paints.fill)
                    paints.fill.color = AColor.WHITE
                    paints.fill.alpha = (90 + 140 * (v / 3f).coerceIn(0f, 1f)).toInt()
                    nc.drawCircle(sx, sy, r * 0.45f, paints.fill)
                    if (L * NN + n == selected) nc.drawCircle(sx, sy, r + 9f, paints.ring)
                }
            }
        }
        drawText(tm, caption, topLeft = Offset(20f, 16f),
            style = TextStyle(color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace))
        drawText(tm, "centre = layer 0 · outside = layer 11 · drag to spin · pinch to zoom",
            topLeft = Offset(20f, size.height - 44f), style = TextStyle(color = Color(0x99FFFFFF), fontSize = 11.sp))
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
    Text("Every faint dot is one of the 36,864 MLP neurons. Glowing nodes are the 40 strongest in each layer. " +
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
