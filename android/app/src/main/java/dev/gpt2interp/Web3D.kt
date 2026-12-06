package dev.gpt2interp

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PointMode
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.sp
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** What a tap on the web picked. */
sealed class WebPick {
    data class Layer(val layer: Int) : WebPick()
    data class Neuron(val layer: Int, val slot: Int) : WebPick()
}

private fun hash01(x: Int, salt: Int): Float {
    var h = x * 374761393 + salt * 668265263
    h = (h xor (h ushr 13)) * 1274126177
    h = h xor (h ushr 16)
    return (h and 0x7fffffff) / 2147483647f
}

/** Camera that the user turns with a drag, tilts, pinches and twists; drifts slowly on its own when left alone. */
class WebCamera {
    var yaw by mutableFloatStateOf(-0.62f)
    var pitch by mutableFloatStateOf(0.30f)
    var roll by mutableFloatStateOf(0f)
    var zoom by mutableFloatStateOf(1f)
    var touchedAt = 0L
}

/**
 * The live neural web. Each layer of the model is a ring of light along a spine (the residual stream that carries the
 * word through the model, input on the left, the next word on the right). Violet rings are full-attention layers, cyan
 * rings are linear-attention (Gated DeltaNet) layers. The bright dots on a ring are the MLP neurons that fired hardest
 * for this word, each with a spoke to the spine (they write into it). Gold halos mark the layers that pushed this word the
 * most (direct logit attribution). Under it, threads run from earlier words to the new word: the attention weights of the
 * full-attention layers. Everything comes from [trace], the engine's record of this word; without one, only the
 * architecture is drawn (no activity is faked).
 */
@Composable
fun NeuralWeb3D(
    kinds: IntArray,
    trace: TokenTrace?,
    pulse: Int,
    modifier: Modifier = Modifier,
    camera: WebCamera = remember { WebCamera() },
    selectedLayer: Int = -1,
    showThreads: Boolean = true,
    reveal: Float = 1f,
    onPick: (WebPick?) -> Unit = {},
) {
    val L = kinds.size.coerceAtLeast(1)
    var frameNs by remember { mutableLongStateOf(0L) }
    var pulseAt by remember { mutableLongStateOf(0L) }
    LaunchedEffect(Unit) {
        var last = 0L
        while (true) withFrameNanos { t ->
            if (last != 0L && System.currentTimeMillis() - camera.touchedAt > 2500) camera.yaw += ((t - last) / 1e9f) * 0.07f
            last = t; frameNs = t
        }
    }
    LaunchedEffect(pulse) { pulseAt = frameNs }
    val measurer = rememberTextMeasurer(64)

    // Per-word geometry, rebuilt only when the word changes.
    val geo = remember(trace, L) { WebGeometry.build(kinds, trace) }
    val proj = remember(L) { FloatArray(L * WebGeometry.RING * 3) }

    Canvas(modifier
        .pointerInput(L) {
            detectTransformGestures { _, pan, zoom, rot ->
                camera.touchedAt = System.currentTimeMillis()
                camera.yaw += pan.x / size.width * 3.2f
                camera.pitch = (camera.pitch + pan.y / size.height * 2.4f).coerceIn(-1.3f, 1.3f)
                camera.zoom = (camera.zoom * zoom).coerceIn(.55f, 3.2f)
                camera.roll += rot * (PI.toFloat() / 180f)
            }
        }
        .pointerInput(L, trace) {
            detectTapGestures { pos -> onPick(geo.lastHit(pos, 26f * density)) }
        }
    ) {
        val t = frameNs
        val since = if (pulseAt == 0L) 10f else (t - pulseAt) / 1e9f
        val strip = if (showThreads && trace != null && size.height > 260f) min(size.height * .26f, 96 * density) else 0f
        val area = androidx.compose.ui.geometry.Size(size.width, size.height - strip)
        geo.project(this, camera, area, proj)
        drawWeb(geo, proj, area, since, selectedLayer, reveal, measurer)
        if (strip > 0f) drawThreads(trace!!, selectedLayer, Offset(0f, size.height - strip), androidx.compose.ui.geometry.Size(size.width, strip), since, measurer)
    }
}


/** All world-space points of the web for one word, plus the projected screen points of the last frame (for taps). */
class WebGeometry private constructor(
    val L: Int, val kinds: IntArray,
    /** per layer: activity 0..1 (what the layer added, relative), dla share -1..1, resid size 0..1 */
    val activity: FloatArray, val dla: FloatArray, val resid: FloatArray,
    /** active neurons: layer, angle, radius fraction, strength 0..1, sign */
    val nL: IntArray, val nA: FloatArray, val nR: FloatArray, val nS: FloatArray, val nNeg: BooleanArray,
    val hasTrace: Boolean,
) {
    companion object {
        const val RING = 64
        const val AMBIENT = 40
        const val LEN = 10f
        const val R = 2.5f
        const val CAM = 15f

        fun build(kinds: IntArray, tr: TokenTrace?): WebGeometry {
            val L = kinds.size.coerceAtLeast(1)
            val act = FloatArray(L); val dla = FloatArray(L); val res = FloatArray(L)
            if (tr == null || tr.layers != L) {
                return WebGeometry(L, kinds, act, dla, res, IntArray(0), FloatArray(0), FloatArray(0), FloatArray(0), BooleanArray(0), false)
            }
            // What each layer added (attention/mixer + MLP), on a log scale so early and late layers are both visible.
            val add = FloatArray(L) { ln(1f + tr.mixer[it] + tr.mlp[it]) }
            val amax = add.max().coerceAtLeast(1e-6f)
            for (l in 0 until L) act[l] = add[l] / amax
            val rmax = tr.resid.max().coerceAtLeast(1e-6f)
            for (l in 0 until L) res[l] = tr.resid[l] / rmax
            var dmax = 1e-6f; for (l in 0 until L) dmax = max(dmax, abs(tr.dla[l]))
            for (l in 0 until L) dla[l] = tr.dla[l] / dmax
            // Neurons: strength relative to the strongest neuron anywhere in this word (sqrt so mid values still show).
            var gmax = 1e-6f; for (i in tr.acts.indices) gmax = max(gmax, abs(tr.acts[i]))
            val n = tr.layers * tr.k
            val nL = IntArray(n); val nA = FloatArray(n); val nR = FloatArray(n); val nS = FloatArray(n); val nNeg = BooleanArray(n)
            for (l in 0 until L) for (j in 0 until tr.k) {
                val i = l * tr.k + j; val id = tr.neurons[i]
                nL[i] = l; nA[i] = hash01(id, 7) * 2f * PI.toFloat(); nR[i] = .62f + .38f * hash01(id, 13)
                nS[i] = sqrt(abs(tr.acts[i]) / gmax); nNeg[i] = tr.acts[i] < 0f
            }
            return WebGeometry(L, kinds, act, dla, res, nL, nA, nR, nS, nNeg, true)
        }
    }

    private val ringX = FloatArray(L) { if (L == 1) 0f else -LEN / 2 + LEN * it / (L - 1) }
    // screen positions from the last frame
    private val ringCx = FloatArray(L); private val ringCy = FloatArray(L)
    private val nodeSx = FloatArray(nL.size); private val nodeSy = FloatArray(nL.size)
    private var hitScale = 1f

    /** Rotates and projects every ring point into [out] (x, y, depth weight) and remembers ring centres and nodes. */
    fun project(scope: DrawScope, cam: WebCamera, area: androidx.compose.ui.geometry.Size, out: FloatArray) {
        val cy0 = cos(cam.yaw); val sy0 = sin(cam.yaw); val cp = cos(cam.pitch); val sp = sin(cam.pitch)
        val cr = cos(cam.roll); val sr = sin(cam.roll)
        val f = min(area.width * .86f * CAM / (LEN + 2f), area.height * .80f * CAM / (2 * R + 1.4f)) * cam.zoom
        val cx = area.width / 2; val cy = area.height / 2
        hitScale = f / CAM
        fun put(x: Float, y: Float, z: Float, dst: FloatArray, at: Int) {
            val x1 = x * cy0 - z * sy0; val z1 = x * sy0 + z * cy0
            val y2 = y * cp - z1 * sp; val z2 = y * sp + z1 * cp
            val k = f / (CAM + z2)
            val px = x1 * k; val py = -y2 * k
            dst[at] = cx + px * cr - py * sr; dst[at + 1] = cy + px * sr + py * cr; dst[at + 2] = CAM / (CAM + z2)
        }
        val tmp = FloatArray(3)
        for (l in 0 until L) {
            for (i in 0 until RING) {
                val a = 2f * PI.toFloat() * i / RING
                put(ringX[l], R * cos(a), R * sin(a), out, (l * RING + i) * 3)
            }
            put(ringX[l], 0f, 0f, tmp, 0); ringCx[l] = tmp[0]; ringCy[l] = tmp[1]
        }
        for (i in nL.indices) {
            val r = R * nR[i]
            put(ringX[nL[i]], r * cos(nA[i]), r * sin(nA[i]), tmp, 0); nodeSx[i] = tmp[0]; nodeSy[i] = tmp[1]
        }
        lastProj = out
        // world -> screen helper for the drawing pass
        projector = { x, y, z -> put(x, y, z, tmp, 0); tmp }
    }

    var lastProj: FloatArray? = null; private set
    var projector: (Float, Float, Float) -> FloatArray = { _, _, _ -> FloatArray(3) }; private set
    fun ringCenter(l: Int) = Offset(ringCx[l], ringCy[l])
    fun node(i: Int) = Offset(nodeSx[i], nodeSy[i])
    fun ringXAt(l: Int) = ringX[l]

    /** What is under a tap: an active neuron first, else the nearest ring, else nothing. */
    fun lastHit(p: Offset, slop: Float): WebPick? {
        var best = -1; var bd = slop
        for (i in nL.indices) if (nS[i] > .15f) { val d = hypot(nodeSx[i] - p.x, nodeSy[i] - p.y); if (d < bd) { bd = d; best = i } }
        if (best >= 0) return WebPick.Neuron(nL[best], best - nL[best] * (nL.size / L))
        val pr = lastProj ?: return null
        var bl = -1; var bdl = slop * 1.3f
        for (l in 0 until L) for (i in 0 until RING step 2) {
            val o = (l * RING + i) * 3
            val d = hypot(pr[o] - p.x, pr[o + 1] - p.y); if (d < bdl) { bdl = d; bl = l }
        }
        return if (bl >= 0) WebPick.Layer(bl) else null
    }
}

private fun mix(a: Color, b: Color, f: Float) = Color(a.red + (b.red - a.red) * f, a.green + (b.green - a.green) * f, a.blue + (b.blue - a.blue) * f, 1f)

private fun DrawScope.drawWeb(g: WebGeometry, pr: FloatArray, area: androidx.compose.ui.geometry.Size, since: Float, sel: Int, reveal: Float, tm: TextMeasurer) {
    val L = g.L
    val dp = density
    // The wave: each new word sweeps from the first layer to the last in ~0.45 s, then the layers settle to their level.
    val head = since / .45f * (L + 3) - 1.5f
    fun wave(l: Int): Float { val d = l - head; return if (since > 1.4f) 0f else exp(-d * d / 3f) }
    val shown = (reveal * L).coerceIn(0f, L.toFloat())

    // Spine: the residual stream through the ring centres, thicker where the running state is larger.
    for (l in 0 until L - 1) {
        if (l + 1 > shown) break
        val a = g.ringCenter(l); val b = g.ringCenter(l + 1)
        val w = 1.2f + 2.6f * (if (g.hasTrace) g.resid[l] else .3f)
        val glow = wave(l)
        drawLine(WebInk.Spine.copy(alpha = .10f + .18f * glow), a, b, (w + 6f) * dp, StrokeCap.Round, blendMode = BlendMode.Plus)
        drawLine(WebInk.Spine.copy(alpha = .35f + .5f * glow), a, b, w * dp * .5f, StrokeCap.Round)
    }

    // Rings
    val pts = ArrayList<Offset>(WebGeometry.RING + 1)
    for (l in 0 until L) {
        if (l + .999f > shown + 1f) break
        val appear = (shown - l).coerceIn(0f, 1f)
        pts.clear()
        var depth = 0f
        for (i in 0..WebGeometry.RING) { val o = ((l * WebGeometry.RING) + (i % WebGeometry.RING)) * 3; pts += Offset(pr[o], pr[o + 1]); depth += pr[o + 2] }
        depth /= (WebGeometry.RING + 1)
        val fog = ((depth - .75f) / .6f).coerceIn(.25f, 1f)
        val base = WebInk.kind(g.kinds.getOrElse(l) { 0 })
        val act = if (g.hasTrace) g.activity[l] else .25f
        val wv = wave(l)
        val selected = l == sel
        val a = ((.10f + .55f * act + .45f * wv + if (selected) .45f else 0f) * fog * appear).coerceIn(0f, 1f)
        val col = mix(base, Color.White, (wv * .5f + if (selected) .3f else 0f).coerceAtMost(.7f))
        drawPoints(pts, PointMode.Polygon, col.copy(alpha = a * .35f), strokeWidth = (5f + 6f * wv) * dp * depth, cap = StrokeCap.Round, blendMode = BlendMode.Plus)
        drawPoints(pts, PointMode.Polygon, col.copy(alpha = a), strokeWidth = (if (selected) 2.2f else 1.2f) * dp * depth, cap = StrokeCap.Round)
        // Gold halo: this layer pushed the chosen word (direct logit attribution), size by how much.
        if (g.hasTrace && g.dla[l] > .35f) {
            val c = g.ringCenter(l)
            val rr = hypot(pts[0].x - c.x, pts[0].y - c.y).coerceAtLeast(hypot(pts[16].x - c.x, pts[16].y - c.y))
            drawCircle(Brush.radialGradient(listOf(WebInk.Gold.copy(alpha = .30f * g.dla[l] * fog * appear), Color.Transparent), c, rr * 1.25f), rr * 1.25f, c, blendMode = BlendMode.Plus)
        }
    }

    // Ambient structure dots (fixed, dim): so the rings read as made of units, not lines.
    val amb = ArrayList<Offset>(L * WebGeometry.AMBIENT)
    for (l in 0 until min(L, shown.toInt() + 1)) for (i in 0 until WebGeometry.AMBIENT) {
        val o = (l * WebGeometry.RING + (i * WebGeometry.RING / WebGeometry.AMBIENT)) * 3
        val c = g.ringCenter(l)
        val f = .55f + .4f * hash01(l * 97 + i, 3)
        amb += Offset(c.x + (pr[o] - c.x) * f, c.y + (pr[o + 1] - c.y) * f)
    }
    drawPoints(amb, PointMode.Points, Color.White.copy(alpha = .16f), strokeWidth = 1.7f * dp, cap = StrokeCap.Round)

    // Active neurons: spoke to the spine, soft glow, bright core.
    if (g.hasTrace) {
        val k = g.nL.size / L
        for (i in g.nL.indices) {
            val l = g.nL[i]
            if (l + 1 > shown) continue
            val s = g.nS[i]; if (s < .06f) continue
            val p = g.node(i); val c = g.ringCenter(l)
            val wv = wave(l)
            val inten = (s * (.55f + .45f * g.activity[l]) + wv * .6f * s).coerceIn(0f, 1f)
            val base = if (g.nNeg[i]) WebInk.Neg else WebInk.kind(g.kinds[l])
            val col = mix(base, Color.White, (.25f + .5f * wv).coerceAtMost(.8f))
            if (j(i, k) < 10) drawLine(col.copy(alpha = .10f + .28f * inten), p, c, .8f * dp, StrokeCap.Round, blendMode = BlendMode.Plus)
            val r = (1.6f + 3.6f * s) * dp
            drawCircle(col.copy(alpha = .22f * inten), r * 3.2f, p, blendMode = BlendMode.Plus)
            drawCircle(col.copy(alpha = (.55f + .45f * inten)), r * .62f, p)
        }
    }

    // The signal: a bright bead running down the spine with each new word.
    if (since < 1.2f && L > 1) {
        val pos = head.coerceIn(0f, (L - 1).toFloat())
        val l0 = pos.toInt().coerceAtMost(L - 2); val fr = pos - l0
        val a = g.ringCenter(l0); val b = g.ringCenter(l0 + 1)
        val p = Offset(a.x + (b.x - a.x) * fr, a.y + (b.y - a.y) * fr)
        val fade = (1.2f - since).coerceIn(0f, 1f)
        drawCircle(Brush.radialGradient(listOf(Color.White.copy(alpha = .9f * fade), WebInk.Gold.copy(alpha = .35f * fade), Color.Transparent), p, 22 * dp), 22 * dp, p, blendMode = BlendMode.Plus)
    }

    // End labels
    if (L > 1 && shown >= 1f) {
        val st = TextStyle(fontFamily = Type.Mono, fontSize = 10.sp, color = Fold.Ink3, letterSpacing = 1.sp)
        val first = g.ringCenter(0); val last = g.ringCenter(L - 1)
        val r0 = tm.measure("LAYER 1", st)
        drawText(r0, topLeft = Offset(first.x - r0.size.width / 2, (first.y + hypot(pr[0] - first.x, pr[1] - first.y) + 8 * dp).coerceAtMost(area.height - r0.size.height - 2)))
        if (shown >= L) {
            val r1 = tm.measure("LAYER $L", st)
            val o = ((L - 1) * WebGeometry.RING) * 3
            drawText(r1, topLeft = Offset(last.x - r1.size.width / 2, (last.y + hypot(pr[o] - last.x, pr[o + 1] - last.y) + 8 * dp).coerceAtMost(area.height - r1.size.height - 2)))
        }
    }
}

private fun j(i: Int, k: Int) = if (k <= 0) 0 else i % k

/**
 * Attention threads: the words before the new one along the bottom, and an arc from each to the new word, as bright as
 * the attention weight (mean over heads, then over the full-attention layers, or the picked layer when it is one).
 */
private fun DrawScope.drawThreads(tr: TokenTrace, sel: Int, origin: Offset, sz: androidx.compose.ui.geometry.Size, since: Float, tm: TextMeasurer) {
    val dp = density
    val layers = if (sel in 0 until tr.layers && tr.kinds[sel] == 0) listOf(sel) else (0 until tr.layers).filter { tr.kinds[it] == 0 }
    if (layers.isEmpty()) {
        val st = TextStyle(fontFamily = Type.Sans, fontSize = 12.sp, color = Fold.Ink3)
        val r = tm.measure("Linear-attention layer: no per-word attention weights to show.", st)
        drawText(r, topLeft = Offset(origin.x + (sz.width - r.size.width) / 2, origin.y + sz.height / 2))
        return
    }
    val w = FloatArray(tr.w)
    for (l in layers) for (i in 0 until tr.w) w[i] += tr.attnAt(l, i)
    for (i in 0 until tr.w) w[i] /= layers.size
    val wmax = w.max().coerceAtLeast(1e-6f)
    val word = TextStyle(fontFamily = Type.Sans, fontSize = 12.sp, fontWeight = FontWeight(500), color = Fold.Ink2)
    val out = TextStyle(fontFamily = Type.Sans, fontSize = 13.sp, fontWeight = FontWeight(700), color = WebInk.Gold)
    val baseY = origin.y + sz.height - 20 * dp
    val outText = tm.measure(wordOf(tr.text).ifBlank { "·" }.take(18), out)
    val outX = origin.x + sz.width - outText.size.width - 14 * dp
    val target = Offset(outX + outText.size.width / 2f, baseY - 2 * dp)
    // Lay out earlier words right to left until the strip is full.
    var x = outX - 22 * dp
    val placed = ArrayList<Triple<Int, Float, Int>>()   // index, centre x, width
    var i = tr.w - 1
    while (i >= 0 && x > origin.x + 10 * dp) {
        val s = tr.window[i]
        if (s.isNotEmpty() || i == tr.w - 1) {
            val r = tm.measure(wordOf(s).ifBlank { "·" }.take(14), word)
            if (x - r.size.width < origin.x + 6 * dp) break
            placed += Triple(i, x - r.size.width / 2f, r.size.width)
            x -= r.size.width + 10 * dp
        }
        i--
    }
    val grow = (since / .5f).coerceIn(0f, 1f)
    for ((idx, cx, _) in placed) {
        val v = w[idx] / wmax
        if (v < .03f) continue
        val from = Offset(cx, baseY - 4 * dp)
        val h = (sz.height - 34 * dp) * (.35f + .65f * min(1f, abs(target.x - from.x) / (sz.width * .6f)))
        val path = Path().apply { moveTo(from.x, from.y); cubicTo(from.x, from.y - h, target.x, target.y - h, target.x, target.y) }
        val a = (.15f + .85f * v) * grow
        drawPath(path, Brush.horizontalGradient(listOf(WebInk.Attn.copy(alpha = a), WebInk.Gold.copy(alpha = a)), from.x, target.x),
            style = Stroke((1f + 5f * v) * dp * 2.2f, cap = StrokeCap.Round), alpha = .25f, blendMode = BlendMode.Plus)
        drawPath(path, Brush.horizontalGradient(listOf(WebInk.Attn.copy(alpha = a), WebInk.Gold.copy(alpha = a)), from.x, target.x),
            style = Stroke((.8f + 2.4f * v) * dp, cap = StrokeCap.Round))
    }
    for ((idx, cx, wd) in placed) {
        val v = w[idx] / wmax
        val r = tm.measure(wordOf(tr.window[idx]).ifBlank { "·" }.take(14), word.copy(color = mix(Fold.Ink3, Color.White, v)))
        drawText(r, topLeft = Offset(cx - wd / 2f, baseY))
    }
    drawText(outText, topLeft = Offset(outX, baseY - 1 * dp))
}

/** Shows spaces and line breaks in a token as visible marks. */
fun wordOf(s: String) = s.replace("\n", "↵").replace("\t", " ").trim().ifEmpty { if (s.isEmpty()) "" else "␣" }
