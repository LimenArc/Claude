package dev.gpt2interp

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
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
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** What a tap or long press on the web picked. */
sealed class WebPick {
    data class Layer(val layer: Int) : WebPick()
    data class Neuron(val layer: Int, val slot: Int) : WebPick()
    data class Head(val layer: Int, val head: Int) : WebPick()
}

/** A steering push shown on the web: the layer it is added at and what it pushes. */
data class WebSteer(val layer: Int, val label: String, val strength: Float)

private fun hash01(x: Int, salt: Int): Float {
    var h = x * 374761393 + salt * 668265263
    h = (h xor (h ushr 13)) * 1274126177
    h = h xor (h ushr 16)
    return (h and 0x7fffffff) / 2147483647f
}

/**
 * Camera: drag turns it, pinch zooms, two fingers twist. Left alone it drifts slowly. With a [focus] layer it flies to
 * that layer and looks straight down its ring, so the attention heads can be picked one by one.
 */
class WebCamera {
    var yaw by mutableFloatStateOf(-0.62f)
    var pitch by mutableFloatStateOf(0.30f)
    var roll by mutableFloatStateOf(0f)
    var zoom by mutableFloatStateOf(1f)
    /** World x the camera looks at (0 = the middle of the model). */
    var cx by mutableFloatStateOf(0f)
    /** Layer the camera has flown to, or -1. */
    var focus by mutableIntStateOf(-1)
    var touchedAt = 0L
    fun fly(layer: Int) { focus = layer; touchedAt = 0L }
    fun home() { focus = -1; touchedAt = 0L }
}

/**
 * The live neural web. Each layer of the model is a ring of light along a spine (the residual stream that carries the
 * word through the model, input on the left, the next word on the right). Violet rings are full-attention layers, cyan
 * rings are linear-attention (Gated DeltaNet) layers. Light keeps flowing down the spine, faster and brighter while the
 * model writes; how bright each stretch is follows the real size of the running state there. The bright dots on a ring
 * are the MLP neurons that fired hardest for this word; the strongest ones throw off sparks. Gold halos mark the layers
 * that pushed this word the most (direct logit attribution). Small diamonds around a violet ring are its attention
 * heads, lit by how sharply each one focused. Knocked-out parts go dark; a steering push glows orange where it enters.
 * Under it, threads run from earlier words to the new word, with beads flowing along them as strong as the attention.
 * Everything comes from [trace], the engine's record of this word; without one, only the architecture is drawn.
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
    heads: Int = 0,
    selectedHead: Int = -1,
    knocked: Map<Int, Int> = emptyMap(),          // layer -> bits (1 attention, 2 MLP)
    knockedHeads: Set<Long> = emptySet(),          // layer.toLong() shl 32 or head
    steer: List<WebSteer> = emptyList(),
    busy: Boolean = false,
    onPick: (WebPick?) -> Unit = {},
    onLongPress: (WebPick?) -> Unit = {},
) {
    val L = kinds.size.coerceAtLeast(1)
    var frameNs by remember { mutableLongStateOf(0L) }
    var pulseAt by remember { mutableLongStateOf(0L) }
    val busyNow by rememberUpdatedState(busy)
    // Flow phase advances with time; faster while the model is writing.
    var flow by remember { mutableFloatStateOf(0f) }
    LaunchedEffect(L) {
        var last = 0L
        while (true) withFrameNanos { t ->
            val dt = if (last == 0L) 0f else ((t - last) / 1e9f).coerceAtMost(.05f)
            last = t; frameNs = t
            flow += dt * (if (busyNow) 1.0f else .28f)
            val idle = System.currentTimeMillis() - camera.touchedAt > 2500
            val k = 1f - exp(-dt * 4.5f)
            val f = camera.focus
            if (f in 0 until L) {
                camera.cx += (WebGeometry.ringXOf(f, L) - camera.cx) * k
                if (idle) { camera.yaw += (-1.32f - camera.yaw) * k; camera.pitch += (.12f - camera.pitch) * k; camera.roll += (0f - camera.roll) * k }
                if (camera.touchedAt == 0L) camera.zoom += (2.4f - camera.zoom) * k
            } else {
                camera.cx += (0f - camera.cx) * k
                if (camera.touchedAt == 0L) camera.zoom += (1f - camera.zoom) * k
                // Idle at home: sway around the side view, never drift to looking down the spine (rings stack and wash out).
                if (idle) {
                    val ty = -0.62f + .42f * sin((System.currentTimeMillis() % 28560L) * (2f * PI.toFloat() / 28560f))
                    val dy = atan2(sin(ty - camera.yaw), cos(ty - camera.yaw))
                    camera.yaw += dy * k * .5f; camera.pitch += (.30f - camera.pitch) * k * .5f; camera.roll += (0f - camera.roll) * k * .5f
                }
            }
        }
    }
    LaunchedEffect(pulse) { pulseAt = frameNs }
    val measurer = rememberTextMeasurer(96)

    val nH = trace?.nHeads?.takeIf { it > 0 } ?: heads
    val geo = remember(trace, L, nH) { WebGeometry.build(kinds, trace, nH) }
    val geoNow by rememberUpdatedState(geo)
    val proj = remember(L) { FloatArray(L * WebGeometry.RING * 3) }
    val onPickNow by rememberUpdatedState(onPick)
    val onLongNow by rememberUpdatedState(onLongPress)

    Canvas(modifier
        .pointerInput(L) {
            detectTransformGestures { _, pan, zoom, rot ->
                camera.touchedAt = System.currentTimeMillis()
                camera.yaw += pan.x / size.width * 3.2f
                camera.pitch = (camera.pitch + pan.y / size.height * 2.4f).coerceIn(-1.3f, 1.3f)
                camera.zoom = (camera.zoom * zoom).coerceIn(.55f, 4.5f)
                camera.roll += rot * (PI.toFloat() / 180f)
                // Pinch far into a layer: fly to the one nearest the middle of the screen. Pinch back out: go home.
                if (zoom > 1f && camera.zoom > 2.1f && camera.focus < 0) geoNow.nearestToCentre(Offset(size.width / 2f, size.height / 2f))?.let { camera.focus = it }
                if (zoom < 1f && camera.zoom < 1.35f && camera.focus >= 0) camera.focus = -1
            }
        }
        .pointerInput(L, trace) {
            detectTapGestures(
                onTap = { pos -> onPickNow(geoNow.lastHit(pos, 26f * density, camera.focus)) },
                onDoubleTap = { pos ->
                    val hit = geoNow.lastHit(pos, 30f * density, camera.focus)
                    val l = when (hit) { is WebPick.Layer -> hit.layer; is WebPick.Neuron -> hit.layer; is WebPick.Head -> hit.layer; null -> -1 }
                    if (camera.focus >= 0 && (l < 0 || l == camera.focus)) camera.home() else if (l >= 0) camera.fly(l)
                },
                onLongPress = { pos -> onLongNow(geoNow.lastHit(pos, 30f * density, camera.focus)) },
            )
        }
    ) {
        val t = frameNs / 1e9f
        val since = if (pulseAt == 0L) 10f else (frameNs - pulseAt) / 1e9f
        val strip = if (showThreads && trace != null && size.height > 260f) min(size.height * .26f, 104 * density) else 0f
        val area = androidx.compose.ui.geometry.Size(size.width, size.height - strip)
        geo.project(camera, area, proj)
        drawWeb(geo, proj, area, since, selectedLayer, reveal, measurer, t, flow, camera.focus, selectedHead, knocked, knockedHeads, steer)
        if (strip > 0f) drawThreads(trace!!, selectedLayer, selectedHead, Offset(0f, size.height - strip), androidx.compose.ui.geometry.Size(size.width, strip), since, measurer, flow)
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
    /** attention heads per full-attention layer, and how sharply each focused (0..1) per layer x head */
    val H: Int, val headSharp: FloatArray,
) {
    companion object {
        const val RING = 64
        const val AMBIENT = 40
        const val LEN = 10f
        const val R = 2.5f
        const val CAM = 15f
        fun ringXOf(l: Int, L: Int) = if (L <= 1) 0f else -LEN / 2 + LEN * l / (L - 1)

        fun build(kinds: IntArray, tr: TokenTrace?, heads: Int): WebGeometry {
            val L = kinds.size.coerceAtLeast(1)
            val act = FloatArray(L); val dla = FloatArray(L); val res = FloatArray(L)
            val H = heads.coerceIn(0, 64)
            val sharp = FloatArray(L * max(H, 1))
            if (tr == null || tr.layers != L) {
                return WebGeometry(L, kinds, act, dla, res, IntArray(0), FloatArray(0), FloatArray(0), FloatArray(0), BooleanArray(0), false, H, sharp)
            }
            // What each layer added (attention/mixer + MLP), on a log scale so early and late layers are both visible.
            val add = FloatArray(L) { ln(1f + tr.mixer[it] + tr.mlp[it]) }
            val amax = add.max().coerceAtLeast(1e-6f)
            for (l in 0 until L) act[l] = add[l] / amax
            val rmax = tr.resid.max().coerceAtLeast(1e-6f)
            for (l in 0 until L) res[l] = tr.resid[l] / rmax
            var dmax = 1e-6f; for (l in 0 until L) dmax = max(dmax, abs(tr.dla[l]))
            for (l in 0 until L) dla[l] = tr.dla[l] / dmax
            if (tr.heads != null && H > 0) for (l in 0 until L) if (kinds[l] == 0) for (h in 0 until H) sharp[l * H + h] = sqrt(tr.headTop(l, h).second)
            // Neurons: strength relative to the strongest neuron anywhere in this word (sqrt so mid values still show).
            var gmax = 1e-6f; for (i in tr.acts.indices) gmax = max(gmax, abs(tr.acts[i]))
            val n = tr.layers * tr.k
            val nL = IntArray(n); val nA = FloatArray(n); val nR = FloatArray(n); val nS = FloatArray(n); val nNeg = BooleanArray(n)
            for (l in 0 until L) for (j in 0 until tr.k) {
                val i = l * tr.k + j; val id = tr.neurons[i]
                nL[i] = l; nA[i] = hash01(id, 7) * 2f * PI.toFloat(); nR[i] = .62f + .33f * hash01(id, 13)
                nS[i] = sqrt(abs(tr.acts[i]) / gmax); nNeg[i] = tr.acts[i] < 0f
            }
            return WebGeometry(L, kinds, act, dla, res, nL, nA, nR, nS, nNeg, true, H, sharp)
        }
    }

    private val ringX = FloatArray(L) { ringXOf(it, L) }
    // screen positions from the last frame
    private val ringCx = FloatArray(L); private val ringCy = FloatArray(L); private val ringRad = FloatArray(L)
    private val nodeSx = FloatArray(nL.size); private val nodeSy = FloatArray(nL.size)
    private val headSx = FloatArray(L * max(H, 1)); private val headSy = FloatArray(L * max(H, 1)); private val headD = FloatArray(L * max(H, 1))
    val depthOf = FloatArray(L)
    private val tmp = FloatArray(3)
    private var c0 = 1f; private var s0 = 0f; private var cp = 1f; private var sp = 0f; private var cr = 1f; private var sr = 0f
    private var fs = 1f; private var ox = 0f; private var oy = 0f; private var camX = 0f
    var hasProj = false; private set

    private fun put(x: Float, y: Float, z: Float, dst: FloatArray, at: Int) {
        val xx = x - camX
        val x1 = xx * c0 - z * s0; val z1 = xx * s0 + z * c0
        val y2 = y * cp - z1 * sp; val z2 = y * sp + z1 * cp
        val zz = max(CAM + z2, .8f)
        val k = fs / zz
        val px = x1 * k; val py = -y2 * k
        dst[at] = ox + px * cr - py * sr; dst[at + 1] = oy + px * sr + py * cr; dst[at + 2] = CAM / zz
    }
    /** World point to screen (valid until the next call). */
    fun screen(x: Float, y: Float, z: Float): FloatArray { put(x, y, z, tmp, 0); return tmp }

    /** Rotates and projects every ring point into [out] (x, y, depth weight) and remembers ring centres, nodes and heads. */
    fun project(cam: WebCamera, area: androidx.compose.ui.geometry.Size, out: FloatArray) {
        c0 = cos(cam.yaw); s0 = sin(cam.yaw); cp = cos(cam.pitch); sp = sin(cam.pitch); cr = cos(cam.roll); sr = sin(cam.roll)
        fs = min(area.width * .86f * CAM / (LEN + 2f), area.height * .80f * CAM / (2 * R + 1.4f)) * cam.zoom
        ox = area.width / 2; oy = area.height / 2; camX = cam.cx
        for (l in 0 until L) {
            for (i in 0 until RING) {
                val a = 2f * PI.toFloat() * i / RING
                put(ringX[l], R * cos(a), R * sin(a), out, (l * RING + i) * 3)
            }
            put(ringX[l], 0f, 0f, tmp, 0); ringCx[l] = tmp[0]; ringCy[l] = tmp[1]; depthOf[l] = tmp[2]
            var rr = 0f; for (i in 0 until RING step 8) { val o = (l * RING + i) * 3; rr = max(rr, hypot(out[o] - ringCx[l], out[o + 1] - ringCy[l])) }
            ringRad[l] = rr
            if (H > 0 && kinds[l] == 0) for (h in 0 until H) {
                val a = headAngle(h)
                put(ringX[l], R * 1.13f * cos(a), R * 1.13f * sin(a), tmp, 0)
                headSx[l * H + h] = tmp[0]; headSy[l * H + h] = tmp[1]; headD[l * H + h] = tmp[2]
            }
        }
        for (i in nL.indices) {
            val r = R * nR[i]
            put(ringX[nL[i]], r * cos(nA[i]), r * sin(nA[i]), tmp, 0); nodeSx[i] = tmp[0]; nodeSy[i] = tmp[1]
        }
        lastProj = out; hasProj = true
    }

    fun headAngle(h: Int) = 2f * PI.toFloat() * (h + .5f) / max(H, 1) - PI.toFloat() / 2
    var lastProj: FloatArray? = null; private set
    fun ringCenter(l: Int) = Offset(ringCx[l], ringCy[l])
    fun ringRadius(l: Int) = ringRad[l]
    fun node(i: Int) = Offset(nodeSx[i], nodeSy[i])
    fun head(l: Int, h: Int) = Offset(headSx[l * H + h], headSy[l * H + h])
    fun headDepth(l: Int, h: Int) = headD[l * H + h]
    fun ringXAt(l: Int) = ringX[l]

    fun nearestToCentre(p: Offset): Int? {
        if (!hasProj) return null
        var b = -1; var bd = Float.MAX_VALUE
        for (l in 0 until L) { val d = hypot(ringCx[l] - p.x, ringCy[l] - p.y); if (d < bd) { bd = d; b = l } }
        return b.takeIf { it >= 0 }
    }

    /** What is under a finger: a head of the focused layer, an active neuron, the nearest ring, else nothing. */
    fun lastHit(p: Offset, slop: Float, focus: Int): WebPick? {
        if (H > 0) {
            var bl = -1; var bh = -1; var bd = slop * (if (focus >= 0) 1.4f else .8f)
            val ls = if (focus in 0 until L) listOf(focus) else (0 until L).toList()
            for (l in ls) if (kinds[l] == 0) for (h in 0 until H) {
                val d = hypot(headSx[l * H + h] - p.x, headSy[l * H + h] - p.y); if (d < bd) { bd = d; bl = l; bh = h }
            }
            if (bl >= 0) return WebPick.Head(bl, bh)
        }
        var best = -1; var bd = slop
        for (i in nL.indices) if (nS[i] > .15f && (focus < 0 || nL[i] == focus)) { val d = hypot(nodeSx[i] - p.x, nodeSy[i] - p.y); if (d < bd) { bd = d; best = i } }
        if (best >= 0) return WebPick.Neuron(nL[best], best - nL[best] * (nL.size / L))
        val pr = lastProj ?: return null
        var bl = -1; var bdl = slop * 1.3f
        for (l in 0 until L) for (i in 0 until RING step 2) {
            val o = (l * RING + i) * 3
            val d = hypot(pr[o] - p.x, pr[o + 1] - p.y); if (d < bdl) { bdl = d; bl = l }
        }
        if (bl < 0 && focus in 0 until L && hypot(ringCx[focus] - p.x, ringCy[focus] - p.y) < ringRad[focus]) bl = focus
        return if (bl >= 0) WebPick.Layer(bl) else null
    }
}

private fun mix(a: Color, b: Color, f0: Float): Color { val f = if (f0.isNaN()) 0f else f0.coerceIn(0f, 1f); return Color(a.red + (b.red - a.red) * f, a.green + (b.green - a.green) * f, a.blue + (b.blue - a.blue) * f, 1f) }
/** Color() throws on an alpha outside 0..1, which a fly-in or a strong layer can push past; clamp instead. */
private fun Color.al(a: Float) = copy(alpha = if (a.isNaN()) 0f else a.coerceIn(0f, 1f))
private val Dead = Color(0xFF3A4256)
private val SteerInk = Color(0xFFFF9A3C)
private val KnockInk = Color(0xFFFF5470)

// Reused every frame (no allocation while animating).
private val ptsBuf = ArrayList<Offset>(WebGeometry.RING + 1)
private val ambBuf = ArrayList<Offset>(2048)
private val sparkBuf = Array(3) { ArrayList<Offset>(1024) }

private fun DrawScope.drawWeb(
    g: WebGeometry, pr: FloatArray, area: androidx.compose.ui.geometry.Size, since: Float, sel: Int, reveal: Float, tm: TextMeasurer,
    t: Float, flow: Float, focus: Int, selHead: Int, knocked: Map<Int, Int>, knockedHeads: Set<Long>, steer: List<WebSteer>,
) {
    val L = g.L
    val dp = density
    // The wave: each new word sweeps from the first layer to the last in ~0.45 s, then the layers settle to their level.
    val head = since / .45f * (L + 3) - 1.5f
    fun wave(l: Int): Float { val d = l - head; return if (since > 1.4f) 0f else exp(-d * d / 3f) }
    val shown = (reveal * L).coerceIn(0f, L.toFloat())
    fun dead(l: Int) = (knocked[l] ?: 0) == 3
    fun fogOf(l: Int) = ((g.depthOf[l] - .75f) / .6f).coerceIn(.22f, 1f) * (if (focus >= 0 && l != focus) .3f else 1f)

    // Bloom: a soft light pool behind the three busiest layers.
    if (g.hasTrace) {
        val top = (0 until L).sortedByDescending { g.activity[it] + max(0f, g.dla[it]) * .6f }.take(3)
        for (l in top) {
            if (l + 1 > shown) continue
            val c = g.ringCenter(l); val rr = g.ringRadius(l) * 2.1f
            val col = if (g.dla[l] > .35f) WebInk.Gold else WebInk.kind(g.kinds[l])
            val breathe = .8f + .2f * sin(t * 1.7f + l)
            drawCircle(Brush.radialGradient(listOf(col.al(.20f * breathe * fogOf(l)), Color.Transparent), c, rr), rr, c, blendMode = BlendMode.Plus)
        }
    }

    // Spine: the residual stream through the ring centres, thicker where the running state is larger.
    for (l in 0 until L - 1) {
        if (l + 1 > shown) break
        val a = g.ringCenter(l); val b = g.ringCenter(l + 1)
        val w = 1.2f + 2.6f * (if (g.hasTrace) g.resid[l] else .3f)
        val glow = wave(l)
        drawLine(WebInk.Spine.al(.10f + .18f * glow), a, b, (w + 6f) * dp, StrokeCap.Round, blendMode = BlendMode.Plus)
        drawLine(WebInk.Spine.al(.30f + .5f * glow), a, b, w * dp * .5f, StrokeCap.Round)
    }

    // Flow: beads of light travelling down the spine all the time; brighter where the running state is bigger.
    if (L > 1 && shown >= L - .01f) {
        val n = 46
        for (i in 0 until n) {
            val u = ((flow * .55f + i / n.toFloat() + hash01(i, 5) * .02f) % 1f)
            val pos = u * (L - 1)
            val l0 = pos.toInt().coerceAtMost(L - 2); val fr = pos - l0
            val a = g.ringCenter(l0); val b = g.ringCenter(l0 + 1)
            val p = Offset(a.x + (b.x - a.x) * fr, a.y + (b.y - a.y) * fr)
            val strength = if (g.hasTrace) .35f + .65f * (g.resid[l0] * (1 - fr) + g.resid[l0 + 1] * fr) else .35f
            val fade = sin(u * PI.toFloat()).coerceAtLeast(0f)
            val past = dead(l0) && fr > .5f
            val col = if (past) Dead else mix(WebInk.Spine, WebInk.Gold, u)
            val r = (2.2f + 2.6f * strength) * dp * g.depthOf[l0]
            drawCircle(col.al(.16f * strength * fade), r * 3f, p, blendMode = BlendMode.Plus)
            drawCircle(col.al((.45f + .5f * strength) * fade), r * .55f, p)
        }
    }

    // Rings
    for (l in 0 until L) {
        if (l + .999f > shown + 1f) break
        val appear = (shown - l).coerceIn(0f, 1f)
        ptsBuf.clear()
        var depth = 0f
        for (i in 0..WebGeometry.RING) { val o = ((l * WebGeometry.RING) + (i % WebGeometry.RING)) * 3; ptsBuf += Offset(pr[o], pr[o + 1]); depth += pr[o + 2] }
        depth /= (WebGeometry.RING + 1)
        val fog = fogOf(l)
        val kb = knocked[l] ?: 0
        val base = if (kb == 3) Dead else WebInk.kind(g.kinds.getOrElse(l) { 0 })
        val act = if (g.hasTrace) g.activity[l] else .25f
        val wv = wave(l)
        val selected = l == sel || l == focus
        val breathe = .85f + .15f * sin(t * 2.1f + l * .7f)
        val a = ((.10f + .55f * act * breathe + .45f * wv + if (selected) .45f else 0f) * fog * appear * (if (kb == 3) .5f else 1f)).coerceIn(0f, 1f)
        val col = mix(base, Color.White, (wv * .5f + if (selected) .3f else 0f).coerceAtMost(.7f))
        drawPoints(ptsBuf, PointMode.Polygon, col.al(a * .35f), strokeWidth = (5f + 6f * wv + 3f * act) * dp * depth, cap = StrokeCap.Round, blendMode = BlendMode.Plus)
        drawPoints(ptsBuf, PointMode.Polygon, col.al(a), strokeWidth = (if (selected) 2.2f else 1.2f) * dp * depth, cap = StrokeCap.Round,
            pathEffect = if (kb != 0) PathEffect.dashPathEffect(floatArrayOf(6f * dp, 5f * dp)) else null)
        // Gold halo: this layer pushed the chosen word (direct logit attribution), size by how much.
        if (g.hasTrace && g.dla[l] > .35f && kb != 3) {
            val c = g.ringCenter(l); val rr = g.ringRadius(l)
            drawCircle(Brush.radialGradient(listOf(WebInk.Gold.al(.30f * g.dla[l] * fog * appear), Color.Transparent), c, rr * 1.25f), rr * 1.25f, c, blendMode = BlendMode.Plus)
        }
        // Knocked out: a red cross through the ring's middle and a small label.
        if (kb != 0 && appear > .5f) {
            // The whole ring turns red and pulses slowly, so a switched-off layer reads from across the web.
            val pulse = .7f + .3f * sin(t * 2.4f + l)
            drawPoints(ptsBuf, PointMode.Polygon, KnockInk.al(.22f * pulse * fog), strokeWidth = 9f * dp * depth, cap = StrokeCap.Round, blendMode = BlendMode.Plus)
            drawPoints(ptsBuf, PointMode.Polygon, KnockInk.al(.85f * fog), strokeWidth = 1.8f * dp * depth, cap = StrokeCap.Round,
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f * dp, 5f * dp)))
            val c = g.ringCenter(l); val s = min(g.ringRadius(l) * .28f, 14 * dp)
            drawLine(KnockInk.al(.9f * fog), Offset(c.x - s, c.y - s), Offset(c.x + s, c.y + s), 2.2f * dp, StrokeCap.Round)
            drawLine(KnockInk.al(.9f * fog), Offset(c.x - s, c.y + s), Offset(c.x + s, c.y - s), 2.2f * dp, StrokeCap.Round)
            if (focus < 0 || focus == l) {
                val lab = tm.measure(when (kb) { 1 -> "LAYER ${l + 1} · ATTENTION OFF"; 2 -> "LAYER ${l + 1} · MLP OFF"; else -> "LAYER ${l + 1} OFF" }, TextStyle(fontFamily = Type.Mono, fontSize = 11.sp, fontWeight = FontWeight(700), color = KnockInk))
                drawText(lab, topLeft = Offset(c.x - lab.size.width / 2, c.y - g.ringRadius(l) - lab.size.height - 3 * dp))
            }
        }
    }

    // Steering: the push enters at its layer as orange waves rolling out of the ring.
    for ((i, st) in steer.withIndex()) {
        val l = st.layer.coerceIn(0, max(0, L - 1))
        if (l + 1 > shown) continue
        val c = g.ringCenter(l); val rr = g.ringRadius(l)
        for (k in 0 until 3) {
            val f = ((t * .6f + k / 3f + i * .17f) % 1f)
            drawCircle(SteerInk.al((1f - f) * .55f * min(1f, abs(st.strength) + .2f)), rr * (1f + .45f * f), c, style = Stroke((2.4f - 1.6f * f) * dp))
        }
        if (i == 0) {
            val txt = steer.joinToString("  ") { "${it.label} ${if (it.strength >= 0) "+" else "−"}${"%.1f".format(abs(it.strength))}" }
            val lab = tm.measure("steering: $txt", TextStyle(fontFamily = Type.Mono, fontSize = 10.sp, color = SteerInk, fontWeight = FontWeight(600)))
            drawText(lab, topLeft = Offset((c.x - lab.size.width / 2).coerceIn(4 * dp, max(4 * dp, area.width - lab.size.width - 4 * dp)), (c.y - rr * 1.5f - lab.size.height).coerceAtLeast(2 * dp)))
        }
    }

    // Ambient structure dots (fixed, dim): so the rings read as made of units, not lines.
    ambBuf.clear()
    for (l in 0 until min(L, shown.toInt() + 1)) for (i in 0 until WebGeometry.AMBIENT) {
        val o = (l * WebGeometry.RING + (i * WebGeometry.RING / WebGeometry.AMBIENT)) * 3
        val c = g.ringCenter(l)
        val f = .55f + .4f * hash01(l * 97 + i, 3)
        ambBuf += Offset(c.x + (pr[o] - c.x) * f, c.y + (pr[o + 1] - c.y) * f)
    }
    drawPoints(ambBuf, PointMode.Points, Color.White.al(.14f), strokeWidth = 1.7f * dp, cap = StrokeCap.Round)

    // Attention heads: small diamonds around each full-attention ring, lit by how sharply that head focused.
    if (g.H > 0) for (l in 0 until L) {
        if (g.kinds[l] != 0 || l + 1 > shown) continue
        val fog = fogOf(l)
        val big = l == focus || l == sel
        for (h in 0 until g.H) {
            val p = g.head(l, h)
            val off = knockedHeads.contains((l.toLong() shl 32) or h.toLong()) || (knocked[l] ?: 0) and 1 != 0
            val s = if (g.hasTrace) g.headSharp[l * g.H + h] else .2f
            val chosen = big && h == selHead
            val col = if (off) KnockInk else mix(WebInk.Attn, Color.White, s * .6f)
            val r = (if (big) 4.5f else 2.2f) * dp * g.headDepth(l, h) * (if (chosen) 1.5f else 1f)
            val a = ((if (big) .55f else .25f) + .45f * s) * fog
            if (!off) drawCircle(col.al(a * .35f * (.6f + .4f * sin(t * 3f + h))), r * 2.6f, p, blendMode = BlendMode.Plus)
            val d = Path().apply { moveTo(p.x, p.y - r); lineTo(p.x + r, p.y); lineTo(p.x, p.y + r); lineTo(p.x - r, p.y); close() }
            drawPath(d, col.al(a), style = if (off) Stroke(1.4f * dp) else androidx.compose.ui.graphics.drawscope.Fill)
            if (chosen) drawCircle(Color.White.al(.9f), r * 1.9f, p, style = Stroke(1.4f * dp))
            if (big && (g.H <= 24 || h % 2 == 0)) {
                val lab = tm.measure("${h + 1}", TextStyle(fontFamily = Type.Mono, fontSize = 9.sp, color = if (off) KnockInk else Fold.Ink2))
                val c = g.ringCenter(l); val dx = p.x - c.x; val dy = p.y - c.y; val dl = max(1f, hypot(dx, dy))
                drawText(lab, topLeft = Offset(p.x + dx / dl * 12 * dp - lab.size.width / 2, p.y + dy / dl * 12 * dp - lab.size.height / 2))
            }
        }
    }

    // Active neurons: spoke to the spine, soft glow, bright core; the strongest throw off sparks.
    if (g.hasTrace) {
        val k = g.nL.size / L
        for (b in sparkBuf) b.clear()
        for (i in g.nL.indices) {
            val l = g.nL[i]
            if (l + 1 > shown) continue
            val s = g.nS[i]; if (s < .06f) continue
            val dead = (knocked[l] ?: 0) and 2 != 0
            val p = g.node(i); val c = g.ringCenter(l)
            val wv = wave(l)
            val inten = ((s * (.55f + .45f * g.activity[l]) + wv * .6f * s) * (if (dead) .25f else 1f)).coerceIn(0f, 1f)
            val base = if (dead) Dead else if (g.nNeg[i]) WebInk.Neg else WebInk.kind(g.kinds[l])
            val col = mix(base, Color.White, (.25f + .5f * wv).coerceAtMost(.8f))
            if (j(i, k) < 10) drawLine(col.al(.10f + .28f * inten), p, c, .8f * dp, StrokeCap.Round, blendMode = BlendMode.Plus)
            val tw = .85f + .15f * sin(t * 5f + i)
            val r = (1.6f + 3.6f * s) * dp
            drawCircle(col.al(.22f * inten * tw), r * 3.2f, p, blendMode = BlendMode.Plus)
            drawCircle(col.al((.55f + .45f * inten)), r * .62f, p)
            // Sparks: drift outward from the neuron and fade, more of them the harder it fired.
            if (!dead && s > .45f && j(i, k) < 6) {
                val dx = p.x - c.x; val dy = p.y - c.y; val dl = max(1f, hypot(dx, dy))
                val nSp = if (s > .75f) 3 else 2
                for (q in 0 until nSp) {
                    val f = ((t * (.7f + .5f * hash01(i, q)) + hash01(i * 3 + q, 11)) % 1f)
                    val jit = (hash01(i * 7 + q, 2) - .5f) * .9f
                    val ux = dx / dl; val uy = dy / dl
                    val dist = f * 26 * dp * (.6f + s)
                    sparkBuf[if (g.nNeg[i]) 2 else if (g.kinds[l] == 0) 0 else 1] += Offset(p.x + (ux - uy * jit) * dist, p.y + (uy + ux * jit) * dist)
                }
            }
        }
        val sc = listOf(WebInk.Attn, WebInk.Linear, WebInk.Neg)
        for (b in 0 until 3) if (sparkBuf[b].isNotEmpty()) {
            drawPoints(sparkBuf[b], PointMode.Points, mix(sc[b], Color.White, .5f).al(.55f), strokeWidth = 2.2f * dp, cap = StrokeCap.Round, blendMode = BlendMode.Plus)
        }
    }

    // The signal: a bright bead running down the spine with each new word.
    if (since < 1.2f && L > 1) {
        val pos = head.coerceIn(0f, (L - 1).toFloat())
        val l0 = pos.toInt().coerceAtMost(L - 2); val fr = pos - l0
        val a = g.ringCenter(l0); val b = g.ringCenter(l0 + 1)
        val p = Offset(a.x + (b.x - a.x) * fr, a.y + (b.y - a.y) * fr)
        val fade = (1.2f - since).coerceIn(0f, 1f)
        drawCircle(Brush.radialGradient(listOf(Color.White.al(.9f * fade), WebInk.Gold.al(.35f * fade), Color.Transparent), p, 26 * dp), 26 * dp, p, blendMode = BlendMode.Plus)
    }

    // Labels: the two ends, and the layer the camera flew to.
    if (L > 1 && shown >= 1f) {
        val st = TextStyle(fontFamily = Type.Mono, fontSize = 10.sp, color = Fold.Ink3, letterSpacing = 1.sp)
        fun under(l: Int, text: String, style: TextStyle = st) {
            // Wraps on a narrow screen (the Fold's cover) rather than running off it.
            val c = g.ringCenter(l); val r = tm.measure(text, style, constraints = androidx.compose.ui.unit.Constraints(maxWidth = max(1, (area.width - 8f).toInt())))
            val x = (c.x - r.size.width / 2).coerceIn(2f, max(2f, area.width - r.size.width - 2f))
            drawText(r, topLeft = Offset(x, (c.y + g.ringRadius(l) + 8 * dp).coerceAtMost(area.height - r.size.height - 2)))
        }
        if (focus in 0 until L) {
            under(focus, "LAYER ${focus + 1} · " + (if (g.kinds[focus] == 0) "${g.H} attention heads · tap one" else "linear attention · no separate heads") + " · double-tap to go back",
                st.copy(color = WebInk.kind(g.kinds[focus])))
        } else {
            under(0, "LAYER 1")
            if (shown >= L) under(L - 1, "LAYER $L")
        }
    }
}

private fun j(i: Int, k: Int) = if (k <= 0) 0 else i % k

/**
 * Attention threads: the words before the new one along the bottom, and an arc from each to the new word, as bright as
 * the attention weight (mean over heads, then over the full-attention layers; or the picked layer; or one picked head).
 * Beads flow along each arc toward the new word, more of them on the stronger arcs.
 */
private fun DrawScope.drawThreads(tr: TokenTrace, sel: Int, selHead: Int, origin: Offset, sz: androidx.compose.ui.geometry.Size, since: Float, tm: TextMeasurer, flow: Float) {
    val dp = density
    val layers = if (sel in 0 until tr.layers && tr.kinds[sel] == 0) listOf(sel) else (0 until tr.layers).filter { tr.kinds[it] == 0 }
    if (layers.isEmpty()) {
        val st = TextStyle(fontFamily = Type.Sans, fontSize = 12.sp, color = Fold.Ink3)
        val r = tm.measure("Linear-attention layer: no per-word attention weights to show.", st)
        drawText(r, topLeft = Offset(origin.x + (sz.width - r.size.width) / 2, origin.y + sz.height / 2))
        return
    }
    val oneHead = layers.size == 1 && selHead >= 0 && tr.heads != null && selHead < tr.nHeads
    val w = FloatArray(tr.w)
    if (oneHead) for (i in 0 until tr.w) w[i] = tr.headAt(layers[0], selHead, i)
    else {
        for (l in layers) for (i in 0 until tr.w) w[i] += tr.attnAt(l, i)
        for (i in 0 until tr.w) w[i] /= layers.size
    }
    val wmax = w.max().coerceAtLeast(1e-6f)
    val word = TextStyle(fontFamily = Type.Sans, fontSize = 12.sp, fontWeight = FontWeight(500), color = Fold.Ink2)
    val out = TextStyle(fontFamily = Type.Sans, fontSize = 13.sp, fontWeight = FontWeight(700), color = WebInk.Gold)
    val baseY = origin.y + sz.height - 20 * dp
    val title = when {
        oneHead -> "layer ${layers[0] + 1}, head ${selHead + 1}: where it looked"
        layers.size == 1 -> "layer ${layers[0] + 1}: where its heads looked (average)"
        else -> "where it looked (all attention layers)"
    }
    drawText(tm.measure(title, TextStyle(fontFamily = Type.Mono, fontSize = 9.sp, color = Fold.Ink3, letterSpacing = .5.sp)), topLeft = Offset(origin.x + 12 * dp, origin.y + 2 * dp))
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
        val h = (sz.height - 40 * dp) * (.35f + .65f * min(1f, abs(target.x - from.x) / (sz.width * .6f)))
        val c1 = Offset(from.x, from.y - h); val c2 = Offset(target.x, target.y - h)
        val path = Path().apply { moveTo(from.x, from.y); cubicTo(c1.x, c1.y, c2.x, c2.y, target.x, target.y) }
        val a = (.15f + .85f * v) * grow
        val brush = Brush.horizontalGradient(listOf(WebInk.Attn.al(a), WebInk.Gold.al(a)), from.x, target.x)
        drawPath(path, brush, style = Stroke((1f + 5f * v) * dp * 2.2f, cap = StrokeCap.Round), alpha = .25f, blendMode = BlendMode.Plus)
        drawPath(path, brush, style = Stroke((.8f + 2.4f * v) * dp, cap = StrokeCap.Round))
        // Beads flowing toward the new word.
        val nb = if (v > .6f) 3 else if (v > .25f) 2 else 1
        for (q in 0 until nb) {
            val u = ((flow * .9f + q / nb.toFloat() + idx * .137f) % 1f)
            val m = 1 - u
            val bx = m * m * m * from.x + 3 * m * m * u * c1.x + 3 * m * u * u * c2.x + u * u * u * target.x
            val by = m * m * m * from.y + 3 * m * m * u * c1.y + 3 * m * u * u * c2.y + u * u * u * target.y
            val bp = Offset(bx, by)
            val col = mix(WebInk.Attn, WebInk.Gold, u)
            drawCircle(col.al(.30f * v * grow), (3f + 4f * v) * dp, bp, blendMode = BlendMode.Plus)
            drawCircle(Color.White.al((.4f + .5f * v) * grow), (1f + 1.2f * v) * dp, bp)
        }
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
