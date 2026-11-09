package dev.gpt2interp

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlin.math.sqrt

// Each layer's 3072 neurons are drawn as a 64 x 48 block of dots; 12 blocks in a 4 x 3 grid.
private const val BW = 64
private const val BH = 48
private const val GAP = 4
private const val COLS = 4
private const val ROWS = 3
private const val IMG_W = COLS * BW + (COLS - 1) * GAP
private const val IMG_H = ROWS * BH + (ROWS - 1) * GAP
private const val SCALE = 2f  // activation that shows as white

private fun clamp01(x: Float) = if (x < 0f) 0f else if (x > 1f) 1f else x
private fun argb(r: Int, g: Int, b: Int) = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
private val DIM = argb(24, 24, 34)
private val OFF = argb(0, 230, 118)

/** Activation → colour: dark → red → yellow → white when firing, blue when slightly negative. */
private fun heat(v: Float): Int {
    if (v >= 0f) {
        val t = Math.pow(clamp01((v - 0.05f) / 1.5f).toDouble(), 0.6).toFloat()
        return argb((10 + 245 * clamp01(3 * t)).toInt(), (10 + 245 * clamp01(3 * t - 1)).toInt(), (16 + 239 * clamp01(3 * t - 2)).toInt())
    }
    val t = clamp01(-v / 0.17f)
    return argb(10, (10 + 8 * t).toInt(), (16 + 22 * t).toInt())
}

private fun brainBitmap(acts: List<FloatArray>, reveal: Int, ablated: Set<Int>, zoom: Int): ImageBitmap {
    if (zoom >= 0) {
        val px = IntArray(BW * BH) { n -> if (zoom * 3072 + n in ablated) OFF else heat(acts[zoom][n]) }
        return Bitmap.createBitmap(px, BW, BH, Bitmap.Config.ARGB_8888).asImageBitmap()
    }
    val px = IntArray(IMG_W * IMG_H)  // gaps stay transparent
    for (L in 0 until 12) {
        val x0 = (L % COLS) * (BW + GAP)
        val y0 = (L / COLS) * (BH + GAP)
        val a = acts[L]
        for (n in 0 until 3072) {
            px[(y0 + n / BW) * IMG_W + x0 + n % BW] = when {
                L * 3072 + n in ablated -> OFF
                L >= reveal -> DIM
                else -> heat(a[n])
            }
        }
    }
    return Bitmap.createBitmap(px, IMG_W, IMG_H, Bitmap.Config.ARGB_8888).asImageBitmap()
}

/**
 * The whole MLP as a picture. acts = 12 arrays of 3072 activations (one token).
 * zoom = -1 shows all layers (tap picks a layer); zoom = L shows one layer (tap picks a neuron).
 */
@Composable
fun BrainImage(acts: List<FloatArray>, reveal: Int, ablated: Set<Int>, zoom: Int, selected: Int, onTap: (Int, Int) -> Unit) {
    val img = remember(acts, reveal, ablated, zoom) { brainBitmap(acts, reveal, ablated, zoom) }
    val tm = rememberTextMeasurer()
    val w = if (zoom >= 0) BW else IMG_W
    val h = if (zoom >= 0) BH else IMG_H
    Canvas(
        Modifier.fillMaxWidth().aspectRatio(w.toFloat() / h).pointerInput(zoom) {
            detectTapGestures { off ->
                val s = size.width.toFloat() / w
                val x = (off.x / s).toInt()
                val y = (off.y / s).toInt()
                if (zoom >= 0) {
                    if (x in 0 until BW && y in 0 until BH) onTap(zoom, y * BW + x)
                } else {
                    val col = x / (BW + GAP)
                    val row = y / (BH + GAP)
                    val lx = x - col * (BW + GAP)
                    val ly = y - row * (BH + GAP)
                    if (col < COLS && row < ROWS && lx < BW && ly < BH) onTap(row * COLS + col, ly * BW + lx)
                }
            }
        },
    ) {
        val s = size.width / w
        drawImage(img, IntOffset.Zero, IntSize(w, h), IntOffset.Zero, IntSize(size.width.toInt(), size.height.toInt()),
            filterQuality = FilterQuality.None)
        val label = TextStyle(color = Color.White, fontSize = 11.sp, fontWeight = FontWeight.Bold, shadow = Shadow(Color.Black, blurRadius = 6f))
        if (zoom < 0) {
            for (L in 0 until 12) {
                drawText(tm, "L$L", topLeft = Offset((L % COLS) * (BW + GAP) * s + 4f, (L / COLS) * (BH + GAP) * s + 2f), style = label)
            }
        } else if (selected in 0 until 3072) {
            drawRect(Color.Cyan, Offset((selected % BW) * s, (selected / BW) * s), Size(s, s), style = Stroke(3f))
        }
    }
}

/** Internals → Brain: every neuron of the model for one token, with Play to sweep through the prompt. */
@Composable
fun BrainView(vm: AppViewModel, r: InternalsResult) {
    val n = r.ids.size
    val pos = if (vm.selPos in 0 until n) vm.selPos else n - 1
    var reveal by remember { mutableIntStateOf(12) }
    var playing by remember { mutableStateOf(false) }
    var zoom by remember { mutableIntStateOf(-1) }
    val acts = remember(r, pos) { List(12) { L -> r.mlp[L].copyOfRange(pos * 3072, (pos + 1) * 3072) } }
    val ablated = vm.interventions.filterIsInstance<Iv.Neuron>().map { it.layer * 3072 + it.neuron }.toSet()

    // Play: for each token, light the layers up one after another (the signal flowing up the model).
    LaunchedEffect(playing) {
        if (!playing) { reveal = 12; return@LaunchedEffect }
        for (p in 0 until n) {
            vm.selPos = p
            for (L in 0 until 12) { reveal = L + 1; delay(45) }
            delay(400)
        }
        reveal = 12
        playing = false
    }

    Text("Brain: all 36,864 MLP neurons", style = MaterialTheme.typography.titleMedium)
    Text("Each dot is one neuron (blocks.L.mlp.hook_post). Dark = quiet, red → yellow → white = firing hard, " +
        "blue = slightly negative, green = switched off by you.", style = MaterialTheme.typography.bodySmall)
    Spacer(Modifier.height(6.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onClick = { playing = !playing }) { Text(if (playing) "■ Stop" else "▶ Play through prompt") }
        if (zoom >= 0) OutlinedButton(onClick = { zoom = -1 }) { Text("All layers") }
    }
    Spacer(Modifier.height(6.dp))
    Text(
        if (zoom >= 0) "Layer $zoom on \"${visible(r.tokens[pos])}\": tap a neuron"
        else "Token $pos \"${visible(r.tokens[pos])}\": tap a layer to zoom in",
        fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold,
    )
    BrainImage(acts, if (playing) reveal else 12, ablated, zoom, if (zoom == vm.selLayer) vm.selNeuron else -1) { L, nIdx ->
        if (zoom < 0) { zoom = L; vm.selLayer = L; vm.selNeuron = -1 }
        else { vm.selLayer = L; vm.selectNeuron(nIdx) }
    }
    Spacer(Modifier.height(6.dp))
    TokenChips(r.tokens, pos) { vm.selPos = it; playing = false }

    val sel = vm.selNeuron
    if (zoom >= 0 && vm.selLayer == zoom && sel in 0 until 3072) {
        Spacer(Modifier.height(8.dp))
        Text("Neuron L$zoom N$sel = ${"%.2f".format(acts[zoom][sel])} here. Across the prompt:", style = MaterialTheme.typography.titleSmall)
        val vals = FloatArray(n) { r.mlp[zoom][it * 3072 + sel] }
        val m = maxOf(vals.maxOf { kotlin.math.abs(it) }, 1e-6f)
        TokenChips(r.tokens, -1, FloatArray(n) { vals[it] / m }) { vm.selPos = it }
        if (vm.neuronTokens.isNotEmpty()) {
            Text("When it fires it pushes the output toward: " + vm.neuronTokens.joinToString("  ") { "\"${visible(it)}\"" })
        }
        Button(onClick = { vm.toggleNeuron(zoom, sel) }) {
            Text(if (vm.isNeuronAblated(zoom, sel)) "Turn neuron back on" else "Switch this neuron off")
        }
    }
}

/** Attention as lines: each token on the left looks back at tokens on the right; thicker = more attention. */
@Composable
fun AttentionArcs(tokens: List<String>, pat: FloatArray, h: Int, q: Int, onSelect: (Int) -> Unit) {
    val n = tokens.size
    val tm = rememberTextMeasurer()
    val ink = MaterialTheme.colorScheme.onSurface
    val accent = MaterialTheme.colorScheme.primary
    val rowH = 24.dp
    Canvas(
        Modifier.fillMaxWidth().height(rowH * n).pointerInput(n) {
            detectTapGestures { off -> onSelect((off.y / rowH.toPx()).toInt().coerceIn(0, n - 1)) }
        },
    ) {
        val rh = rowH.toPx()
        val x1 = size.width * 0.34f
        val x2 = size.width * 0.66f
        for (i in 0 until n) for (j in 0..i) {
            val wgt = pat[(h * n + i) * n + j]
            if (wgt < 0.02f) continue
            val strong = i == q
            drawLine(
                if (strong) accent else ink, Offset(x1 + 6f, (i + 0.5f) * rh), Offset(x2 - 6f, (j + 0.5f) * rh),
                strokeWidth = if (strong) 1.5f + 9f * wgt else 1f + 3f * wgt,
                alpha = if (strong) 0.25f + 0.75f * wgt else 0.05f + 0.25f * wgt,
            )
        }
        for (i in 0 until n) {
            val label = visible(tokens[i]).take(12)
            val left = tm.measure(label, TextStyle(color = if (i == q) accent else ink, fontSize = 12.sp, fontFamily = FontFamily.Monospace,
                fontWeight = if (i == q) FontWeight.Bold else FontWeight.Normal))
            drawText(left, topLeft = Offset(x1 - left.size.width - 2f, (i + 0.5f) * rh - left.size.height / 2f))
            val right = tm.measure(label, TextStyle(color = ink, fontSize = 12.sp, fontFamily = FontFamily.Monospace))
            drawText(right, topLeft = Offset(x2 + 2f, (i + 0.5f) * rh - right.size.height / 2f))
        }
    }
}
