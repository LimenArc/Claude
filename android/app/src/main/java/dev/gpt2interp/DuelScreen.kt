package dev.gpt2interp

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import kotlin.math.ln
import kotlin.random.Random

/** Colors for the two contenders, used the same way on the iPhone page. */
private val AttnInk = WebInk.Attn
private val GrassInk = WebInk.Gold
private fun ink(kind: String) = if (kind == "attention") AttnInk else GrassInk
private fun nice(kind: String) = if (kind == "attention") "Attention" else "Grassmann"
private fun show(c: String) = when (c) { " " -> "␣"; "\n" -> "↵"; else -> c }

/** Everything the screen needs, loaded once from the app's own files. */
private class Duel(val meta: JSONObject, val models: Map<String, DuelModel>) {
    val kinds = listOf("attention", "grassmann")
    fun report(k: String): JSONObject = meta.getJSONObject("report").getJSONObject(k)
    fun label(k: String, layer: Int, n: Int): Pair<String, Double>? {
        val l = meta.getJSONObject("labels").getJSONArray(k).getJSONArray(layer)
        if (l.isNull(n)) return null
        val e = l.getJSONArray(n); return e.getString(0) to e.getDouble(1)
    }
    companion object {
        fun load(ctx: android.content.Context): Duel {
            val meta = JSONObject(ctx.assets.open("remote-web/duel.json").bufferedReader().readText())
            val bin = ctx.assets.open("remote-web/duel.bin").readBytes()
            return Duel(meta, DuelModel.load(bin, meta))
        }
    }
}

/** One model's run over the text: the letters and, for each, what happened inside. */
private class Run { val steps = mutableStateListOf<DuelModel.Step>() }

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DuelScreen(onBack: () -> Unit) {
    val ctx = LocalContext.current
    var duel by remember { mutableStateOf<Duel?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) {
        try { duel = withContext(Dispatchers.Default) { Duel.load(ctx) } } catch (e: Exception) { error = e.message ?: e.toString() }
    }
    val scope = rememberCoroutineScope()
    var prompt by remember { mutableStateOf("Once upon a time, there was a little") }
    var busy by remember { mutableStateOf(false) }
    var knock by remember { mutableIntStateOf(-1) }
    var layer by remember { mutableIntStateOf(0) }
    var picked by remember { mutableIntStateOf(-1) }
    val runs = remember { mapOf("attention" to Run(), "grassmann" to Run()) }
    val scroll = rememberScrollState()
    val shotMode = DebugShots.shot?.startsWith("duel") == true

    fun write() {
        val d = duel ?: return
        busy = true; picked = -1
        runs.values.forEach { it.steps.clear() }
        scope.launch {
            for (k in d.kinds) {
                val m = d.models.getValue(k); val run = runs.getValue(k)
                val rnd = Random(7)   // same dice for both, so differences come from the models
                withContext(Dispatchers.Default) {
                    m.reset()
                    val ids = m.encode(prompt).toMutableList()
                    var fed = 0
                    val batch = ArrayList<DuelModel.Step>()
                    while (ids.size < prompt.length + 160) {
                        if (m.length >= m.T) { m.reset(); for (j in fed - m.T / 2 + 1 until fed) m.step(ids[j], knock) }   // full: keep the last half as context
                        val s = m.step(ids[fed], knock)
                        batch += s   // hand letters to the screen a dozen at a time, so drawing keeps up
                        if (batch.size >= 12) { val b = batch.toList(); batch.clear(); withContext(Dispatchers.Main) { run.steps.addAll(b) } }
                        fed++
                        if (fed >= ids.size) ids += sample(s.probs, rnd, .7f)
                    }
                    val b = batch.toList(); withContext(Dispatchers.Main) { run.steps.addAll(b) }
                }
            }
            if (shotMode) picked = prompt.length - 1
            busy = false
            if (DebugShots.shot == "duel-inside") { kotlinx.coroutines.delay(1500); scroll.scrollTo(scroll.maxValue) }
            if (shotMode) DebugShots.ready(DebugShots.shot!!)
        }
    }
    LaunchedEffect(duel) { if (duel != null && shotMode) write() }

    Column(Modifier.fillMaxSize().verticalScroll(scroll).padding(horizontal = Sp.x5)) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = Sp.x4)) {
            RoundGlyph(Glyph.Back, "Back", size = 38.dp) { onBack() }
            Spacer(Modifier.width(Sp.x3))
            Overline("Experiment · head to head")
        }
        Text("Two minds, same size.", style = Type.title1, modifier = Modifier.padding(top = Sp.x4))
        Text("Two tiny models read the same children's stories one letter at a time, with the same size, steps and settings. " +
            "Attention mixes letters by looking back with learned weights. Grassmann (the “Attention Is Not What You Need” paper) mixes them " +
            "through the geometry of pairs of letters a fixed distance apart.",
            style = Type.body.copy(color = Fold.Ink2), modifier = Modifier.padding(top = Sp.x2, bottom = Sp.x5).widthIn(max = 720.dp))
        val d = duel
        if (d == null) { Text(error?.let { "Couldn't load the two models: $it" } ?: "Loading the two models…", style = Type.callout); return@Column }

        // ---- scorecard
        BoxWithConstraints(Modifier.fillMaxWidth()) {
            val wide = maxWidth >= 640.dp
            if (wide) Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3)) { d.kinds.forEach { Score(d, it, Modifier.weight(1f)) } }
            else Column(verticalArrangement = Arrangement.spacedBy(Sp.x3)) { d.kinds.forEach { Score(d, it, Modifier.fillMaxWidth()) } }
        }
        Column(Modifier.padding(top = Sp.x3).fillMaxWidth().panel(RoundedCornerShape(26.dp), depth = false).padding(Sp.x5)) {
            Overline("Learning curves · loss on text it trains on, lower is better")
            Curves(d, Modifier.padding(top = Sp.x3).fillMaxWidth().height(180.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(Sp.x4), modifier = Modifier.padding(top = Sp.x2)) { d.kinds.forEach { Legend(ink(it), nice(it)) } }
            Text(d.meta.optString("about"), style = Type.caption, modifier = Modifier.padding(top = Sp.x3))
        }

        // ---- write side by side
        Column(Modifier.padding(top = Sp.x3).fillMaxWidth().panel(RoundedCornerShape(26.dp)).padding(Sp.x5)) {
            Overline("Let them write")
            OutlinedTextField(prompt, { prompt = it.take(100) }, Modifier.fillMaxWidth().padding(top = Sp.x2), singleLine = true,
                label = { Text("Start of a story") })
            FlowRow(horizontalArrangement = Arrangement.spacedBy(Sp.x2), verticalArrangement = Arrangement.spacedBy(Sp.x2), modifier = Modifier.padding(top = Sp.x3)) {
                PrimaryButton(if (busy) "Writing…" else "Write", small = true, enabled = !busy) { write() }
                QuietButton("Mixing on", selected = knock == -1) { knock = -1 }
                for (i in 0 until d.models.getValue("attention").L) QuietButton("Switch off layer ${i + 1}", selected = knock == i, accent = Fold.Pink) { knock = i }
            }
            Text("Tap any letter to look inside both models at that moment.", style = Type.caption, modifier = Modifier.padding(top = Sp.x3))
            BoxWithConstraints(Modifier.fillMaxWidth().padding(top = Sp.x3)) {
                val wide = maxWidth >= 640.dp
                val body: @Composable (String, Modifier) -> Unit = { k, mod -> Letters(k, runs.getValue(k), prompt.length, picked, mod) { picked = it } }
                if (wide) Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3)) { d.kinds.forEach { body(it, Modifier.weight(1f)) } }
                else Column(verticalArrangement = Arrangement.spacedBy(Sp.x3)) { d.kinds.forEach { body(it, Modifier.fillMaxWidth()) } }
            }
        }

        // ---- inside one letter
        if (picked >= 0) {
            Column(Modifier.padding(top = Sp.x3).fillMaxWidth().panel(RoundedCornerShape(26.dp), depth = false).padding(Sp.x5)) {
                Overline("Inside letter ${picked + 1}")
                Row(horizontalArrangement = Arrangement.spacedBy(Sp.x2), modifier = Modifier.padding(top = Sp.x2)) {
                    for (i in 0 until d.models.getValue("attention").L) QuietButton("Layer ${i + 1}", selected = layer == i) { layer = i }
                }
                BoxWithConstraints(Modifier.fillMaxWidth().padding(top = Sp.x3)) {
                    val wide = maxWidth >= 640.dp
                    val body: @Composable (String, Modifier) -> Unit = { k, mod ->
                        val s = runs.getValue(k).steps.getOrNull(picked)
                        if (s != null) Inside(d, k, s, runs.getValue(k).steps, picked, layer, mod)
                    }
                    if (wide) Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3)) { d.kinds.forEach { body(it, Modifier.weight(1f)) } }
                    else Column(verticalArrangement = Arrangement.spacedBy(Sp.x4)) { d.kinds.forEach { body(it, Modifier.fillMaxWidth()) } }
                }
            }
        }
        Spacer(Modifier.height(Sp.x8))
    }
}

private fun sample(p: FloatArray, rnd: Random, temp: Float): Int {
    val w = DoubleArray(p.size) { Math.pow(p[it].toDouble().coerceAtLeast(1e-12), 1.0 / temp) }
    var r = rnd.nextDouble() * w.sum()
    for (i in w.indices) { r -= w[i]; if (r <= 0) return i }
    return w.size - 1
}

@Composable
private fun Score(d: Duel, k: String, modifier: Modifier) {
    val r = d.report(k); val m = d.meta.getJSONObject("models").getJSONObject(k)
    val alive = r.optInt("alive_neurons"); val read = r.optInt("readable_neurons")
    val layers = r.getJSONArray("layers")
    var lit = 0.0; for (i in 0 until layers.length()) lit += layers.getJSONObject(i).optDouble("active_share"); lit /= layers.length()
    Column(modifier.panel(RoundedCornerShape(26.dp), lit = ink(k).copy(alpha = .5f)).padding(Sp.x5)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(10.dp).clip(RoundedCornerShape(50)).background(ink(k)))
            Spacer(Modifier.width(Sp.x2)); Text(nice(k), style = Type.title2)
            Spacer(Modifier.weight(1f)); Text("%,d numbers".format(m.optInt("params")), style = Type.caption)
        }
        Row(Modifier.padding(top = Sp.x4).fillMaxWidth()) {
            Stat("Bits per letter", "%.2f".format(r.optDouble("bits_per_char")), modifier = Modifier.weight(1f))
            Stat("Readable neurons", if (alive > 0) "${(100.0 * read / alive).toInt()}%" else "–", unit = "$read of $alive", modifier = Modifier.weight(1f))
        }
        Row(Modifier.padding(top = Sp.x3).fillMaxWidth()) {
            Stat("Lit per letter", "${(lit * 100).toInt()}%", modifier = Modifier.weight(1f))
            Stat("Train speed", "%.0f".format(m.optDouble("ms_per_step")), unit = "ms/step", modifier = Modifier.weight(1f))
        }
        val ko = r.optJSONArray("knockout_loss")
        if (ko != null) Text("Switching off a layer's mixing costs " + (0 until ko.length()).joinToString(", ") { "%+.2f".format(ko.getDouble(it)) } + " in loss (layers 1 to ${ko.length()}).",
            style = Type.caption, modifier = Modifier.padding(top = Sp.x3))
    }
}

@Composable
private fun Curves(d: Duel, modifier: Modifier) {
    val pts = d.kinds.associateWith { k ->
        val a = d.meta.getJSONObject("models").getJSONObject(k).getJSONArray("curve")
        List(a.length()) { a.getJSONArray(it).let { p -> p.getDouble(0).toFloat() to p.getDouble(1).toFloat() } }
    }
    val all = pts.values.flatten()
    val maxX = all.maxOf { it.first }.coerceAtLeast(1f)
    val lo = all.minOf { it.second }; val hi = all.filter { it.first > maxX * .03f }.maxOfOrNull { it.second } ?: all.maxOf { it.second }
    Canvas(modifier) {
        for (g in 0..3) { val y = size.height * g / 3f; drawLine(Fold.Line, Offset(0f, y), Offset(size.width, y), 1f) }
        for ((k, p) in pts) {
            val path = Path()
            p.forEachIndexed { i, (x, v) ->
                val px = size.width * x / maxX; val py = size.height * (1f - ((v - lo) / (hi - lo)).coerceIn(-.05f, 1.05f))
                if (i == 0) path.moveTo(px, py) else path.lineTo(px, py)
            }
            drawPath(path, ink(k), style = Stroke(3f))
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Letters(k: String, run: Run, promptLen: Int, picked: Int, modifier: Modifier, pick: (Int) -> Unit) {
    Column(modifier.clip(RoundedCornerShape(20.dp)).border(1.dp, ink(k).copy(alpha = .35f), RoundedCornerShape(20.dp)).padding(Sp.x4)) {
        Text(nice(k), style = Type.title3.copy(color = ink(k)))
        FlowRow(Modifier.padding(top = Sp.x2)) {
            run.steps.forEachIndexed { i, s ->
                val sel = i == picked
                Text(if (s.char == "\n") "↵" else s.char,
                    style = Type.code.copy(fontSize = Type.body.fontSize, color = when { sel -> Color(0xFF071018); i < promptLen -> Fold.Ink3; else -> Fold.Ink }),
                    modifier = Modifier.clip(RoundedCornerShape(4.dp)).background(if (sel) ink(k) else Color.Transparent).clickable { pick(i) }.padding(horizontal = 1.dp))
            }
        }
    }
}

@Composable
private fun Inside(d: Duel, k: String, s: DuelModel.Step, steps: List<DuelModel.Step>, at: Int, layer: Int, modifier: Modifier) {
    val lo = s.layers[layer]
    Column(modifier) {
        Text(nice(k), style = Type.title3.copy(color = ink(k)))
        // what it expects next
        Overline("Next letter it expects", modifier = Modifier.padding(top = Sp.x3))
        val top = s.probs.withIndex().sortedByDescending { it.value }.take(5)
        top.forEach { (i, p) ->
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                Text(show(d.models.getValue(k).vocab[i]), style = Type.code.copy(color = Fold.Ink), modifier = Modifier.width(26.dp))
                Box(Modifier.weight(1f).height(10.dp).clip(RoundedCornerShape(5.dp)).background(Fold.Glass2)) {
                    Box(Modifier.fillMaxWidth(p.coerceIn(.01f, 1f)).height(10.dp).background(ink(k)))
                }
                Text("${(p * 100).toInt()}%", style = Type.caption, modifier = Modifier.width(44.dp).padding(start = 6.dp))
            }
        }
        // how it mixed earlier letters in
        Overline("How it pulled in earlier letters", modifier = Modifier.padding(top = Sp.x4))
        if (lo.attention != null) {
            Text("Each line is one of 4 heads; brighter means it looked harder at that letter.", style = Type.caption)
            AttentionArcs(steps, at, lo.attention, Modifier.padding(top = Sp.x2).fillMaxWidth().height(120.dp))
        } else {
            val offs = d.models.getValue(k).offsets
            val pull = lo.offsetPull!!; val mx = (pull.maxOrNull() ?: 1f).coerceAtLeast(1e-6f)
            Text("Kept ${(lo.keep * 100).toInt()}% of the letter itself; the rest came from pairs with the letters this far back:", style = Type.caption)
            offs.forEachIndexed { oi, o ->
                val back = steps.getOrNull(at - o)?.char
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                    Text("$o back" + (back?.let { " (${show(it)})" } ?: ""), style = Type.code, modifier = Modifier.width(92.dp))
                    Box(Modifier.weight(1f).height(10.dp).clip(RoundedCornerShape(5.dp)).background(Fold.Glass2)) {
                        Box(Modifier.fillMaxWidth((pull[oi] / mx).coerceIn(.01f, 1f)).height(10.dp).background(GrassInk))
                    }
                }
            }
        }
        // what lit up
        Overline("Neurons lit in layer ${layer + 1}", modifier = Modifier.padding(top = Sp.x4))
        val lit = lo.mlp.withIndex().filter { it.value > .25f }.sortedByDescending { it.value }
        Text("${lit.size} of ${lo.mlp.size} lit. Strongest, with what each one tracks across many stories:", style = Type.caption)
        lit.take(6).forEach { (n, v) ->
            val lab = d.label(k, layer, n)
            val readable = lab != null && lab.second >= .9
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                Text("#$n", style = Type.code, modifier = Modifier.width(48.dp))
                Box(Modifier.width(48.dp).height(8.dp).clip(RoundedCornerShape(4.dp)).background(Fold.Glass2)) {
                    Box(Modifier.fillMaxWidth((v / (lit.first().value)).coerceIn(.05f, 1f)).height(8.dp).background(ink(k)))
                }
                Text(when { lab == null -> "no clear pattern"; readable -> lab.first; else -> "mostly ${lab.first} (${(lab.second * 100).toInt()}%)" },
                    style = Type.callout.copy(color = if (readable) Fold.Ink else Fold.Ink2, fontWeight = if (readable) FontWeight(560) else FontWeight(400)),
                    modifier = Modifier.padding(start = Sp.x2), maxLines = 1)
            }
        }
    }
}

@Composable
private fun AttentionArcs(steps: List<DuelModel.Step>, at: Int, att: Array<FloatArray>, modifier: Modifier) {
    val span = minOf(24, at + 1)
    val first = at - span + 1
    Canvas(modifier) {
        val cw = size.width / span; val base = size.height - 14f
        val heads = listOf(WebInk.Attn, WebInk.Linear, WebInk.Gold, WebInk.Neg)
        att.forEachIndexed { h, row ->
            // the row may have been built after a restart; line up its end with this letter
            val shift = row.size - 1 - at
            for (j in first until at) {
                val w = row.getOrNull(j + shift) ?: continue
                if (w < .04f) continue
                val x0 = cw * (j - first + .5f); val x1 = cw * (span - .5f)
                val path = Path().apply { moveTo(x0, base); quadraticTo((x0 + x1) / 2, base - (x1 - x0) * .45f - 8f - h * 6f, x1, base) }
                drawPath(path, heads[h % 4].copy(alpha = (.15f + .85f * w).coerceAtMost(1f)), style = Stroke(1.5f + 4f * w))
            }
        }
        for (j in first..at) drawCircle(if (j == at) Fold.Ink else Fold.Ink3, if (j == at) 4f else 2.5f, Offset(cw * (j - first + .5f), base))
    }
}

/** Cover art for the duel card on Experiments: two figures side by side, arcs and a plane of pairs. */
@Composable
fun DuelCard(onOpen: () -> Unit) {
    Column(Modifier.fillMaxWidth().panel(RoundedCornerShape(26.dp), lit = GrassInk.copy(alpha = .4f)).clickable { onOpen() }) {
        Canvas(Modifier.fillMaxWidth().height(120.dp)) {
            val w = size.width; val h = size.height; val b = h * .8f
            for (k in 0 until 10) { // attention: arcs back
                val x1 = w * .42f; val x0 = w * (.06f + k * .033f)
                drawPath(Path().apply { moveTo(x0, b); quadraticTo((x0 + x1) / 2, b - (x1 - x0) * .6f, x1, b) }, AttnInk.copy(alpha = .2f + .06f * k), style = Stroke(2f))
            }
            for (k in 0 until 6) { // grassmann: fixed-distance pairs spanning planes
                val x = w * (.58f + k * .065f); val d = 18f + k * 8f
                drawLine(GrassInk.copy(alpha = .35f + .1f * k), Offset(x, b), Offset(x + d * .6f, b - d), 2f)
                drawLine(GrassInk.copy(alpha = .35f + .1f * k), Offset(x + d * .6f, b - d), Offset(x + d * 1.2f, b), 2f)
                drawCircle(GrassInk, 3f, Offset(x + d * .6f, b - d))
            }
            drawLine(Fold.Line, Offset(w * .5f, h * .15f), Offset(w * .5f, h * .9f), 1.5f)
        }
        Column(Modifier.padding(Sp.x5)) {
            Text("Attention vs Grassmann", style = Type.title2)
            Text("Two tiny models, same size, same stories. Compare how they learn, what lights up, and which one you can read.", style = Type.callout, modifier = Modifier.padding(top = Sp.x1))
        }
    }
}

@Suppress("unused") private fun nats2bits(x: Double) = x / ln(2.0)
