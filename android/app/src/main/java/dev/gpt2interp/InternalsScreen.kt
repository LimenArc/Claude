package dev.gpt2interp

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

private val VIEWS = listOf("Web", "Brain", "Neurons", "Attention", "Logit lens", "Steering", "Patching", "Induction")

@Composable
fun InternalsScreen(vm: AppViewModel, goToModel: () -> Unit) {
    var view by rememberSaveable { mutableIntStateOf(0) }
    // Unfolded: controls on the left, visualization on the right. Folded: one column.
    BoxWithConstraints(Modifier.fillMaxSize()) {
        if (maxWidth >= 600.dp) {
            Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) { InternalsControls(vm, goToModel) }
                Column(Modifier.weight(1.4f).verticalScroll(rememberScrollState())) { InternalsViews(vm, view) { view = it } }
            }
        } else {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
                InternalsControls(vm, goToModel)
                InternalsViews(vm, view) { view = it }
            }
        }
    }
}

@Composable
fun ChoiceButton(text: String, selected: Boolean, onClick: () -> Unit) {
    val pad = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
    if (selected) Button(onClick = onClick, contentPadding = pad) { Text(text) }
    else OutlinedButton(onClick = onClick, contentPadding = pad) { Text(text) }
}

@Composable
fun PredList(list: List<Prediction>) {
    for (p in list) Row(Modifier.fillMaxWidth()) {
        Text(visible(p.text), fontFamily = FontFamily.Monospace, modifier = Modifier.weight(1f), maxLines = 1)
        Text("%.1f%%".format(p.prob * 100))
    }
}

fun heatColor(v: Float, pos: Color, neg: Color): Color =
    (if (v >= 0) pos else neg).copy(alpha = abs(v).coerceIn(0f, 1f))

@Composable
fun InternalsControls(vm: AppViewModel, goToModel: () -> Unit) {
    val ready = vm.modelState is ModelState.Ready
    Spacer(Modifier.height(8.dp))
    if (!ready) NotReadyCard(goToModel)
    OutlinedTextField(
        value = vm.prompt, onValueChange = { vm.prompt = it }, label = { Text("Prompt (up to 64 tokens)") },
        modifier = Modifier.fillMaxWidth(), minLines = 2,
    )
    Spacer(Modifier.height(6.dp))
    Button(onClick = vm::runInternals, enabled = ready && !vm.internalsRunning) {
        Text(if (vm.internalsRunning) "Running…" else "Run & capture internals")
    }
    if (vm.internalsRunning) LinearProgressIndicator(Modifier.fillMaxWidth().padding(vertical = 4.dp))
    vm.internalsError?.let { Text(it, color = MaterialTheme.colorScheme.error) }

    vm.internals?.let { r ->
        Spacer(Modifier.height(8.dp))
        Text("Next-token prediction", style = MaterialTheme.typography.titleMedium)
        val base = r.baseline
        if (base != null) {
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Column(Modifier.weight(1f)) { Text("Normal model", style = MaterialTheme.typography.labelLarge); PredList(base) }
                Column(Modifier.weight(1f)) {
                    Text("With your changes", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                    PredList(r.predicted)
                }
            }
        } else PredList(r.predicted)
    }

    Spacer(Modifier.height(12.dp))
    Text("Your changes (${vm.interventions.size})", style = MaterialTheme.typography.titleMedium)
    if (vm.interventions.isEmpty()) {
        Text("None yet. Ablate a neuron or a head, or add a steering vector, from the views.", style = MaterialTheme.typography.bodySmall)
    }
    vm.interventions.forEachIndexed { i, iv ->
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(iv.label, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
            TextButton(onClick = { vm.removeIntervention(i) }) { Text("Remove") }
        }
    }
    if (vm.interventions.isNotEmpty()) OutlinedButton(onClick = vm::clearAllInterventions) { Text("Remove all") }
    Spacer(Modifier.height(6.dp))
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        Text("Ablation:")
        ChoiceButton("Zero", !vm.meanAblation) { vm.meanAblation = false }
        ChoiceButton("Mean", vm.meanAblation) { vm.meanAblation = true }
    }
    Text("Mean = average over this prompt's tokens. Changes also apply in the Generate tab.", style = MaterialTheme.typography.bodySmall)
    Spacer(Modifier.height(8.dp))
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun InternalsViews(vm: AppViewModel, view: Int, setView: (Int) -> Unit) {
    Spacer(Modifier.height(8.dp))
    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        VIEWS.forEachIndexed { i, s -> ChoiceButton(s, view == i) { setView(i) } }
    }
    Spacer(Modifier.height(8.dp))
    val r = vm.internals
    when (view) {
        0 -> if (r == null) RunFirst() else WebScreen(vm, r)
        1 -> if (r == null) RunFirst() else BrainView(vm, r)
        2 -> if (r == null) RunFirst() else NeuronsView(vm, r)
        3 -> if (r == null) RunFirst() else AttentionView(vm, r)
        4 -> if (r == null) RunFirst() else LogitLensView(r)
        5 -> SteeringView(vm)
        6 -> PatchingView(vm)
        else -> InductionView(vm)
    }
    Spacer(Modifier.height(24.dp))
}

@Composable
fun RunFirst() = Text("Tap \"Run & capture internals\" to record what happens inside the model for your prompt.")

@Composable
fun LayerSlider(vm: AppViewModel) {
    Text("Layer ${vm.selLayer} (of 0–11)")
    Slider(
        value = vm.selLayer.toFloat(),
        onValueChange = { val L = it.roundToInt(); if (L != vm.selLayer) { vm.selLayer = L; vm.selNeuron = -1 } },
        valueRange = 0f..11f, steps = 10,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TokenChips(tokens: List<String>, selected: Int, values: FloatArray? = null, onTap: (Int) -> Unit) {
    val pos = Color(0xFFFF8A3D)
    val neg = Color(0xFF3D8BFF)
    FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        tokens.forEachIndexed { i, t ->
            val bg = when {
                values != null -> heatColor(values[i], pos, neg)
                i == selected -> MaterialTheme.colorScheme.primaryContainer
                else -> MaterialTheme.colorScheme.surfaceVariant
            }
            Column(
                Modifier.background(bg, RoundedCornerShape(6.dp)).clickable { onTap(i) }.padding(horizontal = 6.dp, vertical = 2.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text(visible(t), fontFamily = FontFamily.Monospace, fontSize = 14.sp,
                    fontWeight = if (i == selected) FontWeight.Bold else FontWeight.Normal)
                Text(if (values != null) "%.2f".format(values[i]) else "$i", fontSize = 9.sp)
            }
        }
    }
}

// ---------------------------------------------------------------- neurons
@Composable
fun NeuronsView(vm: AppViewModel, r: InternalsResult) {
    val n = r.ids.size
    val L = vm.selLayer
    val pos = if (vm.selPos in 0 until n) vm.selPos else n - 1
    val acts = r.mlp[L]
    Text("MLP neurons: blocks.$L.mlp.hook_post (3072 per layer)", style = MaterialTheme.typography.titleMedium)
    LayerSlider(vm)
    Text("Tap a token to see which neurons fire on it:", style = MaterialTheme.typography.bodySmall)
    TokenChips(r.tokens, pos) { vm.selPos = it }
    Spacer(Modifier.height(8.dp))
    val row = remember(r, L, pos) { FloatArray(3072) { acts[pos * 3072 + it] } }
    val top = remember(r, L, pos) { Sampling.topK(row, 15) }
    val mx = max(row[top[0]], 1e-6f)
    Text("Strongest neurons on \"${visible(r.tokens[pos])}\" (tap one for details)", style = MaterialTheme.typography.titleSmall)
    for (nIdx in top) {
        Row(Modifier.fillMaxWidth().clickable { vm.selectNeuron(nIdx) }, verticalAlignment = Alignment.CenterVertically) {
            Text("N$nIdx", fontFamily = FontFamily.Monospace, modifier = Modifier.width(60.dp),
                fontWeight = if (nIdx == vm.selNeuron) FontWeight.Bold else FontWeight.Normal)
            LinearProgressIndicator(progress = { (row[nIdx] / mx).coerceIn(0f, 1f) }, modifier = Modifier.weight(1f).padding(horizontal = 6.dp))
            Text("%.2f".format(row[nIdx]), modifier = Modifier.width(44.dp), fontSize = 13.sp)
            TextButton(onClick = { vm.toggleNeuron(L, nIdx) }) { Text(if (vm.isNeuronAblated(L, nIdx)) "Restore" else "Ablate") }
        }
    }
    val sel = vm.selNeuron
    if (sel in 0 until 3072) {
        Spacer(Modifier.height(8.dp))
        Text("Neuron L$L N$sel across the whole prompt", style = MaterialTheme.typography.titleSmall)
        val vals = FloatArray(n) { acts[it * 3072 + sel] }
        val m = max(vals.maxOf { abs(it) }, 1e-6f)
        TokenChips(r.tokens, -1, FloatArray(n) { vals[it] / m }) { vm.selPos = it }
        Text("Orange = fires, blue = negative. Numbers are relative to its strongest activation (%.2f).".format(m),
            style = MaterialTheme.typography.bodySmall)
        if (vm.neuronTokens.isNotEmpty()) {
            Text("When it fires, it pushes the output toward: " + vm.neuronTokens.joinToString("  ") { "\"${visible(it)}\"" },
                style = MaterialTheme.typography.bodyMedium)
        }
        Button(onClick = { vm.toggleNeuron(L, sel) }) {
            Text(if (vm.isNeuronAblated(L, sel)) "Restore neuron L$L N$sel" else "Ablate neuron L$L N$sel")
        }
    }
}

// ---------------------------------------------------------------- attention
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AttentionView(vm: AppViewModel, r: InternalsResult) {
    val n = r.ids.size
    val L = vm.selLayer
    val h = vm.selHead
    val q = if (vm.selPos in 0 until n) vm.selPos else n - 1
    val pat = r.patterns[L]
    Text("Attention: blocks.$L.attn.hook_pattern, head $L.$h", style = MaterialTheme.typography.titleMedium)
    LayerSlider(vm)
    Text("Head")
    FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        for (i in 0 until 12) ChoiceButton(if (vm.isHeadAblated(L, i)) "$i✕" else "$i", i == h) { vm.selHead = i }
    }
    Spacer(Modifier.height(8.dp))
    Text("Left: each token looking back. Right: the tokens it looks at. Thicker line = more attention. Tap a token.",
        style = MaterialTheme.typography.bodySmall)
    AttentionArcs(r.tokens, pat, h, q) { vm.selPos = it }
    Spacer(Modifier.height(12.dp))
    Text("Same head as a grid (rows look at columns):", style = MaterialTheme.typography.bodySmall)
    val color = MaterialTheme.colorScheme.primary
    val outline = MaterialTheme.colorScheme.error
    val grid = MaterialTheme.colorScheme.outlineVariant
    Canvas(
        Modifier.fillMaxWidth().aspectRatio(1f).background(MaterialTheme.colorScheme.surfaceVariant)
            .pointerInput(n) {
                detectTapGestures { off -> vm.selPos = (off.y / (size.width.toFloat() / n)).toInt().coerceIn(0, n - 1) }
            },
    ) {
        val cell = size.width / n
        for (i in 0 until n) for (j in 0..i) {
            val v = pat[(h * n + i) * n + j]
            drawRect(color.copy(alpha = v.coerceIn(0f, 1f)), Offset(j * cell, i * cell), Size(cell, cell))
        }
        if (n <= 40) for (i in 0..n) {
            drawLine(grid, Offset(0f, i * cell), Offset(size.width, i * cell), 0.5f)
            drawLine(grid, Offset(i * cell, 0f), Offset(i * cell, size.height), 0.5f)
        }
        drawRect(outline, Offset(0f, q * cell), Size(size.width, cell), style = Stroke(3f))
    }
    Text("Each row is a token \"looking back\" (query); columns are the tokens it looks at (keys). Darker = more attention. Tap a row.",
        style = MaterialTheme.typography.bodySmall)
    Spacer(Modifier.height(6.dp))
    Text("Row $q \"${visible(r.tokens[q])}\" attends to:", style = MaterialTheme.typography.titleSmall)
    val weights = FloatArray(q + 1) { pat[(h * n + q) * n + it] }
    for (j in Sampling.topK(weights, minOf(5, q + 1))) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("$j \"${visible(r.tokens[j])}\"", fontFamily = FontFamily.Monospace, modifier = Modifier.width(140.dp), maxLines = 1)
            LinearProgressIndicator(progress = { weights[j] }, modifier = Modifier.weight(1f).padding(horizontal = 6.dp))
            Text("%.0f%%".format(weights[j] * 100), modifier = Modifier.width(44.dp))
        }
    }
    Spacer(Modifier.height(6.dp))
    Button(onClick = { vm.toggleHead(L, h) }) {
        Text(if (vm.isHeadAblated(L, h)) "Restore head $L.$h" else "Ablate head $L.$h")
    }
}

// ---------------------------------------------------------------- logit lens
@Composable
fun LogitLensView(r: InternalsResult) {
    Text("Logit lens", style = MaterialTheme.typography.titleMedium)
    Text("Each cell is the model's best guess for the NEXT token if it stopped after that layer " +
        "(residual stream → final LayerNorm → unembedding). Darker = more confident. L11 is the real output. Scroll sideways.",
        style = MaterialTheme.typography.bodySmall)
    Spacer(Modifier.height(6.dp))
    val color = MaterialTheme.colorScheme.primary
    val onColor = MaterialTheme.colorScheme.onPrimary
    Row(Modifier.horizontalScroll(rememberScrollState())) {
        Column {
            Box(Modifier.size(36.dp, 28.dp))
            for (L in 0 until 12) Box(Modifier.size(36.dp, 28.dp), contentAlignment = Alignment.CenterStart) { Text("L$L", fontSize = 11.sp) }
        }
        r.tokens.forEachIndexed { p, t ->
            Column(Modifier.width(78.dp)) {
                Box(Modifier.height(28.dp).fillMaxWidth(), contentAlignment = Alignment.Center) {
                    Text(visible(t), fontFamily = FontFamily.Monospace, fontSize = 11.sp, fontWeight = FontWeight.Bold, maxLines = 1)
                }
                for (L in 0 until 12) {
                    val (txt, prob) = r.lens[L][p]
                    Box(
                        Modifier.height(28.dp).fillMaxWidth().padding(1.dp).background(color.copy(alpha = 0.08f + 0.9f * prob.coerceIn(0f, 1f))),
                        contentAlignment = Alignment.CenterStart,
                    ) {
                        Text(visible(txt), fontFamily = FontFamily.Monospace, fontSize = 11.sp, maxLines = 1,
                            color = if (prob > 0.5f) onColor else MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.padding(horizontal = 3.dp))
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- steering
@Composable
fun SteeringView(vm: AppViewModel) {
    val ready = vm.modelState is ModelState.Ready
    Text("Steering vector", style = MaterialTheme.typography.titleMedium)
    Text("Direction = average residual stream of text A minus text B at the chosen layer " +
        "(blocks.L.hook_resid_pre). It is added, times the strength, at every position. " +
        "Try \" love\" − \" hate\" at layer 6, then generate from a neutral prompt like \"I think that you are\".",
        style = MaterialTheme.typography.bodySmall)
    OutlinedTextField(vm.steerA, { vm.steerA = it }, label = { Text("Text A (steer toward)") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
    OutlinedTextField(vm.steerB, { vm.steerB = it }, label = { Text("Text B (steer away from)") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
    Text("Layer ${vm.steerLayer}")
    Slider(vm.steerLayer.toFloat(), { vm.steerLayer = it.roundToInt() }, valueRange = 0f..11f, steps = 10)
    Text("Strength %.1f".format(vm.steerStrength))
    Slider(vm.steerStrength, { vm.steerStrength = (it * 2).roundToInt() / 2f }, valueRange = -15f..15f)
    Button(onClick = vm::addSteering, enabled = ready) { Text("Add steering vector") }
    Text("It appears under \"Your changes\". Compare the predictions, or use the Generate tab.", style = MaterialTheme.typography.bodySmall)
}

// ---------------------------------------------------------------- patching
@Composable
fun HeatGrid(rowLabels: List<String>, colLabels: List<String>, cellWidth: Dp, value: (Int, Int) -> Float) {
    val pos = MaterialTheme.colorScheme.primary
    val neg = MaterialTheme.colorScheme.error
    Row(Modifier.horizontalScroll(rememberScrollState())) {
        Column {
            Box(Modifier.size(40.dp, 26.dp))
            rowLabels.forEach { Box(Modifier.size(40.dp, 26.dp), contentAlignment = Alignment.CenterStart) { Text(it, fontSize = 11.sp) } }
        }
        colLabels.forEachIndexed { c, label ->
            Column(Modifier.width(cellWidth)) {
                Box(Modifier.height(26.dp).fillMaxWidth(), contentAlignment = Alignment.Center) {
                    Text(label, fontFamily = FontFamily.Monospace, fontSize = 11.sp, maxLines = 1)
                }
                rowLabels.indices.forEach { rIdx ->
                    val v = value(rIdx, c)
                    Box(Modifier.height(26.dp).fillMaxWidth().padding(1.dp).background(heatColor(v, pos, neg)), contentAlignment = Alignment.Center) {
                        Text("%.2f".format(v), fontSize = 10.sp)
                    }
                }
            }
        }
    }
}

@Composable
fun PatchingView(vm: AppViewModel) {
    val ready = vm.modelState is ModelState.Ready
    Text("Activation patching", style = MaterialTheme.typography.titleMedium)
    Text("Runs both prompts. Then, for every layer and position, it copies the clean run's residual stream " +
        "(blocks.L.hook_resid_pre) into the corrupted run and measures how much of the logit difference " +
        "(answer − wrong) comes back: 1 = fully restored, 0 = no effect. The prompts must have the same number of tokens.",
        style = MaterialTheme.typography.bodySmall)
    OutlinedTextField(vm.patchClean, { vm.patchClean = it }, label = { Text("Clean prompt") }, modifier = Modifier.fillMaxWidth())
    OutlinedTextField(vm.patchCorrupt, { vm.patchCorrupt = it }, label = { Text("Corrupted prompt") }, modifier = Modifier.fillMaxWidth())
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(vm.patchAnswer, { vm.patchAnswer = it }, label = { Text("Answer") }, modifier = Modifier.weight(1f), singleLine = true)
        OutlinedTextField(vm.patchWrong, { vm.patchWrong = it }, label = { Text("Wrong") }, modifier = Modifier.weight(1f), singleLine = true)
    }
    Spacer(Modifier.height(6.dp))
    val prog = vm.patchProgress
    Button(onClick = vm::runPatching, enabled = ready && prog == null) { Text(if (prog != null) "Patching…" else "Run patching") }
    if (prog != null) LinearProgressIndicator(progress = { prog }, modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp))
    vm.patchError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    vm.patchResult?.let { pr ->
        Text("Logit difference (\"${visible(pr.answer)}\" − \"${visible(pr.wrong)}\"): clean %.2f, corrupted %.2f".format(pr.cleanLd, pr.corruptLd),
            style = MaterialTheme.typography.bodyMedium)
        HeatGrid((0 until 12).map { "L$it" }, pr.tokens.map { visible(it) }, 58.dp) { L, p -> pr.grid[L][p] }
    }
}

// ---------------------------------------------------------------- induction
@Composable
fun InductionView(vm: AppViewModel) {
    val ready = vm.modelState is ModelState.Ready
    Text("Induction heads (validation)", style = MaterialTheme.typography.titleMedium)
    Text("Feeds 50 random tokens twice. An induction head, on the second copy, looks at the token right after the " +
        "same token's first occurrence. Score = average attention to that position. In GPT-2 small, heads such as " +
        "5.1, 5.5, 6.9 and 7.10 should score high. If they do, the tooling is trustworthy.",
        style = MaterialTheme.typography.bodySmall)
    Button(onClick = vm::runInduction, enabled = ready && !vm.inductionRunning) { Text(if (vm.inductionRunning) "Running…" else "Run induction test") }
    vm.inductionScores?.let { s ->
        val ranked = (0 until 144).sortedByDescending { s[it / 12][it % 12] }.take(6)
        Text("Top heads: " + ranked.joinToString(", ") { "${it / 12}.${it % 12} (%.2f)".format(s[it / 12][it % 12]) },
            fontWeight = FontWeight.Bold)
        Text("Rows = layers, columns = heads", style = MaterialTheme.typography.bodySmall)
        HeatGrid((0 until 12).map { "L$it" }, (0 until 12).map { "H$it" }, 44.dp) { L, h -> s[L][h] }
    }
}
