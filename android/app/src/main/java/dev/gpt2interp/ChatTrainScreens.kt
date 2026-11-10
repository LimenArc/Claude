package dev.gpt2interp

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.pow
import kotlin.math.roundToInt

@Composable
fun ChatBubble(m: ChatMsg) {
    val bg = if (m.user) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant
    Box(Modifier.fillMaxWidth().padding(vertical = 4.dp), contentAlignment = if (m.user) Alignment.CenterEnd else Alignment.CenterStart) {
        Column(Modifier.widthIn(max = 640.dp).background(bg, RoundedCornerShape(14.dp)).padding(12.dp)) {
            if (m.label.isNotEmpty()) Text(m.label, fontWeight = FontWeight.Bold, fontSize = 12.sp, color = MaterialTheme.colorScheme.primary)
            if (!m.user && m.thinking.isNotEmpty()) {
                var open by remember { mutableStateOf(true) }
                Text((if (open) "▾ " else "▸ ") + "Thinking" + if (!m.done && m.text.isEmpty()) "…" else "",
                    fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.tertiary,
                    modifier = Modifier.clickable { open = !open })
                if (open) SelectionContainer {
                    Text(m.thinking, fontStyle = FontStyle.Italic, fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Spacer(Modifier.height(8.dp))
            }
            if (m.text.isNotEmpty()) SelectionContainer { Text(m.text) }
            else if (!m.user && !m.done && m.thinking.isEmpty()) Row(verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(Modifier.padding(end = 8.dp), strokeWidth = 2.dp); Text("Reading your message…")
            }
            if (!m.user && m.stats.isNotEmpty()) Text(m.stats, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

// ---------------------------------------------------------------- Train
@Composable
fun TrainScreen(vm: AppViewModel, goToModel: () -> Unit) {
    val ready = vm.modelState is ModelState.Ready
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Spacer(Modifier.height(4.dp))
        Text("Train GPT-2 on your own text", style = MaterialTheme.typography.titleLarge)
        Text("Real training on this phone: forward pass, backward pass (gradients) and the AdamW optimizer, " +
            "checked against PyTorch. All 85M layer weights learn; the token embeddings stay fixed. " +
            "Afterwards Generate, Internals and the Web all use the trained model.", style = MaterialTheme.typography.bodySmall)
        if (!ready) NotReadyCard(goToModel)
        OutlinedTextField(vm.trainText, { vm.trainText = it }, label = { Text("Text to learn from") },
            modifier = Modifier.fillMaxWidth(), minLines = 5, enabled = !vm.training)
        Text("Steps: ${vm.trainSteps.roundToInt()}")
        Slider(vm.trainSteps, { vm.trainSteps = it }, valueRange = 5f..300f, enabled = !vm.training)
        Text("Learning rate: %.0e".format(10.0.pow(vm.trainLrExp.toDouble())) + "  (higher learns faster but can break the model)")
        Slider(vm.trainLrExp, { vm.trainLrExp = (it * 2).roundToInt() / 2f }, valueRange = -5f..-3f, enabled = !vm.training)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (vm.training) Button(onClick = vm::stopTraining) { Text("Stop") }
            else Button(onClick = vm::startTraining, enabled = ready) { Text(if (vm.fineTuned > 0) "Train more" else "Start training") }
            OutlinedButton(onClick = vm::resetTraining, enabled = !vm.training && vm.fineTuned > 0) { Text("Reset to original") }
        }
        if (vm.trainStatus.isNotEmpty()) Text(vm.trainStatus, fontWeight = FontWeight.Medium)
        if (vm.trainLosses.size >= 2) LossChart(vm.trainLosses)

        Spacer(Modifier.height(8.dp))
        Text("Try it", style = MaterialTheme.typography.titleMedium)
        Row(verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(vm.trainPrompt, { vm.trainPrompt = it }, Modifier.weight(1f), singleLine = true, label = { Text("Prompt") })
            Spacer(Modifier.padding(4.dp))
            Button(onClick = { vm.prompt = vm.trainPrompt; vm.generate(30) }, enabled = ready && !vm.training && !vm.generating) { Text("Go") }
        }
        if (vm.outputPrompt.isNotEmpty()) Card(Modifier.fillMaxWidth()) {
            Text(vm.outputPrompt + vm.outputGenerated, Modifier.padding(12.dp))
        }
        Spacer(Modifier.height(16.dp))
    }
}

@Composable
fun LossChart(losses: List<Float>) {
    val line = MaterialTheme.colorScheme.primary
    val grid = MaterialTheme.colorScheme.outlineVariant
    val mx = losses.max()
    val mn = minOf(losses.min(), 0f)
    Text("Loss (how surprised the model is by your text): %.2f → %.2f".format(losses.first(), losses.last()),
        style = MaterialTheme.typography.bodySmall)
    Canvas(Modifier.fillMaxWidth().height(160.dp)) {
        for (i in 0..4) {
            val y = size.height * i / 4f
            drawLine(grid, Offset(0f, y), Offset(size.width, y), 1f)
        }
        val p = Path()
        losses.forEachIndexed { i, l ->
            val x = size.width * i / (losses.size - 1).coerceAtLeast(1)
            val y = size.height * (1f - (l - mn) / (mx - mn).coerceAtLeast(1e-6f))
            if (i == 0) p.moveTo(x, y) else p.lineTo(x, y)
        }
        drawPath(p, line, style = Stroke(4f))
    }
}
