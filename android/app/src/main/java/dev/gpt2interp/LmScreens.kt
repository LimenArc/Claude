package dev.gpt2interp

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import kotlinx.coroutines.launch
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.pow
import kotlin.math.roundToInt

private val HUD = Color(0xFF46CDDC)

@Composable
fun VerdictChip(v: Verdict, prefix: String = "") {
    val c = when (v) { Verdict.FITS -> Color(0xFF3FBF6A); Verdict.TIGHT -> Color(0xFFE0A030); Verdict.TOO_BIG -> Color(0xFFE05050) }
    Text(prefix + v.label, color = Color.Black, fontSize = 11.sp, fontWeight = FontWeight.Bold,
        modifier = Modifier.background(c, RoundedCornerShape(4.dp)).padding(horizontal = 6.dp, vertical = 1.dp))
}

@Composable
fun SectionTitle(t: String) = Text(t.uppercase(), color = HUD, fontFamily = FontFamily.Monospace, fontSize = 13.sp, letterSpacing = 1.5.sp,
    modifier = Modifier.padding(top = 12.dp, bottom = 4.dp))

@Composable
fun TaskBar(hub: LmHub) {
    val speed = rememberSpeed { hub.task?.done ?: 0L }
    hub.task?.let { t ->
        GlassCard(Modifier.fillMaxWidth().padding(vertical = 5.dp)) {
            Column(Modifier.padding(14.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(t.label.substringBefore(" ("), Modifier.weight(1f), fontWeight = FontWeight.SemiBold)
                    if (t.progress != null) Text("${(t.progress * 100).toInt()}%", style = TextStyle(brush = Fold.grad, fontWeight = FontWeight.Bold, fontSize = 18.sp))
                }
                Spacer(Modifier.height(10.dp))
                GradientBar(t.progress, track = MaterialTheme.colorScheme.onSurface.copy(alpha = .08f))
                Row(Modifier.padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                    val info = listOf(if (t.total > 0) "${Estimator.gb(t.done)} of ${Estimator.gb(t.total)}" else "", speedLine(speed, t.done, t.total))
                        .filter { it.isNotEmpty() }.joinToString(" · ")
                    Text(info, Modifier.weight(1f), fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    TextButton(onClick = hub::cancelTask) { Text("Cancel") }
                }
            }
        }
    }
    hub.taskError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
}

// ---------------------------------------------------------------- Device
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DeviceScreen(vm: AppViewModel, goChat: () -> Unit) {
    val hub = vm.hub
    LaunchedEffect(Unit) { hub.refreshDevice(); hub.refreshInstalled() }
    val d = hub.device
    var confirm by remember { mutableStateOf<String?>(null) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        if (!hub.devMode && d != null) {
            SoftCard {
                Text("This phone can use ${Estimator.gb(d.budget)} for AI", fontWeight = FontWeight.SemiBold)
                LinearProgressIndicator(progress = { (d.budget.toFloat() / d.totalRam).coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth().padding(vertical = 6.dp))
                Text("${Estimator.gb(d.totalRam)} RAM · ${Estimator.gb(d.storageFree)} storage free" + if (d.tooHot) " · the phone is hot, AI will be slower" else "",
                    fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                if (d.bandwidthGBs <= 0) TextButton(onClick = hub::runBenchmark, enabled = !hub.benchRunning) { Text(if (hub.benchRunning) "Measuring…" else "Measure speed (5 s)") }
            }
        }
        if (hub.devMode) SectionTitle("This phone")
        if (!hub.devMode) Unit else if (d == null) Text("Reading…") else {
            Text(d.model, style = MaterialTheme.typography.titleMedium)
            Text("Android API ${d.sdk} · ${d.abi} · ${d.cores} CPU cores", fontFamily = FontFamily.Monospace, fontSize = 13.sp)
            Text("RAM ${Estimator.gb(d.totalRam)} total · ${Estimator.gb(d.availRam)} free now", fontFamily = FontFamily.Monospace, fontSize = 13.sp)
            Text("Model budget ${Estimator.gb(d.budget)}  (the rest stays for Android)", fontFamily = FontFamily.Monospace, fontSize = 13.sp, color = HUD)
            LinearProgressIndicator(progress = { (d.budget.toFloat() / d.totalRam).coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp))
            Text("Storage free ${Estimator.gb(d.storageFree)} · Heat ${d.thermalLabel} · Battery ${d.battery}%${if (d.charging) " (charging)" else ""}",
                fontFamily = FontFamily.Monospace, fontSize = 13.sp)
            if (d.bandwidthGBs > 0) Text("Speed: memory %.0f GB/s · compute %.0f GFLOPS".format(d.bandwidthGBs, d.gflops), fontFamily = FontFamily.Monospace, fontSize = 13.sp)
            else Text("Speed not measured yet: run the speed test so the app can predict tokens per second.", style = MaterialTheme.typography.bodySmall)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = hub::runBenchmark, enabled = !hub.benchRunning) { Text(if (hub.benchRunning) "Testing…" else "Run speed test") }
                OutlinedButton(onClick = { hub.refreshDevice() }) { Text("Refresh") }
            }
        }
        TaskBar(hub)
        SectionTitle("Installed models")
        if (hub.installed.isEmpty()) Text("None yet. Open the Library tab to find one that fits.")
        for (e in hub.installed) {
            val run = e.need(2048).run
            val train = e.need(1024).weights + e.need(1024).training
            GlassCard(Modifier.fillMaxWidth().padding(vertical = 5.dp)) {
                Column(Modifier.padding(12.dp)) {
                    Text(e.label, fontWeight = FontWeight.Bold)
                    Text("${e.sizeLabel} parameters · ${e.dtype} · ${e.layers} layers · ${e.template}", fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                        if (d != null) { VerdictChip(Estimator.verdict(run, d.budget), "Chat: "); VerdictChip(Estimator.verdict(train, d.budget), "Train: ") }
                        Text("needs ${Estimator.gb(run)}" + (Estimator.tokensPerSecond(e.need(2048).weights, d)?.let { " · ~%.0f tokens/s".format(it) } ?: ""), fontSize = 12.sp)
                    }
                    androidx.compose.foundation.layout.FlowRow(Modifier.padding(top = 10.dp), horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        PrimaryButton("Chat", small = true) { hub.selectChat(e.id, null); goChat() }
                        if (e.dtype != "I8" && e.dtype != "I4") QuietButton("Compress to 8-bit", enabled = hub.task == null) { hub.compress(e) }
                        if (e.dtype != "I4" && e.dtype != "I8" && e.template != "plain") QuietButton("Compress to 4-bit", enabled = hub.task == null) { hub.compress(e, 4) }
                        QuietButton(if (confirm == e.id) "Tap again to delete" else "Delete", accent = Fold.Pink, selected = confirm == e.id) {
                            if (confirm == e.id) { hub.delete(e); confirm = null } else confirm = e.id
                        }
                    }
                }
            }
        }
        Text("GPT-2 small (124M) for interpretability is set up in the GPT-2 tab.", style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.height(24.dp))
    }
}

// ---------------------------------------------------------------- Library
@Composable
fun LibraryScreen(vm: AppViewModel) {
    val hub = vm.hub
    val uri = LocalUriHandler.current
    LaunchedEffect(Unit) { hub.refreshDevice(); if (hub.results.isEmpty()) hub.search("") }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { if (it.isNotEmpty()) hub.importFiles(it) }
    var token by remember { mutableStateOf(hub.hfToken) }
    val d = hub.device
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        SectionTitle("Find a model")
        Text("Supported: Llama 3.x, SmolLM2, Qwen2/2.5, Qwen3, Qwen3.5 (text) and Mistral-style models with byte-level tokenizers, " +
            "in safetensors. Each card says whether it fits this phone.", style = MaterialTheme.typography.bodySmall)
        Row(verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(hub.query, { hub.query = it }, Modifier.weight(1f), singleLine = true, label = { Text("Search Hugging Face") })
            Spacer(Modifier.padding(3.dp))
            Button(onClick = { hub.search(hub.query) }, enabled = !hub.searching) { Text("Search") }
        }
        TextButton(onClick = { hub.query = ""; hub.search("") }) { Text("Show recommended models") }
        TaskBar(hub)
        hub.libError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        if (hub.searching) LinearProgressIndicator(Modifier.fillMaxWidth())
        for (m in hub.results) {
            val n16 = Estimator.roughNeed(m.params, m.dtype)
            val n8 = Estimator.roughNeed(m.params, "I8")
            val v16 = d?.let { Estimator.verdict(n16.run, it.budget) }
            val v8 = d?.let { Estimator.verdict(n8.run, it.budget) }
            val installed = hub.installed.any { it.repo == m.repo }
            GlassCard(Modifier.fillMaxWidth().padding(vertical = 5.dp)) {
                Column(Modifier.padding(12.dp)) {
                    Text(m.repo, fontWeight = FontWeight.Bold)
                    Text("${m.sizeLabel} · ${m.dtype} · ${m.arch.removeSuffix("ForCausalLM")} · ${m.downloads} downloads" + if (m.gated) " · gated" else "",
                        fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                    if (!m.supported) Text("Not supported yet (${m.arch}).", color = MaterialTheme.colorScheme.error, fontSize = 12.sp)
                    else Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                        if (v16 != null) VerdictChip(v16, "16-bit: ")
                        if (v8 != null) VerdictChip(v8, "8-bit: ")
                        Text("~${Estimator.gb(n16.weights)} download" + (Estimator.tokensPerSecond(n16.weights, d)?.let { " · ~%.0f tok/s".format(it) } ?: ""), fontSize = 12.sp)
                    }
                    if (m.supported) Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        if (installed) Text("Installed ✓", color = HUD)
                        else {
                            Button(onClick = { hub.install(m, false) }, enabled = hub.task == null && v16 != Verdict.TOO_BIG) { Text("Install") }
                            if (v16 != Verdict.FITS) OutlinedButton(onClick = { hub.install(m, true) }, enabled = hub.task == null && v8 != Verdict.TOO_BIG) { Text("Install as 8-bit") }
                            if (v8 != Verdict.FITS) OutlinedButton(onClick = { hub.install(m, true, 4) }, enabled = hub.task == null) { Text("Install as 4-bit") }
                        }
                        if (m.gated) TextButton(onClick = { uri.openUri("https://huggingface.co/${m.repo}") }) { Text("Accept terms") }
                    }
                }
            }
        }
        SectionTitle("Gated models")
        Text("Some models (Llama from Meta, some abliterated models) need you to log in to Hugging Face, accept their terms " +
            "on the model page, and paste an access token (Read permission) here.", style = MaterialTheme.typography.bodySmall)
        OutlinedTextField(token, { token = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Hugging Face token") },
            visualTransformation = PasswordVisualTransformation())
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Button(onClick = { hub.saveToken(token) }) { Text("Save token") }
            TextButton(onClick = { uri.openUri("https://huggingface.co/settings/tokens") }) { Text("Get a token") }
        }
        SectionTitle("Import files")
        Text("Downloaded Qwen3-1.7B (original or abliterated) .safetensors files with your browser? Import them here; they are checked by checksum.",
            style = MaterialTheme.typography.bodySmall)
        OutlinedButton(onClick = { picker.launch(arrayOf("*/*")) }, enabled = hub.task == null) { Text("Import files I downloaded") }
        Spacer(Modifier.height(24.dp))
    }
}

// ---------------------------------------------------------------- Agents
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AgentsScreen(vm: AppViewModel, goChat: () -> Unit, goLibrary: () -> Unit) {
    val hub = vm.hub
    LaunchedEffect(Unit) { hub.refreshInstalled(); hub.refreshDevice() }
    val ed = hub.editAgent
    val ctx = androidx.compose.ui.platform.LocalContext.current
    val scope = androidx.compose.runtime.rememberCoroutineScope()
    var exporting by remember { mutableStateOf<Agent?>(null) }
    val exporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { u ->
        val a = exporting
        if (u != null && a != null) scope.launch {
            val json = hub.exportAgent(a)
            kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { ctx.contentResolver.openOutputStream(u)?.use { it.write(json.toByteArray()) } }
            android.widget.Toast.makeText(ctx, "Saved ${a.name}", android.widget.Toast.LENGTH_SHORT).show()
        }
    }
    val importer = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { u ->
        if (u != null) scope.launch {
            val msg = try {
                val text = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { ctx.contentResolver.openInputStream(u)?.use { it.readBytes().toString(Charsets.UTF_8) } ?: "" }
                hub.importAgent(text)
            } catch (e: Exception) { "Could not import: ${e.message}" }
            android.widget.Toast.makeText(ctx, msg, android.widget.Toast.LENGTH_LONG).show()
        }
    }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        if (ed == null) {
            SectionTitle("Agents")
            Text("An agent is a chat model with its own persona, trained on example conversations right on this phone " +
                "(LoRA: small extra weights, the base model stays unchanged).", style = MaterialTheme.typography.bodySmall)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (hub.installed.isEmpty()) Button(onClick = goLibrary) { Text("Install a base model first") }
                else Button(onClick = hub::newAgent) { Text("New agent") }
                OutlinedButton(onClick = { importer.launch(arrayOf("application/json", "*/*")) }) { Text("Import") }
            }
            for (a in hub.agents) {
                val base = hub.installed.firstOrNull { it.id == a.base }
                GlassCard(Modifier.fillMaxWidth().padding(vertical = 5.dp)) {
                    Column(Modifier.padding(12.dp)) {
                        Text(a.name, fontWeight = FontWeight.Bold)
                        Text("on ${base?.label ?: "${a.base} (not installed)"} · ${a.trainedSteps} training steps" +
                            (a.losses.lastOrNull()?.let { " · loss %.2f".format(it) } ?: ""), fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                        Text(a.persona.take(140), style = MaterialTheme.typography.bodySmall)
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Button(onClick = { hub.editAgent = a; hub.trainLosses.clear(); hub.trainLosses += a.losses }) { Text("Edit / train") }
                            OutlinedButton(onClick = { hub.selectChat(a.base, a.id); goChat() }, enabled = base != null) { Text("Chat") }
                            OutlinedButton(onClick = { exporting = a; exporter.launch(a.name.replace(Regex("[^A-Za-z0-9_-]"), "_") + ".agent.json") }) { Text("Share") }
                            var confirm by remember(a.id) { mutableStateOf(false) }
                            TextButton(onClick = { if (confirm) hub.deleteAgent(a) else confirm = true }) { Text(if (confirm) "Tap again" else "Delete") }
                        }
                    }
                }
            }
        } else AgentEditor(hub, ed)
        Spacer(Modifier.height(24.dp))
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AgentEditor(hub: LmHub, a0: Agent) {
    var name by remember(a0.id) { mutableStateOf(a0.name) }
    var base by remember(a0.id) { mutableStateOf(a0.base) }
    var persona by remember(a0.id) { mutableStateOf(a0.persona) }
    var examples by remember(a0.id) { mutableStateOf(a0.examples) }
    fun current() = a0.copy(name = name.ifBlank { "Agent" }, base = base, persona = persona, examples = examples)
    val busy = hub.training || hub.drafting
    val d = hub.device
    val be = hub.installed.firstOrNull { it.id == base }

    SectionTitle("Agent")
    TextButton(onClick = { hub.saveAgent(current()); hub.editAgent = null }, enabled = !busy) { Text("← Save and back to the list") }
    OutlinedTextField(name, { name = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Name") }, enabled = !busy)
    Text("Base model", modifier = Modifier.padding(top = 8.dp))
    FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        for (m in hub.installed) ChoiceButton(m.label, base == m.id) { if (!busy) base = m.id }
    }
    if (be != null && d != null) {
        val need = be.need(1024).weights + be.need(1024).training
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
            VerdictChip(Estimator.verdict(need, d.budget), "Training: ")
            Text("needs ~${Estimator.gb(need)}" + (Estimator.trainSecondsPerStep(be.params, 128, d)?.let { " · ~%.0f s per step".format(it) } ?: " · run the speed test in Device for a time estimate"), fontSize = 12.sp)
        }
    }
    OutlinedTextField(persona, { persona = it }, Modifier.fillMaxWidth(), minLines = 2, label = { Text("Persona (system prompt)") }, enabled = !busy)
    OutlinedTextField(examples, { examples = it }, Modifier.fillMaxWidth(), minLines = 6, enabled = !busy,
        label = { Text("Example conversations") },
        placeholder = { Text("User: Who are you?\nAssistant: Arr, I be Captain Byte!\n\nUser: …\nAssistant: …") })
    Text("${hub.parseExamples(examples).size} examples. Format: lines starting with User: and Assistant:.", style = MaterialTheme.typography.bodySmall)
    OutlinedButton(onClick = { hub.draftExamples(current()) { examples = if (examples.isBlank()) it else examples.trim() + "\n\n" + it } }, enabled = !busy && be != null) {
        Text(if (hub.drafting) "Drafting…" else "Draft examples with the model")
    }
    SectionTitle("Training (LoRA)")
    Text("Steps: ${hub.trainSteps.roundToInt()}")
    Slider(hub.trainSteps, { hub.trainSteps = it }, valueRange = 10f..300f, enabled = !busy)
    Text("Learning rate: %.0e".format(10.0.pow(hub.trainLrExp.toDouble())))
    Slider(hub.trainLrExp, { hub.trainLrExp = (it * 10).roundToInt() / 10f }, valueRange = -4f..-2.5f, enabled = !busy)
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        if (hub.training) Button(onClick = hub::stopTraining) { Text("Stop (saves)") }
        else Button(onClick = { hub.trainAgent(current()) }, enabled = !busy && be != null) { Text(if (hub.hasAdapter(a0)) "Train more" else "Train") }
    }
    if (hub.trainStatus.isNotEmpty()) Text(hub.trainStatus, color = HUD)
    if (hub.trainLosses.size >= 2) LossChart(hub.trainLosses)
}
