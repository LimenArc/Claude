package dev.gpt2interp

import android.content.Context
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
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
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.ScrollableTabRow
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.viewmodel.compose.viewModel
import java.io.File
import kotlin.math.roundToInt

/** Saves the stack trace of a crash so the next launch can show it. */
object CrashLog {
    private fun file(ctx: Context) = File(ctx.filesDir, "last_crash.txt")
    fun install(ctx: Context) {
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            runCatching { file(ctx).writeText("${BuildConfigInfo.version}\n${e.stackTraceToString()}".take(4000)) }
            previous?.uncaughtException(t, e)
        }
    }
    fun read(ctx: Context): String? = file(ctx).takeIf { it.exists() }?.readText()
    fun clear(ctx: Context) { file(ctx).delete() }
}

object BuildConfigInfo { const val version = "v5.0" }

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        CrashLog.install(applicationContext)
        enableEdgeToEdge()
        setContent { AppTheme { App(viewModel()) } }
    }
}

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val ctx = LocalContext.current
    val scheme = when {
        Build.VERSION.SDK_INT >= 31 -> if (dark) dynamicDarkColorScheme(ctx) else dynamicLightColorScheme(ctx)
        dark -> darkColorScheme()
        else -> lightColorScheme()
    }
    MaterialTheme(colorScheme = scheme, content = content)
}

@Composable
fun App(vm: AppViewModel) {
    var tab by rememberSaveable { mutableIntStateOf(2) }
    // Keep the screen on while the model downloads or is being prepared.
    val view = LocalView.current
    val busySetup = vm.modelState is ModelState.Downloading || vm.modelState is ModelState.Working ||
        vm.hub.task != null || vm.hub.training || vm.hub.chatBusy || vm.training
    DisposableEffect(busySetup) {
        view.keepScreenOn = busySetup
        onDispose { view.keepScreenOn = false }
    }
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.fillMaxSize().safeDrawingPadding()) {
            @Suppress("DEPRECATION")
            ScrollableTabRow(selectedTabIndex = tab, edgePadding = 8.dp) {
                listOf("Device", "Library", "Chat", "Agents", "GPT-2", "Generate", "Internals", "Train", "Self-test").forEachIndexed { i, title ->
                    Tab(selected = tab == i, onClick = { tab = i }, text = { Text(title) })
                }
            }
            Column(Modifier.fillMaxSize().padding(horizontal = 16.dp)) {
                when (tab) {
                    0 -> DeviceScreen(vm) { tab = 2 }
                    1 -> LibraryScreen(vm)
                    2 -> ChatScreen(vm) { tab = 1 }
                    3 -> AgentsScreen(vm, { tab = 2 }, { tab = 1 })
                    4 -> ModelScreen(vm)
                    5 -> GenerateScreen(vm) { tab = 4 }
                    6 -> InternalsScreen(vm) { tab = 4 }
                    7 -> TrainScreen(vm) { tab = 4 }
                    else -> SelfTestScreen(vm) { tab = 4 }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- Model tab
@Composable
fun ModelScreen(vm: AppViewModel) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Spacer(Modifier.height(4.dp))
        Text("GPT-2 small (124M parameters)", style = MaterialTheme.typography.titleLarge)
        Text("The app runs its own GPT-2 forward pass (C++), with a TransformerLens-style hook at every step. " +
            "The official weights (548 MB) are downloaded once from Hugging Face; after that everything runs offline.",
            style = MaterialTheme.typography.bodyMedium)

        vm.lastCrash?.let { crash ->
            Card {
                Column(Modifier.padding(12.dp)) {
                    Text("The app crashed last time. A screenshot of this helps fix it:", fontWeight = FontWeight.Bold)
                    SelectionContainer { Text(crash.take(1200), fontFamily = FontFamily.Monospace, fontSize = 10.sp) }
                    OutlinedButton(onClick = vm::dismissCrash) { Text("Dismiss") }
                }
            }
        }

        when (val s = vm.modelState) {
            ModelState.Checking -> Row(verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(Modifier.padding(end = 12.dp)); Text("Checking…")
            }
            is ModelState.NeedsDownload -> {
                if (s.partialBytes > 0) Text("Partly downloaded: ${s.partialBytes / 1_000_000} of ${ModelFiles.SIZE / 1_000_000} MB")
                Text("Needs about 1.1 GB of free space during setup (500 MB afterwards). Wi-Fi recommended.")
                Button(onClick = vm::setUpModel) { Text(if (s.partialBytes > 0) "Resume download" else "Download model (548 MB)") }
            }
            is ModelState.Downloading -> {
                val frac = s.bytes.toFloat() / ModelFiles.SIZE
                Text("Downloading… ${s.bytes / 1_000_000} / ${ModelFiles.SIZE / 1_000_000} MB (${(frac * 100).roundToInt()}%)")
                LinearProgressIndicator(progress = { frac }, modifier = Modifier.fillMaxWidth())
                Text("Keep the app open. If it gets interrupted, it resumes where it stopped.", style = MaterialTheme.typography.bodySmall)
                OutlinedButton(onClick = vm::cancelSetup) { Text("Cancel") }
            }
            is ModelState.Working -> {
                Text(s.label)
                if (s.progress != null) LinearProgressIndicator(progress = { s.progress }, modifier = Modifier.fillMaxWidth())
                else LinearProgressIndicator(Modifier.fillMaxWidth())
            }
            ModelState.Ready -> {
                Text("✓ Model loaded and ready", color = okColor(), fontWeight = FontWeight.Bold)
                Text("Open the Internals tab to watch neurons and attention, and to change them.")
            }
            is ModelState.Failed -> {
                Text(s.message, color = MaterialTheme.colorScheme.error)
                Button(onClick = vm::setUpModel) { Text("Retry") }
            }
        }
        Text("App ${BuildConfigInfo.version}", style = MaterialTheme.typography.labelSmall)
    }
}

@Composable
fun NotReadyCard(goToModel: () -> Unit) {
    Card(Modifier.fillMaxWidth().padding(vertical = 8.dp)) {
        Column(Modifier.padding(12.dp)) {
            Text("The model isn't set up yet.")
            Button(onClick = goToModel) { Text("Go to Model tab") }
        }
    }
}

@Composable
fun okColor() = if (isSystemInDarkTheme()) Color(0xFF7BD88F) else Color(0xFF1B7F3B)

/** Makes spaces and newlines visible in a token. */
fun visible(token: String) = token.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥").ifEmpty { "∅" }

// ---------------------------------------------------------------- Generate tab
@Composable
fun GenerateScreen(vm: AppViewModel, goToModel: () -> Unit) {
    // Unfolded (wide) screen: two panes side by side. Folded: one scrolling column.
    BoxWithConstraints(Modifier.fillMaxSize()) {
        if (maxWidth >= 600.dp) {
            Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) { PromptPanel(vm, goToModel) }
                Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) { InsightPanel(vm) }
            }
        } else {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
                PromptPanel(vm, goToModel)
                InsightPanel(vm)
            }
        }
    }
}

@Composable
fun ColumnScope.PromptPanel(vm: AppViewModel, goToModel: () -> Unit) {
    val ready = vm.modelState is ModelState.Ready
    Spacer(Modifier.height(8.dp))
    if (!ready) NotReadyCard(goToModel)
    if (vm.interventions.isNotEmpty()) {
        Card(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
            Column(Modifier.padding(12.dp)) {
                Text("${vm.interventions.size} change(s) to the model are active, and generation uses them:", fontWeight = FontWeight.Bold)
                vm.interventions.forEach { Text("• " + it.label, style = MaterialTheme.typography.bodySmall) }
                OutlinedButton(onClick = vm::clearAllInterventions, enabled = !vm.generating) { Text("Remove all") }
            }
        }
    }
    OutlinedTextField(
        value = vm.prompt, onValueChange = { vm.prompt = it }, label = { Text("Prompt") },
        modifier = Modifier.fillMaxWidth(), minLines = 3, enabled = !vm.generating,
    )
    Spacer(Modifier.height(8.dp))
    Text("Tokens to generate: ${vm.maxNewTokens.roundToInt()}")
    Slider(value = vm.maxNewTokens, onValueChange = { vm.maxNewTokens = it }, valueRange = 1f..200f, enabled = !vm.generating)
    Text("Temperature: ${"%.2f".format(vm.temperature)}" + if (vm.temperature < 0.01f) " (always the top token)" else "")
    Slider(value = vm.temperature, onValueChange = { vm.temperature = it }, valueRange = 0f..1.5f, enabled = !vm.generating)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (vm.generating) {
            Button(onClick = vm::stopGenerating) { Text("Stop") }
        } else {
            OutlinedButton(onClick = { vm.generate(0) }, enabled = ready) { Text("Predict next") }
            Button(onClick = { vm.generate(vm.maxNewTokens.roundToInt()) }, enabled = ready) { Text("Generate") }
        }
    }
    vm.genError?.let { Text("Error: $it", color = MaterialTheme.colorScheme.error) }
    if (vm.outputPrompt.isNotEmpty()) {
        Spacer(Modifier.height(8.dp))
        Card(Modifier.fillMaxWidth()) {
            SelectionContainer {
                Text(
                    buildAnnotatedString {
                        append(vm.outputPrompt)
                        withStyle(SpanStyle(color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.Bold)) {
                            append(vm.outputGenerated)
                        }
                    },
                    modifier = Modifier.padding(12.dp),
                )
            }
        }
        Text(vm.stats, style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(vertical = 4.dp))
    }
    Spacer(Modifier.height(8.dp))
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ColumnScope.InsightPanel(vm: AppViewModel) {
    Spacer(Modifier.height(8.dp))
    vm.liveBrain?.let { brain ->
        var web by remember { mutableStateOf<WebGraph?>(null) }
        LaunchedEffect(brain) { web = vm.buildWeb(brain) }
        NeuralWeb(web, vm.interventions.filterIsInstance<Iv.Neuron>().map { it.layer * 3072 + it.neuron }.toSet(), -1,
            "\"${visible(vm.liveToken)}\"")
        Text("The whole network on the newest token. It re-lights with every word the model writes.", style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.height(12.dp))
    }
    Text("Next-token predictions", style = MaterialTheme.typography.titleMedium)
    if (vm.predictions.isEmpty()) Text("Tap Predict next or Generate.", style = MaterialTheme.typography.bodySmall)
    for (p in vm.predictions) {
        Row(Modifier.fillMaxWidth().padding(vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(visible(p.text), fontFamily = FontFamily.Monospace, modifier = Modifier.width(120.dp), maxLines = 1)
            LinearProgressIndicator(progress = { p.prob }, modifier = Modifier.weight(1f).padding(horizontal = 8.dp))
            Text("%.1f%%".format(p.prob * 100), modifier = Modifier.width(56.dp))
        }
    }
    if (vm.promptTokens.isNotEmpty()) {
        Spacer(Modifier.height(12.dp))
        Text("Prompt tokens (${vm.promptTokens.size})", style = MaterialTheme.typography.titleMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            vm.promptTokens.forEachIndexed { i, (id, text) ->
                Column(
                    Modifier.background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 2.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Text(visible(text), fontFamily = FontFamily.Monospace, fontSize = 14.sp)
                    Text("$i · $id", fontSize = 9.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
    Spacer(Modifier.height(16.dp))
}

// ---------------------------------------------------------------- Self-test tab
@Composable
fun SelfTestScreen(vm: AppViewModel, goToModel: () -> Unit) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Spacer(Modifier.height(4.dp))
        Text("Checks the tokenizer and the forward pass on this phone against reference numbers " +
            "computed with the official Python implementation.", style = MaterialTheme.typography.bodyMedium)
        if (vm.modelState !is ModelState.Ready) NotReadyCard(goToModel)
        Button(onClick = vm::runSelfTest, enabled = !vm.testRunning && !vm.generating) {
            Text(if (vm.testRunning) "Running…" else "Run self-test")
        }
        if (vm.testRunning) LinearProgressIndicator(Modifier.fillMaxWidth())
        for (line in vm.testLines) {
            val color = when (line.ok) { true -> okColor(); false -> MaterialTheme.colorScheme.error; null -> MaterialTheme.colorScheme.onSurface }
            val mark = when (line.ok) { true -> "✓ "; false -> "✗ "; null -> "• " }
            Column {
                Text(mark + line.label, color = color, fontWeight = FontWeight.Medium)
                if (line.detail.isNotEmpty()) Text(line.detail, style = MaterialTheme.typography.bodySmall)
            }
        }
        Text("App ${BuildConfigInfo.version}", style = MaterialTheme.typography.labelSmall)
        Spacer(Modifier.height(16.dp))
    }
}
