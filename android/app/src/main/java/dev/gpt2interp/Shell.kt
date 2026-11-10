package dev.gpt2interp

import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Build
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Star
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

// ---------------------------------------------------------------- theme
private val Cyan = Color(0xFF46CDDC)
private val Orange = Color(0xFFFF9150)
private val Violet = Color(0xFFA78BFA)

private val DarkColors = darkColorScheme(
    primary = Cyan, onPrimary = Color(0xFF00191D), primaryContainer = Color(0xFF103A44), onPrimaryContainer = Color(0xFFCDF6FB),
    secondary = Orange, onSecondary = Color(0xFF2A1000), secondaryContainer = Color(0xFF4A2410), onSecondaryContainer = Color(0xFFFFDCC8),
    tertiary = Violet, onTertiary = Color(0xFF1C0E44),
    background = Color(0xFF070B14), onBackground = Color(0xFFE6EDF7),
    surface = Color(0xFF0B1220), onSurface = Color(0xFFE6EDF7), surfaceVariant = Color(0xFF172234), onSurfaceVariant = Color(0xFFA9B6C9),
    surfaceContainer = Color(0xFF101A2B), surfaceContainerHigh = Color(0xFF15213A), surfaceContainerLow = Color(0xFF0D1626),
    outline = Color(0xFF3A4A63), outlineVariant = Color(0xFF243247), error = Color(0xFFFF6B6B),
)
private val LightColors = lightColorScheme(
    primary = Color(0xFF00838F), onPrimary = Color.White, primaryContainer = Color(0xFFCDF2F6), onPrimaryContainer = Color(0xFF002A2F),
    secondary = Color(0xFFE8743B), secondaryContainer = Color(0xFFFFE2D2), tertiary = Color(0xFF6D4AFF),
    background = Color(0xFFF6F8FB), surface = Color.White, surfaceVariant = Color(0xFFE8EDF4), onSurfaceVariant = Color(0xFF4A5568),
    surfaceContainer = Color(0xFFF0F3F8), surfaceContainerHigh = Color(0xFFE9EEF5), surfaceContainerLow = Color(0xFFF5F7FA),
    outline = Color(0xFFB8C2D0), outlineVariant = Color(0xFFDDE3EB),
)

@Composable
fun AppTheme(mode: Int, content: @Composable () -> Unit) {
    val dark = when (mode) { 1 -> true; 2 -> false; else -> isSystemInDarkTheme() }
    MaterialTheme(colorScheme = if (dark) DarkColors else LightColors, content = content)
}

// ---------------------------------------------------------------- shell
private data class Dest(val label: String, val icon: ImageVector)

@Composable
fun App(vm: AppViewModel) {
    val hub = vm.hub
    LaunchedEffect(Unit) { hub.refreshDevice(); hub.refreshInstalled(); hub.refreshHistory() }
    val dests = buildList {
        add(Dest("Chat", Icons.Filled.Home)); add(Dest("Agents", Icons.Filled.Face)); add(Dest("Models", Icons.Filled.Star))
        if (hub.devMode) add(Dest("Lab", Icons.Filled.Build))
        add(Dest("Settings", Icons.Filled.Settings))
    }
    var current by rememberSaveable { mutableStateOf("Chat") }
    if (dests.none { it.label == current }) current = "Chat"
    val go: (String) -> Unit = { current = it }

    // Keep the screen on while something long runs.
    val view = LocalView.current
    val busy = vm.modelState is ModelState.Downloading || vm.modelState is ModelState.Working ||
        hub.task != null || hub.training || hub.chatBusy || vm.training
    DisposableEffect(busy) { view.keepScreenOn = busy; onDispose { view.keepScreenOn = false } }

    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        if (!hub.onboarded && hub.installed.isEmpty()) { WelcomeScreen(vm) { hub.finishOnboarding(); current = "Models" }; return@Surface }
        BoxWithConstraints(Modifier.fillMaxSize().safeDrawingPadding()) {
            val wide = maxWidth >= 600.dp
            val content: @Composable () -> Unit = {
                Box(Modifier.fillMaxSize().padding(horizontal = 16.dp)) {
                    when (current) {
                        "Chat" -> ChatScreen(vm) { go("Models") }
                        "Agents" -> AgentsScreen(vm, { go("Chat") }, { go("Models") })
                        "Models" -> ModelsScreen(vm) { go("Chat") }
                        "Lab" -> LabScreen(vm)
                        else -> SettingsScreen(vm)
                    }
                }
            }
            if (wide) Row(Modifier.fillMaxSize()) {
                NavigationRail(containerColor = MaterialTheme.colorScheme.surfaceContainerLow) {
                    Spacer(Modifier.height(12.dp))
                    for (d in dests) NavigationRailItem(selected = current == d.label, onClick = { go(d.label) },
                        icon = { Icon(d.icon, d.label) }, label = { Text(d.label) })
                }
                content()
            } else Column(Modifier.fillMaxSize()) {
                Box(Modifier.weight(1f)) { content() }
                NavigationBar(windowInsets = WindowInsets(0), containerColor = MaterialTheme.colorScheme.surfaceContainerLow) {
                    for (d in dests) NavigationBarItem(selected = current == d.label, onClick = { go(d.label) },
                        icon = { Icon(d.icon, d.label) }, label = { Text(d.label, fontSize = 11.sp) })
                }
            }
        }
    }
}

@Composable
fun Segments(items: List<String>, selected: Int, onSelect: (Int) -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 8.dp).background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(50)).padding(3.dp)) {
        items.forEachIndexed { i, s ->
            val sel = i == selected
            TextButton(onClick = { onSelect(i) }, modifier = Modifier.weight(1f)
                .background(if (sel) MaterialTheme.colorScheme.primary else Color.Transparent, RoundedCornerShape(50))) {
                Text(s, color = if (sel) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 13.sp, maxLines = 1)
            }
        }
    }
}

@Composable
fun SoftCard(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Card(modifier.fillMaxWidth().padding(vertical = 4.dp), shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)) {
        Column(Modifier.padding(16.dp)) { content() }
    }
}

// ---------------------------------------------------------------- welcome
@Composable
fun WelcomeScreen(vm: AppViewModel, onDone: () -> Unit) {
    val hub = vm.hub
    LaunchedEffect(Unit) { hub.refreshDevice() }
    val rec = hub.recommendedStarter()
    Column(Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState()).padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(32.dp))
        Box(Modifier.size(72.dp).background(MaterialTheme.colorScheme.primaryContainer, RoundedCornerShape(24.dp)), contentAlignment = Alignment.Center) {
            Icon(Icons.Filled.Star, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(36.dp))
        }
        Spacer(Modifier.height(20.dp))
        Text("Your AI, on your phone", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.SemiBold, textAlign = TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        Text("Chat with open AI models that run entirely on this device — private and offline. Create your own agents, " +
            "and look inside the model's neurons as it thinks.", textAlign = TextAlign.Center, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(24.dp))
        hub.device?.let { d ->
            SoftCard {
                Text("Your phone", fontWeight = FontWeight.SemiBold)
                Text("${d.model} · ${Estimator.gb(d.totalRam)} RAM · ${Estimator.gb(d.budget)} available for AI · ${Estimator.gb(d.storageFree)} free storage",
                    color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 14.sp)
            }
        }
        if (rec != null) SoftCard {
            val (m, q8) = rec
            val need = Estimator.roughNeed(m.params, if (q8) "I8" else m.dtype)
            Text("Recommended for your phone", fontWeight = FontWeight.SemiBold)
            Text("${m.repo.substringAfter('/')} · ${m.sizeLabel} parameters${if (q8) " · compressed to 8-bit" else ""} · ${Estimator.gb(need.weights)} download",
                color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 14.sp)
            Spacer(Modifier.height(8.dp))
            Button(onClick = { hub.install(m, q8); onDone() }, modifier = Modifier.fillMaxWidth()) { Text("Download and start") }
        }
        TextButton(onClick = onDone) { Text("Choose a model myself") }
        Text("Wi-Fi recommended. Models are downloaded once from Hugging Face.", fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
    }
}

// ---------------------------------------------------------------- models
@Composable
fun ModelsScreen(vm: AppViewModel, goChat: () -> Unit) {
    var seg by rememberSaveable { mutableIntStateOf(0) }
    Column(Modifier.fillMaxSize()) {
        Text("Models", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(top = 12.dp))
        Segments(listOf("On this phone", "Get more"), seg) { seg = it }
        Box(Modifier.weight(1f)) { if (seg == 0) DeviceScreen(vm, goChat) else LibraryScreen(vm) }
    }
}

// ---------------------------------------------------------------- settings
@Composable
fun SettingsScreen(vm: AppViewModel) {
    val hub = vm.hub
    val uri = LocalUriHandler.current
    var token by remember { mutableStateOf(hub.hfToken) }
    var taps by remember { mutableIntStateOf(0) }
    val ctx = LocalContext.current
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        Text("Settings", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(vertical = 12.dp))
        SoftCard {
            Text("Appearance", fontWeight = FontWeight.SemiBold)
            Segments(listOf("System", "Dark", "Light"), hub.themeMode) { hub.setTheme(it) }
        }
        SoftCard {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Developer mode", fontWeight = FontWeight.SemiBold)
                    Text("Adds the Lab (GPT-2 interpretability tools, self-test, device details), generation settings, " +
                        "token confidence and the raw prompt in Chat.", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Switch(hub.devMode, { hub.setDev(it) })
            }
        }
        SoftCard {
            Text("Hugging Face", fontWeight = FontWeight.SemiBold)
            Text("Only needed for gated models: log in on Hugging Face, accept the model's terms, then paste a Read token.",
                fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
            OutlinedTextField(token, { token = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("Access token") },
                visualTransformation = PasswordVisualTransformation())
            Row { Button(onClick = { hub.saveToken(token); Toast.makeText(ctx, "Saved", Toast.LENGTH_SHORT).show() }) { Text("Save") }
                TextButton(onClick = { uri.openUri("https://huggingface.co/settings/tokens") }) { Text("Get a token") } }
        }
        SoftCard {
            Text("Storage", fontWeight = FontWeight.SemiBold)
            val used = vm.hub.installed.sumOf { e -> e.files.sumOf { java.io.File(e.dir(ctx.filesDir), it).length() } }
            Text("Models use ${Estimator.gb(used)} · ${Estimator.gb(hub.device?.storageFree ?: 0)} free", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("Delete models in Models → On this phone.", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        SoftCard {
            Text("About", fontWeight = FontWeight.SemiBold)
            Text("GPT-2 Interp ${BuildConfigInfo.version} · everything runs on this phone with our own engine; nothing you type leaves the device.",
                fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(top = 4.dp))
            TextButton(onClick = { if (++taps >= 7) { hub.setDev(true); taps = 0; Toast.makeText(ctx, "Developer mode on", Toast.LENGTH_SHORT).show() } }) {
                Text("Version ${BuildConfigInfo.version}", fontSize = 12.sp)
            }
        }
        Spacer(Modifier.height(24.dp))
    }
}

// ---------------------------------------------------------------- lab (developer mode)
@Composable
fun LabScreen(vm: AppViewModel) {
    var seg by rememberSaveable { mutableIntStateOf(0) }
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val save = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { u ->
        if (u != null) scope.launch {
            val json = vm.exportExperiment()
            withContext(Dispatchers.IO) { ctx.contentResolver.openOutputStream(u)?.use { it.write(json.toByteArray()) } }
            Toast.makeText(ctx, "Experiment saved", Toast.LENGTH_SHORT).show()
        }
    }
    val load = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { u ->
        if (u != null) scope.launch {
            val msg = try {
                val text = withContext(Dispatchers.IO) { ctx.contentResolver.openInputStream(u)?.use { it.readBytes().toString(Charsets.UTF_8) } ?: "" }
                vm.importExperiment(text)
            } catch (e: Exception) { "Could not load: ${e.message}" }
            Toast.makeText(ctx, msg, Toast.LENGTH_LONG).show()
        }
    }
    Column(Modifier.fillMaxSize()) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
            Text("Lab", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
            TextButton(onClick = { save.launch("experiment.json") }) { Text("Save experiment") }
            TextButton(onClick = { load.launch(arrayOf("application/json", "*/*")) }) { Text("Load") }
        }
        Row(Modifier.fillMaxWidth()) {
            val items = listOf("Internals", "Generate", "Train", "GPT-2", "Self-test", "Device")
            androidx.compose.material3.ScrollableTabRow(selectedTabIndex = seg, edgePadding = 0.dp, containerColor = Color.Transparent) {
                items.forEachIndexed { i, s -> androidx.compose.material3.Tab(selected = seg == i, onClick = { seg = i }, text = { Text(s) }) }
            }
        }
        HorizontalDivider()
        Box(Modifier.weight(1f)) {
            when (seg) {
                0 -> InternalsScreen(vm) { seg = 3 }
                1 -> GenerateScreen(vm) { seg = 3 }
                2 -> TrainScreen(vm) { seg = 3 }
                3 -> ModelScreen(vm)
                4 -> SelfTestScreen(vm) { seg = 3 }
                else -> DeviceDetails(vm)
            }
        }
    }
}

@Composable
fun DeviceDetails(vm: AppViewModel) {
    val hub = vm.hub
    LaunchedEffect(Unit) { hub.refreshDevice() }
    val d = hub.device
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(vertical = 8.dp)) {
        if (d == null) { Text("Reading…"); return@Column }
        @Composable fun row(k: String, v: String) = Row(Modifier.fillMaxWidth().padding(vertical = 3.dp)) {
            Text(k, Modifier.weight(1f), color = MaterialTheme.colorScheme.onSurfaceVariant); Text(v, fontWeight = FontWeight.Medium)
        }
        row("Device", d.model); row("Android API", "${d.sdk}"); row("ABI", d.abi); row("CPU cores", "${d.cores}")
        row("RAM total", Estimator.gb(d.totalRam)); row("RAM free now", Estimator.gb(d.availRam)); row("Model budget", Estimator.gb(d.budget))
        row("Storage free", Estimator.gb(d.storageFree)); row("Heat", d.thermalLabel); row("Battery", "${d.battery}%${if (d.charging) " charging" else ""}")
        row("Memory bandwidth", if (d.bandwidthGBs > 0) "%.1f GB/s".format(d.bandwidthGBs) else "not measured")
        row("Compute", if (d.gflops > 0) "%.1f GFLOPS".format(d.gflops) else "not measured")
        Spacer(Modifier.height(8.dp))
        OutlinedButton(onClick = hub::runBenchmark, enabled = !hub.benchRunning) { Text(if (hub.benchRunning) "Testing…" else "Run speed test") }
        Text("Estimates use these numbers: tokens/s ≈ 0.55 × bandwidth ÷ model bytes; a model fits when weights + KV cache + 0.3 GB ≤ 75% of the budget.",
            fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.widthIn(max = 640.dp).padding(top = 8.dp))
    }
}
