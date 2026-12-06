package dev.gpt2interp

import android.widget.Toast
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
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
// One look everywhere: the Fold Lab night with glass panels (same palette as the iPhone page).
private val FoldColors = darkColorScheme(
    primary = Fold.Cyan, onPrimary = Fold.Bg, primaryContainer = Color(0xFF123B48), onPrimaryContainer = Color(0xFFD2F8FC),
    secondary = Fold.Orange, onSecondary = Color(0xFF2A1000), secondaryContainer = Color(0xFF47270F), onSecondaryContainer = Color(0xFFFFDCC8),
    tertiary = Fold.Violet, onTertiary = Color(0xFF1C0E44), tertiaryContainer = Color(0xFF2B2160), onTertiaryContainer = Color(0xFFE6DEFF),
    background = Fold.Bg, onBackground = Fold.Ink,
    surface = Color(0xFF0A0E1A), onSurface = Fold.Ink, surfaceVariant = Color(0xFF161C30), onSurfaceVariant = Fold.Ink2,
    surfaceContainerLowest = Color(0xFF080B16), surfaceContainerLow = Color(0xFF0D1222), surfaceContainer = Color(0xFF111729),
    surfaceContainerHigh = Color(0xFF161D33), surfaceContainerHighest = Color(0xFF1C243E),
    inverseSurface = Fold.Ink, inverseOnSurface = Fold.Bg,
    outline = Color(0xFF39425C), outlineVariant = Color(0xFF232B42), error = Color(0xFFFF6B7A), onError = Color(0xFF2A0008),
)

private val FoldType = Typography().let { t ->
    t.copy(
        displaySmall = t.displaySmall.copy(fontWeight = FontWeight.Bold, letterSpacing = (-1).sp),
        headlineLarge = t.headlineLarge.copy(fontWeight = FontWeight.Bold, letterSpacing = (-0.8).sp),
        headlineMedium = t.headlineMedium.copy(fontWeight = FontWeight.Bold, fontSize = 27.sp, letterSpacing = (-0.6).sp),
        headlineSmall = t.headlineSmall.copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.4).sp),
        titleLarge = t.titleLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.3).sp),
        titleMedium = t.titleMedium.copy(fontWeight = FontWeight.SemiBold),
        bodyLarge = t.bodyLarge.copy(lineHeight = 24.sp),
        bodyMedium = t.bodyMedium.copy(lineHeight = 21.sp),
        labelLarge = t.labelLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = 0.2.sp),
    )
}

private val FoldShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp), small = RoundedCornerShape(12.dp), medium = RoundedCornerShape(18.dp),
    large = RoundedCornerShape(24.dp), extraLarge = RoundedCornerShape(30.dp),
)

/** The app is dark glass only; [mode] is kept for old settings and ignored. */
@Composable
@Suppress("UNUSED_PARAMETER")
fun AppTheme(mode: Int, content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = FoldColors, typography = FoldType, shapes = FoldShapes, content = content)
}

// ---------------------------------------------------------------- shell
private data class Dest(val label: String, val icon: ImageVector)

@Composable
fun App(vm: AppViewModel) {
    val hub = vm.hub
    LaunchedEffect(Unit) { hub.refreshDevice(); hub.refreshInstalled(); hub.refreshHistory() }
    val dests = listOf(Dest("Chat", Icons.Filled.Home), Dest("Play", Icons.Filled.Face), Dest("Advanced", Icons.Filled.Settings))
    var current by rememberSaveable { mutableStateOf(DebugShots.tab ?: "Chat") }
    if (dests.none { it.label == current }) current = "Chat"
    val go: (String) -> Unit = { current = it }

    // Keep the screen on while something long runs.
    val view = LocalView.current
    val busy = vm.modelState is ModelState.Downloading || vm.modelState is ModelState.Working ||
        hub.task != null || hub.training || hub.chatBusy || vm.training
    DisposableEffect(busy) { view.keepScreenOn = busy; onDispose { view.keepScreenOn = false } }

    Surface(Modifier.fillMaxSize(), color = Fold.Bg) {
        if (!hub.onboarded && hub.installed.isEmpty() && !DebugShots.skipWelcome) { WelcomeScreen(vm) { current = it }; return@Surface }
        Aurora(Modifier.fillMaxSize())
        BoxWithConstraints(Modifier.fillMaxSize().safeDrawingPadding()) {
            val wide = maxWidth >= 600.dp
            val content: @Composable () -> Unit = {
                Box(Modifier.fillMaxSize().padding(horizontal = 16.dp)) {
                    when (current) {
                        "Chat" -> ChatScreen(vm) { go("Advanced") }
                        "Play" -> PlayScreen(vm) { go("Chat") }
                        else -> AdvancedScreen(vm) { go("Chat") }
                    }
                }
            }
            if (wide) Row(Modifier.fillMaxSize()) {
                Column(Modifier.padding(start = 12.dp, top = 12.dp, bottom = 12.dp).width(88.dp).fillMaxHeight()
                    .glass(RoundedCornerShape(28.dp)).padding(vertical = 14.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    BrandMark()
                    Spacer(Modifier.height(22.dp))
                    for (d in dests) NavItem(d, current == d.label, vertical = true) { go(d.label) }
                }
                Box(Modifier.weight(1f).padding(start = 8.dp)) { content() }
            } else Column(Modifier.fillMaxSize()) {
                Box(Modifier.weight(1f)) { content() }
                Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp).glass(RoundedCornerShape(26.dp)).padding(5.dp),
                    horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    for (d in dests) Box(Modifier.weight(1f)) { NavItem(d, current == d.label, vertical = false) { go(d.label) } }
                }
            }
        }
    }
}

/** The small gradient mark at the top of the rail. */
@Composable
private fun BrandMark() {
    Box(Modifier.size(44.dp).clip(RoundedCornerShape(14.dp)).background(Fold.grad), contentAlignment = Alignment.Center) {
        Text("FL", color = Fold.Bg, fontWeight = FontWeight.Black, fontSize = 16.sp, letterSpacing = (-0.5).sp)
    }
}

/** One destination in the glass nav: a soft gradient pill marks the current one. */
@Composable
private fun NavItem(d: Dest, selected: Boolean, vertical: Boolean, onClick: () -> Unit) {
    val bg by animateColorAsState(if (selected) Fold.Cyan.copy(alpha = .16f) else Color.Transparent, tween(250), label = "nav")
    val ink by animateColorAsState(if (selected) Fold.Ink else Fold.Ink3, tween(250), label = "navInk")
    val shape = RoundedCornerShape(20.dp)
    val m = Modifier.clip(shape).background(bg, shape)
        .then(if (selected) Modifier.border(1.dp, Brush.linearGradient(listOf(Fold.Cyan.copy(alpha = .5f), Fold.Violet.copy(alpha = .35f))), shape) else Modifier)
        .clickable(onClickLabel = d.label, onClick = onClick)
    if (vertical) Column(m.padding(vertical = 10.dp).width(70.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Icon(d.icon, d.label, tint = if (selected) Fold.Cyan else ink, modifier = Modifier.size(24.dp))
        Text(d.label, color = ink, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(top = 4.dp))
    } else Row(m.fillMaxWidth().padding(vertical = 11.dp), horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
        Icon(d.icon, d.label, tint = if (selected) Fold.Cyan else ink, modifier = Modifier.size(22.dp))
        if (selected) Text(d.label, color = ink, fontSize = 14.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(start = 8.dp))
    }
}

@Composable
fun Segments(items: List<String>, selected: Int, onSelect: (Int) -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 8.dp).glass(RoundedCornerShape(50)).padding(4.dp)) {
        items.forEachIndexed { i, s ->
            val sel = i == selected
            val shape = RoundedCornerShape(50)
            Box(Modifier.weight(1f).clip(shape).then(if (sel) Modifier.background(Fold.gradH, shape) else Modifier)
                .clickable { onSelect(i) }.padding(vertical = 10.dp), contentAlignment = Alignment.Center) {
                Text(s, color = if (sel) Fold.Bg else Fold.Ink2, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
            }
        }
    }
}

@Composable
fun SoftCard(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Column(modifier.fillMaxWidth().padding(vertical = 6.dp).glass(RoundedCornerShape(24.dp)).padding(18.dp)) { content() }
}

// ---------------------------------------------------------------- models
@Composable
fun ModelsScreen(vm: AppViewModel, goChat: () -> Unit) {
    var seg by rememberSaveable { mutableIntStateOf(0) }
    Column(Modifier.fillMaxSize()) {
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
        SoftCard {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Research tools in chat", fontWeight = FontWeight.SemiBold)
                    Text("Adds generation settings, token confidence, the raw prompt and context usage to the Chat menu.", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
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
            TextButton(onClick = { if (++taps >= 7) { hub.setDev(true); taps = 0; Toast.makeText(ctx, "Research tools on", Toast.LENGTH_SHORT).show() } }) {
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
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 0.dp)) {
            Spacer(Modifier.weight(1f))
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
