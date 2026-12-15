package dev.gpt2interp

import android.content.Context
import android.content.Intent
import androidx.compose.foundation.background
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import kotlinx.coroutines.delay
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.ui.draw.alpha
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.KeyboardArrowRight
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import java.io.File

// ---------------------------------------------------------------- welcome: two big choices, nothing to configure
private val WELCOME_FACTS = listOf(
    "Nothing you type leaves this phone. It works in airplane mode.",
    "Every word it writes is a vote among a quarter of a million possible pieces of text.",
    "Glass box lights each word by how sure the model was. Tap a word to see what it nearly said.",
    "Play with its brain lets you turn up a concept, like the ocean, and watch it leak into every answer.",
    "Phone remote lets another phone chat with it over the Fold's hotspot while it runs here.",
)

@Composable
fun WelcomeScreen(vm: AppViewModel, onDone: (String) -> Unit) {
    val hub = vm.hub
    var target by rememberSaveable { mutableStateOf<String?>(if (DebugShots.shot == "download") "Chat" else null) }
    val next = LocalContext.current.packageName.endsWith(".next")
    LaunchedEffect(Unit) { hub.refreshDevice() }
    // When the download has finished, go where they wanted.
    LaunchedEffect(target, hub.installed.size, hub.task) {
        val t = target ?: return@LaunchedEffect
        if (hub.task == null && hub.installed.any { it.template != "plain" }) { hub.finishOnboarding(); onDone(t) }
    }
    val t = hub.task ?: DebugShots.fakeTask
    val working = target != null && (t != null || hub.taskError != null)
    val speed = rememberSpeed { (hub.task ?: DebugShots.fakeTask)?.done ?: 0L }
    val orbSize by animateDpAsState(if (working) 176.dp else 132.dp, tween(700), label = "orb")
    Box(Modifier.fillMaxSize().background(Fold.Bg)) {
        Aurora()
        NeuronField(if (working) (t?.progress ?: 0f) else null)
        Column(Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally) {
            Spacer(Modifier.height(28.dp))
            Orb(if (working) (t?.progress ?: 0f) else null, Modifier.size(orbSize))
            Spacer(Modifier.height(22.dp))
            Row(verticalAlignment = Alignment.Bottom) {
                Text("Fold ", color = Fold.Ink, fontSize = 40.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.8).sp)
                Text("Lab", style = TextStyle(brush = Fold.grad, fontSize = 40.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.8).sp))
                if (next) Text("  NEXT", color = Fold.Ink3, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 2.sp,
                    modifier = Modifier.padding(bottom = 9.dp))
            }
            Spacer(Modifier.height(6.dp))
            Text("An AI that lives on your phone", color = Fold.Ink, fontSize = 19.sp, fontWeight = FontWeight.Medium, textAlign = TextAlign.Center)
            Text("Private, works offline, and you can look inside its brain.", color = Fold.Ink2, fontSize = 15.sp, textAlign = TextAlign.Center)
            Spacer(Modifier.height(30.dp))
            AnimatedContent(working, transitionSpec = { fadeIn(tween(450)) togetherWith fadeOut(tween(250)) }, label = "welcome") { busy ->
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    if (busy) DownloadPanel(hub, speed) { hub.cancelTask(); target = null }
                    else {
                        GlassChoice("💬", "Chat", "Ask anything, get help writing, hear a joke", Fold.Cyan) {
                            target = "Chat"; if (hub.oneTapChatReady()) { hub.finishOnboarding(); onDone("Chat") }
                        }
                        Spacer(Modifier.height(14.dp))
                        GlassChoice("🧠", "Play with its brain", "Make it a pirate, make it obsessed with bridges, read its mind", Fold.Violet) {
                            target = "Play"; if (hub.oneTapChatReady()) { hub.finishOnboarding(); onDone("Play") }
                        }
                        Spacer(Modifier.height(24.dp))
                        val m = remember { hub.friendStarter() }
                        Text("Either one downloads ${m.repo.substringAfter('/')} (${Estimator.gb(hub.installSizes(m).first)}), " +
                            "picked to run well on your phone.", fontSize = 13.sp, color = Fold.Ink2, textAlign = TextAlign.Center,
                            modifier = Modifier.widthIn(max = 420.dp))
                        hub.device?.let { d ->
                            Text("${Estimator.gb(d.totalRam)} of memory · ${Estimator.gb(d.storageFree)} free storage", fontSize = 12.sp,
                                color = Fold.Ink3, modifier = Modifier.padding(top = 4.dp))
                        }
                        TextButton(onClick = { hub.finishOnboarding(); onDone("Advanced") }) {
                            Text("I know what I'm doing", fontSize = 13.sp, color = Fold.Ink3)
                        }
                    }
                }
            }
            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun DownloadPanel(hub: LmHub, speed: Float, onCancel: () -> Unit) {
    val t = hub.task ?: DebugShots.fakeTask
    val p = t?.progress
    val err = hub.taskError
    val step = when {
        t == null -> 1
        t.label.startsWith("Downloading") -> 1
        t.label.startsWith("Checking") && t.label.contains(".safetensors") -> 2
        t.label.startsWith("Checking") -> 0
        else -> 3
    }
    var fact by remember { mutableIntStateOf(0) }
    LaunchedEffect(Unit) { while (true) { delay(7000); fact = (fact + 1) % WELCOME_FACTS.size } }
    Column(Modifier.widthIn(max = 480.dp).fillMaxWidth().glass(RoundedCornerShape(26.dp), lit = true).padding(22.dp)) {
        Row(verticalAlignment = Alignment.Bottom) {
            Text(if (p != null && step == 1) "${(p * 100).toInt()}%" else if (err != null) "Paused" else "…",
                style = TextStyle(brush = Fold.grad, fontSize = 44.sp, fontWeight = FontWeight.Bold, letterSpacing = (-1).sp))
            Spacer(Modifier.weight(1f))
            if (t != null && t.total > 0) Text("${Estimator.gb(t.done)} of ${Estimator.gb(t.total)}", color = Fold.Ink2, fontSize = 14.sp,
                modifier = Modifier.padding(bottom = 10.dp))
        }
        Text("Getting your AI ready", color = Fold.Ink, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.height(14.dp))
        GradientBar(if (err != null) 0f else if (step == 1) p else null)
        Spacer(Modifier.height(10.dp))
        val sl = if (t != null && step == 1) speedLine(speed, t.done, t.total) else ""
        Text(sl.ifEmpty { if (step == 2) "Checking every byte arrived intact…" else if (step == 0) "Connecting…" else " " }, color = Fold.Ink2, fontSize = 13.sp)
        Spacer(Modifier.height(16.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf("Connect", "Download", "Verify").forEachIndexed { i, name -> StepChip(name, done = i < step, now = i == step && err == null) }
        }
        Spacer(Modifier.height(18.dp))
        if (err != null) {
            Text(err, color = Fold.Orange, fontSize = 14.sp)
            Spacer(Modifier.height(12.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                GradientButton("Try again") { hub.taskError = null; hub.oneTapChatReady() }
                Spacer(Modifier.width(8.dp))
                TextButton(onClick = { hub.taskError = null; onCancel() }) { Text("Back", color = Fold.Ink2) }
            }
        } else {
            AnimatedContent(fact, transitionSpec = { fadeIn(tween(600)) togetherWith fadeOut(tween(400)) }, label = "fact") { i ->
                Text(WELCOME_FACTS[i], color = Fold.Ink2, fontSize = 14.sp, lineHeight = 20.sp, modifier = Modifier.fillMaxWidth().height(42.dp))
            }
            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("This happens once. Keep the app open; Wi-Fi is best.", color = Fold.Ink3, fontSize = 12.sp, modifier = Modifier.weight(1f))
                TextButton(onClick = onCancel) { Text("Cancel", color = Fold.Ink2, fontSize = 13.sp) }
            }
        }
    }
}

@Composable
private fun StepChip(name: String, done: Boolean, now: Boolean) {
    val shape = RoundedCornerShape(50)
    Row(Modifier.glass(shape, lit = now).padding(horizontal = 12.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(8.dp).clip(shape).background(if (done) Fold.Green else if (now) Fold.Cyan else Fold.Ink3))
        Spacer(Modifier.width(7.dp))
        Text(name, color = if (done || now) Fold.Ink else Fold.Ink3, fontSize = 13.sp)
    }
}

@Composable
fun GradientButton(label: String, enabled: Boolean = true, onClick: () -> Unit) {
    val shape = RoundedCornerShape(50)
    Box(Modifier.alpha(if (enabled) 1f else .35f).clip(shape).background(Fold.gradH, shape).clickable(enabled = enabled, onClick = onClick)
        .padding(horizontal = 22.dp, vertical = 12.dp)) {
        Text(label, color = Fold.Bg, fontWeight = FontWeight.Bold, fontSize = 15.sp)
    }
}

@Composable
private fun GlassChoice(emoji: String, title: String, sub: String, accent: Color, onClick: () -> Unit) {
    val shape = RoundedCornerShape(26.dp)
    Row(Modifier.widthIn(max = 480.dp).fillMaxWidth().glass(shape, lit = true).clickable(onClick = onClick)
        .padding(horizontal = 20.dp, vertical = 22.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(58.dp).clip(RoundedCornerShape(50)).background(Brush.radialGradient(listOf(accent.copy(alpha = .35f), accent.copy(alpha = .06f))))
            .border(1.dp, accent.copy(alpha = .45f), RoundedCornerShape(50)), contentAlignment = Alignment.Center) {
            Text(emoji, fontSize = 28.sp)
        }
        Spacer(Modifier.size(16.dp))
        Column(Modifier.weight(1f)) {
            Text(title, fontSize = 21.sp, fontWeight = FontWeight.Bold, color = Fold.Ink)
            Text(sub, fontSize = 14.sp, color = Fold.Ink2, lineHeight = 19.sp)
        }
        Icon(Icons.Filled.KeyboardArrowRight, null, tint = accent)
    }
}

// ---------------------------------------------------------------- shared headings
/** A big screen title: plain words then a gradient word, with a softer line under it. */
@Composable
fun ScreenTitle(lead: String, glow: String, sub: String? = null) {
    Column(Modifier.padding(top = 18.dp, bottom = 10.dp, start = 4.dp)) {
        Row(verticalAlignment = Alignment.Bottom) {
            if (lead.isNotEmpty()) Text(lead, color = Fold.Ink, fontSize = 32.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.8).sp)
            Text(glow, style = TextStyle(brush = Fold.grad, fontSize = 32.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.8).sp))
        }
        if (sub != null) Text(sub, color = Fold.Ink2, fontSize = 15.sp, lineHeight = 21.sp, modifier = Modifier.padding(top = 6.dp).widthIn(max = 620.dp))
    }
}

/** An emoji on a softly lit glass tile. */
@Composable
fun EmojiTile(emoji: String, size: Int = 52, accent: Color = Fold.Cyan) {
    val shape = RoundedCornerShape((size * .32f).dp)
    Box(Modifier.size(size.dp).clip(shape).background(Brush.linearGradient(listOf(accent.copy(alpha = .22f), Fold.Violet.copy(alpha = .14f))), shape)
        .border(1.dp, accent.copy(alpha = .28f), shape), contentAlignment = Alignment.Center) {
        Text(emoji, fontSize = (size * .5f).sp)
    }
}

// ---------------------------------------------------------------- play: guided challenges
@Composable
fun PlayScreen(vm: AppViewModel, goChat: () -> Unit) {
    val hub = vm.hub
    val accents = listOf(Fold.Cyan, Fold.Violet, Fold.Orange, Fold.Pink, Fold.Green)
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val cols = if (maxWidth >= 600.dp) 2 else 1
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
            ScreenTitle("Play with its ", "brain", "Each card changes something inside the AI, then asks it a question so you can see what happened.")
            val ready = hub.installed.any { it.template != "plain" }
            if (!ready) SoftCard {
                Text("First, your AI needs to download (once).", fontWeight = FontWeight.SemiBold, color = Fold.Ink, fontSize = 16.sp)
                Spacer(Modifier.height(12.dp))
                val t = hub.task
                if (t != null) GradientBar(t.progress, Modifier.fillMaxWidth()) else GradientButton("Download it") { hub.oneTapChatReady() }
            }
            hub.challenges.chunked(cols).forEachIndexed { r, row ->
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    row.forEachIndexed { c, ch ->
                        SoftCard(Modifier.weight(1f)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                EmojiTile(ch.emoji, 56, accents[(r * cols + c) % accents.size])
                                Spacer(Modifier.size(14.dp))
                                Column(Modifier.weight(1f)) {
                                    Text(ch.title, fontWeight = FontWeight.Bold, fontSize = 18.sp, color = Fold.Ink, letterSpacing = (-0.2).sp)
                                    Text(ch.teaches, fontSize = 14.sp, color = Fold.Ink2, lineHeight = 19.sp)
                                }
                            }
                            Text("It will ask: \u201C${ch.prompt}\u201D", fontSize = 13.sp, color = Fold.Cyan.copy(alpha = .9f),
                                modifier = Modifier.padding(top = 12.dp, bottom = 12.dp))
                            GradientButton("Try it", enabled = ready && !hub.chatBusy) { hub.startChallenge(ch); goChat() }
                        }
                    }
                    if (row.size < cols) Spacer(Modifier.weight(1f))
                }
            }
            SoftCard {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    EmojiTile("🎛️", 48, Fold.Orange)
                    Spacer(Modifier.size(14.dp))
                    Text("Make your own", fontWeight = FontWeight.Bold, fontSize = 18.sp, color = Fold.Ink)
                }
                Text("In Chat, tap Dials: slide \"cheerful\", \"formal\", \"pirate\" or \"poetic\", or type anything into \"Obsessed with\". " +
                    "Tap Peek to see what it's thinking about.", fontSize = 14.sp, color = Fold.Ink2, lineHeight = 20.sp, modifier = Modifier.padding(top = 10.dp))
                TextButton(onClick = { hub.resetDials(); goChat() }) { Text("Reset everything and go to Chat", color = Fold.Cyan) }
            }
            Spacer(Modifier.height(24.dp))
        }
    }
}

// ---------------------------------------------------------------- advanced: everything technical, one level down
@Composable
fun AdvancedScreen(vm: AppViewModel, goChat: () -> Unit) {
    var page by rememberSaveable { mutableStateOf<String?>(null) }
    var share by remember { mutableStateOf(false) }
    val ctx = LocalContext.current
    if (page != null) {
        Column(Modifier.fillMaxSize()) {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 6.dp)) {
                IconButton(onClick = { page = null }) { Icon(Icons.Filled.ArrowBack, "Back", tint = Fold.Cyan) }
                Text(page!!, color = Fold.Ink, fontSize = 22.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.4).sp)
            }
            Box(Modifier.weight(1f)) {
                when (page) {
                    "Models" -> ModelsScreen(vm, goChat)
                    "Agents" -> AgentsScreen(vm, goChat) { page = "Models" }
                    "Research lab" -> LabScreen(vm)
                    "Phone remote" -> dev.gpt2interp.remote.ShareScreen { vm.startSharing() }
                    "Agent mode" -> AgentModeScreen(vm) { page = "Models" }
                    "Playground" -> PlaygroundScreen(vm) { page = "Models" }
                    else -> SettingsScreen(vm)
                }
            }
        }
        return
    }
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val cols = if (maxWidth >= 600.dp) 2 else 1
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
            ScreenTitle("", "Advanced", "Models, your own AI characters, the research lab, and using another phone as a remote.")
            val sharing = dev.gpt2interp.remote.RemoteHost.running
            ThisFoldCard(vm.hub, sharing, wide = cols > 1)
            val rows = listOf<Triple<String, String, String>>(
                Triple("📦", "Models", "Download other AI models, see what fits this phone"),
                Triple("🛰️", "Agent mode", "Works on a goal with search, mail and notes; you approve every send"),
                Triple("🎲", "Playground", "Guess the next word, GPT-2 vs Qwen, name a feature, lie detector demo"),
                Triple("🤖", "Agents", "Create and train your own AI characters"),
                Triple("📡", "Phone remote", if (sharing) "On · code ${dev.gpt2interp.remote.RemoteHost.code} · ${dev.gpt2interp.remote.RemoteHost.people} connected"
                    else "Use another phone (A15, iPhone) as a remote over the Fold's hotspot"),
                Triple("🔬", "Research lab", "GPT-2 internals, neuron web, training, self-test, device details"),
                Triple("⚙️", "Settings", "Research tools in chat, Hugging Face token, storage"),
                Triple("📲", "Share this app", "Send it to a friend in a couple of taps"),
            )
            val accents = listOf(Fold.Cyan, Fold.Violet, Fold.Green, Fold.Orange, Fold.Ink2, Fold.Pink)
            rows.chunked(cols).forEachIndexed { r, row ->
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    row.forEachIndexed { c, (emoji, title, sub) ->
                        Box(Modifier.weight(1f)) {
                            val accent = accents[(r * cols + c) % accents.size]
                            val lit = title == "Phone remote" && sharing
                            val go: () -> Unit = { if (title == "Share this app") share = true else page = title }
                            if (cols > 1) MenuTile(emoji, title, sub, accent, lit, go) else MenuRow(emoji, title, sub, accent, lit, go)
                        }
                    }
                    if (row.size < cols) Spacer(Modifier.weight(1f))
                }
            }
            Spacer(Modifier.height(24.dp))
        }
    }
    if (share) AlertDialog(onDismissRequest = { share = false },
        confirmButton = { Button(onClick = { share = false; shareApk(ctx) }) { Text("Share the app") } },
        dismissButton = { TextButton(onClick = { share = false }) { Text("Cancel") } },
        title = { Text("Share with a friend") },
        text = { Text("This sends the app file (about 25 MB) by any app you choose: Quick Share, WhatsApp, email…\n\n" +
            "Your friend then:\n1. Taps the file.\n2. If Android says \"For your security, your phone is not allowed to install unknown apps\", taps Settings and turns on \"Allow from this source\", then goes back.\n" +
            "3. Taps Install. If Play Protect warns about an unknown app, taps \"More details\" → \"Install anyway\".\n\n" +
            "The app downloads its AI on first start, so they'll want Wi-Fi.") })
}

/** Live status of this phone at the top of Advanced: model in use, memory, storage, iPhone sharing. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ThisFoldCard(hub: LmHub, sharing: Boolean, wide: Boolean) {
    val d = hub.device
    val model = hub.installed.firstOrNull { it.id == hub.chatModelId }?.label ?: hub.installed.firstOrNull()?.label ?: "None yet"
    val stats = listOf(
        Triple("🧠", "Chat model", model),
        Triple("⚡", "Memory free", d?.let { Estimator.gb(it.availRam) } ?: "…"),
        Triple("💾", "Storage free", d?.let { Estimator.gb(it.storageFree) } ?: "…"),
        Triple("📡", "Phone remote", if (sharing) "On" else "Off"),
    )
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).glass(RoundedCornerShape(26.dp), lit = true).padding(18.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("This Fold", color = Fold.Ink, fontSize = 19.sp, fontWeight = FontWeight.ExtraBold, modifier = Modifier.weight(1f))
            Text(d?.model ?: "Galaxy Z Fold", color = Fold.Ink3, fontSize = 13.sp, maxLines = 1)
        }
        Spacer(Modifier.height(12.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(10.dp), maxItemsInEachRow = if (wide) 4 else 2) {
            stats.forEach { (emoji, label, value) ->
                Column(Modifier.weight(1f).clip(RoundedCornerShape(18.dp)).background(Fold.Bg.copy(alpha = .45f)).padding(12.dp)) {
                    Text("$emoji  $label", color = Fold.Ink3, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                    Spacer(Modifier.height(4.dp))
                    Text(value, color = if (label == "Phone remote" && sharing) Fold.Green else Fold.Ink, fontSize = if (wide) 19.sp else 16.sp,
                        fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

/** Big menu tile for the unfolded inner screen. */
@Composable
private fun MenuTile(emoji: String, title: String, sub: String, accent: Color, lit: Boolean, onClick: () -> Unit) {
    Column(Modifier.fillMaxWidth().height(170.dp).padding(vertical = 6.dp).glass(RoundedCornerShape(26.dp), lit = lit)
        .clickable(onClick = onClick).padding(18.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            EmojiTile(emoji, 54, accent)
            Spacer(Modifier.weight(1f))
            Icon(Icons.Filled.KeyboardArrowRight, null, tint = Fold.Ink3)
        }
        Spacer(Modifier.weight(1f))
        Text(title, fontWeight = FontWeight.ExtraBold, fontSize = 19.sp, color = Fold.Ink)
        Text(sub, fontSize = 13.sp, color = Fold.Ink2, lineHeight = 18.sp, maxLines = 2, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun MenuRow(emoji: String, title: String, sub: String, accent: Color, lit: Boolean, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp).glass(RoundedCornerShape(24.dp), lit = lit)
        .clickable(onClick = onClick).padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
        EmojiTile(emoji, 50, accent)
        Spacer(Modifier.size(14.dp))
        Column(Modifier.weight(1f)) {
            Text(title, fontWeight = FontWeight.Bold, fontSize = 17.sp, color = Fold.Ink)
            Text(sub, fontSize = 13.sp, color = Fold.Ink2, lineHeight = 18.sp)
        }
        Icon(Icons.Filled.KeyboardArrowRight, null, tint = Fold.Ink3)
    }
}

/** Shares this installed APK (already signed) through the Android share sheet. */
fun shareApk(ctx: Context) {
    val dir = File(ctx.cacheDir, "share").apply { mkdirs() }
    val out = File(dir, "GPT2-Interp-${BuildConfigInfo.version}.apk")
    File(ctx.packageCodePath).copyTo(out, overwrite = true)
    val uri = FileProvider.getUriForFile(ctx, ctx.packageName + ".files", out)
    val send = Intent(Intent.ACTION_SEND).setType("application/vnd.android.package-archive").putExtra(Intent.EXTRA_STREAM, uri)
        .putExtra(Intent.EXTRA_TEXT, "Try this AI app that runs on your phone. Tap the file, allow installing from this source, then Install.")
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    ctx.startActivity(Intent.createChooser(send, "Share the app"))
}
