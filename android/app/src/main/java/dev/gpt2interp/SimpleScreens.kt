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
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
    "Share to iPhone lets friends chat with it from Safari while it runs here.",
)

@Composable
fun WelcomeScreen(vm: AppViewModel, onDone: (String) -> Unit) {
    val hub = vm.hub
    var target by rememberSaveable { mutableStateOf<String?>(null) }
    val next = LocalContext.current.packageName.endsWith(".next")
    LaunchedEffect(Unit) { hub.refreshDevice() }
    // When the download has finished, go where they wanted.
    LaunchedEffect(target, hub.installed.size, hub.task) {
        val t = target ?: return@LaunchedEffect
        if (hub.task == null && hub.installed.any { it.template != "plain" }) { hub.finishOnboarding(); onDone(t) }
    }
    val t = hub.task
    val working = target != null && (t != null || hub.taskError != null)
    val speed = rememberSpeed { hub.task?.done ?: 0L }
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
                        val m = hub.friendStarter()
                        Text("Either one downloads ${m.repo.substringAfter('/')} (${Estimator.gb(Estimator.roughNeed(m.params, m.dtype).weights)}), " +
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
    val t = hub.task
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
private fun GradientButton(label: String, onClick: () -> Unit) {
    val shape = RoundedCornerShape(50)
    Box(Modifier.clip(shape).background(Fold.gradH, shape).clickable(onClick = onClick).padding(horizontal = 22.dp, vertical = 12.dp)) {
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

// ---------------------------------------------------------------- play: guided challenges
@Composable
fun PlayScreen(vm: AppViewModel, goChat: () -> Unit) {
    val hub = vm.hub
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        Text("Play with its brain", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(top = 12.dp))
        Text("Each card changes something inside the AI, then asks it a question so you can see what happened.",
            color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 14.sp)
        Spacer(Modifier.height(8.dp))
        val ready = hub.installed.any { it.template != "plain" }
        if (!ready) SoftCard {
            Text("First, your AI needs to download (once).", fontWeight = FontWeight.SemiBold)
            hub.task?.let { t -> if (t.progress != null) LinearProgressIndicator(progress = { t.progress }, modifier = Modifier.fillMaxWidth()) else LinearProgressIndicator(Modifier.fillMaxWidth()) }
            if (hub.task == null) Button(onClick = { hub.oneTapChatReady() }) { Text("Download it") }
        }
        for (ch in hub.challenges) SoftCard {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(ch.emoji, fontSize = 34.sp)
                Spacer(Modifier.size(14.dp))
                Column(Modifier.weight(1f)) {
                    Text(ch.title, fontWeight = FontWeight.Bold, fontSize = 17.sp)
                    Text(ch.teaches, fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text("It will ask: \"${ch.prompt}\"", fontSize = 12.sp, color = MaterialTheme.colorScheme.primary)
                }
            }
            Button(onClick = { hub.startChallenge(ch); goChat() }, enabled = ready && !hub.chatBusy, modifier = Modifier.padding(top = 8.dp)) { Text("Try it") }
        }
        SoftCard {
            Text("🎛️  Make your own", fontWeight = FontWeight.Bold, fontSize = 17.sp)
            Text("In Chat, tap Dials: slide \"cheerful\", \"formal\", \"pirate\" or \"poetic\", or type anything into \"Obsessed with\". " +
                "Tap Peek to see what it's thinking about.", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
            TextButton(onClick = { hub.resetDials(); goChat() }) { Text("Reset everything and go to Chat") }
        }
        Spacer(Modifier.height(24.dp))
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
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = { page = null }) { Icon(Icons.Filled.ArrowBack, "Back") }
                Text(page!!, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            }
            Box(Modifier.weight(1f)) {
                when (page) {
                    "Models" -> ModelsScreen(vm, goChat)
                    "Agents" -> AgentsScreen(vm, goChat) { page = "Models" }
                    "Research lab" -> LabScreen(vm)
                    "Share to iPhone" -> dev.gpt2interp.remote.ShareScreen { vm.startSharing() }
                    else -> SettingsScreen(vm)
                }
            }
        }
        return
    }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        Text("Advanced", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(vertical = 12.dp))
        MenuRow("📦", "Models", "Download other AI models, see what fits this phone") { page = "Models" }
        MenuRow("🤖", "Agents", "Create and train your own AI characters") { page = "Agents" }
        MenuRow("🔬", "Research lab", "GPT-2 internals, neuron web, training, self-test, device details") { page = "Research lab" }
        MenuRow("⚙️", "Settings", "Theme, research tools in chat, Hugging Face token") { page = "Settings" }
        MenuRow("📡", "Share to iPhone", if (dev.gpt2interp.remote.RemoteHost.running) "On · code ${dev.gpt2interp.remote.RemoteHost.code} · ${dev.gpt2interp.remote.RemoteHost.people} connected"
            else "Use this Fold's AI from an iPhone or another phone, in Safari") { page = "Share to iPhone" }
        MenuRow("📲", "Share this app", "Send it to a friend in a couple of taps") { share = true }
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

@Composable
private fun MenuRow(emoji: String, title: String, sub: String, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(18.dp))
        .clickable(onClick = onClick).padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(emoji, fontSize = 26.sp)
        Spacer(Modifier.size(14.dp))
        Column(Modifier.weight(1f)) {
            Text(title, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
            Text(sub, fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Icon(Icons.Filled.KeyboardArrowRight, null)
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
