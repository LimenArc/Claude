package dev.gpt2interp

import android.content.Context
import android.content.Intent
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

// ---------------------------------------------------------------- welcome: two big buttons, nothing to configure
@Composable
fun WelcomeScreen(vm: AppViewModel, onDone: (String) -> Unit) {
    val hub = vm.hub
    var target by rememberSaveable { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) { hub.refreshDevice() }
    // When the download has finished, go where they wanted.
    LaunchedEffect(target, hub.installed.size, hub.task) {
        val t = target ?: return@LaunchedEffect
        if (hub.task == null && hub.installed.any { it.template != "plain" }) { hub.finishOnboarding(); onDone(t) }
    }
    Column(Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState()).padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(40.dp))
        Text("Hi! 👋", fontSize = 40.sp)
        Spacer(Modifier.height(8.dp))
        Text("An AI that lives on your phone", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.SemiBold, textAlign = TextAlign.Center)
        Text("Private, works offline, and you can look inside its brain.", textAlign = TextAlign.Center, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(32.dp))
        val t = hub.task
        if (target != null && (t != null || hub.taskError != null)) {
            Column(Modifier.widthIn(max = 480.dp).fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(24.dp)).padding(24.dp)) {
                Text("Getting your AI ready…", fontWeight = FontWeight.SemiBold, fontSize = 18.sp)
                Spacer(Modifier.height(12.dp))
                if (t?.progress != null) LinearProgressIndicator(progress = { t.progress }, modifier = Modifier.fillMaxWidth().height(10.dp))
                else LinearProgressIndicator(Modifier.fillMaxWidth().height(10.dp))
                Spacer(Modifier.height(8.dp))
                Text(t?.label?.replace("Downloading ", "")?.substringAfter("(")?.removeSuffix(")") ?: "", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Text("This happens once. Keep the app open; Wi-Fi is best.", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                hub.taskError?.let {
                    Text(it, color = MaterialTheme.colorScheme.error, fontSize = 13.sp)
                    Button(onClick = { hub.taskError = null; hub.oneTapChatReady() }) { Text("Try again") }
                }
            }
        } else {
            BigChoice("💬", "Chat", "Ask anything, get help writing, hear a joke") {
                target = "Chat"; if (hub.oneTapChatReady()) { hub.finishOnboarding(); onDone("Chat") }
            }
            Spacer(Modifier.height(14.dp))
            BigChoice("🧠", "Play with its brain", "Make it a pirate, make it obsessed with bridges, read its mind") {
                target = "Play"; if (hub.oneTapChatReady()) { hub.finishOnboarding(); onDone("Play") }
            }
            Spacer(Modifier.height(20.dp))
            val m = hub.friendStarter()
            Text("We'll download ${m.repo.substringAfter('/')} (${Estimator.gb(Estimator.roughNeed(m.params, m.dtype).weights)}), picked to run well on your phone.",
                fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
            TextButton(onClick = { hub.finishOnboarding(); onDone("Advanced") }) { Text("I know what I'm doing", fontSize = 12.sp) }
        }
    }
}

@Composable
private fun BigChoice(emoji: String, title: String, sub: String, onClick: () -> Unit) {
    Row(Modifier.widthIn(max = 480.dp).fillMaxWidth().background(MaterialTheme.colorScheme.primaryContainer, RoundedCornerShape(28.dp))
        .clickable(onClick = onClick).padding(horizontal = 24.dp, vertical = 26.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(emoji, fontSize = 40.sp)
        Spacer(Modifier.size(18.dp))
        Column(Modifier.weight(1f)) {
            Text(title, fontSize = 24.sp, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onPrimaryContainer)
            Text(sub, fontSize = 14.sp, color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.8f))
        }
        Icon(Icons.Filled.KeyboardArrowRight, null, tint = MaterialTheme.colorScheme.onPrimaryContainer)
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
