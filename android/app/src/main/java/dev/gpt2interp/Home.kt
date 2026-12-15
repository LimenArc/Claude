package dev.gpt2interp

import android.content.ActivityNotFoundException
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import kotlinx.coroutines.delay
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

// ---------------------------------------------------------------- the app frame
// Three places: Live (the network and the conversation), Experiments (guided changes to its brain), Lab (everything else).

@Composable
fun App(vm: AppViewModel) {
    val hub = vm.hub
    LaunchedEffect(Unit) { hub.refreshDevice(); hub.refreshInstalled(); hub.refreshHistory() }
    // Coming back from the "All files access" page: pick up the shared folder and the models in it.
    val owner = LocalLifecycleOwner.current
    DisposableEffect(owner) {
        val o = LifecycleEventObserver { _, ev -> if (ev == Lifecycle.Event.ON_RESUME) hub.checkShared() }
        owner.lifecycle.addObserver(o); onDispose { owner.lifecycle.removeObserver(o) }
    }
    val view = LocalView.current
    val busy = vm.modelState is ModelState.Downloading || vm.modelState is ModelState.Working ||
        hub.task != null || hub.training || hub.chatBusy || vm.training || vm.image.busy
    DisposableEffect(busy) { view.keepScreenOn = busy; onDispose { view.keepScreenOn = false } }

    var tab by rememberSaveable { mutableStateOf(DebugShots.tab ?: 0) }
    var labPage by rememberSaveable { mutableStateOf<String?>(DebugShots.labPage) }
    val ready = hub.installed.any { it.template != "plain" }

    Surface(Modifier.fillMaxSize(), color = Fold.Bg) {
        Backdrop(Modifier.fillMaxSize())
        if (DebugShots.firstRun || (!hub.onboarded && !ready && !DebugShots.skipWelcome && !DebugShots.real)) {
            FirstRun(hub) { hub.finishOnboarding(); tab = 0 }
            return@Surface
        }
        Column(Modifier.fillMaxSize().safeDrawingPadding()) {
            BoxWithConstraints(Modifier.fillMaxWidth()) {
                val pick: (Int) -> Unit = { tab = it; if (it != 3) labPage = null }
                if (maxWidth >= 560.dp) Row(Modifier.fillMaxWidth().padding(start = Sp.x5, end = Sp.x3, top = Sp.x2), verticalAlignment = Alignment.CenterVertically) {
                    Wordmark()
                    Spacer(Modifier.width(Sp.x5))
                    TabBar(listOf("Live", "Imagine", "Experiments", "Lab"), tab, Modifier.weight(1f), pick)
                } else Column(Modifier.fillMaxWidth().padding(start = Sp.x5, end = Sp.x5, top = Sp.x2)) {
                    Wordmark()
                    TabBar(listOf("Live", "Imagine", "Experiments", "Lab"), tab, Modifier.fillMaxWidth(), pick)
                }
            }
            Box(Modifier.weight(1f)) {
                AnimatedContent(tab, transitionSpec = { fadeIn(tween(260)) togetherWith fadeOut(tween(160)) }, label = "tab") { t ->
                    when (t) {
                        0 -> LiveScreen(vm) { tab = 3; labPage = "Models" }
                        1 -> ImagineScreen(vm)
                        2 -> ExperimentsScreen(hub) { tab = 0 }
                        else -> LabHome(vm, labPage, { labPage = it }) { tab = 0 }
                    }
                }
            }
        }
    }
}

/** Night sky behind everything: two slow light pools, no noise. */
@Composable
fun Backdrop(modifier: Modifier) {
    val t = rememberInfiniteTransition(label = "bd")
    val a by t.animateFloat(0f, 1f, infiniteRepeatable(tween(24000, easing = LinearEasing), RepeatMode.Reverse), label = "a")
    Canvas(modifier.background(Color(0xFF05070F))) {
        val w = size.width; val h = size.height
        drawCircle(Brush.radialGradient(listOf(Color(0xFF1B2E6B).copy(alpha = .55f), Color.Transparent),
            Offset(w * (.15f + .2f * a), h * .1f), w * .8f), w * .8f, Offset(w * (.15f + .2f * a), h * .1f))
        drawCircle(Brush.radialGradient(listOf(Color(0xFF3A1859).copy(alpha = .45f), Color.Transparent),
            Offset(w * (.9f - .15f * a), h * .95f), w * .7f), w * .7f, Offset(w * (.9f - .15f * a), h * .95f))
    }
}

@Composable
private fun Wordmark() {
    val next = LocalContext.current.packageName.endsWith(".next")
    Row(verticalAlignment = Alignment.CenterVertically) {
        Canvas(Modifier.size(22.dp)) {
            val r = size.minDimension / 2
            for (i in 0 until 3) drawCircle(listOf(WebInk.Linear, WebInk.Attn, WebInk.Gold)[i], r * (1f - i * .28f), center, style = Stroke(1.6.dp.toPx()))
            drawCircle(Color.White, r * .14f, center)
        }
        Spacer(Modifier.width(Sp.x2))
        Text("Fold Lab", style = Type.title3.copy(fontSize = 17.sp))
        if (next) Text("NEXT", style = Type.over.copy(color = WebInk.Linear), modifier = Modifier.padding(start = 6.dp, top = 2.dp))
    }
}

// ---------------------------------------------------------------- first run and the one download

/** Layer pattern for a model we have not downloaded yet: only shown as a labelled preview. */
private fun previewKinds(arch: String): IntArray = IntArray(if (isQwen35(arch)) 24 else 28) { l -> if (isQwen35(arch) && (l + 1) % 4 != 0) 1 else 0 }

@Composable
fun FirstRun(hub: LmHub, done: () -> Unit) {
    val m = remember { hub.friendStarter() }
    val kinds = remember(m.arch) { previewKinds(m.arch) }
    var started by rememberSaveable { mutableStateOf(DebugShots.shot == "download") }
    val ctx = LocalContext.current
    LaunchedEffect(Unit) { hub.refreshDevice() }
    LaunchedEffect(started, hub.installed.size, hub.task) {
        if (started && hub.task == null && hub.taskError == null && hub.installed.any { it.template != "plain" }) done()
    }
    if (DebugShots.firstRun) DebugShots.fakeTotal = m.params * 2
    val t = hub.task ?: DebugShots.fakeTask
    val downloading = started && (t != null || hub.taskError != null)
    // The web assembles itself over the first two seconds.
    var shown by remember { mutableStateOf(0f) }
    LaunchedEffect(Unit) { val t0 = System.nanoTime(); while (shown < 1f) { delay(16); shown = ((System.nanoTime() - t0) / 2.2e9f).coerceAtMost(1f) } }
    val pulse = remember { mutableStateOf(0) }
    LaunchedEffect(downloading) { while (true) { delay(if (downloading) 900 else 1800); pulse.value++ } }

    BoxWithConstraints(Modifier.fillMaxSize()) {
        val wide = maxWidth >= 640.dp
        val webBox: @Composable (Modifier) -> Unit = { mod ->
            Box(mod) {
                NeuralWeb3D(kinds, null, pulse.value, Modifier.fillMaxSize(), reveal = shown, showThreads = false)
                Text("Preview of ${m.repo.substringAfter('/')}'s layer pattern · it lights up with its real numbers once it is on your phone",
                    style = Type.caption.copy(color = Fold.Ink3), textAlign = TextAlign.Center,
                    modifier = Modifier.align(Alignment.BottomCenter).padding(Sp.x4).widthIn(max = 420.dp))
            }
        }
        val panel: @Composable (Modifier) -> Unit = { mod ->
            Column(mod.verticalScroll(rememberScrollState()).padding(horizontal = Sp.x6, vertical = Sp.x6), verticalArrangement = Arrangement.Center) {
                AnimatedContent(downloading, transitionSpec = { fadeIn(tween(500)) togetherWith fadeOut(tween(250)) }, label = "fr") { busy ->
                    if (busy) DownloadStage(hub, m.repo.substringAfter('/')) { hub.cancelTask(); started = false }
                    else Column {
                        Overline("Fold Lab", color = WebInk.Linear)
                        Text("Watch an AI think.", style = Type.hero, modifier = Modifier.padding(top = Sp.x2))
                        Text("A real language model runs on this phone. Every word it writes travels through its layers, and you see each one fire.",
                            style = Type.body.copy(color = Fold.Ink2), modifier = Modifier.padding(top = Sp.x3, bottom = Sp.x6))
                        Facts(listOf("Private" to "nothing leaves the phone", "Offline" to "works in airplane mode", "Open" to "tap any layer, any word"))
                        Spacer(Modifier.height(Sp.x6))
                        KeepRow(hub) { try { ctx.startActivity(hub.sharedSettingsIntent()) } catch (_: ActivityNotFoundException) {} ; hub.markSharedAsked() }
                        Spacer(Modifier.height(Sp.x4))
                        val (dl, keep) = hub.installSizes(m)
                        PrimaryButton("Get ${m.repo.substringAfter('/')} · ${Estimator.gb(keep)}", Modifier.fillMaxWidth()) {
                            started = true; if (hub.oneTapChatReady()) done()
                        }
                        if (dl != keep) Text("Downloads ${Estimator.gb(dl)} once, then the phone compresses it to 8-bit (${Estimator.gb(keep)}). Use Wi‑Fi.",
                            style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
                        hub.device?.let { d ->
                            Text("Picked for this phone: ${Estimator.gb(d.totalRam)} memory, ${Estimator.gb(d.storageFree)} free.",
                                style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
                        }
                        Text("I'll pick a model myself", style = Type.callout.copy(color = Fold.Ink3),
                            modifier = Modifier.padding(top = Sp.x4).clip(RoundedCornerShape(8.dp)).clickable { done() }.padding(vertical = Sp.x2))
                    }
                }
            }
        }
        if (wide) Row(Modifier.fillMaxSize().safeDrawingPadding()) {
            webBox(Modifier.weight(1.2f).fillMaxHeight())
            panel(Modifier.weight(1f).fillMaxHeight().widthIn(max = 560.dp))
        } else Column(Modifier.fillMaxSize().safeDrawingPadding()) {
            webBox(Modifier.fillMaxWidth().weight(.9f))
            panel(Modifier.fillMaxWidth().weight(1.1f))
        }
    }
}

@Composable
private fun Facts(items: List<Pair<String, String>>) {
    Row(horizontalArrangement = Arrangement.spacedBy(Sp.x4)) {
        for ((k, v) in items) Column(Modifier.weight(1f)) {
            Text(k, style = Type.title3)
            Text(v, style = Type.caption)
        }
    }
}

/** "Keep downloads if you reinstall": the one Android permission that lets models live outside the app. */
@Composable
fun KeepRow(hub: LmHub, allow: () -> Unit) {
    if (android.os.Build.VERSION.SDK_INT < 30) return
    val on = hub.shared
    Row(Modifier.fillMaxWidth().panel(RoundedCornerShape(20.dp), lit = if (on) Fold.Green else null, depth = false)
        .clickable(enabled = !on, onClick = allow).padding(Sp.x4), verticalAlignment = Alignment.CenterVertically) {
        GlyphIcon(Glyph.Folder, if (on) Fold.Green else Fold.Cyan, 22.dp)
        Spacer(Modifier.width(Sp.x3))
        Column(Modifier.weight(1f)) {
            Text(if (on) "Downloads are kept if you reinstall" else "Keep downloads if you reinstall", style = Type.title3.copy(fontSize = 15.sp))
            Text(if (on) "Models live in FoldLab/models, shared by both apps." else "Tap, then turn on “Allow access to manage all files”. Models go in FoldLab/models.",
                style = Type.caption)
        }
        if (on) GlyphIcon(Glyph.Check, Fold.Green, 18.dp) else Text("Allow", style = Type.callout.copy(color = Fold.Cyan))
    }
}

/** The download itself: a ring, the percentage, live speed with its trace, and the time left. */
@Composable
fun DownloadStage(hub: LmHub, name: String, cancel: () -> Unit) {
    val t = hub.task ?: DebugShots.fakeTask
    val err = hub.taskError
    val speed = rememberSpeed { (hub.task ?: DebugShots.fakeTask)?.done ?: 0L }
    val hist = remember { mutableStateListOf<Float>() }
    LaunchedEffect(Unit) {
        if (DebugShots.shot == "download") for (i in 0 until 40) hist += 31f + 6f * sin(i * .45f) + 3f * cos(i * 1.3f)
        while (true) { delay(1000); if (speed > 0f) { hist += speed / 1e6f; if (hist.size > 60) hist.removeAt(0) } }
    }
    val shownSpeed = if (speed > 0f) speed / 1e6f else hist.lastOrNull() ?: 0f
    val p = t?.progress
    val verifying = t?.label?.startsWith("Checking") == true
    val moving = t?.label?.startsWith("Moving") == true
    Column(Modifier.fillMaxWidth()) {
        Overline(when { err != null -> "paused"; verifying -> "checking every byte"; moving -> "moving"; else -> "downloading" },
            color = if (err != null) Fold.Orange else WebInk.Linear)
        Text(name, style = Type.title1, modifier = Modifier.padding(top = Sp.x1))
        Spacer(Modifier.height(Sp.x5))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Ring(if (err != null) 0f else p, Modifier.size(132.dp))
            Spacer(Modifier.width(Sp.x5))
            Column {
                Text(if (p != null) "${(p * 100).toInt()}%" else "…", style = Type.hero.copy(fontSize = 52.sp))
                if (t != null && t.total > 0) Text("${Estimator.gb(t.done)} of ${Estimator.gb(t.total)}", style = Type.callout)
            }
        }
        Spacer(Modifier.height(Sp.x5))
        Row(horizontalArrangement = Arrangement.spacedBy(Sp.x4)) {
            Stat("speed", if (shownSpeed > 0f) "%.1f".format(shownSpeed) else "–", "MB/s", Modifier.weight(1f), spark = hist.toList(), color = Fold.Cyan)
            val left = if (t != null && t.total > 0 && shownSpeed > 0f) ((t.total - t.done) / (shownSpeed * 1e6f)).toLong() else -1L
            Stat("time left", when { left < 0 -> "–"; left < 60 -> "<1"; else -> "${(left + 30) / 60}" }, if (left in 0..59) "min" else "min", Modifier.weight(1f))
        }
        Spacer(Modifier.height(Sp.x5))
        if (err != null) {
            Text(err, style = Type.callout.copy(color = Fold.Orange))
            Row(Modifier.padding(top = Sp.x3), horizontalArrangement = Arrangement.spacedBy(Sp.x2)) {
                PrimaryButton("Try again", small = true) { hub.taskError = null; hub.oneTapChatReady() }
                QuietButton("Back") { hub.taskError = null; cancel() }
            }
        } else Row(verticalAlignment = Alignment.CenterVertically) {
            Text(if (hub.shared) "Saved to FoldLab/models, so a reinstall won't need this again." else "This happens once. Keep the app open; Wi-Fi is best.",
                style = Type.caption, modifier = Modifier.weight(1f))
            QuietButton("Cancel", onClick = cancel)
        }
    }
}

@Composable
private fun Ring(p: Float?, modifier: Modifier) {
    val spin = rememberInfiniteTransition(label = "ring")
    val a by spin.animateFloat(0f, 360f, infiniteRepeatable(tween(1400, easing = LinearEasing)), label = "spin")
    val shown by animateFloatAsState(p ?: 0f, tween(700), label = "p")
    Canvas(modifier) {
        val sw = 10.dp.toPx()
        val tl = Offset(sw / 2, sw / 2); val sz = Size(size.width - sw, size.height - sw)
        drawArc(Color.White.copy(alpha = .07f), 0f, 360f, false, tl, sz, style = Stroke(sw))
        if (p == null) drawArc(Brush.sweepGradient(listOf(Color.Transparent, WebInk.Linear)), a, 100f, false, tl, sz, style = Stroke(sw, cap = StrokeCap.Round))
        else {
            drawArc(Brush.sweepGradient(listOf(WebInk.Linear, WebInk.Attn, WebInk.Gold, WebInk.Linear)), -90f, 360f * shown, false, tl, sz, style = Stroke(sw, cap = StrokeCap.Round))
            val ang = (-90f + 360f * shown) * PI.toFloat() / 180f
            val c = Offset(center.x + cos(ang) * sz.width / 2, center.y + sin(ang) * sz.height / 2)
            drawCircle(WebInk.Gold.copy(alpha = .35f), sw * 1.4f, c); drawCircle(Color.White, sw * .42f, c)
        }
    }
}

// ---------------------------------------------------------------- experiments

@Composable
fun ExperimentsScreen(hub: LmHub, goLive: () -> Unit) {
    val ready = hub.installed.any { it.template != "plain" }
    var duel by rememberSaveable { mutableStateOf(DebugShots.shot?.startsWith("duel") == true) }
    if (duel) { DuelScreen { duel = false }; return }
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val cols = when { maxWidth >= 900.dp -> 3; maxWidth >= 560.dp -> 2; else -> 1 }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = Sp.x5)) {
            Text("Change its mind.", style = Type.title1, modifier = Modifier.padding(top = Sp.x6))
            Text("Each experiment turns a dial inside the model, then asks it something. Watch the web as it answers.",
                style = Type.body.copy(color = Fold.Ink2), modifier = Modifier.padding(top = Sp.x2, bottom = Sp.x5).widthIn(max = 640.dp))
            Box(Modifier.padding(bottom = Sp.x3)) { DuelCard { duel = true } }
            if (!ready) Text("Download a model first (Lab › Models) for the experiments below.", style = Type.callout.copy(color = Fold.Orange), modifier = Modifier.padding(bottom = Sp.x4))
            hub.challenges.chunked(cols).forEachIndexed { r, row ->
                Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3), modifier = Modifier.padding(bottom = Sp.x3)) {
                    row.forEachIndexed { c, ch ->
                        val i = r * cols + c
                        Column(Modifier.weight(1f).panel(RoundedCornerShape(26.dp)).clickable(enabled = ready && !hub.chatBusy) { hub.startChallenge(ch); goLive() }) {
                            Art(i, Modifier.fillMaxWidth().height(132.dp))
                            Column(Modifier.padding(Sp.x5)) {
                                Text(ch.title, style = Type.title2)
                                Text(ch.teaches, style = Type.callout, modifier = Modifier.padding(top = Sp.x1))
                                Text("Asks: “${ch.prompt}”", style = Type.caption.copy(color = artInk(i)), modifier = Modifier.padding(top = Sp.x3))
                            }
                        }
                    }
                    repeat(cols - row.size) { Spacer(Modifier.weight(1f)) }
                }
            }
            Column(Modifier.fillMaxWidth().panel(RoundedCornerShape(26.dp), depth = false).padding(Sp.x5)) {
                Text("Make your own", style = Type.title2)
                Text("On Live, open Dials: slide cheerful, formal, pirate or poetic, or type anything into “Obsessed with”. Peek shows what it is thinking about.",
                    style = Type.callout, modifier = Modifier.padding(top = Sp.x1, bottom = Sp.x3))
                QuietButton("Reset every dial") { hub.resetDials() }
            }
            Spacer(Modifier.height(Sp.x8))
        }
    }
}

private fun artInk(i: Int) = listOf(WebInk.Linear, WebInk.Attn, WebInk.Gold, WebInk.Neg, Fold.Green)[i % 5]

/** Generated cover art for an experiment card: each one a different figure from the same family as the web. */
@Composable
private fun Art(i: Int, modifier: Modifier) {
    val t = rememberInfiniteTransition(label = "art")
    val ph by t.animateFloat(0f, (2 * PI).toFloat(), infiniteRepeatable(tween(9000 + i * 1300, easing = LinearEasing)), label = "ph")
    val ink = artInk(i); val ink2 = artInk(i + 1)
    Canvas(modifier.clip(RoundedCornerShape(topStart = 26.dp, topEnd = 26.dp)).background(Brush.verticalGradient(listOf(ink.copy(alpha = .16f), Color.Transparent)))) {
        val w = size.width; val h = size.height; val cy = h * .55f
        when (i % 5) {
            0 -> for (k in 0 until 7) { // rings in perspective
                val x = w * (.18f + k * .11f); val s = 1f - k * .07f
                drawOval(ink.copy(alpha = .25f + .1f * k), Offset(x - 16f * s, cy - 46f * s), Size(32f * s, 92f * s), style = Stroke(2f))
                drawCircle(ink2, 4f, Offset(x + 14f * s * cos(ph + k), cy + 40f * s * sin(ph + k)))
            }
            1 -> for (k in 0 until 26) { // threads between words
                val a = w * (.08f + (k % 13) * .07f); val b = w * (.5f + .4f * sin(ph + k * .7f).let { it * it })
                val path = androidx.compose.ui.graphics.Path().apply { moveTo(a, h * .85f); quadraticBezierTo((a + b) / 2, h * (.1f + .3f * (k % 3)), b, h * .85f) }
                drawPath(path, ink.copy(alpha = .18f + .02f * (k % 7)), style = Stroke(1.6f))
            }
            2 -> for (k in 0 until 60) { // a burst of neurons
                val ang = k * 2.39996f + ph * .2f; val r = 10f + 3.3f * k
                drawCircle(if (k % 5 == 0) ink2 else ink, 2.2f + (k % 4), Offset(w / 2 + r * cos(ang) * 1.6f, cy + r * sin(ang) * .55f), alpha = .35f + .6f * ((k % 7) / 7f))
            }
            3 -> for (k in 0 until 5) { // waves bending
                val path = androidx.compose.ui.graphics.Path()
                for (x in 0..60) { val xx = w * x / 60f; val y = cy + (14f + k * 9f) * sin(x * .17f + ph + k) ; if (x == 0) path.moveTo(xx, y) else path.lineTo(xx, y) }
                drawPath(path, (if (k == 2) ink2 else ink).copy(alpha = .25f + .12f * k), style = Stroke(2f))
            }
            else -> for (k in 0 until 9) { // bars voting
                val bw = w / 13f; val v = .3f + .6f * ((sin(ph + k * .9f) + 1f) / 2f)
                drawRoundRect(if (k == 4) ink2 else ink.copy(alpha = .5f), Offset(w * .2f + k * bw * 1.3f, h * .9f - h * .7f * v), Size(bw, h * .7f * v),
                    androidx.compose.ui.geometry.CornerRadius(6f))
            }
        }
    }
}

// ---------------------------------------------------------------- lab: everything else, one tap down

@Composable
fun LabHome(vm: AppViewModel, page: String?, open: (String?) -> Unit, goLive: () -> Unit) {
    val hub = vm.hub
    val ctx = LocalContext.current
    if (page != null) {
        Column(Modifier.fillMaxSize().padding(horizontal = Sp.x4)) {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = Sp.x3)) {
                RoundGlyph(Glyph.Back, "Back", size = 38.dp) { open(null) }
                Spacer(Modifier.width(Sp.x3))
                Text(page, style = Type.title2)
            }
            Box(Modifier.weight(1f)) {
                when (page) {
                    "Models" -> ModelsScreen(vm, goLive)
                    "Agents" -> AgentsScreen(vm, goLive) { open("Models") }
                    "Research lab" -> LabScreen(vm)
                    "Share to iPhone" -> dev.gpt2interp.remote.ShareScreen { vm.startSharing() }
                    else -> SettingsScreen(vm)
                }
            }
        }
        return
    }
    val sharing = dev.gpt2interp.remote.RemoteHost.running
    val rows = listOf(
        Triple(Glyph.Cube, "Models", "${hub.installed.size} on this phone · download, compare, see what fits"),
        Triple(Glyph.Agent, "Agents", "Your own characters on top of a model"),
        Triple(Glyph.Phone, "Share to iPhone", if (sharing) "On · code ${dev.gpt2interp.remote.RemoteHost.code} · ${dev.gpt2interp.remote.RemoteHost.people} connected"
            else "Friends open the web from Safari while it runs here"),
        Triple(Glyph.Flask, "Research lab", "GPT-2 internals, training, self-test"),
        Triple(Glyph.Gear, "Settings", "Storage, Hugging Face token, research tools"),
        Triple(Glyph.Share, "Share this app", "Send it to a friend"),
    )
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val wide = maxWidth >= 640.dp
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = Sp.x5)) {
            Text("Lab", style = Type.title1, modifier = Modifier.padding(top = Sp.x6, bottom = Sp.x4))
            val cards: @Composable (Modifier) -> Unit = { mm ->
                Column(mm, verticalArrangement = Arrangement.spacedBy(Sp.x3)) { ThisFold(hub, sharing); StorageCard(hub, ctx) }
            }
            val list: @Composable (Modifier) -> Unit = { mm ->
                Column(mm.panel(RoundedCornerShape(26.dp))) {
                    rows.forEachIndexed { i, (g, title, sub) ->
                        Row(Modifier.fillMaxWidth().clickable { if (title == "Share this app") shareApk(ctx) else open(title) }.padding(horizontal = Sp.x5, vertical = Sp.x4),
                            verticalAlignment = Alignment.CenterVertically) {
                            Box(Modifier.size(38.dp).clip(RoundedCornerShape(12.dp)).background(Color.White.copy(alpha = .05f)), contentAlignment = Alignment.Center) {
                                GlyphIcon(g, if (title == "Share to iPhone" && sharing) Fold.Green else Fold.Ink, 20.dp)
                            }
                            Spacer(Modifier.width(Sp.x4))
                            Column(Modifier.weight(1f)) { Text(title, style = Type.title3); Text(sub, style = Type.caption, maxLines = 1) }
                            GlyphIcon(Glyph.Chevron, Fold.Ink3, 16.dp)
                        }
                        if (i < rows.size - 1) Box(Modifier.fillMaxWidth().padding(start = 74.dp).height(1.dp).background(Color.White.copy(alpha = .06f)))
                    }
                }
            }
            if (wide) Row(horizontalArrangement = Arrangement.spacedBy(Sp.x4)) { list(Modifier.weight(1.3f)); cards(Modifier.weight(1f)) }
            else { cards(Modifier.fillMaxWidth()); Spacer(Modifier.height(Sp.x4)); list(Modifier.fillMaxWidth()) }
            Spacer(Modifier.height(Sp.x8))
        }
    }
}

@Composable
private fun ThisFold(hub: LmHub, sharing: Boolean) {
    val d = hub.device
    Column(Modifier.fillMaxWidth().panel(RoundedCornerShape(26.dp), lit = WebInk.Linear).padding(Sp.x5)) {
        Overline("this phone")
        Text(d?.model ?: "Galaxy Z Fold", style = Type.title2, modifier = Modifier.padding(top = 2.dp, bottom = Sp.x4))
        Row(horizontalArrangement = Arrangement.spacedBy(Sp.x4)) {
            Stat("memory free", d?.let { "%.1f".format(it.availRam / 1e9) } ?: "–", "GB", Modifier.weight(1f))
            Stat("storage free", d?.let { "%.0f".format(it.storageFree / 1e9) } ?: "–", "GB", Modifier.weight(1f))
            Stat("iPhone", if (sharing) "On" else "Off", "", Modifier.weight(1f), color = if (sharing) Fold.Green else Fold.Cyan)
        }
    }
}

@Composable
private fun StorageCard(hub: LmHub, ctx: android.content.Context) {
    Column(Modifier.fillMaxWidth().panel(RoundedCornerShape(26.dp), depth = false).padding(Sp.x5)) {
        Overline("models folder")
        Text(if (hub.shared) "FoldLab/models (kept on reinstall)" else "Inside the app (lost on uninstall)", style = Type.title3, modifier = Modifier.padding(top = 2.dp, bottom = Sp.x3))
        if (!hub.shared) KeepRow(hub) { try { ctx.startActivity(hub.sharedSettingsIntent()) } catch (_: ActivityNotFoundException) {}; hub.markSharedAsked() }
    }
}
