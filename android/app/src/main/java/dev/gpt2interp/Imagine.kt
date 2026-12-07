package dev.gpt2interp

import android.Manifest
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

// ================================================================ hands-free talk (shared by Live and Imagine)

/** Asks for the microphone once, then runs [then]. */
@Composable
fun rememberMic(voice: Voice, then: () -> Unit): () -> Unit {
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { ok -> if (ok) then() else voice.error = "Microphone permission is off. Allow it in Settings › Apps to talk hands-free." }
    return { if (voice.permitted) then() else ask.launch(Manifest.permission.RECORD_AUDIO) }
}

/**
 * The hands-free loop: listen (no time limit), hand what was said to [onSaid], wait while it works and talks back,
 * then listen again. Four silences in a row turn it off.
 */
@Composable
fun HandsFreeLoop(voice: Voice, on: Boolean, busy: () -> Boolean, stop: () -> Unit, onSaid: (String) -> Unit) {
    LaunchedEffect(on) {
        if (!on) { voice.stop(); return@LaunchedEffect }
        var quiet = 0
        while (isActive) {
            while (busy()) delay(200)
            delay(250)
            val said = voice.listen()
            if (said.isBlank()) { if (++quiet >= 4 || voice.error != null) { stop(); break }; continue }
            quiet = 0
            onSaid(said)
            delay(600)   // let the work start before checking busy again
        }
    }
}

/** A glowing ring that breathes with the voice, and the words heard so far. */
@Composable
fun ListeningBar(voice: Voice, on: Boolean, working: String?, modifier: Modifier = Modifier, stop: () -> Unit) {
    if (!on) return
    val lvl by animateFloatAsState(voice.level, tween(120), label = "lvl")
    val t = rememberInfiniteTransition(label = "lb")
    val spin by t.animateFloat(0f, 1f, infiniteRepeatable(tween(2600, easing = LinearEasing)), label = "spin")
    Row(modifier.fillMaxWidth().padding(horizontal = Sp.x3, vertical = Sp.x2).clip(RoundedCornerShape(24.dp))
        .background(Color(0xE60E1322)).border(1.dp, Fold.Cyan.copy(alpha = .35f), RoundedCornerShape(24.dp))
        .padding(horizontal = Sp.x4, vertical = Sp.x3), verticalAlignment = Alignment.CenterVertically) {
        Canvas(Modifier.size(34.dp)) {
            val r = size.minDimension / 2
            val listening = voice.listening
            drawCircle(Fold.Cyan.copy(alpha = if (listening) .18f + .35f * lvl else .08f), r * (.62f + .38f * lvl))
            drawArc(Brush.sweepGradient(listOf(Fold.Cyan, Fold.Violet, Fold.Orange, Fold.Cyan)), spin * 360f, if (listening) 300f else 90f, false,
                style = Stroke(3.dp.toPx(), cap = StrokeCap.Round))
            drawCircle(if (listening) Fold.Cyan else Fold.Ink3, r * .22f)
        }
        Spacer(Modifier.width(Sp.x3))
        Column(Modifier.weight(1f)) {
            val heard = listOf(voice.partial, voice.partialNow).filter { it.isNotBlank() }.distinct().joinToString(" ")
            Text(when {
                voice.error != null -> voice.error!!
                working != null -> working
                voice.listening -> "Listening. Talk as long as you like."
                else -> "Hands-free is on"
            }, style = Type.caption.copy(color = if (voice.error != null) Fold.Orange else Fold.Cyan))
            if (heard.isNotBlank() && working == null) Text(heard, style = Type.callout.copy(color = Fold.Ink), maxLines = 3, overflow = TextOverflow.Ellipsis)
        }
        RoundGlyph(Glyph.Stop, "Stop hands-free", size = 36.dp, onClick = stop)
    }
}

/** Read-aloud on/off, the voice it uses and how fast it talks. */
@Composable
fun VoicePanel(hub: LmHub, close: () -> Unit) {
    val sp = hub.speaker
    var tick by remember { mutableIntStateOf(0) }
    val voices = remember(tick) { sp.voices() }
    LaunchedEffect(Unit) { repeat(6) { if (sp.voices().isEmpty()) { delay(500); tick++ } } }
    var rate by remember { mutableFloatStateOf(sp.rate) }
    Column(Modifier.fillMaxWidth().padding(horizontal = Sp.x3, vertical = Sp.x1).panel(RoundedCornerShape(22.dp)).padding(Sp.x4)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Voice", style = Type.title3, modifier = Modifier.weight(1f))
            Text("Read answers aloud", style = Type.caption)
            Spacer(Modifier.width(Sp.x2))
            Switch(hub.speakOn, { hub.toggleSpeak() })
            Spacer(Modifier.width(Sp.x2))
            RoundGlyph(Glyph.Close, "Close", size = 32.dp, onClick = close)
        }
        Text("Voices come from the phone's own speech engine, so they work offline. More can be added in Settings › Text-to-speech.",
            style = Type.caption, modifier = Modifier.padding(top = Sp.x1, bottom = Sp.x2))
        @OptIn(ExperimentalLayoutApi::class)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(Sp.x2), verticalArrangement = Arrangement.spacedBy(Sp.x2),
            modifier = Modifier.heightIn(max = 220.dp).verticalScroll(rememberScrollState())) {
            QuietButton("Phone default", selected = sp.voiceName == null) { sp.setVoice(null); tick++; sp.say("This is the phone's default voice.") }
            voices.forEachIndexed { i, v ->
                val name = "Voice ${i + 1}" + (if (v.isNetworkConnectionRequired) " (online)" else "") + " · " + v.locale.displayCountry.ifBlank { v.locale.displayLanguage }
                QuietButton(name, selected = sp.voiceName == v.name) { sp.setVoice(v.name); tick++; sp.say("Hi, this is voice ${i + 1}.") }
            }
        }
        if (voices.isEmpty()) Text("Loading voices…", style = Type.caption)
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = Sp.x2)) {
            Text("Slower", style = Type.caption)
            Slider(rate, { rate = it }, valueRange = .6f..1.8f, onValueChangeFinished = { sp.setRate(rate); sp.say("This is how fast I talk.") }, modifier = Modifier.weight(1f).padding(horizontal = Sp.x2))
            Text("Faster", style = Type.caption)
        }
    }
}

// ================================================================ knock-out mode

/** Switch off a layer, its attention, its MLP or one attention head, then ask again and compare. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun KnockPanel(hub: LmHub, close: () -> Unit) {
    val e = hub.chatEntry()
    Column(Modifier.fillMaxWidth().padding(horizontal = Sp.x3, vertical = Sp.x1).panel(RoundedCornerShape(22.dp), lit = Fold.Pink).padding(Sp.x4)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Knock out", style = Type.title3, modifier = Modifier.weight(1f))
            if (hub.knocks.isNotEmpty()) QuietButton("Clear") { hub.clearKnocks() }
            Spacer(Modifier.width(Sp.x2))
            RoundGlyph(Glyph.Close, "Close", size = 32.dp, onClick = close)
        }
        if (e == null || e.template == "plain") { Text("Download a chat model first.", style = Type.callout); return@Column }
        Text("Switch part of the model off and ask something. Knocked-out parts go dark in the web.", style = Type.caption, modifier = Modifier.padding(top = Sp.x1))
        val kinds = hub.webKinds()
        var layer by remember { mutableIntStateOf(0) }
        var part by remember { mutableIntStateOf(3) }   // 3 whole, 1 attention, 2 MLP, 4 one head
        var head by remember { mutableIntStateOf(0) }
        val fullAttn = kinds == null || kinds.getOrNull(layer) == 0
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = Sp.x2)) {
            Text("Layer ${layer + 1}", style = Type.num.copy(fontSize = Type.callout.fontSize), modifier = Modifier.widthIn(min = 72.dp))
            Slider(layer.toFloat(), { layer = it.toInt().coerceIn(0, e.layers - 1) }, valueRange = 0f..(e.layers - 1).toFloat(), steps = (e.layers - 2).coerceAtLeast(0), modifier = Modifier.weight(1f))
            Text("of ${e.layers}", style = Type.caption)
        }
        if (kinds != null) Text(if (fullAttn) "Full-attention layer: it can look back at every word." else "Linear-attention layer (DeltaNet): no single heads to pick.",
            style = Type.caption.copy(color = if (fullAttn) Fold.Violet else Fold.Cyan))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(Sp.x2), verticalArrangement = Arrangement.spacedBy(Sp.x2), modifier = Modifier.padding(top = Sp.x2)) {
            QuietButton("Whole layer", selected = part == 3) { part = 3 }
            QuietButton(if (fullAttn) "Attention" else "Linear attention", selected = part == 1) { part = 1 }
            QuietButton("MLP (memory)", selected = part == 2) { part = 2 }
            if (fullAttn) QuietButton("One head", selected = part == 4) { part = 4 }
        }
        if (part == 4 && fullAttn) Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Head ${head + 1}", style = Type.caption, modifier = Modifier.widthIn(min = 72.dp))
            Slider(head.toFloat(), { head = it.toInt().coerceIn(0, e.heads - 1) }, valueRange = 0f..(e.heads - 1).toFloat(), steps = (e.heads - 2).coerceAtLeast(0), modifier = Modifier.weight(1f))
            Text("of ${e.heads}", style = Type.caption)
        }
        val k = if (part == 4 && fullAttn) Knock(layer, 1, head) else Knock(layer, if (part == 4) 1 else part)
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = Sp.x2)) {
            PrimaryButton(if (k in hub.knocks) "Switch back on" else "Switch off ${k.label}", small = true, enabled = !hub.chatBusy) { hub.toggleKnock(k) }
        }
        if (hub.knocks.isNotEmpty()) {
            Text("Off now (tap to switch back on)", style = Type.over, modifier = Modifier.padding(top = Sp.x3, bottom = Sp.x1))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(Sp.x2), verticalArrangement = Arrangement.spacedBy(Sp.x2)) {
                for (x in hub.knocks.toList()) QuietButton(x.label, glyph = Glyph.Close, accent = Fold.Pink, selected = true) { hub.toggleKnock(x) }
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = Sp.x3)) {
            Column(Modifier.weight(1f)) {
                Text("Compare with normal", style = Type.callout.copy(color = Fold.Ink))
                Text("Each answer is written twice: normally, then knocked out.", style = Type.caption)
            }
            Switch(hub.knockCompare, { hub.knockCompare = it })
        }
        Text("Try layer 1 first: it usually breaks everything. Middle layers often change facts; one head rarely matters.",
            style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
    }
}

// ================================================================ the Imagine tab

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ImagineScreen(vm: AppViewModel) {
    val img = vm.image
    val hub = vm.hub
    val voice = vm.voice
    LaunchedEffect(Unit) { img.refresh() }
    var handsFree by remember { mutableStateOf(false) }
    val startTalk = rememberMic(voice) { hub.stopSpeaking(); handsFree = true }
    HandsFreeLoop(voice, handsFree, busy = { img.busy || hub.speaking }, stop = { handsFree = false }) { said ->
        hub.speaker.say("Making $said")
        img.start(said) { if (handsFree) hub.speaker.say("Here it is. Say what to make next.") }
    }
    var shown by remember { mutableStateOf<Picture?>(null) }
    LaunchedEffect(img.current) { shown = null }

    if (DebugShots.realImage) LaunchedEffect(Unit) {
        delay(3000); DebugShots.ready("imagine-empty")
        img.start(DebugShots.imagePrompt)
        while (img.phase != "make") delay(200)
        while (img.step < 1) delay(200)
        DebugShots.ready("imagine-making")
        while (img.busy) delay(500)
        delay(1500); DebugShots.ready("imagine-done")
        android.util.Log.i("FoldShots", "imagine: ${img.current?.seconds} s, error=${img.error}")
        delay(6000)
        DebugShots.ready("imagine-finished")
    }

    BoxWithConstraints(Modifier.fillMaxSize()) {
        val wide = maxWidth >= 700.dp
        val stage: @Composable (Modifier) -> Unit = { m -> PictureStage(img, shown, m) }
        val side: @Composable (Modifier) -> Unit = { m ->
            Column(m) {
                if (!img.ready && !img.busy) GetPictureModel(img)
                if (img.ready || img.busy) {
                    Text("Make a picture", style = Type.title2)
                    Text("Runs on this phone (SD-Turbo, 512×512). Nothing leaves the Fold.", style = Type.caption, modifier = Modifier.padding(top = Sp.x1, bottom = Sp.x3))
                    Row(horizontalArrangement = Arrangement.spacedBy(Sp.x2)) {
                        QuietButton("Fast", selected = img.steps == 1) { img.setStepsPref(1) }
                        QuietButton("Balanced", selected = img.steps == 2) { img.setStepsPref(2) }
                        QuietButton("Detailed", selected = img.steps == 4) { img.setStepsPref(4) }
                    }
                    Text(when (img.steps) { 1 -> "1 step: quickest."; 2 -> "2 steps: a good mix."; else -> "4 steps: sharper, about twice as long." },
                        style = Type.caption, modifier = Modifier.padding(top = Sp.x1))
                }
                img.error?.let { Text(it, style = Type.callout.copy(color = Fold.Orange), modifier = Modifier.padding(top = Sp.x3)) }
                if (img.pictures.isNotEmpty()) {
                    Text("Made so far", style = Type.over, modifier = Modifier.padding(top = Sp.x5, bottom = Sp.x2))
                    Gallery(img.pictures.take(24)) { shown = it }
                }
            }
        }
        Column(Modifier.fillMaxSize()) {
            if (wide) Row(Modifier.weight(1f).fillMaxWidth().padding(Sp.x3), horizontalArrangement = Arrangement.spacedBy(Sp.x3)) {
                stage(Modifier.weight(1.25f).fillMaxHeight())
                side(Modifier.weight(1f).fillMaxHeight().panel(RoundedCornerShape(28.dp)).verticalScroll(rememberScrollState()).padding(Sp.x5))
            } else Column(Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()).padding(Sp.x3)) {
                stage(Modifier.fillMaxWidth().aspectRatio(1f))
                Spacer(Modifier.height(Sp.x3))
                side(Modifier.fillMaxWidth().panel(RoundedCornerShape(28.dp)).padding(Sp.x5))
            }
            ListeningBar(voice, handsFree, if (img.busy) "Making it…" else if (hub.speaking) "Talking…" else null) { handsFree = false; voice.stop() }
            if (!handsFree) PromptBar(img, enabled = img.ready || !img.busy, talk = startTalk)
        }
    }
}

@Composable
private fun GetPictureModel(img: ImageHub) {
    Column(Modifier.fillMaxWidth().padding(bottom = Sp.x4)) {
        Text("Pictures, made on the Fold", style = Type.title2)
        Text("This downloads SD-Turbo once (about 2 GB, from Stability AI, checked after download). After that pictures are made offline, on the phone.",
            style = Type.callout, modifier = Modifier.padding(top = Sp.x2, bottom = Sp.x3))
        PrimaryButton("Download picture model", small = true) { img.download() }
    }
}

@Composable
private fun PictureStage(img: ImageHub, shown: Picture?, modifier: Modifier) {
    val bmp: Bitmap? = shown?.let { loadBitmap(it.file, 1).value } ?: img.preview
    val t = rememberInfiniteTransition(label = "st")
    val phase by t.animateFloat(0f, 1f, infiniteRepeatable(tween(5000, easing = LinearEasing)), label = "ph")
    Box(modifier.clip(RoundedCornerShape(28.dp)).background(Color(0xFF0A0E1C)).border(1.dp, Color.White.copy(alpha = .08f), RoundedCornerShape(28.dp)),
        contentAlignment = Alignment.Center) {
        if (bmp != null) Image(bmp.asImageBitmap(), shown?.prompt ?: img.prompt, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        else Canvas(Modifier.fillMaxSize()) {
            // Idle art: slow orbiting light, the same family as the neural web.
            val c = Offset(size.width / 2, size.height / 2); val r = size.minDimension * .32f
            for (i in 0 until 7) {
                val a = (phase + i / 7f) * 2 * PI.toFloat()
                val p = Offset(c.x + cos(a) * r, c.y + sin(a * 1.3f) * r * .6f)
                drawCircle(Brush.radialGradient(listOf(listOf(Fold.Cyan, Fold.Violet, Fold.Orange)[i % 3].copy(alpha = .5f), Color.Transparent), p, r * .5f), r * .5f, p)
            }
        }
        if (img.busy) {
            val label = when (img.phase) {
                "download" -> "Downloading the picture model… ${(img.progress * 100).toInt()}%"
                "check" -> "Checking the download… ${(img.progress * 100).toInt()}%"
                "load" -> "Loading the picture model…"
                else -> if (img.step < 1) "Reading your words…" else "Step ${img.step} of ${img.stepsTotal}"
            }
            Column(Modifier.align(Alignment.BottomCenter).padding(Sp.x4).clip(RoundedCornerShape(18.dp)).background(Color(0xD90B0F1E)).padding(horizontal = Sp.x4, vertical = Sp.x3)) {
                Text(label, style = Type.callout.copy(color = Fold.Ink))
                val f = when (img.phase) { "download", "check" -> img.progress; "make" -> if (img.stepsTotal > 0) img.step.toFloat() / img.stepsTotal else 0f; else -> 0f }
                Box(Modifier.padding(top = Sp.x2).width(220.dp).height(4.dp).clip(CircleShape).background(Color.White.copy(alpha = .1f))) {
                    Box(Modifier.fillMaxWidth(f.coerceIn(0.02f, 1f)).height(4.dp).background(Fold.gradH))
                }
                Text("on ${img.currentDevice}", style = Type.caption, modifier = Modifier.padding(top = Sp.x1))
            }
        } else {
            val p = shown ?: img.current
            if (p != null && bmp != null) Column(Modifier.align(Alignment.BottomStart).padding(Sp.x4).clip(RoundedCornerShape(16.dp)).background(Color(0xB30B0F1E)).padding(horizontal = Sp.x3, vertical = Sp.x2)) {
                Text(p.prompt, style = Type.callout.copy(color = Fold.Ink), maxLines = 2, overflow = TextOverflow.Ellipsis)
                Text("Made on ${p.device}" + (if (p.seconds > 0) " in ${"%.0f".format(p.seconds)} s" else "") + (if (p.steps > 0) " · ${p.steps} step${if (p.steps > 1) "s" else ""}" else ""), style = Type.caption)
            }
        }
    }
}

@Composable
private fun loadBitmap(f: File, sample: Int) = produceState<Bitmap?>(null, f) {
    value = withContext(Dispatchers.IO) { runCatching { BitmapFactory.decodeFile(f.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample }) }.getOrNull() }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Gallery(list: List<Picture>, open: (Picture) -> Unit) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(Sp.x2), verticalArrangement = Arrangement.spacedBy(Sp.x2)) {
        for (p in list) Box(Modifier.size(92.dp).clip(RoundedCornerShape(14.dp)).background(Color.White.copy(alpha = .05f)).clickable { open(p) }) {
            loadBitmap(p.file, 4).value?.let { Image(it.asImageBitmap(), p.prompt, Modifier.fillMaxSize(), contentScale = ContentScale.Crop) }
            if (p.device != "This Fold") Text(p.device, style = Type.caption.copy(color = Fold.Ink), maxLines = 1,
                modifier = Modifier.align(Alignment.BottomStart).padding(4.dp).clip(RoundedCornerShape(6.dp)).background(Color(0xCC0B0F1E)).padding(horizontal = 5.dp, vertical = 1.dp))
        }
    }
}

@Composable
private fun PromptBar(img: ImageHub, enabled: Boolean, talk: () -> Unit) {
    var text by remember { mutableStateOf("") }
    Row(Modifier.fillMaxWidth().padding(Sp.x3).clip(RoundedCornerShape(28.dp)).background(Color(0xE60E1322))
        .border(1.dp, if (img.busy) Fold.Violet.copy(alpha = .5f) else Color.White.copy(alpha = .1f), RoundedCornerShape(28.dp))
        .padding(start = Sp.x4, end = 6.dp, top = 6.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.weight(1f).padding(vertical = Sp.x2)) {
            if (text.isEmpty()) Text(if (img.ready) "Describe a picture" else "Describe a picture (downloads the model first)", style = Type.body.copy(color = Fold.Ink3))
            BasicTextField(text, { text = it }, Modifier.fillMaxWidth().heightIn(max = 120.dp), enabled = enabled, textStyle = Type.body,
                cursorBrush = SolidColor(Fold.Violet), maxLines = 4,
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Go), keyboardActions = KeyboardActions(onGo = { img.start(text) }))
        }
        if (!img.busy) { RoundGlyph(Glyph.Mic, "Talk hands-free", onClick = talk); Spacer(Modifier.width(6.dp)) }
        if (img.busy) RoundGlyph(Glyph.Stop, "Stop", lit = true) { img.cancel() }
        else RoundGlyph(Glyph.Spark, "Make", lit = true, enabled = text.isNotBlank()) { img.start(text) }
    }
}
