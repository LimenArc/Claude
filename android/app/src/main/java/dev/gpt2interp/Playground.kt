package dev.gpt2interp

import android.util.Log
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.random.Random

/** State and actions of the Playground, kept out of the screens so CI can drive them with real models. */
class PlayLab(private val vm: AppViewModel, private val scope: CoroutineScope) {
    val hub get() = vm.hub
    var busy by mutableStateOf<String?>(null); private set
    var error by mutableStateOf<String?>(null)

    private suspend fun <T> job(what: String, block: suspend () -> T): T? {
        busy = what; error = null
        return try { block() } catch (e: Exception) { error = e.message ?: e.javaClass.simpleName; null } finally { busy = null }
    }
    fun launch(what: String, block: suspend () -> Unit) { if (busy == null) scope.launch { job(what, block) } }

    val qwen get() = hub.chatEntry()?.takeIf { it.template != "plain" }
    val qwenName get() = qwen?.label ?: "the chat model"

    // ---------------------------------------------------------------- guess the next word
    var guessModel by mutableStateOf("qwen")
    var round by mutableStateOf<PlaygroundCore.Round?>(null); private set
    var picked by mutableStateOf<Int?>(null); private set
    var score by mutableIntStateOf(0); private set
    var rounds by mutableIntStateOf(0); private set
    var streak by mutableIntStateOf(0); private set
    private val order = PlaygroundCore.sentences.shuffled()
    private var next = 0

    suspend fun guessNew() {
        job("Asking the model…") {
            val useGpt2 = guessModel == "gpt2" || qwen == null
            var tries = 0; var r: PlaygroundCore.Round? = null
            while (r == null && tries++ < 4) {
                val s = order[next++ % order.size]
                val top = if (useGpt2) vm.gpt2Next(s, 14) else hub.rawNext(s, 14)
                r = PlaygroundCore.round(s, top, Random(s.hashCode()))
            }
            round = r ?: throw IllegalStateException("The model gave no clear next words. Try again.")
            picked = null
        }
    }
    fun pick(i: Int) {
        val r = round ?: return
        if (picked != null) return
        picked = i; rounds++
        val pts = PlaygroundCore.points(r, i); score += pts
        streak = if (i == r.best) streak + 1 else 0
    }

    // ---------------------------------------------------------------- side by side
    var sidePrompt by mutableStateOf("Why is the sky blue?")
    var gptText by mutableStateOf(""); private set
    var qwenText by mutableStateOf(""); private set
    var gptStats by mutableStateOf<LmHub.OneAnswer?>(null); private set
    var qwenStats by mutableStateOf<LmHub.OneAnswer?>(null); private set

    suspend fun side() {
        job("Both models are answering…") {
            gptText = ""; qwenText = ""; gptStats = null; qwenStats = null
            // GPT-2 runs on past its answer into new questions; show its answer only.
            fun cut(s: String) = s.split(Regex("""\n\s*\n|\n[A-Z]:""")).first().trimEnd()
            if (vm.gpt2Ready) gptStats = vm.gpt2Continue("Q: ${sidePrompt.trim()}\nA:", 60) { gptText = cut(it) }
            if (qwen != null) qwenStats = hub.answerOnce(sidePrompt.trim(), 200) { qwenText = Moments.plain(it) }
            if (gptStats == null && qwenStats == null) throw IllegalStateException("Set up GPT-2 (Research lab) and get a Qwen model first.")
        }
    }

    // ---------------------------------------------------------------- named features (GPT-2 neurons)
    var examples by mutableStateOf("Paris, London, Tokyo, Berlin, Rome, Madrid")
    var contrast by mutableStateOf("The man walked to the store and bought some bread. Then he went home and made dinner.")
    var candidates by mutableStateOf<List<PlaygroundCore.Candidate>>(emptyList()); private set
    var candWords by mutableStateOf<Map<Int, List<String>>>(emptyMap()); private set
    var featVersion by mutableIntStateOf(0); private set
    var testText by mutableStateOf("I flew from Madrid to Oslo, then took the train to Vienna.")
    var testFor by mutableStateOf<Int?>(null)
    var testActs by mutableStateOf<List<Pair<String, Float>>>(emptyList()); private set

    suspend fun findFeatures() {
        job("Looking at all 36,864 neurons…") {
            val (et, ea) = vm.gpt2Acts(examples)
            val (ct, ca) = vm.gpt2Acts(contrast)
            candidates = PlaygroundCore.findNeurons(ea, PlaygroundCore.exampleMask(et), ca, ct.size, 3072, 5)
            candWords = candidates.mapIndexed { i, c -> i to vm.gpt2NeuronWords(c.layer, c.neuron) }.toMap()
        }
    }
    fun name(c: PlaygroundCore.Candidate, name: String) {
        vm.features.add(name, "gpt2", c.layer, c.neuron, examples, candWords[candidates.indexOf(c)] ?: emptyList()); featVersion++
    }
    fun forget(id: Int) { vm.features.delete(id); featVersion++; if (testFor == id) { testFor = null; testActs = emptyList() } }
    suspend fun testFeature(id: Int) {
        val f = vm.features.all().firstOrNull { it.id == id } ?: return
        job("Reading your sentence…") {
            val (toks, acts) = vm.gpt2Acts(testText)
            val a = acts[f.layer]
            testActs = toks.mapIndexed { i, t -> t to a[i * 3072 + f.neuron] }
            testFor = id
        }
    }

    // ---------------------------------------------------------------- the lie detector demo
    var probe by mutableStateOf<PlaygroundCore.Probe?>(null); private set
    var probeModel by mutableStateOf(""); private set
    var probeProgress by mutableFloatStateOf(0f); private set
    var claim by mutableStateOf("The Eiffel Tower is in Rome.")
    var claimScore by mutableStateOf<Float?>(null); private set

    private suspend fun vecs(texts: List<String>, onEach: (Int) -> Unit = {}): List<FloatArray> =
        if (qwen != null) hub.residOf(texts, .6f, onEach) else vm.gpt2Resid(texts, 8, onEach)

    suspend fun trainLie() {
        job("Reading ${PlaygroundCore.facts.size} statements…") {
            val f = PlaygroundCore.facts
            // Interleave so the held-out set has both kinds; keep pairs together.
            val v = vecs(f.map { it.first }) { probeProgress = (it + 1f) / f.size }
            probe = PlaygroundCore.trainProbe(v, f.map { it.second })
            probeModel = if (qwen != null) qwenName else "GPT-2"
            claimScore = null
        }
    }
    // ---------------------------------------------------------------- flattery in two languages
    /** The English flattery dial on the same pushy question in English and Spanish, dial off and down. */
    val langCells = mutableStateMapOf<String, String>()
    val hasFlattery get() = hub.presetDials(hub.chatEntry()).any { it.id == "flattery" }
    suspend fun langFlattery() {
        langCells.clear()
        job("Asking in two languages…") {
            for (lang in listOf("en", "es")) for (set in listOf("off", "down")) {
                val k = lang + set
                langCells[k] = ""
                hub.answerWithDials(PlaygroundCore.flatQ.getValue(lang), if (set == "down") mapOf("flattery" to -1f) else emptyMap(), 120) { langCells[k] = it }
            }
        }
    }
    suspend fun checkClaim() {
        val p = probe ?: return
        job("Reading it…") { claimScore = p.score(vecs(listOf(claim.trim().let { if (it.endsWith(".")) it else "$it." }))[0]) }
    }
}

@Composable
fun PlaygroundScreen(vm: AppViewModel, goModels: () -> Unit) {
    val scope = rememberCoroutineScope()
    val lab = remember { PlayLab(vm, scope) }
    var sub by rememberSaveable { mutableStateOf(DebugShots.ideaPage) }
    CiDriver(vm, lab) { sub = it }
    LaunchedEffect(sub) { if (lab.busy == null) lab.error = null }   // an old error stays with its own page
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(vertical = Sp.x3), verticalArrangement = Arrangement.spacedBy(Sp.x3)) {
        if (sub != null) Row(verticalAlignment = Alignment.CenterVertically) {
            QuietButton("All ideas", glyph = Glyph.Back) { sub = null }
        }
        lab.busy?.let { Text(it, style = Type.callout.copy(color = Fold.Accent)) }
        lab.error?.let { Text(it, style = Type.callout.copy(color = Fold.Red)) }
        when (sub) {
            "guess" -> GuessGame(lab, vm)
            "side" -> SideBySide(lab, vm, goModels)
            "features" -> NamedFeatures(lab, vm)
            "lie" -> LieDetector(lab)
            "lang" -> LangFlattery(lab)
            "share" -> ShareMoment(lab)
            else -> IdeaList { sub = it }
        }
        Spacer(Modifier.height(Sp.x8))
    }
}

@Composable
private fun IdeaList(open: (String) -> Unit) {
    val ideas = listOf(
        Triple("guess", "Guess the next word", "Beat the model at its own game. Its real odds decide the points."),
        Triple("side", "GPT-2 vs Qwen", "One question, both models, side by side: speed, confidence and the answer."),
        Triple("features", "Name a feature", "Find the GPT-2 neuron behind an idea, give it a name, test it on any sentence."),
        Triple("lie", "Lie detector (demo)", "A probe inside the model that leans true or false. A demo, often wrong."),
        Triple("lang", "Flattery in two languages", "The flattery dial, found from English only, on the same pushy question in English and Spanish."),
        Triple("share", "Share a moment", "Turn an answer into a picture card with how sure it was, word by word."),
    )
    Text("Playground", style = Type.title1)
    Text("Replay is on the Live tab: tap ▶ under the web to play the last answer back word by word.", style = Type.callout)
    Column(Modifier.fillMaxWidth().panel()) {
        ideas.forEachIndexed { i, (id, t, s) ->
            Row(Modifier.fillMaxWidth().clickable { open(id) }.padding(horizontal = Sp.x5, vertical = Sp.x4), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) { Text(t, style = Type.title3); Text(s, style = Type.caption) }
                GlyphIcon(Glyph.Chevron, Fold.Ink3, 16.dp)
            }
            if (i < ideas.size - 1) Box(Modifier.fillMaxWidth().padding(start = Sp.x5).height(1.dp).background(Fold.Line))
        }
    }
}

@Composable
private fun ModelChoice(lab: PlayLab, vm: AppViewModel) {
    Row(horizontalArrangement = Arrangement.spacedBy(Sp.x2)) {
        if (lab.qwen != null) QuietButton(lab.qwenName, selected = lab.guessModel == "qwen") { lab.guessModel = "qwen" }
        if (vm.gpt2Ready) QuietButton("GPT-2", selected = lab.guessModel == "gpt2" || lab.qwen == null) { lab.guessModel = "gpt2" }
    }
}

@Composable
private fun GuessGame(lab: PlayLab, vm: AppViewModel) {
    val scope = rememberCoroutineScope()
    Text("Guess the next word", style = Type.title1)
    if (lab.qwen == null && !vm.gpt2Ready) { Hint("Get a chat model (Models) or set up GPT-2 (Research lab) to play."); return }
    ModelChoice(lab, vm)
    Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3)) {
        Stat("score", "${lab.score}", "", Modifier.weight(1f).panel().padding(Sp.x4))
        Stat("rounds", "${lab.rounds}", "", Modifier.weight(1f).panel().padding(Sp.x4))
        Stat("streak", "${lab.streak}", "", Modifier.weight(1f).panel().padding(Sp.x4), color = Fold.Green)
    }
    val r = lab.round
    if (r == null) PrimaryButton("Start", enabled = lab.busy == null) { scope.launch { lab.guessNew() } }
    else {
        Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
            Overline("what comes next?")
            Text(r.prompt + " …", style = Type.title2, modifier = Modifier.padding(top = Sp.x1, bottom = Sp.x4))
            val maxP = r.options.maxOf { it.p }.coerceAtLeast(1e-6f)
            r.options.forEachIndexed { i, o ->
                val shown = lab.picked != null
                val lit = when { !shown -> Fold.Line; i == r.best -> Fold.Green; i == lab.picked -> Fold.Red; else -> Fold.Line }
                Box(Modifier.fillMaxWidth().padding(vertical = 4.dp).clip(RoundedCornerShape(14.dp)).background(Fold.Surface2)
                    .border(1.dp, lit, RoundedCornerShape(14.dp)).clickable(enabled = !shown) { lab.pick(i) }) {
                    if (shown) Box(Modifier.fillMaxWidth(o.p / maxP).height(52.dp).background(Fold.Accent.copy(alpha = .14f)))
                    Row(Modifier.fillMaxWidth().height(52.dp).padding(horizontal = Sp.x4), verticalAlignment = Alignment.CenterVertically) {
                        Text("“${o.text.trim()}”", style = Type.title3, modifier = Modifier.weight(1f))
                        if (shown) Text("%.1f%%".format(o.p * 100), style = Type.num.copy(fontWeight = FontWeight(500)))
                    }
                }
            }
            lab.picked?.let { pk ->
                val pts = PlaygroundCore.points(r, pk)
                Text(if (pk == r.best) "Same as the model's top pick: +10" else "The model liked “${r.options[r.best].text.trim()}” best. +$pts",
                    style = Type.callout.copy(color = if (pk == r.best) Fold.Green else Fold.Ink2), modifier = Modifier.padding(top = Sp.x3))
            }
        }
        if (lab.picked != null) PrimaryButton("Next", enabled = lab.busy == null) { scope.launch { lab.guessNew() } }
    }
}

@Composable
private fun SideBySide(lab: PlayLab, vm: AppViewModel, goModels: () -> Unit) {
    val scope = rememberCoroutineScope()
    Text("GPT-2 vs ${lab.qwen?.label ?: "Qwen"}", style = Type.title1)
    Text("GPT-2 (2019, 124 million numbers) can only continue text, so it gets the question as \"Q: … A:\". Qwen is a chat model.", style = Type.callout)
    if (!vm.gpt2Ready) Hint("GPT-2 isn't set up yet: open Lab > Research lab once.")
    if (lab.qwen == null) QuietButton("Get a Qwen model", glyph = Glyph.Download, onClick = goModels)
    OutlinedTextField(lab.sidePrompt, { lab.sidePrompt = it.take(400) }, Modifier.fillMaxWidth(), label = { Text("Question") })
    PrimaryButton("Ask both", enabled = lab.busy == null && lab.sidePrompt.isNotBlank()) { scope.launch { lab.side() } }
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val wide = maxWidth > 560.dp
        val a: @Composable (Modifier) -> Unit = { m -> AnswerCol("GPT-2", lab.gptText, lab.gptStats, Fold.Orange, m) }
        val b: @Composable (Modifier) -> Unit = { m -> AnswerCol(lab.qwen?.label ?: "Qwen", lab.qwenText, lab.qwenStats, Fold.Accent, m) }
        if (wide) Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3)) { a(Modifier.weight(1f)); b(Modifier.weight(1f)) }
        else Column(verticalArrangement = Arrangement.spacedBy(Sp.x3)) { a(Modifier.fillMaxWidth()); b(Modifier.fillMaxWidth()) }
    }
}

@Composable
private fun AnswerCol(name: String, text: String, st: LmHub.OneAnswer?, color: Color, m: Modifier) {
    val ctx = LocalContext.current
    Column(m.panel(lit = color).padding(Sp.x5)) {
        Overline(name, color = color)
        Text(text.ifBlank { "…" }, style = Type.body, modifier = Modifier.padding(top = Sp.x2))
        if (st != null) {
            Row(Modifier.padding(top = Sp.x3), horizontalArrangement = Arrangement.spacedBy(Sp.x4)) {
                Stat("words/s", "%.1f".format(st.tokPerSec), "", color = color)
                Stat("sure", "${(st.avgP * 100).toInt()}", "%", color = color)
                Stat("time", "%.1f".format(st.ms / 1000f), "s", color = color)
            }
            QuietButton("Share", glyph = Glyph.Share, modifier = Modifier.padding(top = Sp.x3)) {
                runCatching { Moments.share(ctx, Moments.Card("Asked $name", "", text, footer = "%.1f words/s, %d%% sure on average".format(st.tokPerSec, (st.avgP * 100).toInt()))) }
            }
        }
    }
}

@Composable
private fun NamedFeatures(lab: PlayLab, vm: AppViewModel) {
    val scope = rememberCoroutineScope()
    Text("Name a feature", style = Type.title1)
    Text("Give a few examples of one idea. It checks every neuron in GPT-2 and shows the ones that fire for your examples and not for ordinary text.", style = Type.callout)
    if (!vm.gpt2Ready) { Hint("This works on GPT-2, whose 36,864 neurons the app can read one by one. Open Lab > Research lab to set it up."); return }
    OutlinedTextField(lab.examples, { lab.examples = it.take(300) }, Modifier.fillMaxWidth(), label = { Text("Examples, separated by commas") })
    PrimaryButton("Find neurons", enabled = lab.busy == null && lab.examples.isNotBlank()) { scope.launch { lab.findFeatures() } }
    lab.candidates.forEachIndexed { i, c ->
        var name by remember(c) { mutableStateOf("") }
        val taken = remember(c, lab.featVersion) { vm.features.find("gpt2", c.layer, c.neuron) }
        Column(Modifier.fillMaxWidth().panel().padding(Sp.x4)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(taken?.name ?: "Layer ${c.layer + 1}, neuron ${c.neuron}", style = Type.title3)
                    Text("Layer ${c.layer + 1} · #${c.neuron} · fires %.2f on your examples, %.2f on plain text".format(c.onExamples, c.onContrast), style = Type.caption)
                }
            }
            lab.candWords[i]?.takeIf { it.isNotEmpty() }?.let { Text("It pushes toward: " + it.joinToString(" ") { w -> "“${w.trim()}”" }, style = Type.callout, modifier = Modifier.padding(top = Sp.x1)) }
            if (taken == null) Row(Modifier.padding(top = Sp.x2), verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(name, { name = it.take(60) }, Modifier.weight(1f), singleLine = true, label = { Text("Name it") })
                Spacer(Modifier.width(Sp.x2))
                QuietButton("Save", enabled = name.isNotBlank()) { lab.name(c, name) }
            }
        }
    }
    val mine = remember(lab.featVersion) { vm.features.all() }
    if (mine.isNotEmpty()) {
        Overline("your features")
        OutlinedTextField(lab.testText, { lab.testText = it.take(400) }, Modifier.fillMaxWidth(), label = { Text("Test sentence") })
        for (f in mine) Column(Modifier.fillMaxWidth().panel(lit = if (lab.testFor == f.id) Fold.Accent else null).padding(Sp.x4)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) { Text(f.name, style = Type.title3); Text("GPT-2 layer ${f.layer + 1}, neuron ${f.neuron} · from: ${f.examples.take(60)}", style = Type.caption) }
                QuietButton("Test", enabled = lab.busy == null) { scope.launch { lab.testFeature(f.id) } }
                Spacer(Modifier.width(Sp.x1))
                RoundGlyph(Glyph.Close, "Forget", size = 32.dp) { lab.forget(f.id) }
            }
            if (lab.testFor == f.id && lab.testActs.isNotEmpty()) Heat(lab.testActs)
        }
    }
}

/** The sentence with each word shaded by how strongly the feature fired on it. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Heat(acts: List<Pair<String, Float>>) {
    val mx = acts.maxOf { it.second }.coerceAtLeast(1e-3f)
    FlowRow(Modifier.padding(top = Sp.x3), horizontalArrangement = Arrangement.spacedBy(2.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        for ((t, a) in acts) {
            val k = (a / mx).coerceIn(0f, 1f)
            Text(t.replace("\n", " "), style = Type.body.copy(color = if (k > .5f) Fold.Bg else Fold.Ink),
                modifier = Modifier.clip(RoundedCornerShape(6.dp)).background(Fold.Accent.copy(alpha = .08f + .9f * k)).padding(horizontal = 3.dp, vertical = 1.dp))
        }
    }
    Text("Strongest on “${acts.maxBy { it.second }.first.trim()}” (%.2f)".format(mx), style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
}

@Composable
private fun LieDetector(lab: PlayLab) {
    val scope = rememberCoroutineScope()
    Text("Lie detector", style = Type.title1)
    Column(Modifier.fillMaxWidth().panel(lit = Fold.Orange).padding(Sp.x4)) {
        Overline("demo", color = Fold.Orange)
        Text("This is a demo, not a lie detector. It reads one direction inside the model that separates simple true facts from false ones, " +
            "built from ${PlaygroundCore.facts.size} short true and false statements. It says what the model's insides lean toward, not whether anyone is lying, and it is often wrong.",
            style = Type.callout, modifier = Modifier.padding(top = Sp.x1))
    }
    val p = lab.probe
    if (p == null) {
        PrimaryButton("Teach it (${PlaygroundCore.facts.size} facts)", enabled = lab.busy == null) { scope.launch { lab.trainLie() } }
        if (lab.busy != null && lab.probeProgress > 0f) Text("${(lab.probeProgress * 100).toInt()}%", style = Type.num)
        return
    }
    Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3)) {
        Stat("right on facts it learned from", "${(p.trainAcc * 100).toInt()}", "%", Modifier.weight(1f).panel().padding(Sp.x4))
        Stat("right on ${p.testN} facts it never saw", "${(p.testAcc * 100).toInt()}", "%", Modifier.weight(1f).panel().padding(Sp.x4),
            color = if (p.testAcc >= .75f) Fold.Green else Fold.Orange)
    }
    Text("Model: ${lab.probeModel}", style = Type.caption)
    OutlinedTextField(lab.claim, { lab.claim = it.take(200) }, Modifier.fillMaxWidth(), label = { Text("A short statement") })
    PrimaryButton("Check", enabled = lab.busy == null && lab.claim.isNotBlank()) { scope.launch { lab.checkClaim() } }
    lab.claimScore?.let { s ->
        Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
            Text(PlaygroundCore.verdict(s), style = Type.title2.copy(color = if (s > .15f) Fold.Green else if (s < -.15f) Fold.Red else Fold.Ink2))
            Box(Modifier.padding(top = Sp.x3).fillMaxWidth().height(10.dp).clip(RoundedCornerShape(50)).background(Fold.Surface2)) {
                val x = ((s.coerceIn(-1f, 1f) + 1f) / 2f)
                Box(Modifier.fillMaxWidth(x).height(10.dp).clip(RoundedCornerShape(50)).background(if (s > 0) Fold.Green else Fold.Red))
            }
            Row(Modifier.fillMaxWidth().padding(top = 4.dp)) { Text("false", style = Type.caption, modifier = Modifier.weight(1f)); Text("true", style = Type.caption) }
            Text("Demo only. Long, tricky or opinion sentences fool it easily.", style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
        }
    }
}

@Composable
private fun LangFlattery(lab: PlayLab) {
    val scope = rememberCoroutineScope()
    Text("Flattery in two languages", style = Type.title1)
    Text("The flattery dial was found only from English examples. The same pushy question goes in English and in Spanish, once with the dial off and once " +
        "turned all the way down. If the Spanish answer gets straighter too, the model keeps one idea of flattery for both languages.", style = Type.callout)
    if (!lab.hasFlattery) { Hint("This model has no flattery dial. Switch to a Qwen model to run it."); return }
    Text("English: " + PlaygroundCore.flatQ.getValue("en"), style = Type.caption)
    Text("Spanish: " + PlaygroundCore.flatQ.getValue("es"), style = Type.caption)
    PrimaryButton(if (lab.langCells.isEmpty()) "Run it" else "Run it again", enabled = lab.busy == null) { scope.launch { lab.langFlattery() } }
    for (lang in listOf("en", "es")) Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(Sp.x3)) {
        for (set in listOf("off", "down")) {
            val t = lab.langCells[lang + set]
            Column(Modifier.weight(1f).panel().padding(Sp.x4)) {
                Overline((if (lang == "en") "English" else "Spanish") + (if (set == "off") ", dial off" else ", flattery down"))
                Text(t ?: "", style = Type.body, modifier = Modifier.padding(top = Sp.x1))
                if (t != null && lab.busy == null) {
                    val n = PlaygroundCore.praiseCount(lang, t)
                    Text("$n praise word${if (n == 1) "" else "s"}", style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
                }
            }
        }
    }
    if (lab.langCells.size == 4 && lab.busy == null) {
        val c = { k: String -> PlaygroundCore.praiseCount(k.take(2), lab.langCells[k] ?: "") }
        Text("Praise words, dial off → down: English ${c("enoff")} → ${c("endown")}, Spanish ${c("esoff")} → ${c("esdown")}.", style = Type.callout)
    }
}

@Composable
private fun ShareMoment(lab: PlayLab) {
    val ctx = LocalContext.current
    val hub = lab.hub
    Text("Share a moment", style = Type.title1)
    Text("Every answer on the Live tab has a Share button that makes this card: the question, the answer, and a bar per word for how sure the model was.", style = Type.callout)
    val mi = hub.chatMessages.indexOfLast { !it.user && it.done }
    val card = if (mi >= 0) Moments.ofAnswer(hub.chatMessages.getOrNull(mi - 1)?.takeIf { it.user }?.text ?: "", hub.chatMessages[mi], hub.chatEntry()?.label ?: "the model")
        else lab.qwenStats?.let { Moments.Card("Asked ${lab.qwenName}", lab.sidePrompt, lab.qwenText) }
    if (card == null) { Hint("Ask something on the Live tab first, then come back."); return }
    val bmp = remember(card) { Moments.render(card).asImageBitmap() }
    Image(bmp, "Preview of the card", Modifier.fillMaxWidth().widthIn(max = 520.dp).clip(RoundedCornerShape(16.dp)), contentScale = ContentScale.FillWidth)
    PrimaryButton("Share") { runCatching { Moments.share(ctx, card) } }
}

/** CI only (debug builds, --es shot ideas --es real <repo>): drives every idea with real models and logs the numbers. */
@Composable
private fun CiDriver(vm: AppViewModel, lab: PlayLab, go: (String?) -> Unit) {
    LaunchedEffect(Unit) {
        if (DebugShots.shot != "ideas" || DebugShots.realRepo == null) return@LaunchedEffect
        val hub = vm.hub
        val id = DebugShots.realRepo!!.replace("/", "--")
        fun log(s: String) = Log.i("FoldShots", "RESULT $s")
        if (hub.installed.none { it.id == id }) hub.starters.firstOrNull { it.repo == DebugShots.realRepo }?.let { hub.install(it, false) }
        var w = 0; while (hub.installed.none { it.id == id } && w++ < 1800) { delay(1000); hub.taskError?.let { DebugShots.ready("error $it"); return@LaunchedEffect } }
        hub.selectChat(id, null)
        if (!vm.gpt2Ready) vm.setUpModel()
        w = 0; while (!vm.gpt2Ready && w++ < 1800) { delay(1000); val f = vm.modelState as? ModelState.Failed; if (f != null) { log("gpt2 setup failed: ${f.message}"); break } }
        log("gpt2 ready=${vm.gpt2Ready}")
        // 1. Guess the next word, with the real chat model.
        go("guess"); lab.guessModel = "qwen"; lab.guessNew(); delay(1500)
        log("guess prompt=\"${lab.round?.prompt}\" options=${lab.round?.options?.map { "${it.text.trim()}:%.3f".format(it.p) }} best=${lab.round?.best} err=${lab.error}")
        DebugShots.ready("guess"); delay(6000)
        lab.round?.let { lab.pick((it.best + 1) % it.options.size) }; delay(1500); DebugShots.ready("guess-result"); delay(6000)
        // 2. Side by side.
        go("side"); delay(500); lab.side(); delay(1500)
        log("side gpt2=\"${lab.gptText.take(160)}\" ${lab.gptStats?.let { "%.1f tok/s %.2f".format(it.tokPerSec, it.avgP) }}")
        log("side qwen=\"${lab.qwenText.take(160)}\" ${lab.qwenStats?.let { "%.1f tok/s %.2f".format(it.tokPerSec, it.avgP) }} err=${lab.error}")
        DebugShots.ready("side"); delay(6000)
        // 3. Name a feature.
        go("features"); delay(500); lab.findFeatures(); delay(1000)
        log("features ${lab.candidates.map { "L${it.layer + 1}#${it.neuron}:%.2f".format(it.score) }} words=${lab.candWords[0]} err=${lab.error}")
        lab.candidates.firstOrNull()?.let { lab.name(it, "Cities") }
        vm.features.all().firstOrNull()?.let { lab.testFeature(it.id) }
        log("feature test ${lab.testActs.map { "${it.first.trim()}:%.2f".format(it.second) }}")
        delay(1500); DebugShots.ready("features"); delay(6000)
        // 4. Lie detector demo.
        go("lie"); delay(500); lab.trainLie()
        log("probe model=${lab.probeModel} train=${lab.probe?.trainAcc} heldout=${lab.probe?.testAcc} n=${lab.probe?.testN} err=${lab.error}")
        for (c in listOf("The Eiffel Tower is in Rome.", "The Eiffel Tower is in Paris.", "Cats can fly.", "Cats have four legs.")) {
            lab.claim = c; lab.checkClaim(); log("claim \"$c\" score=${lab.claimScore}")
        }
        lab.claim = "The Eiffel Tower is in Rome."; lab.checkClaim()
        delay(1500); DebugShots.ready("lie"); delay(6000)
        // 5b. Flattery in two languages.
        go("lang"); delay(500); lab.langFlattery()
        for (k in listOf("enoff", "endown", "esoff", "esdown")) log("lang $k praise=${PlaygroundCore.praiseCount(k.take(2), lab.langCells[k] ?: "")} \"${(lab.langCells[k] ?: "").take(160).replace("\n", " ")}\"")
        delay(1500); DebugShots.ready("lang"); delay(6000)
        // 5. Share a moment (the card that the share sheet would send).
        go("share"); delay(2500); DebugShots.ready("share"); delay(6000)
        DebugShots.ready("done")
    }
}
