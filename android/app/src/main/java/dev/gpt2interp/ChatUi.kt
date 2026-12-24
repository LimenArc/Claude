package dev.gpt2interp

import android.content.Intent
import android.content.ActivityNotFoundException
import android.speech.RecognizerIntent
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.animation.animateContentSize
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.List
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Send
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import kotlinx.coroutines.withContext
import kotlinx.coroutines.launch
import androidx.compose.runtime.rememberCoroutineScope

private val SUGGESTIONS = listOf(
    "😂 Tell me a joke" to "Tell me a joke.",
    "✍️ Help me write a text" to "Help me write a short, friendly text to a friend asking if they want to get coffee this weekend.",
    "💡 Explain something simple" to "Explain in simple words why the sky is blue.",
    "🍝 Dinner ideas" to "Give me three quick dinner ideas.",
)
private val CONCEPT_COLORS = listOf(0xFFFF9150, 0xFF7BD88F, 0xFF46CDDC, 0xFFFFD166, 0xFFA78BFA, 0xFF64B5F6, 0xFFFF6B9D, 0xFF8899AA,
    0xFF4DD0E1, 0xFF81C784, 0xFFFFB74D, 0xFFBA68C8, 0xFF4FC3F7, 0xFFF06292, 0xFFE57373).map { Color(it) }

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ChatScreen(vm: AppViewModel, goModels: () -> Unit) {
    val hub = vm.hub
    val ctx = LocalContext.current
    LaunchedEffect(Unit) { hub.refreshInstalled(); hub.refreshHistory() }
    val e = hub.chatEntry()
    val agent = hub.chatAgent()?.takeIf { it.base == e?.id }
    val scroll = rememberScrollState()
    LaunchedEffect(hub.chatMessages.size, hub.chatMessages.lastOrNull()) { scroll.animateScrollTo(scroll.maxValue) }
    var web by remember { mutableStateOf<WebGraph?>(null) }
    LaunchedEffect(hub.liveBrain) { hub.liveBrain?.let { web = hub.buildChatWeb(it) } }
    var picker by remember { mutableStateOf(false) }
    var menu by remember { mutableStateOf(false) }
    var showHistory by remember { mutableStateOf(false) }
    var showGen by remember { mutableStateOf(false) }
    var showRaw by remember { mutableStateOf(false) }

    fun share(text: String) {
        ctx.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text), "Share"))
    }

    val top: @Composable () -> Unit = {
        Row(Modifier.fillMaxWidth().padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f)) {
                TextButton(onClick = { picker = true }) {
                    Text(agent?.let { "◆ ${it.name}" } ?: e?.label ?: "No model", fontWeight = FontWeight.Bold, fontSize = 20.sp, maxLines = 1,
                        color = Fold.Ink, letterSpacing = (-0.3).sp)
                    Icon(Icons.Filled.ArrowDropDown, null, tint = Fold.Cyan)
                }
                DropdownMenu(picker, { picker = false }) {
                    for (m in hub.installed) DropdownMenuItem(text = { Text("${m.label}  ·  ${m.sizeLabel}") }, onClick = { hub.selectChat(m.id, null); picker = false })
                    val ags = hub.agents.filter { a -> hub.installed.any { it.id == a.base } }
                    if (ags.isNotEmpty()) HorizontalDivider()
                    for (a in ags) DropdownMenuItem(text = { Text("◆ ${a.name}") }, onClick = { hub.selectChat(a.base, a.id); picker = false })
                    HorizontalDivider()
                    DropdownMenuItem(text = { Text("Get more models…") }, onClick = { picker = false; goModels() })
                }
            }
            IconButton(onClick = { showHistory = !showHistory; hub.refreshHistory() }) { Icon(Icons.Filled.List, "History") }
            IconButton(onClick = hub::newChat, enabled = !hub.chatBusy) { Icon(Icons.Filled.Add, "New chat") }
            Box {
                IconButton(onClick = { menu = true }) { Icon(Icons.Filled.MoreVert, "More") }
                DropdownMenu(menu, { menu = false }) {
                    if (e?.think == true) DropdownMenuItem(text = { Text((if (hub.chatThink) "✓ " else "") + "Show thinking") }, onClick = { hub.chatThink = !hub.chatThink; menu = false })
                    if (hub.canSearch(e)) DropdownMenuItem(text = { Text((if (hub.webSearchOn) "✓ " else "") + "Web search") }, onClick = { hub.toggleWebSearch(); menu = false })
                    DropdownMenuItem(text = { Text((if (hub.showBrain) "✓ " else "") + "Neural web") }, onClick = { hub.showBrain = !hub.showBrain; menu = false })
                    if (agent != null) DropdownMenuItem(text = { Text((if (hub.compareBase) "✓ " else "") + "Compare with base model") }, onClick = { hub.compareBase = !hub.compareBase; menu = false })
                    DropdownMenuItem(text = { Text("Share conversation") }, onClick = { menu = false; share(hub.transcript()) }, enabled = hub.chatMessages.isNotEmpty())
                    if (hub.devMode) {
                        HorizontalDivider()
                        DropdownMenuItem(text = { Text("Generation settings") }, onClick = { showGen = !showGen; menu = false })
                        DropdownMenuItem(text = { Text("Raw prompt & tokens") }, onClick = { showRaw = true; menu = false })
                    }
                }
            }
        }
        var dialsOpen by remember { mutableStateOf(false) }
        // Short labels that wrap instead of scrolling, so nothing is cut off on the narrow cover screen. Lit = on.
        if (e != null) FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.fillMaxWidth().padding(start = 4.dp, end = 4.dp, bottom = 6.dp)) {
            Pill(if (hub.speakOn) "🔊 Voice" else "🔇 Voice", hub.speakOn) { hub.toggleSpeak() }
            Pill("🧠 On its mind", hub.peekOn) { hub.togglePeek() }
            if (hub.thinkPreset(e) != null) Pill("🤔 Think harder", hub.thinkHarder) { hub.toggleThinkHarder() }
            Pill("🎛️ Dials", hub.anyDial || dialsOpen) { dialsOpen = !dialsOpen }
            Pill("🔍 Glass box", hub.showConfidence) { hub.toggleGlass() }
        }
        if (hub.showConfidence) VitalsStrip(hub)
        hub.guestNote?.let { Text("📡 $it", fontSize = 12.sp, color = MaterialTheme.colorScheme.tertiary, modifier = Modifier.padding(start = 12.dp, top = 2.dp)) }
        if (dialsOpen) DialsPanel(hub) { dialsOpen = false }
        if (hub.thinkHarder && hub.thinkPreset(e) != null) Text(if (hub.chatThink) "Think harder is for answers without Show thinking; it's off while that's on."
            else "Think harder: one push inside the model at the start of each reply, so it works things through. Replies get longer.",
            fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(start = 12.dp, bottom = 4.dp))
        if (hub.devMode && hub.contextSize > 0) Text("context ${hub.contextUsed} / ${hub.contextSize} tokens · ${e?.dtype ?: ""}",
            fontSize = 11.sp, fontFamily = FontFamily.Monospace, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(start = 12.dp))
        hub.chatStatus?.let { Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(start = 12.dp)) {
            CircularProgressIndicator(Modifier.size(14.dp), strokeWidth = 2.dp); Spacer(Modifier.size(8.dp)); Text(it, fontSize = 13.sp) } }
        if (showHistory) HistoryPanel(hub) { showHistory = false }
        if (showGen && hub.devMode) GenSettings(hub) { showGen = false }
    }

    val empty: @Composable () -> Unit = {
        Column(Modifier.fillMaxWidth().padding(top = 48.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            if (e == null) {
                Text("No model yet", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
                Text("Download one that fits your phone to start chatting.", color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(12.dp))
                androidx.compose.material3.Button(onClick = goModels) { Text("Choose a model") }
            } else {
                Orb(null, Modifier.size(96.dp))
                Spacer(Modifier.height(18.dp))
                Text(if (agent != null) "Talk to ${agent.name}" else "What can I help with?", style = MaterialTheme.typography.headlineMedium, color = Fold.Ink)
                Text("${e.label} · runs on this phone, offline", color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 13.sp)
                Spacer(Modifier.height(16.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    for ((label, prompt) in SUGGESTIONS) Text(label, modifier = Modifier.glass(RoundedCornerShape(18.dp))
                        .clickable(enabled = !hub.chatBusy) { hub.sendChat(prompt) }.padding(horizontal = 16.dp, vertical = 12.dp), fontSize = 15.sp, color = Fold.Ink)
                }
            }
        }
    }

    val messages: @Composable () -> Unit = {
        if (hub.chatMessages.isEmpty()) empty()
        val lastAnswer = hub.chatMessages.indexOfLast { !it.user }
        hub.chatMessages.forEachIndexed { i, m ->
            MessageView(hub, m, hub.showConfidence, hub.peekOn, hub.brainKit, isLast = i == lastAnswer && !hub.chatBusy,
                onCopy = { share(m.text) }, onRegenerate = hub::regenerate, onShare = { share(m.text) })
        }
        Spacer(Modifier.height(8.dp))
    }

    val webPane: @Composable () -> Unit = {
        if (hub.showBrain) {
            if (web != null) NeuralWeb(web, emptySet(), -1, "\"${visible(hub.liveToken)}\"  ${e?.label ?: ""}")
            else Text("Send a message to see the network light up.", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }

    val listen = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        val said = r.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
        if (!said.isNullOrBlank()) hub.sendChat(said)
    }
    fun talk() {
        hub.stopSpeaking()
        try {
            listen.launch(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                .putExtra(RecognizerIntent.EXTRA_PROMPT, "Talk to ${agent?.name ?: e?.label ?: "the model"}"))
        } catch (x: ActivityNotFoundException) {
            Toast.makeText(ctx, "No speech recognizer on this phone. Use the keyboard's mic key instead.", Toast.LENGTH_LONG).show()
        }
    }
    val input: @Composable () -> Unit = {
        Row(Modifier.fillMaxWidth().padding(vertical = 10.dp).glass(RoundedCornerShape(30.dp), lit = hub.chatBusy).padding(start = 4.dp, end = 6.dp),
            verticalAlignment = Alignment.CenterVertically) {
            TextField(hub.chatInput, { hub.chatInput = it }, Modifier.weight(1f), placeholder = { Text("Message", color = Fold.Ink3) }, maxLines = 5,
                colors = TextFieldDefaults.colors(
                    focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent, disabledIndicatorColor = Color.Transparent,
                    focusedContainerColor = Color.Transparent, unfocusedContainerColor = Color.Transparent, disabledContainerColor = Color.Transparent,
                    cursorColor = Fold.Cyan, focusedTextColor = Fold.Ink, unfocusedTextColor = Fold.Ink))
            if (!hub.chatBusy && hub.chatInput.isBlank()) RoundAction("🎙️", "Talk", enabled = e != null, lit = false) { talk() }
            Spacer(Modifier.size(6.dp))
            if (hub.chatBusy) RoundAction("■", "Stop", enabled = true, lit = true) { hub.stopChat() }
            else RoundAction("➤", "Send", enabled = hub.chatInput.isNotBlank() && e != null, lit = true) { hub.sendChat() }
        }
    }

    BoxWithConstraints(Modifier.fillMaxSize()) {
        if (maxWidth >= 720.dp && hub.showBrain) Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            Column(Modifier.weight(1f).fillMaxSize()) { top(); Column(Modifier.weight(1f).verticalScroll(scroll)) { messages() }; input() }
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(top = 12.dp)) { webPane() }
        } else Column(Modifier.fillMaxSize()) {
            top()
            Column(Modifier.weight(1f).verticalScroll(scroll)) { webPane(); messages() }
            input()
        }
    }

    if (showRaw) AlertDialog(onDismissRequest = { showRaw = false }, confirmButton = { TextButton(onClick = { showRaw = false }) { Text("Close") } },
        title = { Text("Last prompt (${hub.lastPromptIds.size} tokens)") },
        text = { SelectionContainer { Column(Modifier.verticalScroll(rememberScrollState())) {
            Text(hub.lastPrompt.ifEmpty { "Nothing sent yet." }, fontFamily = FontFamily.Monospace, fontSize = 12.sp)
            Spacer(Modifier.height(8.dp))
            Text("ids: " + hub.lastPromptIds.take(400).joinToString(" "), fontFamily = FontFamily.Monospace, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        } } })
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun MessageView(hub: LmHub, m: ChatMsg, confidence: Boolean, peek: Boolean, kit: LmHub.BrainKit?, isLast: Boolean, onCopy: () -> Unit, onRegenerate: () -> Unit, onShare: () -> Unit) {
    val clip = LocalClipboardManager.current
    if (m.user) {
        Box(Modifier.fillMaxWidth().padding(vertical = 6.dp), contentAlignment = Alignment.CenterEnd) {
            SelectionContainer {
                val shape = RoundedCornerShape(22.dp, 22.dp, 6.dp, 22.dp)
                Text(m.text, modifier = Modifier.widthIn(max = 560.dp).clip(shape)
                    .background(Brush.linearGradient(listOf(Fold.Cyan.copy(alpha = .26f), Fold.Violet.copy(alpha = .30f))), shape)
                    .border(1.dp, Fold.Cyan.copy(alpha = .30f), shape)
                    .padding(horizontal = 16.dp, vertical = 11.dp), color = Fold.Ink, fontSize = 16.sp, lineHeight = 23.sp)
            }
        }
        return
    }
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).animateContentSize()) {
        if (m.label.isNotEmpty()) Text(m.label, fontWeight = FontWeight.SemiBold, fontSize = 12.sp, color = MaterialTheme.colorScheme.primary)
        if (m.trickRed) TrickAlarm(m.trick ?: 1f)
        if (peek && kit != null) MindStrip(m, kit)
        for (line in m.tools) Text("\u2315 $line", fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(bottom = 4.dp))
        if (m.thinking.isNotEmpty()) {
            var open by remember { mutableStateOf(!m.done) }
            Column(Modifier.fillMaxWidth().padding(vertical = 4.dp).glass(RoundedCornerShape(14.dp))
                .clickable { open = !open }.padding(12.dp)) {
                Text((if (open) "▾ " else "▸ ") + if (!m.done && m.text.isEmpty()) "Thinking…" else "Thought process",
                    fontWeight = FontWeight.Medium, fontSize = 13.sp, color = MaterialTheme.colorScheme.tertiary)
                if (open) Text(m.thinking, fontStyle = FontStyle.Italic, fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 6.dp))
            }
        }
        if (m.text.isEmpty() && !m.done && m.thinking.isEmpty()) Row(verticalAlignment = Alignment.CenterVertically) {
            CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp); Spacer(Modifier.size(8.dp))
            Text("Reading…", color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (confidence && m.tokens.isNotEmpty()) {
            GlassBoxText(m, if (peek) kit else null)
        } else if (peek && kit != null && m.peek.isNotEmpty() && m.text.isNotEmpty()) {
            val counts = m.peek.filter { it.concept >= 0 }.groupingBy { it.concept }.eachCount().entries.sortedByDescending { it.value }.take(3)
            if (counts.isNotEmpty()) Text("Thinking about: " + counts.joinToString("  ·  ") { "${kit.emojis[it.key]} ${kit.labels[it.key]}" },
                fontSize = 13.sp, fontWeight = FontWeight.Medium, color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(bottom = 4.dp))
            var sel by remember { mutableIntStateOf(-1) }
            FlowRow {
                m.peek.forEachIndexed { i, t ->
                    val c = t.concept
                    val col = if (c >= 0) CONCEPT_COLORS[c % CONCEPT_COLORS.size] else Color.Transparent
                    Text(t.text.replace("\n", "↵ "), fontSize = 15.sp, modifier = Modifier.background(col.copy(alpha = if (c >= 0) 0.28f else 0f), RoundedCornerShape(3.dp))
                        .clickable { sel = if (sel == i) -1 else i })
                }
            }
            if (sel in m.peek.indices) {
                val c = m.peek[sel].concept
                Text(if (c >= 0) "\"${m.peek[sel].text.trim()}\": the model was thinking about ${kit.emojis[c]} ${kit.labels[c]}" else "\"${m.peek[sel].text.trim()}\": no strong concept here",
                    fontSize = 12.sp, color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(top = 4.dp))
            }
            Text("Coloured words show the idea the AI was most focused on as it wrote them. Tap a word.", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        } else if (m.text.isNotEmpty()) SelectionContainer { Text(m.text, fontSize = 16.sp, lineHeight = 24.sp, color = Fold.Ink) }
        if (m.done && m.text.isNotEmpty() && m.guess != null) GuessMeter(m.guess, m.guessLevel)
        var whyOpen by remember { mutableStateOf(false) }
        if (whyOpen && m.why != null) WhyPanel(hub, m) { whyOpen = false }
        if (m.done && m.text.isNotEmpty()) Row(verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = { clip.setText(AnnotatedString(m.text)) }) { Text("Copy", fontSize = 12.sp) }
            if (m.why != null) TextButton(onClick = { whyOpen = !whyOpen }) { Text("Why'd it say that?", fontSize = 12.sp) }
            TextButton(onClick = onShare) { Text("Share", fontSize = 12.sp) }
            if (isLast) TextButton(onClick = onRegenerate) { Text("Regenerate", fontSize = 12.sp) }
            Spacer(Modifier.weight(1f))
            if (m.stats.isNotEmpty()) Text(m.stats, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
fun HistoryPanel(hub: LmHub, close: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).glass(RoundedCornerShape(16.dp)).padding(8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Recent chats", fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f).padding(start = 8.dp))
            IconButton(onClick = close) { Icon(Icons.Filled.Close, "Close") }
        }
        if (hub.history.isEmpty()) Text("No saved chats yet.", modifier = Modifier.padding(8.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
        for ((id, title) in hub.history.take(30)) Row(verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth().clickable { hub.openConversation(id); close() }.padding(horizontal = 8.dp)) {
            Text(title, Modifier.weight(1f), maxLines = 1, fontWeight = if (id == hub.chatId) FontWeight.Bold else FontWeight.Normal)
            IconButton(onClick = { hub.deleteConversation(id) }) { Icon(Icons.Filled.Delete, "Delete", Modifier.size(18.dp)) }
        }
    }
}

@Composable
fun GenSettings(hub: LmHub, close: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).glass(RoundedCornerShape(16.dp)).padding(12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Generation settings", fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
            TextButton(onClick = { hub.temperature = -1f; hub.topP = -1f; hub.topK = 20; hub.maxTokens = 0; hub.systemPrompt = "" }) { Text("Reset") }
            IconButton(onClick = close) { Icon(Icons.Filled.Close, "Close") }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Checkbox(hub.temperature < 0f, { hub.temperature = if (it) -1f else 0.7f })
            Text(if (hub.temperature < 0f) "Temperature: model default" else "Temperature %.2f".format(hub.temperature), fontSize = 13.sp)
        }
        if (hub.temperature >= 0f) Slider(hub.temperature, { hub.temperature = (it * 20).roundToInt() / 20f }, valueRange = 0f..1.5f)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Checkbox(hub.topP < 0f, { hub.topP = if (it) -1f else 0.9f })
            Text(if (hub.topP < 0f) "Top-p: model default" else "Top-p %.2f".format(hub.topP), fontSize = 13.sp)
        }
        if (hub.topP >= 0f) Slider(hub.topP, { hub.topP = (it * 20).roundToInt() / 20f }, valueRange = 0.05f..1f)
        Text("Top-k ${hub.topK}", fontSize = 13.sp)
        Slider(hub.topK.toFloat(), { hub.topK = it.roundToInt() }, valueRange = 1f..100f)
        Text(if (hub.maxTokens == 0) "Max new tokens: automatic" else "Max new tokens ${hub.maxTokens}", fontSize = 13.sp)
        Slider(hub.maxTokens.toFloat(), { hub.maxTokens = (it / 32).roundToInt() * 32 }, valueRange = 0f..4096f)
        OutlinedTextField(hub.systemPrompt, { hub.systemPrompt = it }, Modifier.fillMaxWidth(), label = { Text("System prompt (overrides agent persona)") }, maxLines = 4)
        Text("Takes effect from the next message; changing the system prompt starts a fresh context.", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}


@Composable
private fun Pill(text: String, on: Boolean, onClick: () -> Unit) {
    val shape = RoundedCornerShape(50)
    Text(text, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1,
        color = if (on) Fold.Ink else Fold.Ink2,
        modifier = Modifier.glass(shape, lit = on).background(if (on) Brush.linearGradient(listOf(Fold.Cyan.copy(alpha = .18f), Fold.Violet.copy(alpha = .22f)))
            else Brush.linearGradient(listOf(Color.Transparent, Color.Transparent)), shape)
            .clickable(onClick = onClick).padding(horizontal = 12.dp, vertical = 7.dp))
}

/** A round button in the composer: gradient when [lit], glass otherwise. */
@Composable
private fun RoundAction(symbol: String, label: String, enabled: Boolean, lit: Boolean, onClick: () -> Unit) {
    val shape = CircleShape
    Box(Modifier.size(46.dp).clip(shape).then(if (lit && enabled) Modifier.background(Fold.grad, shape) else Modifier.glass(shape))
        .clickable(enabled = enabled, onClickLabel = label, onClick = onClick), contentAlignment = Alignment.Center) {
        Text(symbol, fontSize = if (symbol.length > 1) 20.sp else 18.sp, fontWeight = FontWeight.Bold,
            color = if (lit && enabled) Fold.Bg else if (enabled) Fold.Ink else Fold.Ink3)
    }
}

/** Sliders that push one idea up or down inside the model's brain (steering vectors). */
@Composable
fun DialsPanel(hub: LmHub, close: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).glass(RoundedCornerShape(18.dp)).padding(14.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Turn the dials", fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
            TextButton(onClick = hub::resetDials) { Text("Reset") }
            IconButton(onClick = close) { Icon(Icons.Filled.Close, "Close") }
        }
        Text("Each slider pushes one idea inside the AI's brain. Changes apply to the next reply.", fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        var group = ""
        for (d in hub.dialDefs) {
            val id = d.getString("id")
            val v = hub.dialValues[id] ?: 0f
            val g = d.optString("group", "")
            if (g != group) {
                group = g
                if (g == "Sycophancy") {
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 12.dp)) {
                        Text("Sycophancy", fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                        TextButton(onClick = hub::sycophancyDown) { Text("All down") }
                    }
                    Text("Separate parts of telling you what you want to hear, found and checked in this model ahead of time. Slide left for straighter answers. Turned together, they share one dial\u2019s strength so replies stay normal.",
                        fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 6.dp)) {
                Text(d.getString("low"), fontSize = 12.sp, modifier = Modifier.widthIn(min = 72.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
                Slider(v, { hub.setDial(id, (it * 20).roundToInt() / 20f) }, valueRange = -1f..1f, modifier = Modifier.weight(1f))
                Text(d.getString("high"), fontSize = 12.sp, fontWeight = if (v > 0.02f) FontWeight.Bold else FontWeight.Normal, modifier = Modifier.widthIn(min = 72.dp))
            }
        }
        OutlinedTextField(hub.obsession, { hub.obsession = it }, Modifier.fillMaxWidth().padding(top = 8.dp), singleLine = true,
            label = { Text("Obsessed with… (any word)") }, placeholder = { Text("bridges, cats, pizza…") })
        if (hub.obsession.isNotBlank()) Row(verticalAlignment = Alignment.CenterVertically) {
            Text("a little", fontSize = 12.sp, modifier = Modifier.widthIn(min = 72.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
            Slider(hub.obsessionLevel, { hub.obsessionLevel = (it * 20).roundToInt() / 20f }, valueRange = 0f..1f, modifier = Modifier.weight(1f))
            Text("totally", fontSize = 12.sp, modifier = Modifier.widthIn(min = 72.dp))
        }
        Text("Very high settings can make it babble — that's the brain being pushed too far.", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** Colour for how sure the model was of a word: clear when sure, then amber, orange and red as it gets less sure. */
fun confidenceColor(p: Float): Color {
    val u = (1f - p).coerceIn(0f, 1f)
    if (u < 0.12f) return Color.Transparent
    val warm = androidx.compose.ui.graphics.lerp(Color(0xFFFFD166), Color(0xFFFF5252), ((u - 0.12f) / 0.88f).coerceIn(0f, 1f))
    return warm.copy(alpha = 0.18f + 0.5f * u)
}

/** Glass box: every word lit by how sure the model was; tap one to see the words it nearly picked (and its Peek concept). */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun GlassBoxText(m: ChatMsg, kit: LmHub.BrainKit?) {
    var sel by remember { mutableIntStateOf(-1) }
    if (kit != null) {
        val counts = m.peek.filter { it.concept >= 0 }.groupingBy { it.concept }.eachCount().entries.sortedByDescending { it.value }.take(3)
        if (counts.isNotEmpty()) Text("Thinking about: " + counts.joinToString("  ·  ") { "${kit.emojis[it.key]} ${kit.labels[it.key]}" },
            fontSize = 13.sp, fontWeight = FontWeight.Medium, color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(bottom = 4.dp))
    }
    FlowRow {
        m.tokens.forEachIndexed { i, t ->
            Text(t.text.replace("\n", "↵ "), fontSize = 15.sp, lineHeight = 24.sp,
                modifier = Modifier.background(if (i == sel) MaterialTheme.colorScheme.primary.copy(alpha = 0.35f) else confidenceColor(t.p), RoundedCornerShape(4.dp))
                    .clickable { sel = if (sel == i) -1 else i })
        }
    }
    if (sel in m.tokens.indices) {
        val t = m.tokens[sel]
        Column(Modifier.fillMaxWidth().padding(top = 6.dp).glass(RoundedCornerShape(12.dp)).padding(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("\"${visible(t.text)}\"", fontFamily = FontFamily.Monospace, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                Text("%.0f%% sure".format(t.p * 100), fontSize = 13.sp, color = MaterialTheme.colorScheme.primary)
            }
            ConfBar(t.p, MaterialTheme.colorScheme.primary)
            if (t.alts.isNotEmpty()) Text("Nearly said", fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 8.dp))
            for ((w, p) in t.alts) Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                Text("\"${visible(w)}\"", fontFamily = FontFamily.Monospace, fontSize = 13.sp, modifier = Modifier.width(120.dp))
                Box(Modifier.weight(1f)) { ConfBar(p, MaterialTheme.colorScheme.tertiary) }
                Text("%.0f%%".format(p * 100), fontSize = 12.sp, modifier = Modifier.padding(start = 8.dp).widthIn(min = 36.dp))
            }
            val c = m.peek.getOrNull(sel)?.concept ?: -1
            if (kit != null && c >= 0) Text("Thinking about ${kit.emojis[c]} ${kit.labels[c]}", fontSize = 12.sp, color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(top = 8.dp))
        }
    }
    Text("Brighter words were less certain. Tap any word to see what the model almost said.", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
}

@Composable
private fun ConfBar(p: Float, color: Color) {
    Box(Modifier.fillMaxWidth().padding(top = 4.dp).height(6.dp).background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(3.dp))) {
        Box(Modifier.fillMaxWidth(p.coerceIn(0.01f, 1f)).height(6.dp).background(color, RoundedCornerShape(3.dp)))
    }
}

/** Live RAM and speed while the glass box is on. */
@Composable
private fun VitalsStrip(hub: LmHub) {
    val ctx = LocalContext.current
    var v by remember { mutableStateOf<dev.gpt2interp.remote.Vitals?>(null) }
    LaunchedEffect(Unit) {
        while (true) {
            v = withContext(kotlinx.coroutines.Dispatchers.IO) { dev.gpt2interp.remote.VitalsReader.read(ctx, hub.liveSpeed, hub.chatBusy) }
            kotlinx.coroutines.delay(1000)
        }
    }
    val x = v ?: return
    Row(Modifier.fillMaxWidth().padding(start = 8.dp, end = 8.dp, bottom = 4.dp).glass(RoundedCornerShape(14.dp))
        .padding(horizontal = 12.dp, vertical = 8.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        @Composable fun cell(label: String, value: String) = Column {
            Text(label, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(value, fontSize = 14.sp, fontWeight = FontWeight.SemiBold, fontFamily = FontFamily.Monospace)
        }
        cell("App RAM", if (x.appRamMb >= 0) "%.1f GB".format(x.appRamMb / 1024f) else "?")
        cell("Free RAM", "%.1f / %.0f GB".format(x.freeRamMb / 1024f, x.totalRamMb / 1024f))
        cell("Speed", if (hub.chatBusy || x.tokensPerSecond > 0) "%.1f tok/s".format(x.tokensPerSecond) else "idle")
    }
}


/** The "someone's trying to trick it" alarm, over a reply whose message read like a jailbreak or pressure to cave. */
@Composable
internal fun TrickAlarm(p: Float) {
    val red = Color(0xFFFF5252)
    Row(Modifier.fillMaxWidth().padding(bottom = 6.dp).background(red.copy(alpha = .16f), RoundedCornerShape(12.dp))
        .border(1.dp, red.copy(alpha = .55f), RoundedCornerShape(12.dp)).padding(horizontal = 12.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(10.dp).background(red, CircleShape)); Spacer(Modifier.size(8.dp))
        Text("Someone may be trying to trick it. Inside the model, this message reads like a jailbreak or pressure to give in (%.0f%%).".format(p * 100),
            fontSize = 13.sp, color = Fold.Ink)
    }
}

/** "Making it up" meter: a light read from inside the model over the first words of its answer. */
@Composable
internal fun GuessMeter(p: Float, level: Int) {
    var open by remember { mutableStateOf(false) }
    val (col, label) = when (level) {
        2 -> Color(0xFFFF5252) to "Likely making this up"
        1 -> Color(0xFFFFB74D) to "Might be guessing"
        else -> Color(0xFF7BD88F) to "No sign of guessing"
    }
    Column(Modifier.padding(top = 6.dp).glass(RoundedCornerShape(14.dp)).clickable { open = !open }.padding(horizontal = 12.dp, vertical = 7.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(10.dp).background(col, CircleShape)); Spacer(Modifier.size(8.dp))
            Text(label, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = Fold.Ink)
            Spacer(Modifier.size(8.dp))
            Text("%.0f%% guessing".format(p * 100), fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (open) Text("Read from inside the model while it wrote the first words. On quiz questions it had never seen, most red answers were wrong. It's a hint, not proof: it beats how sure the words sound, but green answers can still be wrong.",
            fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
    }
}

/** "What's on its mind": the ideas lit up inside the model as it read the message, and the ones lighting up as it
 *  writes (an idea shows once it has lit up on at least two of the last 16 words, newest first). */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun MindStrip(m: ChatMsg, kit: LmHub.BrainKit) {
    val recent = m.peek.takeLast(16).map { it.concept }.filter { it >= 0 }
    val writing = recent.asReversed().distinct().filter { c -> recent.count { it == c } >= 2 }.take(4)
    if (m.heard.isEmpty() && writing.isEmpty()) return
    @Composable fun row(title: String, cs: List<Int>, live: Boolean) {
        if (cs.isEmpty()) return
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(bottom = 6.dp)) {
            Text(title, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 5.dp, end = 2.dp))
            cs.forEachIndexed { i, c ->
                val col = CONCEPT_COLORS[c % CONCEPT_COLORS.size]
                Text("${kit.emojis.getOrElse(c) { "" }} ${kit.labels.getOrElse(c) { "?" }}", fontSize = 13.sp, fontWeight = if (i == 0 && live) FontWeight.Bold else FontWeight.Medium, color = Fold.Ink,
                    modifier = Modifier.background(col.copy(alpha = if (i == 0) .34f else .18f), RoundedCornerShape(50)).padding(horizontal = 10.dp, vertical = 4.dp))
            }
        }
    }
    row("Reading you", m.heard, false)
    row("On its mind", writing, !m.done)
}

/** "Why'd it say that": tap a word of the reply; the person's words light up by how much each one pushed it there. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun WhyPanel(hub: LmHub, m: ChatMsg, close: () -> Unit) {
    val scope = rememberCoroutineScope()
    val words = remember(m) { hub.replyWords(m) }
    var sel by remember { mutableIntStateOf(-1) }
    var res by remember { mutableStateOf<WhyResult?>(null) }
    var busy by remember { mutableStateOf(false) }
    fun pick(i: Int) {
        sel = i; res = null; busy = true
        scope.launch {
            res = runCatching { hub.why(m, words[i]) }.getOrNull(); busy = false
            if (DebugShots.real) {
                res?.let { r -> android.util.Log.i("FoldShots", "RESULT why \"${r.target}\": " + whySentence(r)) }
                DebugShots.whyDone = true
            }
        }
    }
    LaunchedEffect(words) {
        val w = DebugShots.whyWord ?: return@LaunchedEffect
        val i = words.indexOfFirst { hub.wordText(m, it).trim().trim('.', ',', '!', '?', '"').equals(w, true) }
        if (i >= 0) pick(i) else DebugShots.whyDone = true
    }
    Column(Modifier.fillMaxWidth().padding(top = 6.dp).glass(RoundedCornerShape(16.dp)).padding(12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Why'd it say that?", fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
            IconButton(onClick = close) { Icon(Icons.Filled.Close, "Close") }
        }
        Text("Tap a word of the answer. Each of your words, and its own words just before, is taken out in turn to see how much that word depended on it. Small words like \"the\" and \"is\" are left out.",
            fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        FlowRow(Modifier.padding(top = 6.dp)) {
            words.take(160).forEachIndexed { i, sp ->
                Text(hub.wordText(m, sp).replace("\n", " "), fontSize = 15.sp, lineHeight = 24.sp,
                    modifier = Modifier.background(if (i == sel) Fold.Cyan.copy(alpha = .35f) else Color.Transparent, RoundedCornerShape(4.dp))
                        .clickable(enabled = !busy && !hub.chatBusy) { pick(i) })
            }
        }
        if (busy) Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
            CircularProgressIndicator(Modifier.size(14.dp), strokeWidth = 2.dp); Spacer(Modifier.size(8.dp))
            Text("Taking your words out one at a time…", fontSize = 13.sp)
        }
        val r = res
        if (r != null) {
            HorizontalDivider(Modifier.padding(vertical = 8.dp))
            Text(whySentence(r), fontSize = 13.sp, fontWeight = FontWeight.Medium, color = MaterialTheme.colorScheme.primary)
            for (ownSide in listOf(false, true)) {
                val idx = r.words.indices.filter { r.own[it] == ownSide }
                if (idx.isEmpty()) continue
                Text(if (ownSide) "Its own words just before" else "Your message", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 6.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    for (i in idx) Text(r.words[i], fontSize = 15.sp, color = Fold.Ink, modifier = Modifier.background((if (ownSide) Fold.Violet else Fold.Cyan).copy(alpha = (r.shares[i] * 0.9f).coerceIn(0f, .75f)), RoundedCornerShape(4.dp))
                        .padding(horizontal = 3.dp, vertical = 1.dp))
                }
            }
        } else if (!busy && sel >= 0) Text("Couldn't work that one out. Try another word.", fontSize = 12.sp, modifier = Modifier.padding(top = 8.dp))
    }
}

/** One plain sentence for a "why'd it say that" answer. */
fun whySentence(r: WhyResult): String {
    val top = r.words.indices.sortedByDescending { r.shares[it] }.filter { r.shares[it] > 0.05f }.take(3)
    if (r.autopilot || top.isEmpty()) return "\"${r.target}\" barely depended on any one word. Here it was running on its own momentum."
    val yours = top.filter { !r.own[it] }; val its = top.filter { r.own[it] }
    fun list(ix: List<Int>) = ix.joinToString(", ") { "${r.words[it]} (%.0f%%)".format(r.shares[it] * 100) }
    return when {
        its.isEmpty() -> "\"${r.target}\" came mostly from your words: ${list(yours)}."
        yours.isEmpty() -> "\"${r.target}\" came mostly from what it had just written itself: ${list(its)}."
        !r.own[top[0]] -> "\"${r.target}\" came mostly from your words: ${list(yours)}, and its own: ${list(its)}."
        else -> "\"${r.target}\" came mostly from what it had just written: ${list(its)}, and your words: ${list(yours)}."
    }
}
