package dev.gpt2interp

import android.content.Intent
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

private val SUGGESTIONS = listOf("Explain how a rainbow forms", "Write a short poem about the sea", "Give me three quick dinner ideas", "What is 17 × 23?")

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
                    Text(agent?.let { "◆ ${it.name}" } ?: e?.label ?: "No model", fontWeight = FontWeight.SemiBold, fontSize = 17.sp, maxLines = 1)
                    Icon(Icons.Filled.ArrowDropDown, null)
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
                    DropdownMenuItem(text = { Text((if (hub.showBrain) "✓ " else "") + "Neural web") }, onClick = { hub.showBrain = !hub.showBrain; menu = false })
                    if (agent != null) DropdownMenuItem(text = { Text((if (hub.compareBase) "✓ " else "") + "Compare with base model") }, onClick = { hub.compareBase = !hub.compareBase; menu = false })
                    DropdownMenuItem(text = { Text("Share conversation") }, onClick = { menu = false; share(hub.transcript()) }, enabled = hub.chatMessages.isNotEmpty())
                    if (hub.devMode) {
                        HorizontalDivider()
                        DropdownMenuItem(text = { Text((if (hub.showConfidence) "✓ " else "") + "Token confidence") }, onClick = { hub.showConfidence = !hub.showConfidence; menu = false })
                        DropdownMenuItem(text = { Text("Generation settings") }, onClick = { showGen = !showGen; menu = false })
                        DropdownMenuItem(text = { Text("Raw prompt & tokens") }, onClick = { showRaw = true; menu = false })
                    }
                }
            }
        }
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
                Text(if (agent != null) "Talk to ${agent.name}" else "What can I help with?", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
                Text("${e.label} · runs on this phone, offline", color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 13.sp)
                Spacer(Modifier.height(16.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    for (s in SUGGESTIONS) Text(s, modifier = Modifier.background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(16.dp))
                        .clickable(enabled = !hub.chatBusy) { hub.sendChat(s) }.padding(horizontal = 14.dp, vertical = 10.dp), fontSize = 14.sp)
                }
            }
        }
    }

    val messages: @Composable () -> Unit = {
        if (hub.chatMessages.isEmpty()) empty()
        val lastAnswer = hub.chatMessages.indexOfLast { !it.user }
        hub.chatMessages.forEachIndexed { i, m ->
            MessageView(m, hub.showConfidence, isLast = i == lastAnswer && !hub.chatBusy,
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

    val input: @Composable () -> Unit = {
        Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            TextField(hub.chatInput, { hub.chatInput = it }, Modifier.weight(1f), placeholder = { Text("Message") }, maxLines = 5,
                shape = RoundedCornerShape(26.dp), colors = TextFieldDefaults.colors(
                    focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent, disabledIndicatorColor = Color.Transparent,
                    focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh, unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh))
            Spacer(Modifier.size(8.dp))
            if (hub.chatBusy) FilledIconButton(onClick = hub::stopChat) { Icon(Icons.Filled.Close, "Stop") }
            else FilledIconButton(onClick = { hub.sendChat() }, enabled = hub.chatInput.isNotBlank() && e != null) { Icon(Icons.Filled.Send, "Send") }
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
private fun MessageView(m: ChatMsg, confidence: Boolean, isLast: Boolean, onCopy: () -> Unit, onRegenerate: () -> Unit, onShare: () -> Unit) {
    val clip = LocalClipboardManager.current
    if (m.user) {
        Box(Modifier.fillMaxWidth().padding(vertical = 6.dp), contentAlignment = Alignment.CenterEnd) {
            SelectionContainer {
                Text(m.text, modifier = Modifier.widthIn(max = 560.dp).background(MaterialTheme.colorScheme.primaryContainer, RoundedCornerShape(20.dp, 20.dp, 6.dp, 20.dp))
                    .padding(horizontal = 14.dp, vertical = 10.dp), color = MaterialTheme.colorScheme.onPrimaryContainer)
            }
        }
        return
    }
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).animateContentSize()) {
        if (m.label.isNotEmpty()) Text(m.label, fontWeight = FontWeight.SemiBold, fontSize = 12.sp, color = MaterialTheme.colorScheme.primary)
        if (m.thinking.isNotEmpty()) {
            var open by remember { mutableStateOf(!m.done) }
            Column(Modifier.fillMaxWidth().padding(vertical = 4.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(14.dp))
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
            var sel by remember { mutableIntStateOf(-1) }
            FlowRow {
                m.tokens.forEachIndexed { i, t ->
                    val bg = when { t.p >= 0.8f -> Color.Transparent; t.p >= 0.5f -> Color(0x40FFC107); t.p >= 0.2f -> Color(0x66FF9150); else -> Color(0x88FF5252) }
                    Text(t.text.replace("\n", "↵ "), modifier = Modifier.background(bg, RoundedCornerShape(3.dp)).clickable { sel = if (sel == i) -1 else i }, fontSize = 15.sp)
                }
            }
            if (sel in m.tokens.indices) {
                val t = m.tokens[sel]
                Text("\"${visible(t.text)}\" %.0f%%  ·  instead: ".format(t.p * 100) + t.alts.joinToString("  ") { "\"${visible(it.first)}\" %.0f%%".format(it.second * 100) },
                    fontSize = 12.sp, fontFamily = FontFamily.Monospace, color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.padding(top = 4.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(8.dp)).padding(8.dp))
            }
            Text("Highlighted words were less certain. Tap one to see what the model almost said.", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        } else if (m.text.isNotEmpty()) SelectionContainer { Text(m.text, fontSize = 15.sp, lineHeight = 22.sp) }
        if (m.done && m.text.isNotEmpty()) Row(verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = { clip.setText(AnnotatedString(m.text)) }) { Text("Copy", fontSize = 12.sp) }
            TextButton(onClick = onShare) { Text("Share", fontSize = 12.sp) }
            if (isLast) TextButton(onClick = onRegenerate) { Text("Regenerate", fontSize = 12.sp) }
            Spacer(Modifier.weight(1f))
            if (m.stats.isNotEmpty()) Text(m.stats, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun HistoryPanel(hub: LmHub, close: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(16.dp)).padding(8.dp)) {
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
private fun GenSettings(hub: LmHub, close: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(16.dp)).padding(12.dp)) {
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
