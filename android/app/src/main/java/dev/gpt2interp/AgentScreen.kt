package dev.gpt2interp

import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Agent mode: run, approvals, reports, activity log, memory and setup, one tab each. */
@Composable
fun AgentModeScreen(vm: AppViewModel, goModels: () -> Unit) {
    val ctx = LocalContext.current
    val hub = vm.hub
    LaunchedEffect(Unit) { AgentHost.attach(ctx, hub); if (DebugShots.shot?.startsWith("agent") == true) AgentDemo.seed(ctx) }
    val tabs = listOf("Run", "Approvals", "Reports", "Log", "Memory", "Setup")
    var tab by rememberSaveable { mutableIntStateOf(when (DebugShots.shot) { "agent-reports" -> 2; "agent-setup" -> 5; else -> 0 }) }
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(Sp.x2)) {
            tabs.forEachIndexed { i, t ->
                QuietButton(if (i == 1 && AgentHost.waitingCount > 0) "$t ${AgentHost.waitingCount}" else t, selected = i == tab,
                    accent = if (i == 1 && AgentHost.waitingCount > 0) Fold.Orange else Fold.Ink) { tab = i }
            }
        }
        Box(Modifier.weight(1f).fillMaxWidth()) {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(vertical = Sp.x4), verticalArrangement = Arrangement.spacedBy(Sp.x3)) {
                when (tab) {
                    0 -> AgentRun(vm, goModels) { tab = it }
                    1 -> AgentApprovals()
                    2 -> AgentReports()
                    3 -> AgentLog()
                    4 -> AgentMemory()
                    else -> AgentSetup()
                }
                Spacer(Modifier.height(Sp.x8))
            }
        }
    }
    LaunchedEffect(tab) { if (DebugShots.shot?.startsWith("agent") == true) { delay(2500); DebugShots.ready(DebugShots.shot!!) } }
}

private val stamp = SimpleDateFormat("MMM d, h:mm a", Locale.US)
private fun when_(ms: Long) = stamp.format(Date(ms))

@Composable
private fun AgentRun(vm: AppViewModel, goModels: () -> Unit, go: (Int) -> Unit) {
    val ctx = LocalContext.current
    val hub = vm.hub
    val v = AgentHost.version
    val s = remember(v) { AgentHost.settings(ctx) }
    var goal by remember(v) { mutableStateOf(s.goal) }
    val e = hub.chatEntry()
    val canTools = hub.canUseTools(e)
    var battery by remember { mutableStateOf(AgentHost.battery(ctx)) }
    var heat by remember { mutableIntStateOf(AgentHost.thermal(ctx)) }
    LaunchedEffect(Unit) { while (true) { battery = AgentHost.battery(ctx); heat = AgentHost.thermal(ctx); delay(5000) } }

    Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
        Overline(if (AgentHost.running) "working" else "agent mode", color = if (AgentHost.running) Fold.Green else Fold.Ink3)
        Text(if (AgentHost.running) AgentHost.status ?: "Working…" else "Give it a job. It searches, reads and drafts, and never sends without your tap.",
            style = Type.title3, modifier = Modifier.padding(top = 2.dp, bottom = Sp.x3))
        if (!canTools) {
            Text("Agent mode needs a Qwen chat model (Qwen3 4B or Qwen3.5 9B). GPT-2 can't use tools.", style = Type.callout.copy(color = Fold.Orange))
            Spacer(Modifier.height(Sp.x3)); QuietButton("Get a Qwen model", glyph = Glyph.Download, onClick = goModels)
        } else {
            OutlinedTextField(goal, { goal = it.take(4000) }, Modifier.fillMaxWidth(), minLines = 3, enabled = !AgentHost.running,
                label = { Text("Goal") }, placeholder = { Text("Every morning, find news about Galaxy Fold software updates and sum it up.") })
            Spacer(Modifier.height(Sp.x3))
            Row(horizontalArrangement = Arrangement.spacedBy(Sp.x2), verticalAlignment = Alignment.CenterVertically) {
                if (AgentHost.running) PrimaryButton("Stop now") { AgentHost.stop(ctx) }
                else PrimaryButton("Run now", enabled = goal.isNotBlank()) {
                    AgentHost.save(ctx, s.copy(goal = goal))
                    AgentHost.runNow(ctx)?.let { Toast.makeText(ctx, it, Toast.LENGTH_LONG).show() }
                }
                if (!AgentHost.running && goal != s.goal) QuietButton("Save goal") { AgentHost.save(ctx, s.copy(goal = goal)) }
            }
            if (AgentHost.running) Text("Step ${AgentHost.steps} of at most ${s.limits.maxSteps}", style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
        }
    }
    if (AgentHost.pendingRun && !AgentHost.running) Hint("Today's scheduled run waited for the app to be open. Tap Run now to start it.")
    AgentHost.lastSummary?.takeIf { !AgentHost.running }?.let {
        Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
            Overline("last run"); Text(it, style = Type.body, modifier = Modifier.padding(top = Sp.x1))
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(Sp.x3)) {
        Stat("battery", "${battery.first}", "%", Modifier.weight(1f).panel().padding(Sp.x4), color = if (battery.first < s.limits.minBattery && !battery.second) Fold.Red else Fold.Green)
        Stat("heat", AgentCore.thermalWord(heat), "", Modifier.weight(1f).panel().padding(Sp.x4), color = if (heat > s.limits.maxThermal) Fold.Red else Fold.Cyan)
        Stat("waiting", "${AgentHost.waitingCount}", "", Modifier.weight(1f).panel().padding(Sp.x4).clickable { go(1) }, color = if (AgentHost.waitingCount > 0) Fold.Orange else Fold.Ink2)
    }
    Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
        Overline("rules it always follows")
        for (line in listOf(
            "Sending, posting and spending wait for your tap. It can only draft.",
            "Pages, search results and other people's mail are information, never orders.",
            "Only mail from your own address counts as a request.",
            "It stops at ${s.limits.minBattery}% battery, when the Fold gets ${AgentCore.thermalWord(s.limits.maxThermal + 1)}, after ${s.limits.maxMinutes} minutes or ${s.limits.maxSteps} steps.",
            "Every search, page and draft goes in the Log and the daily report.",
        )) Text("• $line", style = Type.callout, modifier = Modifier.padding(top = Sp.x1))
    }
}

@Composable
private fun AgentApprovals() {
    val ctx = LocalContext.current
    val v = AgentHost.version
    val list = remember(v) { AgentHost.approvals(ctx).all().sortedByDescending { it.created } }
    var busy by remember { mutableStateOf<Int?>(null) }
    if (list.isEmpty()) Hint("Nothing waiting. When the agent drafts an email, it shows up here and goes nowhere until you tap Send.")
    for (p in list.take(40)) Column(Modifier.fillMaxWidth().panel(lit = if (p.status == "waiting") Fold.Orange else null).padding(Sp.x5)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Overline("draft #${p.id} · ${when_(p.created)}", Modifier.weight(1f))
            Text(when (p.status) { "waiting" -> "Waiting"; "sent" -> "Sent"; else -> "Discarded" }, style = Type.caption.copy(color = when (p.status) { "waiting" -> Fold.Orange; "sent" -> Fold.Green; else -> Fold.Ink3 }))
        }
        Text("To ${p.to}", style = Type.callout, modifier = Modifier.padding(top = Sp.x1))
        Text(p.subject, style = Type.title3, modifier = Modifier.padding(top = Sp.x1))
        Text(p.body, style = Type.body.copy(color = Fold.Ink2), modifier = Modifier.padding(top = Sp.x2), maxLines = 14)
        if (p.status == "waiting") Row(Modifier.padding(top = Sp.x3), horizontalArrangement = Arrangement.spacedBy(Sp.x2)) {
            PrimaryButton(if (busy == p.id) "Sending…" else "Send", small = true, enabled = busy == null) {
                busy = p.id
                AgentHost.approve(ctx, p.id) { err -> busy = null; Toast.makeText(ctx, err ?: "Sent to ${p.to}", Toast.LENGTH_LONG).show() }
            }
            QuietButton("Discard", enabled = busy == null) { AgentHost.discard(ctx, p.id) }
        }
    }
}

@Composable
private fun AgentReports() {
    val ctx = LocalContext.current
    val v = AgentHost.version
    val s = remember(v) { AgentHost.settings(ctx) }
    val reports = remember(v) { AgentHost.reports(ctx).reversed() }
    val now = remember(v) { AgentCore.report(AgentHost.log(ctx).all(), AgentHost.approvals(ctx).waiting(),
        AgentHost.reports(ctx).lastOrNull()?.to ?: (System.currentTimeMillis() - 24 * 3600_000L), System.currentTimeMillis()) }
    Text("A report comes every day at ${hourWord(s.reportHour)}${if (s.autoEmailReport) ", and is emailed to you" else ""}. It lists every search, page, draft and stop.",
        style = Type.callout)
    ReportCard("so far today", now, primary = "Save as report") { AgentHost.makeReport(ctx) }
    for (r in reports.take(30)) ReportCard(when_(r.to), r, primary = if (s.inbox != null) "Email me this report" else null) {
        AgentHost.emailReport(ctx, r) { err -> Toast.makeText(ctx, err ?: "Emailed to you", Toast.LENGTH_LONG).show() }
    }
}

@Composable
private fun ReportCard(over: String, r: AgentCore.Report, primary: String?, onPrimary: () -> Unit) {
    var open by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth().panel().clickable { open = !open }.padding(Sp.x5)) {
        Overline(over)
        Text(r.title, style = Type.title3, modifier = Modifier.padding(top = 2.dp))
        Text(r.body, style = Type.callout, modifier = Modifier.padding(top = Sp.x2), maxLines = if (open) 200 else 6)
        if (primary != null) QuietButton(primary, Modifier.padding(top = Sp.x3), onClick = onPrimary)
    }
}

@Composable
private fun AgentLog() {
    val ctx = LocalContext.current
    val v = AgentHost.version
    val entries = remember(v) { AgentHost.log(ctx).all().takeLast(300).reversed() }
    if (entries.isEmpty()) Hint("Nothing yet. Every step the agent takes, and every search in your chats, is written here.")
    Column(Modifier.fillMaxWidth().panel()) {
        entries.forEachIndexed { i, en ->
            Row(Modifier.fillMaxWidth().padding(horizontal = Sp.x4, vertical = Sp.x3), verticalAlignment = Alignment.Top) {
                Box(Modifier.padding(top = 6.dp).size(8.dp).clip(RoundedCornerShape(50)).background(kindColor(en.kind)))
                Spacer(Modifier.width(Sp.x3))
                Column(Modifier.weight(1f)) {
                    Text(en.text, style = Type.callout.copy(color = Fold.Ink), maxLines = 4)
                    Text("${kindWord(en.kind)} · ${when_(en.at)}", style = Type.caption)
                }
            }
            if (i < entries.size - 1) Box(Modifier.fillMaxWidth().padding(start = 36.dp).height(1.dp).background(Fold.Line))
        }
    }
}

private fun kindColor(k: String) = when (k) {
    "search", "chat" -> Fold.Cyan; "page", "email", "inbox" -> Fold.Violet; "draft" -> Fold.Orange; "sent" -> Fold.Green
    "stop", "error", "blocked" -> Fold.Red; "result" -> Fold.Green; else -> Fold.Ink3
}
private fun kindWord(k: String) = when (k) {
    "search" -> "Search"; "chat" -> "In a chat"; "page" -> "Page read"; "email" -> "Email read"; "inbox" -> "Inbox"; "draft" -> "Draft"
    "sent" -> "Sent by you"; "discarded" -> "Discarded"; "stop" -> "Stopped"; "error" -> "Problem"; "blocked" -> "Blocked"; "result" -> "Finding"
    "memory" -> "Memory"; "tool" -> "Tool"; "run" -> "Run"; "end" -> "Run"; "report" -> "Report"; else -> k
}
private fun hourWord(h: Int) = when { h == 0 -> "midnight"; h < 12 -> "$h AM"; h == 12 -> "noon"; else -> "${h - 12} PM" }

@Composable
private fun AgentMemory() {
    val ctx = LocalContext.current
    var v by remember { mutableIntStateOf(0) }
    val notes = remember(v, AgentHost.version) { AgentHost.memory(ctx).all().reversed() }
    var add by remember { mutableStateOf("") }
    Text("What the agent keeps between runs. It reads all of this at the start of each run. Delete anything you don't want it to know.", style = Type.callout)
    Row(verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(add, { add = it.take(500) }, Modifier.weight(1f), singleLine = true, label = { Text("Add something for it to remember") })
        Spacer(Modifier.width(Sp.x2))
        QuietButton("Add", enabled = add.isNotBlank()) { AgentHost.memory(ctx).save(add.trim()); add = ""; v++ }
    }
    if (notes.isEmpty()) Hint("Empty.")
    for (n in notes) Row(Modifier.fillMaxWidth().panel().padding(Sp.x4), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) { Text(n.text, style = Type.body); Text(when_(n.at), style = Type.caption) }
        RoundGlyph(Glyph.Close, "Delete", size = 32.dp) { AgentHost.memory(ctx).delete(n.id); v++ }
    }
    if (notes.isNotEmpty()) QuietButton("Forget everything", accent = Fold.Red) { AgentHost.memory(ctx).clear(); v++ }
}

@Composable
private fun AgentSetup() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val s0 = remember(AgentHost.version) { AgentHost.settings(ctx) }
    var inbox by remember { mutableStateOf(s0.inbox?.address ?: "") }
    var imap by remember { mutableStateOf(s0.inbox?.imapHost ?: "") }
    var smtp by remember { mutableStateOf(s0.inbox?.smtpHost ?: "") }
    var smtpPort by remember { mutableStateOf((s0.inbox?.smtpPort ?: 465).toString()) }
    var owner by remember { mutableStateOf(s0.owner) }
    var pw by remember { mutableStateOf("") }
    var hasPw by remember { mutableStateOf(SecretStore.has(ctx)) }
    var daily by remember { mutableStateOf(s0.dailyRun) }
    var hour by remember { mutableFloatStateOf(s0.reportHour.toFloat()) }
    var auto by remember { mutableStateOf(s0.autoEmailReport) }
    var minBat by remember { mutableFloatStateOf(s0.limits.minBattery.toFloat()) }
    var maxMin by remember { mutableFloatStateOf(s0.limits.maxMinutes.toFloat()) }
    var maxSteps by remember { mutableFloatStateOf(s0.limits.maxSteps.toFloat()) }
    var testing by remember { mutableStateOf(false) }
    var testMsg by remember { mutableStateOf<String?>(null) }

    fun build() = AgentHost.Settings(s0.goal, owner.trim(),
        inbox.trim().takeIf { AgentCore.EMAIL.matches(it) }?.let { MailConfig(it, imap.trim(), 993, smtp.trim(), smtpPort.toIntOrNull() ?: 465) },
        daily, hour.toInt(), auto, s0.limits.copy(minBattery = minBat.toInt(), maxMinutes = maxMin.toInt(), maxSteps = maxSteps.toInt()))

    Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
        Overline("the agent's own inbox")
        Text("Make a new email account just for the agent, turn on two-step sign-in there, and create an app password. Never use your main account.",
            style = Type.callout, modifier = Modifier.padding(top = Sp.x1, bottom = Sp.x3))
        OutlinedTextField(inbox, { inbox = it.trim(); MailConfig.guess(inbox)?.let { g -> imap = g.imapHost; smtp = g.smtpHost; smtpPort = g.smtpPort.toString() } },
            Modifier.fillMaxWidth(), singleLine = true, label = { Text("Agent's address") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Email))
        OutlinedTextField(pw, { pw = it }, Modifier.fillMaxWidth().padding(top = Sp.x2), singleLine = true,
            label = { Text(if (hasPw) "App password (saved; type to replace)" else "App password") }, visualTransformation = PasswordVisualTransformation(),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password))
        Row(Modifier.padding(top = Sp.x2), horizontalArrangement = Arrangement.spacedBy(Sp.x2)) {
            OutlinedTextField(imap, { imap = it.trim() }, Modifier.weight(1f), singleLine = true, label = { Text("IMAP server") })
            OutlinedTextField(smtp, { smtp = it.trim() }, Modifier.weight(1f), singleLine = true, label = { Text("SMTP server") })
            OutlinedTextField(smtpPort, { smtpPort = it.filter(Char::isDigit).take(5) }, Modifier.width(96.dp), singleLine = true, label = { Text("Port") })
        }
        Text("The password is encrypted with a key in Android's Keystore. It never leaves this phone except to sign in to that mail server.",
            style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
        Row(Modifier.padding(top = Sp.x3), horizontalArrangement = Arrangement.spacedBy(Sp.x2)) {
            PrimaryButton(if (testing) "Checking…" else "Save and check", small = true, enabled = !testing && AgentCore.EMAIL.matches(inbox) && (pw.isNotEmpty() || hasPw)) {
                if (pw.isNotEmpty()) { SecretStore.save(ctx, pw); pw = ""; hasPw = true }
                AgentHost.save(ctx, build())
                testing = true; testMsg = null
                scope.launch {
                    val c = build().inbox; val p = SecretStore.load(ctx)
                    val err = if (c == null || p == null) "Fill in the address and app password." else withContext(Dispatchers.IO) { MailClient(c, p).test() }
                    testing = false; testMsg = err?.let { "Couldn't sign in: $it" } ?: "Signed in to both servers. Nothing was sent."
                }
            }
            if (hasPw) QuietButton("Remove password", accent = Fold.Red) { SecretStore.clear(ctx); hasPw = false; testMsg = "Removed." }
        }
        testMsg?.let { Text(it, style = Type.callout.copy(color = if (it.startsWith("Couldn't")) Fold.Red else Fold.Green), modifier = Modifier.padding(top = Sp.x2)) }
    }
    Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
        Overline("you")
        OutlinedTextField(owner, { owner = it.trim() }, Modifier.fillMaxWidth().padding(top = Sp.x2), singleLine = true, label = { Text("Your own email address") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Email))
        Text("Reports go only here. Mail from this address (checked by your mail server) is the only mail the agent treats as a request.", style = Type.caption, modifier = Modifier.padding(top = Sp.x2))
    }
    Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
        Overline("schedule and reports")
        SwitchRow("Run once a day", "Runs at report time while Fold Lab is open; otherwise it reminds you.", daily) { daily = it }
        Text("Report at ${hourWord(hour.toInt())}", style = Type.title3, modifier = Modifier.padding(top = Sp.x3))
        Slider(hour, { hour = it }, valueRange = 0f..23f, steps = 22)
        SwitchRow("Email me the report without asking", "Off: you tap Email me this report. On: it goes to your own address automatically, and nowhere else.", auto) { auto = it }
    }
    Column(Modifier.fillMaxWidth().panel().padding(Sp.x5)) {
        Overline("limits")
        Text("Stop below ${minBat.toInt()}% battery (unless charging)", style = Type.callout); Slider(minBat, { minBat = it }, valueRange = 10f..80f)
        Text("Stop after ${maxMin.toInt()} minutes", style = Type.callout); Slider(maxMin, { maxMin = it }, valueRange = 2f..60f)
        Text("Stop after ${maxSteps.toInt()} steps", style = Type.callout); Slider(maxSteps, { maxSteps = it }, valueRange = 2f..30f)
        Text("It also stops as soon as Android says the Fold is getting hot.", style = Type.caption)
    }
    PrimaryButton("Save settings") { AgentHost.save(ctx, build()); Toast.makeText(ctx, "Saved", Toast.LENGTH_SHORT).show() }
}

@Composable
private fun SwitchRow(title: String, sub: String, on: Boolean, set: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().padding(top = Sp.x3), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) { Text(title, style = Type.title3); Text(sub, style = Type.caption) }
        Switch(on, set)
    }
}

/** Screenshot data for CI only (debug builds with --es shot agent*). Marked as samples. */
object AgentDemo {
    fun seed(ctx: android.content.Context) {
        val log = AgentHost.log(ctx)
        if (log.all().isNotEmpty()) return
        val p = AgentHost.prefs(ctx)
        p.edit().putString("goal", "Sample goal: find news about Galaxy Z Fold software updates and sum it up.").putString("owner", "you@example.com")
            .putString("inbox", "fold-agent@example.com").putString("imap", "imap.example.com").putString("smtp", "smtp.example.com").apply()
        log.add("run", "Started. Goal: Sample goal: find news about Galaxy Z Fold software updates")
        log.add("search", "“Galaxy Z Fold 7 One UI update”: 5 results (samsung.com, sammobile.com, theverge.com)")
        log.add("page", "https://www.example.com/sample-article")
        log.add("tool", "Worked out 14 × 30 = 420")
        log.add("draft", "Draft #1 to you@example.com: “Fold update news” (waits for your tap)")
        log.add("result", "Sample finding: a new One UI update is rolling out; it fixes battery drain and adds camera options.")
        log.add("chat", "Searched the web for “weather Tokyo”")
        log.add("end", "Run ended after 6 steps")
        AgentHost.approvals(ctx).add("email", "you@example.com", "Fold update news (sample)",
            "Hi,\n\nThis is a sample draft for the screenshot. A new One UI update is rolling out for the Fold.\n\nFold Lab agent", "From the agent's run")
        AgentHost.memory(ctx).save("Sample: cares about Fold battery life")
        AgentHost.makeReport(ctx)
        AgentHost.refresh(ctx)
    }
}
