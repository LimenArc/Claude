package dev.gpt2interp

import android.app.Activity
import android.content.pm.ApplicationInfo
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue

/**
 * Screenshot mode for debug builds only (CI takes the design screenshots with it).
 * `adb shell am start -n <pkg>/dev.gpt2interp.MainActivity --es shot chat|play|advanced|welcome|download`
 * Release builds ignore it: [read] checks the debuggable flag first.
 */
object DebugShots {
    var shot: String? = null; private set
    val skipWelcome get() = shot != null && shot != "welcome" && shot != "download" && realRepo == null
    val firstRun get() = shot == "welcome" || shot == "download"
    /** The download screen part-way, for its screenshot. */
    /** Bytes of the model the download screenshot pretends to fetch (set from the model the screen offers). */
    var fakeTotal = 1_747_000_000L
    val fakeTask: TaskState? get() = if (shot == "download") TaskState("Downloading", .42f, (fakeTotal * .42).toLong(), fakeTotal) else null
    val tab: Int? get() = when (shot) { "chat", "live", "word", "layer", "knock", "voice" -> 0; "imagine", "imagine-real" -> 1; "play", "duel", "duel-inside" -> 2; "replay" -> 0; "advanced", "models", "remote", "agent", "agent-reports", "agent-setup", "ideas", "guess", "side", "features", "lie", "share" -> 3; else -> null }
    /** CI: download SD-Turbo inside the emulator and make one real picture. */
    val realImage get() = shot == "imagine-real"
    const val imagePrompt = "a red fox sitting in fresh snow, golden hour, detailed photo"
    val labPage: String? get() = when (shot) { "models" -> "Models"; "remote" -> "Phone remote"; "agent", "agent-reports", "agent-setup" -> "Agent mode"
        "ideas", "guess", "side", "features", "lie", "share" -> "Playground"; else -> null }
    /** Which Playground idea opens first (null = the list). */
    val ideaPage: String? get() = shot?.takeIf { it in setOf("guess", "side", "features", "lie", "share") }

    /** Real-model screenshots: CI downloads this small model inside the emulator and asks it [prompt]. */
    var realRepo: String? = null; private set
    val real get() = realRepo != null
    const val prompt = "In one sentence, why is the sky blue?"
    fun ready(name: String) = android.util.Log.i("FoldShots", "READY $name")
    /** CI: the live run asks the replay control to play the last answer. */
    var replayNow by androidx.compose.runtime.mutableStateOf(false)
    /** CI: the inner-screen run also shows the five read-outs (mind, trick, guess, why, think harder). */
    var extras = false; private set
    /** CI: open "why'd it say that" on the last answer and tap this word; [whyDone] once the answer is back. */
    var whyOpen by androidx.compose.runtime.mutableStateOf(false)
    var whyWord: String? = null
    var whyDone by androidx.compose.runtime.mutableStateOf(false)

    fun read(a: Activity) {
        if (a.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        shot = a.intent?.getStringExtra("shot")
        realRepo = a.intent?.getStringExtra("real")
        extras = a.intent?.getBooleanExtra("extras", false) == true
    }

    /** A stand-in model entry (no weights) so the chat screen can be drawn without a 2 GB download. */
    fun demoEntry() = ModelEntry("demo--Qwen3-1.7B", "Qwen/Qwen3-1.7B", "Qwen3 1.7B", emptyList(), 2_031_739_904L, "BF16",
        "Qwen3ForCausalLM", floatArrayOf(1_000_000f, 1e-6f, 0f, 1f, 1f, 4f, 40960f, 8f, 128f, 1f, 0f),
        listOf(151645, 151643), "chatml", true, "qwen-assets", 28, 2048, 6144, 16, 8, 128, 151936, 40960)

    /** Sample text for the screenshot only; marked as a sample in the report. */
    val demoChat = listOf(
        ChatMsg(true, "", "Explain what you are, in two sentences."),
        ChatMsg(false, "", "I'm Qwen3, a 1.7-billion-parameter language model running entirely on this Fold, with no internet needed. " +
            "Every word I write is chosen by the numbers inside me, and this app lets you watch and change them.",
            stats = "41 tokens · 9.8 tok/s"),
        ChatMsg(true, "", "Can you read that out loud?"),
        ChatMsg(false, "", "Yes. Read aloud is on, so I speak each sentence as soon as I finish writing it. Tap the speaker pill to mute me.",
            stats = "28 tokens · 10.1 tok/s"),
    )
}
