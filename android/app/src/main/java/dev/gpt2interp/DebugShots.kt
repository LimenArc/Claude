package dev.gpt2interp

import android.app.Activity
import android.content.pm.ApplicationInfo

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
    val tab: Int? get() = when (shot) { "chat", "live", "word", "layer", "knock", "voice" -> 0; "imagine", "imagine-real" -> 1; "play" -> 2; "advanced", "models" -> 3; else -> null }
    /** CI: download SD-Turbo inside the emulator and make one real picture. */
    val realImage get() = shot == "imagine-real"
    const val imagePrompt = "a red fox sitting in fresh snow, golden hour, detailed photo"
    val labPage: String? get() = if (shot == "models") "Models" else null

    /** Real-model screenshots: CI downloads this small model inside the emulator and asks it [prompt]. */
    var realRepo: String? = null; private set
    val real get() = realRepo != null
    const val prompt = "In one sentence, why is the sky blue?"
    fun ready(name: String) = android.util.Log.i("FoldShots", "READY $name")

    fun read(a: Activity) {
        if (a.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        shot = a.intent?.getStringExtra("shot")
        realRepo = a.intent?.getStringExtra("real")
    }

    /** A stand-in model entry (no weights) so the chat screen can be drawn without a 2 GB download. */
    fun demoEntry() = ModelEntry("demo--Qwen3.5-2B", "Qwen/Qwen3.5-2B", "Qwen3.5 2B", emptyList(), 2_274_069_824L, "BF16",
        "Qwen3_5ForConditionalGeneration", floatArrayOf(10_000_000f, 1e-6f, 0f, 1f, 1f, 4f, 262144f, 8f, 256f, .25f, 128f),
        listOf(248046, 248044), "chatml", true, "qwen-assets", 24, 2048, 6144, 8, 2, 256, 248320, 262144, attnLayers = 6)

    /** Sample text for the screenshot only; marked as a sample in the report. */
    val demoChat = listOf(
        ChatMsg(true, "", "Explain what you are, in two sentences."),
        ChatMsg(false, "", "I'm Qwen3.5, a 2-billion-parameter language model running entirely on this Fold, with no internet needed. " +
            "Every word I write is chosen by the numbers inside me, and this app lets you watch and change them.",
            stats = "41 tokens · 9.8 tok/s"),
        ChatMsg(true, "", "Can you read that out loud?"),
        ChatMsg(false, "", "Yes. Read aloud is on, so I speak each sentence as soon as I finish writing it. Tap the speaker pill to mute me.",
            stats = "28 tokens · 10.1 tok/s"),
    )
}
