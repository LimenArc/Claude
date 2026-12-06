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
    val skipWelcome get() = shot == "chat" || shot == "play" || shot == "advanced"
    /** The download screen part-way, for its screenshot. */
    val fakeTask: TaskState? get() = if (shot == "download") TaskState("Downloading Qwen3 1.7B", .42f, 853_330_000L, 2_031_739_904L) else null
    val tab: String? get() = when (shot) { "play" -> "Play"; "advanced" -> "Advanced"; "chat" -> "Chat"; else -> null }

    fun read(a: Activity) {
        if (a.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        shot = a.intent?.getStringExtra("shot")
    }

    /** A stand-in model entry (no weights) so the chat screen can be drawn without a 2 GB download. */
    fun demoEntry() = ModelEntry("demo--Qwen3-1.7B", "Qwen/Qwen3-1.7B", "Qwen3 1.7B", emptyList(), 2_031_739_904L, "BF16",
        "Qwen3ForCausalLM", floatArrayOf(1_000_000f, 1e-6f, 0f, 1f, 1f, 4f, 8192f, 16f, 128f),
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
