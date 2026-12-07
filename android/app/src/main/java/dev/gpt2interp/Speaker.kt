package dev.gpt2interp

import android.content.Context
import android.speech.tts.TextToSpeech
import java.util.Locale

/**
 * Reads the model's answer aloud with the phone's own text-to-speech, sentence by sentence while it is
 * still being written. Offline voices work in airplane mode; nothing is sent anywhere by this class.
 */
class Speaker(ctx: Context) {
    private var ready = false
    private val prefs = ctx.applicationContext.getSharedPreferences("speaker", Context.MODE_PRIVATE)
    /** The chosen voice's name, or null for the phone's default. */
    var voiceName: String? = prefs.getString("voice", null); private set
    var rate: Float = prefs.getFloat("rate", 1f); private set
    private val tts: TextToSpeech = TextToSpeech(ctx.applicationContext) { status ->
        ready = status == TextToSpeech.SUCCESS
        if (ready) runCatching { tts.language = Locale.getDefault(); applyVoice() }
    }
    private fun applyVoice() {
        runCatching { tts.setSpeechRate(rate) }
        val v = voiceName?.let { n -> runCatching { tts.voices }.getOrNull()?.firstOrNull { it.name == n } } ?: return
        runCatching { tts.voice = v }
    }

    /** Voices for the phone's language that are installed, best first. Empty until the speech engine is ready. */
    fun voices(): List<android.speech.tts.Voice> {
        if (!ready) return emptyList()
        val lang = Locale.getDefault().language
        return runCatching { tts.voices }.getOrNull().orEmpty()
            .filter { it.locale.language == lang && !it.features.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED) }
            .sortedWith(compareBy({ it.isNetworkConnectionRequired }, { -it.quality }, { it.name }))
    }
    fun setVoice(name: String?) { voiceName = name; prefs.edit().putString("voice", name).apply(); if (ready) { if (name == null) runCatching { tts.language = Locale.getDefault() }; applyVoice() } }
    fun setRate(r: Float) { rate = r.coerceIn(.5f, 2f); prefs.edit().putFloat("rate", rate).apply(); if (ready) runCatching { tts.setSpeechRate(rate) } }
    /** Says one short thing now (stops anything being read). */
    fun say(text: String) { if (ready) tts.speak(clean(text), TextToSpeech.QUEUE_FLUSH, null, "fold-${n++}") }
    private var said = 0
    private var n = 0

    /** Call when a new answer starts. */
    fun begin() { said = 0; stop() }

    /** The answer so far; speaks every finished sentence, and the rest when [done]. */
    fun feed(text: String, done: Boolean) {
        if (!ready || said >= text.length && !done) return
        val rest = text.substring(minOf(said, text.length))
        var cut = -1
        if (done) cut = rest.length
        else SENTENCE_END.findAll(rest).forEach { cut = it.range.last + 1 }
        if (cut <= 0) return
        val piece = clean(rest.substring(0, cut))
        said += cut
        if (piece.isNotBlank()) tts.speak(piece, TextToSpeech.QUEUE_ADD, null, "fold-${n++}")
    }

    fun stop() { if (ready) tts.stop() }
    val speaking: Boolean get() = ready && tts.isSpeaking
    fun shutdown() { runCatching { tts.shutdown() } }

    companion object {
        private val SENTENCE_END = Regex("""[.!?…]+["')\]]*\s+|\n+|[:;]\s+(?=\S)""")
        /** Drops markdown and symbols that sound silly read out. */
        fun clean(s: String): String = s
            .replace(Regex("""```[\s\S]*?```"""), " (code) ")
            .replace(Regex("""[*_`#>|~]+"""), "")
            .replace(Regex("""\[(.*?)]\((.*?)\)"""), "$1")
            .replace(Regex("""^\s*[-•]\s+""", RegexOption.MULTILINE), "")
            .replace(Regex("""\s+"""), " ")
            .trim()
    }
}
