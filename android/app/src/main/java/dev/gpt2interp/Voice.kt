package dev.gpt2interp

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

/**
 * Hands-free listening with the phone's own speech recogniser, inside the app (no pop-up). [listenOnce] waits for one
 * spoken sentence and returns it, or "" after silence. Uses on-device recognition when the phone has it.
 */
class Voice(private val ctx: Context) {
    var listening by mutableStateOf(false); private set
    var partial by mutableStateOf(""); private set
    /** What is being heard right now (this sentence). */
    var partialNow by mutableStateOf(""); private set
    var level by mutableFloatStateOf(0f); private set
    var error by mutableStateOf<String?>(null)
    private var rec: SpeechRecognizer? = null

    val available: Boolean get() = SpeechRecognizer.isRecognitionAvailable(ctx)
    val permitted: Boolean get() = ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    /**
     * Listens until the person stops talking, with no limit on length: after each sentence it keeps listening for a
     * moment, and if they carry on, that is added. Returns everything said, or "" after silence. Main thread only.
     */
    suspend fun listen(): String {
        val parts = ArrayList<String>()
        while (true) {
            val s = listenOnce(if (parts.isEmpty()) null else 1800L)
            if (s.isBlank()) break
            parts += s
            partial = parts.joinToString(" ")
        }
        return parts.joinToString(" ").trim()
    }

    /** One recognition. With [startWithinMs], gives up if no speech has started by then. Main thread only. */
    suspend fun listenOnce(startWithinMs: Long? = null): String = suspendCancellableCoroutine { cont ->
        val r = rec ?: SpeechRecognizer.createSpeechRecognizer(ctx).also { rec = it }
        if (startWithinMs == null) partial = ""
        level = 0f; error = null
        var began = false
        val h = android.os.Handler(android.os.Looper.getMainLooper())
        fun finish(s: String) { h.removeCallbacksAndMessages(null); listening = false; level = 0f; if (cont.isActive) cont.resume(s) }
        if (startWithinMs != null) h.postDelayed({ if (!began) { runCatching { r.cancel() }; finish("") } }, startWithinMs)
        r.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(p: Bundle?) { listening = true }
            override fun onBeginningOfSpeech() { began = true }
            override fun onRmsChanged(db: Float) { level = ((db + 2f) / 12f).coerceIn(0f, 1f) }
            override fun onBufferReceived(b: ByteArray?) {}
            override fun onEndOfSpeech() { listening = false }
            override fun onError(code: Int) {
                if (code == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) error = "Microphone permission is off."
                else if (code != SpeechRecognizer.ERROR_NO_MATCH && code != SpeechRecognizer.ERROR_SPEECH_TIMEOUT) error = "Couldn't hear that (code $code)."
                finish("")
            }
            override fun onResults(b: Bundle?) { finish(b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()) }
            override fun onPartialResults(b: Bundle?) { val t = b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty(); if (t.isNotBlank()) partialNow = t }
            override fun onEvent(t: Int, b: Bundle?) {}
        })
        val i = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            .putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            .putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 1200L)
        r.startListening(i)
        partialNow = ""
        cont.invokeOnCancellation { h.removeCallbacksAndMessages(null); runCatching { r.cancel() }; listening = false }
    }

    fun stop() { runCatching { rec?.cancel() }; listening = false }
    fun release() { runCatching { rec?.destroy() }; rec = null; listening = false }
}
