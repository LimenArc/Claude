package dev.gpt2interp

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlin.coroutines.coroutineContext

/**
 * Downloads the official GPT-2 small weights from Hugging Face once (pinned revision,
 * checked by SHA-256), then the C++ code converts them into an aligned file it can memory-map.
 */
object ModelFiles {
    const val URL_STR = "https://huggingface.co/openai-community/gpt2/resolve/" +
        "607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors"
    const val SIZE = 548_105_171L
    const val SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    const val ALIGNED_SIZE_APPROX = 498_000_000L

    fun part(dir: File) = File(dir, "model.safetensors.part")
    fun aligned(dir: File) = File(dir, "gpt2_aligned.bin")

    /** Downloads (resuming a partial file if there is one), retrying a few times on network errors. */
    suspend fun download(part: File, url: String = URL_STR, size: Long = SIZE, token: String? = null, onProgress: (Long) -> Unit) = withContext(Dispatchers.IO) {
        var attempt = 0
        while (true) {
            try {
                downloadOnce(part, url, size, token, onProgress)
                return@withContext
            } catch (e: IOException) {
                if (++attempt >= 6) throw e
                delay(3000L * attempt)
            }
        }
    }

    private suspend fun downloadOnce(part: File, url: String, size: Long, token: String?, onProgress: (Long) -> Unit) {
        var have = if (part.exists()) part.length() else 0L
        if (have == size) return
        if (have > size) { part.delete(); have = 0 }
        val conn = open(url, token, if (have > 0) "bytes=$have-" else null)
        try {
            val append = when (val code = conn.responseCode) {
                206 -> true
                200 -> false
                else -> throw IOException("server answered HTTP $code")
            }
            var done = if (append) have else 0L
            FileOutputStream(part, append).use { out ->
                conn.inputStream.use { input ->
                    val buf = ByteArray(1 shl 16)
                    var lastReport = 0L
                    while (true) {
                        coroutineContext.ensureActive()  // stops promptly when the user taps Cancel
                        val r = input.read(buf)
                        if (r < 0) break
                        out.write(buf, 0, r)
                        done += r
                        if (done - lastReport >= 1_000_000) { onProgress(done); lastReport = done }
                    }
                }
            }
            onProgress(done)
            if (done != size) throw IOException("download incomplete ($done of $size bytes)")
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Opens a URL following redirects by hand: the Range header is kept on every hop, and the Hugging Face
     * token is only ever sent to huggingface.co (never to the file servers it redirects to).
     */
    fun open(url: String, token: String?, range: String?): HttpURLConnection {
        var u = URL(url)
        repeat(8) {
            val c = (u.openConnection() as HttpURLConnection).apply {
                connectTimeout = 30_000
                readTimeout = 60_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "gpt2-interp-android")
                if (range != null) setRequestProperty("Range", range)
                if (!token.isNullOrBlank() && (u.host == "huggingface.co" || u.host.endsWith(".huggingface.co")))
                    setRequestProperty("Authorization", "Bearer $token")
            }
            val code = c.responseCode
            if (code in 300..399) {
                val loc = c.getHeaderField("Location") ?: throw IOException("redirect without a location")
                c.disconnect()
                u = URL(u, loc)
            } else {
                if (code == 401 || code == 403) { c.disconnect(); throw IOException("access denied (HTTP $code): this model is gated. Accept its terms on Hugging Face and add your token in Library.") }
                return c
            }
        }
        throw IOException("too many redirects")
    }

    /** Downloads a small text file (config, tokenizer) fully into memory. */
    fun fetchText(url: String, token: String?): String {
        val c = open(url, token, null)
        try {
            if (c.responseCode !in 200..299) throw IOException("HTTP ${c.responseCode} for $url")
            return c.inputStream.use { it.readBytes().toString(Charsets.UTF_8) }
        } finally { c.disconnect() }
    }

    suspend fun sha256(f: File, onProgress: (Float) -> Unit): String = withContext(Dispatchers.IO) {
        val md = MessageDigest.getInstance("SHA-256")
        val total = f.length().coerceAtLeast(1)
        var done = 0L
        f.inputStream().use { input ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val r = input.read(buf)
                if (r < 0) break
                md.update(buf, 0, r)
                done += r
                onProgress(done.toFloat() / total)
            }
        }
        md.digest().joinToString("") { "%02x".format(it) }
    }
}
