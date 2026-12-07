package dev.gpt2interp

import android.app.Application
import android.graphics.Bitmap
import android.os.Environment
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.Executors

/** Kotlin side of libimagine.so (stable-diffusion.cpp). Loaded on first use, so the chat never depends on it. */
object ImageNative {
    val ok: Boolean by lazy { runCatching { System.loadLibrary("imagine"); true }.getOrDefault(false) }
    fun interface Listener { fun step(step: Int, steps: Int, preview: IntArray?, w: Int, h: Int) }
    external fun load(model: String, taesd: String, threads: Int, taeFinal: Boolean): String
    external fun free()
    external fun cancel()
    external fun lastError(): String
    external fun generate(prompt: String, negative: String, w: Int, h: Int, steps: Int, cfg: Float, seed: Long, listener: Listener?): IntArray?
}

/** One finished picture, with where it was made (this Fold or a connected iPhone). */
data class Picture(val file: File, val prompt: String, val device: String, val seconds: Float, val steps: Int, val time: Long)

/**
 * Makes pictures on the phone with SD-Turbo (Stability AI, 2 GB, 8-bit). Everything runs on the phone's CPU; nothing is
 * sent anywhere. The model sits in the same shared folder as the chat models, so it survives a reinstall.
 */
class ImageHub(private val app: Application, private val scope: CoroutineScope, private val modelsDir: () -> File) {
    companion object {
        const val REPO = "Green-Sky/SD-Turbo-GGUF"
        const val FILE = "sd_turbo-f16-q8_0.gguf"
        const val SHA = "d50be7655f0a554cf8041c145d88b210bd5f3c545423119dee62ae08cae51580"
        const val TAESD_REPO = "madebyollin/taesd"
        const val TAESD_FILE = "diffusion_pytorch_model.safetensors"
        const val TAESD_SHA = "db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549"
        const val SIZE_APPROX = 2_030_000_000L
        const val DIR = "_pictures-sd-turbo"
        val dispatcher = Executors.newSingleThreadExecutor { r -> Thread(r, "imagine").apply { priority = Thread.NORM_PRIORITY } }.asCoroutineDispatcher()
    }

    private val prefs = app.getSharedPreferences("imagine", android.content.Context.MODE_PRIVATE)
    private val lock = Mutex()
    private var loadedKey = ""

    var steps by mutableStateOf(prefs.getInt("steps", 2)); private set
    fun setStepsPref(n: Int) { steps = n.coerceIn(1, 4); prefs.edit().putInt("steps", steps).apply() }
    var prompt by mutableStateOf("")

    /** What the picture engine is doing, for the screen. */
    var phase by mutableStateOf("idle"); private set           // idle, download, check, load, make
    var progress by mutableStateOf(0f); private set
    var step by mutableStateOf(0); private set
    var stepsTotal by mutableStateOf(0); private set
    var preview by mutableStateOf<Bitmap?>(null); private set
    var current by mutableStateOf<Picture?>(null); private set
    var currentDevice by mutableStateOf("This Fold"); private set
    var error by mutableStateOf<String?>(null)
    val pictures = mutableStateListOf<Picture>()
    private var job: Job? = null
    val busy: Boolean get() = phase != "idle"

    private fun modelDir(): File {
        // The shared folder first (survives a reinstall), then the app's own storage.
        val cands = listOf(File(modelsDir(), DIR), File(app.filesDir, "models/$DIR"))
        return cands.firstOrNull { File(it, FILE).exists() } ?: cands.first()
    }
    fun modelFile() = File(modelDir(), FILE)
    fun taesdFile() = File(modelDir(), TAESD_FILE)
    val ready: Boolean get() = modelFile().exists() && taesdFile().exists()

    /** Pictures folder: Internal storage/FoldLab/pictures when the shared folder is allowed, else the app's own storage. */
    private fun picDir(): File {
        val shared = File(Environment.getExternalStorageDirectory(), "FoldLab/pictures")
        val ok = runCatching { shared.mkdirs(); shared.canWrite() }.getOrDefault(false)
        return (if (ok) shared else File(app.filesDir, "pictures")).apply { mkdirs() }
    }

    fun refresh() {
        val list = picDir().listFiles { f -> f.name.endsWith(".json") }?.mapNotNull { j ->
            runCatching {
                val o = JSONObject(j.readText())
                val png = File(j.parentFile, j.name.removeSuffix(".json") + ".png")
                if (!png.exists()) null else Picture(png, o.getString("prompt"), o.optString("device", "This Fold"),
                    o.optDouble("seconds", 0.0).toFloat(), o.optInt("steps", 0), o.optLong("time", png.lastModified()))
            }.getOrNull()
        }?.sortedByDescending { it.time } ?: emptyList()
        pictures.clear(); pictures += list
    }

    fun delete(p: Picture) {
        p.file.delete(); File(p.file.parentFile, p.file.name.removeSuffix(".png") + ".json").delete()
        if (current?.file == p.file) current = null
        refresh()
    }

    fun cancel() { if (phase == "make") ImageNative.cancel(); job?.cancel() }

    /** Downloads the picture model (about 2 GB) and its tiny preview decoder, both checked by SHA-256. */
    fun download() {
        if (job?.isActive == true) return
        job = scope.launch {
            error = null
            try { ensureModel() } catch (e: CancellationException) { throw e } catch (e: Exception) { error = e.message ?: e.javaClass.simpleName }
            finally { phase = "idle" }
        }
    }

    private suspend fun ensureModel() {
        if (ready) return
        val d = File(modelsDir(), DIR).apply { mkdirs() }
        require(d.usableSpace > SIZE_APPROX + 300_000_000L) { "Not enough free storage: pictures need about 2.1 GB." }
        val files = listOf(Triple(REPO, FILE, SHA), Triple(TAESD_REPO, TAESD_FILE, TAESD_SHA))
        // Exact sizes come from Hugging Face; the content is pinned by the SHA-256 written above.
        val sizes = files.map { (repo, name, _) ->
            val info = withContext(Dispatchers.IO) { JSONObject(ModelFiles.fetchText("https://huggingface.co/api/models/$repo?blobs=true", null)) }
            val sib = info.getJSONArray("siblings")
            (0 until sib.length()).map { sib.getJSONObject(it) }.first { it.getString("rfilename") == name }.getLong("size")
        }
        val total = sizes.sum()
        var done = 0L
        for ((i, f) in files.withIndex()) {
            val (repo, name, sha) = f
            val final = File(d, name)
            if (final.length() == sizes[i]) { done += sizes[i]; continue }
            val part = File(d, "$name.part")
            phase = "download"
            ModelFiles.download(part, "https://huggingface.co/$repo/resolve/main/$name", sizes[i], null) { progress = (done + it).toFloat() / total }
            phase = "check"
            val h = ModelFiles.sha256(part) { progress = it }
            if (h != sha) { part.delete(); error("$name was damaged during download and has been removed. Please try again.") }
            part.renameTo(final)
            done += sizes[i]
        }
    }

    private suspend fun ensureLoaded() {
        val key = modelFile().absolutePath
        if (key == loadedKey) return
        check(ImageNative.ok) { "The picture engine is missing from this build." }
        phase = "load"
        val cores = Runtime.getRuntime().availableProcessors()
        val err = withContext(dispatcher) { ImageNative.load(modelFile().absolutePath, taesdFile().absolutePath, (cores - 2).coerceAtLeast(2), true) }
        check(err.isEmpty()) { err }
        loadedKey = key
    }

    /** Frees the picture model's memory (about 2.5 GB) until the next picture. */
    fun unload() {
        if (busy) return
        scope.launch { lock.withLock { withContext(dispatcher) { ImageNative.free() }; loadedKey = "" } }
    }

    /**
     * Makes one picture. [onStep] gets each sampling step and, when there is one, a small JPEG of the picture so far.
     * Used by the Imagine tab and by iPhones on the shared link.
     */
    suspend fun make(text: String, nSteps: Int, device: String, onStep: (Int, Int, Bitmap?) -> Unit = { _, _, _ -> }): Picture = lock.withLock {
        error = null
        ensureModel()
        ensureLoaded()
        phase = "make"; step = 0; stepsTotal = nSteps; preview = null; currentDevice = device; prompt = text
        val t0 = System.nanoTime()
        try {
            val seed = (System.nanoTime() and 0x7fffffff)
            val px = withContext(dispatcher) {
                ImageNative.generate(text, "", 512, 512, nSteps, 1f, seed) { s, n, p, w, h ->
                    step = s; stepsTotal = n
                    val bmp = if (p != null && w > 0) Bitmap.createBitmap(p, w, h, Bitmap.Config.ARGB_8888) else null
                    if (bmp != null) preview = bmp
                    onStep(s, n, bmp)
                }
            } ?: error(ImageNative.lastError().ifEmpty { "The picture could not be made." })
            val bmp = Bitmap.createBitmap(px, 512, 512, Bitmap.Config.ARGB_8888)
            val secs = (System.nanoTime() - t0) / 1e9f
            val name = "pic-${System.currentTimeMillis()}"
            val dir = picDir()
            val png = File(dir, "$name.png")
            withContext(Dispatchers.IO) {
                png.outputStream().use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
                File(dir, "$name.json").writeText(JSONObject().put("prompt", text).put("device", device).put("seconds", secs.toDouble())
                    .put("steps", nSteps).put("time", System.currentTimeMillis()).toString())
            }
            val pic = Picture(png, text, device, secs, nSteps, System.currentTimeMillis())
            current = pic; preview = bmp
            refresh()
            pic
        } finally { phase = "idle" }
    }

    /** Starts a picture from the Imagine tab. */
    fun start(text: String, onDone: (Picture) -> Unit = {}) {
        if (text.isBlank() || job?.isActive == true) return
        job = scope.launch {
            try { onDone(make(text.trim(), steps, "This Fold")) }
            catch (e: CancellationException) { throw e }
            catch (e: Exception) { error = e.message ?: e.javaClass.simpleName }
        }
    }

    fun jpeg(b: Bitmap, q: Int = 80): ByteArray = ByteArrayOutputStream().also { b.compress(Bitmap.CompressFormat.JPEG, q, it) }.toByteArray()

    /** Adds a picture an iPhone made (sent back over Wi-Fi) to the gallery, marked with the device that made it. */
    fun addFromHelper(png: ByteArray, text: String, device: String, secs: Float) {
        val name = "pic-${System.currentTimeMillis()}"
        val dir = picDir()
        File(dir, "$name.png").writeBytes(png)
        File(dir, "$name.json").writeText(JSONObject().put("prompt", text).put("device", device).put("seconds", secs.toDouble()).put("time", System.currentTimeMillis()).toString())
        refresh()
    }
}
