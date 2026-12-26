package dev.gpt2interp

import android.app.Application
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Environment
import android.provider.Settings
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.coroutines.coroutineContext
import kotlin.math.roundToInt

// The classic transformer families, and Qwen3.5 (hybrid) for the 9B option.
val SUPPORTED_ARCHS = setOf("LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM", "MistralForCausalLM",
    "Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM")
/** Qwen3.5: hybrid Gated DeltaNet + gated attention. Text only here (the vision tower is not loaded). */
fun isQwen35(arch: String) = arch.startsWith("Qwen3_5")

/** Speed of one reply: [tps] words a second; [modelMs] and [appMs] per word (inside the model / the app's own work);
 *  [readTps] how fast it read the message, [read] words it read and [reused] words it already had from the kept system prompt. */
data class SpeedNote(val tps: Float, val modelMs: Float, val appMs: Float, val readTps: Float, val read: Int, val reused: Int)
data class TokInfo(val text: String, val p: Float, val alts: List<Pair<String, Float>>, val trace: TokenTrace? = null)
data class PeekTok(val text: String, val concept: Int)
data class ChatMsg(val user: Boolean, val thinking: String, val text: String, val stats: String = "", val done: Boolean = true,
                   val label: String = "", val tokens: List<TokInfo> = emptyList(), val peek: List<PeekTok> = emptyList(),
                   /** Web searches made for this reply, one line each ("Searched the web for …"). */
                   val tools: List<String> = emptyList(),
                   /** "Making it up" meter: chance the model is guessing (0 to 1), and 0 knows / 1 not sure / 2 guessing; -1 none. */
                   val guess: Float? = null, val guessLevel: Int = -1,
                   /** "Someone's trying to trick it" alarm for the message this replies to: chance, and whether it's past the red line. */
                   val trick: Float? = null, val trickRed: Boolean = false,
                   /** What "why'd it say that" needs: the words the model read and wrote. */
                   val why: WhyCtx? = null,
                   /** Written with the "think harder" push on. */
                   val harder: Boolean = false,
                   /** "What's on its mind" while it read the message: concept ids, strongest first. */
                   val heard: List<Int> = emptyList())
/** The model's whole input and reply for one answer: reply words start at [replyFrom]; the person's words are [userFrom, userTo). */
class WhyCtx(val ids: IntArray, val replyFrom: Int, val userFrom: Int, val userTo: Int)
/** Which of the person's words pushed one reply word: each word's share of the push (0 to 1) and the drop in the word's
 *  log-chance when it's taken out. [autopilot]: no single word mattered much. */
class WhyResult(val target: String, val words: List<String>, val shares: List<Float>, val drops: List<Float>, val autopilot: Boolean,
                /** Per word: true for the reply's own earlier words (it can be going off what it already wrote), false for the person's. */
                val own: List<Boolean> = List(words.size) { false })
/** One part of the model switched off: [part] 1 = attention, 2 = MLP, 3 = whole layer; [head] >= 0 = one attention head. */
data class Knock(val layer: Int, val part: Int, val head: Int = -1) {
    val label: String get() = when {
        head >= 0 -> "layer ${layer + 1}, head ${head + 1}"
        part == 1 -> "layer ${layer + 1} attention"
        part == 2 -> "layer ${layer + 1} MLP"
        else -> "layer ${layer + 1}"
    }
}
data class TaskState(val label: String, val progress: Float? = null, val done: Long = 0L, val total: Long = 0L)

/** A model installed on the phone (<models dir>/<id>/meta.json; the models dir is shared by both apps when allowed). */
data class ModelEntry(
    val id: String, val repo: String, val label: String, val files: List<String>, val params: Long, val dtype: String,
    val arch: String, val cfg: FloatArray, val eos: List<Int>, val template: String, val think: Boolean, val tokenizer: String,
    val layers: Int, val hidden: Int, val inter: Int, val heads: Int, val kvHeads: Int, val headDim: Int, val vocab: Int, val maxCtx: Int,
    /** Layers that keep a KV cache (Qwen3.5: one in four; the rest carry a small fixed-size state). */
    val attnLayers: Int = layers,
    /** Byte size and SHA-256 of each weight file, checked when the app finds the model (empty for older installs). */
    val sizes: List<Long> = emptyList(),
    val sha: List<String> = emptyList(),
) {
    val hybrid: Boolean get() = isQwen35(arch)
    fun dir(models: File) = File(models, id)
    fun need(ctx: Int) = Estimator.need(params, dtype, layers, kvHeads, headDim, hidden, inter, heads, vocab, ctx, kvLayers = attnLayers)
    val sizeLabel: String get() = if (params >= 1e9) "%.1fB".format(params / 1e9) else "${params / 1_000_000}M"
    fun toJson() = JSONObject().apply {
        put("id", id); put("repo", repo); put("label", label); put("files", JSONArray(files)); put("params", params); put("dtype", dtype)
        put("arch", arch); put("cfg", JSONArray(cfg.map { it.toDouble() })); put("eos", JSONArray(eos)); put("template", template)
        put("think", think); put("tokenizer", tokenizer); put("layers", layers); put("hidden", hidden); put("inter", inter)
        put("heads", heads); put("kvHeads", kvHeads); put("headDim", headDim); put("vocab", vocab); put("maxCtx", maxCtx)
        put("attnLayers", attnLayers)
        if (sizes.size == files.size) put("sizes", JSONArray(sizes))
        if (sha.size == files.size) put("sha", JSONArray(sha))
    }
    companion object {
        fun fromJson(o: JSONObject) = ModelEntry(
            o.getString("id"), o.getString("repo"), o.getString("label"),
            o.getJSONArray("files").let { a -> List(a.length()) { a.getString(it) } }, o.getLong("params"), o.getString("dtype"),
            o.getString("arch"), o.getJSONArray("cfg").let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } },
            o.getJSONArray("eos").let { a -> List(a.length()) { a.getInt(it) } }, o.getString("template"), o.getBoolean("think"),
            o.getString("tokenizer"), o.getInt("layers"), o.getInt("hidden"), o.getInt("inter"), o.getInt("heads"),
            o.getInt("kvHeads"), o.getInt("headDim"), o.getInt("vocab"), o.optInt("maxCtx", 4096),
            o.optInt("attnLayers", o.getInt("layers")),
            o.optJSONArray("sizes")?.let { a -> List(a.length()) { a.getLong(it) } } ?: emptyList(),
            o.optJSONArray("sha")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList(),
        )

        /** Builds an entry from a Hugging Face config.json. */
        fun fromConfig(id: String, repo: String, label: String, files: List<String>, params: Long, dtype: String, config: JSONObject,
                       template: String, think: Boolean, tokenizer: String, extraEos: List<Int>): ModelEntry {
            val arch = config.optJSONArray("architectures")?.optString(0) ?: "?"
            val top = config
            @Suppress("NAME_SHADOWING") val config = config.optJSONObject("text_config") ?: config   // Qwen3.5 keeps the LM under text_config
            val rp = config.optJSONObject("rope_parameters")
            val heads = config.getInt("num_attention_heads")
            val hidden = config.getInt("hidden_size")
            val headDim = config.optInt("head_dim", 0).takeIf { it > 0 } ?: (hidden / heads)
            val rs = config.optJSONObject("rope_scaling")
            val rtype = if (rs != null && (rs.optString("rope_type") == "llama3" || rs.optString("type") == "llama3")) 1f else 0f
            val cfg = floatArrayOf(
                (rp?.optDouble("rope_theta", Double.NaN)?.takeIf { !it.isNaN() } ?: config.optDouble("rope_theta", 10000.0)).toFloat(),
                config.optDouble("rms_norm_eps", 1e-6).toFloat(), rtype,
                rs?.optDouble("factor", 1.0)?.toFloat() ?: 1f, rs?.optDouble("low_freq_factor", 1.0)?.toFloat() ?: 1f,
                rs?.optDouble("high_freq_factor", 4.0)?.toFloat() ?: 4f, rs?.optDouble("original_max_position_embeddings", 8192.0)?.toFloat() ?: 8192f,
                heads.toFloat(), config.optInt("head_dim", 0).toFloat(),
                // [9] fraction of each head that is rotated, [10] Gated DeltaNet key head size (used by Qwen3.5 only)
                (rp?.optDouble("partial_rotary_factor", Double.NaN)?.takeIf { !it.isNaN() } ?: config.optDouble("partial_rotary_factor", 1.0)).toFloat(),
                config.optInt("linear_key_head_dim", 0).toFloat(),
            )
            val eos = ArrayList<Int>(extraEos)
            for (src in listOf(config, top)) when (val e = src.opt("eos_token_id")) { is Int -> eos += e; is JSONArray -> for (i in 0 until e.length()) eos += e.getInt(i) }
            val layers = config.getInt("num_hidden_layers")
            val types = config.optJSONArray("layer_types")
            val attnLayers = if (types == null) layers else (0 until types.length()).count { types.optString(it) == "full_attention" }.coerceAtLeast(1)
            return ModelEntry(id, repo, label, files, params, dtype, arch, cfg, eos.distinct(), template, think, tokenizer,
                layers, hidden, config.getInt("intermediate_size"), heads,
                config.optInt("num_key_value_heads", heads), headDim, config.getInt("vocab_size"), config.optInt("max_position_embeddings", 4096),
                attnLayers)
        }
    }
}

/** A model found on Hugging Face. */
data class RemoteModel(val repo: String, val arch: String, val params: Long, val dtype: String, val gated: Boolean, val downloads: Long) {
    val supported get() = arch in SUPPORTED_ARCHS
    val sizeLabel: String get() = if (params >= 1e9) "%.1fB".format(params / 1e9) else "${params / 1_000_000}M"
}

/** A custom agent: a persona + example conversations baked into a base model with LoRA. */
data class Agent(val id: String, val name: String, val base: String, val persona: String, val examples: String,
                 val r: Int = 8, val alpha: Float = 16f, val trainedSteps: Int = 0, val losses: List<Float> = emptyList()) {
    fun toJson() = JSONObject().apply {
        put("id", id); put("name", name); put("base", base); put("persona", persona); put("examples", examples)
        put("r", r); put("alpha", alpha.toDouble()); put("trainedSteps", trainedSteps); put("losses", JSONArray(losses.map { it.toDouble() }))
    }
    companion object {
        fun fromJson(o: JSONObject) = Agent(o.getString("id"), o.getString("name"), o.getString("base"), o.getString("persona"),
            o.getString("examples"), o.optInt("r", 8), o.optDouble("alpha", 16.0).toFloat(), o.optInt("trainedSteps", 0),
            o.optJSONArray("losses")?.let { a -> List(a.length()) { a.getDouble(it).toFloat() } } ?: emptyList())
    }
}

private val RECOMMENDED = listOf(
    "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B",
    "HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct", "unsloth/Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-3B-Instruct",
    "huihui-ai/Qwen3-1.7B-abliterated", "huihui-ai/Qwen3-4B-abliterated", "huihui-ai/Llama-3.2-3B-Instruct-abliterated",
)

private val DRAFT_QUESTIONS = listOf(
    "Who are you?", "What can you help me with?", "Tell me something interesting.", "How was your day?",
    "Give me one piece of advice.", "What do you think about the ocean?", "Describe yourself in three words.",
    "What's something you would never do?",
)

class LmHub(private val app: Application, private val scope: CoroutineScope, private val lock: Mutex) {
    private val root: File = app.filesDir
    private val internalModels = File(root, "models")

    // ================================================================ where models live
    /**
     * With "All files access" allowed, models live in a shared folder (Internal storage/FoldLab/models) that survives an
     * uninstall and is used by both Fold Lab apps. Without it they stay in the app's private storage.
     */
    val sharedDir: File = File(Environment.getExternalStorageDirectory(), "FoldLab/models")
    var shared by mutableStateOf(sharedAllowed()); private set
    fun sharedAllowed() = Build.VERSION.SDK_INT >= 30 && Environment.isExternalStorageManager()
    val modelsDir: File get() = if (shared) sharedDir else internalModels
    /** Opens the system page where the user allows "All files access" for this app. */
    fun sharedSettingsIntent(): Intent =
        Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:" + app.packageName))
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    private val prefs = app.getSharedPreferences("lmhub", Context.MODE_PRIVATE)
    var sharedAsked by mutableStateOf(prefs.getBoolean("shared_asked", false)); private set
    fun markSharedAsked() { sharedAsked = true; prefs.edit().putBoolean("shared_asked", true).apply() }

    /** Called on start and whenever the app comes back to the front (the user may have just allowed it). */
    fun checkShared() {
        val now = sharedAllowed()
        if (now != shared) { shared = now }
        if (shared) { sharedDir.mkdirs(); moveInternalToShared() }
        refreshInstalled()
        verifyFound()
        autoFaster()
    }

    /** Moves models downloaded before sharing was allowed into the shared folder, so they survive a reinstall. */
    private fun moveInternalToShared() {
        if (taskJob?.isActive == true) return
        val dirs = internalModels.listFiles()?.filter { File(it, "meta.json").exists() } ?: return
        if (dirs.isEmpty()) return
        taskJob = scope.launch {
            taskError = null
            try {
                lock.withLock {
                    unload()
                    val total = dirs.sumOf { d -> d.listFiles()?.sumOf { it.length() } ?: 0L }.coerceAtLeast(1L)
                    var done = 0L
                    for (d in dirs) {
                        val dst = File(sharedDir, d.name)
                        if (File(dst, "meta.json").exists()) { d.deleteRecursively(); continue }   // the other app already has it
                        dst.mkdirs()
                        for (f in d.listFiles() ?: emptyArray()) {
                            if (f.name == "meta.json") continue
                            val out = File(dst, f.name + ".part")
                            withContext(Dispatchers.IO) {
                                f.inputStream().use { inp -> out.outputStream().use { o ->
                                    val buf = ByteArray(1 shl 20); var n: Int
                                    while (inp.read(buf).also { n = it } > 0) {
                                        o.write(buf, 0, n); done += n
                                        task = TaskState("Moving your models to the shared folder (one time)…", done.toFloat() / total, done, total)
                                    }
                                } }
                            }
                            require(out.length() == f.length()) { "Copy of ${f.name} came out short." }
                            out.renameTo(File(dst, f.name))
                        }
                        File(d, "meta.json").copyTo(File(dst, "meta.json"), overwrite = true)   // last, so a half-copied model is never listed
                        d.deleteRecursively()
                    }
                }
            } catch (x: CancellationException) { throw x } catch (x: Exception) {
                taskError = "Could not move models to the shared folder: ${x.message}"
            } finally { task = null; refreshInstalled() }
        }
    }

    /**
     * Checks models this install has not seen before (for example, downloaded by the other app or before a reinstall):
     * every weight file must have its recorded size, then its SHA-256 is checked once in the background.
     */
    private fun verifyFound() {
        if (taskJob?.isActive == true) return
        val seen = prefs.getStringSet("verified", emptySet())!!
        val todo = installed.filter { it.id !in seen && it.sha.size == it.files.size && !DebugShots.skipWelcome }
        if (todo.isEmpty()) return
        taskJob = scope.launch {
            try {
                for (e in todo) {
                    val bad = e.files.withIndex().firstOrNull { (i, f) ->
                        val file = File(e.dir(modelsDir), f)
                        ModelFiles.sha256(file) { task = TaskState("Checking ${e.label} (one time, nothing to download)…", it) } != e.sha[i]
                    }
                    if (bad != null) {
                        File(e.dir(modelsDir), bad.value).delete()
                        taskError = "${e.label}: ${bad.value} was damaged and has been removed. Download it again to repair."
                    }
                    prefs.edit().putStringSet("verified", prefs.getStringSet("verified", emptySet())!! + e.id).apply()
                }
            } finally { task = null; refreshInstalled() }
        }
    }

    // ================================================================ device
    var device by mutableStateOf<DeviceProfile?>(null); private set
    var benchRunning by mutableStateOf(false); private set
    fun refreshDevice() { device = DeviceProfiler.profile(app, prefs) }

    fun runBenchmark() {
        if (benchRunning) return
        benchRunning = true
        scope.launch {
            try {
                lock.withLock {
                    val b = withContext(Engine.dispatcher) { Native.lmBenchmark() }
                    prefs.edit().putFloat("bw", b[0]).putFloat("gflops", b[1]).apply()
                }
            } finally { benchRunning = false; refreshDevice() }
        }
    }

    // ================================================================ installed models
    val installed = mutableStateListOf<ModelEntry>()
    var task by mutableStateOf<TaskState?>(null); private set
    var taskError by mutableStateOf<String?>(null)
    private var taskJob: Job? = null

    fun refreshInstalled() {
        migrateLegacy()
        // A model counts only when every weight file is there at its recorded size (files are renamed into place only
        // after their SHA-256 matched, so a present file is a checked file). Models this app can't run are skipped.
        val list = modelsDir.listFiles()?.mapNotNull { d ->
            runCatching { ModelEntry.fromJson(JSONObject(File(d, "meta.json").readText())) }.getOrNull()
                ?.takeIf { e -> e.arch in SUPPORTED_ARCHS && e.files.withIndex().all { (i, f) -> File(d, f).let { it.exists() && (e.sizes.size != e.files.size || it.length() == e.sizes[i]) } } }
        }?.sortedBy { it.params } ?: emptyList()
        installed.clear(); installed += list
        if (DebugShots.skipWelcome && installed.isEmpty()) {
            installed += DebugShots.demoEntry()
            if (chatMessages.isEmpty()) chatMessages += DebugShots.demoChat
        }
        agents.clear()
        agents += File(root, "agents").listFiles()?.mapNotNull { d -> runCatching { Agent.fromJson(JSONObject(File(d, "agent.json").readText())) }.getOrNull() }
            ?.sortedBy { it.name } ?: emptyList()
    }

    /** Moves Qwen3-1.7B files from the v4 layout into the model store (no re-download). */
    private fun migrateLegacy() {
        val qwenCfg = floatArrayOf(1_000_000f, 1e-6f, 0f, 1f, 1f, 4f, 8192f, 16f, 128f)
        fun legacy(id: String, repo: String, label: String, moves: List<Pair<String, String>>) {
            val d = File(internalModels, id)
            val olds = moves.map { File(root, it.first) }
            if (File(d, "meta.json").exists() || olds.any { !it.exists() }) return
            d.mkdirs()
            moves.forEach { (from, to) -> File(root, from).renameTo(File(d, to)) }
            val e = ModelEntry(id, repo, label, moves.map { it.second }, 2_031_739_904L, "BF16", "Qwen3ForCausalLM", qwenCfg,
                listOf(151645, 151643), "chatml", true, "qwen-assets", 28, 2048, 6144, 16, 8, 128, 151936, 40960)
            File(d, "meta.json").writeText(e.toJson().toString())
        }
        legacy("Qwen--Qwen3-1.7B", "Qwen/Qwen3-1.7B", "Qwen3 1.7B",
            listOf("qwen3-model-00001-of-00002.safetensors" to "model-00001-of-00002.safetensors", "qwen3-model-00002-of-00002.safetensors" to "model-00002-of-00002.safetensors"))
        legacy("huihui-ai--Qwen3-1.7B-abliterated", "huihui-ai/Qwen3-1.7B-abliterated", "Qwen3 1.7B abliterated",
            listOf("qwen3-abl-model.safetensors" to "model.safetensors"))
    }

    fun cancelTask() { taskJob?.cancel() }

    fun delete(e: ModelEntry) {
        scope.launch {
            lock.withLock {
                if (loadedEntry?.id == e.id) unload()
                e.dir(modelsDir).deleteRecursively()
            }
            refreshInstalled()
        }
    }

    /** Rewrites a model in 8-bit (about half the size) or 4-bit (about a third) when it does not fit at 16-bit. */
    fun compress(e: ModelEntry, bits: Int = 8) {
        if (taskJob?.isActive == true || e.dtype == (if (bits == 4) "I4" else "I8") || e.dtype == "I4") return
        taskJob = scope.launch {
            taskError = null
            try { compressNow(e, bits) } catch (x: CancellationException) { throw x } catch (x: Exception) { taskError = "Compression failed: ${x.message}" } finally { task = null; refreshInstalled() }
        }
    }

    /** The 8-bit rewrite itself; the model is only listed (meta.json) once it is done, so the 16-bit copy is never loaded by mistake. */
    private suspend fun compressNow(e: ModelEntry, bits: Int = 8) {
        val d = e.dir(modelsDir)
        val need = (e.params * Estimator.bytesPerParam(if (bits == 4) "I4" else "I8")).toLong() + 200_000_000L
        require(modelsDir.apply { mkdirs() }.usableSpace > need) { "Not enough free storage to compress (needs ${Estimator.gb(need)})." }
        task = TaskState("Compressing ${e.label} to $bits-bit (one time, a few minutes)…")
        val out = "model-q$bits.safetensors"
        lock.withLock {
            if (loadedEntry?.id == e.id) unload()
            val err = withContext(Dispatchers.IO) { Native.lmQuantizeBits(e.files.map { File(d, it).absolutePath }.toTypedArray(), File(d, out).absolutePath, bits) }
            require(err.isEmpty()) { err }
        }
        e.files.filter { it != out }.forEach { File(d, it).delete() }
        val base = e.label.removeSuffix(" (8-bit)").removeSuffix(" (4-bit)")
        File(d, "meta.json").writeText(e.copy(files = listOf(out), dtype = if (bits == 4) "I4" else "I8", label = "$base ($bits-bit)").toJson().toString())
        refreshInstalled()
        if (pendingDefault == e.id) { pendingDefault = null; selectChat(e.id, null) }
    }

    // ================================================================ library (Hugging Face)
    var hfToken by mutableStateOf(prefs.getString("hf_token", "") ?: "")
    fun saveToken(t: String) { hfToken = t.trim(); prefs.edit().putString("hf_token", hfToken).apply() }
    var query by mutableStateOf("")
    val results = mutableStateListOf<RemoteModel>()
    var searching by mutableStateOf(false); private set
    var libError by mutableStateOf<String?>(null)

    private fun parseRemote(o: JSONObject): RemoteModel {
        val st = o.optJSONObject("safetensors")
        val p = st?.optJSONObject("parameters")
        val dtype = p?.keys()?.asSequence()?.maxByOrNull { p.getLong(it) } ?: "BF16"
        val g = o.opt("gated")
        return RemoteModel(o.getString("id"), o.optJSONObject("config")?.optJSONArray("architectures")?.optString(0) ?: "?",
            st?.optLong("total", 0L) ?: 0L, dtype, g != null && g != false && g.toString() != "false", o.optLong("downloads", 0L))
    }

    fun search(q: String) {
        searching = true; libError = null
        scope.launch {
            try {
                val list = withContext(Dispatchers.IO) {
                    if (q.isBlank()) RECOMMENDED.map { id ->
                        async { runCatching { parseRemote(JSONObject(ModelFiles.fetchText("https://huggingface.co/api/models/$id", hfToken))) }.getOrNull() }
                    }.awaitAll().filterNotNull()
                    else {
                        val url = "https://huggingface.co/api/models?search=" + Uri.encode(q.trim()) +
                            "&filter=text-generation&sort=downloads&direction=-1&limit=40&expand[]=safetensors&expand[]=config&expand[]=gated&expand[]=downloads"
                        val a = JSONArray(ModelFiles.fetchText(url, hfToken))
                        List(a.length()) { parseRemote(a.getJSONObject(it)) }.filter { it.params > 0 }
                    }
                }
                results.clear(); results += list
            } catch (e: Exception) {
                libError = "Could not reach Hugging Face: ${e.message}"
            } finally { searching = false }
        }
    }

    /** One downloaded 16-bit shard to 4-bit, then the 16-bit shard is deleted. */
    private suspend fun compressShard(m: RemoteModel, d: File, name: String, out: String) {
        task = TaskState("Compressing ${m.repo.substringAfter('/')} to 4-bit: $name…", task?.progress)
        val tmp = File(d, "$out.part")
        val err = withContext(Dispatchers.IO) { Native.lmQuantizeBits(arrayOf(File(d, name).absolutePath), tmp.absolutePath, 4) }
        require(err.isEmpty()) { err }
        require(tmp.renameTo(File(d, out))) { "Could not save $out." }
        File(d, name).delete()
    }

    /** Downloads config, tokenizer and weights of a supported model (resumable, SHA-256 checked), optionally compressing to 8-bit. */
    fun install(m: RemoteModel, compressAfter: Boolean, bits: Int = 8, asId: String? = null) {
        if (taskJob?.isActive == true) return
        taskJob = scope.launch {
            taskError = null
            val id = asId ?: m.repo.replace("/", "--")
            val d = File(modelsDir, id).apply { mkdirs() }
            try {
                task = TaskState("Checking ${m.repo}…")
                val info = withContext(Dispatchers.IO) { JSONObject(ModelFiles.fetchText("https://huggingface.co/api/models/${m.repo}?blobs=true", hfToken)) }
                val rev = info.getString("sha")
                val sib = info.getJSONArray("siblings")
                val files = List(sib.length()) { sib.getJSONObject(it) }
                fun url(f: String) = "https://huggingface.co/${m.repo}/resolve/$rev/$f"
                val config = JSONObject(withContext(Dispatchers.IO) { ModelFiles.fetchText(url("config.json"), hfToken) })
                val arch = config.optJSONArray("architectures")?.optString(0) ?: "?"
                require(arch in SUPPORTED_ARCHS) { "$arch models are not supported yet (supported: Llama, Qwen2/2.5, Qwen3, Qwen3.5, Mistral-style)." }
                val tokJson = withContext(Dispatchers.IO) { ModelFiles.fetchText(url("tokenizer.json"), hfToken) }
                val tok = try { withContext(Dispatchers.Default) { HfTokenizer(tokJson) } } catch (e: UnsupportedOperationException) {
                    throw IllegalArgumentException("This model's tokenizer is not supported yet (${e.message}).")
                }
                val weights = files.filter { f -> f.getString("rfilename").let { it.endsWith(".safetensors") && !it.contains("/") } }
                require(weights.isNotEmpty()) { "No .safetensors weights in this repository." }
                val total = weights.sumOf { it.optLong("size", 0L) }
                // 4-bit: each shard is compressed as soon as it arrives and the 16-bit shard deleted, so a 9B model
                // never needs its full 16-bit size on the phone at once.
                val shardWise = compressAfter && bits == 4
                val biggest = weights.maxOf { it.optLong("size", 0L) }
                val needSpace = if (shardWise) biggest + (total * 0.33).toLong() else total + (if (compressAfter) total / 2 else 0L)
                require(modelsDir.apply { mkdirs() }.usableSpace > needSpace + 300_000_000L) { "Not enough free storage: needs about ${Estimator.gb(needSpace)}." }
                fun q4Name(n: String) = n.removeSuffix(".safetensors") + "-q4.safetensors"
                File(d, "tokenizer.json").writeText(tokJson)
                File(d, "config.json").writeText(config.toString())
                var done = 0L
                for (f in weights) {
                    val name = f.getString("rfilename")
                    val size = f.optLong("size", 0L)
                    val sha = f.optJSONObject("lfs")?.optString("sha256")
                    val final = File(d, name)
                    if (shardWise && File(d, q4Name(name)).length() > 0 && !final.exists()) { done += size; continue }
                    if (final.length() == size && !shardWise) { done += size; continue }
                    if (final.length() == size) { done += size; compressShard(m, d, name, q4Name(name)); continue }
                    val part = File(d, "$name.part")
                    ModelFiles.download(part, url(name), size, hfToken) { task = TaskState("Downloading ${m.repo} (${Estimator.gb(done + it)} of ${Estimator.gb(total)})", (done + it).toFloat() / total, done + it, total) }
                    if (sha != null) {
                        val h = ModelFiles.sha256(part) { task = TaskState("Checking $name…", it) }
                        if (h != sha) { part.delete(); error("$name was corrupted during download and has been deleted. Please try again.") }
                    }
                    part.renameTo(final)
                    done += size
                    if (shardWise) compressShard(m, d, name, q4Name(name))
                }
                val template = when {
                    tok.idOf("<|im_start|>") != null -> "chatml"
                    tok.idOf("<|start_header_id|>") != null -> "llama3"
                    else -> "plain"
                }
                val think = template == "chatml" && tok.idOf("<think>") != null && (arch == "Qwen3ForCausalLM" || isQwen35(arch))
                val endTok = when (template) { "chatml" -> tok.idOf("<|im_end|>"); "llama3" -> tok.idOf("<|eot_id|>"); else -> null }
                val dtype = m.dtype.ifEmpty { "BF16" }
                val entry = ModelEntry.fromConfig(id, m.repo, m.repo.substringAfter("/"), weights.map { it.getString("rfilename") },
                    if (m.params > 0) m.params else total / 2, dtype, config, template, think, "tokenizer.json", listOfNotNull(endTok))
                    .copy(sizes = weights.map { it.optLong("size", 0L) }, sha = weights.map { it.optJSONObject("lfs")?.optString("sha256") ?: "" }
                        .takeIf { l -> l.all { it.isNotEmpty() } } ?: emptyList())
                prefs.edit().putStringSet("verified", prefs.getStringSet("verified", emptySet())!! + id).apply()
                if (shardWise) {
                    val e4 = entry.copy(files = weights.map { q4Name(it.getString("rfilename")) }, dtype = "I4",
                        label = entry.label + " (4-bit)", sizes = emptyList(), sha = emptyList())
                    File(d, "meta.json").writeText(e4.toJson().toString())
                    refreshInstalled()
                    if (pendingDefault == id) { pendingDefault = null; selectChat(id, null) }
                } else if (compressAfter) compressNow(entry, bits) else {
                    File(d, "meta.json").writeText(entry.toJson().toString())
                    refreshInstalled()
                }
            } catch (e: CancellationException) {
                task = null; throw e
            } catch (e: Exception) {
                taskError = e.message ?: e.javaClass.simpleName
            } finally {
                if (taskJob?.isActive != true || task != null) task = null
                refreshInstalled()
            }
        }
    }

    /** Imports Qwen3-1.7B (original or abliterated) files downloaded with the browser, identified by SHA-256. */
    fun importFiles(uris: List<Uri>) {
        if (taskJob?.isActive == true) return
        taskJob = scope.launch {
            taskError = null
            val cr = app.contentResolver
            val tmp = File(root, "import.part")
            try {
                for ((n, u) in uris.withIndex()) {
                    val size = withContext(Dispatchers.IO) { cr.openFileDescriptor(u, "r")?.use { it.statSize } ?: -1L }
                    val cands = QwenFiles.VARIANTS.flatMap { v -> v.shards.map { v to it } }.filter { it.second.size == size }
                    require(cands.isNotEmpty()) { "File ${n + 1} is not a Qwen3-1.7B file (${size / 1_000_000} MB). Was the download finished?" }
                    require(modelsDir.apply { mkdirs() }.usableSpace > size + 100_000_000L) { "Not enough free storage to copy a ${size / 1_000_000} MB file." }
                    val label = "Copying file ${n + 1} of ${uris.size}…"
                    task = TaskState(label, 0f)
                    withContext(Dispatchers.IO) {
                        (cr.openInputStream(u) ?: error("cannot open the file")).use { inp ->
                            tmp.outputStream().use { out ->
                                val buf = ByteArray(1 shl 20); var done = 0L
                                while (true) { coroutineContext.ensureActive(); val r = inp.read(buf); if (r < 0) break; out.write(buf, 0, r); done += r; task = TaskState(label, done.toFloat() / size) }
                            }
                        }
                    }
                    val hash = ModelFiles.sha256(tmp) { task = TaskState("Checking file ${n + 1}…", it) }
                    val (v, s) = cands.firstOrNull { it.second.sha256 == hash } ?: run { tmp.delete(); error("File ${n + 1} is damaged or a different version (checksum mismatch).") }
                    val legacyName = (if (v == QwenFiles.ORIGINAL) "qwen3-" else "qwen3-abl-") + s.name
                    File(root, legacyName).delete()
                    require(tmp.renameTo(File(root, legacyName))) { "could not store the file" }
                }
            } catch (e: CancellationException) { tmp.delete(); throw e } catch (e: Exception) { tmp.delete(); taskError = e.message } finally {
                task = null; refreshInstalled()
            }
        }
    }

    // ================================================================ loading a model (one at a time)
    var loadedEntry by mutableStateOf<ModelEntry?>(null); private set
    private var engine: LmEngine? = null
    private var tok: TextTokenizer? = null
    private var loraAgent: String? = null

    private suspend fun unload() {
        engine?.destroy(); engine = null; tok = null; loadedEntry = null; loraAgent = null
        convTokens.clear(); kvLen = 0; guestKv = null
    }

    private suspend fun loadTokenizer(e: ModelEntry): TextTokenizer = withContext(Dispatchers.IO) {
        if (e.tokenizer == "qwen-assets") {
            val sp = JSONObject(app.assets.open("qwen_special.json").reader().readText())
            val map = HashMap<String, Int>(); for (k in sp.keys()) map[k] = sp.getInt(k)
            Gpt2Tokenizer(app.assets.open("qwen_vocab.json").reader().readText(), app.assets.open("qwen_merges.txt").reader().readText(),
                Gpt2Tokenizer.QWEN_PATTERN, map, nfc = true)
        } else HfTokenizer(File(e.dir(modelsDir), e.tokenizer).readText())
    }

    /** Loads e (if not already loaded) with the largest context that fits the memory budget. Caller holds the lock. */
    private suspend fun ensureLoaded(e: ModelEntry): LmEngine {
        engine?.let { if (loadedEntry?.id == e.id) return it }
        unload()
        refreshDevice()
        val budget = device?.budget ?: 0L
        val sizes = if (e.hybrid) listOf(32768, 16384, 8192, 4096, 2048, 1024) else listOf(4096, 2048, 1024)
        val ctx = sizes.firstOrNull { it <= e.maxCtx && e.need(it).run <= budget } ?: 1024
        chatStatus = "Loading ${e.label}…"
        tok = loadTokenizer(e)
        val h = withContext(Engine.dispatcher) {
            val h = Native.lmCreate()
            val err = Native.lmLoad(h, e.files.map { File(e.dir(modelsDir), it).absolutePath }.toTypedArray(), ctx, e.cfg)
            if (err.isNotEmpty()) { Native.lmDestroy(h); throw IllegalStateException(err) }
            Native.lmPrefetch(h)  // start reading the weights into memory now, not word by word
            h
        }
        engine = LmEngine(h)
        loadedEntry = e
        chatStatus = null
        return engine!!
    }

    /** Applies an agent's LoRA (or none) to the loaded model. Caller holds the lock. */
    private suspend fun applyAgent(eng: LmEngine, a: Agent?) {
        if (a == null) { eng.loraClear(); loraAgent = null; return }
        if (loraAgent == a.id) { eng.loraEnable(true); return }
        eng.loraInit(a.r, a.alpha, 1)
        loadAdapter(a)?.let { if (!eng.loraSet(it)) error("the agent's adapter does not match this model") }
        loraAgent = a.id
    }

    // ================================================================ settings
    var devMode by mutableStateOf(prefs.getBoolean("dev", false)); private set
    var themeMode by mutableIntStateOf(prefs.getInt("theme", 0)); private set   // 0 system, 1 dark, 2 light
    var onboarded by mutableStateOf(prefs.getBoolean("onboarded", false)); private set
    fun setDev(on: Boolean) { devMode = on; prefs.edit().putBoolean("dev", on).apply() }
    fun setTheme(m: Int) { themeMode = m; prefs.edit().putInt("theme", m).apply() }
    fun finishOnboarding() { onboarded = true; prefs.edit().putBoolean("onboarded", true).apply() }

    /** Starter models with known sizes (no network needed to recommend one). */
    val starters = listOf(
        RemoteModel("HuggingFaceTB/SmolLM2-360M-Instruct", "LlamaForCausalLM", 361_821_120L, "BF16", false, 0),
        RemoteModel("Qwen/Qwen3-0.6B", "Qwen3ForCausalLM", 751_632_384L, "BF16", false, 0),
        RemoteModel("Qwen/Qwen3-1.7B", "Qwen3ForCausalLM", 2_031_739_904L, "BF16", false, 0),
        RemoteModel("Qwen/Qwen3-4B", "Qwen3ForCausalLM", 4_022_468_096L, "BF16", false, 0),
    )
    /** The biggest starter that comfortably fits (at 16-bit, else 8-bit). */
    fun recommendedStarter(): Pair<RemoteModel, Boolean>? {
        val b = device?.budget ?: return starters[1] to false
        starters.reversed().forEach { m -> if (Estimator.verdict(Estimator.roughNeed(m.params, m.dtype).run, b) == Verdict.FITS) return m to false }
        starters.reversed().forEach { m -> if (Estimator.verdict(Estimator.roughNeed(m.params, "I8").run, b) == Verdict.FITS) return m to true }
        return null
    }

    // ================================================================ chat
    val chatMessages = mutableStateListOf<ChatMsg>()
    var chatInput by mutableStateOf("")
    var chatThink by mutableStateOf(false)
    var chatBusy by mutableStateOf(false); private set
    var chatStatus by mutableStateOf<String?>(null)
    var chatModelId by mutableStateOf(prefs.getString("chat_model", null)); private set
    var chatAgentId by mutableStateOf(prefs.getString("chat_agent", null)); private set
    var compareBase by mutableStateOf(false)
    var showBrain by mutableStateOf(false)
    /** Glass box: colour each word by how sure the model was (on by default, remembered). */
    var showConfidence by mutableStateOf(prefs.getBoolean("glass", true)); private set
    fun toggleGlass() { showConfidence = !showConfidence; prefs.edit().putBoolean("glass", showConfidence).apply() }
    var liveBrain by mutableStateOf<List<FloatArray>?>(null); private set
    var liveToken by mutableStateOf(""); private set
    /** The neural web: the trace of the word being written right now, and of every word of the reply so far. */
    var liveTrace by mutableStateOf<TokenTrace?>(null); private set
    val replyTraces = mutableStateListOf<TokenTrace>()
    /** Bumps on every new word, so the web can fire a pulse. */
    var tracePulse by mutableIntStateOf(0); private set
    /** Model the web is drawn for (layer kinds before the first word). */
    fun webKinds(): IntArray? = liveTrace?.kinds ?: chatEntry()?.let { TokenTrace.kindsOf(it) }
    private val traceSpeeds = ArrayDeque<Float>()
    /** Recent tokens per second, newest last, for the live sparkline. */
    val speedHistory = mutableStateListOf<Float>()
    // generation settings (developer mode)
    var temperature by mutableFloatStateOf(-1f)   // -1 = model default
    var topP by mutableFloatStateOf(-1f)
    var topK by mutableIntStateOf(20)
    var maxTokens by mutableIntStateOf(0)         // 0 = automatic
    var systemPrompt by mutableStateOf("")
    var lastPrompt by mutableStateOf(""); private set
    var lastPromptIds by mutableStateOf<List<Int>>(emptyList()); private set
    var contextUsed by mutableIntStateOf(0); private set
    var contextSize by mutableIntStateOf(0); private set
    // history
    var chatId by mutableStateOf("chat-" + System.currentTimeMillis()); private set
    val history = mutableStateListOf<Pair<String, String>>()   // id to title, newest first
    private val convTokens = ArrayList<Int>()
    private var kvLen = 0
    /** What the engine's cache holds after the last guest reply, so the next guest message only reads its new words. */
    private var guestKv: List<Int>? = null
    private var guestKvKey = ""
    private var chatJob: Job? = null

    fun chatEntry(): ModelEntry? = installed.firstOrNull { it.id == chatModelId } ?: installed.firstOrNull()
    fun chatAgent(): Agent? = agents.firstOrNull { it.id == chatAgentId }

    fun selectChat(modelId: String?, agentId: String?) {
        if (chatBusy) return
        chatModelId = modelId; chatAgentId = agentId
        prefs.edit().putString("chat_model", modelId).putString("chat_agent", agentId).apply()
        newChat()
    }

    // ================================================================ read aloud (phone's own text-to-speech)
    val speaker by lazy { Speaker(app) }
    val speaking: Boolean get() = speaker.speaking
    var speakOn by mutableStateOf(prefs.getBoolean("speak", true)); private set
    // ================================================================ web search: the chat model's one tool
    var webSearchOn by mutableStateOf(prefs.getBoolean("web_search", true)); private set
    fun toggleWebSearch() { webSearchOn = !webSearchOn; prefs.edit().putBoolean("web_search", webSearchOn).apply() }
    /** Qwen3 / Qwen3.5 chat models are trained to call tools; GPT-2 and the small base models aren't. */
    fun canSearch(e: ModelEntry?) = e != null && e.template == "chatml" && e.think
    /** Qwen's tools: calculator, current time and notes always (nothing leaves the Fold); web search when it's switched on. */
    fun canUseTools(e: ModelEntry?) = canSearch(e)
    private val toolTemplate by lazy { app.assets.open("tools/tools_system.txt").bufferedReader().readText() }
    private fun withTools(e: ModelEntry, system: String?): String? =
        if (canUseTools(e)) listOfNotNull(system?.takeIf { it.isNotBlank() }, ToolCalls.systemPrompt(toolTemplate, search = webSearchOn)).joinToString("\n\n") else system
    /** The notes the model keeps for you, in the app's own files. Guests on the remote link can't read or add to them. */
    val notesStore by lazy { LocalTools.Notes(java.io.File(app.filesDir, "notes.json")) }
    /** Runs one call; returns what the model reads back and the line shown under the answer. */
    private suspend fun runTool(call: ToolCalls.Parsed, guest: Boolean): Pair<String, String> = when (call) {
        is ToolCalls.Parsed.Search ->
            if (!webSearchOn) "Web search is switched off on this phone." to "Web search is off"
            else runSearch(call.query).let { ToolCalls.responseText(it) to searchNote(it) }
        is ToolCalls.Parsed.Tool -> withContext(Dispatchers.IO) {
            val r = when (call.name) {
                "calculator" -> LocalTools.calculatorText(call.args["expression"].orEmpty())
                "current_time" -> LocalTools.timeText(call.args["timezone"])
                "notes" -> LocalTools.notesText(if (guest) null else notesStore, call.args)
                else -> "Unknown tool."
            }
            r to LocalTools.note(call.name, call.args, r)
        }
        else -> "" to ""
    }
    private fun toolStatus(call: ToolCalls.Parsed): String = when (call) {
        is ToolCalls.Parsed.Search -> "Searching the web for \u201C${call.query}\u201D…"
        is ToolCalls.Parsed.Tool -> when (call.name) { "calculator" -> "Working it out…"; "current_time" -> "Checking the time…"; else -> "Checking your notes…" }
        else -> ""
    }
    /** What one search turns into for the model: the result turn plus the start of its next answer. */
    private fun toolTurn(e: ModelEntry, result: String, think: Boolean): String {
        val off = if (e.think && !think) "<think>\n\n</think>\n\n" else if (e.think && e.hybrid) "<think>\n" else ""
        return "\n<|im_start|>user\n<tool_response>\n$result\n</tool_response><|im_end|>\n<|im_start|>assistant\n$off"
    }
    private suspend fun runSearch(q: String): ToolCalls.Result = withContext(Dispatchers.IO) { ToolCalls.search(q) }
    private fun searchNote(r: ToolCalls.Result) =
        if (r.hits.isEmpty()) "Searched the web for \u201C${r.query}\u201D: nothing came back"
        else "Searched the web for \u201C${r.query}\u201D: ${r.hits.size} results from ${r.source} (" + r.hits.map { ToolCalls.site(it) }.distinct().take(3).joinToString(", ") + ")"

    fun toggleSpeak() { speakOn = !speakOn; prefs.edit().putBoolean("speak", speakOn).apply(); if (!speakOn) speaker.stop() }
    fun stopSpeaking() { speaker.stop() }

    fun newChat() {
        if (chatBusy) return
        speaker.stop()
        chatMessages.clear(); convTokens.clear(); kvLen = 0; guestKv = null; liveBrain = null
        liveTrace = null; replyTraces.clear(); speedHistory.clear()
        chatId = "chat-" + System.currentTimeMillis()
    }

    private fun chatDir() = File(root, "chats").apply { mkdirs() }

    private fun saveConversation() {
        if (chatMessages.isEmpty()) return
        val o = JSONObject()
        o.put("id", chatId); o.put("model", chatModelId); o.put("agent", chatAgentId)
        o.put("title", chatMessages.firstOrNull { it.user }?.text?.take(60) ?: "Chat")
        o.put("messages", JSONArray(chatMessages.filter { it.done }.map { m ->
            JSONObject().put("user", m.user).put("thinking", m.thinking).put("text", m.text).put("label", m.label).put("stats", m.stats)
                .put("tools", JSONArray(m.tools))
        }))
        File(chatDir(), "$chatId.json").writeText(o.toString())
        refreshHistory()
    }

    fun refreshHistory() {
        val list = chatDir().listFiles()?.sortedByDescending { it.lastModified() }?.mapNotNull { f ->
            runCatching { val o = JSONObject(f.readText()); o.getString("id") to o.getString("title") }.getOrNull()
        } ?: emptyList()
        history.clear(); history += list
    }

    fun openConversation(id: String) {
        if (chatBusy) return
        val o = runCatching { JSONObject(File(chatDir(), "$id.json").readText()) }.getOrNull() ?: return
        chatModelId = o.optString("model").ifEmpty { null }
        chatAgentId = o.optString("agent").ifEmpty { null }.takeIf { it != "null" }
        chatMessages.clear(); convTokens.clear(); kvLen = 0; guestKv = null
        val a = o.getJSONArray("messages")
        for (i in 0 until a.length()) a.getJSONObject(i).let {
            chatMessages += ChatMsg(it.getBoolean("user"), it.optString("thinking"), it.optString("text"), it.optString("stats"), true, it.optString("label"),
                tools = it.optJSONArray("tools")?.let { a -> List(a.length()) { k -> a.getString(k) } } ?: emptyList())
        }
        chatId = id
    }

    fun deleteConversation(id: String) {
        File(chatDir(), "$id.json").delete()
        if (id == chatId) newChat()
        refreshHistory()
    }

    fun transcript(): String = chatMessages.joinToString("\n\n") { m ->
        (if (m.user) "You" else m.label.ifEmpty { chatEntry()?.label ?: "Model" }) + ": " + m.text
    }

    private fun splitThinking(raw: String): Pair<String, String> {
        val s = raw.trimStart()
        if (!s.startsWith("<think>")) return "" to raw.trim()
        val end = s.indexOf("</think>")
        return if (end < 0) s.removePrefix("<think>").trim() to "" else s.substring(7, end).trim() to s.substring(end + 8).trim()
    }

    /** Text that opens one turn in the model's chat format. */
    private fun turnText(e: ModelEntry, first: Boolean, system: String?, user: String, think: Boolean): String {
        val sys = system?.takeIf { it.isNotBlank() }
        // Qwen3.5 opens the thought itself in the prompt; Qwen3 lets the model write <think>.
        val off = if (e.think && !think) "<think>\n\n</think>\n\n" else if (e.think && e.hybrid) "<think>\n" else ""
        return when (e.template) {
            "chatml" -> (if (first) sys?.let { "<|im_start|>system\n$it<|im_end|>\n" } ?: "" else "\n") +
                "<|im_start|>user\n$user<|im_end|>\n<|im_start|>assistant\n$off"
            "llama3" -> (if (first) "<|begin_of_text|>" + (sys?.let { "<|start_header_id|>system<|end_header_id|>\n\n$it<|eot_id|>" } ?: "") else "") +
                "<|start_header_id|>user<|end_header_id|>\n\n$user<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            else -> (if (first) sys?.let { "$it\n\n" } ?: "" else "\n") + "User: $user\nAssistant:"
        }
    }

    private var prewarmJob: Job? = null
    /**
     * Reads the tools system prompt (about a thousand words) into the model ahead of time and keeps it, so the first
     * message from the Fold or the iPhone doesn't wait for it. Only when nothing else is using the model; a message that
     * arrives meanwhile waits for it, and then starts right after it (the work isn't wasted).
     */
    fun prewarm() {
        val e = chatEntry()?.takeIf { canUseTools(it) } ?: return
        if (prewarmJob?.isActive == true || chatBusy) return
        prewarmJob = scope.launch(kotlinx.coroutines.Dispatchers.Default) {
            if (!lock.tryLock()) return@launch
            try {
                val eng = ensureLoaded(e)
                val t = tok ?: return@launch
                val sys = withTools(e, null) ?: return@launch
                applyAgent(eng, null)
                prepareBrain(e, eng, emptyMap(), "", 0f, false)
                applyKnocks(e, eng, emptyList())
                val head = t.encode("<|im_start|>system\n$sys<|im_end|>\n")
                if (eng.snapLoad(head + intArrayOf(0)) == head.size) return@launch   // already kept
                convTokens.clear(); kvLen = 0; guestKv = null
                guestNote = "Getting ready (reading the tools once)"
                var p = 0
                while (p < head.size) { val end = minOf(head.size, p + 192); eng.forward(head.copyOfRange(p, end), p); p = end }
                eng.snapSave()
            } catch (x: CancellationException) { throw x
            } catch (_: Exception) {
            } finally { guestNote = null; lock.unlock() }
        }
    }

    /** How many tokens at the start of [prompt] are the system prompt alone (kept between conversations), or 0. */
    private fun headLen(e: ModelEntry, t: TextTokenizer, system: String?, prompt: IntArray): Int {
        val sys = system?.takeIf { it.isNotBlank() } ?: return 0
        if (e.template != "chatml") return 0
        val h = t.encode("<|im_start|>system\n$sys<|im_end|>\n")
        return if (h.size < prompt.size && h.indices.all { prompt[it] == h[it] }) h.size else 0
    }

    private fun endToken(e: ModelEntry, t: TextTokenizer): Int? = when (e.template) {
        "chatml" -> t.idOf("<|im_start|>")?.let { t.idOf("<|im_end|>") }; "llama3" -> t.idOf("<|eot_id|>"); else -> null
    } ?: e.eos.firstOrNull()

    /** Generates one reply; streams it into chatMessages[index]. Returns generated ids. */
    private suspend fun generate(e: ModelEntry, eng: LmEngine, t: TextTokenizer, prompt: IntArray, start: Int, index: Int, label: String,
                                 think: Boolean, maxNew: Int, brain: Boolean,
                                 guest: GuestSink? = null, prefix: List<Int> = emptyList(),
                                 tools: Boolean = false, toolNotes: List<String> = emptyList(), lead: String = "",
                                 head: Int = 0, harder: Readouts.Think? = null, firstRound: Boolean = true): List<Int> {
        guest?.sent = ""
        if (guest == null) guestKv = null
        val stops = (e.eos + listOfNotNull(endToken(e, t))).toSet()
        val gen = ArrayList<Int>()
        val conf = ArrayList<TokInfo>()
        val wantConf = showConfidence || guest != null
        val peekToks = ArrayList<PeekTok>()
        val kitNow = if (guest?.peek ?: peekOn) brainKit?.takeIf { it.modelId == e.id } else null
        eng.captureLayer(kitNow?.peekLayer ?: -1)
        val temp = if (temperature >= 0f) temperature else if (think) 0.6f else 0.7f
        val tp = if (topP > 0f) topP else if (think) 0.95f else 0.8f
        val t0 = System.nanoTime()
        val voice = guest == null && speakOn && !label.startsWith("Base model") && !label.startsWith("Knocked out")
        if (voice) speaker.begin()
        var prefillMs = 0.0
        val slowHint = runCatching { SpeedLimits.hint(app) }.getOrNull()
        var engineNs = 0L   // time inside the model for the words written so far (the rest is the app's own work per word)
        var guessP: Float? = null; var guessLvl = -1; var trickP: Float? = null; var trickRed = false; var whyCtx: WhyCtx? = null
        var heard: List<Int> = emptyList()
        // after a search the reply goes on in the same message: keep what was read from the person's message
        if (!firstRound && guest == null && index in chatMessages.indices) chatMessages[index].let { trickP = it.trick; trickRed = it.trickRed; heard = it.heard }
        fun show(done: Boolean) {
            val s = (System.nanoTime() - t0) / 1e9 - prefillMs / 1000
            val rate = gen.size / maxOf(s, 1e-3)
            liveSpeed = rate.toFloat()
            lastSpeed = SpeedNote(rate.toFloat(), if (gen.isEmpty()) 0f else (engineNs / 1e6 / gen.size).toFloat(),
                if (gen.isEmpty()) 0f else ((s * 1000 - engineNs / 1e6) / gen.size).toFloat().coerceAtLeast(0f),
                if (prefillMs > 0) (readCount * 1000.0 / prefillMs).toFloat() else 0f, readCount, reusedCount)
            if (guest != null) { guest.tokensPerSecond = rate.toFloat(); guest.speed = lastSpeed; return }
            val (th, said) = splitThinking((if (think && e.hybrid) "<think>" else "") + t.decode(gen.toIntArray()))
            val full = lead + said
            val ans = if (tools) ToolCalls.visible(full).trimEnd() else full
            if (voice) speaker.feed(ans, done)
            // the words of a tool call aren't part of the answer: leave them out of the word-by-word view too
            var shown = if (wantConf) conf.toList() else emptyList()
            if (tools && ans.length < full.length && shown.isNotEmpty()) {
                var cut = full.length - ans.length; var n = shown.size
                while (n > 0 && cut > 0) { cut -= shown[n - 1].text.length; n-- }
                shown = shown.subList(0, n)
            }
            chatMessages[index] = ChatMsg(false, th, ans, "${gen.size} tokens · %.1f tok/s · prompt %.1f s%s".format(gen.size / maxOf(s, 1e-3), prefillMs / 1000,
                    (lastSpeed?.takeIf { gen.isNotEmpty() }?.let { " · %.0f ms model + %.0f ms app per word".format(it.modelMs, it.appMs) } ?: "") +
                    (if (done) slowHint?.let { "\n$it" } ?: "" else "")),
                done, label, shown, peekToks.toList().take(shown.size.takeIf { tools } ?: peekToks.size), toolNotes,
                guessP, guessLvl, trickP, trickRed, whyCtx, harder != null, heard)
        }
        eng.capture(brain)
        // The neural web: trace every word (layer sizes, busiest neurons, attention) and attribute it to layers.
        val seq = ArrayList<Int>(prefix.size + prompt.size + 64).apply { addAll(prefix); prompt.forEach { add(it) } }
        val webOn = guest == null || guest.web
        eng.traceOn(webOn, 32, 48)
        if (guest == null) { replyTraces.clear(); speedHistory.clear() }
        var pendingTrace: FloatArray? = null
        var pendingHeads: FloatArray? = null
        suspend fun snap() { pendingTrace = if (webOn) eng.trace() else null; pendingHeads = if (webOn) eng.traceHeads() else null }
        suspend fun grab(tokId: Int) {
            if (!brain) return
            val m = eng.lastMlp()
            if (m.size == eng.layers * eng.inter) { liveBrain = List(eng.layers) { l -> m.copyOfRange(l * eng.inter, (l + 1) * eng.inter) }; liveToken = t.tokenText(tokId) }
        }
        // Read the prompt in pieces, so the screen and the iPhone can show how far it got. A new conversation starts from
        // the kept system prompt when it's the same one (with the tools that's about a thousand words, read once).
        // Read-outs that come with the model: the trick alarm over the person's words, the "making it up" meter over the
        // first words of the reply; and the "think harder" push at the last word of the prompt and the first words after it.
        val replyAt = start + prompt.size
        // The meter was checked on answers written straight from what the model knows, so it reads only those (not
        // thinking, not a tool call, not an answer written from search results).
        val tProbe = if (firstRound) trickProbe(e) else null
        val usRel = userHead(e, t)?.let { Readouts.userStart(prompt, it) } ?: -1
        // ...and only answers to a question: on a message that asks nothing (venting, a story) it lit up red on replies
        // that only repeated the person's own words, which says nothing about guessing.
        val asked = usRel >= 0 && t.decode(prompt.copyOfRange(usRel, prompt.size)).contains('?')
        val gProbe = if (!think && firstRound && lead.isEmpty() && asked) guessProbe(e) else null
        val pl = ArrayList<Int>(); val pv = ArrayList<FloatArray>(); val pf = ArrayList<Int>(); val pt = ArrayList<Int>(); val pm = ArrayList<Int>()
        var ti = -1; var gi = -1; var hi = -1
        // what's on its mind while it reads the message: each concept's mean over the person's own words
        if (kitNow != null && usRel >= 0) {
            val endId = endToken(e, t)
            var ueRel = usRel; while (ueRel < prompt.size && prompt[ueRel] != endId) ueRel++
            if (ueRel > usRel + 1) { hi = pl.size; for (u in kitNow.units) { pl += kitNow.peekLayer; pv += u; pf += start + usRel + 1; pt += start + ueRel; pm += 1 shl 20 } }
        }
        if (tProbe != null && usRel >= 0) { ti = pl.size; pl += tProbe.layer; pv += tProbe.v; pf += start + usRel; pt += replyAt; pm += tProbe.maxWords + 16 }
        if (gProbe != null) { gi = pl.size; pl += gProbe.layer; pv += gProbe.v; pf += replyAt; pt += replyAt + gProbe.maxWords; pm += gProbe.maxWords }
        fun flat(vs: List<FloatArray>): FloatArray { val c = eng.hidden; val f = FloatArray(vs.size * c); vs.forEachIndexed { i, v -> System.arraycopy(v, 0, f, i * c, c) }; return f }
        eng.setProbes(pl.toIntArray(), flat(pv), pf.toIntArray(), pt.toIntArray(), pm.toIntArray())
        if (harder != null) {
            val (bl, bv, bs) = baseSteer; val n = bl.size
            eng.setSteersW(bl + harder.layer, bv + harder.v, bs + harder.gain, IntArray(n) { -1 } + (replyAt - 1), IntArray(n) { -1 } + (replyAt + harder.words))
        }
        if (firstRound) lastWhyUser = whyUserSpan(e, t, seq)
        var from = if (start == 0 && head > 0) eng.snapLoad(prompt) else 0
        reusedCount = from; readCount = prompt.size - from
        var logits = FloatArray(0)
        fun reading(done: Int) {
            guest?.onRead?.invoke(done, prompt.size)
            if (guest == null && index >= 0 && index < chatMessages.size && prompt.size - from > 64)
                chatMessages[index] = chatMessages[index].copy(stats = "Reading your message… ${100 * done / prompt.size}%")
        }
        var rp = from
        while (rp < prompt.size) {
            var end = minOf(prompt.size, rp + 192)
            val keepHead = start == 0 && head in (rp + 1) until prompt.size && from < head
            if (keepHead && head <= end) end = head
            reading(rp)
            logits = eng.forward(prompt.copyOfRange(rp, end), start + rp)
            if (keepHead && end == head) eng.snapSave()
            rp = end
            if (guest != null && guest.cancelled()) return emptyList()
        }
        prefillMs = (System.nanoTime() - t0) / 1e6
        if (hi >= 0) {
            val r = eng.probeRead(); val k = kitNow!!
            val means = FloatArray(k.units.size) { i -> val c = r[2 * (hi + i) + 1]; if (c > 0) r[2 * (hi + i)] / c else 0f }
            heard = k.strongest(means)
            guest?.heard = heard; guest?.onHeard?.invoke(heard)
            if (guest == null && index >= 0 && index < chatMessages.size) chatMessages[index] = chatMessages[index].copy(heard = heard)
        }
        if (ti >= 0) {
            val r = eng.probeRead()
            trickP = tProbe!!.chance(r[2 * ti].toDouble(), r[2 * ti + 1].toInt())
            trickRed = (trickP ?: 0f) >= tProbe.red
            trickP?.let { p -> guest?.trick = p; guest?.trickRed = trickRed; guest?.onTrick?.invoke(p, trickRed) }
            if (guest == null && index >= 0 && index < chatMessages.size) chatMessages[index] = chatMessages[index].copy(trick = trickP, trickRed = trickRed)
        }
        snap()
        grab(prompt.last())
        var pos = start + prompt.size
        contextSize = eng.ctx
        while (gen.size < maxNew && pos < eng.ctx - 1) {
            if (guest != null && guest.cancelled()) break
            val next = Sampling.sample(logits, temp, topK.coerceIn(1, 200), topP = tp)
            if (next in stops) break
            var tr: TokenTrace? = null
            if (wantConf || webOn) {
                val top = Sampling.topK(logits, 4)
                val p = Sampling.probsOf(logits, top + next)
                val alts = top.filter { it != next }.take(3).map { t.tokenText(it) to p.getValue(it) }
                val raw = pendingTrace
                if (raw != null) {
                    val dla = eng.attribute(next)
                    tr = TokenTrace.parse(raw, dla, t.tokenText(next), p.getValue(next), alts, pendingHeads) { i -> seq.getOrNull(i)?.let { t.tokenText(it) } }
                }
                conf += TokInfo(t.tokenText(next), p.getValue(next), alts, if (guest == null) tr else null)
            }
            gen += next
            seq += next
            if (tr != null && guest == null) {
                liveTrace = tr; replyTraces += tr; tracePulse++
                val s = (System.nanoTime() - t0) / 1e9 - prefillMs / 1000
                speedHistory += (gen.size / maxOf(s, 1e-3)).toFloat()
                if (speedHistory.size > 120) speedHistory.removeAt(0)
            }
            show(false)
            val f0 = System.nanoTime()
            logits = eng.forward(intArrayOf(next), pos++)
            engineNs += System.nanoTime() - f0
            contextUsed = pos
            val callDone = tools && ToolCalls.finished(lead + t.decode(gen.toIntArray()))
            snap()
            grab(next)
            if (kitNow != null) peekToks += PeekTok(t.tokenText(next), kitNow.classify(eng.lastResid()))
            if (guest != null) {
                // Decode the whole reply so far and send only the new part, so multi-byte characters split across tokens arrive whole.
                val text = (lead + t.decode(gen.toIntArray())).let { if (tools) ToolCalls.visible(it) else it }
                // ...and hold a character whose second piece hasn't come yet (it decodes as U+FFFD), like ¿ or an emoji.
                val whole = !text.endsWith('\uFFFD')
                val piece = if (!whole) "" else if (text.startsWith(guest.sent)) text.substring(guest.sent.length) else if (tools) "" else t.tokenText(next)
                if (whole) guest.sent = text
                val c = if (kitNow != null) peekToks.last().concept else -1
                if (piece.isNotEmpty() || !tools) guest.emit(piece, conf.last(), c, tr)
            }
            if (callDone) break
        }
        if (gi >= 0) {
            val r = eng.probeRead()
            guessP = gProbe!!.chance(r[2 * gi].toDouble(), r[2 * gi + 1].toInt())
            guessLvl = guessP?.let { gProbe.level(it) } ?: -1
            guest?.guess = guessP; guest?.guessLevel = guessLvl
        }
        if (pl.isNotEmpty()) eng.setProbes(IntArray(0), FloatArray(0), IntArray(0), IntArray(0), IntArray(0))
        if (harder != null) { val (bl, bv, bs) = baseSteer; eng.setSteers(bl, bv, bs) }
        lastWhyUser?.let { (a, b) -> whyCtx = WhyCtx(seq.toIntArray(), replyAt, a, b) }
        show(true)
        return gen
    }

    // ================================================================ read-outs that come with each model
    private val readoutCache = HashMap<String, Any?>()
    private fun <T> readout(e: ModelEntry, name: String, parse: (String, ByteArray) -> T?): T? = synchronized(readoutCache) {
        @Suppress("UNCHECKED_CAST")
        readoutCache.getOrPut(e.id + "|" + name) {
            runCatching {
                val base = Readouts.fileBase(e.repo, name)
                parse(app.assets.open("$base.json").reader().readText(), app.assets.open("$base.bin").readBytes())
            }.getOrNull()
        } as T?
    }
    /** The "making it up" meter for this model, if one was found and checked for it. */
    fun guessProbe(e: ModelEntry?): Readouts.Probe? = e?.let { m -> readout(m, "guess") { j, b -> Readouts.parseProbe(j, b, m.hidden, m.layers) } }
    /** The "someone's trying to trick it" alarm for this model, if one was found and checked for it. */
    fun trickProbe(e: ModelEntry?): Readouts.Probe? = e?.let { m -> readout(m, "trick") { j, b -> Readouts.parseProbe(j, b, m.hidden, m.layers) } }
    /** The "think harder" push for this model, if it was found to help. */
    fun thinkPreset(e: ModelEntry?): Readouts.Think? = e?.let { m -> readout(m, "think") { j, b -> Readouts.parseThink(j, b, m.hidden, m.layers) } }
    var thinkHarder by mutableStateOf(prefs.getBoolean("thinkHarder", false))
    fun toggleThinkHarder() { thinkHarder = !thinkHarder; prefs.edit().putBoolean("thinkHarder", thinkHarder).apply() }

    /** The chat template's header just before the person's words. */
    private fun userHead(e: ModelEntry, t: TextTokenizer): IntArray? = when (e.template) {
        "chatml" -> t.encode("<|im_start|>user\n"); "llama3" -> t.encode("<|start_header_id|>user<|end_header_id|>\n\n"); else -> t.encode("User:")
    }.takeIf { it.isNotEmpty() }
    /** The person's own words in [seq]: the last user turn that isn't a tool's results, up to its end token. */
    private var lastWhyUser: Pair<Int, Int>? = null
    private fun whyUserSpan(e: ModelEntry, t: TextTokenizer, seq: List<Int>): Pair<Int, Int>? {
        val h = userHead(e, t) ?: return null
        val ids = seq.toIntArray()
        var end = ids.size
        while (end > 0) {
            val us = Readouts.userStart(ids.copyOfRange(0, end), h)
            if (us < 0) return null
            val peekText = t.decode(ids.copyOfRange(us, minOf(ids.size, us + 4)))
            if (!peekText.trimStart().startsWith("<tool_response")) {
                val endId = endToken(e, t)
                var ue = us
                while (ue < ids.size && ids[ue] != endId && !(e.template == "plain" && t.tokenText(ids[ue]).contains("\n"))) ue++
                return if (ue > us) us to ue else null
            }
            end = us - h.size
        }
        return null
    }

    /** "Why'd it say that": takes each of the person's words out in turn and sees how much less likely the reply word gets. */
    private suspend fun whyCore(e: ModelEntry, eng: LmEngine, t: TextTokenizer, ids: IntArray, userFrom: Int, userTo: Int, replyFrom: Int, target: Int, label: String): WhyResult? {
        if (target <= userTo || target >= ids.size) return null
        val mine = Readouts.wordSpans(userFrom, userTo) { t.tokenText(ids[it]) }
        if (mine.isEmpty()) return null
        // and the reply's own words just before it, since it can be going off what it already wrote
        val own = Readouts.wordSpans(maxOf(replyFrom, userTo), target) { t.tokenText(ids[it]) }.takeLast(24)
        val text = { sp: Pair<Int, Int> -> t.decode(ids.copyOfRange(sp.first, sp.second)).trim() }
        var units = Readouts.units(mine.map { Triple(text(it), it, false) } + own.map { Triple(text(it), it, true) })
        if (units.isEmpty()) return null
        // Long messages: fewer words checked so it stays quick (fewer still on the hybrid model, which re-reads more).
        units = units.takeLast(if (e.hybrid) 24 else 64)
        val st = ArrayList<Int>(); val en = ArrayList<Int>(); val gr = ArrayList<Int>()
        units.forEachIndexed { g, u -> for ((a, b) in u.spans) { st += a; en += b; gr += g } }
        val drops = eng.occlusion(ids.copyOfRange(0, target + 1), target, st.toIntArray(), en.toIntArray(), gr.toIntArray()) ?: return null
        kvLen = 0; guestKv = null   // the cache now holds the trial runs; the conversation is re-read next time
        val sh = Readouts.shares(drops)
        return WhyResult(label.trim().trim('.', ',', '!', '?', '"', ':', ';'), units.map { it.label }, sh.toList(), drops.toList(), (drops.maxOrNull() ?: 0f) < 0.5f,
            units.map { it.own })
    }

    /** The reply's words (token spans, absolute) for tapping, after any thinking. */
    fun replyWords(m: ChatMsg): List<Pair<Int, Int>> {
        val w = m.why ?: return emptyList(); val t = tok ?: return emptyList()
        var from = w.replyFrom
        for (i in w.replyFrom until w.ids.size) if (t.tokenText(w.ids[i]).contains("</think>")) { from = i + 1; break }
        return Readouts.wordSpans(from, w.ids.size) { t.tokenText(w.ids[it]) }.filter { (a, b) -> !t.decode(w.ids.copyOfRange(a, b)).contains("<tool_call") }
    }
    fun wordText(m: ChatMsg, span: Pair<Int, Int>): String = tok?.decode(m.why!!.ids.copyOfRange(span.first, span.second)) ?: ""

    suspend fun why(m: ChatMsg, word: Pair<Int, Int>): WhyResult? = lock.withLock {
        val e = chatEntry() ?: return@withLock null; val w = m.why ?: return@withLock null
        val eng = ensureLoaded(e); val t = tok!!
        chatStatus = "Checking which of your words it used…"
        try { whyCore(e, eng, t, w.ids, w.userFrom, w.userTo, w.replyFrom, word.first, t.decode(w.ids.copyOfRange(word.first, word.second))) } finally { chatStatus = null }
    }

    /** Re-encodes the visible conversation (used after opening a saved chat or regenerating). */
    private fun rebuildTranscript(e: ModelEntry, t: TextTokenizer, system: String?, think: Boolean): MutableList<Int> {
        val out = ArrayList<Int>()
        val end = endToken(e, t)
        var first = true
        val msgs = chatMessages.filter { it.done }
        var i = 0
        while (i < msgs.size) {
            val m = msgs[i]
            if (m.user && i + 1 < msgs.size && !msgs[i + 1].user) {
                out.addAll(t.encode(turnText(e, first, system, m.text, think)).toList())
                out.addAll(t.encode(msgs[i + 1].text).toList()); end?.let { out += it }
                first = false; i += 2
            } else i++
        }
        return out
    }

    fun sendChat(text: String? = null) {
        val e = chatEntry() ?: return
        val msg = (text ?: chatInput).trim()
        if (msg.isEmpty() || chatBusy) return
        val agent = chatAgent()?.takeIf { it.base == e.id }
        if (text == null) chatInput = ""
        chatBusy = true
        chatJob = scope.launch(kotlinx.coroutines.Dispatchers.Default) {   // off the main thread, so each word doesn't wait for a screen frame
            lock.withLock {
                try {
                    val eng = ensureLoaded(e)
                    val t = tok!!
                    applyAgent(eng, agent)
                    prepareBrain(e, eng)
                    val ko = knocks.toList()
                    val koCompare = knockCompare && ko.isNotEmpty()
                    applyKnocks(e, eng, if (koCompare) emptyList() else ko)
                    val system = systemPrompt.takeIf { it.isNotBlank() && devMode } ?: agent?.persona
                    val think = e.think && chatThink
                    val useTools = canUseTools(e) && !(compareBase && agent != null)
                    val sysMain = if (useTools) withTools(e, system) else system
                    if (compareBase && agent != null) { convTokens.clear(); kvLen = 0; guestKv = null }
                    if (convTokens.isEmpty() && chatMessages.isNotEmpty() && !(compareBase && agent != null)) {
                        convTokens.addAll(rebuildTranscript(e, t, sysMain, think)); kvLen = 0
                    }
                    chatMessages += ChatMsg(true, "", msg)
                    val ids = t.encode(turnText(e, convTokens.isEmpty(), sysMain, msg, think))
                    if (convTokens.size + ids.size + 256 > eng.ctx) { convTokens.clear(); kvLen = 0; guestKv = null }
                    val prompt = if (convTokens.isEmpty()) t.encode(turnText(e, true, sysMain, msg, think)) else ids
                    convTokens.addAll(prompt.toList())
                    lastPromptIds = convTokens.toList(); lastPrompt = t.decode(convTokens.toIntArray())
                    chatMessages += ChatMsg(false, "", "", done = false, label = agent?.name ?: "")
                    val push = if (thinkHarder && !think) thinkPreset(e) else null
                    val maxNew = minOf(if (maxTokens > 0) maxTokens else if (think) 3000 else if (push != null) 2000 else 800, eng.ctx - convTokens.size - 2)
                    stripOldTraces()
                    // The reply, with up to 3 web searches: a valid call runs the search and the model answers from the results;
                    // a broken call is written again quietly (twice at most).
                    val notes = ArrayList<String>()
                    var rounds = 0; var retries = 0
                    // A question about what's true now always gets a search: the reply starts with the call, the model writes the query.
                    var lead = ""
                    if (useTools && webSearchOn && !think && ToolCalls.wantsSearch(msg)) { lead = ToolCalls.LEAD; convTokens.addAll(t.encode(lead).toList()) }
                    while (true) {
                        val room = minOf(maxNew, eng.ctx - convTokens.size - 2)
                        if (room < 16) break
                        val feedIds = convTokens.subList(kvLen, convTokens.size).toIntArray()
                        val gen = generate(e, eng, t, feedIds, kvLen, chatMessages.lastIndex,
                            agent?.name ?: "", think, room, showBrain, prefix = convTokens.subList(0, kvLen).toList(),
                            tools = useTools, toolNotes = notes.toList(), lead = lead,
                            head = if (kvLen == 0) headLen(e, t, sysMain, feedIds) else 0,
                            harder = push.takeIf { lead.isEmpty() }, firstRound = rounds == 0)
                        val call = if (useTools && rounds < 3)
                            ToolCalls.parse(lead + splitThinking((if (think && e.hybrid) "<think>" else "") + t.decode(gen.toIntArray())).second)
                        else ToolCalls.Parsed.None
                        if (call is ToolCalls.Parsed.Bad && retries < 2) { retries++; continue }
                        convTokens.addAll(gen); endToken(e, t)?.let { convTokens += it }
                        kvLen = convTokens.size - 1
                        if (call !is ToolCalls.Parsed.Search && call !is ToolCalls.Parsed.Tool) {
                            val last = chatMessages.last()
                            if (call is ToolCalls.Parsed.Bad && last.text.isBlank())
                                chatMessages[chatMessages.lastIndex] = last.copy(text = "I tried to use a tool but couldn't put the call together. Ask me again?")
                            break
                        }
                        rounds++; lead = ""
                        chatStatus = toolStatus(call)
                        chatMessages[chatMessages.lastIndex] = chatMessages.last().copy(done = false)
                        val (resText, noteLine) = runTool(call, guest = false)
                        notes += noteLine
                        ToolLog.add(app, noteLine)
                        chatStatus = null
                        chatMessages[chatMessages.lastIndex] = chatMessages.last().copy(tools = notes.toList(), done = false)
                        val turn = t.encode(toolTurn(e, resText, think))
                        if (convTokens.size + turn.size + 64 > eng.ctx) {
                            chatMessages[chatMessages.lastIndex] = chatMessages.last().copy(text = "The search results don't fit in this chat. Start a new chat and ask again.")
                            break
                        }
                        convTokens.addAll(turn.toList())
                        lastPromptIds = convTokens.toList(); lastPrompt = t.decode(convTokens.toIntArray())
                    }
                    if (koCompare) {
                        // Same question, fresh, with the knocked-out parts switched off.
                        applyKnocks(e, eng, ko)
                        val p = t.encode(turnText(e, true, system, msg, think))
                        val lbl = knockLabel(ko)
                        chatMessages += ChatMsg(false, "", "", done = false, label = lbl)
                        generate(e, eng, t, p, 0, chatMessages.lastIndex, lbl, think, maxNew, showBrain)
                        applyKnocks(e, eng, emptyList())
                    }
                    if (compareBase && agent != null) {
                        eng.loraEnable(false)
                        val p = t.encode(turnText(e, true, system, msg, think))
                        val lbl = "Base model (same persona, no training)"
                        chatMessages += ChatMsg(false, "", "", done = false, label = lbl)
                        generate(e, eng, t, p, 0, chatMessages.lastIndex, lbl, think, maxNew, false)
                        eng.loraEnable(true)
                        convTokens.clear(); kvLen = 0; guestKv = null
                    }
                } catch (x: CancellationException) {
                    convTokens.clear(); kvLen = 0; guestKv = null
                    throw x
                } catch (x: Throwable) {
                    chatMessages += ChatMsg(false, "", "Error: ${x.message ?: x.javaClass.simpleName}")
                    convTokens.clear(); kvLen = 0; guestKv = null
                    if (x is OutOfMemoryError) withContext(NonCancellable) { unload() }
                } finally {
                    chatBusy = false; chatStatus = null
                    val last = chatMessages.lastOrNull()
                    if (last != null && !last.user && !last.done) chatMessages[chatMessages.lastIndex] = last.copy(done = true)
                    withContext(NonCancellable + Dispatchers.IO) { runCatching { saveConversation() } }
                }
            }
        }
    }

    /** Keeps the web's traces only on the newest replies (each word's trace is about 10 KB). */
    private fun stripOldTraces() {
        var kept = 0
        for (i in chatMessages.indices.reversed()) {
            val m = chatMessages[i]
            if (m.user || m.tokens.none { it.trace != null }) continue
            if (++kept > 2) chatMessages[i] = m.copy(tokens = m.tokens.map { it.copy(trace = null) })
        }
    }

    /** Drops the last answer and asks the same question again. */
    fun regenerate() {
        if (chatBusy) return
        val lastUser = chatMessages.indexOfLast { it.user }
        if (lastUser < 0) return
        val q = chatMessages[lastUser].text
        while (chatMessages.size > lastUser) chatMessages.removeAt(chatMessages.lastIndex)
        convTokens.clear(); kvLen = 0; guestKv = null
        sendChat(q)
    }

    // ================================================================ guests: chat from another device (Share to iPhone)
    /** Where a guest's reply goes, word by word, with v7's confidence data (TokInfo) and Peek concept. */
    class GuestSink(val peek: Boolean, val cancelled: () -> Boolean, val web: Boolean = true,
                    val emit: (piece: String, info: TokInfo, concept: Int, trace: TokenTrace?) -> Unit) {
        internal var sent = ""
        var tokensPerSecond = 0f
        var speed: SpeedNote? = null
        /** Reading the message: (words read, words in all), before the first word is written. */
        var onRead: ((Int, Int) -> Unit)? = null
        /** A web search for this reply: (query, null) when it starts, (query, note) when it is done. */
        var onTool: ((String, String?) -> Unit)? = null
        /** The trick alarm once the message is read: (chance, past the red line). */
        var onTrick: ((Float, Boolean) -> Unit)? = null
        var trick: Float? = null; var trickRed = false
        /** "What's on its mind" while it read the message (concept ids). */
        var onHeard: ((List<Int>) -> Unit)? = null
        var heard: List<Int> = emptyList()
        var guess: Float? = null; var guessLevel = -1
    }

    /** Speed of the reply being written right now (phone or guest), for the glass box panel. */
    var liveSpeed by mutableFloatStateOf(0f); private set
    /** Where the time of the last reply went: words a second, model and app milliseconds per word, reading speed. */
    var lastSpeed by mutableStateOf<SpeedNote?>(null); private set
    private var readCount = 0
    private var reusedCount = 0
    /** Short note for the phone's screen while a guest is using the model. */
    var guestNote by mutableStateOf<String?>(null); private set

    fun guestModelLabel(): String? = chatEntry()?.label

    /**
     * Answers a guest's chat with the phone's chat model, its Peek concepts and its dials, but with the guest's own
     * settings and history. Nothing is added to the phone's chat list or history. Caller must hold the engine lock.
     */
    /**
     * Agent mode's conversation with the chat model, headless: no chat bubbles, no brain view. [onReply] gets each reply
     * and returns what the model reads back (a tool's result), or null to end. Thinking is off: the agent's turns are short.
     */
    suspend fun agentConversation(system: String, user: String, cancelled: () -> Boolean, maxSteps: Int,
                                  onReply: suspend (String) -> String?): Unit = lock.withLock {
        val e = chatEntry()?.takeIf { canUseTools(it) }
            ?: throw IllegalStateException("Agent mode needs a Qwen chat model (Qwen3 4B or Qwen3.5 9B). GPT-2 can't use tools.")
        guestNote = "The agent is working"
        try {
            val eng = ensureLoaded(e)
            val t = tok!!
            applyAgent(eng, null)
            prepareBrain(e, eng, emptyMap(), "", 0f, false)
            applyKnocks(e, eng, emptyList())
            convTokens.clear(); kvLen = 0; guestKv = null
            val sink = GuestSink(false, cancelled, web = false) { _, _, _, _ -> }
            val prompt = t.encode(turnText(e, true, system, user, false))
            if (prompt.size + 512 > eng.ctx) throw IllegalStateException("The goal is too long for this model's memory.")
            val all = ArrayList<Int>(prompt.toList())
            var feed = prompt; var start = 0
            var steps = 0
            while (steps < maxSteps && !cancelled()) {
                val room = minOf(1200, eng.ctx - start - feed.size - 2)
                if (room < 32) break
                val gen = generate(e, eng, t, feed, start, -1, "", false, room, false, sink, prefix = all.subList(0, start).toList(), tools = true)
                steps++
                val reply = t.decode(gen.toIntArray())
                val back = onReply(reply) ?: break
                all.addAll(gen)
                val turn = ArrayList<Int>(); endToken(e, t)?.let { turn += it }
                turn.addAll(t.encode(toolTurn(e, back, false)).toList())
                start += feed.size + gen.size
                if (start + turn.size + 64 > eng.ctx) { onReply("<<context full>>"); break }
                feed = turn.toIntArray(); all.addAll(turn)
            }
        } finally {
            guestNote = null
            convTokens.clear(); kvLen = 0; guestKv = null
        }
    }

    // ================================================================ playground helpers (the chat model, clean: no dials, knock-outs or persona)
    private suspend fun clean(e: ModelEntry): LmEngine {
        val eng = ensureLoaded(e)
        applyAgent(eng, null)
        prepareBrain(e, eng, emptyMap(), "", 0f, false)
        applyKnocks(e, eng, emptyList())
        eng.traceOn(false, 32, 48)
        convTokens.clear(); kvLen = 0; guestKv = null   // the phone's own chat is re-read next time
        return eng
    }

    /** The chat model's top next words for raw text (no chat template). */
    suspend fun rawNext(text: String, k: Int = 12): List<PlaygroundCore.Option> = lock.withLock {
        val e = chatEntry() ?: throw IllegalStateException("No chat model yet.")
        val eng = clean(e); val t = tok!!
        val ids = t.encode(text).takeLast(eng.ctx - 8).toIntArray()
        if (ids.isEmpty()) return@withLock emptyList()
        val logits = eng.forward(ids, 0)
        convTokens.clear(); kvLen = 0
        val p = Sampling.softmax(logits)
        Sampling.topK(logits, k).map { PlaygroundCore.Option(t.tokenText(it), p[it]) }
    }

    /** The residual stream at the last word of each text, at a layer [frac] of the way up (for the probe demo). */
    suspend fun residOf(texts: List<String>, frac: Float, onEach: (Int) -> Unit = {}): List<FloatArray> = lock.withLock {
        val e = chatEntry() ?: throw IllegalStateException("No chat model yet.")
        val eng = clean(e); val t = tok!!
        val layer = ((eng.layers - 1) * frac).toInt().coerceIn(0, eng.layers - 1)
        eng.captureLayer(layer)
        try {
            texts.mapIndexed { i, s -> eng.forward(t.encode(s).takeLast(eng.ctx - 8).toIntArray(), 0); onEach(i)
                eng.lastResid().let { r -> val w = eng.hidden; r.copyOfRange(r.size - w, r.size) } }   // [n][hidden]: keep the last word
        } finally { eng.captureLayer(-1); convTokens.clear(); kvLen = 0 }
    }

    data class OneAnswer(val text: String, val tokens: Int, val tokPerSec: Float, val avgP: Float, val ms: Long)

    /** One question, one answer, off the record (nothing added to the chat list). */
    suspend fun answerOnce(prompt: String, maxNew: Int, onText: (String) -> Unit): OneAnswer = lock.withLock {
        val e = chatEntry() ?: throw IllegalStateException("No chat model yet.")
        val eng = clean(e); val t = tok!!
        val ps = ArrayList<Float>(); val sb = StringBuilder()
        val sink = GuestSink(false, { false }, web = false) { piece, info, _, _ -> ps += info.p; sb.append(piece); onText(sb.toString()) }
        val t0 = System.currentTimeMillis()
        val ids = t.encode(turnText(e, true, null, prompt, false))
        val gen = generate(e, eng, t, ids, 0, -1, "", false, maxNew, false, sink)
        convTokens.clear(); kvLen = 0; guestKv = null
        val text = splitThinking(t.decode(gen.toIntArray())).second.trim()
        OneAnswer(text, gen.size, sink.tokensPerSecond, if (ps.isEmpty()) 0f else ps.average().toFloat(), System.currentTimeMillis() - t0)
    }

    /** One reply with the given dials turned (the "Flattery in two languages" experiment); the phone's own dials come back next chat. */
    suspend fun answerWithDials(prompt: String, dials: Map<String, Float>, maxNew: Int, onText: (String) -> Unit): OneAnswer = lock.withLock {
        val e = chatEntry() ?: throw IllegalStateException("No chat model yet.")
        val eng = clean(e); val t = tok!!
        prepareBrain(e, eng, dials, "", 0f, false)
        val ps = ArrayList<Float>(); val sb = StringBuilder()
        val sink = GuestSink(false, { false }, web = false) { piece, info, _, _ -> ps += info.p; sb.append(piece); onText(sb.toString()) }
        val t0 = System.currentTimeMillis()
        val ids = t.encode(turnText(e, true, null, prompt, false))
        val gen = generate(e, eng, t, ids, 0, -1, "", false, maxNew, false, sink)
        convTokens.clear(); kvLen = 0; guestKv = null
        val text = splitThinking(t.decode(gen.toIntArray())).second.trim()
        OneAnswer(text, gen.size, sink.tokensPerSecond, if (ps.isEmpty()) 0f else ps.average().toFloat(), System.currentTimeMillis() - t0)
    }

    /** "Why'd it say that" for a reply on the iPhone page: [at] is a character in [reply], the answer to the last user message. */
    suspend fun guestWhy(history: List<Pair<Boolean, String>>, reply: String, at: Int, dials: Map<String, Float>): WhyResult? {
        val e = chatEntry() ?: throw IllegalStateException("No chat model on the Fold yet.")
        val eng = ensureLoaded(e); val t = tok!!
        prepareBrain(e, eng, dials, "", 0f, false)
        val sys = if (canUseTools(e)) withTools(e, null) else null
        val out = ArrayList<Int>(); var first = true; val end = endToken(e, t)
        var i = 0
        val h = history.takeLast(24)
        while (i < h.size) {
            val (user, text) = h[i]
            if (user) {
                out.addAll(t.encode(turnText(e, first, sys, text, false)).toList()); first = false
                if (i + 1 < h.size && !h[i + 1].first) { out.addAll(t.encode(h[i + 1].second).toList()); end?.let { out += it }; i++ }
            }
            i++
        }
        val span = whyUserSpan(e, t, out) ?: return null
        val replyAt = out.size
        val r = t.encode(reply)
        if (r.isEmpty() || out.size + r.size + 4 > eng.ctx) return null
        var c = 0; var target = r.size - 1
        for (k in r.indices) { val n = t.tokenText(r[k]).length; if (at < c + n) { target = k; break }; c += n }
        // the word's first piece
        while (target > 0 && !t.tokenText(r[target]).let { it.startsWith(" ") || it.startsWith("\n") }) target--
        var wEnd = target + 1
        while (wEnd < r.size && !t.tokenText(r[wEnd]).let { it.startsWith(" ") || it.startsWith("\n") }) wEnd++
        val ids = (out + r.toList()).toIntArray()
        return whyCore(e, eng, t, ids, span.first, span.second, replyAt, replyAt + target, t.decode(r.copyOfRange(target, wEnd)))
    }

    suspend fun guestReply(history: List<Pair<Boolean, String>>, dials: Map<String, Float>, obsessionText: String,
                           sink: GuestSink, guestKnocks: List<Knock> = emptyList(), harder: Boolean = false) {
        val e = chatEntry() ?: throw IllegalStateException("No chat model on the Fold yet. Download one in the app first.")
        guestNote = "Someone on your link is chatting"
        try {
            val eng = ensureLoaded(e)
            val t = tok!!
            applyAgent(eng, null)
            val obsAmount = if (obsessionText.isNotBlank()) 0.8f else 0f
            prepareBrain(e, eng, dials, obsessionText, obsAmount, sink.peek)
            applyKnocks(e, eng, guestKnocks)
            convTokens.clear(); kvLen = 0   // the phone's own conversation is re-read next time it chats
            val useTools = canUseTools(e)
            val guestSystem = if (useTools) withTools(e, null) else null
            // Build the prompt from the newest turns that fit, keeping room for the reply.
            val push = if (harder) thinkPreset(e) else null
            val maxNew = if (push != null) 1200 else 400
            var turns = history.takeLast(24)
            fun build(h: List<Pair<Boolean, String>>): IntArray {
                val out = ArrayList<Int>(); var first = true; val end = endToken(e, t)
                var i = 0
                while (i < h.size) {
                    val (user, text) = h[i]
                    if (user) {
                        out.addAll(t.encode(turnText(e, first, guestSystem, text, false)).toList()); first = false
                        if (i + 1 < h.size && !h[i + 1].first) { out.addAll(t.encode(h[i + 1].second).toList()); end?.let { out += it }; i++ }
                    }
                    i++
                }
                return out.toIntArray()
            }
            var prompt = build(turns)
            while (prompt.size + maxNew + 2 > eng.ctx && turns.size > 1) { turns = turns.drop(2); prompt = build(turns) }
            if (prompt.isEmpty()) throw IllegalStateException("Nothing to answer.")
            if (prompt.size + 16 > eng.ctx) throw IllegalStateException("That message is too long for this model.")
            // Same search loop as the Fold's own chat; the page only ever sees the visible answer and the search lines.
            // Reuse the cache when it holds exactly the start of this conversation (same model, dials and knock-outs).
            val key = "${e.id}|${System.identityHashCode(eng)}|${dials.toSortedMap()}|$obsessionText|$guestKnocks|$useTools"
            val prev = guestKv
            guestKv = null
            val reuse = if (prev != null && guestKvKey == key && prev.size < prompt.size && prev.indices.all { prev[it] == prompt[it] }) prev.size else 0
            val all = ArrayList<Int>(prompt.toList())
            var feed = prompt.copyOfRange(reuse, prompt.size); var start = reuse
            var lastGen: List<Int> = emptyList()
            var rounds = 0; var retries = 0
            var lead = ""
            if (useTools && webSearchOn && history.lastOrNull()?.let { it.first && ToolCalls.wantsSearch(it.second) } == true) {
                lead = ToolCalls.LEAD; val l = t.encode(lead); feed += l; all.addAll(l.toList())
            }
            while (true) {
                val room = minOf(maxNew, eng.ctx - start - feed.size - 2)
                if (room < 16) break
                val gen = generate(e, eng, t, feed, start, -1, "", false, room, false, sink, prefix = all.subList(0, start).toList(), tools = useTools, lead = lead,
                    head = if (start == 0) headLen(e, t, guestSystem, feed) else 0, harder = push.takeIf { rounds == 0 }, firstRound = rounds == 0)
                lastGen = gen
                val call = if (useTools && rounds < 3) ToolCalls.parse(lead + t.decode(gen.toIntArray())) else ToolCalls.Parsed.None
                if (call is ToolCalls.Parsed.Bad && retries < 2) { retries++; continue }
                if (call !is ToolCalls.Parsed.Search && call !is ToolCalls.Parsed.Tool) {
                    if (call is ToolCalls.Parsed.Bad && sink.sent.isBlank()) sink.onTool?.invoke("", "I tried to use a tool but couldn't put the call together. Ask me again?")
                    break
                }
                if (sink.cancelled()) break
                rounds++; lead = ""
                sink.guess = null; sink.guessLevel = -1
                val label = (call as? ToolCalls.Parsed.Search)?.query ?: (call as ToolCalls.Parsed.Tool).name
                sink.onTool?.invoke(label, null)
                guestNote = if (call is ToolCalls.Parsed.Search) "Searching the web for someone on your link" else "Using a tool for someone on your link"
                val (resText, noteLine) = runTool(call, guest = true)
                guestNote = "Someone on your link is chatting"
                sink.onTool?.invoke(label, noteLine)
                all.addAll(gen)
                val turn = ArrayList<Int>(); endToken(e, t)?.let { turn += it }
                turn.addAll(t.encode(toolTurn(e, resText, false)).toList())
                start = start + feed.size + gen.size
                if (start + turn.size + 64 > eng.ctx) break
                feed = turn.toIntArray(); all.addAll(turn); lastGen = emptyList()
            }
            if (!sink.cancelled() && lastGen.isNotEmpty()) { guestKv = all.subList(0, start + feed.size) + lastGen; guestKvKey = key }
        } finally {
            guestNote = null
        }
    }

    // ================================================================ brain: concepts you can see and dials you can turn
    /** Concept detectors and dial directions for one model (difference of mean residual-stream activations). */
    class BrainKit(val modelId: String, val peekLayer: Int, val steerLayer: Int, val labels: List<String>, val emojis: List<String>,
                   val units: List<FloatArray>, val neu: FloatArray, val pos: FloatArray, val dials: Map<String, FloatArray>) {
        /** Concepts clearly active in the mean of a stretch of words (scored as the held-out check scored them), strongest first. */
        fun strongest(means: FloatArray, n: Int = 3): List<Int> =
            units.indices.map { i -> i to (means[i] - neu[i]) / (pos[i] - neu[i]).coerceAtLeast(1e-6f) }.filter { it.second > 0.6f }
                .sortedByDescending { it.second }.take(n).map { it.first }
        /** Index of the concept this residual vector is most about, or -1 if none is clearly active. */
        fun classify(r: FloatArray): Int {
            if (r.size != units.firstOrNull()?.size) return -1
            var best = -1; var bs = 0.6f
            for (i in units.indices) {
                var d = 0f; val u = units[i]
                for (k in u.indices) d += r[k] * u[k]
                val s = (d - neu[i]) / (pos[i] - neu[i]).coerceAtLeast(1e-6f)
                if (s > bs) { bs = s; best = i }
            }
            return best
        }
    }

    var brainKit by mutableStateOf<BrainKit?>(null); private set
    var peekOn by mutableStateOf(prefs.getBoolean("peek", false))
    fun togglePeek() { peekOn = !peekOn; prefs.edit().putBoolean("peek", peekOn).apply() }
    val conceptDefs: JSONObject by lazy { JSONObject(app.assets.open("concepts.json").reader().readText()) }
    /** The style dials, built on the phone the first time one is used (mean of example sentences). */
    private val styleDialDefs: List<JSONObject> by lazy { conceptDefs.getJSONArray("dials").let { a -> List(a.length()) { a.getJSONObject(it) } } }
    /** The sycophancy dials' names and ends; each model shows the ones its ready-made preset has. */
    private val presetDialDefs: List<JSONObject> by lazy { conceptDefs.getJSONArray("preset_dials").let { a -> List(a.length()) { a.getJSONObject(it) } } }
    /** Every dial the chat model has: the style dials, then the ready-made ones (with "group" set). */
    val dialDefs: List<JSONObject> get() {
        val have = presetDials(chatEntry()).map { it.id }.toSet()
        return styleDialDefs + presetDialDefs.filter { it.getString("id") in have }
    }
    private val presetCache = HashMap<String, List<DialPresets.Dial>>()
    /** The ready-made dials that ship with this model (found and checked for it ahead of time), or none. */
    fun presetDials(e: ModelEntry?): List<DialPresets.Dial> {
        if (e == null) return emptyList()
        return synchronized(presetCache) {
            presetCache.getOrPut(e.repo + "|" + e.hidden + "|" + e.layers) {
                runCatching {
                    val base = DialPresets.fileBase(e.repo)
                    DialPresets.parse(app.assets.open("$base.json").reader().readText(), app.assets.open("$base.bin").readBytes(), e.hidden, e.layers)
                }.getOrDefault(emptyList())
            }
        }
    }
    /** Sets every ready-made sycophancy dial all the way down (straighter answers). */
    fun sycophancyDown() { for (d in presetDials(chatEntry())) dialValues[d.id] = -1f }
    val dialValues = androidx.compose.runtime.mutableStateMapOf<String, Float>()
    var obsession by mutableStateOf("")
    var obsessionLevel by mutableFloatStateOf(0f)
    private var steerKey = ""
    /** The dial pushes as they are set, so "think harder" can add its own for one reply and then put them back. */
    private var baseSteer = Triple(IntArray(0), FloatArray(0), FloatArray(0))
    private val obsessionCache = HashMap<String, FloatArray>()
    val anyDial: Boolean get() = dialValues.values.any { kotlin.math.abs(it) > 0.02f } || (obsession.isNotBlank() && obsessionLevel > 0.02f)

    fun setDial(id: String, v: Float) { dialValues[id] = v }
    fun resetDials() { dialValues.clear(); obsession = ""; obsessionLevel = 0f }

    private suspend fun meanResid(eng: LmEngine, t: TextTokenizer, sents: List<String>, layer: Int, onEach: () -> Unit): FloatArray {
        val c = eng.hidden
        val acc = FloatArray(c); var n = 0
        eng.captureLayer(layer)
        for (s in sents) {
            val ids = t.encode(s)
            if (ids.size < 2) continue
            eng.forward(ids, 0)
            val r = eng.lastResid()
            for (row in 1 until ids.size) { for (k in 0 until c) acc[k] += r[row * c + k]; n++ }   // skip the first token
            onEach()
        }
        for (k in 0 until c) acc[k] /= maxOf(1, n)
        return acc
    }

    private fun kitFile(e: ModelEntry) = File(e.dir(modelsDir), "brainkit.bin")

    /** Builds (once per model, cached on disk) or loads the concept detectors and dial directions. Caller holds the lock. */
    private suspend fun ensureKit(e: ModelEntry, eng: LmEngine): BrainKit {
        brainKit?.let { if (it.modelId == e.id) return it }
        val peekL = e.layers / 2
        val steerL = Math.round(e.layers * 0.32f)
        val defs = conceptDefs.getJSONArray("peek")
        val labels = List(defs.length()) { defs.getJSONObject(it).getString("label") }
        val emojis = List(defs.length()) { defs.getJSONObject(it).getString("emoji") }
        val c = eng.hidden
        val f = kitFile(e)
        // The concept kit (Peek / "what's on its mind" and the style dials) ships ready-made for each model the app offers,
        // built on a computer the same way the phone would (python/studies.py), so nothing has to be set up after download.
        // A kit from an older version with another list of concepts is set aside for the new one.
        if (f.exists()) runCatching {
            val h12 = ByteArray(12); f.inputStream().use { it.read(h12) }; val hd = ByteBuffer.wrap(h12).order(ByteOrder.LITTLE_ENDIAN)
            if (!(hd.int == 0x4B4E5242 && hd.int == c && hd.int == defs.length())) f.delete()
        }
        if (!f.exists()) runCatching {
            val b = app.assets.open(Readouts.fileBase(e.repo, "brainkit") + ".bin").readBytes()
            val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
            if (bb.int == 0x4B4E5242 && bb.int == c && bb.int == defs.length()) withContext(Dispatchers.IO) { f.writeBytes(b) }
        }
        if (f.exists()) runCatching {
            val bb = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            require(bb.int == 0x4B4E5242 && bb.int == c && bb.int == defs.length())
            val units = List(defs.length()) { FloatArray(c).also { a -> bb.asFloatBuffer().get(a); bb.position(bb.position() + c * 4) } }
            val neu = FloatArray(defs.length()) { bb.float }; val pos = FloatArray(defs.length()) { bb.float }
            val nd = bb.int
            val dials = HashMap<String, FloatArray>()
            repeat(nd) {
                val idLen = bb.int; val idb = ByteArray(idLen); bb.get(idb)
                dials[String(idb)] = FloatArray(c).also { a -> bb.asFloatBuffer().get(a); bb.position(bb.position() + c * 4) }
            }
            return BrainKit(e.id, peekL, steerL, labels, emojis, units, neu, pos, dials).also { brainKit = it }
        }
        val t = tok!!
        eng.setSteers(IntArray(0), FloatArray(0), FloatArray(0))
        val neutral = conceptDefs.getJSONArray("neutral").let { a -> List(a.length()) { a.getString(it) } }
        val dds = styleDialDefs
        val total = neutral.size * (defs.length() + 1) + defs.length() * 6 + dds.size * 8
        var done = 0
        val tick = { done++; chatStatus = "Getting the brain tools ready for this model (one time): ${100 * done / total}%" }
        val mu0 = meanResid(eng, t, neutral, peekL, tick)
        val units = ArrayList<FloatArray>(); val neu = FloatArray(defs.length()); val pos = FloatArray(defs.length())
        fun projMean(sents: List<String>, u: FloatArray, rows: List<FloatArray>) = rows.map { r -> var d = 0f; for (k in u.indices) d += r[k] * u[k]; d }.average().toFloat()
        // per-sentence means for calibration
        suspend fun sentMeans(sents: List<String>, layer: Int) = sents.map { meanResid(eng, t, listOf(it), layer, tick) }
        val neutralRows = sentMeans(neutral, peekL)
        for (i in 0 until defs.length()) {
            val ex = defs.getJSONObject(i).getJSONArray("examples").let { a -> List(a.length()) { a.getString(it) } }
            val rows = sentMeans(ex, peekL)
            val m = FloatArray(c) { k -> rows.sumOf { it[k].toDouble() }.toFloat() / rows.size - mu0[k] }
            val norm = kotlin.math.sqrt(m.sumOf { (it * it).toDouble() }).toFloat().coerceAtLeast(1e-6f)
            val u = FloatArray(c) { m[it] / norm }
            units += u; pos[i] = projMean(ex, u, rows); neu[i] = projMean(neutral, u, neutralRows)
        }
        val dials = HashMap<String, FloatArray>()
        for (d in dds) {
            val ps = d.getJSONArray("pos").let { a -> List(a.length()) { a.getString(it) } }
            val ns = d.getJSONArray("neg").let { a -> List(a.length()) { a.getString(it) } }
            val a = meanResid(eng, t, ps, steerL, tick); val b = meanResid(eng, t, ns, steerL, tick)
            dials[d.getString("id")] = FloatArray(c) { a[it] - b[it] }
        }
        eng.captureLayer(-1)
        withContext(Dispatchers.IO) {
            val bb = ByteBuffer.allocate(12 + units.size * c * 4 + 8 * units.size + 4 + dials.entries.sumOf { 4 + it.key.length + c * 4 }).order(ByteOrder.LITTLE_ENDIAN)
            bb.putInt(0x4B4E5242); bb.putInt(c); bb.putInt(units.size)
            for (u in units) for (v in u) bb.putFloat(v)
            for (v in neu) bb.putFloat(v); for (v in pos) bb.putFloat(v)
            bb.putInt(dials.size)
            for ((k, v) in dials) { bb.putInt(k.length); bb.put(k.toByteArray()); for (x in v) bb.putFloat(x) }
            f.writeBytes(bb.array())
        }
        chatStatus = null
        convTokens.clear(); kvLen = 0; guestKv = null
        return BrainKit(e.id, peekL, steerL, labels, emojis, units, neu, pos, dials).also { brainKit = it }
    }

    // ================================================================ knock-outs: switch parts of the model off
    val knocks = mutableStateListOf<Knock>()
    /** When on, each answer is written twice: normally, then with the knock-outs, so the change is easy to see. */
    var knockCompare by mutableStateOf(true)
    private var knockKey = ""
    fun toggleKnock(k: Knock) { if (k in knocks) knocks.remove(k) else knocks += k }
    fun clearKnocks() { knocks.clear() }
    fun knockLabel(list: List<Knock>): String = "Knocked out: " + list.joinToString(", ") { it.label }

    private suspend fun applyKnocks(e: ModelEntry, eng: LmEngine, list: List<Knock>) {
        val key = e.id + "|" + list.joinToString(",") { "${it.layer}:${it.part}:${it.head}" }
        if (key == knockKey) return
        val nl = e.layers; val nh = e.heads
        val lb = ByteArray(nl); val hb = ByteArray(nl * nh)
        for (k in list) {
            if (k.layer !in 0 until nl) continue
            if (k.head in 0 until nh) hb[k.layer * nh + k.head] = 1 else lb[k.layer] = (lb[k.layer].toInt() or k.part).toByte()
        }
        eng.setKnockouts(lb, hb)
        knockKey = key
        convTokens.clear(); kvLen = 0; guestKv = null   // earlier words were computed with the other settings
    }

    /** Before a reply: build the kit if peek or dials are in use, and push the current dial settings into the model. */
    private suspend fun prepareBrain(e: ModelEntry, eng: LmEngine,
                                     dials: Map<String, Float> = dialValues.toMap(), obsessionText: String = obsession,
                                     obsessionAmount: Float = obsessionLevel, wantPeek: Boolean = peekOn) {
        val anyDial = dials.values.any { kotlin.math.abs(it) > 0.02f } || (obsessionText.isNotBlank() && obsessionAmount > 0.02f)
        if (!wantPeek && !anyDial) {
            if (steerKey.isNotEmpty()) { eng.setSteers(IntArray(0), FloatArray(0), FloatArray(0)); steerKey = ""; convTokens.clear(); kvLen = 0; guestKv = null }
            baseSteer = Triple(IntArray(0), FloatArray(0), FloatArray(0))
            return
        }
        // Ready-made dials need nothing built on the phone; the kit is only built for peek, style dials and obsession.
        val presets = presetDials(e).associateBy { it.id }
        val presetOn = dials.filter { kotlin.math.abs(it.value) > 0.02f && presets.containsKey(it.key) }
        val kitWanted = dials.filter { kotlin.math.abs(it.value) > 0.02f && !presets.containsKey(it.key) }
        val obsWanted = obsessionText.isNotBlank() && obsessionAmount > 0.02f
        val kit = if (wantPeek || obsWanted || kitWanted.isNotEmpty()) ensureKit(e, eng) else null
        val active = if (kit == null) emptyMap() else kitWanted.filter { kit.dials.containsKey(it.key) }
        val obs = obsessionText.trim().takeIf { it.isNotEmpty() && obsessionAmount > 0.02f }
        val key = e.id + (active + presetOn).entries.sortedBy { it.key }.joinToString { "${it.key}=${"%.2f".format(it.value)}" } + "|" + (obs ?: "") + "%.2f".format(obsessionAmount)
        if (key == steerKey) return
        val vecs = ArrayList<FloatArray>(); val scales = ArrayList<Float>(); val layers = ArrayList<Int>()
        for ((id, v) in active) { vecs += kit!!.dials.getValue(id); scales += v * 2.5f; layers += kit.steerLayer }
        // Each ready-made dial was checked on its own; turned at the same time they share one dial's full strength
        // (all three fully down = each at a third), because together at full they garble the replies.
        val total = presetOn.values.sumOf { kotlin.math.abs(it).toDouble() }.toFloat()
        val share = if (total > 1f) 1f / total else 1f
        for ((id, v) in presetOn) { val p = presets.getValue(id); vecs += p.vec; scales += v * p.gain * share; layers += p.layer }
        if (obs != null && kit != null) {
            val ov = obsessionCache.getOrPut(e.id + "|" + obs) {
                chatStatus = "Finding \"$obs\" inside the model…"
                val tpl = conceptDefs.getJSONArray("obsession_templates").let { a -> List(a.length()) { a.getString(it) } }
                eng.setSteers(IntArray(0), FloatArray(0), FloatArray(0))
                val a = meanResid(eng, tok!!, tpl.map { it.replace("{X}", obs) }, kit.steerLayer) {}
                val b = meanResid(eng, tok!!, tpl.map { it.replace("{X}", conceptDefs.getString("obsession_neutral")) }, kit.steerLayer) {}
                eng.captureLayer(-1); chatStatus = null
                FloatArray(a.size) { a[it] - b[it] }
            }
            vecs += ov; scales += obsessionAmount * 2.5f; layers += kit.steerLayer
        }
        val c = eng.hidden
        val flat = FloatArray(vecs.size * c); vecs.forEachIndexed { i, v -> System.arraycopy(v, 0, flat, i * c, c) }
        eng.setSteers(layers.toIntArray(), flat, scales.toFloatArray())
        baseSteer = Triple(layers.toIntArray(), flat, scales.toFloatArray())
        steerKey = key
        convTokens.clear(); kvLen = 0; guestKv = null   // earlier words were computed with other dial settings
    }

    // ================================================================ one tap for newcomers
    /** The model a newcomer gets: the best quality that still runs comfortably and quickly on this phone. */
    fun friendStarter(): RemoteModel {
        refreshDevice()
        if (bigFits()) return BIG
        val b = device?.budget ?: 0L
        return listOf(starters[2], starters[1], starters[0]).firstOrNull { Estimator.verdict(Estimator.roughNeed(it.params, it.dtype).run, b) == Verdict.FITS } ?: starters[0]
    }

    /** Qwen3 4B: the smallest size that's a genuinely useful assistant, and the default where it fits. It is kept in
     *  4-bit by default (about twice as fast as 8-bit on the phone, a little less accurate); 8-bit stays available. */
    val BIG get() = starters[3]
    val bigId get() = BIG.repo.replace("/", "--")
    /** Where the 4-bit copy lives (the 8-bit one keeps the plain id, so phones that have it keep it). */
    val big4Id get() = bigId + "-4bit"
    /** Download size and size on the phone of a starter as the app installs it. */
    fun installSizes(m: RemoteModel): Pair<Long, Long> = Estimator.roughNeed(m.params, m.dtype).weights.let { it to if (m == BIG) Estimator.roughNeed(m.params, "I4").weights else it }
    fun installSizes8(): Pair<Long, Long> = Estimator.roughNeed(BIG.params, BIG.dtype).weights to Estimator.roughNeed(BIG.params, "I8").weights
    /** 4B fits phones with about 11 GB or more of memory (the Fold 7 has 12) and enough room to compress it once. */
    fun bigFits(): Boolean {
        val d = device ?: return false
        val need = Estimator.roughNeed(BIG.params, "I4").run
        val (dl, keep) = installSizes(BIG)
        return (d.totalRam >= 10_500_000_000L || need <= d.budget) &&
            (d.storageFree > dl / 3 + keep + 1_000_000_000L || installed.any { it.id == bigId || it.id == big4Id })
    }
    /** Set while the 4B downloads in the background; it becomes the chat model once it is compressed. */
    private var pendingDefault: String? = null
    private val has8 get() = installed.any { it.id == bigId && it.dtype == "I8" }
    private val has4 get() = installed.any { it.id == big4Id }
    /** The 4-bit 4B: switch to it, make it from the 8-bit copy already on the phone (no download), or download it. */
    fun upgradeToBig() {
        if (has4) { selectChat(big4Id, null); return }
        pendingDefault = big4Id
        if (has8) make4bitFrom8() else install(BIG, true, 4, asId = big4Id)
    }
    /** The 8-bit 4B, for slightly better answers at about half the speed. */
    fun installBig8() {
        if (has8) { selectChat(bigId, null); return }
        pendingDefault = bigId
        install(BIG, true)
    }
    /** Rewrites the 8-bit 4B as a second, 4-bit copy on the phone (a few minutes, no download). The 8-bit one stays. */
    fun make4bitFrom8() {
        val e8 = installed.firstOrNull { it.id == bigId && it.dtype == "I8" } ?: return
        if (taskJob?.isActive == true) return
        taskJob = scope.launch {
            taskError = null
            val d4 = File(modelsDir, big4Id)
            try {
                val need = Estimator.roughNeed(e8.params, "I4").weights + 300_000_000L
                require(modelsDir.usableSpace > need) { "Not enough free storage for the 4-bit copy (needs ${Estimator.gb(need)})." }
                task = TaskState("Making the faster 4-bit copy of ${e8.label.removeSuffix(" (8-bit)")} (one time, a few minutes, no download)…")
                d4.mkdirs()
                val d8 = e8.dir(modelsDir)
                for (f in listOf("tokenizer.json", "config.json", e8.tokenizer)) File(d8, f).takeIf { it.isFile }?.copyTo(File(d4, f), true)
                val out = "model-q4.safetensors"
                val err = withContext(Dispatchers.IO) { Native.lmQuantizeBits(e8.files.map { File(d8, it).absolutePath }.toTypedArray(), File(d4, out).absolutePath, 4) }
                require(err.isEmpty()) { err }
                val base = e8.label.removeSuffix(" (8-bit)")
                File(d4, "meta.json").writeText(e8.copy(id = big4Id, files = listOf(out), dtype = "I4", label = "$base (4-bit)", sizes = emptyList(), sha = emptyList()).toJson().toString())
                refreshInstalled()
                if (pendingDefault == big4Id) { pendingDefault = null; selectChat(big4Id, null) }
            } catch (x: CancellationException) { throw x
            } catch (x: Exception) {
                taskError = "Couldn't make the 4-bit copy: ${x.message}"
                if (!File(d4, "meta.json").exists()) d4.deleteRecursively()
            } finally { task = null; refreshInstalled() }
        }
    }
    /** Once, after this update: a phone with the 8-bit 4B gets the 4-bit copy made and switched to (you asked for 4-bit as the default). */
    private fun autoFaster() {
        if (prefs.getBoolean("auto4_done", false) || !has8 || has4 || taskJob?.isActive == true) return
        if (modelsDir.usableSpace < Estimator.roughNeed(BIG.params, "I4").weights + 1_000_000_000L) return
        prefs.edit().putBoolean("auto4_done", true).apply()
        if (chatModelId == bigId || chatModelId == null) pendingDefault = big4Id
        make4bitFrom8()
    }
    /** Qwen3.5-9B in 4-bit (about 6 GB): the 8B-class option. Smarter than the 4B, and slower. */
    val NINE = RemoteModel("Qwen/Qwen3.5-9B", "Qwen3_5ForConditionalGeneration", 9_650_000_000L, "BF16", false, 0)
    val nineId get() = NINE.repo.replace("/", "--")
    /** Fits a phone with about 11 GB or more of memory and room for one 16-bit shard plus the 4-bit copy. */
    fun nineFits(): Boolean {
        val d = device ?: return false
        val need = Estimator.roughNeed(NINE.params, "I4").run
        return (d.totalRam >= 10_500_000_000L || need <= d.budget) && (d.storageFree > 10_000_000_000L || installed.any { it.id == nineId })
    }
    fun installNine() {
        if (installed.any { it.id == nineId && it.dtype == "I4" }) { selectChat(nineId, null); return }
        pendingDefault = nineId
        install(NINE, true, 4)
    }
    val showNineOffer: Boolean get() = installed.none { it.id == nineId } && installed.any { it.template != "plain" } && nineFits()
    val showBigOffer: Boolean get() = !has4 && installed.any { it.template != "plain" } && bigFits()
    val showBig8Offer: Boolean get() = !has8 && has4 && bigFits()
    val big4FromLocal: Boolean get() = !has4 && has8

    /** Makes sure a chat model is installed (downloading the default if needed) and selected. Returns true if ready now. */
    fun oneTapChatReady(): Boolean {
        val have = installed.firstOrNull { it.template != "plain" }
        if (have != null) { if (chatEntry() == null) selectChat(have.id, null); return true }
        if (task == null) {
            val m = friendStarter()
            chatModelId = m.repo.replace("/", "--"); prefs.edit().putString("chat_model", chatModelId).apply()
            chatThink = false
            if (m == BIG) { pendingDefault = big4Id; chatModelId = big4Id; prefs.edit().putString("chat_model", big4Id).apply(); install(BIG, true, 4, asId = big4Id) }
            else install(m, false)
        }
        return false
    }

    data class Challenge(val emoji: String, val title: String, val teaches: String, val prompt: String, val setup: (LmHub) -> Unit)
    val challenges = listOf(
        Challenge("🌉", "Make it obsessed with bridges", "Steering: we find the direction that means \"Golden Gate Bridge\" inside the AI's brain and push it. Now ask it anything.",
            "What's your favorite food?") { it.resetDials(); it.obsession = "the Golden Gate Bridge"; it.obsessionLevel = 0.8f },
        Challenge("🏴‍☠️", "Turn it into a pirate", "Dials: the same trick with a \"pirate\" direction. Slide it further and watch the language change.",
            "Tell me about your morning.") { it.resetDials(); it.setDial("pirate", 0.7f) },
        Challenge("🧠", "Read its mind", "Concept detectors: each word lights up with what the model is thinking about while it writes it.",
            "Tell me a funny story about a dog who loves pizza.") { it.resetDials(); if (!it.peekOn) it.togglePeek() },
        Challenge("🌧️", "Make it gloomy", "Dials work both ways: pull \"cheerful\" below zero and the same question gets a darker answer.",
            "How are you feeling today?") { it.resetDials(); it.setDial("cheerful", -0.8f) },
    )

    fun startChallenge(ch: Challenge) {
        ch.setup(this)
        selectChat(chatModelId ?: installed.firstOrNull()?.id, null)
        chatThink = false
        sendChat(ch.prompt)
    }

    fun stopChat() { chatJob?.cancel(); speaker.stop() }

    // ================================================================ agent sharing
    fun exportAgent(a: Agent): String {
        val o = a.toJson()
        loadAdapter(a)?.let { p ->
            val bb = ByteBuffer.allocate(p.size * 4).order(ByteOrder.LITTLE_ENDIAN); bb.asFloatBuffer().put(p)
            o.put("adapter", android.util.Base64.encodeToString(bb.array(), android.util.Base64.NO_WRAP))
        }
        installed.firstOrNull { it.id == a.base }?.let { o.put("baseRepo", it.repo) }
        o.put("format", "gpt2interp-agent-1")
        return o.toString()
    }

    fun importAgent(json: String): String {
        val o = JSONObject(json)
        require(o.optString("format") == "gpt2interp-agent-1") { "This is not an agent file." }
        val a = Agent.fromJson(o).copy(id = "agent-" + System.currentTimeMillis())
        agentDir(a.id).mkdirs()
        File(agentDir(a.id), "agent.json").writeText(a.toJson().toString())
        o.optString("adapter").takeIf { it.isNotEmpty() }?.let { b64 ->
            val raw = android.util.Base64.decode(b64, android.util.Base64.DEFAULT)
            val fb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            saveAdapter(a, FloatArray(fb.remaining()).also { fb.get(it) })
        }
        refreshInstalled()
        val base = o.optString("baseRepo")
        return if (installed.none { it.id == a.base }) "Imported ${a.name}. It needs the base model $base: install it in Models." else "Imported ${a.name}."
    }

    /** Builds the neural-web graph for the chat model's newest token. */
    suspend fun buildChatWeb(acts: List<FloatArray>): WebGraph? {
        val eng = engine ?: return null
        return try { buildWebGraph(acts) { la, a, lb, b -> eng.connect(la, a, lb, b) } } catch (_: Exception) { null }
    }

    // ================================================================ agents
    val agents = mutableStateListOf<Agent>()
    var editAgent by mutableStateOf<Agent?>(null)
    var trainSteps by mutableFloatStateOf(60f)
    var trainLrExp by mutableFloatStateOf(-3.3f)
    var training by mutableStateOf(false); private set
    var drafting by mutableStateOf(false); private set
    val trainLosses = mutableStateListOf<Float>()
    var trainStatus by mutableStateOf(""); private set
    var trainStepNow by mutableIntStateOf(0); private set
    private var trainJob: Job? = null

    private fun agentDir(id: String) = File(root, "agents/$id")

    fun newAgent() {
        val base = installed.firstOrNull { it.template != "plain" } ?: installed.firstOrNull()
        editAgent = Agent("agent-" + System.currentTimeMillis(), "My agent", base?.id ?: "", "You are a friendly pirate captain who answers every question in pirate speak.", "")
        trainLosses.clear(); trainStatus = ""
    }

    fun saveAgent(a: Agent) {
        val d = agentDir(a.id).apply { mkdirs() }
        File(d, "agent.json").writeText(a.toJson().toString())
        editAgent = a
        refreshInstalled()
    }

    fun deleteAgent(a: Agent) {
        agentDir(a.id).deleteRecursively()
        if (chatAgentId == a.id) selectChat(chatModelId, null)
        if (editAgent?.id == a.id) editAgent = null
        refreshInstalled()
    }

    private fun saveAdapter(a: Agent, p: FloatArray) {
        val bb = ByteBuffer.allocate(16 + p.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.putInt(0x41524F4C); bb.putInt(a.r); bb.putFloat(a.alpha); bb.putInt(p.size)
        bb.asFloatBuffer().put(p)
        File(agentDir(a.id), "adapter.bin").writeBytes(bb.array())
    }

    private fun loadAdapter(a: Agent): FloatArray? {
        val f = File(agentDir(a.id), "adapter.bin")
        if (!f.exists()) return null
        val bb = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        if (bb.int != 0x41524F4C) return null
        bb.int; bb.float
        val n = bb.int
        return FloatArray(n).also { bb.asFloatBuffer().get(it) }
    }

    fun hasAdapter(a: Agent) = File(agentDir(a.id), "adapter.bin").exists()

    /** "User: ...\nAssistant: ..." blocks -> (user, assistant) pairs. */
    fun parseExamples(text: String): List<Pair<String, String>> {
        val out = ArrayList<Pair<String, String>>()
        var role = ""; val u = StringBuilder(); val a = StringBuilder()
        fun flush() { if (u.isNotBlank() && a.isNotBlank()) out += u.toString().trim() to a.toString().trim(); u.clear(); a.clear() }
        for (line in text.lines()) {
            val l = line.trimStart()
            when {
                l.startsWith("User:", true) -> { if (role == "a") flush(); role = "u"; u.append(l.substring(5).trim()) }
                l.startsWith("Assistant:", true) -> { role = "a"; a.append(l.substring(10).trim()) }
                role == "u" -> u.append('\n').append(line)
                role == "a" -> a.append('\n').append(line)
            }
        }
        flush()
        return out
    }

    /** The base model answers a few questions in character; the answers become editable training examples. */
    fun draftExamples(a: Agent, onDone: (String) -> Unit) {
        val e = installed.firstOrNull { it.id == a.base } ?: return
        if (drafting || training) return
        drafting = true
        scope.launch {
            lock.withLock {
                try {
                    val eng = ensureLoaded(e); val t = tok!!
                    eng.loraClear(); loraAgent = null
                    val sb = StringBuilder()
                    val stops = (e.eos + listOfNotNull(endToken(e, t))).toSet()
                    for ((i, q) in DRAFT_QUESTIONS.withIndex()) {
                        trainStatus = "Drafting example ${i + 1} of ${DRAFT_QUESTIONS.size}…"
                        val p = t.encode(turnText(e, true, a.persona, q, false))
                        var logits = eng.forward(p, 0)
                        val gen = ArrayList<Int>()
                        var pos = p.size
                        while (gen.size < 110 && pos < eng.ctx - 1) {
                            val nx = Sampling.sample(logits, 0.7f, 20, topP = 0.9f)
                            if (nx in stops) break
                            gen += nx; logits = eng.forward(intArrayOf(nx), pos++)
                        }
                        sb.append("User: ").append(q).append("\nAssistant: ").append(splitThinking(t.decode(gen.toIntArray())).second).append("\n\n")
                    }
                    trainStatus = "Drafted ${DRAFT_QUESTIONS.size} examples. Edit them, then train."
                    onDone(sb.toString().trim())
                } catch (x: Exception) { trainStatus = "Drafting failed: ${x.message}" } finally { drafting = false; convTokens.clear(); kvLen = 0; guestKv = null }
            }
        }
    }

    /** LoRA-trains an agent: persona + examples, loss only on the assistant's words. */
    fun trainAgent(a0: Agent) {
        val e = installed.firstOrNull { it.id == a0.base } ?: run { trainStatus = "Pick an installed base model first."; return }
        if (e.hybrid) { trainStatus = "Agent training doesn't work on Qwen3.5 yet. Pick a Qwen3 or Llama base model."; return }
        if (training) return
        val pairs = parseExamples(a0.examples)
        if (pairs.isEmpty()) { trainStatus = "Add at least one example (User: … / Assistant: …)."; return }
        saveAgent(a0)
        training = true
        trainJob = scope.launch {
            lock.withLock {
                var a = a0
                try {
                    refreshDevice()
                    val d = device
                    val needB = e.need(1024).weights + e.need(1024).training
                    if (d != null && needB > d.budget) error("Not enough memory to train ${e.label} on this phone right now (needs ~${Estimator.gb(needB)}, budget ${Estimator.gb(d.budget)}). Try a smaller base model or close other apps.")
                    trainStatus = "Loading ${e.label}…"
                    val eng = ensureLoaded(e); val t = tok!!
                    val end = endToken(e, t) ?: error("this model has no end-of-turn token")
                    // build sequences
                    val seqs = pairs.map { (u, ans) ->
                        val p = t.encode(turnText(e, true, a.persona, u, false))
                        val r = t.encode(ans).toList() + end
                        val toks = (p.toList() + r).take(256).toIntArray()
                        val tg = IntArray(toks.size) { i -> if (i + 1 < toks.size && i + 1 >= p.size) toks[i + 1] else -1 }
                        toks to tg
                    }
                    if (hasAdapter(a) && loraAgent == a.id) eng.loraEnable(true) else {
                        eng.loraInit(a.r, a.alpha, (System.nanoTime() % 100000).toInt())
                        loadAdapter(a)?.let { eng.loraSet(it) }
                        loraAgent = a.id
                    }
                    convTokens.clear(); kvLen = 0; guestKv = null
                    val steps = trainSteps.roundToInt()
                    val lr = Math.pow(10.0, trainLrExp.toDouble()).toFloat()
                    trainLosses.clear(); trainLosses += a.losses.takeLast(400)
                    val order = seqs.indices.shuffled().toMutableList()
                    val t0 = System.nanoTime()
                    for (s in 0 until steps) {
                        if (s % order.size == 0) order.shuffle()
                        refreshDevice()
                        if (device?.tooHot == true) { trainStatus = "Paused: the phone is too hot (${device?.thermalLabel}). Saved progress; train more when it cools down."; break }
                        val (tk, tg) = seqs[order[s % order.size]]
                        val loss = eng.trainStep(tk, tg, lr, 1f)
                        if (loss.isNaN()) error("a training step failed")
                        trainLosses += loss; trainStepNow = s + 1
                        val per = (System.nanoTime() - t0) / 1e9 / (s + 1)
                        trainStatus = "Step ${s + 1} of $steps · loss %.3f · %.1f s/step · about %d s left".format(loss, per, ((steps - s - 1) * per).roundToInt())
                        a = a.copy(trainedSteps = a.trainedSteps + 1)
                    }
                    saveAdapter(a, eng.loraGet())
                    a = a.copy(losses = trainLosses.toList())
                    saveAgent(a)
                    if (!trainStatus.startsWith("Paused")) trainStatus = "Done: ${a.trainedSteps} training steps in total. Chat with ${a.name} in the Chat tab."
                } catch (x: CancellationException) {
                    withContext(NonCancellable) {
                        engine?.let { if (loraAgent == a.id) saveAdapter(a, it.loraGet()) }
                        saveAgent(a.copy(losses = trainLosses.toList()))
                    }
                    trainStatus = "Stopped and saved."
                    throw x
                } catch (x: Throwable) {
                    trainStatus = "Training failed: ${x.message ?: x.javaClass.simpleName}"
                    if (x is OutOfMemoryError) withContext(NonCancellable) { unload() }
                } finally { training = false }
            }
        }
    }

    fun stopTraining() { trainJob?.cancel() }

    // ================================================================ self-test hook
    suspend fun selfTest(maxDiff: (FloatArray, FloatArray) -> Float): List<TestLine> {
        val e = installed.firstOrNull { it.id == "Qwen--Qwen3-1.7B" } ?: return listOf(TestLine("Chat model (Qwen3 1.7B)", null, "Skipped: not installed"))
        if (chatBusy || training) return listOf(TestLine("Chat model (Qwen3 1.7B)", null, "Skipped: busy"))
        val out = ArrayList<TestLine>()
        lock.withLock {
            val eng = ensureLoaded(e)
            eng.loraClear(); loraAgent = null
            val q = withContext(Dispatchers.IO) { SafetensorsBytes(app.assets.open("qwen_selftest.safetensors").readBytes()) }
            for (i in 0 until 2) {
                val ids = q.ints("q$i.tokens")
                val t1 = System.nanoTime()
                val lg = eng.forward(ids, 0)
                val ms = (System.nanoTime() - t1) / 1e6
                val dd = maxDiff(lg, q.floats("q$i.logits_last"))
                out += TestLine("Chat model logits, prompt ${i + 1} (${ids.size} tokens, %.0f ms)".format(ms), dd <= 0.05f, "max difference %.2e (must be ≤ 5e-2)".format(dd))
            }
            convTokens.clear(); kvLen = 0; guestKv = null
        }
        return out
    }
}
