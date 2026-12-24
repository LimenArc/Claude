package dev.gpt2interp

import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.math.exp
import kotlin.random.Random

/** Kotlin declarations of the C++ functions in jni_bridge.cpp. */
object Native {
    init { System.loadLibrary("gpt2") }
    external fun convert(src: String, dst: String): String
    external fun create(): Long
    external fun load(h: Long, path: String): String
    external fun forward(h: Long, tokens: IntArray, start: Int, allLogits: Boolean): FloatArray?
    external fun lastError(h: Long): String
    external fun setCache(h: Long, names: Array<String>, all: Boolean)
    external fun getCache(h: Long, name: String): FloatArray?
    external fun getCacheShape(h: Long, name: String): IntArray?
    external fun clearInterventions(h: Long)
    external fun addIntervention(h: Long, hook: String, op: Int, row: Int, start: Int, len: Int, values: FloatArray, scale: Float)
    external fun setThreads(h: Long, n: Int)
    external fun topTokens(h: Long, rows: FloatArray, n: Int, lnf: Boolean, k: Int): FloatArray?
    external fun neuronOut(h: Long, layer: Int, neuron: Int): FloatArray
    external fun connect(h: Long, la: Int, a: IntArray, lb: Int, b: IntArray): FloatArray
    external fun trainInit(h: Long): String
    external fun trainStep(h: Long, tokens: IntArray, b: Int, t: Int, lr: Float, clip: Float): Float
    external fun trainRestore(h: Long)
    external fun lmCreate(): Long
    external fun lmDestroy(h: Long)
    external fun lmLoad(h: Long, paths: Array<String>, ctx: Int, cfg: FloatArray): String
    external fun lmForward(h: Long, tokens: IntArray, start: Int): FloatArray?
    external fun lmLastError(h: Long): String
    external fun lmCtx(h: Long): Int
    external fun lmCapture(h: Long, on: Boolean)
    external fun lmLastMlp(h: Long): FloatArray
    external fun lmShape(h: Long): IntArray
    external fun lmLoraInit(h: Long, r: Int, alpha: Float, seed: Int)
    external fun lmLoraEnable(h: Long, on: Boolean)
    external fun lmLoraClear(h: Long)
    external fun lmLoraGet(h: Long): FloatArray
    external fun lmLoraSet(h: Long, params: FloatArray): Boolean
    external fun lmTrainStep(h: Long, tokens: IntArray, targets: IntArray, lr: Float, clip: Float): Float
    external fun lmConnect(h: Long, la: Int, a: IntArray, lb: Int, b: IntArray): FloatArray
    external fun lmQuantize(paths: Array<String>, dst: String): String
    /** bits 8 or 4. 4-bit packs 2-D weights two to a byte in groups of 32 (about 0.63 bytes a weight). */
    external fun lmQuantizeBits(paths: Array<String>, dst: String, bits: Int): String
    external fun lmBenchmark(): FloatArray
    external fun lmSetSteers(h: Long, layers: IntArray, vecs: FloatArray, scales: FloatArray)
    external fun lmSetSteersW(h: Long, layers: IntArray, vecs: FloatArray, scales: FloatArray, froms: IntArray, tos: IntArray)
    external fun lmSetProbes(h: Long, layers: IntArray, vecs: FloatArray, froms: IntArray, tos: IntArray, maxs: IntArray)
    external fun lmProbeRead(h: Long): FloatArray
    external fun lmOcclusion(h: Long, tokens: IntArray, target: Int, starts: IntArray, ends: IntArray, groups: IntArray): FloatArray?
    external fun lmSetKnockouts(h: Long, layers: ByteArray, heads: ByteArray)
    external fun lmCaptureLayer(h: Long, layer: Int)
    external fun lmLastResid(h: Long): FloatArray
    external fun lmTraceOn(h: Long, on: Boolean, k: Int, w: Int)
    external fun lmTrace(h: Long): FloatArray
    external fun lmTraceHeads(h: Long): FloatArray
    external fun lmAttribute(h: Long, tok: Int): FloatArray
    external fun lmSnapSave(h: Long)
    external fun lmSnapLoad(h: Long, tokens: IntArray): Int
    external fun lmSnapLength(h: Long): Int
    external fun lmResident(h: Long): Float
    external fun lmPrefetch(h: Long)
    external fun lmThreads(): Int
}

/**
 * The loaded model. All native calls run on one dedicated thread, so the C++ engine
 * (which keeps a KV cache and hook settings) is never used by two threads at once.
 */
class Engine(private val handle: Long) {
    val handleForWeb: Long get() = handle
    companion object {
        val dispatcher = Executors.newSingleThreadExecutor { r -> Thread(r, "gpt2-engine") }.asCoroutineDispatcher()
    }

    /** Runs tokens at positions start.. (start = 0 begins a new sequence). Returns logits. */
    suspend fun forward(tokens: IntArray, start: Int, allLogits: Boolean = false): FloatArray =
        withContext(dispatcher) {
            Native.forward(handle, tokens, start, allLogits) ?: throw IllegalStateException(Native.lastError(handle))
        }

    suspend fun setCache(names: List<String>, all: Boolean = false) =
        withContext(dispatcher) { Native.setCache(handle, names.toTypedArray(), all) }

    suspend fun getCache(name: String): FloatArray? = withContext(dispatcher) { Native.getCache(handle, name) }

    suspend fun clearInterventions() = withContext(dispatcher) { Native.clearInterventions(handle) }

    /** For each of n residual-stream rows: the k best (token id, probability or logit). */
    suspend fun topTokens(rows: FloatArray, n: Int, lnf: Boolean, k: Int): List<List<Pair<Int, Float>>> =
        withContext(dispatcher) {
            val r = Native.topTokens(handle, rows, n, lnf, k) ?: return@withContext emptyList()
            List(n) { i -> List(k) { j -> r[(i * k + j) * 2].toInt() to r[(i * k + j) * 2 + 1] } }
        }

    suspend fun neuronOut(layer: Int, neuron: Int): FloatArray = withContext(dispatcher) { Native.neuronOut(handle, layer, neuron) }

    suspend fun connect(la: Int, a: IntArray, lb: Int, b: IntArray): FloatArray =
        withContext(dispatcher) { Native.connect(handle, la, a, lb, b) }

    suspend fun trainInit(): String = withContext(dispatcher) { Native.trainInit(handle) }
    suspend fun trainStep(tokens: IntArray, b: Int, t: Int, lr: Float, clip: Float): Float =
        withContext(dispatcher) { Native.trainStep(handle, tokens, b, t, lr, clip) }
    suspend fun trainRestore() = withContext(dispatcher) { Native.trainRestore(handle) }

    suspend fun addIntervention(hook: String, op: Int, row: Int, start: Int, len: Int, values: FloatArray, scale: Float) =
        withContext(dispatcher) { Native.addIntervention(handle, hook, op, row, start, len, values, scale) }
}

/**
 * A loaded Llama/Qwen-family model (general C++ engine). Shares the engine thread with GPT-2, so only one
 * computation runs at a time. Call destroy() to free its memory.
 */
class LmEngine(private val handle: Long) {
    val ctx: Int = Native.lmCtx(handle)
    private val s: IntArray = Native.lmShape(handle)
    val layers get() = s[0]
    val inter get() = s[1]
    val vocab get() = s[2]
    val hidden get() = s[3]
    suspend fun forward(tokens: IntArray, start: Int): FloatArray = withContext(Engine.dispatcher) {
        Native.lmForward(handle, tokens, start) ?: throw IllegalStateException(Native.lmLastError(handle))
    }
    suspend fun capture(on: Boolean) = withContext(Engine.dispatcher) { Native.lmCapture(handle, on) }
    /** Record a per-token trace (layer norms, top-k MLP neurons, attention over the last w positions) on every forward. */
    suspend fun traceOn(on: Boolean, k: Int = 32, w: Int = 48) = withContext(Engine.dispatcher) { Native.lmTraceOn(handle, on, k, w) }
    suspend fun trace(): FloatArray = withContext(Engine.dispatcher) { Native.lmTrace(handle) }
    suspend fun traceHeads(): FloatArray = withContext(Engine.dispatcher) { Native.lmTraceHeads(handle) }
    /** Direct logit attribution of [tok] per layer, then the embedding, then the total. */
    suspend fun attribute(tok: Int): FloatArray = withContext(Engine.dispatcher) { Native.lmAttribute(handle, tok) }
    suspend fun lastMlp(): FloatArray = withContext(Engine.dispatcher) { Native.lmLastMlp(handle) }
    suspend fun connect(la: Int, a: IntArray, lb: Int, b: IntArray): FloatArray = withContext(Engine.dispatcher) { Native.lmConnect(handle, la, a, lb, b) }
    suspend fun loraInit(r: Int, alpha: Float, seed: Int) = withContext(Engine.dispatcher) { Native.lmLoraInit(handle, r, alpha, seed) }
    suspend fun loraEnable(on: Boolean) = withContext(Engine.dispatcher) { Native.lmLoraEnable(handle, on) }
    suspend fun loraClear() = withContext(Engine.dispatcher) { Native.lmLoraClear(handle) }
    suspend fun loraGet(): FloatArray = withContext(Engine.dispatcher) { Native.lmLoraGet(handle) }
    suspend fun loraSet(p: FloatArray): Boolean = withContext(Engine.dispatcher) { Native.lmLoraSet(handle, p) }
    suspend fun trainStep(tokens: IntArray, targets: IntArray, lr: Float, clip: Float): Float =
        withContext(Engine.dispatcher) { Native.lmTrainStep(handle, tokens, targets, lr, clip) }
    suspend fun destroy() = withContext(Engine.dispatcher) { Native.lmDestroy(handle) }
    suspend fun setSteers(layers: IntArray, vecs: FloatArray, scales: FloatArray) = withContext(Engine.dispatcher) { Native.lmSetSteers(handle, layers, vecs, scales) }
    /** Steering limited to positions [froms, tos) (-1: no limit); replaces all steering. */
    suspend fun setSteersW(layers: IntArray, vecs: FloatArray, scales: FloatArray, froms: IntArray, tos: IntArray) =
        withContext(Engine.dispatcher) { Native.lmSetSteersW(handle, layers, vecs, scales, froms, tos) }
    /** Read-outs added up over positions [froms, tos), at most maxs of them; resets the sums. */
    suspend fun setProbes(layers: IntArray, vecs: FloatArray, froms: IntArray, tos: IntArray, maxs: IntArray) =
        withContext(Engine.dispatcher) { Native.lmSetProbes(handle, layers, vecs, froms, tos, maxs) }
    /** [sum, count] per probe. */
    suspend fun probeRead(): FloatArray = withContext(Engine.dispatcher) { Native.lmProbeRead(handle) }
    /** Drop in log-probability of tokens[target] when each unit is taken out: span i, [starts[i], ends[i]), belongs to unit groups[i]. */
    suspend fun occlusion(tokens: IntArray, target: Int, starts: IntArray, ends: IntArray, groups: IntArray): FloatArray? =
        withContext(Engine.dispatcher) { Native.lmOcclusion(handle, tokens, target, starts, ends, groups) }
    /** layers[l]: 1 = attention off, 2 = MLP off, 3 = both. heads[l * H + h] = 1: that head off. */
    suspend fun setKnockouts(layers: ByteArray, heads: ByteArray) = withContext(Engine.dispatcher) { Native.lmSetKnockouts(handle, layers, heads) }
    suspend fun captureLayer(layer: Int) = withContext(Engine.dispatcher) { Native.lmCaptureLayer(handle, layer) }
    suspend fun lastResid(): FloatArray = withContext(Engine.dispatcher) { Native.lmLastResid(handle) }
    /** Keep the state after the tokens read so far (the system prompt), for the next new conversation. */
    suspend fun snapSave() = withContext(Engine.dispatcher) { Native.lmSnapSave(handle) }
    /** Restores the kept state if [tokens] start with it; returns how many tokens are already read (0 = none). */
    suspend fun snapLoad(tokens: IntArray): Int = withContext(Engine.dispatcher) { Native.lmSnapLoad(handle, tokens) }
    /** Share of the weights in memory right now (0..1). Low means they're being read from storage again and again. */
    suspend fun resident(): Float = withContext(Engine.dispatcher) { Native.lmResident(handle) }
    fun prefetch() = Native.lmPrefetch(handle)
}

object Sampling {
    /** Indices of the k largest values, best first. */
    fun topK(x: FloatArray, k: Int): IntArray {
        val idx = IntArray(k) { -1 }
        val vals = FloatArray(k) { Float.NEGATIVE_INFINITY }
        for (i in x.indices) {
            val v = x[i]
            if (v <= vals[k - 1]) continue
            var j = k - 1
            while (j > 0 && vals[j - 1] < v) { vals[j] = vals[j - 1]; idx[j] = idx[j - 1]; j-- }
            vals[j] = v; idx[j] = i
        }
        return idx
    }

    /** Probabilities (softmax) of all tokens. */
    fun softmax(logits: FloatArray): FloatArray {
        var mx = Float.NEGATIVE_INFINITY
        for (v in logits) if (v > mx) mx = v
        var sum = 0.0
        val p = FloatArray(logits.size)
        for (i in logits.indices) { val e = exp((logits[i] - mx).toDouble()); p[i] = e.toFloat(); sum += e }
        for (i in p.indices) p[i] = (p[i] / sum).toFloat()
        return p
    }

    /** Probabilities of just [ids] (one pass over the scores in float; the full list isn't needed per word). */
    fun probsOf(logits: FloatArray, ids: IntArray): Map<Int, Float> {
        var mx = Float.NEGATIVE_INFINITY
        for (v in logits) if (v > mx) mx = v
        var sum = 0f
        for (v in logits) sum += kotlin.math.exp(v - mx)
        return ids.associateWith { kotlin.math.exp(logits[it] - mx) / sum }
    }

    /** temperature 0 = always the most likely token; otherwise sample among the top-k. */
    fun sample(logits: FloatArray, temperature: Float, k: Int = 40, rng: Random = Random.Default, topP: Float = 1f): Int {
        val top = topK(logits, k)
        if (temperature <= 0f) return top[0]
        val w = DoubleArray(k) { exp(((logits[top[it]] - logits[top[0]]) / temperature).toDouble()) }
        if (topP < 1f) {  // nucleus: keep the smallest set of top tokens whose probability reaches topP
            val total = w.sum(); var acc = 0.0
            for (i in 0 until k) { acc += w[i]; if (acc / total >= topP) { for (j in i + 1 until k) w[j] = 0.0; break } }
        }
        var r = rng.nextDouble() * w.sum()
        for (i in 0 until k) { r -= w[i]; if (r <= 0) return top[i] }
        return top[k - 1]
    }
}

/** Reads a small .safetensors file held in memory (used for the bundled self-test data). */
class SafetensorsBytes(private val bytes: ByteArray) {
    private val header: org.json.JSONObject
    private val dataStart: Int

    init {
        val n = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getLong(0).toInt()
        header = org.json.JSONObject(String(bytes, 8, n, Charsets.UTF_8))
        dataStart = 8 + n
    }

    private fun slice(name: String): ByteBuffer {
        val o = header.getJSONObject(name).getJSONArray("data_offsets")
        val a = o.getLong(0).toInt()
        val b = o.getLong(1).toInt()
        return ByteBuffer.wrap(bytes, dataStart + a, b - a).slice().order(ByteOrder.LITTLE_ENDIAN)
    }

    fun floats(name: String): FloatArray { val fb = slice(name).asFloatBuffer(); return FloatArray(fb.remaining()).also { fb.get(it) } }
    fun ints(name: String): IntArray { val ib = slice(name).asIntBuffer(); return IntArray(ib.remaining()).also { ib.get(it) } }
}
