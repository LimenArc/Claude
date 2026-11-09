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
    external fun qwenCreate(): Long
    external fun qwenLoad(h: Long, paths: Array<String>, ctx: Int): String
    external fun qwenForward(h: Long, tokens: IntArray, start: Int): FloatArray?
    external fun qwenLastError(h: Long): String
    external fun qwenCtx(h: Long): Int
    external fun qwenCapture(h: Long, on: Boolean)
    external fun qwenLastMlp(h: Long): FloatArray
    external fun qwenShape(h: Long): IntArray
    external fun qwenDestroy(h: Long)
}

/**
 * The loaded model. All native calls run on one dedicated thread, so the C++ engine
 * (which keeps a KV cache and hook settings) is never used by two threads at once.
 */
class Engine(private val handle: Long) {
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

/** The Qwen3 chat model. Shares the engine thread with GPT-2 so the two never run at the same time. */
class ChatEngine(private val handle: Long) {
    val ctx: Int = Native.qwenCtx(handle)
    val shape: IntArray = Native.qwenShape(handle)  // layers, MLP width, vocab
    suspend fun forward(tokens: IntArray, start: Int): FloatArray = withContext(Engine.dispatcher) {
        Native.qwenForward(handle, tokens, start) ?: throw IllegalStateException(Native.qwenLastError(handle))
    }
    suspend fun capture(on: Boolean) = withContext(Engine.dispatcher) { Native.qwenCapture(handle, on) }
    suspend fun lastMlp(): FloatArray = withContext(Engine.dispatcher) { Native.qwenLastMlp(handle) }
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
