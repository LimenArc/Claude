package dev.gpt2interp

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * What the model did to write one word, read straight from the engine (lm.cpp trace) while it generated it.
 * Layer l: [kinds] 0 = full attention, 1 = linear attention (Gated DeltaNet); [resid] size of the running state after
 * the layer; [mixer] and [mlp] size of what the attention part and the MLP part added. [neurons]/[acts]: the K MLP
 * neurons that fired hardest (by |value|). [attn]: how much the newest word looked at each of the last W words, averaged
 * over heads (zero for linear layers, which have no attention weights). [dla]: how much each layer pushed the logit of the
 * chosen word (direct logit attribution), then the word's own embedding, then the total.
 */
class TokenTrace(
    val text: String, val p: Float, val alts: List<Pair<String, Float>>,
    val layers: Int, val k: Int, val w: Int, val pos: Int,
    val kinds: IntArray, val resid: FloatArray, val mixer: FloatArray, val mlp: FloatArray,
    val neurons: IntArray, val acts: FloatArray, val attn: FloatArray,
    /** Texts of the words in the attention window, oldest first; window[w - 1] is the word being read. */
    val window: List<String>,
    val dla: FloatArray,
) {
    fun attnAt(l: Int, i: Int) = attn[l * w + i]
    fun actMax(l: Int): Float { var m = 0f; for (i in 0 until k) m = maxOf(m, abs(acts[l * k + i])); return m }
    /** Layers sorted by how much they pushed this word, strongest first (positive = for it). */
    fun topLayers(n: Int) = (0 until layers).sortedByDescending { dla[it] }.take(n)
    /** Words in the window this word looked at most (summed over attention layers). */
    fun topAttended(n: Int): List<Pair<String, Float>> {
        val s = FloatArray(w)
        var cnt = 0
        for (l in 0 until layers) if (kinds[l] == 0) { cnt++; for (i in 0 until w) s[i] += attnAt(l, i) }
        if (cnt == 0) return emptyList()
        return (0 until w).filter { window.getOrNull(it) != null && s[it] > 0f }.sortedByDescending { s[it] }.take(n)
            .map { window[it] to s[it] / cnt }
    }

    fun toJson(neuronsOut: Int = 12): JSONObject {
        fun r(x: Float, d: Int = 3): Double { val m = Math.pow(10.0, d.toDouble()); return (x * m).roundToInt() / m }
        val kk = minOf(neuronsOut, k)
        return JSONObject()
            .put("L", layers).put("K", kk).put("W", w).put("pos", pos)
            .put("kind", JSONArray(kinds.toList()))
            .put("res", JSONArray(resid.map { r(it, 2) })).put("mix", JSONArray(mixer.map { r(it, 2) })).put("mlp", JSONArray(mlp.map { r(it, 2) }))
            .put("n", JSONArray((0 until layers).map { l -> JSONArray((0 until kk).map { neurons[l * k + it] }) }))
            .put("a", JSONArray((0 until layers).map { l -> JSONArray((0 until kk).map { r(acts[l * k + it], 2) }) }))
            .put("at", JSONArray((0 until layers).map { l -> if (kinds[l] == 0) JSONArray((0 until w).map { r(attn[l * w + it]) }) else JSONObject.NULL }))
            .put("ctx", JSONArray(window))
            .put("dla", JSONArray(dla.map { r(it, 2) }))
    }

    companion object {
        /** Parses the engine's flat trace: [L, K, W, pos, L x {kind, resid, mixer, mlp}, L x K x {neuron, act}, L x W attention]. */
        fun parse(raw: FloatArray, dla: FloatArray, text: String, p: Float, alts: List<Pair<String, Float>>, windowText: (Int) -> String?): TokenTrace? {
            if (raw.size < 4) return null
            val L = raw[0].toInt(); val K = raw[1].toInt(); val W = raw[2].toInt(); val pos = raw[3].toInt()
            if (L <= 0 || raw.size != 4 + L * (4 + 2 * K + W)) return null
            val kinds = IntArray(L) { raw[4 + it * 4].toInt() }
            val resid = FloatArray(L) { raw[4 + it * 4 + 1] }
            val mixer = FloatArray(L) { raw[4 + it * 4 + 2] }
            val mlp = FloatArray(L) { raw[4 + it * 4 + 3] }
            val nb = 4 + L * 4
            val neurons = IntArray(L * K) { raw[nb + it * 2].toInt() }
            val acts = FloatArray(L * K) { raw[nb + it * 2 + 1] }
            val ab = nb + L * K * 2
            val attn = raw.copyOfRange(ab, ab + L * W)
            val w0 = pos - W + 1
            val window = (0 until W).map { i -> if (w0 + i < 0) "" else windowText(w0 + i) ?: "" }
            return TokenTrace(text, p, alts, L, K, W, pos, kinds, resid, mixer, mlp, neurons, acts, attn, window,
                if (dla.size == L + 2) dla else FloatArray(L + 2))
        }

        /** Layer kinds of a model before any word has been traced (Qwen3.5: every fourth layer is full attention). */
        fun kindsOf(e: ModelEntry): IntArray = IntArray(e.layers) { l -> if (e.hybrid && (l + 1) % 4 != 0) 1 else 0 }
    }
}
