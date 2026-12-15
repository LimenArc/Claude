package dev.gpt2interp

import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * The two tiny character models from python/duel/train.py: a standard attention transformer and a Grassmann model
 * (arXiv 2512.19428, pairing each letter with earlier ones). Same size, same text, same training. Plain Kotlin: they are
 * small enough (about 0.8M numbers each) that the phone's own engine isn't needed, and the Grassmann layer needs no
 * special support. Mirrors remote-web/duel-core.js; DuelModelTest checks both against the training script's outputs.
 */
class DuelModel private constructor(val kind: String, private val w: Map<String, FloatArray>, val vocab: List<String>,
                                    val T: Int, val D: Int, val L: Int, val H: Int, val R: Int, val offsets: IntArray, val ff: Int) {
    val isAttention get() = kind == "attention"
    private val V = vocab.size
    private val index = vocab.withIndex().associate { it.value to it.index }
    private val np = R * (R - 1) / 2
    private val pi = IntArray(np); private val pj = IntArray(np)
    init { var k = 0; for (i in 0 until R) for (j in i + 1 until R) { pi[k] = i; pj[k] = j; k++ } }

    /** What one layer did for one letter. */
    class LayerOut(val mlp: FloatArray, val attention: Array<FloatArray>?, val alpha: FloatArray?, val offsetPull: FloatArray?, val offsetAngle: FloatArray?) {
        /** Grassmann only: how much of each letter's own vector the gate kept (1 = ignored the pairs). */
        val keep get() = alpha?.average()?.toFloat() ?: 0f
    }
    /** One letter in: the chances for the next one, and every layer's readout. */
    class Step(val char: String, val probs: FloatArray, val layers: List<LayerOut>)

    // running state, one slot per position
    private val keys = Array(L) { ArrayList<FloatArray>() }
    private val vals = Array(L) { ArrayList<FloatArray>() }
    private val zs = Array(L) { ArrayList<FloatArray>() }
    var length = 0; private set

    fun reset() { for (l in 0 until L) { keys[l].clear(); vals[l].clear(); zs[l].clear() }; length = 0 }
    fun encode(text: String): IntArray = IntArray(text.length) { index[text[it].toString()] ?: (V - 1) }

    /** Feeds one letter; [knock] switches off a layer's mixing (attention output, or the Grassmann gate's pull). */
    fun step(token: Int, knock: Int = -1): Step {
        if (length >= T) throw IllegalStateException("context full")
        val t = length
        var h = FloatArray(D) { w("tok")[token * D + it] + w("pos")[t * D + it] }
        val outs = ArrayList<LayerOut>(L)
        for (l in 0 until L) {
            val p = "$kind.b$l."
            if (isAttention) {
                val x = ln(h, p + "ln1")
                val qkv = lin(x, p + "qkv", 3 * D, D)
                val hd = D / H
                keys[l].add(qkv.copyOfRange(D, 2 * D)); vals[l].add(qkv.copyOfRange(2 * D, 3 * D))
                val y = FloatArray(D)
                val att = Array(H) { hh ->
                    val s = FloatArray(t + 1)
                    for (j in 0..t) { var d = 0f; val k = keys[l][j]; for (e in 0 until hd) d += qkv[hh * hd + e] * k[hh * hd + e]; s[j] = d / sqrt(hd.toFloat()) }
                    softmaxInPlace(s)
                    for (j in 0..t) { val v = vals[l][j]; val a = s[j]; for (e in 0 until hd) y[hh * hd + e] += a * v[hh * hd + e] }
                    s
                }
                if (l != knock) { val o = lin(y, p + "proj", D, D); for (i in 0 until D) h[i] += o[i] }
                val a = lin(ln(h, p + "ln2"), p + "fc1", ff, D).also { gelu(it) }
                val f = lin(a, p + "fc2", D, ff)
                for (i in 0 until D) h[i] += f[i]
                outs += LayerOut(a, att, null, null, null)
            } else {
                val z = lin(h, p + "red", R, D); zs[l].add(z)
                val g = FloatArray(D); var cnt = 0
                val parts = arrayOfNulls<FloatArray>(offsets.size); val ang = FloatArray(offsets.size)
                for ((oi, d) in offsets.withIndex()) {
                    if (t < d) continue
                    val a = zs[l][t - d]
                    val pl = FloatArray(np); var nn = 0f
                    for (k in 0 until np) { val v = a[pi[k]] * z[pj[k]] - a[pj[k]] * z[pi[k]]; pl[k] = v; nn += v * v }
                    val norm = sqrt(nn); ang[oi] = norm
                    val inv = 1f / maxOf(norm, 1e-6f)
                    for (k in 0 until np) pl[k] *= inv
                    val gd = lin(pl, p + "plu", D, np)
                    parts[oi] = gd; cnt++
                    for (i in 0 until D) g[i] += gd[i]
                }
                if (cnt > 0) for (i in 0 until D) g[i] /= cnt
                val gw = w(p + "gate.weight"); val gb = w(p + "gate.bias")
                val al = FloatArray(D) { i ->
                    var s = gb[i]; val row = i * 2 * D
                    for (j in 0 until D) s += gw[row + j] * h[j]
                    for (j in 0 until D) s += gw[row + D + j] * g[j]
                    if (l == knock) 1f else 1f / (1f + exp(-s))
                }
                val pull = FloatArray(offsets.size)
                for ((oi, gd) in parts.withIndex()) if (gd != null) { var s = 0f; for (i in 0 until D) { val v = (1 - al[i]) * gd[i] / cnt; s += v * v }; pull[oi] = sqrt(s) }
                val mix = FloatArray(D) { al[it] * h[it] + (1 - al[it]) * g[it] }
                val hh = ln(mix, p + "ln1")
                val a = lin(hh, p + "fc1", ff, D).also { gelu(it) }
                val f = lin(a, p + "fc2", D, ff)
                for (i in 0 until D) hh[i] += f[i]
                h = ln(hh, p + "ln2")
                outs += LayerOut(a, null, al, pull, ang)
            }
        }
        val x = ln(h, "$kind.lnf")
        val te = w("tok")
        val logits = FloatArray(V) { v -> var s = 0f; for (i in 0 until D) s += x[i] * te[v * D + i]; s }
        lastLogits = logits.copyOf()
        softmaxInPlace(logits)
        length++
        return Step(vocab[token], logits, outs)
    }
    var lastLogits = FloatArray(0); private set

    private fun w(n: String) = w["$kind.$n"] ?: w[n] ?: throw IllegalStateException("missing $kind.$n")
    private fun lin(x: FloatArray, name: String, out: Int, inp: Int): FloatArray {
        val W = w("$name.weight".removePrefix("$kind.")); val b = w("$name.bias".removePrefix("$kind."))
        return FloatArray(out) { o -> var s = b[o]; val r = o * inp; for (i in 0 until inp) s += W[r + i] * x[i]; s }
    }
    private fun ln(x: FloatArray, name: String): FloatArray {
        val g = w("$name.weight".removePrefix("$kind.")); val b = w("$name.bias".removePrefix("$kind."))
        var m = 0f; for (v in x) m += v; m /= x.size
        var q = 0f; for (v in x) q += (v - m) * (v - m); q /= x.size
        val inv = 1f / sqrt(q + 1e-5f)
        return FloatArray(x.size) { (x[it] - m) * inv * g[it] + b[it] }
    }

    companion object {
        /** Both models from duel.bin (weights) and duel.json (settings). */
        fun load(bin: ByteArray, meta: JSONObject): Map<String, DuelModel> {
            val bb = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN)
            require(String(bin, 0, 4) == "DUEL") { "not a duel file" }
            val hl = bb.getInt(4)
            val idx = JSONArray(String(bin, 8, hl, Charsets.UTF_8))
            val base = 8 + hl
            val all = HashMap<String, FloatArray>()
            for (i in 0 until idx.length()) {
                val e = idx.getJSONObject(i); val sh = e.getJSONArray("shape")
                var n = 1; for (k in 0 until sh.length()) n *= sh.getInt(k)
                val off = base + e.getInt("offset")
                all[e.getString("name")] = FloatArray(n) { half(bb.getShort(off + 2 * it).toInt() and 0xffff) }
            }
            val vocab = meta.getJSONArray("vocab").let { a -> List(a.length()) { a.getString(it) } }
            val offs = meta.getJSONArray("offsets").let { a -> IntArray(a.length()) { a.getInt(it) } }
            val ms = meta.getJSONObject("models")
            return listOf("attention", "grassmann").associateWith { k ->
                DuelModel(k, all.filterKeys { it.startsWith("$k.") }, vocab, meta.getInt("T"), meta.getInt("D"), meta.getInt("L"),
                    meta.getInt("H"), meta.getInt("R"), offs, ms.getJSONObject(k).getInt("ff"))
            }
        }

        fun half(h: Int): Float {
            val s = h ushr 15; val e = (h ushr 10) and 0x1f; val m = h and 0x3ff
            val v = when (e) {
                0 -> m / 1024f * 6.1035156e-5f
                31 -> if (m == 0) Float.POSITIVE_INFINITY else Float.NaN
                else -> (1 + m / 1024f) * Math.scalb(1f, e - 15)
            }
            return if (s == 1) -v else v
        }

        fun softmaxInPlace(x: FloatArray) {
            var mx = Float.NEGATIVE_INFINITY; for (v in x) if (v > mx) mx = v
            var s = 0f; for (i in x.indices) { x[i] = exp(x[i] - mx); s += x[i] }
            for (i in x.indices) x[i] /= s
        }

        /** Exact GELU (with erf), as PyTorch's default. */
        fun gelu(x: FloatArray) { for (i in x.indices) { val v = x[i]; x[i] = 0.5f * v * (1f + erf(v / 1.4142135f)) } }
        fun erf(x: Float): Float {
            // Abramowitz and Stegun 7.1.26, error under 1.5e-7
            val t = 1f / (1f + 0.3275911f * abs(x))
            val y = 1f - (((((1.0614054f * t - 1.4531521f) * t) + 1.4214138f) * t - 0.28449672f) * t + 0.2548296f) * t * exp(-x * x)
            return if (x >= 0) y else -y
        }
    }
}
