package dev.gpt2interp

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Read-outs and a switch that come ready-made with a model, found and checked on a computer for that exact model in
 * this app's engine by python/studies.py, and shipped in assets/presets as <repo with / as -->.<name>.json + .bin:
 *  - guess: the "making it up" meter, a straight line through the model's inner state over the first words of its
 *    reply; high means it's guessing rather than knowing.
 *  - trick: the "someone's trying to trick it" alarm, the same kind of line over the person's message.
 *  - think: the "think harder" switch, one push at one layer for the first few words of the reply.
 * Only files marked verified (they beat the check they were tested on) are used.
 */
object Readouts {
    class Probe(val layer: Int, val v: FloatArray, val bias: Float, val maxWords: Int, val amber: Float, val red: Float) {
        /** Chance (0 to 1) from the probe's running sum and how many words it read. */
        fun chance(sum: Double, count: Int): Float? {
            if (count <= 0) return null
            val z = sum / count + bias
            return (1.0 / (1.0 + Math.exp(-z))).toFloat()
        }
        fun level(p: Float) = if (p >= red) 2 else if (p >= amber) 1 else 0
    }
    class Think(val layer: Int, val v: FloatArray, val gain: Float, val words: Int)

    private fun vec(bin: ByteArray, hidden: Int): FloatArray? {
        if (bin.size != hidden * 4) return null
        val bb = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN)
        val v = FloatArray(hidden) { bb.getFloat(it * 4) }
        return v.takeIf { a -> a.all { it.isFinite() } }
    }

    /** A probe preset, or null if it doesn't fit this model or wasn't verified. */
    fun parseProbe(metaJson: String, bin: ByteArray, hidden: Int, layers: Int): Probe? {
        val m = JSONObject(metaJson)
        if (!m.optBoolean("verified", false) || m.getInt("hidden") != hidden || m.getInt("layers") != layers) return null
        val l = m.getInt("layer"); if (l !in 0 until layers) return null
        val v = vec(bin, hidden) ?: return null
        val bias = m.getDouble("bias").toFloat(); if (!bias.isFinite()) return null
        val amber = m.optDouble("amber", m.optDouble("red", 0.5)).toFloat()
        val red = m.optDouble("red", 0.7).toFloat()
        return Probe(l, v, bias, m.optInt("maxWords", 48).coerceIn(1, 4096), amber, red)
    }

    fun parseThink(metaJson: String, bin: ByteArray, hidden: Int, layers: Int): Think? {
        val m = JSONObject(metaJson)
        if (!m.optBoolean("verified", false) || m.getInt("hidden") != hidden || m.getInt("layers") != layers) return null
        val l = m.getInt("layer"); if (l !in 0 until layers) return null
        val g = m.getDouble("gain").toFloat(); if (!(g > 0f && g <= 4f)) return null
        val w = m.getInt("words"); if (w !in 1..256) return null
        return Think(l, vec(bin, hidden) ?: return null, g, w)
    }

    fun fileBase(repo: String, name: String) = "presets/" + repo.replace("/", "--") + "." + name

    /**
     * Where the person's own words start in a prompt: just after the last user header of the chat template, or -1.
     * chatml: <|im_start|> "user" "\n"; llama3: <|start_header_id|> "user" <|end_header_id|> "\n\n"; plain: "User:".
     */
    fun userStart(ids: IntArray, head: IntArray): Int {
        if (head.isEmpty() || ids.size < head.size) return -1
        var i = ids.size - head.size
        while (i >= 0) {
            var ok = true
            for (k in head.indices) if (ids[i + k] != head[k]) { ok = false; break }
            if (ok) return i + head.size
            i--
        }
        return -1
    }

    /**
     * The words of a text as token spans: a new word starts at a piece that begins with a space or a new line, the
     * same grouping python/studies.py checked. [piece] gives each token's text.
     */
    fun wordSpans(from: Int, to: Int, piece: (Int) -> String): List<Pair<Int, Int>> {
        val out = ArrayList<Pair<Int, Int>>()
        var j = from
        while (j < to) {
            var k = j + 1
            while (k < to && !piece(k).let { it.startsWith(" ") || it.startsWith("\n") }) k++
            if ((j until k).any { piece(it).isNotBlank() }) out += j to k
            j = k
        }
        return out
    }

    /** Small words left out of "why'd it say that": taking them out only breaks the grammar (python/studies.py uses the same list). */
    val STOP = ("a an the is are was were be been am of in on at to for from by with and or but as it its this that these those what which " +
        "who whom whose where when why how do does did i me my you your we our they their he she his her him there here has have had " +
        "will would can could should so than then too very just s").split(" ").toSet()
    fun normWord(w: String): String {
        val x = w.lowercase().trim('.', ',', '!', '?', ';', ':', '\'', '"', '(', ')', '[', ']')
        return if (x.endsWith("'s")) x.dropLast(2) else x
    }
    class Unit(val label: String, val own: Boolean, val spans: List<Pair<Int, Int>>)
    /**
     * Words grouped for "why'd it say that": the same word in the message and the reply is taken out everywhere at once
     * (or each copy covers for the other); small words are left out. [words]: (text, span, is the reply's own) in order.
     */
    fun units(words: List<Triple<String, Pair<Int, Int>, Boolean>>): List<Unit> {
        val m = LinkedHashMap<String, Triple<String, Boolean, MutableList<Pair<Int, Int>>>>()
        for ((w, sp, own) in words) {
            val k = normWord(w); if (k.isEmpty() || k in STOP) continue
            m.getOrPut(k) { Triple(w.trim('.', ',', '!', '?', ';', ':', '\'', '"', '(', ')'), own, ArrayList()) }.third += sp
        }
        return m.values.map { Unit(it.first, it.second, it.third) }
    }

    /** Leave-one-out scores to shares of the push (only words that made the reply word more likely count). */
    fun shares(drops: FloatArray): FloatArray {
        val pos = FloatArray(drops.size) { maxOf(0f, drops[it]) }
        val s = pos.sum()
        return if (s <= 1e-6f) FloatArray(drops.size) else FloatArray(drops.size) { pos[it] / s }
    }
}
