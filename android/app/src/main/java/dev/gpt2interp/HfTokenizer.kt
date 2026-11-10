package dev.gpt2interp

import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.text.Normalizer
import java.util.regex.Pattern

/** Anything that turns text into token ids and back. */
interface TextTokenizer {
    fun encode(text: String): IntArray
    fun decode(ids: IntArray): String
    fun tokenText(id: Int): String = decode(intArrayOf(id))
    fun idOf(token: String): Int?
}

/**
 * A byte-level BPE tokenizer built from a Hugging Face tokenizer.json (Llama 3, SmolLM, Qwen, GPT-2 style).
 * Supported: model BPE (merges as "a b" or ["a","b"], ignore_merges), normalizer NFC, pre-tokenizers
 * Split (regex/string, Isolated/Removed), Digits, ByteLevel, Sequence; added/special tokens.
 * Anything else throws UnsupportedOperationException with a clear message.
 */
class HfTokenizer(json: String) : TextTokenizer {
    private sealed class Step {
        class Split(val p: Pattern, val remove: Boolean) : Step()
        class Digits(val individual: Boolean) : Step()
        class ByteLevel(val useRegex: Boolean, val prefixSpace: Boolean) : Step()
    }

    private val vocab = HashMap<String, Int>(200_000)
    private val decoder: Array<String?>
    private val ranks = HashMap<String, Int>(200_000)
    private val steps = ArrayList<Step>()
    private val nfc: Boolean
    private val ignoreMerges: Boolean
    private val added = HashMap<String, Int>()
    private val addedById = HashMap<Int, String>()
    private val addedPattern: Pattern?
    private val cache = HashMap<String, IntArray>()
    private val byteEncoder = CharArray(256)
    private val byteDecoder = HashMap<Char, Int>()

    init {
        val printable = (('!'.code..'~'.code) + ('¡'.code..'¬'.code) + ('®'.code..'ÿ'.code)).toSet()
        var extra = 0
        for (b in 0 until 256) {
            val c = if (b in printable) b.toChar() else (256 + extra++).toChar()
            byteEncoder[b] = c; byteDecoder[c] = b
        }
        val root = JSONObject(json)
        val model = root.getJSONObject("model")
        val type = model.optString("type", "BPE")
        if (type != "BPE") throw UnsupportedOperationException("tokenizer model '$type' is not supported yet (only byte-level BPE)")
        ignoreMerges = model.optBoolean("ignore_merges", false)
        val v = model.getJSONObject("vocab")
        var maxId = 0
        for (k in v.keys()) { val id = v.getInt(k); vocab[k] = id; if (id > maxId) maxId = id }
        val merges = model.getJSONArray("merges")
        for (i in 0 until merges.length()) {
            val m = merges.get(i)
            val key = if (m is JSONArray) m.getString(0) + " " + m.getString(1) else m as String
            ranks[key] = i
        }
        val addedArr = root.optJSONArray("added_tokens") ?: JSONArray()
        for (i in 0 until addedArr.length()) {
            val t = addedArr.getJSONObject(i)
            added[t.getString("content")] = t.getInt("id")
            addedById[t.getInt("id")] = t.getString("content")
            if (t.getInt("id") > maxId) maxId = t.getInt("id")
        }
        decoder = arrayOfNulls(maxId + 1)
        for ((k, id) in vocab) decoder[id] = k
        addedPattern = if (added.isEmpty()) null else
            Pattern.compile(added.keys.sortedByDescending { it.length }.joinToString("|") { Pattern.quote(it) })

        val norm = root.opt("normalizer")
        nfc = when {
            norm == null || norm == JSONObject.NULL -> false
            norm is JSONObject && norm.getString("type") == "NFC" -> true
            else -> throw UnsupportedOperationException("tokenizer normalizer ${(norm as JSONObject).optString("type")} is not supported yet")
        }
        fun addStep(p: JSONObject) {
            when (val t = p.getString("type")) {
                "Sequence" -> { val a = p.getJSONArray("pretokenizers"); for (i in 0 until a.length()) addStep(a.getJSONObject(i)) }
                "Split" -> {
                    val pat = p.getJSONObject("pattern")
                    val rx = if (pat.has("Regex")) Pattern.compile(translateRegex(pat.getString("Regex"))) else Pattern.compile(Pattern.quote(pat.getString("String")))
                    val behavior = p.optString("behavior", "Isolated")
                    if (p.optBoolean("invert", false) || behavior !in setOf("Isolated", "Removed")) throw UnsupportedOperationException("Split behaviour $behavior is not supported yet")
                    steps += Step.Split(rx, behavior == "Removed")
                }
                "Digits" -> steps += Step.Digits(p.optBoolean("individual_digits", false))
                "ByteLevel" -> steps += Step.ByteLevel(p.optBoolean("use_regex", true), p.optBoolean("add_prefix_space", false))
                else -> throw UnsupportedOperationException("pre-tokenizer $t is not supported yet")
            }
        }
        val pre = root.opt("pre_tokenizer")
        if (pre is JSONObject) addStep(pre)
        if (steps.none { it is Step.ByteLevel }) throw UnsupportedOperationException("only byte-level tokenizers are supported yet")
    }

    companion object {
        private const val WS = "\t\n\u000B\u000C\r\u0085\\p{Z}"
        private val GPT2_RX = Pattern.compile(translateRegex("'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"))

        /** Oniguruma/Rust regex -> Java: \s and \S become the Unicode whitespace class the originals use. */
        fun translateRegex(p: String): String {
            val sb = StringBuilder()
            var inClass = false
            var i = 0
            while (i < p.length) {
                val c = p[i]
                if (c == '\\' && i + 1 < p.length) {
                    val n = p[i + 1]
                    when {
                        n == 's' -> sb.append(if (inClass) WS else "[$WS]")
                        n == 'S' && !inClass -> sb.append("[^$WS]")
                        else -> sb.append(c).append(n)
                    }
                    i += 2; continue
                }
                if (c == '[' && !inClass) inClass = true else if (c == ']' && inClass) inClass = false
                sb.append(c); i++
            }
            return sb.toString()
        }
    }

    override fun idOf(token: String): Int? = added[token] ?: vocab[token]

    @Synchronized
    override fun encode(text: String): IntArray {
        val out = ArrayList<Int>()
        var pos = 0
        val m = addedPattern?.matcher(text)
        while (m != null && m.find()) {
            encodeOrdinary(text.substring(pos, m.start()), out)
            out += added.getValue(m.group())
            pos = m.end()
        }
        encodeOrdinary(text.substring(pos), out)
        return out.toIntArray()
    }

    private fun splitBy(pieces: List<String>, p: Pattern, remove: Boolean): List<String> {
        val res = ArrayList<String>()
        for (s in pieces) {
            val m = p.matcher(s)
            var last = 0
            while (m.find()) {
                if (m.start() > last) res += s.substring(last, m.start())
                if (!remove && m.end() > m.start()) res += m.group()
                last = m.end()
            }
            if (last < s.length) res += s.substring(last)
        }
        return res
    }

    private fun encodeOrdinary(raw: String, out: MutableList<Int>) {
        if (raw.isEmpty()) return
        var pieces = listOf(if (nfc) Normalizer.normalize(raw, Normalizer.Form.NFC) else raw)
        for (st in steps) {
            pieces = when (st) {
                is Step.Split -> splitBy(pieces, st.p, st.remove)
                is Step.Digits -> splitBy(pieces, if (st.individual) DIGIT1 else DIGITS, false)
                is Step.ByteLevel -> {
                    val pp = if (st.prefixSpace) pieces.mapIndexed { i, s -> if (i == 0 && !s.startsWith(" ")) " $s" else s } else pieces
                    if (st.useRegex) splitBy(pp, GPT2_RX, false) else pp
                }
            }
        }
        for (piece in pieces) {
            val bytes = piece.toByteArray(Charsets.UTF_8)
            val sb = StringBuilder(bytes.size)
            for (b in bytes) sb.append(byteEncoder[b.toInt() and 0xff])
            for (id in bpe(sb.toString())) out += id
        }
    }

    private val DIGIT1 = Pattern.compile("\\p{N}")
    private val DIGITS = Pattern.compile("\\p{N}+")

    private fun bpe(word: String): IntArray {
        cache[word]?.let { return it }
        if (ignoreMerges) vocab[word]?.let { val r = intArrayOf(it); cache[word] = r; return r }
        var parts: List<String> = word.map { it.toString() }
        while (parts.size > 1) {
            var best = Int.MAX_VALUE
            var bestIdx = -1
            for (i in 0 until parts.size - 1) {
                val r = ranks[parts[i] + " " + parts[i + 1]] ?: continue
                if (r < best) { best = r; bestIdx = i }
            }
            if (bestIdx < 0) break
            val a = parts[bestIdx]; val b = parts[bestIdx + 1]
            val merged = ArrayList<String>(parts.size)
            var i = 0
            while (i < parts.size) {
                if (i < parts.size - 1 && parts[i] == a && parts[i + 1] == b) { merged += a + b; i += 2 } else { merged += parts[i]; i++ }
            }
            parts = merged
        }
        val ids = IntArray(parts.size) { vocab[parts[it]] ?: error("piece not in vocab: ${parts[it]}") }
        if (cache.size < 100_000) cache[word] = ids
        return ids
    }

    override fun decode(ids: IntArray): String {
        val bytes = ByteArrayOutputStream()
        for (id in ids) {
            val a = addedById[id]
            if (a != null) { bytes.write(a.toByteArray(Charsets.UTF_8)); continue }
            val s = decoder.getOrNull(id) ?: continue
            for (c in s) byteDecoder[c]?.let { bytes.write(it) }
        }
        return String(bytes.toByteArray(), Charsets.UTF_8)
    }
}
