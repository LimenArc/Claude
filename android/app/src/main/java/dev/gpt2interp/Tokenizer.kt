package dev.gpt2interp

import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.regex.Pattern

/**
 * GPT-2 byte-level BPE tokenizer (same results as Hugging Face's GPT-2 tokenizer).
 *
 * Steps for encoding:
 *  1. Split out the special text "<|endoftext|>" (id 50256).
 *  2. Split the rest into "pre-tokens" with GPT-2's regex (words, numbers, punctuation, spaces).
 *  3. Turn each pre-token's UTF-8 bytes into printable characters (the "byte encoder").
 *  4. Repeatedly merge the adjacent pair with the best (lowest) rank from merges.txt.
 *  5. Look up each final piece in vocab.json.
 */
class Gpt2Tokenizer(
    vocabJson: String,
    mergesTxt: String,
    private val pattern: Pattern = PATTERN,
    private val specials: Map<String, Int> = mapOf(EOT_TEXT to EOT_ID),
    private val nfc: Boolean = false,
) : TextTokenizer {
    companion object {
        const val EOT_ID = 50256
        const val EOT_TEXT = "<|endoftext|>"

        // Whitespace as the original tokenizer defines it: ASCII whitespace, U+0085,
        // and every Unicode "separator" (\p{Z}: e.g. no-break space, ideographic space).
        private const val WS = "\t\n\u000B\u000C\r\u0085\\p{Z}"
        private val PATTERN: Pattern = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^$WS\\p{L}\\p{N}]+|[$WS]+(?![^$WS])|[$WS]+"
        )
        /** Qwen2/Qwen3 pre-tokenizer: single digits, case-insensitive contractions, newline handling. */
        val QWEN_PATTERN: Pattern = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^$WS\\p{L}\\p{N}]+[\\r\\n]*" +
                "|[$WS]*[\\r\\n]+|[$WS]+(?![^$WS])|[$WS]+"
        )
    }

    private val byteEncoder = CharArray(256)
    private val byteDecoder = HashMap<Char, Int>()
    private val encoder = HashMap<String, Int>(60000)
    private val decoder: Array<String>
    private val ranks = HashMap<String, Int>(60000)
    private val cache = HashMap<String, IntArray>()
    private val specialById = specials.entries.associate { (k, v) -> v to k }
    private val specialPattern: Pattern? = if (specials.isEmpty()) null else
        Pattern.compile(specials.keys.sortedByDescending { it.length }.joinToString("|") { Pattern.quote(it) })

    val vocabSize: Int get() = decoder.size

    init {
        // Byte encoder: printable bytes map to themselves, the others to chars from U+0100 up.
        val printable = (('!'.code..'~'.code) + ('¡'.code..'¬'.code) + ('®'.code..'ÿ'.code)).toSet()
        var extra = 0
        for (b in 0 until 256) {
            val c = if (b in printable) b.toChar() else (256 + extra++).toChar()
            byteEncoder[b] = c
            byteDecoder[c] = b
        }

        val obj = JSONObject(vocabJson)
        val dec = arrayOfNulls<String>(obj.length())
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            val id = obj.getInt(k)
            encoder[k] = id
            if (id in dec.indices) dec[id] = k
        }
        decoder = Array(dec.size) { dec[it] ?: "" }

        var rank = 0
        for (line in mergesTxt.lineSequence()) {
            if (line.startsWith("#version") || line.isBlank()) continue
            ranks[line] = rank++
        }
    }

    @Synchronized
    override fun encode(text: String): IntArray {
        val out = ArrayList<Int>()
        var pos = 0
        val m = specialPattern?.matcher(text)
        while (m != null && m.find()) {
            encodeOrdinary(text.substring(pos, m.start()), out)
            out += specials.getValue(m.group())
            pos = m.end()
        }
        encodeOrdinary(text.substring(pos), out)
        return out.toIntArray()
    }

    private fun encodeOrdinary(raw: String, out: MutableList<Int>) {
        if (raw.isEmpty()) return
        val s = if (nfc) java.text.Normalizer.normalize(raw, java.text.Normalizer.Form.NFC) else raw
        val m = pattern.matcher(s)
        while (m.find()) {
            val bytes = m.group().toByteArray(Charsets.UTF_8)
            val sb = StringBuilder(bytes.size)
            for (b in bytes) sb.append(byteEncoder[b.toInt() and 0xff])
            for (id in bpe(sb.toString())) out += id
        }
    }

    private fun bpe(word: String): IntArray {
        cache[word]?.let { return it }
        var parts: List<String> = word.map { it.toString() }
        while (parts.size > 1) {
            var best = Int.MAX_VALUE
            var bestIdx = -1
            for (i in 0 until parts.size - 1) {
                val r = ranks[parts[i] + " " + parts[i + 1]] ?: continue
                if (r < best) { best = r; bestIdx = i }
            }
            if (bestIdx < 0) break
            val a = parts[bestIdx]
            val b = parts[bestIdx + 1]
            val merged = ArrayList<String>(parts.size)
            var i = 0
            while (i < parts.size) {
                if (i < parts.size - 1 && parts[i] == a && parts[i + 1] == b) { merged += a + b; i += 2 }
                else { merged += parts[i]; i++ }
            }
            parts = merged
        }
        val ids = IntArray(parts.size) { encoder[parts[it]] ?: error("piece not in vocab: ${parts[it]}") }
        if (cache.size < 100_000) cache[word] = ids
        return ids
    }

    /** Turns token ids back into text. Incomplete UTF-8 sequences become "�". */
    override fun decode(ids: IntArray): String {
        val bytes = ByteArrayOutputStream()
        for (id in ids) {
            val sp = specialById[id]
            if (sp != null) { bytes.write(sp.toByteArray(Charsets.UTF_8)); continue }
            val s = decoder.getOrNull(id) ?: continue
            for (c in s) byteDecoder[c]?.let { bytes.write(it) }
        }
        return String(bytes.toByteArray(), Charsets.UTF_8)
    }

    override fun tokenText(id: Int): String = decode(intArrayOf(id))
    override fun idOf(token: String): Int? = specials[token] ?: encoder[token]
}
