package dev.gpt2interp

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/** The Qwen3 tokenizer (same Kotlin class, Qwen's rules) must give exactly Hugging Face's ids. */
class QwenTokenizerTest {
    private val a = File("src/main/assets")
    private val specials = JSONObject(File(a, "qwen_special.json").readText()).let { o -> o.keys().asSequence().associateWith { o.getInt(it) } }
    private val tok = Gpt2Tokenizer(File(a, "qwen_vocab.json").readText(), File(a, "qwen_merges.txt").readText(),
        Gpt2Tokenizer.QWEN_PATTERN, specials, nfc = true)

    @Test
    fun matchesReferenceIds() {
        val cases = JSONObject(File(a, "qwen_tokenizer_tests.json").readText()).getJSONArray("cases")
        val failures = mutableListOf<String>()
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val text = c.getString("text")
            val ids = c.getJSONArray("ids")
            val expected = IntArray(ids.length()) { ids.getInt(it) }
            val got = tok.encode(text)
            if (!expected.contentEquals(got)) failures += "${text.take(40)}: expected ${expected.toList()} got ${got.toList()}"
        }
        println("qwen tokenizer cases: ${cases.length()}, failures: ${failures.size}")
        failures.forEach { println("  FAIL $it") }
        assertEquals(emptyList<String>(), failures)
    }
}
