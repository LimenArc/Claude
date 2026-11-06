package dev.gpt2interp

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/** Milestone 2: the Kotlin tokenizer must give exactly Hugging Face's token ids. */
class TokenizerTest {
    private val assets = File("src/main/assets")
    private val tok = Gpt2Tokenizer(File(assets, "vocab.json").readText(), File(assets, "merges.txt").readText())

    @Test
    fun matchesReferenceIds() {
        val cases = JSONObject(File(assets, "tokenizer_tests.json").readText()).getJSONArray("cases")
        val failures = mutableListOf<String>()
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val text = c.getString("text")
            val ids = c.getJSONArray("ids")
            val expected = IntArray(ids.length()) { ids.getInt(it) }
            val got = tok.encode(text)
            if (!expected.contentEquals(got)) failures += "${text.take(40)}: expected ${expected.toList()} got ${got.toList()}"
            if (tok.decode(got) != text) failures += "decode round-trip failed for ${text.take(40)}"
        }
        println("tokenizer cases: ${cases.length()}, failures: ${failures.size}")
        failures.forEach { println("  FAIL $it") }
        assertEquals(emptyList<String>(), failures)
    }
}
