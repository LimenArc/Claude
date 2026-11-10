package dev.gpt2interp

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/** The general tokenizer must match Hugging Face's ids for every supported tokenizer family. */
class HfTokenizerTest {
    @Test
    fun matchesReferenceIds() {
        val files = File("src/test/resources").listFiles { f -> f.name.startsWith("tok_") }!!.sorted()
        val failures = mutableListOf<String>()
        for (f in files) {
            val spec = JSONObject(f.readText())
            val tj = File(spec.getString("path"))
            if (!tj.exists()) { println("skip ${f.name}: tokenizer.json not on this machine"); continue }
            val tok = HfTokenizer(tj.readText())
            val cases = spec.getJSONArray("cases")
            var bad = 0
            for (i in 0 until cases.length()) {
                val c = cases.getJSONObject(i)
                val ids = c.getJSONArray("ids")
                val expected = IntArray(ids.length()) { ids.getInt(it) }
                val got = tok.encode(c.getString("text"))
                if (!expected.contentEquals(got)) { bad++; failures += "${f.name}: ${c.getString("text").take(30)} expected ${expected.toList()} got ${got.toList()}" }
                else if (tok.decode(got) != c.getString("text") && tok.decode(got) != java.text.Normalizer.normalize(c.getString("text"), java.text.Normalizer.Form.NFC)) { bad++; failures += "${f.name}: decode mismatch for ${c.getString("text").take(30)}" }
            }
            println("${f.name}: ${cases.length() - bad}/${cases.length()} ok")
        }
        failures.take(20).forEach { println("  FAIL $it") }
        assertEquals(emptyList<String>(), failures)
    }
}
