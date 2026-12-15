package dev.gpt2interp

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/** The Kotlin duel models must give the same numbers as the training script (ref in duel.json). */
class DuelModelTest {
    private val dir = listOf("src/main/assets/remote-web", "app/src/main/assets/remote-web", "android/app/src/main/assets/remote-web")
        .map { File(it) }.firstOrNull { File(it, "duel.bin").exists() }

    @Test fun matchesTrainingScript() {
        assumeTrue("duel.bin not in assets yet", dir != null)
        val meta = JSONObject(File(dir, "duel.json").readText())
        val models = DuelModel.load(File(dir, "duel.bin").readBytes(), meta)
        val prompt = meta.getString("ref_prompt")
        for ((kind, m) in models) {
            val ref = meta.getJSONObject("ref").getJSONObject(kind)
            m.reset()
            var last: DuelModel.Step? = null
            for (t in m.encode(prompt)) last = m.step(t)
            val logits = ref.getJSONArray("logits")
            var worst = 0f
            for (i in 0 until logits.length()) worst = maxOf(worst, abs(m.lastLogits[i] - logits.getDouble(i).toFloat()))
            assertTrue("$kind logits off by $worst", worst < 2e-2f)
            val mlp = ref.getJSONArray("mlp_last_l0")
            for (i in 0 until mlp.length()) assertEquals("$kind mlp $i", mlp.getDouble(i), last!!.layers[0].mlp[i].toDouble(), 2e-2)
            if (kind == "attention") {
                val a = ref.getJSONArray("att_last_l0_h0"); val row = last!!.layers[0].attention!![0]
                for (i in 0 until a.length()) assertEquals("att $i", a.getDouble(i), row[i].toDouble(), 2e-3)
            } else {
                val a = ref.getJSONArray("alpha_last_l0"); val al = last!!.layers[0].alpha!!
                for (i in 0 until a.length()) assertEquals("alpha $i", a.getDouble(i), al[i].toDouble(), 2e-3)
            }
            println("$kind ok, worst logit diff $worst")
        }
    }

    @Test fun halfFloats() {
        assertEquals(1f, DuelModel.half(0x3c00), 0f)
        assertEquals(-2f, DuelModel.half(0xc000), 0f)
        assertEquals(0.5f, DuelModel.half(0x3800), 0f)
        assertEquals(6.1035156e-5f, DuelModel.half(0x0400), 1e-10f)
    }
}
