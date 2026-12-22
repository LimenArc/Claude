package dev.gpt2interp

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** The ready-made sycophancy dials: the files that ship in assets/presets, and the reader the app uses for them. */
class DialPresetsTest {
    private val assets = listOf(File("src/main/assets"), File("android/app/src/main/assets")).first { it.isDirectory }

    @Test fun readsDirectionsLayersAndStrengths() {
        val c = 4
        val bb = ByteBuffer.allocate(3 * c * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until 3 * c) bb.putFloat(i.toFloat())
        val meta = """{"hidden": 4, "layers": 10, "dials": [{"id": "flattery", "index": 0, "layer": 3, "gain": 0.2}, {"id": "agree", "index": 2, "layer": 4, "gain": 0.35}]}"""
        val d = DialPresets.parse(meta, bb.array(), c, 10)
        assertEquals(listOf("flattery", "agree"), d.map { it.id })
        assertEquals(listOf(3, 4), d.map { it.layer })
        assertEquals(0.35f, d[1].gain, 1e-6f)
        assertEquals(listOf(8f, 9f, 10f, 11f), d[1].vec.toList())
    }

    @Test fun ignoresAPresetForAnotherSizeOfModel() {
        val meta = """{"hidden": 4, "layers": 10, "dials": [{"id": "flattery", "index": 0, "layer": 3, "gain": 0.2}]}"""
        assertTrue(DialPresets.parse(meta, ByteArray(16), 8, 10).isEmpty())
        assertTrue(DialPresets.parse(meta, ByteArray(16), 4, 12).isEmpty())
        // a layer or strength out of range, or a missing vector, is dropped
        val bad = """{"hidden": 4, "layers": 10, "dials": [{"id": "a", "index": 0, "layer": 10, "gain": 0.2}, {"id": "b", "index": 0, "layer": 2, "gain": 5}, {"id": "c", "index": 1, "layer": 2, "gain": 0.2}]}"""
        assertTrue(DialPresets.parse(bad, ByteArray(16), 4, 10).isEmpty())
    }

    @Test fun shippedPresetsAreWholeAndOnlyListCheckedDials() {
        val known = JSONObject(File(assets, "concepts.json").readText()).getJSONArray("preset_dials").let { a -> List(a.length()) { a.getJSONObject(it).getString("id") } }.toSet()
        val files = File(assets, "presets").listFiles { f -> f.name.endsWith(".syco.json") }.orEmpty()
        for (f in files) {
            val meta = JSONObject(f.readText())
            val bin = File(f.path.removeSuffix(".json") + ".bin").readBytes()
            val dials = DialPresets.parse(f.readText(), bin, meta.getInt("hidden"), meta.getInt("layers"))
            assertEquals(f.name, meta.getJSONArray("dials").length(), dials.size)
            for (d in dials) {
                assertTrue("${f.name}: ${d.id}", d.id in known)
                // listed means it passed the held-out check in syco_bench.py
                val ev = meta.getJSONObject("checked").getJSONObject("eval").getJSONObject(d.id)
                assertTrue("${f.name}: ${d.id} not verified", ev.getBoolean("verified"))
                assertTrue("${f.name}: ${d.id} direction is empty", d.vec.any { it != 0f })
            }
        }
    }
}
