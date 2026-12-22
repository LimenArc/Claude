package dev.gpt2interp

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Dials that come ready-made with a model: the sycophancy dials (flattery, caving under pushback, agreeing too fast).
 * Each one was found and checked on a computer for that exact model, in this app's engine, by python/syco_bench.py,
 * and ships in assets/presets as <repo with / as -->.syco.json (which dials passed, their layer and strength) plus
 * .syco.bin (the directions, little-endian floats). Only dials that passed the check are listed, so a model gets
 * them the moment it's downloaded, with nothing to compute on the phone.
 */
object DialPresets {
    class Dial(val id: String, val layer: Int, val gain: Float, val vec: FloatArray)

    /** The dials in a preset, or none if the files don't fit this model (another size or another number of layers). */
    fun parse(metaJson: String, bin: ByteArray, hidden: Int, layers: Int): List<Dial> {
        val meta = JSONObject(metaJson)
        if (meta.getInt("hidden") != hidden || meta.getInt("layers") != layers) return emptyList()
        val bb = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN)
        val n = bin.size / (4 * hidden)
        val ds = meta.getJSONArray("dials")
        return List(ds.length()) { ds.getJSONObject(it) }.mapNotNull { d ->
            val i = d.getInt("index"); val l = d.getInt("layer"); val g = d.getDouble("gain").toFloat()
            if (i !in 0 until n || l !in 0 until layers || !(g > 0f && g <= 2f)) return@mapNotNull null
            val v = FloatArray(hidden) { k -> bb.getFloat((i * hidden + k) * 4) }
            if (v.any { !it.isFinite() }) null else Dial(d.getString("id"), l, g, v)
        }
    }

    fun fileBase(repo: String) = "presets/" + repo.replace("/", "--") + ".syco"
}
