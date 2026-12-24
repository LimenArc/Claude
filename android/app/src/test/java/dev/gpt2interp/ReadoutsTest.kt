package dev.gpt2interp

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class ReadoutsTest {
    private fun bin(v: FloatArray): ByteArray = ByteBuffer.allocate(v.size * 4).order(ByteOrder.LITTLE_ENDIAN).apply { v.forEach { putFloat(it) } }.array()

    @Test fun probeNeedsVerifiedAndTheRightModel() {
        val v = floatArrayOf(1f, -2f, 0.5f, 0f)
        val ok = """{"hidden":4,"layers":8,"layer":3,"bias":-1.0,"maxWords":48,"amber":0.4,"red":0.7,"verified":true}"""
        val p = Readouts.parseProbe(ok, bin(v), 4, 8)!!
        assertEquals(3, p.layer); assertEquals(48, p.maxWords)
        // mean of dot products 1.0 over 2 words, bias -1 -> sigmoid(0) = 0.5
        assertEquals(0.5f, p.chance(2.0, 2)!!, 1e-6f)
        assertNull(p.chance(0.0, 0))
        assertEquals(2, p.level(0.8f)); assertEquals(1, p.level(0.5f)); assertEquals(0, p.level(0.1f))
        assertNull(Readouts.parseProbe(ok.replace("true", "false"), bin(v), 4, 8))
        assertNull(Readouts.parseProbe(ok, bin(v), 4, 9))
        assertNull(Readouts.parseProbe(ok, bin(v), 5, 8))
        assertNull(Readouts.parseProbe(ok, bin(floatArrayOf(1f, Float.NaN, 0f, 0f)), 4, 8))
    }

    @Test fun thinkPreset() {
        val j = """{"hidden":2,"layers":10,"layer":5,"gain":1.6,"words":8,"verified":true}"""
        val t = Readouts.parseThink(j, bin(floatArrayOf(3f, 4f)), 2, 10)!!
        assertEquals(5, t.layer); assertEquals(1.6f, t.gain, 1e-6f); assertEquals(8, t.words)
        assertNull(Readouts.parseThink(j.replace("1.6", "9"), bin(floatArrayOf(3f, 4f)), 2, 10))
        assertNull(Readouts.parseThink(j.replace("true", "false"), bin(floatArrayOf(3f, 4f)), 2, 10))
    }

    @Test fun userStartAndWords() {
        val head = intArrayOf(9, 7, 1)
        val ids = intArrayOf(5, 9, 7, 1, 20, 21, 2, 9, 7, 1, 30, 31, 32, 2)
        assertEquals(10, Readouts.userStart(ids, head))
        assertEquals(4, Readouts.userStart(ids.copyOfRange(0, 9), head))
        assertEquals(-1, Readouts.userStart(intArrayOf(1, 2), head))
        val pieces = listOf("My", " dog", "'s", " name", " is", " Bis", "cuit", ".")
        assertEquals(listOf(0 to 1, 1 to 3, 3 to 4, 4 to 5, 5 to 8), Readouts.wordSpans(0, pieces.size) { pieces[it] })
        val sh = Readouts.shares(floatArrayOf(2f, -1f, 0f, 6f))
        assertEquals(0.25f, sh[0], 1e-6f); assertEquals(0f, sh[1], 1e-6f); assertEquals(0.75f, sh[3], 1e-6f)
        assertEquals(0f, Readouts.shares(floatArrayOf(-1f, 0f)).sum(), 1e-6f)
        // the same word in the message and the reply is one unit; small words are left out
        val u = Readouts.units(listOf(Triple("What", 0 to 1, false), Triple("is", 1 to 2, false), Triple("France?", 4 to 5, false),
            Triple("The", 10 to 11, true), Triple("France", 13 to 14, true), Triple("dog's", 15 to 16, true)))
        assertEquals(listOf("France", "dog's"), u.map { it.label })
        assertEquals(listOf(4 to 5, 13 to 14), u[0].spans); assertFalse(u[0].own); assertTrue(u[1].own)
    }
}
