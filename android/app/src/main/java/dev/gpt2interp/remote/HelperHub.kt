package dev.gpt2interp.remote

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * iPhones as helpers. A phone that opens the page can download a compact 8-bit copy of GPT-2 small
 * (about 125 MB, made once from the Fold's own weights), run it in the browser, and, if its owner
 * switches "Help the Fold" on, take GPT-2 writing jobs from other people while the Fold is busy.
 *
 * Only plain GPT-2 writing is handed over (no knock-outs or patches), and only to a phone that has
 * asked for work in the last few seconds. A job that a helper drops goes back to the Fold.
 */
class HelperHub(private val cacheDir: File, private val weights: () -> File?) {

    class Job(val id: String, val prompt: String, val max: Int, val temperature: Float) {
        val events = LinkedBlockingQueue<JSONObject>()
        @Volatile var helper: String = ""
    }

    private class Helper(val id: String, @Volatile var name: String) {
        @Volatile var lastSeen = System.currentTimeMillis()
        @Volatile var busyWith: String? = null
    }

    private val helpers = ConcurrentHashMap<String, Helper>()
    private val pending = LinkedBlockingQueue<Job>()
    private val running = ConcurrentHashMap<String, Job>()

    /** Phones waiting for work right now (asked within the last 30 seconds and not busy). */
    fun idleHelpers(): List<String> = helpers.values.filter { System.currentTimeMillis() - it.lastSeen < 30_000 && it.busyWith == null }.map { it.name }
    fun helperNames(): List<String> = helpers.values.filter { System.currentTimeMillis() - it.lastSeen < 30_000 }.map { it.name }

    /** Hands a job to a waiting phone; null if none is free. */
    fun offer(prompt: String, max: Int, temperature: Float): Job? {
        if (idleHelpers().isEmpty()) return null
        val j = Job(UUID.randomUUID().toString().take(12), prompt, max, temperature)
        running[j.id] = j
        pending.put(j)
        return j
    }

    fun forget(j: Job) { running.remove(j.id); pending.remove(j) }

    /** A helper phone's long poll: waits up to [waitMs] for a job. */
    fun next(helperId: String, name: String, waitMs: Long): Job? {
        val h = helpers.getOrPut(helperId) { Helper(helperId, name) }
        h.name = name; h.lastSeen = System.currentTimeMillis(); h.busyWith = null
        val j = pending.poll(waitMs, TimeUnit.MILLISECONDS) ?: run { h.lastSeen = System.currentTimeMillis(); return null }
        h.busyWith = j.id; h.lastSeen = System.currentTimeMillis(); j.helper = name
        return j
    }

    /** A piece of a job's result from the helper that has it. */
    fun put(helperId: String, jobId: String, ev: JSONObject): Boolean {
        val h = helpers[helperId] ?: return false
        val j = running[jobId] ?: return false
        if (h.busyWith != jobId) return false
        h.lastSeen = System.currentTimeMillis()
        j.events.put(ev)
        if (ev.optBoolean("done") || ev.has("error")) { h.busyWith = null; running.remove(jobId) }
        return true
    }

    fun leave(helperId: String) { helpers.remove(helperId) }

    // ------------------------------------------------------------------ the 8-bit package

    /**
     * Builds (once) and returns the browser package: "GPT2WQ81", a uint32 header length, a JSON
     * header listing each tensor, then the data. Matrices are int8 with one float scale per output
     * (per column for the [in, out] layers, per row for the token embedding); the rest stays float32.
     */
    @Synchronized fun packageFile(): File? {
        val src = weights() ?: return null
        if (!src.exists()) return null
        val out = File(cacheDir, "gpt2-web-q8.bin")
        if (out.exists() && out.lastModified() >= src.lastModified() && out.length() > 100_000_000) return out
        val tmp = File(cacheDir, "gpt2-web-q8.bin.tmp")
        RandomAccessFile(src, "r").use { raf ->
            val ch = raf.channel
            val head = ch.map(FileChannel.MapMode.READ_ONLY, 0, 4096).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(8).also { head.get(it) }
            require(String(magic, Charsets.US_ASCII) == "GPT2ALN1") { "Unexpected GPT-2 file" }
            val count = head.getInt(8)
            val offs = LongArray(count) { head.getLong(16 + it * 8) }
            val list = tensorList()
            require(list.size == count) { "Unexpected GPT-2 tensor count" }
            // Header first (sizes are known up front).
            val header = JSONArray()
            var pos = 0L
            for ((name, shape) in list) {
                val n = shape.fold(1L) { a, b -> a * b }
                val q = shape.size == 2 && name != "wpe.weight"
                val o = JSONObject().put("name", name).put("shape", JSONArray(shape.toList())).put("q", q).put("off", pos)
                if (q) { pos += n; pos = (pos + 3) / 4 * 4; o.put("soff", pos); pos += 4L * (if (name == "wte.weight") shape[0] else shape[1]) }
                else pos += 4 * n
                header.put(o)
            }
            val hb = JSONObject().put("tensors", header).put("bytes", pos).toString().toByteArray(Charsets.UTF_8)
            val hlen = (hb.size + 15) / 16 * 16
            BufferedOutputStream(FileOutputStream(tmp), 1 shl 20).use { os ->
                os.write("GPT2WQ81".toByteArray(Charsets.US_ASCII))
                os.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(hlen).array())
                os.write(hb); os.write(ByteArray(hlen - hb.size) { ' '.code.toByte() })
                var written = 0L
                for ((i, t) in list.withIndex()) {
                    val (name, shape) = t
                    val n = shape.fold(1L) { a, b -> a * b }.toInt()
                    val fb = ch.map(FileChannel.MapMode.READ_ONLY, offs[i], 4L * n).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    val q = shape.size == 2 && name != "wpe.weight"
                    if (!q) {
                        val bb = ByteBuffer.allocate(4 * n).order(ByteOrder.LITTLE_ENDIAN)
                        for (k in 0 until n) bb.putFloat(fb.get(k))
                        os.write(bb.array()); written += 4L * n
                        continue
                    }
                    val rows = shape[0].toInt(); val cols = shape[1].toInt()
                    val perRow = name == "wte.weight"
                    val ns = if (perRow) rows else cols
                    val sc = FloatArray(ns)
                    for (r in 0 until rows) for (c in 0 until cols) { val v = abs(fb.get(r * cols + c)); val s = if (perRow) r else c; if (v > sc[s]) sc[s] = v }
                    for (s in 0 until ns) sc[s] = max(sc[s], 1e-8f) / 127f
                    val qb = ByteArray(n)
                    for (r in 0 until rows) for (c in 0 until cols) {
                        val s = sc[if (perRow) r else c]
                        qb[r * cols + c] = (fb.get(r * cols + c) / s).roundToInt().coerceIn(-127, 127).toByte()
                    }
                    os.write(qb); written += n
                    val pad = ((written + 3) / 4 * 4 - written).toInt(); if (pad > 0) { os.write(ByteArray(pad)); written += pad }
                    val sb = ByteBuffer.allocate(4 * ns).order(ByteOrder.LITTLE_ENDIAN); for (v in sc) sb.putFloat(v)
                    os.write(sb.array()); written += 4L * ns
                }
                check(written == pos) { "package size mismatch" }
            }
        }
        if (!tmp.renameTo(out)) { tmp.delete(); return null }
        return out
    }

    companion object {
        /** Same order as the C++ aligned file (gpt2.cpp tensorList). */
        fun tensorList(): List<Pair<String, LongArray>> {
            val D = 768L; val V = 50257L; val C = 1024L; val M = 3072L
            val v = mutableListOf("wte.weight" to longArrayOf(V, D), "wpe.weight" to longArrayOf(C, D))
            for (l in 0 until 12) {
                val p = "h.$l."
                v += p + "ln_1.weight" to longArrayOf(D); v += p + "ln_1.bias" to longArrayOf(D)
                v += p + "attn.c_attn.weight" to longArrayOf(D, 3 * D); v += p + "attn.c_attn.bias" to longArrayOf(3 * D)
                v += p + "attn.c_proj.weight" to longArrayOf(D, D); v += p + "attn.c_proj.bias" to longArrayOf(D)
                v += p + "ln_2.weight" to longArrayOf(D); v += p + "ln_2.bias" to longArrayOf(D)
                v += p + "mlp.c_fc.weight" to longArrayOf(D, M); v += p + "mlp.c_fc.bias" to longArrayOf(M)
                v += p + "mlp.c_proj.weight" to longArrayOf(M, D); v += p + "mlp.c_proj.bias" to longArrayOf(D)
            }
            v += "ln_f.weight" to longArrayOf(D); v += "ln_f.bias" to longArrayOf(D)
            return v
        }
    }
}
