package dev.gpt2interp.remote

import org.json.JSONObject
import java.io.InputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

/**
 * One streamed job (a chat reply, a picture, a lab run). The job runs on its own thread and appends events; a
 * connection reads them from an index. When a phone's connection drops (Wi-Fi blip, screen locked, Safari's
 * "Load failed"), the job keeps going and the phone reconnects with [StreamRuns.resume] to get the rest, so
 * nothing is lost. While the job is quiet (reading a long message, waiting for the engine, a web search), each
 * connection sends a keep-alive comment every few seconds, so no browser or hotspot closes it as idle.
 */
class StreamRun(val id: String, val owner: String) {
    private val events = ArrayList<ByteArray>()
    private val lock = Object()
    @Volatile var finished = false; private set
    val stop = AtomicBoolean(false)
    @Volatile private var readers = 0
    @Volatile private var lastSeen = System.nanoTime()
    @Volatile var finishedAt = 0L; private set

    /** Adds an event (numbered "i", so a phone that reconnects asks for what comes after the last one it got). */
    fun add(o: JSONObject) {
        synchronized(lock) {
            if (finished) return
            o.put("i", events.size)
            events += "data: $o\n\n".toByteArray(Charsets.UTF_8)
            lock.notifyAll()
        }
    }

    fun finish() { synchronized(lock) { finished = true; finishedAt = System.nanoTime(); lock.notifyAll() } }
    fun size(): Int = synchronized(lock) { events.size }

    /** True when nobody has been reading for [ms]: the phone is gone for good, so the job can stop. */
    fun abandoned(ms: Long) = readers == 0 && (System.nanoTime() - lastSeen) / 1_000_000 > ms

    /** Should the job stop? (asked to, or nobody has come back for it). */
    fun cancelled(abandonMs: Long) = stop.get() || abandoned(abandonMs)

    /** A response body that sends events from [from] on, then ends when the job has finished. */
    fun reader(from: Int, keepAliveMs: Long): InputStream = object : InputStream() {
        private var next = from.coerceAtLeast(0)
        private var cur: ByteArray = ": ok\n\n".toByteArray()   // something right away, so the response starts at once
        private var pos = 0
        private var closed = false
        init { synchronized(lock) { readers++; lastSeen = System.nanoTime() } }

        private fun fill(): Boolean {
            synchronized(lock) {
                val until = System.nanoTime() + keepAliveMs * 1_000_000
                while (next >= events.size && !finished && !closed) {
                    val left = (until - System.nanoTime()) / 1_000_000
                    if (left <= 0) { cur = ": keep-alive\n\n".toByteArray(); pos = 0; lastSeen = System.nanoTime(); return true }
                    lock.wait(left)
                }
                lastSeen = System.nanoTime()
                if (next < events.size) { cur = events[next++]; pos = 0; return true }
                return false
            }
        }

        override fun read(): Int {
            val b = ByteArray(1)
            return if (read(b, 0, 1) < 0) -1 else b[0].toInt() and 0xff
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (len == 0) return 0
            if (pos >= cur.size && !fill()) return -1
            val n = minOf(len, cur.size - pos)
            System.arraycopy(cur, pos, b, off, n)
            pos += n
            return n
        }

        override fun close() {
            synchronized(lock) {
                if (!closed) { closed = true; readers--; lastSeen = System.nanoTime(); lock.notifyAll() }
            }
        }
    }
}

/** The jobs of everyone on the link: one live job per person and kind; finished ones are kept a little while for late reconnects. */
class StreamRuns(private val keepFinishedMs: Long = 120_000) {
    private val byId = ConcurrentHashMap<String, StreamRun>()
    private val live = ConcurrentHashMap<String, StreamRun>()   // owner|kind -> its running job

    /** A new job for [owner]; any job of the same kind still running for them is stopped (a new message replaces the old one). */
    fun start(owner: String, kind: String, id: String?): StreamRun {
        sweep()
        val rid = id?.takeIf { it.matches(Regex("[A-Za-z0-9_-]{6,40}")) } ?: java.util.UUID.randomUUID().toString()
        val run = StreamRun(rid, owner)
        live.put("$owner|$kind", run)?.stop?.set(true)
        byId["$owner|$rid"] = run
        return run
    }

    /** The job [id] of [owner], running or recently finished, or null. */
    fun find(owner: String, id: String): StreamRun? = byId["$owner|$id"]

    fun stopAll(owner: String) { live.entries.filter { it.key.startsWith("$owner|") }.forEach { it.value.stop.set(true) } }

    fun liveFor(owner: String, kind: String): StreamRun? = live["$owner|$kind"]

    /** Stops and forgets every job (as if the app restarted). */
    fun clear() { byId.values.forEach { it.stop.set(true) }; byId.clear(); live.clear() }

    private fun sweep() {
        val now = System.nanoTime()
        byId.entries.removeIf { it.value.finished && (now - it.value.finishedAt) / 1_000_000 > keepFinishedMs }
        live.entries.removeIf { it.value.finished }
    }
}
