package dev.gpt2interp.remote

import dev.gpt2interp.Engine
import dev.gpt2interp.Gpt2Tokenizer
import dev.gpt2interp.Iv
import dev.gpt2interp.MAX_INTERNALS_TOKENS
import dev.gpt2interp.Sampling
import dev.gpt2interp.applyChanges
import dev.gpt2interp.buildWebGraph
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlin.math.abs

/**
 * The Research lab for guests on the shared link. Same GPT-2 engine, same hook points and the same maths as the
 * app's own Lab (AppViewModel.runInternals / runPatching / runInduction / addSteering), but it returns the results
 * instead of putting them on the Fold's screen. Every call holds the app's one engine lock and, when done, puts the
 * Fold's own Lab changes back on the engine ([restore]).
 */
class GuestLab(
    private val engine: () -> Engine?,
    private val tokenizer: () -> Gpt2Tokenizer?,
    private val lock: Mutex,
    private val restore: suspend () -> Unit,
) {
    private val layers = 12
    private val heads = 12
    private val dModel = 768
    private val mlp = 3072

    private fun ready(): Pair<Engine, Gpt2Tokenizer> {
        val e = engine() ?: throw UserFacingException("The GPT-2 lab model isn't set up on the Fold yet. Open the app's Lab once to set it up.")
        val t = tokenizer() ?: throw UserFacingException("The Fold is still starting up. Try again in a moment.")
        return e to t
    }

    private suspend fun <T> locked(block: suspend (Engine, Gpt2Tokenizer) -> T): T {
        val (e, t) = ready()
        return lock.withLock {
            try { block(e, t) } finally { runCatching { restore() } }
        }
    }

    private fun encode(t: Gpt2Tokenizer, text: String): IntArray {
        var ids = t.encode(text)
        if (ids.isEmpty()) ids = intArrayOf(Gpt2Tokenizer.EOT_ID)
        if (ids.size > MAX_INTERNALS_TOKENS) ids = ids.copyOfRange(ids.size - MAX_INTERNALS_TOKENS, ids.size)
        return ids
    }

    private fun top(logits: FloatArray, t: Gpt2Tokenizer, k: Int): List<Scored> {
        val p = Sampling.softmax(logits)
        return Sampling.topK(logits, k).map { Scored(t.tokenText(it), p[it]) }
    }

    /** Turns the page's changes into the app's own Iv changes. Needs the prompt for mean ablation. Caller holds the lock. */
    private suspend fun toIvs(e: Engine, t: Gpt2Tokenizer, ids: IntArray, changes: List<Change>): List<Iv> {
        if (changes.isEmpty()) return emptyList()
        var z: List<FloatArray>? = null
        suspend fun zOf(L: Int): FloatArray {
            if (z == null) {
                val names = (0 until layers).map { "blocks.$it.attn.hook_z" }
                e.clearInterventions(); e.setCache(names); e.forward(ids, 0)
                z = names.map { e.getCache(it) ?: error("missing $it") }
                e.setCache(emptyList())
            }
            return z!![L]
        }
        suspend fun meanResid(text: String, L: Int): FloatArray {
            val hook = "blocks.$L.hook_resid_pre"
            val w = t.encode(text).let { if (it.isEmpty()) intArrayOf(Gpt2Tokenizer.EOT_ID) else it }
            e.clearInterventions(); e.setCache(listOf(hook)); e.forward(w, 0)
            val a = e.getCache(hook) ?: error("missing $hook")
            e.setCache(emptyList())
            return FloatArray(dModel) { d -> (w.indices.sumOf { a[it * dModel + d].toDouble() } / w.size).toFloat() }
        }
        fun word(s: String) = if (s.startsWith(" ")) s else " $s"
        val n = ids.size
        return changes.map { c ->
            when (c) {
                is Change.Head -> {
                    val mean = if (c.mean) zOf(c.layer).let { zz -> FloatArray(64) { d -> ((0 until n).sumOf { p -> zz[p * dModel + c.head * 64 + d].toDouble() } / n).toFloat() } } else null
                    Iv.Head(c.layer, c.head, mean)
                }
                is Change.Neuron -> Iv.Neuron(c.layer, c.neuron, c.value)
                is Change.Steer -> {
                    val a = meanResid(word(c.plus), c.layer)
                    val b = meanResid(if (c.minus.isBlank()) " the" else word(c.minus), c.layer)
                    Iv.Steer(c.layer, FloatArray(dModel) { a[it] - b[it] }, c.strength, "\"${c.plus}\" − \"${c.minus}\"")
                }
            }
        }
    }

    private class Captured(val logits: FloatArray, val patterns: List<FloatArray>, val mlp: List<FloatArray>, val residPre: List<FloatArray>)

    private suspend fun capture(e: Engine, ids: IntArray, ivs: List<Iv>, attention: Boolean): Captured {
        val names = (0 until layers).flatMap { L ->
            listOfNotNull(if (attention) "blocks.$L.attn.hook_pattern" else null, "blocks.$L.mlp.hook_post", "blocks.$L.hook_resid_pre")
        }
        e.applyChanges(ivs)
        e.setCache(names)
        try {
            val logits = e.forward(ids, 0, allLogits = true)
            suspend fun grab(fmt: String) = (0 until layers).map { L -> e.getCache(fmt.replace("#", "$L")) ?: error("missing $fmt") }
            return Captured(logits, if (attention) grab("blocks.#.attn.hook_pattern") else emptyList(),
                grab("blocks.#.mlp.hook_post"), grab("blocks.#.hook_resid_pre"))
        } finally {
            e.setCache(emptyList())
        }
    }

    private fun lastRow(all: FloatArray, n: Int, pos: Int): FloatArray {
        val v = all.size / n
        return all.copyOfRange(pos * v, (pos + 1) * v)
    }

    private suspend fun focus(e: Engine, t: Gpt2Tokenizer, c: Captured, n: Int, pos: Int): Focus {
        val rows = FloatArray(layers * dModel)
        for (L in 0 until layers) System.arraycopy(c.residPre[L], pos * dModel, rows, L * dModel, dModel)
        val lens = e.topTokens(rows, layers, true, 1).map { Scored(t.tokenText(it[0].first), it[0].second) } +
            top(lastRow(c.logits, n, pos), t, 1)
        val acts = (0 until layers).map { L -> c.mlp[L].copyOfRange(pos * mlp, (pos + 1) * mlp) }
        val g = buildWebGraph(acts) { la, a, lb, b -> e.connect(la, a, lb, b) }
        val neurons = (0 until layers).map { L -> g.active[L].map { it to acts[L][it] } }
        val edges = g.eLayer.indices.map { i -> Edge(g.eLayer[i], g.eFrom[i], g.eLayer[i] + 1, g.eTo[i], g.eW[i]) }
        return Focus(lens, neurons, edges)
    }

    suspend fun run(prompt: String, changes: List<Change>): LabRun = locked { e, t ->
        val ids = encode(t, prompt)
        val n = ids.size
        val ivs = toIvs(e, t, ids, changes)
        e.clearInterventions()
        val normal = if (ivs.isNotEmpty()) e.forward(ids, 0) else null
        val c = capture(e, ids, ivs, attention = true)
        val last = lastRow(c.logits, n, n - 1)
        val attn = Array(layers) { L -> Array(heads) { h -> c.patterns[L].copyOfRange(h * n * n, (h + 1) * n * n) } }
        LabRun(ids.map { t.tokenText(it) }, top(normal ?: last, t, 10), if (normal != null) top(last, t, 10) else null, attn, focus(e, t, c, n, n - 1))
    }

    suspend fun focusAt(prompt: String, changes: List<Change>, pos: Int): Focus = locked { e, t ->
        val ids = encode(t, prompt)
        if (pos !in ids.indices) throw UserFacingException("Bad position.")
        val c = capture(e, ids, toIvs(e, t, ids, changes), attention = false)
        focus(e, t, c, ids.size, pos)
    }

    suspend fun generate(prompt: String, changes: List<Change>, max: Int, temperature: Float,
                         emit: (String) -> Unit, cancelled: () -> Boolean): StreamDone = locked { e, t ->
        val ids = encode(t, prompt).toMutableList()
        e.applyChanges(toIvs(e, t, ids.toIntArray(), changes))
        val gen = ArrayList<Int>()
        var sent = ""
        var logits = e.forward(ids.toIntArray(), 0)
        val t0 = System.nanoTime()
        while (gen.size < max && ids.size < 1024 && !cancelled()) {
            val next = Sampling.sample(logits, temperature)
            if (next == Gpt2Tokenizer.EOT_ID) break
            ids += next; gen += next
            val text = t.decode(gen.toIntArray())
            emit(if (text.startsWith(sent)) text.substring(sent.length) else t.tokenText(next))
            sent = text
            logits = e.forward(intArrayOf(next), ids.size - 1)
        }
        StreamDone(gen.size / maxOf((System.nanoTime() - t0) / 1e9, 1e-3))
    }

    /** Same as the app's activation patching: patch the clean resid_pre into the corrupted run, one layer and position at a time. */
    suspend fun patch(cleanText: String, corruptText: String, answer: String, wrongText: String): PatchResult = locked { e, t ->
        val clean = t.encode(cleanText); val corrupt = t.encode(corruptText)
        if (clean.isEmpty() || clean.size != corrupt.size)
            throw UserFacingException("Both prompts must have the same number of tokens (now ${clean.size} and ${corrupt.size}). Swap one name for another.")
        if (clean.size > MAX_INTERNALS_TOKENS) throw UserFacingException("Prompts are too long (max $MAX_INTERNALS_TOKENS tokens).")
        fun first(s: String) = t.encode(if (s.startsWith(" ")) s else " $s").firstOrNull() ?: throw UserFacingException("Answer is empty.")
        val a = first(answer); val w = first(wrongText)
        val n = clean.size
        val names = (0 until layers).map { "blocks.$it.hook_resid_pre" }
        e.clearInterventions(); e.setCache(names)
        val lc = e.forward(clean, 0)
        val cleanResid = names.map { e.getCache(it) ?: error("missing $it") }
        e.setCache(emptyList())
        val ldClean = lc[a] - lc[w]
        val lx = e.forward(corrupt, 0)
        val ldCorrupt = lx[a] - lx[w]
        val denom = (ldClean - ldCorrupt).let { if (abs(it) < 1e-6f) 1e-6f else it }
        val grid = Array(layers) { FloatArray(n) }
        for (L in 0 until layers) for (p in 0 until n) {
            e.clearInterventions()
            e.addIntervention(names[L], 0, p, 0, dModel, cleanResid[L].copyOfRange(p * dModel, (p + 1) * dModel), 1f)
            val lg = e.forward(corrupt, 0)
            grid[L][p] = ((lg[a] - lg[w]) - ldCorrupt) / denom
        }
        PatchResult(corrupt.map { t.tokenText(it) }, grid, ldClean, ldCorrupt)
    }

    /** Same test as the app's induction check: random tokens repeated twice. */
    suspend fun induction(): Array<FloatArray> = locked { e, _ ->
        val half = 50
        val rng = kotlin.random.Random(0)
        val seq = IntArray(half) { 1000 + rng.nextInt(20000) }
        val ids = intArrayOf(Gpt2Tokenizer.EOT_ID) + seq + seq
        val n = ids.size
        val names = (0 until layers).map { "blocks.$it.attn.hook_pattern" }
        e.clearInterventions(); e.setCache(names); e.forward(ids, 0)
        val pats = names.map { e.getCache(it) ?: error("missing $it") }
        e.setCache(emptyList())
        Array(layers) { L -> FloatArray(heads) { h ->
            var s = 0.0
            for (i in half + 1 until n) s += pats[L][(h * n + i) * n + (i - half + 1)]
            (s / (n - half - 1)).toFloat()
        } }
    }
}
