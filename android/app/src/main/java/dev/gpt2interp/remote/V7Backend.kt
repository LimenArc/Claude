package dev.gpt2interp.remote

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import dev.gpt2interp.LmHub
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.util.concurrent.LinkedBlockingQueue

/** Memory and speed for the glass box panel, read cheaply (no engine lock). */
object VitalsReader {
    /** Resident memory of this app in MB (includes the model weights it has paged in). */
    fun appRamMb(): Int = runCatching {
        File("/proc/self/status").useLines { lines ->
            lines.first { it.startsWith("VmRSS:") }.filter(Char::isDigit).toLong().div(1024).toInt()
        }
    }.getOrDefault(-1)

    fun read(ctx: Context, tokensPerSecond: Float, busy: Boolean): Vitals {
        val mi = ActivityManager.MemoryInfo()
        runCatching { (ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mi) }
        return Vitals(appRamMb(), (mi.availMem / (1 shl 20)).toInt(), (mi.totalMem / (1 shl 20)).toInt(), tokensPerSecond, busy)
    }
}

/**
 * Connects the shared link to the app's existing engine: chat goes to [LmHub] (the phone's chat model with its
 * Peek concepts and dials), the Research lab goes to [GuestLab] (the GPT-2 engine). Calls arrive on the web
 * server's threads, which are allowed to block, so the suspend functions are run with runBlocking.
 */
class V7Backend(
    private val ctx: Context,
    private val hub: LmHub,
    private val lab: GuestLab,
    private val labReady: () -> Boolean,
    private val lock: kotlinx.coroutines.sync.Mutex,
    private val image: dev.gpt2interp.ImageHub? = null,
) : RemoteBackend {

    /** The chat model's dials (the ready-made sycophancy dials depend on which model it is, so this is read each time). */
    private val dials: List<Dial> get() {
        val layers = hub.presetDials(hub.chatEntry()).associate { it.id to it.layer }
        return hub.dialDefs.map { val id = it.getString("id")
            Dial(id, it.getString("low").replaceFirstChar(Char::uppercase), it.getString("high").replaceFirstChar(Char::uppercase), it.optString("group", ""), layers[id] ?: -1) }
    }
    private val concepts: List<Concept> by lazy {
        val a = hub.conceptDefs.getJSONArray("peek")
        List(a.length()) { a.getJSONObject(it).let { o -> Concept(o.getString("label"), o.getString("emoji"), o.getString("label")) } }
    }

    override fun info(): BackendInfo {
        val model = hub.guestModelLabel()
        return BackendInfo(
            phone = Build.MODEL ?: "Android",
            chatReady = model != null, chatModel = model,
            labReady = labReady(), labModel = "GPT-2 small", layers = 12, heads = 12, neurons = 3072,
            dials = dials, concepts = concepts,
            vitals = VitalsReader.read(ctx, hub.liveSpeed, lock.isLocked),
            chatKinds = hub.webKinds()?.toList() ?: emptyList(),
            chatHeads = hub.chatEntry()?.heads ?: 0,
            steerLayer = hub.brainKit?.takeIf { it.modelId == hub.chatEntry()?.id }?.steerLayer ?: -1,
            imagineReady = imagineReady(),
            features = hub.chatEntry().let { e -> Features(hub.guessProbe(e) != null, hub.trickProbe(e) != null, hub.thinkPreset(e) != null, e != null) },
        )
    }

    override fun chat(req: ChatRequest, emit: (ChatPiece) -> Unit, cancelled: () -> Boolean): StreamDone {
        if (hub.guestModelLabel() == null) throw UserFacingException("No chat model on the Fold yet. Download one in the app first.")
        val counts = HashMap<String, Int>()
        // The reply is written off the main thread (screen state is safe to update from there) and handed over
        // through a queue, so a slow network never holds up the Fold's screen.
        val queue = LinkedBlockingQueue<Any>()
        val done = Any()
        val sink = LmHub.GuestSink(req.peek, cancelled) { piece, info, c, trace ->
            val concept = if (c >= 0) concepts.getOrNull(c)?.id else null
            queue.put(ChatPiece(piece, info.p, info.alts.map { Scored(it.first, it.second) }, concept, trace?.toJson()))
        }
        sink.onRead = { d, n -> queue.put(ChatPiece("", 1f, emptyList(), null, read = d to n)) }
        sink.onTrick = { p, red -> queue.put(ChatPiece("", 1f, emptyList(), null, trick = p to red)) }
        sink.onHeard = { ids -> queue.put(ChatPiece("", 1f, emptyList(), null, heard = ids.mapNotNull { concepts.getOrNull(it)?.id })) }
        sink.onTool = { q, note ->
            queue.put(ChatPiece("", 1f, emptyList(), null, null, org.json.JSONObject().put("q", q).apply { if (note != null) put("note", note) }))
        }
        val history = req.messages.map { (it.role == "user") to it.text }
        // Off the main thread: on the main thread every word waited for the Fold to draw its screen (the live web) first.
        val job = CoroutineScope(Dispatchers.Default).launch {
            try { lock.withLock { hub.guestReply(history, req.dials, req.obsessed, sink, req.knocks.map { dev.gpt2interp.Knock(it.first, it.second, it.third) }, req.harder) }; queue.put(done) }
            catch (t: Throwable) { queue.put(t) }
        }
        try {
            while (true) {
                when (val x = queue.take()) {
                    done -> break
                    is ChatPiece -> { x.concept?.let { counts[it] = (counts[it] ?: 0) + 1 }; emit(x) }
                    is IllegalStateException -> throw UserFacingException(x.message ?: "The Fold couldn't answer.")
                    is Throwable -> throw x
                }
            }
        } finally {
            if (cancelled()) job.cancel()
        }
        val sp = sink.speed
        return StreamDone(sink.tokensPerSecond.toDouble(), counts.entries.sortedByDescending { it.value }.take(3).map { it.key },
            sp?.let { SpeedInfo(it.modelMs, it.appMs, it.readTps, it.read, it.reused) },
            runCatching { dev.gpt2interp.SpeedLimits.hint(ctx) }.getOrNull(),
            sink.guess, sink.guessLevel, sink.trick, sink.trickRed, req.harder && hub.thinkPreset(hub.chatEntry()) != null)
    }

    override fun why(req: WhyRequest): WhyAnswer? {
        if (hub.guestModelLabel() == null) throw UserFacingException("No chat model on the Fold yet.")
        val history = req.messages.map { (it.role == "user") to it.text }
        val r = runBlocking(Dispatchers.Default) { lock.withLock { hub.guestWhy(history, req.reply, req.at, req.dials) } } ?: return null
        return WhyAnswer(r.target, r.words, r.shares, r.autopilot, r.own)
    }

    override fun labRun(prompt: String, changes: List<Change>) = runBlocking { lab.run(prompt, changes) }
    override fun labFocus(prompt: String, changes: List<Change>, pos: Int) = runBlocking { lab.focusAt(prompt, changes, pos) }
    override fun labGenerate(prompt: String, changes: List<Change>, maxTokens: Int, temperature: Float,
                             emit: (String) -> Unit, cancelled: () -> Boolean) =
        runBlocking { lab.generate(prompt, changes, maxTokens, temperature, emit, cancelled) }
    override fun gpt2Weights() = dev.gpt2interp.ModelFiles.aligned(ctx.filesDir).takeIf { it.exists() && labReady() }
    override fun helperDir(): java.io.File = java.io.File(ctx.filesDir, "helper").apply { mkdirs() }
    override fun tokenizerAsset(name: String): java.io.InputStream? = if (name == "vocab.json" || name == "merges.txt") ctx.assets.open(name) else null
    override fun imagineReady() = image?.ready == true && dev.gpt2interp.ImageNative.ok

    override fun imagine(prompt: String, steps: Int, device: String, onStep: (Int, Int, ByteArray?) -> Unit, cancelled: () -> Boolean): Pair<ByteArray, Float> {
        val img = image ?: throw UserFacingException("Pictures aren't available on this Fold.")
        if (!imagineReady()) throw UserFacingException("The Fold doesn't have the picture model yet. Open Imagine on the Fold and get it there first.")
        if (img.busy) throw UserFacingException("The Fold is making a picture right now. Try again in a moment.")
        return runBlocking {
            val watcher = launch(Dispatchers.Default) { while (true) { if (cancelled()) { img.cancel(); break }; kotlinx.coroutines.delay(250) } }
            try {
                val pic = img.make(prompt, steps, device) { s, n, b -> onStep(s, n, b?.let { img.jpeg(android.graphics.Bitmap.createScaledBitmap(it, 256, 256, true), 70) }) }
                val bmp = android.graphics.BitmapFactory.decodeFile(pic.file.absolutePath)
                img.jpeg(bmp, 88) to pic.seconds
            } catch (e: IllegalStateException) { throw UserFacingException(e.message ?: "The picture could not be made.") }
            finally { watcher.cancel() }
        }
    }

    override fun labPatch(clean: String, corrupt: String, answer: String, wrong: String) = runBlocking { lab.patch(clean, corrupt, answer, wrong) }
    override fun labInduction(): Array<FloatArray> = runBlocking { lab.induction() }
}
