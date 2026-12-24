package dev.gpt2interp.remote

import fi.iki.elonen.NanoHTTPD
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.net.InetAddress
import java.util.Collections
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Small web server that runs on the Fold. It serves the iPhone page from the app's assets and a
 * JSON API in front of [RemoteBackend]. Everything except the page itself and /api/hello and
 * /api/login needs a session token from the 6-digit code.
 *
 * Requests that arrive through a tunnel or from a public address count as "internet guests"
 * and are refused unless [allowInternet] is switched on in the app (off by default).
 */
class RemoteServer(
    port: Int,
    private val backend: RemoteBackend,
    val auth: RemoteAuth,
    /** Opens a file of the web page, e.g. "index.html"; null if missing. */
    private val openAsset: (String) -> InputStream?,
    private val log: (String) -> Unit = {},
) : NanoHTTPD(null, port) {

    @Volatile var allowInternet = false

    private val engine = Semaphore(1, true)
    /** iPhones that run GPT-2 themselves and take writing jobs while the Fold is busy. */
    val helpers = HelperHub(backend.helperDir() ?: File(System.getProperty("java.io.tmpdir") ?: "/tmp")) { backend.gpt2Weights() }
    private val waiting = AtomicInteger(0)
    private val requestsServed = AtomicInteger(0)
    private val activeStreams = ConcurrentHashMap<String, AtomicBoolean>()
    private val runs = Collections.synchronizedMap(object : LinkedHashMap<String, CachedRun>(8, .75f, true) {
        override fun removeEldestEntry(e: MutableMap.MutableEntry<String, CachedRun>) = size > 6
    })

    private class CachedRun(val prompt: String, val changes: List<Change>, val run: LabRun)

    fun startServer() = start(SOCKET_READ_TIMEOUT, false)

    /** Never compress a stream. NanoHTTPD gzips text types for browsers that accept it (Safari always does), and gzip holds the
     *  words back until the reply ends: the iPhone saw nothing for minutes, then Safari gave up with "Load failed". */
    override fun useGzipWhenAccepted(r: Response): Boolean =
        r.mimeType?.startsWith("text/event-stream") != true && super.useGzipWhenAccepted(r)
    fun queueLength() = waiting.get()
    fun served() = requestsServed.get()

    // ------------------------------------------------------------------ routing
    private val bodyRead = ThreadLocal<Boolean>()

    override fun serve(s: IHTTPSession): Response {
        bodyRead.set(false)
        val r = handle(s)
        // A request whose body we never read (refused before reading, or too big) would leave
        // those bytes on a kept-alive connection and spoil the next request, so close it.
        val len = s.headers["content-length"]?.toLongOrNull() ?: 0L
        if ((len > 0 || s.headers.containsKey("transfer-encoding")) && bodyRead.get() != true) r.closeConnection(true)
        return r
    }

    private fun handle(s: IHTTPSession): Response {
        val remote = s.remoteIpAddress ?: ""
        val internet = isInternet(remote, s.headers)
        if (internet && !allowInternet) {
            return json(Response.Status.FORBIDDEN, err("This Fold only lets in people on the same Wi-Fi or hotspot right now."))
        }
        val path = s.uri.substringBefore('?')
        return try {
            when {
                !path.startsWith("/api/") -> staticFile(path)
                path == "/api/hello" -> json(Response.Status.OK, JSONObject().put("app", "Fold Lab Next").put("needCode", true))
                path == "/api/login" && s.method == Method.POST -> login(s, remote, internet)
                else -> {
                    val session = auth.check(s.headers["x-lab-token"], s.headers["user-agent"])
                        ?: return json(Response.Status.UNAUTHORIZED, err("Enter the code shown on the Fold."))
                    requestsServed.incrementAndGet()
                    route(s, path, session)
                }
            }
        } catch (e: UserFacingException) {
            json(Response.Status.BAD_REQUEST, err(e.message ?: "That didn't work."))
        } catch (e: BadInput) {
            json(Response.Status.BAD_REQUEST, err(e.message ?: "Bad request."))
        } catch (e: Busy) {
            json(Response.Status.SERVICE_UNAVAILABLE, err("The Fold is busy with other people. Try again in a minute."))
        } catch (e: Throwable) {
            log("Error on $path: $e")
            json(Response.Status.INTERNAL_ERROR, err("Something went wrong on the Fold: ${e.javaClass.simpleName}"))
        }
    }

    private fun route(s: IHTTPSession, path: String, session: RemoteAuth.Session): Response = when (path) {
        "/api/info" -> json(Response.Status.OK, infoJson())
        "/api/logout" -> { auth.signOut(session.token); json(Response.Status.OK, JSONObject()) }
        "/api/chat" -> post(s) { chat(it, session.token) }
        "/api/why" -> post(s) { why(it) }
        "/api/chat/stop" -> post(s) { streams.stopAll(session.token); activeStreams[session.token]?.set(true); json(Response.Status.OK, JSONObject()) }
        "/api/stream/resume" -> post(s) { resume(it, session.token) }
        "/api/imagine" -> post(s) { imagine(it, session.token) }
        "/api/lab/run" -> post(s) { labRun(it) }
        "/api/lab/attn" -> labAttention(s)
        "/api/lab/focus" -> post(s) { labFocus(it) }
        "/api/lab/generate" -> post(s) { labGenerate(it, session.token) }
        "/api/lab/patch" -> post(s) { labPatch(it) }
        "/api/helper/vocab", "/api/helper/merges" -> {
            val name = if (path.endsWith("vocab")) "vocab.json" else "merges.txt"
            val bytes = backend.tokenizerAsset(name)?.use { it.readBytes() } ?: throw UserFacingException("No tokenizer on this Fold.")
            secure(newFixedLengthResponse(Response.Status.OK, if (name.endsWith("json")) "application/json" else "text/plain", bytes.inputStream(), bytes.size.toLong()).apply { addHeader("Cache-Control", "private, max-age=86400") })
        }
        "/api/helper/model" -> {
            val f = helpers.packageFile() ?: throw UserFacingException("The Fold needs GPT-2 downloaded first (open the Lab on the Fold once).")
            secure(newFixedLengthResponse(Response.Status.OK, "application/octet-stream", java.io.FileInputStream(f), f.length()).apply { addHeader("Cache-Control", "private, max-age=86400") })
        }
        "/api/helper/next" -> {
            val q = s.parameters
            val id = q["id"]?.firstOrNull()?.take(40)?.filter { it.isLetterOrDigit() || it == '-' } ?: throw BadInput("Missing id.")
            val name = (q["name"]?.firstOrNull() ?: "iPhone").take(24).replace(Regex("[^\\p{L}\\p{N} ._'-]"), "").ifBlank { "iPhone" }
            val j = helpers.next(session.token.take(8) + id, name, 20_000)
            json(Response.Status.OK, if (j == null) JSONObject() else JSONObject().put("job", JSONObject().put("id", j.id).put("prompt", j.prompt).put("max", j.max).put("temperature", j.temperature.toDouble())))
        }
        "/api/helper/put" -> post(s) {
            val id = it.optString("id").take(40).filter { c -> c.isLetterOrDigit() || c == '-' }
            val ev = JSONObject()
            if (it.has("t")) ev.put("t", it.optString("t").take(400))
            if (it.optBoolean("done")) ev.put("done", true).put("tps", it.optDouble("tps", 0.0))
            if (it.has("error")) ev.put("error", it.optString("error").take(200))
            json(Response.Status.OK, JSONObject().put("ok", helpers.put(session.token.take(8) + id, it.optString("job").take(20), ev)))
        }
        "/api/helper/leave" -> post(s) { helpers.leave(session.token.take(8) + it.optString("id").take(40)); json(Response.Status.OK, JSONObject()) }
        "/api/lab/induction" -> post(s) { withEngine { json(Response.Status.OK, JSONObject().put("grid", grid(backend.labInduction()))) } }
        else -> json(Response.Status.NOT_FOUND, err("No such page."))
    }

    // ------------------------------------------------------------------ handlers
    private fun login(s: IHTTPSession, remote: String, internet: Boolean): Response {
        val body = readBody(s)
        return when (val r = auth.login(remote, body.optString("code", ""))) {
            is RemoteAuth.LoginResult.Ok -> {
                log("Signed in: ${if (internet) "internet guest" else remote}")
                json(Response.Status.OK, JSONObject().put("token", r.token))
            }
            is RemoteAuth.LoginResult.Locked ->
                json(Response.Status.UNAUTHORIZED, err("Too many wrong codes. Try again in ${r.retryInSeconds} seconds.").put("retryIn", r.retryInSeconds))
            RemoteAuth.LoginResult.Wrong -> json(Response.Status.UNAUTHORIZED, err("Wrong code."))
        }
    }

    private fun infoJson(): JSONObject {
        val i = backend.info()
        return JSONObject()
            .put("phone", i.phone)
            .put("queue", waiting.get())
            .put("people", auth.activeCount())
            .put("chat", JSONObject().put("ready", i.chatReady).put("model", i.chatModel ?: JSONObject.NULL).put("kinds", JSONArray(i.chatKinds)).put("heads", i.chatHeads).put("steerLayer", i.steerLayer))
            .put("imagine", JSONObject().put("ready", i.imagineReady))
            .put("features", JSONObject().put("guess", i.features.guess).put("trick", i.features.trick).put("think", i.features.think).put("why", i.features.why))
            .put("helpers", JSONArray(helpers.helperNames()))
            .put("lab", JSONObject().put("ready", i.labReady).put("model", i.labModel).put("layers", i.layers).put("heads", i.heads).put("neurons", i.neurons))
            .put("dials", JSONArray(i.dials.map { JSONObject().put("id", it.id).put("left", it.left).put("right", it.right).put("group", it.group).put("layer", it.layer) }))
            .put("concepts", JSONArray(i.concepts.map { JSONObject().put("id", it.id).put("emoji", it.emoji).put("label", it.label) }))
            .put("vitals", JSONObject().put("appRamMb", i.vitals.appRamMb).put("freeRamMb", i.vitals.freeRamMb)
                .put("totalRamMb", i.vitals.totalRamMb).put("tps", round(i.vitals.tokensPerSecond, 1)).put("busy", i.vitals.busy || engine.availablePermits() == 0))
    }

    private fun messagesOf(b: JSONObject): List<ChatMessage> {
        val msgs = b.optJSONArray("messages") ?: throw BadInput("No messages.")
        if (msgs.length() == 0 || msgs.length() > 60) throw BadInput("Too many messages. Start a new chat.")
        return (0 until msgs.length()).map {
            val m = msgs.getJSONObject(it)
            val role = if (m.optString("role") == "assistant") "assistant" else "user"
            ChatMessage(role, m.optString("text").take(4000))
        }
    }
    private fun dialsOf(b: JSONObject): Map<String, Float> {
        val dials = HashMap<String, Float>()
        b.optJSONObject("dials")?.let { d -> d.keys().forEach { k -> dials[k.take(32)] = d.optDouble(k, 0.0).toFloat().coerceIn(-1f, 1f) } }
        return dials
    }

    /** "Why'd it say that": the person's words, each with its share of the push on the tapped reply word. */
    private fun why(b: JSONObject): Response {
        val messages = messagesOf(b)
        if (messages.last().role != "user") throw BadInput("Send the messages up to the question this reply answers.")
        val reply = b.optString("reply").take(4000)
        if (reply.isBlank()) throw BadInput("No reply to look at.")
        val at = b.optInt("at", -1).coerceIn(0, reply.length - 1)
        val r = withEngineValue { backend.why(WhyRequest(messages, reply, at, dialsOf(b))) }
            ?: throw BadInput("Couldn't work that one out. Try another word.")
        return json(Response.Status.OK, JSONObject().put("target", r.target).put("autopilot", r.autopilot)
            .put("words", JSONArray(r.words.indices.map { i -> JSONObject().put("w", r.words[i]).put("s", round(r.shares[i], 3)).put("own", r.own.getOrElse(i) { false }) })))
    }

    private fun chat(b: JSONObject, token: String): Response {
        val messages = messagesOf(b)
        val dials = dialsOf(b)
        val nl = backend.info().chatKinds.size.coerceAtLeast(1)
        val knocks = b.optJSONArray("knocks")?.let { a ->
            (0 until minOf(a.length(), 64)).mapNotNull { a.optJSONObject(it) }.map { o ->
                Triple(o.optInt("layer", -1), o.optInt("part", 3), o.optInt("head", -1))
            }.filter { it.first in 0 until nl && it.second in 1..3 }.distinct()
        } ?: emptyList()
        val req = ChatRequest(messages, dials, b.optString("obsessed", "").trim().take(60), b.optBoolean("peek", false), knocks, b.optBoolean("harder", false))
        return sse(token, "chat", b.optString("rid").takeIf { it.isNotEmpty() }) { emit, cancelled ->
            val done = backend.chat(req, { pc ->
                if (pc.read != null) emit(JSONObject().put("read", pc.read.first).put("of", pc.read.second))
                else if (pc.heard != null) emit(JSONObject().put("heard", JSONArray(pc.heard)))
                else if (pc.trick != null) emit(JSONObject().put("trick", round(pc.trick.first, 3)).put("trickRed", pc.trick.second))
                else if (pc.tool != null) emit(JSONObject().put("tool", pc.tool))
                else emit(JSONObject().put("t", pc.text).put("c", pc.concept ?: JSONObject.NULL).put("p", round(pc.p, 3))
                    .put("a", scored(pc.nearMisses)).apply { pc.web?.let { put("web", it) } })
            }, cancelled)
            emit(JSONObject().put("done", true).put("tps", done.tokensPerSecond).put("about", JSONArray(done.about)).apply {
                done.speed?.let { sp -> put("speed", JSONObject().put("model", round(sp.modelMs, 0)).put("app", round(sp.appMs, 0))
                    .put("read", sp.read).put("reused", sp.reused).put("readTps", round(sp.readTps, 1))) }
                done.hint?.let { put("hint", it) }
                done.guess?.let { put("guess", round(it, 3)).put("guessLevel", done.guessLevel) }
                done.trick?.let { put("trick", round(it, 3)).put("trickRed", done.trickRed) }
                if (done.harder) put("harder", true)
            })
        }
    }

    private fun imagine(b: JSONObject, token: String): Response {
        val text = prompt(b, "prompt")
        val steps = b.optInt("steps", 2).coerceIn(1, 4)
        val who = b.optString("device", "iPhone").take(24).replace(Regex("[^\\p{L}\\p{N} ._'-]"), "").ifBlank { "iPhone" }
        return sse(token, "imagine", b.optString("rid").takeIf { it.isNotEmpty() }) { emit, cancelled ->
            val enc = java.util.Base64.getEncoder()
            val (jpg, secs) = backend.imagine(text, steps, "Fold (for $who)", { st, n, prev ->
                emit(JSONObject().put("step", st).put("of", n).apply { prev?.let { put("preview", enc.encodeToString(it)) } })
            }, cancelled)
            emit(JSONObject().put("done", true).put("jpg", enc.encodeToString(jpg)).put("seconds", round(secs, 1)).put("device", "Fold"))
        }
    }

    private fun labRun(b: JSONObject): Response {
        val prompt = prompt(b, "prompt")
        val changes = parseChanges(b)
        val run = withEngineValue { backend.labRun(prompt, changes) }
        val id = UUID.randomUUID().toString().take(12)
        runs[id] = CachedRun(prompt, changes, run)
        val o = JSONObject()
            .put("run", id)
            .put("tokens", JSONArray(run.tokens))
            .put("layers", run.attention.size)
            .put("heads", run.attention.firstOrNull()?.size ?: 0)
            .put("next", JSONObject().put("normal", scored(run.nextNormal)).put("changed", run.nextChanged?.let { scored(it) } ?: JSONObject.NULL))
            .put("focus", focusJson(run.focus))
        return json(Response.Status.OK, o)
    }

    private fun labAttention(s: IHTTPSession): Response {
        val run = runs[s.parms["run"] ?: ""] ?: throw BadInput("That run has expired. Tap Look inside again.")
        val layer = (s.parms["layer"] ?: "").toIntOrNull()?.takeIf { it in run.run.attention.indices } ?: throw BadInput("Bad layer.")
        val heads = JSONArray()
        for (h in run.run.attention[layer]) heads.put(floats(h, 3))
        return json(Response.Status.OK, JSONObject().put("heads", heads))
    }

    private fun labFocus(b: JSONObject): Response {
        val c = runs[b.optString("run")] ?: throw BadInput("That run has expired. Tap Look inside again.")
        val pos = b.optInt("pos", -1)
        if (pos !in c.run.tokens.indices) throw BadInput("Bad position.")
        val f = withEngineValue { backend.labFocus(c.prompt, c.changes, pos) }
        return json(Response.Status.OK, focusJson(f))
    }

    private fun labGenerate(b: JSONObject, token: String): Response {
        val prompt = prompt(b, "prompt")
        val changes = parseChanges(b)
        val max = b.optInt("max", 40).coerceIn(1, 200)
        val temp = b.optDouble("temperature", 0.8).toFloat().coerceIn(0f, 2f)
        // Plain writing can go to an iPhone that offered to help, when the Fold is busy (or the person asked for it).
        if (changes.isEmpty() && (engine.availablePermits() == 0 || b.optBoolean("helper"))) {
            helpers.offer(prompt, max, temp)?.let { return helperStream(token, it, prompt, max, temp) }
        }
        return sse(token, "lab", b.optString("rid").takeIf { it.isNotEmpty() }) { emit, cancelled ->
            val done = backend.labGenerate(prompt, changes, max, temp, { t -> emit(JSONObject().put("t", t)) }, cancelled)
            emit(JSONObject().put("done", true).put("tps", done.tokensPerSecond).put("device", "Fold"))
        }
    }

    private fun labPatch(b: JSONObject): Response {
        val clean = prompt(b, "clean"); val corrupt = prompt(b, "corrupt")
        val answer = b.optString("answer").take(40); val wrong = b.optString("wrong").take(40)
        if (answer.isEmpty() || wrong.isEmpty()) throw BadInput("Type a right and a wrong answer.")
        val r = withEngineValue { backend.labPatch(clean, corrupt, answer, wrong) }
        return json(Response.Status.OK, JSONObject().put("tokens", JSONArray(r.tokens)).put("grid", grid(r.grid))
            .put("cleanDiff", r.cleanDiff.toDouble()).put("corruptDiff", r.corruptDiff.toDouble()))
    }

    // ------------------------------------------------------------------ engine queue
    /** Runs [block] while holding the one engine; refuses if too many people are already waiting. */
    private fun <T> withEngineValue(block: () -> T): T {
        if (waiting.get() >= 6) throw Busy()
        waiting.incrementAndGet()
        val got = try { engine.tryAcquire(120, TimeUnit.SECONDS) } finally { waiting.decrementAndGet() }
        if (!got) throw Busy()
        try { return block() } finally { engine.release() }
    }
    private fun withEngine(block: () -> Response): Response = withEngineValue(block)

    /** Jobs streamed to phones; a dropped connection picks up where it left off (see [StreamRun]). */
    val streams = StreamRuns()
    /** A job nobody has come back for in this long is stopped (the phone left for good). */
    var abandonMs = 90_000L
    var keepAliveMs = 5_000L

    /**
     * Streams Server-Sent Events. The job runs on its own thread and adds "data: {json}" events to a [StreamRun]; the
     * response reads them. If the connection drops, the job keeps going and the phone asks /api/stream/resume for the rest.
     */
    private fun sse(token: String, kind: String = "job", rid: String? = null, work: (emit: (JSONObject) -> Unit, cancelled: () -> Boolean) -> Unit): Response {
        // The same request again (its answer got lost on the way): carry on with the job already running, don't start over.
        if (rid != null) streams.find(token, rid)?.let { return streamResponse(it, 0) }
        if (waiting.get() >= 6) throw Busy()
        val run = streams.start(token, kind, rid)
        Thread({
            val cancelled = { run.cancelled(abandonMs) }
            try {
                waiting.incrementAndGet()
                var got = false
                try {
                    // Waiting for the engine (the Fold's own chat or another person): say so, and keep checking for a stop.
                    val until = System.nanoTime() + 120_000_000_000L
                    while (!got && System.nanoTime() < until && !cancelled()) {
                        got = engine.tryAcquire(2, TimeUnit.SECONDS)
                        if (!got) run.add(JSONObject().put("wait", true))
                    }
                } finally { waiting.decrementAndGet() }
                if (!got) { if (!cancelled()) run.add(err("The Fold is busy with other people. Try again in a minute.")); return@Thread }
                try { work(run::add, cancelled) } finally { engine.release() }
            } catch (e: UserFacingException) {
                run.add(err(e.message ?: "That didn't work."))
            } catch (e: Throwable) {
                log("Stream error: $e")
                run.add(err("Something went wrong on the Fold: ${e.javaClass.simpleName}"))
            } finally {
                run.finish()
            }
        }, "remote-stream").apply { isDaemon = true }.start()
        return streamResponse(run, 0)
    }

    private fun streamResponse(run: StreamRun, from: Int): Response {
        val r = newChunkedResponse(Response.Status.OK, "text/event-stream", run.reader(from, keepAliveMs))
        r.addHeader("Cache-Control", "no-store")
        r.addHeader("X-Accel-Buffering", "no")
        r.addHeader("X-Run", run.id)
        return secure(r)
    }

    /** The rest of a job after the event numbered [from] - 1, for a phone whose connection dropped. */
    private fun resume(b: JSONObject, token: String): Response {
        val run = streams.find(token, b.optString("rid")) ?: return json(Response.Status.GONE, err("The Fold doesn't have that reply any more (it may have restarted). Tap Retry to ask again."))
        return streamResponse(run, b.optInt("from", 0))
    }

    /** Relays a job that an iPhone helper is running; if the helper never starts or goes quiet, the Fold does it. */
    private fun helperStream(token: String, job: HelperHub.Job, prompt: String, max: Int, temp: Float): Response {
        val input = PipedInputStream(1 shl 16)
        val out = PipedOutputStream(input)
        val stop = AtomicBoolean(false)
        activeStreams[token]?.set(true)
        activeStreams[token] = stop
        Thread({
            fun send(o: JSONObject) {
                try { out.write("data: $o\n\n".toByteArray(Charsets.UTF_8)); out.flush() } catch (e: IOException) { stop.set(true) }
            }
            var got = 0
            try {
                while (!stop.get()) {
                    val ev = job.events.poll(if (got == 0) 12 else 20, TimeUnit.SECONDS) ?: break
                    if (ev.has("error")) break
                    if (ev.optBoolean("done")) { send(ev.put("device", job.helper.ifBlank { "iPhone" })); return@Thread }
                    got++; send(ev)
                }
                helpers.forget(job)
                if (stop.get()) return@Thread
                if (got > 0) { send(err("The iPhone that was helping stopped. Try again.")); return@Thread }
                // Nobody picked it up in time: the Fold does it after all.
                if (!engine.tryAcquire(120, TimeUnit.SECONDS)) { send(err("The Fold is busy with other people. Try again in a minute.")); return@Thread }
                try {
                    val done = backend.labGenerate(prompt, emptyList(), max, temp, { t -> send(JSONObject().put("t", t)) }) { stop.get() }
                    send(JSONObject().put("done", true).put("tps", done.tokensPerSecond).put("device", "Fold"))
                } finally { engine.release() }
            } catch (e: Throwable) {
                log("Helper stream error: $e"); send(err("Something went wrong on the Fold: ${e.javaClass.simpleName}"))
            } finally {
                activeStreams.remove(token, stop)
                try { out.close() } catch (_: IOException) {}
            }
        }, "helper-stream").apply { isDaemon = true }.start()
        val r = newChunkedResponse(Response.Status.OK, "text/event-stream", input)
        r.addHeader("Cache-Control", "no-store")
        r.addHeader("X-Accel-Buffering", "no")
        return secure(r)
    }

    // ------------------------------------------------------------------ input helpers
    private class BadInput(msg: String) : Exception(msg)
    private class Busy : Exception()

    private fun post(s: IHTTPSession, h: (JSONObject) -> Response): Response {
        if (s.method != Method.POST) return json(Response.Status.METHOD_NOT_ALLOWED, err("Use POST."))
        return h(readBody(s))
    }

    private fun readBody(s: IHTTPSession): JSONObject {
        val len = s.headers["content-length"]?.toLongOrNull() ?: 0L
        if (len > 64 * 1024) throw BadInput("That's too much text.")
        if (len == 0L) return JSONObject()
        val files = HashMap<String, String>()
        s.parseBody(files)
        bodyRead.set(true)
        val raw = files["postData"] ?: return JSONObject()
        return try { JSONObject(raw) } catch (e: Exception) { throw BadInput("Bad request.") }
    }

    private fun prompt(b: JSONObject, key: String): String {
        val p = b.optString(key, "")
        if (p.isBlank()) throw BadInput("Type a prompt first.")
        if (p.length > 600) throw BadInput("Keep the prompt under 600 characters.")
        return p
    }

    private fun parseChanges(b: JSONObject): List<Change> {
        val arr = b.optJSONArray("changes") ?: return emptyList()
        if (arr.length() > 24) throw BadInput("Too many changes at once.")
        val info = backend.info()
        fun layer(o: JSONObject) = o.optInt("layer", -1).also { if (it !in 0 until info.layers) throw BadInput("Layer must be 0 to ${info.layers - 1}.") }
        return (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            when (o.optString("kind")) {
                "head" -> Change.Head(layer(o), o.optInt("head", -1).also { if (it !in 0 until info.heads) throw BadInput("Head must be 0 to ${info.heads - 1}.") }, o.optString("how") == "mean")
                "neuron" -> Change.Neuron(layer(o), o.optInt("neuron", -1).also { if (it !in 0 until info.neurons) throw BadInput("Neuron must be 0 to ${info.neurons - 1}.") },
                    if (o.optString("how") == "set") o.optDouble("value", 0.0).toFloat().coerceIn(-100f, 100f) else null)
                "steer" -> Change.Steer(layer(o), o.optString("plus").take(80).also { if (it.isEmpty()) throw BadInput("Type a word to steer toward.") },
                    o.optString("minus").take(80), o.optDouble("strength", 4.0).toFloat().coerceIn(-20f, 20f))
                else -> throw BadInput("Unknown change.")
            }
        }
    }

    // ------------------------------------------------------------------ output helpers
    private fun err(msg: String) = JSONObject().put("error", msg)

    private fun scored(l: List<Scored>) = JSONArray(l.map { JSONArray().put(it.token).put(round(it.p, 4)) })

    private fun focusJson(f: Focus) = JSONObject()
        .put("lens", scored(f.lens))
        .put("neurons", JSONArray(f.neurons.map { layer -> JSONArray(layer.map { (n, v) -> JSONArray().put(n).put(round(v, 3)) }) }))
        .put("edges", JSONArray(f.edges.map { JSONArray().put(it.l1).put(it.n1).put(it.l2).put(it.n2).put(round(it.weight, 3)) }))

    private fun grid(g: Array<FloatArray>) = JSONArray(g.map { floats(it, 4) })

    private fun floats(a: FloatArray, digits: Int): JSONArray {
        val j = JSONArray()
        for (v in a) j.put(round(v, digits))
        return j
    }

    private fun round(v: Float, digits: Int): Double {
        if (v.isNaN() || v.isInfinite()) return 0.0
        val m = Math.pow(10.0, digits.toDouble())
        return Math.round(v * m) / m
    }

    private fun json(status: Response.Status, o: JSONObject): Response {
        val r = newFixedLengthResponse(status, "application/json; charset=utf-8", o.toString())
        r.addHeader("Cache-Control", "no-store")
        return secure(r)
    }

    private fun secure(r: Response): Response {
        r.addHeader("X-Content-Type-Options", "nosniff")
        r.addHeader("Referrer-Policy", "no-referrer")
        r.addHeader("X-Frame-Options", "DENY")
        r.addHeader("Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        return r
    }

    private val mime = mapOf("html" to "text/html; charset=utf-8", "js" to "text/javascript; charset=utf-8", "css" to "text/css; charset=utf-8",
        "svg" to "image/svg+xml", "woff2" to "font/woff2", "webmanifest" to "application/manifest+json", "png" to "image/png", "json" to "application/json", "bin" to "application/octet-stream")

    private fun staticFile(path: String): Response {
        val name = if (path == "/" || path.isEmpty()) "index.html" else path.removePrefix("/")
        if (!name.matches(Regex("[A-Za-z0-9._-]{1,64}")) || name.startsWith(".")) return json(Response.Status.NOT_FOUND, err("No such page."))
        val ext = name.substringAfterLast('.', "")
        val type = mime[ext] ?: return json(Response.Status.NOT_FOUND, err("No such page."))
        val stream = openAsset(name) ?: return json(Response.Status.NOT_FOUND, err("No such page."))
        val bytes = stream.use { it.readBytes() }
        val r = newFixedLengthResponse(Response.Status.OK, type, bytes.inputStream(), bytes.size.toLong())
        r.addHeader("Cache-Control", "no-cache")
        return secure(r)
    }

    companion object {
        /**
         * True when the request didn't come straight from the local network: a tunnel or proxy
         * added a forwarding header, or the address itself is public. Tailscale (100.64.0.0/10)
         * counts as local, because only devices signed in to the owner's tailnet can reach it.
         */
        fun isInternet(remote: String, headers: Map<String, String>): Boolean {
            if (listOf("cf-connecting-ip", "x-forwarded-for", "forwarded", "x-real-ip", "true-client-ip").any { headers.containsKey(it) }) return true
            return !isLocalAddress(remote)
        }

        fun isLocalAddress(ip: String): Boolean {
            val clean = ip.substringBefore('%')
            if (clean.isEmpty()) return false
            if (!clean.matches(Regex("[0-9a-fA-F:.]+"))) return false // never resolve names
            val a = try { InetAddress.getByName(clean) } catch (e: Exception) { return false }
            if (a.isLoopbackAddress || a.isSiteLocalAddress || a.isLinkLocalAddress) return true
            val b = a.address
            if (b.size == 4) {
                val o0 = b[0].toInt() and 0xff; val o1 = b[1].toInt() and 0xff
                if (o0 == 100 && o1 in 64..127) return true // carrier-grade NAT range used by Tailscale and some hotspots
            } else if (b.size == 16) {
                val first = b[0].toInt() and 0xff
                if (first == 0xfd || first == 0xfc) return true // unique local
                // IPv4-mapped (::ffff:a.b.c.d)
                if ((0 until 10).all { b[it].toInt() == 0 } && (b[10].toInt() and 0xff) == 0xff && (b[11].toInt() and 0xff) == 0xff) {
                    return isLocalAddress("${b[12].toInt() and 0xff}.${b[13].toInt() and 0xff}.${b[14].toInt() and 0xff}.${b[15].toInt() and 0xff}")
                }
            }
            return false
        }
    }
}
