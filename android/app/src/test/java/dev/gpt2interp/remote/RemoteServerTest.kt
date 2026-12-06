package dev.gpt2interp.remote

import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/** The phone server, end to end over real HTTP, with a stand-in engine. Runs on the JVM (no phone needed). */
class RemoteServerTest {
    private val web = File(System.getProperty("webDir") ?: "src/main/assets/remote-web")
    private lateinit var server: RemoteServer
    private lateinit var auth: RemoteAuth
    private lateinit var backend: FakeBackend
    private val port = 18080 + (Math.random() * 1000).toInt()

    @Before fun up() {
        backend = FakeBackend(); auth = RemoteAuth()
        server = RemoteServer(port, backend, auth, { File(web, it).takeIf { f -> f.isFile }?.inputStream() })
        server.startServer()
    }
    @After fun down() { server.stop() }

    data class Res(val code: Int, val body: String, val headers: Map<String, List<String>>) { val json get() = JSONObject(body) }

    private fun call(path: String, body: JSONObject? = null, token: String? = null, headers: Map<String, String> = emptyMap(), method: String? = null): Res {
        val c = URL("http://127.0.0.1:$port$path").openConnection() as HttpURLConnection
        c.requestMethod = method ?: if (body != null) "POST" else "GET"
        token?.let { c.setRequestProperty("X-Lab-Token", it) }
        headers.forEach { (k, v) -> c.setRequestProperty(k, v) }
        if (body != null) { c.doOutput = true; c.setRequestProperty("Content-Type", "application/json"); c.outputStream.use { it.write(body.toString().toByteArray()) } }
        val code = c.responseCode
        val text = (if (code < 400) c.inputStream else c.errorStream)?.bufferedReader()?.readText() ?: ""
        return Res(code, text, c.headerFields.filterKeys { it != null })
    }
    private fun login(): String = call("/api/login", JSONObject().put("code", auth.code)).json.getString("token")
    private fun sse(path: String, body: JSONObject, token: String): List<JSONObject> =
        call(path, body, token).body.lines().filter { it.startsWith("data: ") }.map { JSONObject(it.removePrefix("data: ")) }

    @Test fun servesPageWithSecurityHeaders() {
        val r = call("/")
        assertEquals(200, r.code)
        assertTrue(r.body.contains("<html"))
        assertEquals("nosniff", r.headers["X-Content-Type-Options"]?.first())
        assertTrue(r.headers["Content-Security-Policy"]!!.first().contains("default-src 'self'"))
        assertEquals(200, call("/app.js").code)
        assertEquals(200, call("/style.css").code)
        assertEquals(404, call("/../secret").code)
        assertEquals(404, call("/.hidden.js").code)
        assertEquals(404, call("/nothing.exe").code)
    }

    @Test fun everythingNeedsTheCode() {
        for (p in listOf("/api/info", "/api/lab/attn?run=x&layer=0")) assertEquals(401, call(p).code)
        assertEquals(401, call("/api/lab/run", JSONObject().put("prompt", "hi")).code)
        assertEquals(401, call("/api/info", token = "made-up").code)
        assertEquals(401, call("/api/login", JSONObject().put("code", "000000".takeIf { it != auth.code } ?: "111111")).code)
        val t = login()
        val info = call("/api/info", token = t)
        assertEquals(200, info.code)
        assertEquals(12, info.json.getJSONObject("lab").getInt("layers"))
        assertEquals(2400, info.json.getJSONObject("vitals").getInt("appRamMb"))
        assertEquals("food", info.json.getJSONArray("concepts").getJSONObject(0).getString("id"))
    }

    @Test fun wrongCodesLockOut() {
        val wrong = if (auth.code == "123456") "654321" else "123456"
        repeat(5) { assertEquals(401, call("/api/login", JSONObject().put("code", wrong)).code) }
        val r = call("/api/login", JSONObject().put("code", auth.code))
        assertEquals("right code is refused while locked out", 401, r.code)
        assertTrue(r.json.getString("error").contains("Too many"))
    }

    @Test fun newCodeSignsEveryoneOut() {
        val t = login()
        assertEquals(200, call("/api/info", token = t).code)
        auth.regenerate()
        assertEquals(401, call("/api/info", token = t).code)
    }

    @Test fun internetGuestsBlockedUntilAllowed() {
        val tunnel = mapOf("CF-Connecting-IP" to "8.8.8.8")
        assertEquals(403, call("/", headers = tunnel).code)
        assertEquals(403, call("/api/login", JSONObject().put("code", auth.code), headers = tunnel).code)
        assertEquals(403, call("/api/hello", headers = mapOf("X-Forwarded-For" to "1.2.3.4")).code)
        server.allowInternet = true
        assertEquals(200, call("/", headers = tunnel).code)
        // the code is still needed
        assertEquals(401, call("/api/info", headers = tunnel).code)
    }

    @Test fun addressRules() {
        for (ip in listOf("127.0.0.1", "192.168.1.20", "10.0.0.5", "172.20.1.1", "100.101.102.103", "fe80::1", "fd7a:115c:a1e0::1", "::ffff:192.168.0.9"))
            assertTrue(ip, RemoteServer.isLocalAddress(ip))
        for (ip in listOf("8.8.8.8", "1.1.1.1", "2001:4860::8888", "100.128.0.1", "::ffff:8.8.8.8", "evil.example.com", ""))
            assertFalse(ip, RemoteServer.isLocalAddress(ip))
    }

    @Test fun chatStreamsGlassBoxData() {
        val t = login()
        val ev = sse("/api/chat", JSONObject().put("messages", JSONArray().put(JSONObject().put("role", "user").put("text", "hi")))
            .put("dials", JSONObject().put("pirate", 3.0).put("cheerful", -0.5)).put("obsessed", "bridges").put("peek", true), t)
        val words = ev.filter { it.has("t") }
        assertEquals(11, words.size)
        assertEquals(0.31, words[0].getDouble("p"), 1e-6)
        assertEquals(" Pasta", words[0].getJSONArray("a").getJSONArray(0).getString(0))
        assertEquals("food", words[2].getString("c"))
        val done = ev.last()
        assertTrue(done.getBoolean("done")); assertEquals(42.0, done.getDouble("tps"), 1e-6)
        val req = backend.lastChat!!
        assertEquals(1f, req.dials["pirate"]!!, 1e-6f)      // clamped to [-1, 1]
        assertEquals(-0.5f, req.dials["cheerful"]!!, 1e-6f)
        assertEquals("bridges", req.obsessed)
        assertTrue(req.peek)
    }

    @Test fun labRunThenAttentionThenFocusMatchThePage() {
        val t = login()
        val prompt = "When Mary and John went to the store, John gave a drink to"
        val run = call("/api/lab/run", JSONObject().put("prompt", prompt).put("changes", JSONArray()
            .put(JSONObject().put("kind", "head").put("layer", 9).put("head", 9).put("how", "zero"))
            .put(JSONObject().put("kind", "neuron").put("layer", 3).put("neuron", 100).put("how", "set").put("value", 5))
            .put(JSONObject().put("kind", "steer").put("layer", 6).put("plus", "love").put("minus", "hate").put("strength", 40))), t)
        assertEquals(run.body, 200, run.code)
        val r = run.json
        val n = r.getJSONArray("tokens").length()
        assertEquals(13, n)
        assertEquals(12, r.getInt("layers")); assertEquals(12, r.getInt("heads"))
        assertFalse(r.getJSONObject("next").isNull("changed"))
        assertEquals(13, r.getJSONObject("focus").getJSONArray("lens").length())
        assertEquals(12, r.getJSONObject("focus").getJSONArray("neurons").length())
        assertEquals(2, r.getJSONObject("focus").getJSONArray("edges").length())
        // the route the page calls for the attention picture
        val a = call("/api/lab/attn?run=${r.getString("run")}&layer=5", token = t)
        assertEquals(a.body, 200, a.code)
        val heads = a.json.getJSONArray("heads")
        assertEquals(12, heads.length()); assertEquals(n * n, heads.getJSONArray(0).length())
        val row = heads.getJSONArray(0); var s = 0.0; for (j in 0 until n) s += row.getDouble((n - 1) * n + j)
        assertEquals("attention row sums to 1", 1.0, s, 0.01)
        assertEquals(400, call("/api/lab/attn?run=${r.getString("run")}&layer=12", token = t).code)
        assertEquals(400, call("/api/lab/attn?run=nope&layer=1", token = t).code)
        val f = call("/api/lab/focus", JSONObject().put("run", r.getString("run")).put("pos", 3), t)
        assertEquals(200, f.code); assertEquals(13, f.json.getJSONArray("lens").length())
        assertEquals(400, call("/api/lab/focus", JSONObject().put("run", r.getString("run")).put("pos", 99), t).code)
    }

    @Test fun badChangesAreRefusedWithPlainMessages() {
        val t = login()
        fun run(c: JSONObject) = call("/api/lab/run", JSONObject().put("prompt", "hello").put("changes", JSONArray().put(c)), t)
        assertTrue(run(JSONObject().put("kind", "head").put("layer", 12).put("head", 0)).json.getString("error").contains("Layer"))
        assertTrue(run(JSONObject().put("kind", "head").put("layer", 1).put("head", 12)).json.getString("error").contains("Head"))
        assertTrue(run(JSONObject().put("kind", "neuron").put("layer", 1).put("neuron", 3072)).json.getString("error").contains("Neuron"))
        assertTrue(run(JSONObject().put("kind", "steer").put("layer", 1).put("plus", "")).json.getString("error").contains("steer"))
        assertEquals(400, call("/api/lab/run", JSONObject().put("prompt", ""), t).code)
        assertEquals(400, call("/api/lab/run", JSONObject().put("prompt", "x".repeat(601)), t).code)
    }

    @Test fun patchInductionGenerate() {
        val t = login()
        val p = call("/api/lab/patch", JSONObject().put("clean", "When Mary and John went to the store, John gave a drink to")
            .put("corrupt", "When Mary and John went to the store, Mary gave a drink to").put("answer", " Mary").put("wrong", " John"), t)
        assertEquals(200, p.code); assertEquals(12, p.json.getJSONArray("grid").length())
        val bad = call("/api/lab/patch", JSONObject().put("clean", "a b c").put("corrupt", "a b").put("answer", "x").put("wrong", "y"), t)
        assertEquals(400, bad.code); assertTrue(bad.json.getString("error").contains("same number"))
        val ind = call("/api/lab/induction", JSONObject(), t)
        assertEquals(200, ind.code); assertEquals(0.9, ind.json.getJSONArray("grid").getJSONArray(5).getDouble(1), 1e-6)
        val g = sse("/api/lab/generate", JSONObject().put("prompt", "Mary said").put("max", 3), t)
        assertEquals(3, g.count { it.has("t") }); assertTrue(g.last().getBoolean("done"))
    }

    @Test fun tooBigBodyRefused() {
        val t = login()
        val r = call("/api/lab/run", JSONObject().put("prompt", "x".repeat(70_000)), t)
        assertEquals(400, r.code)
    }

    @Test fun guestsQueueOneAtATime() {
        val t = login()
        val threads = (1..4).map { Thread { sse("/api/chat", JSONObject().put("messages", JSONArray().put(JSONObject().put("role", "user").put("text", "hi"))), t) } }
        threads.forEach { it.start() }; threads.forEach { it.join(20_000) }
        assertEquals(4, backend.chatCalls)
    }
}
