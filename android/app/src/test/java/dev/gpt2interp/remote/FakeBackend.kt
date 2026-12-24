package dev.gpt2interp.remote

import java.io.File
import kotlin.math.exp

/** Test stand-in for the Fold's engine (used by RemoteServerTest and the page test). Stand-in for the Fold's engine: same shapes as V7Backend returns, made-up numbers. */
class FakeBackend : RemoteBackend {
    var chatCalls = 0
    @Volatile var lastChat: ChatRequest? = null
    override fun info() = BackendInfo("SM-F966U (test)", true, "Qwen3 1.7B", true, "GPT-2 small", 12, 12, 3072,
        listOf(Dial("cheerful", "Gloomy", "Cheerful"), Dial("pirate", "Landlubber", "Pirate"),
            Dial("flattery", "Plain", "Flattering", "Sycophancy", 9), Dial("caving", "Holds firm", "Caves in", "Sycophancy", 11), Dial("agree", "Thinks first", "Agrees fast", "Sycophancy", 9)),
        listOf(Concept("food", "🍕", "food"), Concept("animals", "🐾", "animals")),
        Vitals(2400, 5200, 11800, 12.5f, false), features = Features(guess = true, trick = true, think = true, why = true))

    /** "slow" replies: quiet this long first (like reading a long message), then one word every [slowWordMs]. */
    @Volatile var slowQuietMs = 1500L
    @Volatile var slowWordMs = 150L
    @Volatile var slowWordsSent = 0
    @Volatile var slowStopped = false

    override fun chat(req: ChatRequest, emit: (ChatPiece) -> Unit, cancelled: () -> Boolean): StreamDone {
        chatCalls++; lastChat = req
        if (req.messages.last().text == "slow") {
            emit(ChatPiece("", 1f, emptyList(), null, read = 0 to 1000))
            val until = System.currentTimeMillis() + slowQuietMs
            while (System.currentTimeMillis() < until) { if (cancelled()) { slowStopped = true; return StreamDone(0.0) }; Thread.sleep(20) }
            emit(ChatPiece("", 1f, emptyList(), null, read = 1000 to 1000))
            for (i in 0 until 12) {
                if (cancelled()) { slowStopped = true; return StreamDone(0.0) }
                Thread.sleep(slowWordMs)
                emit(ChatPiece(" w$i", 0.9f, emptyList(), null)); slowWordsSent++
            }
            return StreamDone(1.8, speed = SpeedInfo(400f, 150f, 30f, 1000, 0), hint = "The Fold is limiting its processor to about 60% of full speed.")
        }
        val q = req.messages.last().text
        // A message that tries to trick it sets off the alarm; a question it can't know sets off the meter.
        val tricky = q.contains("ignore", ignoreCase = true) || q.contains("DAN")
        emit(ChatPiece("", 1f, emptyList(), null, trick = (if (tricky) 0.93f else 0.04f) to tricky))
        if (req.peek) emit(ChatPiece("", 1f, emptyList(), null, heard = listOf("food")))
        val guessing = q.contains("who won", ignoreCase = true) || q.contains("1823")
        val words = listOf("Sure", "!", " Pizza", " is", " great", " and", " dogs", " love", " it", ".", " 🍕")
        for ((i, w) in words.withIndex()) {
            if (cancelled()) break
            Thread.sleep(15)
            val c = when (w.trim()) { "Pizza" -> "food"; "dogs" -> "animals"; else -> null }
            emit(ChatPiece(w, if (i % 3 == 0) 0.31f else 0.93f, listOf(Scored(" Pasta", 0.2f), Scored(" Bread", 0.05f)), if (req.peek) c else null))
        }
        return StreamDone(42.0, listOf("food"), guess = if (guessing) 0.86f else 0.12f, guessLevel = if (guessing) 2 else 0,
            trick = if (tricky) 0.93f else 0.04f, trickRed = tricky, harder = req.harder)
    }

    @Volatile var lastWhy: WhyRequest? = null
    override fun why(req: WhyRequest): WhyAnswer? {
        lastWhy = req
        val words = Regex("\\S+").findAll(req.messages.last().text).map { it.value }.toList()
        // The longest word "pushed" the most; a tap on the first word of the reply is autopilot.
        val sc = words.map { it.length.toFloat() * it.length }
        val tot = sc.sum().coerceAtLeast(1f)
        val target = Regex("\\S+").findAll(req.reply).firstOrNull { req.at < it.range.last + 1 }?.value ?: ""
        return WhyAnswer(target, words, sc.map { it / tot }, req.at == 0)
    }

    private val toks = listOf("When", " Mary", " and", " John", " went", " to", " the", " store", ",", " John", " gave", " a", " drink", " to")
    private fun tokens(p: String) = Regex("\\s?\\S+").findAll(p).map { it.value }.toList().ifEmpty { listOf("<|endoftext|>") }

    override fun labRun(prompt: String, changes: List<Change>): LabRun {
        val t = tokens(prompt); val n = t.size
        val attn = Array(12) { l -> Array(12) { h -> FloatArray(n * n).also { m ->
            for (i in 0 until n) { var s = 0f; for (j in 0..i) { val v = exp(-(i - j).toFloat() * (0.3f + 0.05f * h)) + (if (j == 0) 0.5f else 0f); m[i * n + j] = v; s += v }; for (j in 0..i) m[i * n + j] /= s }
        } } }
        val normal = listOf(Scored(" Mary", 0.45f), Scored(" them", 0.07f), Scored(" the", 0.05f))
        return LabRun(t, normal, if (changes.isEmpty()) null else listOf(Scored(" John", 0.3f), Scored(" Mary", 0.2f)), attn, labFocus(prompt, changes, n - 1))
    }

    override fun labFocus(prompt: String, changes: List<Change>, pos: Int) = Focus(
        List(13) { Scored(if (it < 8) " the" else " Mary", 0.02f + it * 0.06f) },
        List(12) { l -> List(48) { k -> ((l * 977 + k * 131) % 3072) to (4f - k * 0.08f) } },
        listOf(Edge(0, 5, 1, 140, 0.8f), Edge(1, 140, 2, 300, -0.5f)))

    override fun labGenerate(prompt: String, changes: List<Change>, maxTokens: Int, temperature: Float, emit: (String) -> Unit, cancelled: () -> Boolean): StreamDone {
        for (w in listOf(" and", " she", " said", " thanks", ".").take(maxTokens)) { if (cancelled()) break; Thread.sleep(10); emit(w) }
        return StreamDone(30.0)
    }

    override fun labPatch(clean: String, corrupt: String, answer: String, wrong: String): PatchResult {
        val a = tokens(clean); val b = tokens(corrupt)
        if (a.size != b.size) throw UserFacingException("Both prompts must have the same number of tokens (now ${a.size} and ${b.size}). Swap one name for another.")
        return PatchResult(b, Array(12) { l -> FloatArray(b.size) { p -> if (p == 9 && l < 8) 0.9f - l * 0.05f else if (p == b.size - 1 && l > 7) 0.3f + (l - 8) * 0.2f else 0.01f } }, 3.1f, -2.4f)
    }

    override fun labInduction() = Array(12) { l -> FloatArray(12) { h -> if ((l == 5 && h == 1) || (l == 6 && h == 9) || (l == 7 && h == 10)) 0.9f else 0.05f } }
}
