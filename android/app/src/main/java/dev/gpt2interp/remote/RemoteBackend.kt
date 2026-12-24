package dev.gpt2interp.remote

/**
 * What the iPhone page can ask the Fold to do. The server only talks to this interface,
 * so the HTTP, access-code and streaming code stays separate from the model engine.
 * V7Backend adapts the app's existing engine (GPT-2 lab + chat model) to it.
 */
interface RemoteBackend {
    fun info(): BackendInfo

    /**
     * Streams a chat reply. [emit] gets each word piece with how sure the model was of it, the words it nearly
     * picked (glass box) and, when Peek is on, the concept id lighting up.
     */
    fun chat(req: ChatRequest, emit: (ChatPiece) -> Unit, cancelled: () -> Boolean): StreamDone

    /** One full pass over the prompt with the GPT-2 lab, normal and (if any) with the changes. */
    fun labRun(prompt: String, changes: List<Change>): LabRun

    /** Logit lens and busiest neurons at one token position, with the same changes applied. */
    fun labFocus(prompt: String, changes: List<Change>, pos: Int): Focus

    fun labGenerate(prompt: String, changes: List<Change>, maxTokens: Int, temperature: Float,
                    emit: (text: String) -> Unit, cancelled: () -> Boolean): StreamDone

    fun labPatch(clean: String, corrupt: String, answer: String, wrong: String): PatchResult

    /** Induction score per [layer][head]. */
    fun labInduction(): Array<FloatArray>

    /** "Why'd it say that": which of the person's words pushed the reply word at character [WhyRequest.at]. */
    fun why(req: WhyRequest): WhyAnswer? = throw UserFacingException("This Fold can't do that yet.")

    /** Whether the Fold has its picture model downloaded. */
    fun imagineReady(): Boolean = false
    /** The Fold's GPT-2 small weights (aligned float32 file), for building the iPhone helper package; null if not downloaded. */
    fun gpt2Weights(): java.io.File? = null
    /** Where the helper package is kept. */
    fun helperDir(): java.io.File? = null
    /** GPT-2 tokenizer files from the app ("vocab.json", "merges.txt"). */
    fun tokenizerAsset(name: String): java.io.InputStream? = null

    /**
     * Makes a 512x512 picture on the Fold. [onStep] gets each step and a small JPEG of the picture so far.
     * Returns the finished picture as JPEG and the seconds it took.
     */
    fun imagine(prompt: String, steps: Int, device: String, onStep: (Int, Int, ByteArray?) -> Unit, cancelled: () -> Boolean): Pair<ByteArray, Float> =
        throw UserFacingException("Pictures aren't available on this Fold.")
}

data class BackendInfo(
    val phone: String,
    val chatReady: Boolean,
    val chatModel: String?,
    val labReady: Boolean,
    val labModel: String,
    val layers: Int,
    val heads: Int,
    val neurons: Int,
    val dials: List<Dial>,
    val concepts: List<Concept>,
    val vitals: Vitals,
    /** Chat model's layer kinds (0 = full attention, 1 = linear attention), so the page can draw the web before any word. */
    val chatKinds: List<Int> = emptyList(),
    /** Chat model's attention heads per layer, and the layer the steering dials push at (-1 until known). */
    val chatHeads: Int = 0,
    val steerLayer: Int = -1,
    val imagineReady: Boolean = false,
    /** Which of the chat model's ready-made read-outs and switches it has. */
    val features: Features = Features(),
)

/** guess: "making it up" meter; trick: "someone's trying to trick it" alarm; think: "think harder" switch; why: the tap. */
data class Features(val guess: Boolean = false, val trick: Boolean = false, val think: Boolean = false, val why: Boolean = false)

data class WhyRequest(val messages: List<ChatMessage>, val reply: String, val at: Int, val dials: Map<String, Float>)
data class WhyAnswer(val target: String, val words: List<String>, val shares: List<Float>, val autopilot: Boolean,
                     /** true: one of the reply's own earlier words; false: one of the person's. */
                     val own: List<Boolean> = List(words.size) { false })

/** Live numbers for the glass box panel. Memory in megabytes; -1 when unknown. */
data class Vitals(val appRamMb: Int, val freeRamMb: Int, val totalRamMb: Int, val tokensPerSecond: Float, val busy: Boolean)

data class ChatPiece(val text: String, val p: Float, val nearMisses: List<Scored>, val concept: String?,
                     /** The neural web for this word (engine trace), already as JSON for the page. */
                     val web: org.json.JSONObject? = null,
                     /** A web search instead of a word: {"q": query, "note": done line or absent while it runs}. */
                     val tool: org.json.JSONObject? = null,
                     /** Reading the message before the first word: (words read, words in all). */
                     val read: Pair<Int, Int>? = null,
                     /** The trick alarm once the message is read: (chance, past the red line). */
                     val trick: Pair<Float, Boolean>? = null,
                     /** "What's on its mind" while it read the message: concept ids, strongest first. */
                     val heard: List<String>? = null)

/** One steering dial; [group] is set for the ready-made ones ("Sycophancy"), [layer] is where it pushes (-1: the kit layer). */
data class Dial(val id: String, val left: String, val right: String, val group: String = "", val layer: Int = -1)
data class Concept(val id: String, val emoji: String, val label: String)

data class ChatMessage(val role: String, val text: String)
data class ChatRequest(
    val messages: List<ChatMessage>,
    /** dial id -> value in [-1, 1] */
    val dials: Map<String, Float>,
    val obsessed: String,
    val peek: Boolean,
    /** Parts of the model the guest switched off for this reply: layer, part (1 attention, 2 MLP, 3 whole), head or -1. */
    val knocks: List<Triple<Int, Int, Int>> = emptyList(),
    /** The "think harder" switch for this reply. */
    val harder: Boolean = false,
)

/** Where a reply's time went: per word inside the model and in the app, and how the message was read. */
data class SpeedInfo(val modelMs: Float, val appMs: Float, val readTps: Float, val read: Int, val reused: Int)
data class StreamDone(val tokensPerSecond: Double, val about: List<String> = emptyList(), val speed: SpeedInfo? = null,
                      /** A note for the person when the Fold is holding itself back (power saving, Light profile, heat). */
                      val hint: String? = null,
                      /** "Making it up" meter: chance it's guessing and 0 knows / 1 not sure / 2 guessing (-1 none). */
                      val guess: Float? = null, val guessLevel: Int = -1,
                      val trick: Float? = null, val trickRed: Boolean = false,
                      val harder: Boolean = false)

sealed class Change {
    abstract val layer: Int
    data class Head(override val layer: Int, val head: Int, val mean: Boolean) : Change()
    /** value == null means switch the neuron off. */
    data class Neuron(override val layer: Int, val neuron: Int, val value: Float?) : Change()
    data class Steer(override val layer: Int, val plus: String, val minus: String, val strength: Float) : Change()
}

data class Scored(val token: String, val p: Float)

data class LabRun(
    val tokens: List<String>,
    val nextNormal: List<Scored>,
    val nextChanged: List<Scored>?,
    /** [layer][head][T*T] attention pattern, row = query position, column = key position. */
    val attention: Array<Array<FloatArray>>,
    val focus: Focus,
)

data class Focus(
    /** One entry per layer (resid_pre of each block), then the final output. */
    val lens: List<Scored>,
    /** [layer] -> busiest neurons (index, activation), largest first. */
    val neurons: List<List<Pair<Int, Float>>>,
    /** Optional real wiring between glowing neurons: layerA, neuronA, layerB, neuronB, weight. */
    val edges: List<Edge> = emptyList(),
)

data class Edge(val l1: Int, val n1: Int, val l2: Int, val n2: Int, val weight: Float)

data class PatchResult(
    val tokens: List<String>,
    /** [layer][position], 1 = fully restores the clean answer, 0 = no effect. */
    val grid: Array<FloatArray>,
    val cleanDiff: Float,
    val corruptDiff: Float,
)

/** A message the page can show as-is (bad input, model not ready). */
class UserFacingException(message: String) : Exception(message)
