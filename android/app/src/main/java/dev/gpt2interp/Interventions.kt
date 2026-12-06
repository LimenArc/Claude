package dev.gpt2interp

/** A change you make to the model. Applied at TransformerLens-named hook points. */
sealed class Iv {
    abstract val label: String

    /** Ablate attention head layer.head at blocks.{layer}.attn.hook_z (mean = 64 values, or null for zero). */
    class Head(val layer: Int, val head: Int, val mean: FloatArray?) : Iv() {
        override val label get() = "${if (mean == null) "Zero" else "Mean"}-ablate head $layer.$head"
    }

    /** Ablate one MLP neuron at blocks.{layer}.mlp.hook_post. */
    class Neuron(val layer: Int, val neuron: Int, val mean: Float?) : Iv() {
        override val label get() = "${if (mean == null) "Zero" else "Mean"}-ablate neuron L$layer N$neuron"
    }

    /** Add strength × vector to the residual stream at blocks.{layer}.hook_resid_pre, every position. */
    class Steer(val layer: Int, val vector: FloatArray, val strength: Float, val desc: String) : Iv() {
        override val label get() = "Steer at layer $layer: $desc × ${"%.1f".format(strength)}"
    }
}

/** Everything captured from one run of the prompt (one entry per layer). */
class InternalsResult(
    val ids: IntArray,
    val tokens: List<String>,
    val patterns: List<FloatArray>,                 // [12 heads][T][T]
    val mlp: List<FloatArray>,                      // [T][3072] neuron activations (after GELU)
    val z: List<FloatArray>,                        // [T][12 heads][64]
    val lens: List<List<Pair<String, Float>>>,      // [layer][position] = top token + probability
    val predicted: List<Prediction>,
    val baseline: List<Prediction>?,                // without your changes (only if there are changes)
)

class PatchResult(
    val tokens: List<String>,
    val grid: Array<FloatArray>,  // [layer][position] fraction of logit difference restored
    val cleanLd: Float,
    val corruptLd: Float,
    val answer: String,
    val wrong: String,
)

/** Sends a list of changes to the C++ engine (replacing any earlier ones). Used by the Lab and by guests on the shared link. */
suspend fun Engine.applyChanges(list: List<Iv>) {
    clearInterventions()
    for (iv in list) when (iv) {
        is Iv.Head -> addIntervention("blocks.${iv.layer}.attn.hook_z", 0, -1, iv.head * 64, 64, iv.mean ?: FloatArray(0), 1f)
        is Iv.Neuron -> addIntervention("blocks.${iv.layer}.mlp.hook_post", 0, -1, iv.neuron, 1,
            iv.mean?.let { floatArrayOf(it) } ?: FloatArray(0), 1f)
        is Iv.Steer -> addIntervention("blocks.${iv.layer}.hook_resid_pre", 1, -1, 0, 768, iv.vector, iv.strength)
    }
}
