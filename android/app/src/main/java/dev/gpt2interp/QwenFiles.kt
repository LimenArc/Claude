package dev.gpt2interp

import java.io.File

/** Qwen3-1.7B weight files: the original and an abliterated copy (pinned revisions, checked by SHA-256). */
object QwenFiles {
    data class Shard(val name: String, val size: Long, val sha256: String, val url: String)
    data class Variant(val id: String, val label: String, val page: String, val gated: Boolean, val shards: List<Shard>) {
        val total: Long get() = shards.sumOf { it.size }
    }

    private const val QREV = "https://huggingface.co/Qwen/Qwen3-1.7B/resolve/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/"
    private const val AREV = "https://huggingface.co/huihui-ai/Qwen3-1.7B-abliterated/resolve/e72bde46bac62686d0d17baaf46780c76444e7a2/"

    val ORIGINAL = Variant("original", "Original", "https://huggingface.co/Qwen/Qwen3-1.7B", false, listOf(
        Shard("model-00001-of-00002.safetensors", 3_441_185_608L,
            "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5", QREV + "model-00001-of-00002.safetensors"),
        Shard("model-00002-of-00002.safetensors", 622_329_984L,
            "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9", QREV + "model-00002-of-00002.safetensors"),
    ))
    // Gated on Hugging Face (log in and accept the terms), so the user downloads it in the browser and imports it.
    val ABLITERATED = Variant("abliterated", "Abliterated", "https://huggingface.co/huihui-ai/Qwen3-1.7B-abliterated", true, listOf(
        Shard("model.safetensors", 3_441_185_608L,
            "0e0ca82899a53d9e21e1950dfec5d03fda7a62808946638625db6f4423e88951", AREV + "model.safetensors"),
    ))
    val VARIANTS = listOf(ORIGINAL, ABLITERATED)

    private fun prefix(v: Variant) = if (v == ORIGINAL) "" else "abl-"
    fun file(dir: File, v: Variant, s: Shard) = File(dir, "qwen3-" + prefix(v) + s.name)
    fun partFile(dir: File, v: Variant, s: Shard) = File(dir, prefix(v) + s.name + ".part")
    fun allPresent(dir: File, v: Variant) = v.shards.all { file(dir, v, it).length() == it.size }
    fun partialBytes(dir: File, v: Variant) = v.shards.sumOf { s ->
        val f = file(dir, v, s); val p = partFile(dir, v, s)
        if (f.exists()) f.length() else if (p.exists()) p.length() else 0L
    }
}
