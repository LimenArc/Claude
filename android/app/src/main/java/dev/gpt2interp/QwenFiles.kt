package dev.gpt2interp

import java.io.File

/** The two weight files of Qwen3-1.7B (pinned revision, checked by SHA-256). Used straight from disk, no conversion. */
object QwenFiles {
    data class Shard(val name: String, val size: Long, val sha256: String) {
        val url get() = "https://huggingface.co/Qwen/Qwen3-1.7B/resolve/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/$name"
    }
    val SHARDS = listOf(
        Shard("model-00001-of-00002.safetensors", SHARD1_SIZE, SHARD1_SHA),
        Shard("model-00002-of-00002.safetensors", SHARD2_SIZE, SHARD2_SHA),
    )
    fun file(dir: File, s: Shard) = File(dir, "qwen3-" + s.name)
    fun allPresent(dir: File) = SHARDS.all { file(dir, it).length() == it.size }
    fun partialBytes(dir: File) = SHARDS.sumOf { s ->
        val f = file(dir, s); val p = File(dir, s.name + ".part")
        if (f.exists()) f.length() else if (p.exists()) p.length() else 0L
    }
}

// Filled in from the downloaded files on the build machine (sizes in bytes, SHA-256 hex).
private const val SHARD1_SIZE = 3_441_185_608L
private const val SHARD1_SHA = "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"
private const val SHARD2_SIZE = 622_329_984L
private const val SHARD2_SHA = "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"
