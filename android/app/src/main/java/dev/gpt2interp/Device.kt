package dev.gpt2interp

import android.app.ActivityManager
import android.content.Context
import android.content.SharedPreferences
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import kotlin.math.max
import kotlin.math.min

/** What this phone can do right now. Budget = memory a model may safely use (the rest stays for Android). */
data class DeviceProfile(
    val model: String, val sdk: Int, val abi: String, val cores: Int,
    val totalRam: Long, val availRam: Long, val budget: Long, val storageFree: Long,
    val thermal: Int, val battery: Int, val charging: Boolean,
    val bandwidthGBs: Float, val gflops: Float,
) {
    val thermalLabel: String get() = when (thermal) {
        -1 -> "unknown"; 0 -> "cool"; 1 -> "light"; 2 -> "moderate"; 3 -> "severe"; 4 -> "critical"; 5 -> "emergency"; else -> "shutdown"
    }
    val tooHot: Boolean get() = thermal >= 3
}

object DeviceProfiler {
    fun profile(ctx: Context, prefs: SharedPreferences): DeviceProfile {
        val am = ctx.getSystemService(ActivityManager::class.java)
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val total = mi.totalMem
        val avail = mi.availMem
        // Android kills cached apps to give a foreground app more, but never let a model take more than ~60%.
        val budget = max(0L, (min(total * 0.6, avail + total * 0.15) - 500e6).toLong())
        val free = runCatching { StatFs(ctx.filesDir.path).availableBytes }.getOrDefault(0L)
        val thermal = if (Build.VERSION.SDK_INT >= 29) runCatching { ctx.getSystemService(PowerManager::class.java).currentThermalStatus }.getOrDefault(-1) else -1
        val bm = ctx.getSystemService(BatteryManager::class.java)
        val battery = runCatching { bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) }.getOrDefault(-1)
        val charging = runCatching { bm.isCharging }.getOrDefault(false)
        return DeviceProfile(
            "${Build.MANUFACTURER} ${Build.MODEL}", Build.VERSION.SDK_INT, Build.SUPPORTED_ABIS.firstOrNull() ?: "?",
            Runtime.getRuntime().availableProcessors(), total, avail, budget, free, thermal, battery, charging,
            prefs.getFloat("bw", 0f), prefs.getFloat("gflops", 0f),
        )
    }
}

enum class Verdict(val label: String) { FITS("Fits"), TIGHT("Tight"), TOO_BIG("Too big") }

/** Memory a model needs. All sizes in bytes. */
data class Need(val weights: Long, val kv: Long, val training: Long, val ctx: Int) {
    val run: Long get() = weights + kv + 300_000_000L
    val train: Long get() = run + training
}

object Estimator {
    fun bytesPerParam(dtype: String) = when (dtype) { "F32" -> 4.0; "I8" -> 1.0 + 0.004; "I4" -> 0.5 + 0.125 + 0.005; else -> 2.0 }

    /** Exact-ish need from a model's shape. trainTokens = sequence length used for LoRA training. */
    fun need(params: Long, dtype: String, layers: Int, kvHeads: Int, headDim: Int, hidden: Int, inter: Int, heads: Int,
             vocab: Int, ctx: Int, trainTokens: Int = 256, kvLayers: Int = layers): Need {
        val weights = (params * bytesPerParam(dtype)).toLong()
        val kv = 2L * kvLayers * ctx * kvHeads * headDim * 4
        val t = trainTokens.toLong()
        val acts = t * layers * (6L * hidden + 4L * inter + 2L * heads * headDim + 3L * kvHeads * headDim + heads * t) * 4
        val logits = t * vocab * 4L
        val lora = layers * 8L * (4L * hidden + 2L * kvHeads * headDim + 3L * inter + 3L * hidden) * 16
        return Need(weights, kv, acts + logits + lora + 200_000_000L, ctx)
    }

    /** Rough need when only the parameter count is known (library search results). */
    fun roughNeed(params: Long, dtype: String): Need {
        val weights = (params * bytesPerParam(dtype)).toLong()
        return Need(weights, (params * 0.12).toLong().coerceAtMost(1_500_000_000L), (params * 0.6).toLong(), 4096)
    }

    fun verdict(bytes: Long, budget: Long): Verdict = when {
        budget <= 0 -> Verdict.TOO_BIG
        bytes <= budget * 0.75 -> Verdict.FITS
        bytes <= budget -> Verdict.TIGHT
        else -> Verdict.TOO_BIG
    }

    /** Generation speed is limited by reading every weight once per token. */
    fun tokensPerSecond(weightBytes: Long, d: DeviceProfile?): Float? {
        val bw = d?.bandwidthGBs ?: 0f
        if (bw <= 0f || weightBytes <= 0) return null
        return (bw * 0.55e9 / weightBytes).toFloat()
    }

    /** Seconds per LoRA training step on trainTokens tokens (forward + backward, roughly 3x a forward pass). */
    fun trainSecondsPerStep(params: Long, trainTokens: Int, d: DeviceProfile?): Float? {
        val gf = d?.gflops ?: 0f
        if (gf <= 0f) return null
        return (6.0 * params * trainTokens / (gf * 0.35e9)).toFloat()
    }

    fun gb(b: Long) = "%.1f GB".format(b / 1e9)
}

/**
 * Is the phone holding its processor back right now? Reads each core's allowed top speed against its real top speed
 * (Samsung's Light performance profile, power saving and heat all lower it), power saving, and heat.
 * Returns one plain sentence for the person, or null when nothing is holding it back (or it can't tell).
 */
object SpeedLimits {
    data class State(val capShare: Float?, val powerSave: Boolean, val thermal: Int)

    fun read(ctx: Context): State {
        var cap = 0L; var max = 0L
        for (i in 0 until 16) {
            val d = java.io.File("/sys/devices/system/cpu/cpu$i/cpufreq")
            val hw = runCatching { java.io.File(d, "cpuinfo_max_freq").readText().trim().toLong() }.getOrNull() ?: continue
            val allowed = runCatching { java.io.File(d, "scaling_max_freq").readText().trim().toLong() }.getOrNull() ?: continue
            if (hw > 0) { max += hw; cap += minOf(allowed, hw) }
        }
        val pm = ctx.getSystemService(PowerManager::class.java)
        val thermal = if (Build.VERSION.SDK_INT >= 29) runCatching { pm.currentThermalStatus }.getOrDefault(-1) else -1
        return State(if (max > 0) cap.toFloat() / max else null, runCatching { pm.isPowerSaveMode }.getOrDefault(false), thermal)
    }

    fun hint(s: State): String? = when {
        s.powerSave -> "Power saving is on, which slows the model down. Turn it off for faster replies."
        s.thermal >= 2 -> "The Fold is warm and is slowing itself down to cool off."
        s.capShare != null && s.capShare < 0.9f ->
            "The Fold is limiting its processor to about ${(s.capShare * 100).toInt()}% of full speed. If Settings, Battery, Performance profile is Light, set it to Standard for faster replies."
        else -> null
    }

    fun hint(ctx: Context): String? = hint(read(ctx))
}
