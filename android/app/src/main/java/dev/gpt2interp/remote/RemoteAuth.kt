package dev.gpt2interp.remote

import java.security.MessageDigest
import java.security.SecureRandom
import java.util.concurrent.ConcurrentHashMap

/**
 * The 6-digit access code and the sessions it unlocks.
 * - A new code signs everyone out.
 * - Each address gets 5 tries, then waits (1 min, doubling up to 15 min).
 * - 40 wrong tries in total across all addresses rotate the code, so guessing it
 *   through a public link can't work.
 */
class RemoteAuth(private val clock: () -> Long = System::currentTimeMillis) {
    private val rng = SecureRandom()

    @Volatile var code: String = newCode(); private set
    @Volatile var codeRotatedByGuessing = false; private set

    private val sessions = ConcurrentHashMap<String, Session>()
    private val failures = ConcurrentHashMap<String, Failure>()
    private var globalFailures = 0

    data class Session(val token: String, val address: String, val created: Long, @Volatile var lastSeen: Long, @Volatile var device: String = "Phone")
    /** One phone signed in right now, for the remote screen's list. */
    data class Device(val name: String, val address: String, val lastSeen: Long, val active: Boolean)
    private class Failure(var count: Int = 0, var lockedUntil: Long = 0, var lockMs: Long = 60_000)

    sealed class LoginResult {
        data class Ok(val token: String) : LoginResult()
        object Wrong : LoginResult()
        data class Locked(val retryInSeconds: Long) : LoginResult()
    }

    private fun newCode(): String = String.format("%06d", rng.nextInt(1_000_000))

    @Synchronized fun regenerate() {
        code = newCode()
        sessions.clear()
        failures.clear()
        globalFailures = 0
        codeRotatedByGuessing = false
    }

    @Synchronized fun login(address: String, attempt: String): LoginResult {
        val now = clock()
        val f = failures.getOrPut(address) { Failure() }
        if (now < f.lockedUntil) return LoginResult.Locked((f.lockedUntil - now + 999) / 1000)
        val ok = attempt.length == 6 && MessageDigest.isEqual(attempt.toByteArray(), code.toByteArray())
        if (ok) {
            failures.remove(address)
            val token = ByteArray(24).also { rng.nextBytes(it) }.joinToString("") { "%02x".format(it) }
            sessions[token] = Session(token, address, now, now)
            return LoginResult.Ok(token)
        }
        f.count++
        globalFailures++
        if (globalFailures >= 40) {
            regenerate()
            codeRotatedByGuessing = true
            return LoginResult.Wrong
        }
        if (f.count >= 5) {
            f.lockedUntil = now + f.lockMs
            f.lockMs = minOf(f.lockMs * 2, 15 * 60_000L)
            f.count = 0
            return LoginResult.Locked(f.lockMs / 2000)
        }
        return LoginResult.Wrong
    }

    fun check(token: String?, userAgent: String? = null): Session? {
        if (token.isNullOrEmpty()) return null
        val s = sessions[token] ?: return null
        s.lastSeen = clock()
        if (userAgent != null) s.device = deviceName(userAgent)
        return s
    }

    fun signOut(token: String) { sessions.remove(token) }

    /** People seen in the last two minutes. */
    /** Phones seen in the last 10 minutes, newest first. "Active" means seen in the last 2 minutes. */
    fun devices(): List<Device> {
        val now = clock()
        return sessions.values.filter { it.lastSeen >= now - 600_000 }.sortedByDescending { it.lastSeen }
            .map { Device(it.device, it.address, it.lastSeen, it.lastSeen >= now - 120_000) }
    }

    fun activeCount(): Int {
        val cut = clock() - 120_000
        return sessions.values.count { it.lastSeen >= cut }
    }

    fun sessionCount(): Int = sessions.size

    companion object {
        /** A plain name for the phone from its browser's User-Agent. Chrome on Android hides the model, so it says "Android phone". */
        fun deviceName(ua: String): String = when {
            ua.contains("iPad") -> "iPad"
            ua.contains("iPhone") -> "iPhone"
            ua.contains("SM-A15", ignoreCase = true) -> "Galaxy A15"
            ua.contains("Android") && ua.contains("Mobile") -> "Android phone"
            ua.contains("Android") -> "Android tablet"
            ua.contains("Macintosh") -> "Mac"
            ua.contains("Windows") -> "Windows PC"
            else -> "Phone"
        }
    }
}
