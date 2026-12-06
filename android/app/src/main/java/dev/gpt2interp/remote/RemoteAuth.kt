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

    data class Session(val token: String, val address: String, val created: Long, @Volatile var lastSeen: Long)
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

    fun check(token: String?): Session? {
        if (token.isNullOrEmpty()) return null
        val s = sessions[token] ?: return null
        s.lastSeen = clock()
        return s
    }

    fun signOut(token: String) { sessions.remove(token) }

    /** People seen in the last two minutes. */
    fun activeCount(): Int {
        val cut = clock() - 120_000
        return sessions.values.count { it.lastSeen >= cut }
    }

    fun sessionCount(): Int = sessions.size
}
