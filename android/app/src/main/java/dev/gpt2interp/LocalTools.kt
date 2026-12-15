package dev.gpt2interp

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.math.BigDecimal
import java.math.MathContext
import java.time.ZoneId
import java.time.ZonedDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

/**
 * The tools that run on the Fold itself, with no network: calculator, current time and notes.
 * Pure Kotlin + org.json so CI checks them off the phone against python/localtools.py (same cases).
 */
object LocalTools {

    // ================================================================ calculator
    class CalcError(msg: String) : Exception(msg)

    /**
     * A small safe calculator: numbers, + - * / ^, parentheses, % (as "percent"), ! (factorial), "of" (as times),
     * functions sqrt cbrt abs sin cos tan asin acos atan ln log exp round floor ceil min max, and pi and e.
     * No variables, no code: it can't do anything but arithmetic.
     */
    fun calc(expression: String): Double {
        if (expression.length > 200) throw CalcError("expression too long")
        return Calc(normalize(expression)).run()
    }

    fun normalize(s: String): String {
        var t = s.lowercase(Locale.US)
            .replace('×', '*').replace('÷', '/').replace('−', '-').replace("**", "^")
            .replace(Regex("""(?<=\d),(?=\d{3}(\D|$))"""), "")   // 1,234,567 -> 1234567
            .replace(Regex("""\bof\b"""), "*")
            .replace(Regex("""\btimes\b"""), "*").replace(Regex("""\bplus\b"""), "+").replace(Regex("""\bminus\b"""), "-")
            .replace(Regex("""\bdivided by\b"""), "/").replace(Regex("""\bmod\b"""), "mod")
            .replace("$", "").replace("€", "").replace("£", "")
        t = t.trim().removeSuffix("=").trim()
        return t
    }

    private class Calc(val s: String) {
        var i = 0; var depth = 0
        fun run(): Double {
            val v = expr()
            skip()
            if (i < s.length) throw CalcError("unexpected '${s[i]}'")
            if (v.isNaN() || v.isInfinite()) throw CalcError("the result isn't a finite number")
            return v
        }
        fun skip() { while (i < s.length && s[i].isWhitespace()) i++ }
        fun eat(c: Char): Boolean { skip(); if (i < s.length && s[i] == c) { i++; return true }; return false }
        fun word(w: String): Boolean {
            skip()
            if (s.startsWith(w, i) && (i + w.length >= s.length || !s[i + w.length].isLetter())) { i += w.length; return true }
            return false
        }
        fun expr(): Double {
            if (++depth > 60) throw CalcError("too deeply nested")
            var v = term()
            while (true) {
                if (eat('+')) v += term() else if (eat('-')) v -= term() else break
            }
            depth--
            return v
        }
        fun term(): Double {
            var v = unary()
            while (true) {
                skip()
                if (eat('*')) v *= unary()
                else if (eat('/')) { val d = unary(); if (d == 0.0) throw CalcError("division by zero"); v /= d }
                else if (word("mod")) { val d = unary(); if (d == 0.0) throw CalcError("division by zero"); v = v.mod(d) }
                else if (i < s.length && (s[i] == '(' || s[i].isLetter() || s[i].isDigit() || s[i] == '.')) v *= unary()   // 2(3+4), 2pi
                else break
            }
            return v
        }
        /** -2^2 is -4, and 2^-1 is 0.5, as on a calculator. */
        fun unary(): Double {
            if (eat('-')) return -unary()
            if (eat('+')) return unary()
            return power()
        }
        fun power(): Double {
            val b = postfix()
            if (eat('^')) return Math.pow(b, unary())
            return b
        }
        fun postfix(): Double {
            var v = primary()
            while (true) {
                if (eat('%')) v /= 100.0
                else if (eat('!')) v = fact(v)
                else break
            }
            return v
        }
        fun fact(n: Double): Double {
            if (n < 0 || n != Math.floor(n)) throw CalcError("factorial needs a whole number")
            if (n > 170) throw CalcError("factorial too large")
            var r = 1.0; var k = 2.0
            while (k <= n) { r *= k; k++ }
            return r
        }
        fun primary(): Double {
            skip()
            if (i >= s.length) throw CalcError("the expression ends too early")
            val c = s[i]
            if (c == '(') { i++; val v = expr(); if (!eat(')')) throw CalcError("missing )"); return v }
            if (c.isDigit() || c == '.') {
                val st = i
                while (i < s.length && (s[i].isDigit() || s[i] == '.')) i++
                if (i < s.length && s[i] == 'e' && i + 1 < s.length && (s[i + 1].isDigit() || ((s[i + 1] == '-' || s[i + 1] == '+') && i + 2 < s.length && s[i + 2].isDigit()))) {
                    i += 2; while (i < s.length && s[i].isDigit()) i++
                }
                return s.substring(st, i).toDoubleOrNull() ?: throw CalcError("bad number ${s.substring(st, i)}")
            }
            if (c.isLetter()) {
                val st = i
                while (i < s.length && s[i].isLetter()) i++
                val name = s.substring(st, i)
                when (name) { "pi" -> return Math.PI; "e" -> return Math.E }
                if (!eat('(')) throw CalcError("unknown word '$name'")
                val a = ArrayList<Double>(); a += expr()
                while (eat(',')) a += expr()
                if (!eat(')')) throw CalcError("missing )")
                fun one(): Double { if (a.size != 1) throw CalcError("$name takes one number"); return a[0] }
                return when (name) {
                    "sqrt" -> one().also { if (it < 0) throw CalcError("square root of a negative number") }.let { Math.sqrt(it) }
                    "cbrt" -> Math.cbrt(one())
                    "abs" -> Math.abs(one())
                    "sin" -> Math.sin(one()); "cos" -> Math.cos(one()); "tan" -> Math.tan(one())
                    "asin" -> Math.asin(one()); "acos" -> Math.acos(one()); "atan" -> Math.atan(one())
                    "ln" -> one().also { if (it <= 0) throw CalcError("log of zero or less") }.let { Math.log(it) }
                    "log" -> if (a.size == 2) Math.log(a[0]) / Math.log(a[1]) else one().also { if (it <= 0) throw CalcError("log of zero or less") }.let { Math.log10(it) }
                    "exp" -> Math.exp(one())
                    "floor" -> Math.floor(one()); "ceil" -> Math.ceil(one())
                    "round" -> if (a.size == 2) BigDecimal(a[0]).setScale(a[1].toInt().coerceIn(0, 12), java.math.RoundingMode.HALF_UP).toDouble()
                               else BigDecimal(one()).setScale(0, java.math.RoundingMode.HALF_UP).toDouble()
                    "min" -> a.min(); "max" -> a.max()
                    else -> throw CalcError("unknown function '$name'")
                }
            }
            throw CalcError("unexpected '$c'")
        }
    }

    /** 12 significant digits, no trailing zeros; whole numbers without a decimal point. Same as python/localtools.py fmt(). */
    fun fmt(x: Double): String {
        if (x == 0.0) return "0"
        val a = Math.abs(x)
        if (x == Math.floor(x) && a < 1e15) return x.toLong().toString()
        val bd = BigDecimal(x).round(MathContext(12)).stripTrailingZeros()
        return if (a >= 1e15 || a < 1e-6) {
            val sci = String.format(Locale.US, "%.11e", x)          // 1.23456789012e+15
            val (m, e) = sci.split('e')
            val mm = m.trimEnd('0').trimEnd('.')
            mm + "e" + e.toInt().toString()
        } else bd.toPlainString()
    }

    fun calculatorText(expression: String): String = try {
        "${expression.trim()} = ${fmt(calc(expression))}"
    } catch (e: CalcError) {
        "Couldn't work out \"${expression.trim().take(120)}\": ${e.message}."
    }

    // ================================================================ current time
    fun timeText(timezone: String?, now: ZonedDateTime = ZonedDateTime.now()): String {
        val zone = timezone?.trim()?.takeIf { it.isNotEmpty() }?.let { z ->
            runCatching { ZoneId.of(z) }.getOrNull() ?: return "Unknown time zone \"${z.take(64)}\". Use a name like America/New_York or Europe/London."
        }
        val t = if (zone != null) now.withZoneSameInstant(zone) else now
        val f = DateTimeFormatter.ofPattern("EEEE, MMMM d, yyyy, h:mm a", Locale.US)
        return "${t.format(f)} (${t.zone.id}, UTC${t.offset.id.replace("Z", "+00:00")})"
    }

    // ================================================================ notes (on the Fold only)
    data class Note(val id: Int, val text: String, val at: Long)

    /** Notes the model saves for you. Kept in the app's own files; never sent anywhere. */
    class Notes(private val file: File, private val clock: () -> Long = System::currentTimeMillis) {
        @Synchronized fun all(): List<Note> = runCatching {
            val a = JSONArray(file.readText())
            List(a.length()) { a.getJSONObject(it) }.map { Note(it.getInt("id"), it.getString("text"), it.getLong("at")) }
        }.getOrDefault(emptyList())

        @Synchronized fun save(text: String): Note {
            val list = all().toMutableList()
            val n = Note((list.maxOfOrNull { it.id } ?: 0) + 1, text.take(2000), clock())
            list += n
            while (list.size > 500) list.removeAt(0)
            write(list)
            return n
        }

        @Synchronized fun delete(id: Int) { write(all().filter { it.id != id }) }
        @Synchronized fun clear() { write(emptyList()) }

        fun search(q: String): List<Note> {
            val words = q.lowercase(Locale.US).split(Regex("\\W+")).filter { it.length > 1 }
            if (words.isEmpty()) return emptyList()
            return all().map { n -> n to words.count { n.text.lowercase(Locale.US).contains(it) } }
                .filter { it.second > 0 }.sortedWith(compareByDescending<Pair<Note, Int>> { it.second }.thenByDescending { it.first.at }).map { it.first }
        }

        private fun write(list: List<Note>) {
            file.parentFile?.mkdirs()
            val tmp = File(file.path + ".tmp")
            tmp.writeText(JSONArray(list.map { JSONObject().put("id", it.id).put("text", it.text).put("at", it.at) }).toString())
            tmp.renameTo(file)
        }
    }

    private fun safe(s: String, n: Int) = s.take(n).replace("<", "‹").replace(">", "›").replace("|", "¦")

    /** What the model reads back from a notes call. Saved text is defused the same way as web text. */
    fun notesText(store: Notes?, args: Map<String, String>): String {
        if (store == null) return "Notes aren't available here."
        val df = DateTimeFormatter.ofPattern("MMM d, h:mm a", Locale.US)
        fun line(n: Note) = "#${n.id} (${ZonedDateTime.ofInstant(java.time.Instant.ofEpochMilli(n.at), ZoneId.systemDefault()).format(df)}): ${safe(n.text, 400)}"
        return when (args["action"]) {
            "save" -> store.save(args["text"].orEmpty()).let { "Saved note #${it.id}." }
            "list" -> store.all().takeLast(20).reversed().let { if (it.isEmpty()) "No notes yet." else it.joinToString("\n", transform = ::line) }
            "search" -> store.search(args["query"].orEmpty()).take(10).let { if (it.isEmpty()) "No notes match \"${safe(args["query"].orEmpty(), 80)}\"." else it.joinToString("\n", transform = ::line) }
            else -> "Unknown notes action."
        }
    }

    /** One line for the chat, under the answer, saying what the tool did. */
    fun note(name: String, args: Map<String, String>, result: String): String = when (name) {
        "calculator" -> "Calculator: ${result.take(160)}"
        "current_time" -> "Checked the time: ${result.take(120)}"
        "notes" -> when (args["action"]) {
            "save" -> "Saved a note: “${args["text"].orEmpty().take(80)}”"
            "list" -> "Read your notes"
            else -> "Searched your notes for “${args["query"].orEmpty().take(60)}”"
        }
        else -> name
    }
}
