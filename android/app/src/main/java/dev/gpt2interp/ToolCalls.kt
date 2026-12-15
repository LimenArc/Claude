package dev.gpt2interp

import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLDecoder
import java.net.URLEncoder

/**
 * The chat model's tools: web search, calculator, current time and notes. Reads a call out of the model's reply (same rules and test cases as
 * python/toolcall.py and python/toolcall_cases.json), and runs the search with services that need no account.
 * Pure Kotlin + org.json so CI can test it off the phone.
 */
object ToolCalls {
    const val OPEN = "<tool_call>"
    const val CLOSE = "</tool_call>"

    /** Start of a search call. For questions about what's true now the reply begins with it, so the model only writes the query
     *  (the 4B model otherwise answers some of these from memory). Mirrors python/toolcall.py. */
    const val LEAD = "<tool_call>\n<function=web_search>\n<parameter=query>\n"
    private val RECENT = Regex("""\b(latest|newest|most recent|recent(ly)?|current(ly)?|now|nowadays|today|tonight|yesterday|tomorrow|""" +
        """this (week|weekend|month|year|season)|last (night|week|weekend)|news|headlines?|weather|forecast|""" +
        """scores?|standings|stock price|price of|exchange rate|who won|still alive|20(2[5-9]|[3-9]\d))\b""", RegexOption.IGNORE_CASE)
    fun wantsSearch(question: String): Boolean = RECENT.containsMatchIn(question)

    /** The tools Qwen can call. GPT-2 and the small base models can't call tools at all: they were never trained to. */
    val NAMES = setOf("web_search", "calculator", "current_time", "notes")
    private val NAME_RX = NAMES.joinToString("|")
    private val BARE = Regex("""\{\s*"name"\s*:\s*"($NAME_RX)"""")

    sealed class Parsed {
        object None : Parsed()
        object Bad : Parsed()
        data class Search(val query: String) : Parsed()
        /** calculator, current_time or notes, with its arguments checked. */
        data class Tool(val name: String, val args: Map<String, String>) : Parsed()
    }

    fun parse(text: String): Parsed {
        val i = text.indexOf(OPEN)
        var body: String
        if (i < 0) {
            // a bare JSON call with the tags left off still counts
            val m = BARE.find(text) ?: return Parsed.None
            body = text.substring(m.range.first)
        } else {
            body = text.substring(i + OPEN.length)
            val j = body.indexOf(CLOSE)
            if (j >= 0) body = body.substring(0, j)
        }
        body = body.trim()
        val name: String
        val args = LinkedHashMap<String, String>()
        if (body.startsWith("{")) {
            val end = firstObjectEnd(body)
            if (end < 0) return Parsed.Bad
            val o = runCatching { JSONObject(body.substring(0, end + 1)) }.getOrNull() ?: return Parsed.Bad
            name = o.optString("name")
            val a: JSONObject? = when (val v = o.opt("arguments")) {
                is JSONObject -> v
                is String -> runCatching { JSONObject(v) }.getOrNull() ?: return Parsed.Bad
                else -> null
            }
            if (a != null) for (k in a.keys()) { val v = a.opt(k); if (v is String || v is Number || v is Boolean) args[k] = v.toString() else return Parsed.Bad }
        } else {
            // the XML form Qwen3.5 uses: <function=NAME><parameter=KEY>VALUE</parameter>...</function>
            val m = Regex("""^<function=([\w.-]+)>""").find(body) ?: return Parsed.Bad
            name = m.groupValues[1]
            val rest = body.substring(m.range.last + 1).substringBefore("</function>")
            for (p in Regex("""<parameter=([\w.-]+)>\s*(.*?)\s*</parameter>""", RegexOption.DOT_MATCHES_ALL).findAll(rest)) args[p.groupValues[1]] = p.groupValues[2]
            if (rest.contains("<parameter=") && args.isEmpty()) return Parsed.Bad
        }
        return check(name, args)
    }

    private fun squash(s: String) = s.split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")

    /** Same rules as python/toolcall.py check(). Anything else is a broken call, written again quietly. */
    private fun check(name: String, a: Map<String, String>): Parsed = when (name) {
        "web_search" -> a["query"]?.let(::squash)?.takeIf { it.isNotEmpty() && it.length <= 200 }?.let { Parsed.Search(it) } ?: Parsed.Bad
        "calculator" -> a["expression"]?.trim()?.takeIf { it.isNotEmpty() && it.length <= 200 }?.let { Parsed.Tool(name, mapOf("expression" to it)) } ?: Parsed.Bad
        "current_time" -> {
            val tz = a["timezone"]?.trim().orEmpty()
            if (tz.length > 64) Parsed.Bad else Parsed.Tool(name, if (tz.isEmpty()) emptyMap() else mapOf("timezone" to tz))
        }
        "notes" -> when (a["action"]?.trim()?.lowercase()) {
            "save" -> a["text"]?.trim()?.takeIf { it.isNotEmpty() && it.length <= 2000 }?.let { Parsed.Tool(name, mapOf("action" to "save", "text" to it)) } ?: Parsed.Bad
            "list" -> Parsed.Tool(name, mapOf("action" to "list"))
            "search" -> a["query"]?.let(::squash)?.takeIf { it.isNotEmpty() && it.length <= 200 }?.let { Parsed.Tool(name, mapOf("action" to "search", "query" to it)) } ?: Parsed.Bad
            else -> Parsed.Bad
        }
        else -> Parsed.Bad
    }

    private fun firstObjectEnd(s: String): Int {
        var depth = 0; var ins = false; var esc = false
        for (k in s.indices) {
            val ch = s[k]
            if (ins) { if (esc) esc = false else if (ch == '\\') esc = true else if (ch == '"') ins = false }
            else if (ch == '"') ins = true
            else if (ch == '{') depth++
            else if (ch == '}') { depth--; if (depth == 0) return k }
        }
        return -1
    }

    /** The part of a reply to show while it is written: everything before a tool call, holding back a half-written tag. */
    fun visible(text: String): String {
        val i = text.indexOf(OPEN)
        if (i >= 0) return text.substring(0, i)
        val j = BARE.find(text)
        if (j != null) return text.substring(0, j.range.first)
        for (n in minOf(OPEN.length - 1, text.length) downTo 1) if (OPEN.startsWith(text.takeLast(n))) return text.dropLast(n)
        // a reply that starts like a bare JSON call: hold it until it is clear
        if (text.trimStart().startsWith("{") && text.length < 40) return ""
        return text
    }

    /** True once the reply holds a finished call, so writing can stop there. */
    fun finished(text: String): Boolean = text.contains(CLOSE) ||
        (text.contains(OPEN) && parse(text).let { it is Parsed.Search || it is Parsed.Tool } && text.trimEnd().endsWith("}"))

    /** The system prompt section (assets/tools/tools_system.txt) with today's date filled in. */
    fun systemPrompt(template: String, today: java.util.Date = java.util.Date(), search: Boolean = true): String =
        template.replace("{DATE}", java.text.SimpleDateFormat("EEEE, MMMM d, yyyy", java.util.Locale.US).format(today))
            .let { t -> if (search) t.replace("[[search]]", "").replace("[[/search]]", "")
                        else t.replace(Regex("""\[\[search]].*?\[\[/search]]""", RegexOption.DOT_MATCHES_ALL), "") }

    // ================================================================ the search itself (no account, no key)
    data class Hit(val title: String, val url: String, val snippet: String)
    data class Result(val query: String, val source: String, val hits: List<Hit>, val error: String? = null)

    private const val UA = "Mozilla/5.0 (Linux; Android 15; SM-F966U) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36"

    /**
     * Blocking; call off the main thread. Web results from DuckDuckGo (its HTML page, then its lite page) plus headlines
     * from Google News' public RSS feed, so recent events show up even when a web page hasn't caught up; Wikipedia if
     * both come back empty. None of these needs an account or key.
     */
    fun search(query: String, max: Int = 5): Result {
        val errs = ArrayList<String>()
        fun tryGet(name: String, f: () -> List<Hit>): List<Hit> = try {
            f().filter { it.title.isNotBlank() }.also { if (it.isEmpty()) errs += "$name: no results" }
        } catch (t: Throwable) { errs += "$name: ${t.message ?: t.javaClass.simpleName}"; emptyList() }
        var web = tryGet("DuckDuckGo") { ddgHtml(query) }
        if (web.isEmpty()) web = tryGet("DuckDuckGo lite") { ddgLite(query) }
        val news = tryGet("Google News") { googleNews(query) }
        val hits = (web.take(max - minOf(2, news.size)) + news.take(max)).distinctBy { it.url }.take(max)
        val src = listOfNotNull("DuckDuckGo".takeIf { web.isNotEmpty() }, "Google News".takeIf { news.isNotEmpty() }).joinToString(" and ")
        if (hits.isNotEmpty()) return Result(query, src, hits)
        val wiki = tryGet("Wikipedia") { wikipedia(query) }
        if (wiki.isNotEmpty()) return Result(query, "Wikipedia", wiki.take(max))
        return Result(query, "", emptyList(), errs.joinToString("; "))
    }

    private fun http(url: String, post: String? = null, ua: String = UA): String {
        val c = URL(url).openConnection() as HttpURLConnection
        c.connectTimeout = 8000; c.readTimeout = 10000; c.instanceFollowRedirects = true
        c.setRequestProperty("User-Agent", ua); c.setRequestProperty("Accept-Language", "en-US,en;q=0.8")
        c.setRequestProperty("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
        if (post != null) {
            c.requestMethod = "POST"; c.doOutput = true
            c.setRequestProperty("Content-Type", "application/x-www-form-urlencoded")
            c.outputStream.use { it.write(post.toByteArray()) }
        }
        val code = c.responseCode
        if (code !in 200..299) throw IllegalStateException("HTTP $code")
        return c.inputStream.use { s -> s.readBytes().let { if (it.size > 1_500_000) it.copyOf(1_500_000) else it }.toString(Charsets.UTF_8) }
    }

    private fun enc(s: String) = URLEncoder.encode(s, "UTF-8")

    private fun ddgHtml(q: String): List<Hit> {
        val page = runCatching { http("https://html.duckduckgo.com/html/?q=${enc(q)}&kl=us-en") }.getOrNull()
            ?: http("https://html.duckduckgo.com/html/", "q=${enc(q)}&kl=us-en")
        if (page.contains("anomaly-modal") || page.contains("challenge-form")) throw IllegalStateException("asked for a check")
        val links = Regex("""<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL).findAll(page).toList()
        val snips = Regex("""class="result__snippet"[^>]*>(.*?)</(?:a|div|td)>""", RegexOption.DOT_MATCHES_ALL).findAll(page).map { text(it.groupValues[1]) }.toList()
        return links.mapIndexedNotNull { i, m -> realUrl(m.groupValues[1])?.let { Hit(text(m.groupValues[2]), it, snips.getOrElse(i) { "" }) } }
    }

    private fun ddgLite(q: String): List<Hit> {
        val page = http("https://lite.duckduckgo.com/lite/", "q=${enc(q)}&kl=us-en")
        if (page.contains("anomaly-modal") || page.contains("challenge-form")) throw IllegalStateException("asked for a check")
        val links = Regex("""<a[^>]+href="([^"]+)"[^>]+class=['"]result-link['"][^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL).findAll(page).toList()
        val snips = Regex("""class=['"]result-snippet['"][^>]*>(.*?)</td>""", RegexOption.DOT_MATCHES_ALL).findAll(page).map { text(it.groupValues[1]) }.toList()
        return links.mapIndexedNotNull { i, m -> realUrl(m.groupValues[1])?.let { Hit(text(m.groupValues[2]), it, snips.getOrElse(i) { "" }) } }
    }

    private fun wikipedia(q: String): List<Hit> {
        val o = JSONObject(http("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=4&srsearch=${enc(q)}",
            ua = "FoldLab/1.0 (personal on-device assistant)"))
        val a = o.optJSONObject("query")?.optJSONArray("search") ?: JSONArray()
        return List(a.length()) { a.getJSONObject(it) }.map { r ->
            val t = r.optString("title")
            Hit(t, "https://en.wikipedia.org/wiki/" + enc(t.replace(' ', '_')).replace("%2F", "/"), text(r.optString("snippet")))
        }
    }

    /** Headlines with their site and date, newest news first (public RSS, no key). */
    private fun googleNews(q: String): List<Hit> {
        val x = http("https://news.google.com/rss/search?q=${enc(q)}&hl=en-US&gl=US&ceid=US:en", ua = "FoldLab/1.0 (personal on-device assistant)")
        return Regex("""<item>(.*?)</item>""", RegexOption.DOT_MATCHES_ALL).findAll(x).take(6).mapNotNull { m ->
            val item = m.groupValues[1]
            fun tag(n: String) = Regex("""<$n[^>]*>(.*?)</$n>""", RegexOption.DOT_MATCHES_ALL).find(item)?.groupValues?.get(1)
                ?.removePrefix("<![CDATA[")?.removeSuffix("]]>")
            val title = tag("title")?.let { t -> text(t) } ?: return@mapNotNull null
            val src = tag("source")?.let { t -> text(t) } ?: ""
            val date = tag("pubDate")?.let { d -> d.substringBefore(" 00:").substringBeforeLast(":").substringBeforeLast(" ").trim() } ?: ""
            val link = tag("link")?.trim() ?: return@mapNotNull null
            Hit(title.removeSuffix(" - $src"), link, listOf(src, date).filter { it.isNotEmpty() }.joinToString(", "))
        }.toList()
    }

    /** DuckDuckGo wraps links as //duckduckgo.com/l/?uddg=<real url>; ads go through y.js and are dropped. */
    private fun realUrl(href: String): String? {
        val h = unescape(href)
        if (h.contains("duckduckgo.com/y.js") || h.contains("ad_domain=")) return null
        val u = Regex("""[?&]uddg=([^&]+)""").find(h)?.groupValues?.get(1)?.let { URLDecoder.decode(it, "UTF-8") } ?: h
        val full = if (u.startsWith("//")) "https:$u" else u
        return full.takeIf { it.startsWith("https://") || it.startsWith("http://") }
    }

    private fun unescape(s: String) = s.replace("&amp;", "&").replace("&quot;", "\"").replace("&#x27;", "'").replace("&#39;", "'")
        .replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
        .replace(Regex("&#(\\d+);")) { m -> m.groupValues[1].toIntOrNull()?.let { String(Character.toChars(it)) } ?: "" }
        .replace(Regex("&#x([0-9a-fA-F]+);")) { m -> m.groupValues[1].toIntOrNull(16)?.let { String(Character.toChars(it)) } ?: "" }

    private fun text(html: String) = unescape(html.replace(Regex("<[^>]*>"), "")).split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")

    /**
     * What the model reads back. Web text is untrusted: anything that could look like a chat control tag is defused
     * (the tokenizer would otherwise turn "<|im_end|>" or "<tool_call>" in a page into real control tokens).
     */
    fun responseText(r: Result): String {
        fun safe(s: String, n: Int) = s.take(n).replace("<", "‹").replace(">", "›").replace("|", "¦")
        if (r.hits.isEmpty()) return "No results for \"${safe(r.query, 120)}\" (search failed: ${safe(r.error ?: "unknown", 160)})."
        return r.hits.mapIndexed { i, h ->
            "${i + 1}. ${safe(h.title, 140)} - ${safe(site(h), 60)}\n${safe(h.snippet, 240)}"
        }.joinToString("\n")
    }

    /** The site a hit came from; Google News links all point at news.google.com, so use the paper's name it lists. */
    fun site(h: Hit): String = host(h.url).let { if (it == "news.google.com") h.snippet.substringBefore(",").ifBlank { "news" } else it }

    fun host(url: String): String = runCatching { URL(url).host.removePrefix("www.") }.getOrDefault(url)
}
