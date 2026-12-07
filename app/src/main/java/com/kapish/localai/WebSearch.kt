package com.kapish.localai

import android.text.Html
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLDecoder
import java.net.URLEncoder

/**
 * Key-free web search: DuckDuckGo's HTML endpoint first, Wikipedia as a fallback.
 * Runs on a background thread. Returns a short text block to put into the prompt.
 */
object WebSearch {

    data class Result(val title: String, val url: String, val snippet: String)

    private const val UA =
        "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36"

    fun search(query: String, max: Int = 5): List<Result> {
        val ddg = try { duckDuckGo(query, max) } catch (e: Exception) { emptyList() }
        if (ddg.isNotEmpty()) return ddg
        return try { wikipedia(query, 3) } catch (e: Exception) { emptyList() }
    }

    fun asPromptBlock(results: List<Result>, maxChars: Int = 2500): String {
        val sb = StringBuilder()
        results.forEachIndexed { i, r ->
            val host = try { URL(r.url).host.removePrefix("www.") } catch (e: Exception) { r.url }
            val line = "[${i + 1}] ${r.title} ($host)\n${r.snippet}\n\n"
            if (sb.length + line.length > maxChars) return sb.toString().trim()
            sb.append(line)
        }
        return sb.toString().trim()
    }

    private fun get(url: String, post: String? = null): String {
        val c = URL(url).openConnection() as HttpURLConnection
        c.connectTimeout = 10_000
        c.readTimeout = 15_000
        c.setRequestProperty("User-Agent", UA)
        c.setRequestProperty("Accept-Language", "en-US,en;q=0.8")
        if (post != null) {
            c.requestMethod = "POST"
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/x-www-form-urlencoded")
            c.outputStream.use { it.write(post.toByteArray()) }
        }
        return try {
            c.inputStream.bufferedReader().use { it.readText() }
        } finally {
            c.disconnect()
        }
    }

    private fun clean(html: String): String =
        Html.fromHtml(html, Html.FROM_HTML_MODE_LEGACY).toString().replace(Regex("\\s+"), " ").trim()

    private fun duckDuckGo(query: String, max: Int): List<Result> {
        val html = get("https://html.duckduckgo.com/html/", "q=" + URLEncoder.encode(query, "UTF-8") + "&kl=wt-wt")
        val linkRe = Regex("""<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL)
        val snipRe = Regex("""class="result__snippet"[^>]*>(.*?)</(?:a|div|td)>""", RegexOption.DOT_MATCHES_ALL)
        val links = linkRe.findAll(html).toList()
        val snips = snipRe.findAll(html).toList()
        val out = ArrayList<Result>()
        for ((i, m) in links.withIndex()) {
            var href = Html.fromHtml(m.groupValues[1], Html.FROM_HTML_MODE_LEGACY).toString()
            // DuckDuckGo wraps links as //duckduckgo.com/l/?uddg=<encoded url>
            Regex("uddg=([^&]+)").find(href)?.let { href = URLDecoder.decode(it.groupValues[1], "UTF-8") }
            if (href.startsWith("//")) href = "https:$href"
            if (href.contains("duckduckgo.com/y.js")) continue   // ads
            val snippet = snips.getOrNull(i)?.groupValues?.get(1)?.let(::clean).orEmpty()
            out += Result(clean(m.groupValues[2]), href, snippet)
            if (out.size >= max) break
        }
        return out
    }

    private fun wikipedia(query: String, max: Int): List<Result> {
        val q = URLEncoder.encode(query, "UTF-8")
        val json = JSONObject(get(
            "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1&srlimit=$max&srsearch=$q"
        ))
        val arr = json.getJSONObject("query").getJSONArray("search")
        val out = ArrayList<Result>()
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val title = o.getString("title")
            var snippet = clean(o.optString("snippet"))
            if (i == 0) {
                // richer text for the top hit
                try {
                    val s = JSONObject(get("https://en.wikipedia.org/api/rest_v1/page/summary/" +
                            URLEncoder.encode(title.replace(' ', '_'), "UTF-8")))
                    snippet = s.optString("extract", snippet)
                } catch (_: Exception) { }
            }
            out += Result(title, "https://en.wikipedia.org/wiki/" + title.replace(' ', '_'), snippet)
        }
        return out
    }
}
