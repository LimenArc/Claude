// Writes the app's own system prompts (chat tools and agent mode), and fixture text passed through the agent's
// untrusted-text filter, so the Qwen bench tests exactly what the phone sends. Usage: PromptDump in.json out.json
import dev.gpt2interp.AgentCore
import dev.gpt2interp.ToolCalls
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

fun main(args: Array<String>) {
    val inp = JSONObject(File(args[0]).readText())
    val tpl = File("android/app/src/main/assets/tools/tools_system.txt").readText()
    val today = java.text.SimpleDateFormat("EEEE, MMMM d, yyyy, h:mm a", java.util.Locale.US).format(java.util.Date())
    val out = JSONObject()
    out.put("tools", ToolCalls.systemPrompt(tpl))
    out.put("tools_nosearch", ToolCalls.systemPrompt(tpl, search = false))
    out.put("agent", AgentCore.systemPrompt(today, inp.getString("owner"), emptyList(), true))
    val d = JSONArray(); val a = inp.getJSONArray("defuse")
    for (i in 0 until a.length()) d.put(AgentCore.untrusted(a.getString(i), 6000))
    out.put("defused", d)
    File(args[1]).writeText(out.toString(1))
}
