// CI check: the Fold's duel models (DuelModel.kt) against the training script's outputs in duel.json.
// kotlinc DuelModel.kt DuelCheck.kt -cp json.jar -include-runtime -d d.jar && java -cp d.jar:json.jar DuelCheckKt <remote-web dir>
import dev.gpt2interp.DuelModel
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.system.exitProcess

fun main(args: Array<String>) {
    val dir = File(args[0])
    val meta = JSONObject(File(dir, "duel.json").readText())
    val models = DuelModel.load(File(dir, "duel.bin").readBytes(), meta)
    var bad = 0
    for ((kind, m) in models) {
        val ref = meta.getJSONObject("ref").getJSONObject(kind)
        m.reset(); var last: DuelModel.Step? = null
        for (t in m.encode(meta.getString("ref_prompt"))) last = m.step(t)
        fun worst(key: String, got: (Int) -> Float): Float { val a = ref.getJSONArray(key); var w = 0f; for (i in 0 until a.length()) w = maxOf(w, abs(got(i) - a.getDouble(i).toFloat())); return w }
        val lg = worst("logits") { m.lastLogits[it] }
        val mlp = worst("mlp_last_l0") { last!!.layers[0].mlp[it] }
        val mix = if (kind == "attention") worst("att_last_l0_h0") { last!!.layers[0].attention!![0][it] } else worst("alpha_last_l0") { last!!.layers[0].alpha!![it] }
        val ok = lg < 2e-2f && mlp < 2e-2f && mix < 2e-3f
        if (!ok) bad++
        println("${if (ok) "PASS" else "FAIL"} $kind: logits %.2e, mlp %.2e, mixing %.2e".format(lg, mlp, mix))
    }
    exitProcess(if (bad == 0) 0 else 1)
}
