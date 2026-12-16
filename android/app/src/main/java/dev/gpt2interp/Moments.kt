package dev.gpt2interp

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import androidx.core.content.FileProvider
import java.io.File

/**
 * Share a moment: a picture card of what the model said (and how sure it was, word by word), sent with the share sheet.
 * Nothing is uploaded by the app; you pick where it goes.
 */
object Moments {
    data class Card(val kicker: String, val title: String, val body: String, val words: List<Pair<String, Float>> = emptyList(),
                    val footer: String = "", val accent: Int = 0xFF8E9BFF.toInt())

    private const val W = 1080
    private const val PAD = 72f

    fun render(c: Card): Bitmap {
        val ink = 0xFFECEEF2.toInt(); val ink2 = 0xFFA2A8B6.toInt(); val ink3 = 0xFF6B7180.toInt()
        val kick = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = c.accent; textSize = 34f; typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD) }
        val title = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = ink; textSize = 54f; typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD) }
        val body = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = ink2; textSize = 40f }
        val foot = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = ink3; textSize = 30f }
        val inner = (W - PAD * 2).toInt()
        fun lay(s: String, p: TextPaint, max: Int) = StaticLayout.Builder.obtain(s, 0, s.length, p, inner).setAlignment(Layout.Alignment.ALIGN_NORMAL)
            .setLineSpacing(0f, 1.18f).setMaxLines(max).setEllipsize(android.text.TextUtils.TruncateAt.END).build()
        val lTitle = lay(c.title.take(300), title, 4)
        val lBody = lay(c.body.take(1400), body, 14)
        val lFoot = lay((c.footer.ifBlank { "" } + "\nMade on a Galaxy Z Fold with Fold Lab, running on the phone").trim(), foot, 3)
        val wordsH = if (c.words.isEmpty()) 0f else 40f + 84f
        val h = (PAD + 50f + lTitle.height + 36f + lBody.height + wordsH + 48f + lFoot.height + PAD).toInt()
        val bmp = Bitmap.createBitmap(W, h, Bitmap.Config.ARGB_8888)
        val cv = Canvas(bmp)
        cv.drawColor(0xFF0C0E13.toInt())
        val card = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF151821.toInt() }
        cv.drawRoundRect(RectF(24f, 24f, W - 24f, h - 24f), 48f, 48f, card)
        cv.drawRoundRect(RectF(24f, 24f, W - 24f, h - 24f), 48f, 48f, Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2f; color = 0x22FFFFFF })
        var y = PAD + 34f
        cv.drawText(c.kicker.take(60), PAD, y, kick)
        y += 26f
        cv.save(); cv.translate(PAD, y); lTitle.draw(cv); cv.restore(); y += lTitle.height + 36f
        cv.save(); cv.translate(PAD, y); lBody.draw(cv); cv.restore(); y += lBody.height
        if (c.words.isNotEmpty()) {
            // One bar per word: tall and bright when the model was sure, short and dim when it guessed.
            y += 40f
            val ws = c.words.take(60); val bw = inner / ws.size.toFloat()
            val bar = Paint(Paint.ANTI_ALIAS_FLAG)
            ws.forEachIndexed { i, (_, p) ->
                val bh = 12f + 72f * p.coerceIn(0f, 1f)
                bar.color = c.accent; bar.alpha = (70 + 185 * p.coerceIn(0f, 1f)).toInt()
                cv.drawRoundRect(RectF(PAD + i * bw + 2f, y + 84f - bh, PAD + (i + 1) * bw - 2f, y + 84f), 6f, 6f, bar)
            }
            y += 84f
        }
        y += 48f
        cv.save(); cv.translate(PAD, y); lFoot.draw(cv); cv.restore()
        return bmp
    }

    fun file(ctx: Context, c: Card): File {
        val dir = File(ctx.cacheDir, "moments").apply { mkdirs() }
        dir.listFiles()?.filter { System.currentTimeMillis() - it.lastModified() > 3600_000L }?.forEach { it.delete() }
        val f = File(dir, "moment-${System.currentTimeMillis()}.png")
        f.outputStream().use { render(c).compress(Bitmap.CompressFormat.PNG, 100, it) }
        return f
    }

    fun share(ctx: Context, c: Card) {
        val f = file(ctx, c)
        val uri = FileProvider.getUriForFile(ctx, ctx.packageName + ".files", f)
        val text = listOf(c.title, c.body).filter { it.isNotBlank() }.joinToString("\n\n").take(3000)
        val i = Intent(Intent.ACTION_SEND).setType("image/png").putExtra(Intent.EXTRA_STREAM, uri).putExtra(Intent.EXTRA_TEXT, text)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        ctx.startActivity(Intent.createChooser(i, "Share this moment").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }

    /** A chat answer as a card: the question, the answer, and how sure it was word by word. */
    /** Markdown marks (bold, headings, code ticks) read as clutter on a picture: keep the words. */
    fun plain(s: String) = s.replace(Regex("""\*\*\s*(.*?)\s*\*\*"""), "$1").replace(Regex("""(?m)^#{1,6}\s+"""), "")
        .replace("`", "").replace(Regex("""(?m)^\s*[-*]\s+"""), "• ")

    fun ofAnswer(question: String, m: ChatMsg, model: String) = Card(
        "Asked $model", question.ifBlank { "A moment with $model" }, plain(m.text),
        m.tokens.map { it.text to it.p }, m.stats.substringBefore(" · prompt"))
}
