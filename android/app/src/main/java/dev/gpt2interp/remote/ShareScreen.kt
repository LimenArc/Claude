package dev.gpt2interp.remote

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.google.zxing.BarcodeFormat
import com.google.zxing.EncodeHintType
import com.google.zxing.qrcode.QRCodeWriter
import com.google.zxing.qrcode.decoder.ErrorCorrectionLevel
import kotlinx.coroutines.delay

private val Grad = Brush.linearGradient(listOf(Color(0xFF46CDDC), Color(0xFFA78BFA), Color(0xFFFF9150)))

/** Black-on-white QR code, one pixel per module (scaled up crisp by the Image). */
fun qrBitmap(text: String): Bitmap {
    val m = QRCodeWriter().encode(text, BarcodeFormat.QR_CODE, 0, 0, mapOf(EncodeHintType.MARGIN to 1, EncodeHintType.ERROR_CORRECTION to ErrorCorrectionLevel.M))
    val px = IntArray(m.width * m.height) { i -> if (m.get(i % m.width, i / m.width)) 0xFF000000.toInt() else 0xFFFFFFFF.toInt() }
    return Bitmap.createBitmap(px, m.width, m.height, Bitmap.Config.ARGB_8888)
}

/**
 * Advanced → Share to iPhone. Turns the link on or off, shows the QR code, the link and the 6-digit code, how many
 * people are connected, and the switch for internet guests (off unless the owner turns it on, every time).
 */
@Composable
fun ShareScreen(start: () -> Unit) {
    val ctx = LocalContext.current
    val clip = LocalClipboardManager.current
    var confirmInternet by remember { mutableStateOf(false) }
    val notifyPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { start() }
    LaunchedEffect(RemoteHost.running) { while (RemoteHost.running) { RemoteHost.refresh(); delay(2000) } }

    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(bottom = 24.dp)) {
        // ---- hero
        Column(Modifier.fillMaxWidth().padding(vertical = 8.dp).background(Grad, RoundedCornerShape(26.dp)).padding(2.dp)
            .background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(24.dp)).padding(20.dp)) {
            Text("Use this Fold's AI from an iPhone", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            Text("Your iPhone opens a page in Safari. The words are worked out here, on the Fold; nothing goes to a cloud.",
                fontSize = 14.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
            Spacer(Modifier.height(14.dp))
            if (!RemoteHost.running) {
                Button(onClick = {
                    if (Build.VERSION.SDK_INT >= 33 && ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
                        notifyPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
                    else start()
                }, modifier = Modifier.fillMaxWidth().height(52.dp), shape = RoundedCornerShape(16.dp)) { Text("Start sharing", fontSize = 16.sp) }
                RemoteHost.error?.let { Text(it, color = MaterialTheme.colorScheme.error, fontSize = 13.sp, modifier = Modifier.padding(top = 8.dp)) }
            } else {
                OutlinedButton(onClick = { RemoteHost.stop(ctx) }, modifier = Modifier.fillMaxWidth().height(48.dp), shape = RoundedCornerShape(16.dp)) { Text("Stop sharing") }
            }
        }
        if (!RemoteHost.running) { HowTo(); return@Column }

        val addr = RemoteHost.addresses.firstOrNull()
        // ---- code + QR
        Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Column(Modifier.weight(1f).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(22.dp)).padding(18.dp)) {
                Text("Code", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Text(RemoteHost.code.chunked(3).joinToString(" "), fontSize = 34.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace,
                    letterSpacing = 2.sp, modifier = Modifier.padding(vertical = 6.dp))
                Text(if (RemoteHost.people == 0) "Nobody connected" else "${RemoteHost.people} connected now", fontSize = 13.sp,
                    color = if (RemoteHost.people > 0) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
                TextButton(onClick = { RemoteHost.newCode() }, modifier = Modifier.padding(top = 4.dp)) { Text("New code (signs everyone out)") }
            }
            if (addr != null) {
                val qr = remember(addr.ip, RemoteHost.port, RemoteHost.code) { qrBitmap(RemoteHost.link(addr.ip) + "#code=" + RemoteHost.code).asImageBitmap() }
                Box(Modifier.size(156.dp).background(Color.White, RoundedCornerShape(18.dp)).padding(10.dp)) {
                    Image(qr, "QR code for the link", Modifier.fillMaxSize(), filterQuality = FilterQuality.None)
                }
            }
        }
        // ---- links
        Column(Modifier.fillMaxWidth().padding(vertical = 4.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(22.dp)).padding(18.dp)) {
            Text("Open on the iPhone", fontWeight = FontWeight.SemiBold)
            if (RemoteHost.addresses.isEmpty()) Text("This Fold isn't on Wi-Fi or a hotspot yet. Join the same Wi-Fi as the iPhone, or turn on the Fold's hotspot and join it from the iPhone.",
                fontSize = 13.sp, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(top = 6.dp))
            for (a in RemoteHost.addresses) Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                Text(a.kind, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.width(78.dp))
                Text(RemoteHost.link(a.ip), fontFamily = FontFamily.Monospace, fontSize = 15.sp, modifier = Modifier.weight(1f))
                TextButton(onClick = { clip.setText(AnnotatedString(RemoteHost.link(a.ip))) }) { Text("Copy") }
            }
            Text("Scan the QR code with the iPhone camera and the code fills itself in. Tip: in Safari tap Share → Add to Home Screen for an app icon.",
                fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 8.dp))
        }
        // ---- internet guests
        Column(Modifier.fillMaxWidth().padding(vertical = 8.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(22.dp))
            .border(1.dp, if (RemoteHost.allowInternet) MaterialTheme.colorScheme.secondary else Color.Transparent, RoundedCornerShape(22.dp)).padding(18.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Allow people over the internet", fontWeight = FontWeight.SemiBold)
                    Text(if (RemoteHost.allowInternet) "On. Anyone who has your tunnel link and the code can use this Fold. Turn off when done."
                    else "Off. Only phones on the same Wi-Fi, hotspot or your Tailscale can connect.", fontSize = 13.sp,
                        color = if (RemoteHost.allowInternet) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Switch(RemoteHost.allowInternet, { if (it) confirmInternet = true else RemoteHost.setInternet(false) })
            }
        }
        Text("While sharing, the Fold stays awake and a notification shows the code. The model runs one request at a time; others wait in line. " +
            "Your own chats and Lab settings on the Fold stay yours: guests don't see them.",
            fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(horizontal = 6.dp, vertical = 4.dp))
    }

    if (confirmInternet) AlertDialog(onDismissRequest = { confirmInternet = false },
        title = { Text("Let people in over the internet?") },
        text = { Text("This only matters if you've set up a tunnel (see the guide). Then anyone who gets the link can try codes; " +
            "the code locks out guessers and changes itself after many wrong tries, but the link is plain HTTP inside the tunnel's HTTPS. " +
            "Guests can use your Fold's battery and processor, not your files or your chats.\n\nTurns itself off when you stop sharing.") },
        confirmButton = { Button(onClick = { RemoteHost.setInternet(true); confirmInternet = false }) { Text("Allow") } },
        dismissButton = { TextButton(onClick = { confirmInternet = false }) { Text("Keep off") } })
}

@Composable
private fun HowTo() {
    Column(Modifier.fillMaxWidth().padding(vertical = 8.dp).background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(22.dp)).padding(18.dp)) {
        Text("How it works", fontWeight = FontWeight.SemiBold)
        for ((n, s) in listOf(
            "1" to "Put the Fold and the iPhone on the same Wi-Fi, or turn on the Fold's hotspot and join it from the iPhone.",
            "2" to "Tap Start sharing. A QR code and a 6-digit code appear.",
            "3" to "Scan the QR code with the iPhone camera. Chat, Play, Lab and Brain open in Safari.",
        )) Row(Modifier.padding(top = 10.dp)) {
            Text(n, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary, modifier = Modifier.width(22.dp))
            Text(s, fontSize = 14.sp)
        }
    }
}
