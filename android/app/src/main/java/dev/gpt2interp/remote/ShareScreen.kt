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
import android.content.Intent
import android.provider.Settings
import androidx.compose.foundation.clickable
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

private val Grad = androidx.compose.ui.graphics.SolidColor(dev.gpt2interp.Fold.Line)

/** Black-on-white QR code, one pixel per module (scaled up crisp by the Image). */
fun qrBitmap(text: String): Bitmap {
    val m = QRCodeWriter().encode(text, BarcodeFormat.QR_CODE, 0, 0, mapOf(EncodeHintType.MARGIN to 1, EncodeHintType.ERROR_CORRECTION to ErrorCorrectionLevel.M))
    val px = IntArray(m.width * m.height) { i -> if (m.get(i % m.width, i / m.width)) 0xFF000000.toInt() else 0xFFFFFFFF.toInt() }
    return Bitmap.createBitmap(px, m.width, m.height, Bitmap.Config.ARGB_8888)
}

/**
 * Lab → Use another phone as a remote. Turns the link on or off, shows the QR code (hotspot address first), the 6-digit
 * code, which phones are connected, and the switch for internet guests (off unless the owner turns it on, every time).
 * Built for a second Android phone (like a Galaxy A15) on the Fold's own hotspot, and still works for an iPhone on Wi-Fi.
 */
@Composable
fun ShareScreen(start: () -> Unit) {
    val ctx = LocalContext.current
    val clip = LocalClipboardManager.current
    var confirmInternet by remember { mutableStateOf(false) }
    val notifyPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { start() }
    LaunchedEffect(RemoteHost.running) { while (RemoteHost.running) { RemoteHost.refresh(); delay(2000) } }
    LaunchedEffect(Unit) { if (dev.gpt2interp.DebugShots.shot == "remote" && !RemoteHost.running) start() }
    val ink2 = dev.gpt2interp.Fold.Ink2
    val accent = dev.gpt2interp.Fold.Accent
    val card = Modifier.fillMaxWidth().padding(vertical = 6.dp).background(dev.gpt2interp.Fold.Surface, RoundedCornerShape(20.dp))
        .border(1.dp, dev.gpt2interp.Fold.Line, RoundedCornerShape(20.dp)).padding(18.dp)

    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(bottom = 24.dp)) {
        // ---- hero
        Column(card) {
            Text("Use another phone as a remote", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            Text("Type on the other phone, the model runs here on the Fold, and the answer shows there. Nothing goes to a cloud.",
                fontSize = 14.sp, color = ink2, modifier = Modifier.padding(top = 4.dp))
            Spacer(Modifier.height(14.dp))
            if (!RemoteHost.running) {
                Button(onClick = {
                    if (Build.VERSION.SDK_INT >= 33 && ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
                        notifyPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
                    else start()
                }, modifier = Modifier.fillMaxWidth().height(52.dp), shape = RoundedCornerShape(16.dp)) { Text("Start", fontSize = 16.sp) }
                RemoteHost.error?.let { Text(it, color = MaterialTheme.colorScheme.error, fontSize = 13.sp, modifier = Modifier.padding(top = 8.dp)) }
            } else {
                OutlinedButton(onClick = { RemoteHost.stop(ctx) }, modifier = Modifier.fillMaxWidth().height(48.dp), shape = RoundedCornerShape(16.dp)) { Text("Stop") }
            }
        }
        HotspotCard(card) { openHotspotSettings(ctx) }
        if (!RemoteHost.running) { HowTo(card); return@Column }

        val addr = RemoteHost.bestAddress
        // ---- code + QR
        Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Column(Modifier.weight(1f).background(dev.gpt2interp.Fold.Surface, RoundedCornerShape(20.dp))
                .border(1.dp, dev.gpt2interp.Fold.Line, RoundedCornerShape(20.dp)).padding(18.dp)) {
                Text("Code", fontSize = 13.sp, color = ink2)
                Text(RemoteHost.code.chunked(3).joinToString(" "), fontSize = 34.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace,
                    letterSpacing = 2.sp, modifier = Modifier.padding(vertical = 6.dp))
                Text("The QR code fills it in for you.", fontSize = 13.sp, color = ink2)
                TextButton(onClick = { RemoteHost.newCode() }, modifier = Modifier.padding(top = 4.dp)) { Text("New code (signs everyone out)") }
            }
            if (addr != null) {
                val qr = remember(addr.ip, RemoteHost.port, RemoteHost.code) { qrBitmap(RemoteHost.link(addr.ip) + "#code=" + RemoteHost.code).asImageBitmap() }
                Box(Modifier.size(156.dp).background(Color.White, RoundedCornerShape(18.dp)).padding(10.dp)) {
                    Image(qr, "QR code for the link", Modifier.fillMaxSize(), filterQuality = FilterQuality.None)
                }
            }
        }
        // ---- connected phones
        Column(card) {
            Text("Connected phones", fontWeight = FontWeight.SemiBold)
            val list = RemoteHost.devices
            if (list.isEmpty()) Text("None yet. Scan the QR code from the other phone.", fontSize = 13.sp, color = ink2, modifier = Modifier.padding(top = 6.dp))
            for (d in list) Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                Box(Modifier.size(8.dp).background(if (d.active) dev.gpt2interp.Fold.Green else dev.gpt2interp.Fold.Ink3, RoundedCornerShape(4.dp)))
                Text(d.name, fontSize = 15.sp, modifier = Modifier.padding(start = 10.dp).weight(1f))
                Text(if (d.active) "connected" else "away", fontSize = 13.sp, color = ink2)
            }
        }
        // ---- links: pick which address the QR uses
        Column(card) {
            Text("Address", fontWeight = FontWeight.SemiBold)
            if (RemoteHost.addresses.isEmpty()) Text("The Fold isn't on Wi-Fi or a hotspot yet. Turn on its hotspot above, then come back here.",
                fontSize = 13.sp, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(top = 6.dp))
            for (a in RemoteHost.addresses) {
                val on = a.ip == addr?.ip
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp).fillMaxWidth()
                    .background(if (on) accent.copy(alpha = .14f) else Color.Transparent, RoundedCornerShape(12.dp))
                    .clickable { RemoteHost.chosenIp = a.ip }.padding(horizontal = 10.dp, vertical = 6.dp)) {
                    Text(a.kind, fontSize = 12.sp, color = if (on) accent else ink2, modifier = Modifier.width(78.dp))
                    Text(RemoteHost.link(a.ip), fontFamily = FontFamily.Monospace, fontSize = 15.sp, modifier = Modifier.weight(1f))
                    TextButton(onClick = { clip.setText(AnnotatedString(RemoteHost.link(a.ip))) }) { Text("Copy") }
                }
            }
            if (RemoteHost.addresses.size > 1) Text("Tap an address to put it in the QR code. Use Hotspot when the other phone is on the Fold's hotspot.",
                fontSize = 12.sp, color = ink2, modifier = Modifier.padding(top = 8.dp))
        }
        // ---- internet guests
        Column(Modifier.fillMaxWidth().padding(vertical = 6.dp).background(dev.gpt2interp.Fold.Surface, RoundedCornerShape(20.dp))
            .border(1.dp, if (RemoteHost.allowInternet) MaterialTheme.colorScheme.secondary else dev.gpt2interp.Fold.Line, RoundedCornerShape(20.dp)).padding(18.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Allow people over the internet", fontWeight = FontWeight.SemiBold)
                    Text(if (RemoteHost.allowInternet) "On. Anyone who has your tunnel link and the code can use this Fold. Turn off when done."
                    else "Off. Only phones on the Fold's hotspot, the same Wi-Fi or your Tailscale can connect.", fontSize = 13.sp,
                        color = if (RemoteHost.allowInternet) MaterialTheme.colorScheme.secondary else ink2)
                }
                Switch(RemoteHost.allowInternet, { if (it) confirmInternet = true else RemoteHost.setInternet(false) })
            }
        }
        Text("While this is on, the Fold stays awake and a notification shows the code. The model answers one request at a time; others wait in line. " +
            "Your own chats and Lab settings on the Fold stay yours: the other phone doesn't see them.",
            fontSize = 12.sp, color = ink2, modifier = Modifier.padding(horizontal = 6.dp, vertical = 4.dp))
    }

    if (confirmInternet) AlertDialog(onDismissRequest = { confirmInternet = false },
        title = { Text("Let people in over the internet?") },
        text = { Text("This only matters if you've set up a tunnel (see the guide). Then anyone who gets the link can try codes; " +
            "the code locks out guessers and changes itself after many wrong tries, but the link is plain HTTP inside the tunnel's HTTPS. " +
            "Guests can use your Fold's battery and processor, not your files or your chats.\n\nTurns itself off when you stop.") },
        confirmButton = { Button(onClick = { RemoteHost.setInternet(true); confirmInternet = false }) { Text("Allow") } },
        dismissButton = { TextButton(onClick = { confirmInternet = false }) { Text("Keep off") } })
}

/** Opens the phone's own hotspot page. The app never turns the hotspot on itself: that's the owner's switch. */
fun openHotspotSettings(ctx: android.content.Context) {
    val tries = listOf(
        Intent("android.settings.TETHER_SETTINGS"),
        Intent().setClassName("com.android.settings", "com.android.settings.Settings\$TetherSettingsActivity"),
        Intent(Settings.ACTION_WIRELESS_SETTINGS),
        Intent(Settings.ACTION_SETTINGS),
    )
    for (i in tries) {
        i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        if (runCatching { ctx.startActivity(i) }.isSuccess) return
    }
}

@Composable
private fun HotspotCard(card: Modifier, open: () -> Unit) {
    val hotspotOn = RemoteHost.addresses.any { it.kind == "Hotspot" } || (!RemoteHost.running && remember { RemoteHost.localAddresses() }.any { it.kind == "Hotspot" })
    Column(card) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(8.dp).background(if (hotspotOn) dev.gpt2interp.Fold.Green else dev.gpt2interp.Fold.Ink3, RoundedCornerShape(4.dp)))
            Text(if (hotspotOn) "Hotspot is on" else "Hotspot is off", fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(start = 10.dp).weight(1f))
            TextButton(onClick = open) { Text(if (hotspotOn) "Hotspot settings" else "Turn on hotspot") }
        }
        Text(if (hotspotOn) "On the other phone, join this hotspot in Wi-Fi settings. On Samsung, the Fold's Mobile Hotspot page has a QR code the other phone's camera can scan to join."
            else "No Wi-Fi needed: turn on the Fold's Mobile Hotspot, join it from the other phone, then tap Start. Wi-Fi also works if both phones are on the same one.",
            fontSize = 13.sp, color = dev.gpt2interp.Fold.Ink2, modifier = Modifier.padding(top = 6.dp))
    }
}

@Composable
private fun HowTo(card: Modifier) {
    Column(card) {
        Text("How it works", fontWeight = FontWeight.SemiBold)
        for ((n, s) in listOf(
            "1" to "Turn on the Fold's hotspot and join it from the other phone (or put both on the same Wi-Fi).",
            "2" to "Tap Start. A QR code and a 6-digit code appear.",
            "3" to "Scan the QR code with the other phone's camera. Chat, Play, Lab and Brain open in its browser (Chrome on a Galaxy, Safari on an iPhone).",
            "4" to "On a Galaxy, Chrome's menu → Add to Home screen gives it an app icon.",
        )) Row(Modifier.padding(top = 10.dp)) {
            Text(n, fontWeight = FontWeight.Bold, color = dev.gpt2interp.Fold.Accent, modifier = Modifier.width(22.dp))
            Text(s, fontSize = 14.sp)
        }
    }
}
