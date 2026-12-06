package dev.gpt2interp.remote

import android.content.Context
import android.content.Intent
import android.os.Build
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.net.Inet4Address
import java.net.NetworkInterface

/** One way an iPhone can reach the Fold. */
data class Address(val kind: String, val ip: String)

/**
 * Keeps the shared link running for the whole app process (it outlives screen changes, and the foreground
 * service keeps the process alive while the Fold's screen is off). Only the app's own screen starts or stops it.
 */
object RemoteHost {
    const val FIRST_PORT = 8080

    var running by mutableStateOf(false); private set
    var port by mutableIntStateOf(0); private set
    var code by mutableStateOf(""); private set
    var error by mutableStateOf<String?>(null); private set
    var addresses by mutableStateOf<List<Address>>(emptyList()); private set
    var people by mutableIntStateOf(0); private set
    var allowInternet by mutableStateOf(false); private set

    private var server: RemoteServer? = null
    private var auth: RemoteAuth? = null

    fun start(ctx: Context, backend: RemoteBackend) {
        if (running) return
        error = null
        val app = ctx.applicationContext
        val a = RemoteAuth()
        var s: RemoteServer? = null
        for (p in FIRST_PORT until FIRST_PORT + 10) {
            val candidate = RemoteServer(p, backend, a, { name -> runCatching { app.assets.open("remote-web/$name") }.getOrNull() },
                { Log.i("RemoteServer", it) })
            try { candidate.startServer(); s = candidate; port = p; break } catch (e: java.io.IOException) { /* port busy, try the next */ }
        }
        if (s == null) { error = "Couldn't open a port on this phone (8080 to 8089 are all in use)."; return }
        // Internet guests always start switched off; the owner turns them on for this session only.
        allowInternet = false
        s.allowInternet = false
        server = s; auth = a; code = a.code; running = true
        refresh()
        val intent = Intent(app, RemoteService::class.java)
        if (Build.VERSION.SDK_INT >= 26) app.startForegroundService(intent) else app.startService(intent)
    }

    fun stop(ctx: Context) {
        server?.stop(); server = null; auth = null
        running = false; code = ""; people = 0; allowInternet = false
        ctx.applicationContext.stopService(Intent(ctx.applicationContext, RemoteService::class.java))
    }

    /** New code: everyone signed in is signed out and has to type the new one. */
    fun newCode() { auth?.let { it.regenerate(); code = it.code } }

    fun setInternet(on: Boolean) { allowInternet = on; server?.allowInternet = on }

    /** Called every couple of seconds by the screen and the service. */
    fun refresh() {
        val a = auth ?: return
        code = a.code
        people = a.activeCount()
        addresses = localAddresses()
    }

    fun link(ip: String) = "http://$ip:$port/"

    fun localAddresses(): List<Address> = runCatching {
        NetworkInterface.getNetworkInterfaces().toList().filter { it.isUp && !it.isLoopback }.flatMap { ni ->
            ni.inetAddresses.toList().filterIsInstance<Inet4Address>().filter { !it.isLoopbackAddress }.map { ip ->
                val s = ip.hostAddress ?: ""
                val n = ni.name.lowercase()
                val kind = when {
                    n.startsWith("tun") && s.startsWith("100.") -> "Tailscale"
                    n.startsWith("wlan") || n.startsWith("swlan") || n.startsWith("ap") -> if (n.startsWith("swlan") || n.startsWith("ap")) "Hotspot" else "Wi-Fi"
                    n.startsWith("rmnet") || n.startsWith("ccmni") -> "Mobile data"
                    else -> "Network"
                }
                Address(kind, s)
            }
        }.filter { it.kind != "Mobile data" }   // carrier addresses can't be reached from another phone
            .sortedBy { listOf("Wi-Fi", "Hotspot", "Tailscale", "Network").indexOf(it.kind) }
    }.getOrDefault(emptyList())
}
