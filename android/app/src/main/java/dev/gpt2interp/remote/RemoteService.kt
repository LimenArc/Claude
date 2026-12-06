package dev.gpt2interp.remote

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import dev.gpt2interp.MainActivity

/**
 * Keeps the Fold awake and reachable while the link is shared: a notification shows the code, the CPU and
 * Wi-Fi stay on, and Android doesn't stop the app when its screen is off. Tap "Stop sharing" to end it.
 */
class RemoteService : Service() {
    private var wake: PowerManager.WakeLock? = null
    private var wifi: WifiManager.WifiLock? = null
    private val handler = Handler(Looper.getMainLooper())
    private val tick = object : Runnable {
        override fun run() {
            if (!RemoteHost.running) { stopSelf(); return }
            RemoteHost.refresh()
            (getSystemService(NOTIFICATION_SERVICE) as NotificationManager).notify(ID, build())
            handler.postDelayed(this, 5000)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) { RemoteHost.stop(this); stopSelf(); return START_NOT_STICKY }
        val nm = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= 26) nm.createNotificationChannel(NotificationChannel(CHANNEL, "Sharing to iPhone", NotificationManager.IMPORTANCE_LOW))
        if (Build.VERSION.SDK_INT >= 34) startForeground(ID, build(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        else startForeground(ID, build())
        if (wake == null) wake = (getSystemService(POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "gpt2interp:share").apply { acquire() }
        if (wifi == null) wifi = (applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager)
            .createWifiLock(if (Build.VERSION.SDK_INT >= 29) WifiManager.WIFI_MODE_FULL_LOW_LATENCY else @Suppress("DEPRECATION") WifiManager.WIFI_MODE_FULL_HIGH_PERF, "gpt2interp:share")
            .apply { acquire() }
        handler.removeCallbacks(tick); handler.post(tick)
        // If Android kills the process, the server is gone too, so don't restart an empty service.
        return START_NOT_STICKY
    }

    private fun build(): Notification {
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)
        val stop = PendingIntent.getService(this, 1, Intent(this, RemoteService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        val ip = RemoteHost.addresses.firstOrNull()?.ip
        val text = (if (ip != null) "${RemoteHost.link(ip)}  ·  " else "") + "code ${RemoteHost.code}" +
            (if (RemoteHost.people > 0) "  ·  ${RemoteHost.people} connected" else "") +
            (if (RemoteHost.allowInternet) "  ·  internet ON" else "")
        val b = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(this, CHANNEL) else @Suppress("DEPRECATION") Notification.Builder(this)
        return b.setSmallIcon(android.R.drawable.stat_sys_upload)
            .setContentTitle("Sharing your AI to iPhone")
            .setContentText(text)
            .setOngoing(true)
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(null, "Stop sharing", stop).build())
            .build()
    }

    override fun onDestroy() {
        handler.removeCallbacks(tick)
        runCatching { wake?.release() }; runCatching { wifi?.release() }
        wake = null; wifi = null
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL = "share"
        private const val ID = 7
        const val ACTION_STOP = "dev.gpt2interp.STOP_SHARING"
    }
}
