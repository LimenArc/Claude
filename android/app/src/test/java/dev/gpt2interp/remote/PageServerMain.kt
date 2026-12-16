package dev.gpt2interp.remote

import java.io.File

/**
 * The phone server with the stand-in engine, for the browser test of dropped connections (.github/scripts/drop_test.py).
 * Args: port, web folder. Prints "CODE <6 digits>". Reads commands on stdin: "forget" drops every reply in progress
 * (as if the app restarted), "quiet <ms>" / "word <ms>" set the slow reply's timing.
 */
fun main(args: Array<String>) {
    val port = args[0].toInt()
    val web = File(args[1])
    val backend = FakeBackend().apply { slowQuietMs = 2500; slowWordMs = 400 }
    val auth = RemoteAuth()
    val server = RemoteServer(port, backend, auth, { File(web, it).takeIf { f -> f.isFile }?.inputStream() })
    server.keepAliveMs = 1000
    server.startServer()
    println("CODE ${auth.code}"); System.out.flush()
    while (true) {
        val line = readLine() ?: break
        val p = line.trim().split(" ")
        when (p[0]) {
            "forget" -> { server.streams.clear(); println("forgot") }
            "quiet" -> backend.slowQuietMs = p[1].toLong()
            "word" -> backend.slowWordMs = p[1].toLong()
        }
        System.out.flush()
    }
    server.stop()
}
