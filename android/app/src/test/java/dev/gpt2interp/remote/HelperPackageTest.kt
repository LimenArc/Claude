package dev.gpt2interp.remote

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import org.junit.Assert.assertTrue

/**
 * Builds the iPhone helper package from a real GPT-2 aligned file when the CI check provides one
 * (HELPER_ALIGNED, HELPER_OUT); skipped otherwise. The desktop check then runs the page's own
 * engine on it and compares with the reference model.
 */
class HelperPackageTest {
    @Test fun buildsPackageFromRealWeights() {
        val src = System.getenv("HELPER_ALIGNED")?.let(::File)
        assumeTrue(src != null && src.exists())
        val outDir = File(System.getenv("HELPER_OUT") ?: "build/helper").apply { mkdirs() }
        val hub = HelperHub(outDir) { src }
        val f = hub.packageFile()
        assertTrue("package size ${f?.length()}", f != null && f.length() in 100_000_000L..140_000_000L)
        println("helper package: ${f!!.absolutePath} ${f.length()} bytes")
    }
}
