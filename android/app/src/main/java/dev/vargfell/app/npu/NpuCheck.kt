package dev.vargfell.app.npu

import android.app.ActivityManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.IBinder
import android.os.Process
import java.io.File

/**
 * NPU check, report v2 (docs/NPU.md). The native side is vargfell_core::npu::run_check in libvargfelljni.so; the
 * DSP side is assets/npu/libvargfell_skel.so (built in CI from npu/ with upstream clang, no Qualcomm SDK).
 *
 * It runs in its own `:npu` process (see AndroidManifest.xml): a DSP crash, a driver fault or Android
 * reclaiming the memory of a 1 GB expert pool or a 3.75 GB buffer test can only end that process, never the app. Progress is
 * shared through files: the native code rewrites [reportFile] line by line, [stateFile] says
 * running / done / error, and the UI polls both. A fresh process is used for every run (the service kills
 * its own process when done), which also releases the DSP session.
 */
object NpuCheck {
    const val ASSET = "npu/libvargfell_skel.so"
    const val PROCESS_SUFFIX = ":npu"

    fun dir(ctx: Context) = File(ctx.filesDir, "npu").also { it.mkdirs() }
    fun reportFile(ctx: Context) = File(dir(ctx), "report.txt")
    fun stateFile(ctx: Context) = File(dir(ctx), "state")

    /** Copies the DSP library out of the APK's assets into a directory the DSP loader can read. */
    fun installSkel(ctx: Context): String {
        val d = File(dir(ctx), "dsp").also { it.mkdirs() }
        val out = File(d, "libvargfell_skel.so")
        try {
            ctx.assets.open(ASSET).use { inp ->
                val bytes = inp.readBytes()
                if (!out.exists() || out.length() != bytes.size.toLong() || !out.readBytes().contentEquals(bytes)) {
                    val tmp = File(d, "libvargfell_skel.so.tmp")
                    tmp.writeBytes(bytes)
                    tmp.renameTo(out)
                }
            }
            out.setReadable(true, false)
        } catch (_: Exception) {
            // not in this APK (local build without npu/build.sh): the report says "skel file FAIL"
        }
        return d.absolutePath
    }

    fun start(ctx: Context, bigMem: Boolean) {
        reportFile(ctx).writeText("")
        stateFile(ctx).writeText("starting ${System.currentTimeMillis()}")
        ctx.startService(Intent(ctx, NpuCheckService::class.java).putExtra("big", bigMem))
    }

    fun processAlive(ctx: Context): Boolean {
        val am = ctx.getSystemService(ActivityManager::class.java)
        return am.runningAppProcesses?.any { it.processName.endsWith(PROCESS_SUFFIX) } == true
    }

    data class Snapshot(val state: String, val sinceMs: Long, val report: String)

    fun read(ctx: Context): Snapshot {
        val st = runCatching { stateFile(ctx).readText().trim() }.getOrDefault("")
        val parts = st.split(" ")
        val since = parts.getOrNull(1)?.toLongOrNull() ?: 0L
        val rep = runCatching { reportFile(ctx).readText() }.getOrDefault("")
        return Snapshot(parts.firstOrNull().orEmpty(), since, rep)
    }
}

/** JNI entry of libvargfelljni.so (crates/vargfell/src/jni.rs). */
object NpuNative {
    init {
        System.loadLibrary("vargfelljni")
    }

    /** flags bit 0 = big shared-memory tests (1.5 GB, 2 GB, 3 GB, 3.75 GB). Returns the plain-text report. */
    @JvmStatic
    external fun runCheck(skelDir: String, reportPath: String, flags: Int): String
}

/** Runs one NPU check in the `:npu` process, then ends that process. */
class NpuCheckService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val big = intent?.getBooleanExtra("big", true) ?: true
        val ctx = applicationContext
        Thread(null, {
            val report = NpuCheck.reportFile(ctx)
            try {
                NpuCheck.stateFile(ctx).writeText("running ${System.currentTimeMillis()} ${Process.myPid()}")
                val skelDir = NpuCheck.installSkel(ctx)
                val txt = NpuNative.runCheck(skelDir, report.absolutePath, if (big) 1 else 0)
                report.writeText(txt)
                NpuCheck.stateFile(ctx).writeText("done ${System.currentTimeMillis()}")
            } catch (t: Throwable) {
                runCatching { report.appendText("ERROR in the :npu process: $t\nEND\n") }
                runCatching { NpuCheck.stateFile(ctx).writeText("error ${System.currentTimeMillis()}") }
            }
            stopSelf()
            Process.killProcess(Process.myPid())
        }, "vargfell-npu-check", 8L shl 20).start()
        return START_NOT_STICKY
    }
}
