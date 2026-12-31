package dev.vargfell.app.engine

import android.app.ActivityManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Binder
import android.os.Build
import android.os.IBinder
import android.os.Process
import android.os.PowerManager
import java.io.File

/**
 * Runs the Rust engine *inside this service's own process* (`android:process=":engine"`):
 * the service loads libvargfelljni.so and calls NativeEngine.run on a thread.
 *
 * Why not spawn the executable any more: a child process inherits the cpuset it was
 * started in, and on the user's HyperOS phone that was 3x A520 + 1x A720, so the 30B
 * model ran on four mostly-little cores. An app's own process is moved between cpusets
 * by the framework (top-app while the activity binds it with BIND_IMPORTANT), which
 * gives the engine the X4 and all A720s. Restart = kill the :engine process and start again.
 * libvargfell.so (the executable) still ships for ModelInstaller's convert step.
 */
class EngineService : Service() {
    private var thread: Thread? = null
    private var wake: PowerManager.WakeLock? = null
    private val binder = Binder()

    override fun onBind(intent: Intent?): IBinder {
        startForegroundCompat()
        launch()
        return binder
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForegroundCompat()
        launch()
        return START_STICKY
    }

    @Synchronized
    private fun launch() {
        if (thread?.isAlive == true) return
        if (!Paths.modelReady(this)) return
        val model = Paths.model(this)
        // read once by the engine (OnceLock) before the first matmul, so set it before run()
        android.system.Os.setenv("VARGFELL_ACT_X2", if (Prefs.actX2(this)) "1" else "0", true)
        File(filesDir, "engine.pid").writeText(Process.myPid().toString())
        val budget = Prefs.budgetGb(this)
        val args = mutableListOf(
            "serve", model.absolutePath,
            "--tokenizer", Paths.tokenizer(this).absolutePath,
            "--port", PORT.toString(),
            "--ctx", Prefs.context(this).toString(),
            "--draft", Prefs.draft(this).toString(),
            // per-model: a parked KV cache only fits the model that wrote it
            "--sessions", File(filesDir, "sessions-${Paths.choice(this).id}").absolutePath,
        )
        if (Prefs.threads(this) > 0) args += listOf("--threads", Prefs.threads(this).toString())
        if (budget > 0f) args += listOf("--budget-gb", budget.toString())
        val log = File(filesDir, "engine.log").absolutePath
        wake = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "vargfell:engine").apply { acquire() }
        // big stack: the engine's own threads are spawned by Rust; this one only serves
        thread = Thread(null, {
            NativeEngine.run(args.joinToString("\u0001"), log)
            // run() returning means the server stopped: let the process go
            stopSelf()
        }, "vargfell-engine", 8L shl 20).apply { start() }
    }

    override fun onDestroy() {
        wake?.let { if (it.isHeld) it.release() }
        super.onDestroy()
        // the native server cannot be stopped from a JVM thread: end the :engine process
        Process.killProcess(Process.myPid())
    }

    private fun startForegroundCompat() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, "Vargfell engine", NotificationManager.IMPORTANCE_LOW)
        )
        val n = Notification.Builder(this, CHANNEL)
            .setContentTitle("Vargfell is running on-device")
            .setContentText("Local model · nothing leaves your phone")
            .setSmallIcon(dev.vargfell.app.R.drawable.ic_vargfell_glyph)
            .setOngoing(true)
            .build()
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(1, n)
        }
    }

    companion object {
        const val PORT = 8378
        const val CHANNEL = "engine"
        fun start(ctx: Context) {
            ctx.startForegroundService(Intent(ctx, EngineService::class.java))
        }

        /** Stop the engine (no model to run). */
        fun stop(ctx: Context) {
            val app = ctx.applicationContext
            ctx.stopService(Intent(ctx, EngineService::class.java))
            enginePid(app)?.let { Process.killProcess(it) }
        }

        /** pid of the running :engine process, if any. */
        fun enginePid(ctx: Context): Int? {
            val am = ctx.getSystemService(ActivityManager::class.java)
            return am.runningAppProcesses?.firstOrNull { it.processName.endsWith(":engine") }?.pid
        }

        /** Kill the :engine process (the native server lives there) and start it again. */
        fun restart(ctx: Context) {
            val app = ctx.applicationContext
            ctx.stopService(Intent(ctx, EngineService::class.java))
            enginePid(app)?.let { Process.killProcess(it) }
            Thread {
                // wait for the old process (and its port) to go away
                for (i in 0 until 50) {
                    if (enginePid(app) == null) break
                    Thread.sleep(100)
                }
                start(app)
            }.start()
        }
    }
}

/** JNI entry of libvargfelljni.so (crates/vargfell/src/jni.rs). Blocks while the engine serves. */
object NativeEngine {
    init {
        System.loadLibrary("vargfelljni")
    }

    @JvmStatic
    external fun run(args: String, log: String)
}

/** The two models this app can run. Vargfell (dsq163 Qwen4-35B-A3B, d16) is the default. */
enum class ModelChoice(val id: String, val title: String, val subtitle: String) {
    VARGFELL("vargfell", "Vargfell", "Qwen4-35B-A3B Uncensored (dsq163) · q8 experts + BF16 dense"),
    GLIMMER("glimmer", "Glimmer 1.5", "Muse Glimmer 1.5 30B · Meta's exact QAT INT4");
    companion object { fun of(id: String?) = entries.firstOrNull { it.id == id } ?: VARGFELL }
}

object Paths {
    fun root(ctx: Context): File = (ctx.getExternalFilesDir(null) ?: ctx.filesDir).also { it.mkdirs() }
    /** Folder for the Vargfell model: the converted .vgf, its .ple sidecar and tiktoken.model. */
    fun vargfellDir(ctx: Context) = File(root(ctx), "vargfell").also { it.mkdirs() }
    /** Folder for Glimmer: glimmer-1.5-30b.vgf, tokenizer.json and the assistant/ drafter. */
    fun glimmerDir(ctx: Context) = File(root(ctx), "glimmer").also { it.mkdirs() }

    /**
     * The Vargfell model file: the first .vgf in vargfell/ (files converted by Glint as .glint
     * are accepted too: the on-disk format is identical). Its .ple sidecar is the file named in
     * the model header, so keep the pair exactly as the converter wrote them.
     */
    fun vargfellModel(ctx: Context): File {
        val d = vargfellDir(ctx)
        val all = d.listFiles()?.filter { it.isFile && (it.name.endsWith(".vgf") || it.name.endsWith(".glint")) }.orEmpty()
        return all.sortedBy { if (it.name.endsWith(".vgf")) 0 else 1 }.firstOrNull() ?: File(d, "vargfell-dsq163-d16.vgf")
    }
    fun vargfellReady(ctx: Context): Boolean {
        val d = vargfellDir(ctx)
        return vargfellModel(ctx).exists() && File(d, "tiktoken.model").exists() &&
            (d.listFiles()?.any { it.name.endsWith(".ple") } == true)
    }
    fun glimmerModel(ctx: Context) = File(glimmerDir(ctx), "glimmer-1.5-30b.vgf")
    fun glimmerReady(ctx: Context) = glimmerModel(ctx).exists()

    fun choice(ctx: Context) = ModelChoice.of(Prefs.model(ctx))
    fun ready(ctx: Context, m: ModelChoice) = if (m == ModelChoice.VARGFELL) vargfellReady(ctx) else glimmerReady(ctx)
    /** The selected model's file (may not exist yet). */
    fun model(ctx: Context): File = if (choice(ctx) == ModelChoice.VARGFELL) vargfellModel(ctx) else glimmerModel(ctx)
    fun modelReady(ctx: Context) = ready(ctx, choice(ctx))
    fun tokenizer(ctx: Context) = File(glimmerDir(ctx), "tokenizer.json")
    fun meta(ctx: Context) = File(glimmerDir(ctx), "meta").also { it.mkdirs() }
    /** DFlash-2 drafter lives next to the Glimmer model; the engine picks it up automatically. */
    fun drafter(ctx: Context) = File(glimmerDir(ctx), "assistant").also { it.mkdirs() }
    fun drafterReady(ctx: Context) = File(drafter(ctx), "model.safetensors").let { it.exists() && it.length() == DRAFTER_BYTES } &&
        File(drafter(ctx), "config.json").exists()
    const val DRAFTER_BYTES = 1750416504L
}

object Prefs {
    private fun p(ctx: Context) = ctx.getSharedPreferences("vargfell", Context.MODE_PRIVATE)
    fun budgetGb(ctx: Context) = p(ctx).getFloat("budget_gb", 0f) // 0 = auto
    fun threads(ctx: Context) = p(ctx).getInt("threads", 0)       // 0 = engine picks the big cores (1x X4 + 4x A720)
    fun context(ctx: Context) = p(ctx).getInt("ctx", 32768)
    fun draft(ctx: Context) = p(ctx).getInt("draft", 15)
    fun effort(ctx: Context) = p(ctx).getString("effort", "high") ?: "high"
    fun setEffort(ctx: Context, e: String) = p(ctx).edit().putString("effort", e).apply()
    fun setBudget(ctx: Context, gb: Float) = p(ctx).edit().putFloat("budget_gb", gb).apply()
    fun model(ctx: Context) = p(ctx).getString("model", ModelChoice.VARGFELL.id)
    fun setModel(ctx: Context, id: String) = p(ctx).edit().putString("model", id).commit() // the :engine process reads it on restart
    /** Residual int8 ("x2") activations for Vargfell: on by default (passes the quality gate). */
    fun actX2(ctx: Context) = p(ctx).getBoolean("act_x2", true)
    fun setActX2(ctx: Context, v: Boolean) = p(ctx).edit().putBoolean("act_x2", v).commit()
    fun keepScreenOn(ctx: Context) = p(ctx).getBoolean("keep_screen_on", true)
    fun setKeepScreenOn(ctx: Context, v: Boolean) = p(ctx).edit().putBoolean("keep_screen_on", v).apply()
}
