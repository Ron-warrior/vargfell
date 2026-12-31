package dev.vargfell.app

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.IBinder
import dev.vargfell.app.engine.EngineService
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.ui.res.painterResource
import dev.vargfell.app.engine.ModelChoice
import dev.vargfell.app.engine.Paths
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import dev.vargfell.app.ui.*

class MainActivity : ComponentActivity() {
    private var bound = false
    private val conn = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {}
        override fun onServiceDisconnected(name: ComponentName?) {}
    }

    /**
     * While Vargfell is visible, bind the :engine process with BIND_IMPORTANT so the
     * framework treats it like the foreground app (top-app cpuset: X4 + A720s),
     * not like a background service. BIND_AUTO_CREATE starts it if needed.
     */
    override fun onStart() {
        super.onStart()
        if (dev.vargfell.app.engine.Paths.modelReady(this)) {
            bound = bindService(Intent(this, EngineService::class.java), conn, Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT)
        }
    }

    override fun onStop() {
        if (bound) {
            unbindService(conn)
            bound = false
        }
        super.onStop()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (android.os.Build.VERSION.SDK_INT >= 33) requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        setContent {
            VargfellTheme {
                val vm: ChatViewModel = viewModel()
                // keep the screen awake while Vargfell is open (answers can take a while)
                val view = androidx.compose.ui.platform.LocalView.current
                DisposableEffect(vm.keepScreenOn) {
                    view.keepScreenOn = vm.keepScreenOn
                    onDispose { view.keepScreenOn = false }
                }
                var home by remember { mutableStateOf(false) }
                BackHandler(enabled = home) { home = false }
                when {
                    !vm.modelInstalled -> SetupScreen(vm)
                    home -> HomeScreen(vm) { home = false }
                    else -> ChatScreen(vm) { home = true }
                }
            }
        }
    }
}

@Composable
fun SetupScreen(vm: ChatViewModel) {
    val g = LocalVargfell.current
    val ctx = androidx.compose.ui.platform.LocalContext.current
    val p by vm.installer.progress.collectAsStateWithLifecycle()
    Column(
        Modifier.fillMaxSize().background(g.bg).systemBarsPadding().verticalScroll(rememberScrollState()).padding(28.dp),
        verticalArrangement = Arrangement.Center
    ) {
        Icon(painterResource(R.drawable.ic_vargfell_glyph), null, tint = g.accent, modifier = Modifier.size(48.dp))
        Spacer(Modifier.height(16.dp))
        Text("Vargfell", style = MaterialTheme.typography.titleMedium, fontSize = 26.sp, color = g.text)
        Spacer(Modifier.height(6.dp))
        Text("A 35B mixture-of-experts mind, running wild on your phone. No cloud.", style = MaterialTheme.typography.bodyLarge, color = g.muted)
        Spacer(Modifier.height(20.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ModelChoice.entries.forEach { m ->
                val sel = vm.model == m
                Text(
                    m.title, style = MaterialTheme.typography.labelSmall, color = if (sel) g.onBubbleUser else g.muted,
                    modifier = Modifier.clip(CircleShape).background(if (sel) g.bubbleUser else g.surface)
                        .border(0.5.dp, g.hairline, CircleShape).clickable { vm.selectModel(m) }
                        .padding(horizontal = 14.dp, vertical = 7.dp)
                )
            }
        }
        Spacer(Modifier.height(16.dp))
        if (vm.model == ModelChoice.VARGFELL) {
            Text(vm.model.subtitle, style = MaterialTheme.typography.bodyMedium, color = g.text)
            Spacer(Modifier.height(10.dp))
            Text(
                "The model is converted once on a PC (see the README: vargfell qwen4-convert), then copied to this phone. " +
                    "Put the whole converted folder (the .vgf file, its .ple file and tiktoken.model, about 62 GB) here:",
                style = MaterialTheme.typography.bodyMedium, color = g.muted
            )
            Spacer(Modifier.height(8.dp))
            Text(Paths.vargfellDir(ctx).absolutePath, style = MaterialTheme.typography.labelSmall, color = g.accent)
            Spacer(Modifier.height(16.dp))
            Chip("I've copied it: check again") { vm.rescan() }
        } else {
            Text(
                "Downloads Meta's Muse Glimmer 1.5 exactly as trained (4-bit, about 14.4 GB). Use Wi-Fi and keep ~15 GB free.",
                style = MaterialTheme.typography.bodyMedium, color = g.muted
            )
            Spacer(Modifier.height(16.dp))
            when {
                p.error != null -> {
                    Text("Download paused: ${p.error}", color = g.accent, style = MaterialTheme.typography.bodyMedium)
                    Spacer(Modifier.height(12.dp)); Chip("Resume") { vm.installModel() }
                }
                p.stage == "idle" -> Chip("Download Muse Glimmer 1.5") { vm.installModel() }
                else -> {
                    Text(p.stage, color = g.text, style = MaterialTheme.typography.bodyMedium)
                    if (p.totalBytes > 0) {
                        Spacer(Modifier.height(10.dp))
                        LinearProgressIndicator(
                            progress = { p.doneBytes.toFloat() / p.totalBytes }, color = g.accent, trackColor = g.hairline,
                            modifier = Modifier.fillMaxWidth().clip(CircleShape)
                        )
                        Spacer(Modifier.height(6.dp))
                        Text("%.2f of %.2f GB".format(p.doneBytes / 1e9, p.totalBytes / 1e9), color = g.muted, style = MaterialTheme.typography.labelSmall)
                    }
                }
            }
        }
    }
}
