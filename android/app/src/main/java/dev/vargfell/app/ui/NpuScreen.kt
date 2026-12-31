package dev.vargfell.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.vargfell.app.npu.NpuCheck
import kotlinx.coroutines.delay

/**
 * "NPU check": runs the Hexagon probes (report v2) (vargfell_core::npu) in the separate :npu process and shows
 * each result with its numbers and hex error codes, plus a plain-text report to copy and paste back.
 */
@Composable
fun NpuScreen(onBack: () -> Unit) {
    val g = LocalVargfell.current
    val ctx = LocalContext.current
    val clip = LocalClipboardManager.current
    var snap by remember { mutableStateOf(NpuCheck.read(ctx)) }
    var running by remember { mutableStateOf(false) }
    var died by remember { mutableStateOf(false) }
    var bigMem by remember { mutableStateOf(true) }
    var copied by remember { mutableStateOf(false) }

    // poll the report while a run is in flight (and once when the screen opens)
    LaunchedEffect(running) {
        while (true) {
            val s = NpuCheck.read(ctx)
            snap = s
            val inFlight = s.state == "starting" || s.state == "running"
            if (inFlight) {
                val age = System.currentTimeMillis() - s.sinceMs
                val grace = if (s.state == "starting") 15_000 else 3_000
                if (age > grace && !NpuCheck.processAlive(ctx)) {
                    died = true
                    running = false
                    NpuCheck.stateFile(ctx).writeText("died ${System.currentTimeMillis()}")
                    break
                }
                running = true
            } else {
                running = false
                if (s.state != "died") died = false else died = true
                break
            }
            delay(400)
        }
    }

    val diedNote = "NOTE: the :npu process stopped before the check finished (DSP/driver fault, or Android reclaimed its memory). " +
        "The last line above is the step it was on."
    val reportText = buildString {
        append(snap.report.trimEnd())
        if (died) append("\n").append(diedNote)
        append("\n")
    }

    Column(Modifier.fillMaxSize().background(g.bg).systemBarsPadding()) {
        Row(Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, "Back", tint = g.text) }
            Text("NPU check", style = MaterialTheme.typography.titleMedium, color = g.text)
        }
        Column(Modifier.verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Panel("Hexagon NPU (compute DSP)", Modifier.fillMaxWidth()) {
                Small(
                    "Checks whether Vargfell's NPU decode can beat the CPU: opens an unsigned FastRPC session on the " +
                        "compute DSP, runs Vargfell's own HVX kernels, and measures read bandwidth on 1-4 DSP threads under " +
                        "four power settings, call and shared-memory doorbell latency, VTCM, and a Qwen4 expert benchmark " +
                        "on the NPU and on the CPU (1 GB of test weights). It runs in a separate process, so a failure " +
                        "cannot crash the app. Takes 1-2 minutes; keep this screen open and the phone unplugged and cool."
                )
                Spacer(Modifier.height(10.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("Big memory tests (1.5 GB, 2 GB, 3 GB, 3.75 GB)", color = g.text, style = MaterialTheme.typography.bodyMedium)
                        Small("Skipped automatically when there isn't enough free RAM.")
                    }
                    Switch(checked = bigMem, onCheckedChange = { bigMem = it }, enabled = !running)
                }
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Button(
                        onClick = {
                            copied = false
                            died = false
                            NpuCheck.start(ctx, bigMem)
                            snap = NpuCheck.read(ctx)
                            running = true
                        },
                        enabled = !running,
                    ) { Text(if (running) "Running…" else "Run NPU check") }
                    OutlinedButton(
                        onClick = { clip.setText(AnnotatedString(reportText)); copied = true },
                        enabled = snap.report.isNotBlank(),
                    ) { Text(if (copied) "Copied" else "Copy report") }
                }
                if (running) {
                    Spacer(Modifier.height(10.dp))
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                }
            }
            if (died) {
                Panel("Stopped early", Modifier.fillMaxWidth()) { Small(diedNote) }
            }
            val lines = snap.report.lines().filter { it.isNotBlank() }
            if (lines.isNotEmpty()) {
                Panel("Results", Modifier.fillMaxWidth()) {
                    SelectionContainer {
                        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            for (l in lines) ResultLine(l)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ResultLine(line: String) {
    val g = LocalVargfell.current
    val tag = line.substringBefore(' ')
    val color = when (tag) {
        "PASS" -> g.live
        "FAIL" -> Color(0xFFD9534F)
        "SKIP" -> g.muted
        "INFO" -> g.accent
        else -> null
    }
    if (color == null) {
        val strong = line.startsWith("SUMMARY") || line.startsWith("Vargfell") || line.startsWith("expert =")
        Text(line, style = MaterialTheme.typography.labelSmall, color = if (strong) g.text else g.muted)
        return
    }
    val rest = line.substringAfter(' ')
    val name = rest.substringBefore(": ")
    val detail = rest.substringAfter(": ", "")
    Row(verticalAlignment = Alignment.Top) {
        Text(
            tag, color = Color.White, fontSize = 11.sp,
            modifier = Modifier.background(color, RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 2.dp)
        )
        Spacer(Modifier.width(8.dp))
        Column {
            Text(name, color = g.text, style = MaterialTheme.typography.bodyMedium)
            if (detail.isNotEmpty()) Text(detail, color = g.muted, fontFamily = FontFamily.Monospace, fontSize = 12.sp, lineHeight = 16.sp)
        }
    }
}
