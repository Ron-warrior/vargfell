package dev.vargfell.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/** Vargfell's cold slate / frost palette: night-fell slate, snow, glacier-blue accent. */
data class VargfellColors(
    val bg: Color,
    val surface: Color,      // cards
    val bubbleUser: Color,
    val onBubbleUser: Color,
    val bubbleAi: Color,
    val text: Color,
    val muted: Color,
    val hairline: Color,
    val accent: Color,
    val live: Color,
)

val Light = VargfellColors(
    bg = Color(0xFFF3F6F9), surface = Color(0xFFFFFFFF), bubbleUser = Color(0xFF1F2A36),
    onBubbleUser = Color(0xFFEEF3F8), bubbleAi = Color(0xFFE4EBF2), text = Color(0xFF18212B),
    muted = Color(0xFF6E7C8C), hairline = Color(0xFFD6DEE7), accent = Color(0xFF4F86B8), live = Color(0xFF3E9C8A),
)
val Dark = VargfellColors(
    bg = Color(0xFF0E1318), surface = Color(0xFF161D25), bubbleUser = Color(0xFFDCE6F0),
    onBubbleUser = Color(0xFF16202A), bubbleAi = Color(0xFF1C252F), text = Color(0xFFE3EAF2),
    muted = Color(0xFF8292A3), hairline = Color(0xFF26313D), accent = Color(0xFF7FB0DE), live = Color(0xFF5BC0AA),
)

val LocalVargfell = staticCompositionLocalOf { Light }

@Composable
fun VargfellTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val g = if (dark) Dark else Light
    val scheme = if (dark) darkColorScheme(background = g.bg, surface = g.surface, primary = g.accent)
    else lightColorScheme(background = g.bg, surface = g.surface, primary = g.accent)
    val type = Typography(
        bodyLarge = TextStyle(fontSize = 16.sp, lineHeight = 23.sp, fontFamily = FontFamily.SansSerif),
        bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 20.sp),
        titleMedium = TextStyle(fontSize = 17.sp, fontWeight = FontWeight.SemiBold),
        labelSmall = TextStyle(fontSize = 12.sp, lineHeight = 16.sp),
    )
    androidx.compose.runtime.CompositionLocalProvider(LocalVargfell provides g) {
        MaterialTheme(colorScheme = scheme, typography = type, content = content)
    }
}
