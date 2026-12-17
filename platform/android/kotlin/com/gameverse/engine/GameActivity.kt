package com.gameverse.engine

import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.view.Choreographer
import android.view.Gravity
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import com.gameverse.engine.NativeRuntime

/**
 * Landscape gameplay host activity.
 *
 * Lifecycle contract with the native side:
 * - surfaceCreated/Destroyed (GameSurfaceView) attach/detach Vulkan;
 * - onResume starts the Choreographer frame loop + AAudio stream,
 *   onPause stops both (audio device released for other apps);
 * - onDestroy with isFinishing tears the whole native host down, so
 *   reopening proves re-initialisation works.
 *
 * The overlay is deliberately minimal and honest: title + native
 * renderer/audio/input status (top-left), close (top-right), test
 * tone (bottom-left). It shows the MVP-scene limitation in plain
 * text until package scene loading lands; it is not the final
 * gameplay HUD (chat/settings/controls come with real gameplay).
 */
class GameActivity : ComponentActivity(), Choreographer.FrameCallback {

    private lateinit var surfaceView: GameSurfaceView
    private lateinit var statusView: TextView
    private var title: String = "GameVerse"
    private var running = false
    private var contentViewSet = false
    private var lastFrameNanos = 0L
    private var lastStatusMs = 0L
    private var lastFallbackMs = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        title = intent.getStringExtra(EXTRA_TITLE)?.ifEmpty { null } ?: "GameVerse"
        // Re-register the launch request from extras so a system
        // recreation (process death) restores native state; the
        // normal path already registered it in AppState.playGame.
        NativeRuntime.launchGame(
            intent.getStringExtra(EXTRA_PACKAGE_PATH) ?: "",
            intent.getStringExtra(EXTRA_ENTRY_SCENE) ?: "",
            intent.getStringExtra(EXTRA_CHARACTER) ?: "boy",
        )
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        surfaceView = GameSurfaceView(this)
        statusView = TextView(this).apply {
            setTextColor(Color.rgb(0xF2, 0xF4, 0xFF))
            textSize = 13f
            typeface = Typeface.MONOSPACE
            background = pillBackground()
            setPadding(dp(12), dp(8), dp(12), dp(8))
            text = "Starting native host…"
        }
        val closeButton = overlayButton("✕") { finish() }
        val toneButton = overlayButton("Test sound") {
            if (!NativeRuntime.playTone(880f, 350, 0.3f)) {
                // Stream may have died (disconnect): one reopen attempt.
                NativeRuntime.audioStart()
                NativeRuntime.playTone(880f, 350, 0.3f)
            }
        }

        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.rgb(0x0B, 0x10, 0x20))
            addView(
                surfaceView,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT,
                ),
            )
            addView(
                statusView,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                    Gravity.TOP or Gravity.START,
                ).apply { setMargins(dp(12), dp(12), dp(12), dp(12)) },
            )
            addView(
                closeButton,
                FrameLayout.LayoutParams(dp(48), dp(48), Gravity.TOP or Gravity.END)
                    .apply { setMargins(dp(12), dp(12), dp(12), dp(12)) },
            )
            addView(
                toneButton,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                    dp(44),
                    Gravity.BOTTOM or Gravity.START,
                ).apply { setMargins(dp(12), dp(12), dp(12), dp(12)) },
            )
        }
        setContentView(root)
        contentViewSet = true
        hideSystemBars()
        surfaceView.requestFocus()

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() = finish()
        })
    }

    override fun onResume() {
        super.onResume()
        hideSystemBars()
        NativeRuntime.onResume()
        NativeRuntime.audioStart() // status overlay reports failure honestly
        running = true
        lastFrameNanos = 0L
        Choreographer.getInstance().postFrameCallback(this)
    }

    override fun onPause() {
        running = false
        Choreographer.getInstance().removeFrameCallback(this)
        NativeRuntime.audioStop()
        NativeRuntime.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        if (isFinishing) NativeRuntime.onDestroy()
        super.onDestroy()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) hideSystemBars()
    }

    override fun doFrame(frameTimeNanos: Long) {
        if (!running) return
        val dt = if (lastFrameNanos == 0L) {
            0f
        } else {
            (frameTimeNanos - lastFrameNanos) / 1_000_000_000f
        }
        lastFrameNanos = frameTimeNanos

        if (surfaceView.surfaceAlive) {
            when (NativeRuntime.renderFrame(dt)) {
                NativeRuntime.DRAW_UNAVAILABLE, NativeRuntime.DRAW_ERROR -> {
                    val now = System.currentTimeMillis()
                    if (now - lastFallbackMs > 500) {
                        lastFallbackMs = now
                        surfaceView.drawFallback(title, NativeRuntime.rendererStatus())
                    }
                }
                else -> Unit // presented, or not ready yet (surface settling)
            }
        }

        val nowMs = System.currentTimeMillis()
        if (nowMs - lastStatusMs > 400) {
            lastStatusMs = nowMs
            statusView.text = buildString {
                append(title)
                append('\n')
                append(NativeRuntime.rendererStatus())
                append('\n')
                append(NativeRuntime.audioStatus())
                append('\n')
                append(NativeRuntime.inputStatus())
                append("\nDrag to orbit • stick/D-pad moves quad • A = tone")
            }
        }
        Choreographer.getInstance().postFrameCallback(this)
    }

    // ---- gamepad / keyboard input -> JNI ----

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        val fromGamepad = event.source and InputDevice.SOURCE_GAMEPAD ==
            InputDevice.SOURCE_GAMEPAD ||
            event.source and InputDevice.SOURCE_DPAD == InputDevice.SOURCE_DPAD ||
            event.source and InputDevice.SOURCE_JOYSTICK ==
            InputDevice.SOURCE_JOYSTICK
        if (fromGamepad || isDpadKey(event.keyCode)) {
            val consumed = NativeRuntime.onKey(
                event.keyCode,
                event.action,
                event.repeatCount,
            )
            if (consumed) return true
        }
        return super.dispatchKeyEvent(event)
    }

    override fun onGenericMotionEvent(event: MotionEvent): Boolean {
        if (event.source and InputDevice.SOURCE_JOYSTICK ==
            InputDevice.SOURCE_JOYSTICK &&
            event.action == MotionEvent.ACTION_MOVE
        ) {
            NativeRuntime.onAxis(NativeRuntime.AXIS_LEFT_X, event.getAxisValue(MotionEvent.AXIS_X))
            NativeRuntime.onAxis(NativeRuntime.AXIS_LEFT_Y, event.getAxisValue(MotionEvent.AXIS_Y))
            NativeRuntime.onAxis(NativeRuntime.AXIS_RIGHT_X, event.getAxisValue(MotionEvent.AXIS_Z))
            NativeRuntime.onAxis(NativeRuntime.AXIS_RIGHT_Y, event.getAxisValue(MotionEvent.AXIS_RZ))
            NativeRuntime.onAxis(NativeRuntime.AXIS_HAT_X, event.getAxisValue(MotionEvent.AXIS_HAT_X))
            NativeRuntime.onAxis(NativeRuntime.AXIS_HAT_Y, event.getAxisValue(MotionEvent.AXIS_HAT_Y))
            NativeRuntime.onAxis(
                NativeRuntime.AXIS_TRIGGER_L,
                event.getAxisValue(MotionEvent.AXIS_LTRIGGER),
            )
            NativeRuntime.onAxis(
                NativeRuntime.AXIS_TRIGGER_R,
                event.getAxisValue(MotionEvent.AXIS_RTRIGGER),
            )
            return true
        }
        return super.onGenericMotionEvent(event)
    }

    private fun isDpadKey(keyCode: Int): Boolean = keyCode in intArrayOf(
        KeyEvent.KEYCODE_DPAD_UP,
        KeyEvent.KEYCODE_DPAD_DOWN,
        KeyEvent.KEYCODE_DPAD_LEFT,
        KeyEvent.KEYCODE_DPAD_RIGHT,
        KeyEvent.KEYCODE_DPAD_CENTER,
        KeyEvent.KEYCODE_BUTTON_A,
        KeyEvent.KEYCODE_BUTTON_B,
        KeyEvent.KEYCODE_BUTTON_X,
        KeyEvent.KEYCODE_BUTTON_Y,
    )

    // ---- helpers ----

    private fun overlayButton(label: String, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            setTextColor(Color.rgb(0xF2, 0xF4, 0xFF))
            textSize = 15f
            background = pillBackground()
            stateListAnimator = null
            setOnClickListener { onClick() }
        }

    private fun pillBackground(): GradientDrawable = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = dp(14).toFloat()
        setColor(Color.argb(0xB8, 0x16, 0x1D, 0x33))
        setStroke(dp(1), Color.rgb(0x7C, 0x5C, 0xFF))
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    private fun hideSystemBars() {
        // Never touch the window insets controller before
        // setContentView: on some OEM builds (Samsung M12) its getter
        // dereferences a null internal DecorView and throws NPE
        // inside the getter, so Kotlin's ?. cannot guard it. Only run
        // after the content view exists, post to the decor view so it
        // is attached, and fall back to legacy immersive flags on any
        // failure. Immersive mode is cosmetic; never crash gameplay.
        if (!contentViewSet) return
        val decor = try {
            window.decorView
        } catch (_: Exception) {
            return
        } ?: return
        decor.post {
            if (isFinishing || isDestroyed) return@post
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    val controller = decor.windowInsetsController
                    if (controller != null) {
                        controller.hide(
                            WindowInsets.Type.statusBars() or
                                WindowInsets.Type.navigationBars(),
                        )
                        controller.systemBarsBehavior =
                            WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
                    } else {
                        applyLegacyImmersiveFlags(decor)
                    }
                } else {
                    applyLegacyImmersiveFlags(decor)
                }
            } catch (_: Exception) {
                applyLegacyImmersiveFlags(decor)
            }
        }
    }

    private fun applyLegacyImmersiveFlags(decor: View) {
        try {
            @Suppress("DEPRECATION")
            decor.systemUiVisibility =
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY or
                    View.SYSTEM_UI_FLAG_FULLSCREEN or
                    View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or
                    View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
                    View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION or
                    View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
        } catch (_: Exception) {
            // Cosmetic only; ignore.
        }
    }

    companion object {
        private const val EXTRA_PACKAGE_PATH = "packagePath"
        private const val EXTRA_ENTRY_SCENE = "entryScene"
        private const val EXTRA_CHARACTER = "character"
        private const val EXTRA_TITLE = "title"

        fun intent(
            context: Context,
            packagePath: String,
            entryScene: String,
            character: String,
            title: String,
        ): Intent = Intent(context, GameActivity::class.java).apply {
            putExtra(EXTRA_PACKAGE_PATH, packagePath)
            putExtra(EXTRA_ENTRY_SCENE, entryScene)
            putExtra(EXTRA_CHARACTER, character)
            putExtra(EXTRA_TITLE, title)
        }
    }
}
