package com.gameverse.engine

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import com.gameverse.engine.NativeRuntime

/**
 * Full-screen gameplay surface. Owns the SurfaceHolder callbacks that
 * attach/detach the native Vulkan renderer and forwards multi-touch
 * input to JNI (normalised coordinates; interpretation lives in
 * native input_state.hpp).
 *
 * Honest fallback: when Vulkan is unavailable/errored, [drawFallback]
 * paints a CPU frame on the same surface saying why, instead of a
 * black screen that looks like a hang. It never imitates gameplay.
 */
class GameSurfaceView(context: Context) : SurfaceView(context), SurfaceHolder.Callback {

    /** Notified (UI thread) when the surface appears/disappears. */
    var onSurfaceReady: (() -> Unit)? = null
    var onSurfaceGone: (() -> Unit)? = null

    @Volatile
    var surfaceAlive: Boolean = false
        private set

    private val fallbackPaint = Paint(Paint.ANTI_ALIAS_FLAG)

    init {
        holder.addCallback(this)
        isFocusable = true
        isFocusableInTouchMode = true
        keepScreenOn = true
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        surfaceAlive = true
        // Attach may fail (no Vulkan device): GameActivity's frame loop
        // then draws the CPU fallback with rendererStatus() as reason.
        NativeRuntime.attachSurface(holder.surface)
        onSurfaceReady?.invoke()
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        NativeRuntime.surfaceChanged(width, height)
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceAlive = false
        NativeRuntime.detachSurface()
        onSurfaceGone?.invoke()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val width = width.coerceAtLeast(1).toFloat()
        val height = height.coerceAtLeast(1).toFloat()
        val action = event.actionMasked
        when (action) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN,
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP,
            MotionEvent.ACTION_CANCEL -> {
                val index = event.actionIndex
                forwardTouch(event, index, action, width, height)
            }
            MotionEvent.ACTION_MOVE -> {
                for (index in 0 until event.pointerCount) {
                    forwardTouch(event, index, action, width, height)
                }
            }
            else -> return super.onTouchEvent(event)
        }
        return true
    }

    private fun forwardTouch(
        event: MotionEvent,
        index: Int,
        action: Int,
        width: Float,
        height: Float,
    ) {
        NativeRuntime.onTouch(
            action = action,
            pointerId = event.getPointerId(index),
            x = event.getX(index) / width,
            y = event.getY(index) / height,
            pressure = event.getPressure(index),
            eventTimeMs = event.eventTime,
        )
    }

    /**
     * CPU fallback frame: GameVerse background, title, and the native
     * status reason. Called from the frame loop (throttled there)
     * only while the renderer reports unavailable/error.
     */
    fun drawFallback(title: String, reason: String) {
        if (!surfaceAlive) return
        var canvas: Canvas? = null
        try {
            canvas = holder.lockCanvas() ?: return
            canvas.drawColor(Color.rgb(0x0B, 0x10, 0x20))
            val w = canvas.width.toFloat()
            val h = canvas.height.toFloat()
            fallbackPaint.color = Color.rgb(0x7C, 0x5C, 0xFF)
            canvas.drawRect(w * 0.08f, h * 0.30f, w * 0.92f, h * 0.315f, fallbackPaint)
            fallbackPaint.color = Color.rgb(0xF2, 0xF4, 0xFF)
            fallbackPaint.textAlign = Paint.Align.CENTER
            fallbackPaint.textSize = h * 0.055f
            canvas.drawText(title, w / 2f, h * 0.42f, fallbackPaint)
            fallbackPaint.color = Color.rgb(0xB9, 0xC2, 0xE0)
            fallbackPaint.textSize = h * 0.038f
            canvas.drawText("Native renderer unavailable on this device", w / 2f, h * 0.52f, fallbackPaint)
            // Reason may be long; shrink to fit one line.
            var size = h * 0.034f
            fallbackPaint.textSize = size
            while (fallbackPaint.measureText(reason) > w * 0.9f && size > 10f) {
                size -= 2f
                fallbackPaint.textSize = size
            }
            canvas.drawText(reason, w / 2f, h * 0.60f, fallbackPaint)
            fallbackPaint.textSize = h * 0.034f
            canvas.drawText("Tap ✕ (top right) to go back", w / 2f, h * 0.70f, fallbackPaint)
        } catch (e: Exception) {
            // Surface went away mid-draw; next frame retries or the
            // surfaceDestroyed callback stops the loop.
        } finally {
            if (canvas != null) {
                try {
                    holder.unlockCanvasAndPost(canvas)
                } catch (e: Exception) {
                    // Already released with the surface.
                }
            }
        }
    }
}
