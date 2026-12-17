package com.gameverse.engine

import android.view.Surface

/**
 * JNI bridge to the native host (app/src/main/cpp/jni_bridge.cpp):
 * Vulkan renderer (vulkan_renderer.cpp), AAudio backend
 * (aaudio_backend.cpp, implementing gv::audio::IAudioBackend), input
 * state (input_state.hpp), .gvpkg structural verifier (gv/gvpkg.hpp).
 *
 * Honest scope: the host renders an MVP scene (rotating 3D triangle +
 * 2D quad) in [com.gameverse.engine.GameActivity] and proves the
 * surface/input/audio plumbing. It does NOT load a published
 * package's scene yet, so no screen may claim gameplay works until
 * package scene loading lands and is device-tested. Status strings
 * from native say exactly what is and is not running.
 *
 * Platform rules that must hold as this grows:
 * - exactly two protected default characters (Boy/Girl), movement/
 *   animation platform-controlled — games supply scenes, never
 *   character code;
 * - gameplay landscape, app shell portrait;
 * - server-authoritative multiplayer, proximity-only voice.
 */
object NativeRuntime {

    /** drawFrame result codes, mirrored from VulkanRenderer (C++). */
    const val DRAW_OK = 0
    const val DRAW_NOT_READY = 1
    const val DRAW_UNAVAILABLE = 2
    const val DRAW_ERROR = 3

    /** Logical gamepad axis indices, mirrored from PadAxis (C++). */
    const val AXIS_LEFT_X = 0
    const val AXIS_LEFT_Y = 1
    const val AXIS_RIGHT_X = 2
    const val AXIS_RIGHT_Y = 3
    const val AXIS_HAT_X = 4
    const val AXIS_HAT_Y = 5
    const val AXIS_TRIGGER_L = 6
    const val AXIS_TRIGGER_R = 7

    /** True only if libgv_runtime.so loaded. False in plain JVM/unit runs. */
    val isLibraryLoaded: Boolean = try {
        System.loadLibrary("gv_runtime")
        true
    } catch (e: UnsatisfiedLinkError) {
        false
    }

    fun version(): String =
        if (isLibraryLoaded) nativeVersion() else "native runtime not bundled"

    /**
     * Validates and records a launch request (character must be
     * boy/girl; a non-empty package path must be readable). Returns
     * true when the caller should open GameActivity. The MVP scene
     * renders until package scene loading is wired — callers must
     * surface that honestly, not claim the game itself started.
     * Empty [packagePath] is the Settings native-host test entry.
     */
    fun launchGame(packagePath: String, entryScene: String, characterType: String): Boolean =
        isLibraryLoaded && nativeLaunchGame(packagePath, entryScene, characterType)

    /**
     * Structural verification of a native .gvpkg v2 container in C++
     * (gv/gvpkg.hpp): magic, bounds, section table, asset index. Hash
     * verification against the server manifest happens in the download
     * client before this is ever called.
     */
    fun verifyNativePackage(packagePath: String): Boolean =
        isLibraryLoaded && nativeVerifyPackage(packagePath)

    /**
     * True when libvulkan is present and reports an instance version.
     * Probed via dlopen so the answer reflects the device; the
     * renderer additionally fails honestly at attach time when no
     * usable device/queue exists. Never assume Vulkan from API level.
     */
    fun vulkanAvailable(): Boolean = isLibraryLoaded && nativeVulkanAvailable()

    // ---- surface / rendering (GameActivity + GameSurfaceView) ----

    /** Attach the renderer to a Surface. True only if Vulkan is ready. */
    fun attachSurface(surface: Surface): Boolean =
        isLibraryLoaded && nativeAttachSurface(surface)

    fun detachSurface() {
        if (isLibraryLoaded) nativeDetachSurface()
    }

    fun surfaceChanged(width: Int, height: Int) {
        if (isLibraryLoaded) nativeSurfaceChanged(width, height)
    }

    /** Render+present one frame. Returns a DRAW_* code. */
    fun renderFrame(dtSeconds: Float): Int =
        if (isLibraryLoaded) nativeRenderFrame(dtSeconds) else DRAW_UNAVAILABLE

    fun rendererStatus(): String =
        if (isLibraryLoaded) nativeRendererStatus() else "native runtime not bundled"

    // ---- input (forwarded by GameSurfaceView / GameActivity) ----

    /** x/y normalised 0..1. Action = MotionEvent masked action. */
    fun onTouch(action: Int, pointerId: Int, x: Float, y: Float, pressure: Float, eventTimeMs: Long) {
        if (isLibraryLoaded) nativeOnTouch(action, pointerId, x, y, pressure, eventTimeMs)
    }

    /** True when the keycode mapped to a logical gamepad button. */
    fun onKey(keyCode: Int, action: Int, repeatCount: Int): Boolean =
        isLibraryLoaded && nativeOnKey(keyCode, action, repeatCount)

    /** axisIndex is one of the AXIS_* constants. */
    fun onAxis(axisIndex: Int, value: Float) {
        if (isLibraryLoaded) nativeOnAxis(axisIndex, value)
    }

    fun inputStatus(): String =
        if (isLibraryLoaded) nativeInputStatus() else "input: native runtime not bundled"

    // ---- audio (AAudio; unavailable before API 26) ----

    fun audioStart(): Boolean = isLibraryLoaded && nativeAudioStart()

    fun audioStop() {
        if (isLibraryLoaded) nativeAudioStop()
    }

    fun audioStatus(): String =
        if (isLibraryLoaded) nativeAudioStatus() else "audio: native runtime not bundled"

    /** Sine test tone mixed over game audio; false if stream closed. */
    fun playTone(frequencyHz: Float, durationMs: Int, gain: Float): Boolean =
        isLibraryLoaded && nativePlayTone(frequencyHz, durationMs, gain)

    // ---- lifecycle ----

    fun onPause() {
        if (isLibraryLoaded) nativeOnPause()
    }

    fun onResume() {
        if (isLibraryLoaded) nativeOnResume()
    }

    /** Full native teardown. GameActivity calls this when finishing. */
    fun onDestroy() {
        if (isLibraryLoaded) nativeOnDestroy()
    }

    @JvmStatic
    private external fun nativeVersion(): String

    @JvmStatic
    private external fun nativeLaunchGame(
        packagePath: String,
        entryScene: String,
        characterType: String,
    ): Boolean

    @JvmStatic
    private external fun nativeVerifyPackage(packagePath: String): Boolean

    @JvmStatic
    private external fun nativeVulkanAvailable(): Boolean

    @JvmStatic
    private external fun nativeAttachSurface(surface: Surface): Boolean

    @JvmStatic
    private external fun nativeDetachSurface()

    @JvmStatic
    private external fun nativeSurfaceChanged(width: Int, height: Int)

    @JvmStatic
    private external fun nativeRenderFrame(dtSeconds: Float): Int

    @JvmStatic
    private external fun nativeRendererStatus(): String

    @JvmStatic
    private external fun nativeOnTouch(
        action: Int,
        pointerId: Int,
        x: Float,
        y: Float,
        pressure: Float,
        eventTimeMs: Long,
    )

    @JvmStatic
    private external fun nativeOnKey(keyCode: Int, action: Int, repeatCount: Int): Boolean

    @JvmStatic
    private external fun nativeOnAxis(axisIndex: Int, value: Float)

    @JvmStatic
    private external fun nativeInputStatus(): String

    @JvmStatic
    private external fun nativeAudioStart(): Boolean

    @JvmStatic
    private external fun nativeAudioStop()

    @JvmStatic
    private external fun nativeAudioStatus(): String

    @JvmStatic
    private external fun nativePlayTone(frequencyHz: Float, durationMs: Int, gain: Float): Boolean

    @JvmStatic
    private external fun nativeOnPause()

    @JvmStatic
    private external fun nativeOnResume()

    @JvmStatic
    private external fun nativeOnDestroy()
}
