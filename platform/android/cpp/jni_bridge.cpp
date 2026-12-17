// JNI bridge between the Kotlin shell and the native host:
// VulkanRenderer (vulkan_renderer.*), AAudioBackend (aaudio_backend.*,
// implementing gv::audio::IAudioBackend), InputState
// (input_state.hpp), plus the .gvpkg structural verifier
// (gv/gvpkg.hpp) and a dlopen Vulkan capability probe.
//
// Honest scope: the host renders an MVP scene (3D triangle + 2D quad)
// and proves surface/input/audio plumbing. It does NOT load a
// published package's scene yet -- nativeLaunchGame validates and
// records the launch request, and status strings say so. Gameplay
// claims wait for package scene loading + device testing.
//
// Threading: lifecycle/render/audio calls are serialised with a mutex
// (they arrive on the UI thread today). Touch/key/axis callbacks only
// touch InputState atomics (+ tone atomics) and never block on it.
#include <jni.h>

#include <android/log.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "aaudio_backend.hpp"
#include "gv/gvpkg.hpp"
#include "input_state.hpp"
#include "vulkan_renderer.hpp"

#define GV_LOGI(...) \
  __android_log_print(ANDROID_LOG_INFO, "gv_host", __VA_ARGS__)
#define GV_LOGE(...) \
  __android_log_print(ANDROID_LOG_ERROR, "gv_host", __VA_ARGS__)

namespace {

struct Host {
  std::mutex mutex;
  gv::host::VulkanRenderer renderer;
  gv::host::AAudioBackend audio;
  gv::host::InputState input;
  std::atomic<bool> paused{false};
  // Last launch request (recorded, not yet scene-loaded).
  std::string package_path;
  std::string entry_scene;
  std::string character;
};

Host& host() {
  static Host instance;
  return instance;
}

std::string toString(JNIEnv* env, jstring value) {
  if (value == nullptr) return {};
  const char* chars = env->GetStringUTFChars(value, nullptr);
  if (chars == nullptr) return {};
  std::string result(chars);
  env->ReleaseStringUTFChars(value, chars);
  return result;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeVersion(JNIEnv* env,
                                                                jclass) {
  return env->NewStringUTF(
      "gv-native-host 0.2.0 (Vulkan MVP scene + AAudio; package scene "
      "loading not wired yet)");
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeLaunchGame(
    JNIEnv* env, jclass, jstring package_path, jstring entry_scene,
    jstring character_type) {
  std::string path = toString(env, package_path);
  std::string scene = toString(env, entry_scene);
  std::string character = toString(env, character_type);
  // Platform rule: exactly two protected default characters.
  if (character != "boy" && character != "girl") {
    GV_LOGE("launch rejected: unknown character '%s'", character.c_str());
    return JNI_FALSE;
  }
  // Empty path = native-host test entry (Settings). A real package
  // path must exist; the download manager already hash-verified it,
  // and nativeVerifyPackage structurally checks .gvpkg containers.
  if (!path.empty() && access(path.c_str(), R_OK) != 0) {
    GV_LOGE("launch rejected: package not readable: %s", path.c_str());
    return JNI_FALSE;
  }
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.package_path = path;
  h.entry_scene = scene;
  h.character = character;
  GV_LOGI("launch registered: package=%s scene=%s character=%s",
          path.empty() ? "(host test)" : path.c_str(), scene.c_str(),
          character.c_str());
  // True means "request accepted; open GameActivity". The MVP scene
  // renders until package scene loading lands -- see header comment.
  return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeVerifyPackage(
    JNIEnv* env, jclass, jstring package_path) {
  std::string path = toString(env, package_path);
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    GV_LOGE("verifyPackage: cannot open %s", path.c_str());
    return JNI_FALSE;
  }
  std::streamoff size = in.tellg();
  if (size <= 0 ||
      std::size_t(size) > gv::gvpkg::kMaxContainerBytes) {
    GV_LOGE("verifyPackage: size %lld out of bounds", (long long)size);
    return JNI_FALSE;
  }
  std::vector<std::uint8_t> bytes;
  bytes.resize(std::size_t(size));
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
    GV_LOGE("verifyPackage: short read on %s", path.c_str());
    return JNI_FALSE;
  }
  gv::gvpkg::Package package = gv::gvpkg::parse(bytes);
  if (!package.ok)
    GV_LOGE("verifyPackage: %s", package.error.c_str());
  return package.ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeVulkanAvailable(
    JNIEnv*, jclass) {
#if defined(GV_HAS_VULKAN) && GV_HAS_VULKAN
  // Probe via dlopen so the answer reflects the device, not the build:
  // libvulkan present + vkEnumerateInstanceVersion callable. The
  // renderer itself links the NDK libvulkan stub (loader present on
  // API 24+; instance creation fails honestly without a driver).
  void* library = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) return JNI_FALSE;
  using EnumerateInstanceVersion = int (*)(std::uint32_t*);
  auto enumerate = reinterpret_cast<EnumerateInstanceVersion>(
      dlsym(library, "vkEnumerateInstanceVersion"));
  std::uint32_t version = 0;
  // vkEnumerateInstanceVersion is Vulkan 1.1; a 1.0-only loader can
  // still run this renderer, so fall back to vkCreateInstance
  // presence instead of reporting unavailable.
  bool ok = enumerate != nullptr
                ? enumerate(&version) == 0 /*VK_SUCCESS*/
                : dlsym(library, "vkCreateInstance") != nullptr;
  dlclose(library);
  return ok ? JNI_TRUE : JNI_FALSE;
#else
  return JNI_FALSE;
#endif
}

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeOnPause(JNIEnv*,
                                                                jclass) {
  host().paused.store(true, std::memory_order_relaxed);
}

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeOnResume(JNIEnv*,
                                                                 jclass) {
  host().paused.store(false, std::memory_order_relaxed);
}

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeOnDestroy(JNIEnv*,
                                                                  jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.audio.close();
  h.renderer.shutdown();
  h.input.reset();
  h.package_path.clear();
  h.entry_scene.clear();
  h.character.clear();
  GV_LOGI("native host destroyed");
}

// ---- surface / rendering ---------------------------------------------

JNIEXPORT jboolean JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeAttachSurface(
    JNIEnv* env, jclass, jobject surface) {
  if (surface == nullptr) return JNI_FALSE;
  ANativeWindow* window = ANativeWindow_fromSurface(env, surface);
  if (window == nullptr) {
    GV_LOGE("ANativeWindow_fromSurface returned null");
    return JNI_FALSE;
  }
  Host& h = host();
  bool ready;
  {
    std::lock_guard<std::mutex> lock(h.mutex);
    ready = h.renderer.attach(window);  // renderer takes its own ref
  }
  ANativeWindow_release(window);
  return ready ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeDetachSurface(
    JNIEnv*, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.renderer.detach();
}

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeSurfaceChanged(
    JNIEnv*, jclass, jint width, jint height) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.renderer.resize(width, height);
}

JNIEXPORT jint JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeRenderFrame(
    JNIEnv*, jclass, jfloat dt_seconds) {
  Host& h = host();
  if (h.paused.load(std::memory_order_relaxed))
    return gv::host::VulkanRenderer::kDrawNotReady;
  std::lock_guard<std::mutex> lock(h.mutex);
  return h.renderer.drawFrame(dt_seconds, h.input);
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeRendererStatus(
    JNIEnv* env, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  std::string status = h.renderer.status();
  if (!h.package_path.empty())
    status += " | package scene not loaded yet (MVP scene)";
  return env->NewStringUTF(status.c_str());
}

// ---- input -------------------------------------------------------------

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeOnTouch(
    JNIEnv*, jclass, jint action, jint pointer_id, jfloat x, jfloat y,
    jfloat pressure, jlong /*event_time_ms*/) {
  host().input.onTouch(action, pointer_id, x, y, pressure);
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeOnKey(
    JNIEnv*, jclass, jint key_code, jint action, jint /*repeat_count*/) {
  Host& h = host();
  std::uint32_t changed = h.input.onKey(key_code, action);
  if (changed == 0) return JNI_FALSE;
  // Audible proof the gamepad path reaches native code.
  if (changed == std::uint32_t(gv::host::PadButton::A) &&
      action == gv::host::kKeyDown)
    h.audio.playTone(660.f, 150, 0.25f);
  return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeOnAxis(
    JNIEnv*, jclass, jint axis_index, jfloat value) {
  host().input.onAxis(axis_index, value);
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeInputStatus(
    JNIEnv* env, jclass) {
  const gv::host::InputState& input = host().input;
  char buffer[192];
  std::snprintf(buffer, sizeof(buffer),
                "input: touches %d at %.2f,%.2f (events %llu), "
                "buttons 0x%04x (key events %llu)",
                input.touchCount(), double(input.touchX()),
                double(input.touchY()),
                (unsigned long long)input.touchEvents(), input.buttons(),
                (unsigned long long)input.keyEvents());
  return env->NewStringUTF(buffer);
}

// ---- audio -------------------------------------------------------------

JNIEXPORT jboolean JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeAudioStart(JNIEnv*,
                                                                   jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  gv::audio::SampleFormat format{};
  format.sample_rate = 48000;
  format.channels = 2;
  format.bits_per_sample = 32;
  format.is_float = true;
  return h.audio.open(format) == gv::audio::Status::Ok ? JNI_TRUE
                                                       : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeAudioStop(JNIEnv*,
                                                                  jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.audio.close();
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_engine_NativeRuntime_nativeAudioStatus(
    JNIEnv* env, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  return env->NewStringUTF(h.audio.status().c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_engine_NativeRuntime_nativePlayTone(
    JNIEnv*, jclass, jfloat frequency_hz, jint duration_ms, jfloat gain) {
  return host().audio.playTone(frequency_hz, duration_ms, gain) ? JNI_TRUE
                                                                : JNI_FALSE;
}

}  // extern "C"
