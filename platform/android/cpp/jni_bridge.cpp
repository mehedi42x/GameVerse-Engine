// JNI bridge between the Kotlin shell and the native host:
// VulkanRenderer (vulkan_renderer.*), AAudioBackend (aaudio_backend.*,
// implementing gv::audio::IAudioBackend), InputState
// (input_state.hpp), plus the .gvpkg structural verifier
// (gv/gvpkg.hpp) and a dlopen Vulkan capability probe.
//
// Scope: nativeLaunchGame loads the downloaded package (v1 scene
// JSON or .gvpkg v2) into gv::session::GameSession + the generic
// runtime kernel (declared variables/formulas/zones/events/input
// actions/quests/save) and the frame loop ticks both from the
// engine HUD controls, rebuilds the area-streamed textured scene
// mesh as the player moves, samples the protected Boy/Girl pose,
// and presents through the Vulkan textured-scene + GPU/CPU-skinned
// character path. Without a package (host test entry) the MVP
// scene presents instead. Device verification is still required
// before any gameplay claim; status strings report exactly which
// path presented. Voice media transport (WebRTC) is not bundled
// yet; the voice session fails closed.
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
#include <cmath>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "aaudio_backend.hpp"
#include "gv/gvchar.hpp"
#include "gv/gvpkg.hpp"
#include "gv/runtime/kernel.hpp"
#include "gv/runtime/save.hpp"
#include "gv/scene_render.hpp"
#include "gv/session.hpp"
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
  // Loaded game session (package scene + protected character).
  std::string package_path;
  std::string entry_scene;
  std::string character;
  gv::session::GameSession session;
  gv::session::VoiceSession voice;  // no media transport bundled yet
  gv::session::ControlState controls;
  gv::session::GvChar character_asset;
  std::string character_asset_status = "character asset not loaded";
  // Runtime kernel + render state.
  gv::runtime::Kernel kernel;
  std::string kernel_status = "kernel: no package";
  std::string save_status = "save: none";
  std::string last_message;
  gv::render::CharacterMesh character_mesh;
  gv::render::TextureImage character_atlas;
  bool atlas_is_real = false;
  gv::Vec3 mesh_center{1e9f, 0, 1e9f};
  double mesh_age = 1e9;
  std::vector<gv::render::SceneVertex> cpu_char_vertices;
};

// Rebuild the area-streamed textured scene mesh and hand it to the
// renderer. Textures are procedural per declared name (cached by
// key inside the renderer across rebuilds).
void rebuildSceneMesh(Host& h) {
  gv::session::DrawList dl = h.session.drawList();
  gv::render::SceneMesh mesh =
      gv::render::buildSceneMesh(gv::render::renderBoxes(dl));
  std::vector<gv::render::TextureImage> textures;
  for (const auto& batch : mesh.batches)
    textures.push_back(gv::render::proceduralTexture(batch.textureKey));
  h.renderer.setSceneMesh(std::move(mesh), std::move(textures));
  h.mesh_center = h.session.playerPos();
  h.mesh_age = 0;
}

void refreshCharacterRender(Host& h) {
  if (!h.character_mesh.ok) return;
  gv::render::TextureImage atlas =
      h.atlas_is_real ? h.character_atlas
                      : gv::render::fallbackCharacterAtlas();
  h.renderer.setCharacter(h.character_mesh, std::move(atlas),
                          h.atlas_is_real);
}

std::string savePath(const Host& h) { return h.package_path + ".gvsave"; }

void writeSave(Host& h) {
  if (!h.kernel.present() || h.package_path.empty()) return;
  gv::runtime::SaveResult saved = gv::runtime::serializeSave(h.kernel);
  if (!saved.ok) {
    h.save_status = "save failed: " + saved.error;
    return;
  }
  std::ofstream out(savePath(h), std::ios::binary | std::ios::trunc);
  if (!out) {
    h.save_status = "save failed: cannot write " + savePath(h);
    return;
  }
  out.write(reinterpret_cast<const char*>(saved.bytes.data()),
            std::streamsize(saved.bytes.size()));
  h.save_status = out ? "save written (" +
                            std::to_string(saved.bytes.size()) + " B, local)"
                      : "save failed: short write";
}

void readSave(Host& h) {
  std::ifstream in(savePath(h), std::ios::binary);
  if (!in) {
    h.save_status = "save: none found (fresh start)";
    return;
  }
  std::vector<std::uint8_t> bytes(
      (std::istreambuf_iterator<char>(in)),
      std::istreambuf_iterator<char>());
  gv::runtime::SaveResult restored =
      gv::runtime::restoreSave(h.kernel, bytes);
  h.save_status = restored.ok
                      ? "save restored (" +
                            std::to_string(restored.restoredFields) +
                            " fields, local)"
                      : "save rejected: " + restored.error;
}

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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVersion(JNIEnv* env,
                                                                jclass) {
  return env->NewStringUTF(
      "gv-native-host 0.4.0 (session + runtime kernel + textured "
      "Vulkan scene + GPU/CPU-skinned character; device test pending)");
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeLaunchGame(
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
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.package_path = path;
  h.entry_scene = scene;
  h.character = character;
  if (path.empty()) {
    // Settings native-host test entry: no package, no session.
    h.session.stop();
    GV_LOGI("launch registered: host test character=%s", character.c_str());
    return JNI_TRUE;
  }
  // Real package: the download manager already hash-verified it
  // against the server contentHash. Load it into the session now --
  // an unloadable package rejects the launch instead of opening a
  // host that pretends the game started.
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    GV_LOGE("launch rejected: package not readable: %s", path.c_str());
    return JNI_FALSE;
  }
  std::streamoff size = in.tellg();
  if (size <= 0 || std::size_t(size) > gv::gvpkg::kMaxContainerBytes) {
    GV_LOGE("launch rejected: package size %lld out of bounds",
            (long long)size);
    return JNI_FALSE;
  }
  std::vector<std::uint8_t> bytes;
  bytes.resize(std::size_t(size));
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
    GV_LOGE("launch rejected: short read on %s", path.c_str());
    return JNI_FALSE;
  }
  gv::session::CharacterKind kind;
  gv::session::parseCharacterKind(character, kind);  // validated above
  gv::session::PackageScene package =
      gv::session::loadPackageScene(bytes, scene);
  if (!package.ok) {
    GV_LOGE("launch rejected: %s", package.error.c_str());
    h.session.stop();
    return JNI_FALSE;
  }
  std::string scene_json = package.sceneJson;
  if (!h.session.start(std::move(package), kind)) {
    GV_LOGE("launch rejected: session start failed");
    return JNI_FALSE;
  }
  std::string kernel_error;
  if (h.kernel.loadFromSceneJson(scene_json, kernel_error)) {
    h.kernel_status = h.kernel.present()
                          ? "kernel: declared runtime loaded"
                          : "kernel: no runtime declaration";
    if (h.kernel.present() && h.kernel.saveEnabled()) readSave(h);
  } else {
    h.kernel_status = "kernel failed: " + kernel_error;
  }
  rebuildSceneMesh(h);
  refreshCharacterRender(h);
  GV_LOGI("launch loaded: %s | %s", h.session.statusLine().c_str(),
          h.kernel_status.c_str());
  return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVerifyPackage(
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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVulkanAvailable(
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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeOnPause(JNIEnv*,
                                                                jclass) {
  host().paused.store(true, std::memory_order_relaxed);
}

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeOnResume(JNIEnv*,
                                                                 jclass) {
  host().paused.store(false, std::memory_order_relaxed);
}

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeOnDestroy(JNIEnv*,
                                                                  jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.voice.leave();
  if (h.session.started() && h.kernel.saveEnabled()) writeSave(h);
  h.session.stop();
  h.renderer.clearSceneMesh();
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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeAttachSurface(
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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeDetachSurface(
    JNIEnv*, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.renderer.detach();
}

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeSurfaceChanged(
    JNIEnv*, jclass, jint width, jint height) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.renderer.resize(width, height);
}

JNIEXPORT jint JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeRenderFrame(
    JNIEnv*, jclass, jfloat dt_seconds) {
  Host& h = host();
  if (h.paused.load(std::memory_order_relaxed))
    return gv::host::VulkanRenderer::kDrawNotReady;
  std::lock_guard<std::mutex> lock(h.mutex);
  if (!h.session.started()) {
    return h.renderer.drawFrame(dt_seconds, h.input);
  }
  gv::session::ControlState c = h.controls;
  std::uint32_t buttons = h.input.buttons();
  if (buttons & std::uint32_t(gv::host::PadButton::A)) c.jump = true;
  if (buttons & std::uint32_t(gv::host::PadButton::X)) c.context = true;
  h.session.tick(c, dt_seconds);
  h.controls.cameraDX = 0;
  h.controls.cameraDY = 0;

  // Runtime kernel: declared logic over session state.
  gv::Vec3 player = h.session.playerPos();
  h.kernel.tick(dt_seconds,
                gv::runtime::Vec3{player.x, player.y, player.z},
                h.session.firedActions());
  for (const gv::runtime::KernelEffect& e : h.kernel.drainEffects()) {
    switch (e.kind) {
      case gv::runtime::KernelEffect::Kind::Message:
        h.last_message = e.text;
        break;
      case gv::runtime::KernelEffect::Kind::Teleport:
        if (e.hasPosition)
          h.session.teleport({e.position.x, e.position.y, e.position.z});
        break;
      case gv::runtime::KernelEffect::Kind::SaveRequested:
        writeSave(h);
        break;
      case gv::runtime::KernelEffect::Kind::Win:
      case gv::runtime::KernelEffect::Kind::Lose:
        h.last_message = e.text;
        if (h.kernel.saveEnabled()) writeSave(h);
        break;
      default:
        // Sound/VFX/dialogue/spawn/animation/damage-entity effects
        // have no native presentation layer yet; they are counted
        // in kernel status rather than faked.
        break;
    }
  }

  // Area-streamed mesh rebuild: on movement or age, not per frame.
  h.mesh_age += dt_seconds;
  gv::Vec3 pos = h.session.playerPos();
  float moved = std::hypot(pos.x - h.mesh_center.x,
                           pos.z - h.mesh_center.z);
  if (moved > 16.f || h.mesh_age > 2.0) rebuildSceneMesh(h);

  gv::host::VulkanRenderer::SceneFrame frame;
  float aspect = h.renderer.aspectRatio();
  frame.viewProj = gv::render::cameraViewProj(
      h.session.camera(), aspect, h.session.quality().loadRadius());
  gv::Vec3 cam = h.session.camera().position();
  frame.camPos[0] = cam.x;
  frame.camPos[1] = cam.y;
  frame.camPos[2] = cam.z;
  const gv::Color& sky = h.session.package().scene.sky;
  frame.skyColor[0] = sky.r / 255.f;
  frame.skyColor[1] = sky.g / 255.f;
  frame.skyColor[2] = sky.b / 255.f;
  frame.skyColor[3] = 1.f;
  frame.fogDistance = h.session.package().scene.fog;

  // Protected character pose -> GPU bones or CPU-skinned vertices.
  std::array<float, gv::render::kMaxGpuJoints * 16> packed{};
  if (h.character_asset.ok && h.character_mesh.ok) {
    std::vector<std::array<float, 16>> bones;
    if (h.character_asset.samplePose(h.session.pose(),
                                     float(h.session.elapsed()),
                                     h.session.prevPose(),
                                     h.session.poseBlend(), bones)) {
      frame.hasCharacter = true;
      frame.charYaw = h.session.facingYaw();
      gv::render::Mat4 model =
          gv::render::characterModel(pos, frame.charYaw);
      frame.charMvp = gv::render::multiply(frame.viewProj, model);
      float dist = std::hypot(pos.x - cam.x, pos.z - cam.z);
      frame.charFog = frame.fogDistance > 0
                          ? std::min(1.f, dist * dist /
                                              (frame.fogDistance *
                                               frame.fogDistance))
                          : 0.f;
      bool gpu = gv::render::chooseSkinningPath(
                     h.renderer.state() ==
                         gv::host::VulkanRenderer::State::Ready,
                     h.character_mesh.joints) ==
                 gv::render::SkinningPath::Gpu;
      if (gpu && gv::render::packBones(bones, packed)) {
        frame.gpuSkinning = true;
        frame.bones = &packed;
      } else if (gv::render::cpuSkin(h.character_mesh, bones, model,
                                     h.cpu_char_vertices)) {
        frame.gpuSkinning = false;
        frame.cpuCharVertices = &h.cpu_char_vertices;
        frame.cpuCharIndices = &h.character_mesh.indices;
      } else {
        frame.hasCharacter = false;
      }
    }
  }
  int result = h.renderer.drawSceneFrame(frame);
  if (result == gv::host::VulkanRenderer::kDrawNotReady)
    result = h.renderer.drawFrame(dt_seconds, h.input);
  return result;
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeRendererStatus(
    JNIEnv* env, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  std::string status = h.renderer.status();
  if (h.session.started() && !h.renderer.hasSceneMesh())
    status += " | scene loaded, mesh not built yet";
  return env->NewStringUTF(status.c_str());
}

// ---- input -------------------------------------------------------------

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeOnTouch(
    JNIEnv*, jclass, jint action, jint pointer_id, jfloat x, jfloat y,
    jfloat pressure, jlong /*event_time_ms*/) {
  host().input.onTouch(action, pointer_id, x, y, pressure);
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeOnKey(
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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeOnAxis(
    JNIEnv*, jclass, jint axis_index, jfloat value) {
  host().input.onAxis(axis_index, value);
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeInputStatus(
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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeAudioStart(JNIEnv*,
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
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeAudioStop(JNIEnv*,
                                                                  jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.audio.close();
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeAudioStatus(
    JNIEnv* env, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  return env->NewStringUTF(h.audio.status().c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativePlayTone(
    JNIEnv*, jclass, jfloat frequency_hz, jint duration_ms, jfloat gain) {
  return host().audio.playTone(frequency_hz, duration_ms, gain) ? JNI_TRUE
                                                                : JNI_FALSE;
}


// ---- game session / HUD / voice ---------------------------------------
// Control button bits, mirrored in NativeRuntime.kt.
inline constexpr int kBtnJump = 1, kBtnRun = 2, kBtnSit = 4, kBtnLie = 8,
                     kBtnContext = 16;

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeSetControls(
    JNIEnv*, jclass, jfloat joystick_x, jfloat joystick_y,
    jfloat camera_dx, jfloat camera_dy, jint buttons) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.controls.joystickX = joystick_x;
  h.controls.joystickY = joystick_y;
  h.controls.cameraDX += camera_dx;  // accumulated until next tick
  h.controls.cameraDY += camera_dy;
  h.controls.jump = (buttons & kBtnJump) != 0;
  h.controls.run = (buttons & kBtnRun) != 0;
  h.controls.sit = (buttons & kBtnSit) != 0;
  h.controls.lie = (buttons & kBtnLie) != 0;
  h.controls.context = (buttons & kBtnContext) != 0;
}

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeSetSettings(
    JNIEnv*, jclass, jint quality_tier, jfloat camera_percent,
    jfloat sensitivity, jboolean follow, jboolean voice_enabled) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  gv::session::QualitySettings q;
  q.tier = quality_tier <= 0   ? gv::session::QualitySettings::Tier::Low
           : quality_tier == 1 ? gv::session::QualitySettings::Tier::Medium
           : quality_tier == 2 ? gv::session::QualitySettings::Tier::High
                               : gv::session::QualitySettings::Tier::Ultra;
  h.session.setQuality(q);
  h.session.setCameraZoomPercent(camera_percent);
  h.session.setCameraSensitivity(sensitivity);
  h.session.setCameraFollow(follow == JNI_TRUE);
  h.voice.setEnabled(voice_enabled == JNI_TRUE);
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeSessionStatus(
    JNIEnv* env, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  std::string status = h.session.statusLine();
  if (h.session.started()) {
    gv::session::DrawList dl = h.session.drawList();
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  " | draw-list %zu/%zu boxes (area-streamed) | %s",
                  dl.boxes.size(), dl.totalBoxes,
                  h.character_asset_status.c_str());
    status += buf;
    status += " | " + h.kernel_status + " | " + h.save_status;
    if (!h.last_message.empty()) status += " | msg: " + h.last_message;
  }
  return env->NewStringUTF(status.c_str());
}

// Declared HUD elements with host-resolved values, as a JSON array
// string for the Kotlin HUD: [{id,kind,label,anchor,value,max}].
// vars.* / player.health etc. resolve from the runtime kernel.
JNIEXPORT jstring JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeHudJson(JNIEnv* env,
                                                                jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  std::string out = "[";
  if (h.session.started()) {
    std::map<std::string, double> vars = h.kernel.varsForHud();
    bool first = true;
    for (const auto& el : h.session.decl().hud) {
      if (!first) out += ",";
      first = false;
      char buf[512];
      std::snprintf(buf, sizeof(buf),
                    "{\"id\":\"%s\",\"kind\":\"%s\",\"label\":\"%s\","
                    "\"anchor\":\"%s\",\"value\":%.3f,\"max\":%.3f}",
                    el.id.c_str(), el.kind.c_str(), el.label.c_str(),
                    el.anchor.c_str(), h.session.hudValue(el, vars),
                    h.session.hudMax(el, vars));
      out += buf;
    }
  }
  out += "]";
  return env->NewStringUTF(out.c_str());
}

// Declared context-action label (game-declared icon/label rule), or
// empty when the game declares no context action.
JNIEXPORT jstring JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeContextLabel(
    JNIEnv* env, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  std::string label;
  if (h.session.started())
    for (const auto& a : h.session.decl().inputActions)
      if (a.control == "context" && !a.label.empty()) label = a.label;
  return env->NewStringUTF(label.c_str());
}

// Bundled protected character asset bytes (Kotlin reads them from
// APK assets; packages can never supply this). Parsed + pose-sampled
// here so the renderer increment consumes a proven input.
JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeLoadCharacter(
    JNIEnv* env, jclass, jbyteArray bytes) {
  if (bytes == nullptr) return JNI_FALSE;
  jsize len = env->GetArrayLength(bytes);
  if (len <= 0 || len > 16 * 1024 * 1024) return JNI_FALSE;
  std::vector<std::uint8_t> data(static_cast<std::size_t>(len));
  env->GetByteArrayRegion(bytes, 0, len,
                          reinterpret_cast<jbyte*>(data.data()));
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.character_asset = gv::session::GvChar::parse(data);
  if (!h.character_asset.ok) {
    h.character_asset_status =
        "character asset failed: " + h.character_asset.error;
    GV_LOGE("%s", h.character_asset_status.c_str());
    return JNI_FALSE;
  }
  std::vector<std::array<float, 16>> bones;
  bool posed = h.character_asset.samplePose(
      gv::session::Pose::Idle, 0.f, gv::session::Pose::Idle, 1.f, bones);
  h.character_mesh = gv::render::extractCharacterMesh(h.character_asset);
  refreshCharacterRender(h);
  char buf[224];
  std::snprintf(buf, sizeof(buf),
                "character asset ready (%d verts, %d joints, pose %s, "
                "mesh %s, atlas %s)",
                h.character_asset.verts, h.character_asset.joints,
                posed ? "sampled" : "failed",
                h.character_mesh.ok ? "extracted" : "FAILED",
                h.atlas_is_real ? "real" : "fallback");
  h.character_asset_status = buf;
  GV_LOGI("%s", buf);
  return posed ? JNI_TRUE : JNI_FALSE;
}

// Decoded Boy/Girl atlas (RGBA8) from the shell (Bitmap decode of
// boy/girl-rigged.webp). Platform asset only, like the .gvchar.
JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeLoadCharacterTexture(
    JNIEnv* env, jclass, jbyteArray rgba, jint width, jint height) {
  if (rgba == nullptr || width <= 0 || height <= 0 || width > 4096 ||
      height > 4096)
    return JNI_FALSE;
  jsize len = env->GetArrayLength(rgba);
  if (len != jsize(width) * height * 4) return JNI_FALSE;
  gv::render::TextureImage atlas;
  atlas.key = "character-atlas";
  atlas.width = width;
  atlas.height = height;
  atlas.rgba.resize(std::size_t(len));
  env->GetByteArrayRegion(rgba, 0, len,
                          reinterpret_cast<jbyte*>(atlas.rgba.data()));
  if (!atlas.ok()) return JNI_FALSE;
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.character_atlas = std::move(atlas);
  h.atlas_is_real = true;
  refreshCharacterRender(h);
  GV_LOGI("character atlas loaded (%dx%d)", width, height);
  return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVoiceJoin(
    JNIEnv* env, jclass, jstring game_id, jstring lobby_id,
    jboolean mic_permission) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  // No WebRTC transport is bundled in the native host yet, so this
  // fails closed (status line says why) instead of faking voice.
  return h.voice.join(toString(env, game_id), toString(env, lobby_id),
                      mic_permission == JNI_TRUE)
             ? JNI_TRUE
             : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVoiceLeave(JNIEnv*,
                                                                   jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.voice.leave();
}

JNIEXPORT jboolean JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVoiceSetMuted(
    JNIEnv*, jclass, jboolean muted) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  return h.voice.setMuted(muted == JNI_TRUE) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVoiceSetSpeakerMuted(
    JNIEnv*, jclass, jboolean muted) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.voice.setSpeakerMuted(muted == JNI_TRUE);
}

JNIEXPORT jstring JNICALL
Java_com_gameverse_app_nativebridge_NativeRuntime_nativeVoiceStatus(
    JNIEnv* env, jclass) {
  Host& h = host();
  std::lock_guard<std::mutex> lock(h.mutex);
  return env->NewStringUTF(h.voice.statusLine().c_str());
}

}  // extern "C"
