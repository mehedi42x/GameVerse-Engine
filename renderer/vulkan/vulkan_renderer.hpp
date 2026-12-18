#pragma once
// Vulkan renderer for the GameVerse native host.
//
// Two render paths share one swapchain/depth/render-pass:
//  * Scene path (the game): textured merged-box scene mesh batched
//    by declared texture (procedural textures + mip chains uploaded
//    as sRGB sampled images), plus the protected Boy/Girl character
//    either GPU-skinned (bone UBO, 64 joints) or CPU-skinned
//    through the same textured pipeline. Geometry/textures come
//    from gv/scene_render.hpp; this class owns only GPU objects.
//  * MVP path (host test entry, no package loaded): rotating
//    triangle + quad proving pipeline/input/frame loop.
// drawSceneFrame() is used whenever a scene mesh is set; otherwise
// drawFrame() draws the MVP scene. Status strings say which path
// presented, how many batches/triangles, and which skinning path --
// never frames that were not presented.
//
// Honest fallback: if Vulkan is missing (no loader/driver/device, no
// graphics+present queue, surface/swapchain creation failure) the
// renderer enters State::Unavailable/Error with a human-readable
// reason in status(), draw calls return kDrawUnavailable, and the
// Kotlin layer draws a CPU fallback frame saying so. Texture/buffer
// upload failure on the scene path also fails the frame honestly
// (kDrawError + reason) instead of presenting a partial scene.
//
// Threading: all methods must be called from one thread (the Android
// UI thread via Choreographer today). Input arrives via InputState
// atomics, so input producers may be on other threads.
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gv/scene_render.hpp"

struct ANativeWindow;

namespace gv::host {

class InputState;

class VulkanRenderer {
 public:
  enum class State {
    Uninitialized,  // no surface attached yet
    Ready,          // swapchain live, frames presenting
    Unavailable,    // Vulkan not usable on this device (see status)
    Error,          // creation/present failure (see status)
  };

  // drawFrame() result codes, mirrored in NativeRuntime.kt.
  static constexpr int kDrawOk = 0;
  static constexpr int kDrawNotReady = 1;     // no surface / paused
  static constexpr int kDrawUnavailable = 2;  // use CPU fallback
  static constexpr int kDrawError = 3;        // failed; see status()

  // Per-frame scene state supplied by the host (session + kernel).
  struct SceneFrame {
    render::Mat4 viewProj = render::Mat4::identity();
    float camPos[3] = {0, 0, 0};
    float skyColor[4] = {0.53f, 0.81f, 0.92f, 1.f};  // declared sky
    float fogDistance = 0;  // 0 = no fog declared
    // Character (optional per frame).
    bool hasCharacter = false;
    bool gpuSkinning = true;  // false -> cpuCharVertices are drawn
    render::Mat4 charMvp = render::Mat4::identity();  // VP * model
    float charYaw = 0;
    float charFog = 0;  // precomputed fog factor 0..1
    // Packed bones (render::packBones); required for GPU skinning.
    const std::array<float, render::kMaxGpuJoints * 16>* bones = nullptr;
    // CPU-skinned vertices (world space) + indices; CPU path only.
    const std::vector<render::SceneVertex>* cpuCharVertices = nullptr;
    const std::vector<std::uint32_t>* cpuCharIndices = nullptr;
    // Remote players: CPU-skinned copies of the protected mesh
    // appended into one world-space vertex/index set by the host
    // (room snapshots via jni_bridge), drawn with the character
    // atlas through the textured scene pipeline alongside the
    // local character (either skinning path). remoteCount is the
    // number of copies appended, for the status line.
    const std::vector<render::SceneVertex>* remoteVertices = nullptr;
    const std::vector<std::uint32_t>* remoteIndices = nullptr;
    int remoteCount = 0;
  };

  VulkanRenderer();
  ~VulkanRenderer();
  VulkanRenderer(const VulkanRenderer&) = delete;
  VulkanRenderer& operator=(const VulkanRenderer&) = delete;

  // Attach to an Android surface (takes its own ANativeWindow ref).
  // Safe to call again with a new window after detach(). Returns true
  // only if the renderer reached State::Ready.
  bool attach(ANativeWindow* window);
  // Destroy swapchain/surface (instance/device are kept for a fast
  // re-attach; shutdown() releases everything).
  void detach();
  // Surface size changed; swapchain is recreated on the next frame.
  void resize(int width, int height);
  // Render+present one MVP frame. dt_seconds is clamped internally.
  int drawFrame(float dt_seconds, InputState& input);
  // Render+present one textured scene (+character) frame. Requires
  // setSceneMesh() first; returns kDrawNotReady without one.
  int drawSceneFrame(const SceneFrame& frame);
  // Full teardown (device idle, all objects destroyed).
  void shutdown();

  // Disk path for the VkPipelineCache blob (app cache dir). Set
  // before attach(); the cache is loaded (header-validated against
  // this device/driver) when the logical device exists and saved
  // back after pipeline creation + on shutdown, so shader compile
  // stutter happens once per driver/app version, not every launch.
  // Empty path = in-memory cache only.
  void setPipelineCachePath(std::string path) {
    pipeline_cache_path_ = std::move(path);
  }

  // Replace the scene mesh + its textures (one TextureImage per
  // batch textureKey; missing keys get the procedural texture).
  // CPU copies are kept; GPU upload happens on the next scene frame
  // (device may not exist yet when the package loads).
  void setSceneMesh(render::SceneMesh mesh,
                    std::vector<render::TextureImage> textures);
  bool hasSceneMesh() const { return scene_mesh_set_; }
  void clearSceneMesh();
  // Protected character mesh + atlas texture. atlasIsReal=false
  // means the neutral fallback atlas is in use (status says so).
  void setCharacter(render::CharacterMesh mesh,
                    render::TextureImage atlas, bool atlasIsReal);
  bool hasCharacter() const { return character_set_; }

  State state() const { return state_; }
  // One-line human status for the overlay / Settings: state, device
  // name, swapchain size, presented frame count, scene/character
  // path actually presenting, or the failure reason.
  std::string status() const;
  std::uint64_t presentedFrames() const { return presented_frames_; }
  float aspectRatio() const;

 private:
  struct Impl;
  // Creation helpers (defined in the .cpp). Each returns false with a
  // human-readable reason in `error` and leaves no half-owned handles
  // that detach()/shutdown() cannot clean up.
  // Lazily create the shared pipeline cache in Impl (disk-loaded
  // when a valid blob exists). Failure leaves it null; pipeline
  // creation then proceeds uncached instead of failing the frame.
  void ensurePipelineCache();
  void savePipelineCache();
  bool createSwapchain(std::string& error);
  bool createPipeline(std::string& error);
  bool createBuffers(std::string& error);
  bool createFrameSync(std::string& error);
  bool createSceneResources(std::string& error);
  bool uploadSceneMesh(std::string& error);
  bool uploadCharacter(std::string& error);
  void destroySwapchainObjects();
  void destroySceneGpuObjects();
  // Pipeline/resource creation was rejected by the driver: release
  // swapchain+surface and enter State::Unavailable so the Kotlin
  // layer draws its CPU fallback frame (lockCanvas) instead of an
  // error panel over a Vulkan-owned surface.
  void enterCpuFallback(const std::string& reason);
  // VK_ERROR_DEVICE_LOST: stop submitting, tear down every device
  // object (window + CPU scene/character data kept), surface the
  // reason in status(). recoverDeviceLost() re-attaches (new logical
  // device + swapchain, GPU re-upload) on the next draw call, up to
  // a bounded number of attempts, then CPU fallback. Both return
  // false when the caller must not submit this frame.
  bool handleDeviceLost(const char* where);
  bool recoverDeviceLost();
  void teardownDeviceObjects();

  Impl* impl_;  // Vulkan handles; defined in the .cpp
  State state_ = State::Uninitialized;
  std::string status_detail_;
  std::uint64_t presented_frames_ = 0;
  float time_seconds_ = 0.f;
  float yaw_ = 0.f;    // touch-drag orbit offsets (MVP path)
  float pitch_ = 0.f;
  float quad_x_ = 0.f;  // gamepad/dpad quad offset (world units)
  float quad_y_ = 0.f;
  // CPU-side scene/character data (uploaded lazily; see .cpp).
  render::SceneMesh scene_mesh_;
  std::vector<render::TextureImage> scene_textures_;
  bool scene_mesh_set_ = false;
  bool scene_dirty_ = false;
  render::CharacterMesh character_mesh_;
  render::TextureImage character_atlas_;
  bool character_set_ = false;
  bool character_dirty_ = false;
  bool atlas_is_real_ = false;
  std::string last_scene_status_;  // what the last scene frame drew
  std::string pipeline_cache_path_;  // empty = in-memory cache only
  bool device_lost_ = false;
  int device_lost_recoveries_ = 0;
};

}  // namespace gv::host
