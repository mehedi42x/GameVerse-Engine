#pragma once
// Vulkan renderer for the GameVerse native host (MVP scene).
//
// Real: instance/device/queue selection, Android surface, swapchain
// (recreated on resize / OUT_OF_DATE / SUBOPTIMAL), depth buffer,
// render pass, graphics pipeline with push-constant MVP, vertex/index
// buffers, 2 frames in flight with fences/semaphores. The MVP scene is
// a rotating 3D triangle (perspective MVP) plus a 2D quad (ortho MVP)
// that reacts to touch drag and gamepad axes -- proof the pipeline,
// input path and frame loop work end to end, not a game scene. Loading
// a published package's scene into this renderer is the next increment;
// nothing here claims otherwise.
//
// Honest fallback: if Vulkan is missing (no loader/driver/device, no
// graphics+present queue, surface/swapchain creation failure) the
// renderer enters State::Unavailable/Error with a human-readable
// reason in status(), drawFrame() returns kDrawUnavailable, and the
// Kotlin layer draws a CPU fallback frame saying so. It never reports
// frames it did not present.
//
// Threading: all methods must be called from one thread (the Android
// UI thread via Choreographer today). Input arrives via InputState
// atomics, so input producers may be on other threads.
#include <cstdint>
#include <string>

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
  // Full teardown (device idle, all objects destroyed).
  void shutdown();

  State state() const { return state_; }
  // One-line human status for the overlay / Settings: state, device
  // name, swapchain size, presented frame count, or the failure reason.
  std::string status() const;
  std::uint64_t presentedFrames() const { return presented_frames_; }

 private:
  struct Impl;
  // Creation helpers (defined in the .cpp). Each returns false with a
  // human-readable reason in `error` and leaves no half-owned handles
  // that detach()/shutdown() cannot clean up.
  bool createSwapchain(std::string& error);
  bool createPipeline(std::string& error);
  bool createBuffers(std::string& error);
  bool createFrameSync(std::string& error);
  void destroySwapchainObjects();

  Impl* impl_;  // Vulkan handles; defined in the .cpp
  State state_ = State::Uninitialized;
  std::string status_detail_;
  std::uint64_t presented_frames_ = 0;
  float time_seconds_ = 0.f;
  float yaw_ = 0.f;    // touch-drag orbit offsets
  float pitch_ = 0.f;
  float quad_x_ = 0.f;  // gamepad/dpad quad offset (world units)
  float quad_y_ = 0.f;
};

}  // namespace gv::host
