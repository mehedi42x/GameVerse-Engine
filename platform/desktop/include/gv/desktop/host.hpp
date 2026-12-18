#pragma once
// Desktop host: owns the window, runtime input state and audio backend,
// and runs one frame step (poll OS events -> runtime input -> callback).
// Rendering is the renderer's job: ask window().nativeHandle() plus
// requiredVulkanInstanceExtensions() / createVulkanSurface().
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gv/desktop/audio.hpp"
#include "gv/desktop/controls.hpp"
#include "gv/desktop/input.hpp"
#include "gv/desktop/window.hpp"
#include "gv/runtime/audio.hpp"
#include "gv/runtime/input.hpp"

namespace gv::desktop {

struct HostConfig {
  WindowConfig window;
  bool headless = false;  // NullWindow instead of an OS window
};

struct FrameInfo {
  float dtSeconds = 0;
  std::uint64_t frameIndex = 0;
  int width = 0, height = 0;
  bool resized = false;
  bool closeRequested = false;
};

class DesktopHost {
 public:
  static runtime::Result<std::unique_ptr<DesktopHost>> create(
      HostConfig cfg);
  ~DesktopHost();
  DesktopHost(const DesktopHost&) = delete;
  DesktopHost& operator=(const DesktopHost&) = delete;

  // One frame: poll events, update input, invoke callback. Returns
  // false when the window closed / close was requested.
  bool step(const std::function<void(const FrameInfo&)>& onFrame);

  IWindow& window() { return *window_; }
  runtime::InputState& input() { return input_; }
  // Keyboard/mouse -> session controls (no touch buttons on desktop).
  DesktopControls& controls() { return controls_; }
  const std::vector<std::string>& extraKeys() const { return extraKeys_; }
  // Desktop audio when a device opened, otherwise the runtime Null
  // backend (available() true, silent) so game logic never branches.
  runtime::IAudioBackend& audio();
  bool audioIsRealDevice() const { return audio_.available(); }
  std::string audioStatus() const { return audio_.status(); }
  std::uint64_t frameIndex() const { return frameIndex_; }

 private:
  explicit DesktopHost(std::unique_ptr<IWindow> window);
  std::unique_ptr<IWindow> window_;
  runtime::InputState input_;
  DesktopControls controls_;
  std::vector<std::string> extraKeys_;
  DesktopAudioBackend audio_;
  runtime::NullAudioBackend nullAudio_;
  std::vector<WindowEvent> events_;
  std::uint64_t frameIndex_ = 0;
  std::chrono::steady_clock::time_point lastStep_{};
  bool firstStep_ = true;
};

}  // namespace gv::desktop
