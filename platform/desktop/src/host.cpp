#include "gv/desktop/host.hpp"

#include <algorithm>

namespace gv::desktop {

DesktopHost::DesktopHost(std::unique_ptr<IWindow> window)
    : window_(std::move(window)) {}
DesktopHost::~DesktopHost() = default;

runtime::Result<std::unique_ptr<DesktopHost>> DesktopHost::create(
    HostConfig cfg) {
  std::unique_ptr<IWindow> window;
  if (cfg.headless) {
    window = std::make_unique<NullWindow>(cfg.window);
  } else {
    auto created = createWindow(cfg.window);
    if (!created) return created.error();
    window = std::move(created.value());
  }
  return std::unique_ptr<DesktopHost>(new DesktopHost(std::move(window)));
}

runtime::IAudioBackend& DesktopHost::audio() {
  return audio_.available()
             ? static_cast<runtime::IAudioBackend&>(audio_)
             : static_cast<runtime::IAudioBackend&>(nullAudio_);
}

bool DesktopHost::step(const std::function<void(const FrameInfo&)>& onFrame) {
  auto now = std::chrono::steady_clock::now();
  float dt = firstStep_
                 ? 1.f / 60.f
                 : std::chrono::duration<float>(now - lastStep_).count();
  firstStep_ = false;
  lastStep_ = now;
  dt = std::clamp(dt, 0.f, 0.25f);

  events_.clear();
  bool open = window_->pollEvents(events_);
  FrameInfo info;
  info.dtSeconds = dt;
  info.frameIndex = frameIndex_++;
  info.width = window_->width();
  info.height = window_->height();
  for (const auto& e : events_) {
    if (e.type == WindowEventType::Resized) info.resized = true;
    if (e.type == WindowEventType::CloseRequested) info.closeRequested = true;
  }

  input_.beginFrame();
  applyWindowEvents(
      input_, events_,
      std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch())
                        .count()));
  input_.endFrame();
  extraKeys_.clear();
  controls_.applyEvents(events_, extraKeys_);

  if (onFrame) onFrame(info);
  return open && !info.closeRequested && window_->isOpen();
}

}  // namespace gv::desktop
