// Desktop host example: opens a window (or headless with --headless),
// prints backend/audio/Vulkan-extension info, runs frames until close
// or Escape. No game content -- proof the platform layer works.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gv/desktop/host.hpp"
#include "gv/desktop/vulkan_surface.hpp"

int main(int argc, char** argv) {
  gv::desktop::HostConfig cfg;
  cfg.window.title = "GameVerse Desktop Host";
  int maxFrames = 0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--headless")) cfg.headless = true;
    if (!std::strncmp(argv[i], "--frames=", 9))
      maxFrames = std::atoi(argv[i] + 9);
  }
  auto host = gv::desktop::DesktopHost::create(cfg);
  if (!host) {
    std::printf("host unavailable: %s\n", host.error().message.c_str());
    return 1;
  }
  auto& h = *host.value();
  std::printf("window backend=%s size=%dx%d audio=%s real=%d\n",
              h.window().backendName(), h.window().width(),
              h.window().height(),
              h.audioIsRealDevice() ? "device" : h.audioStatus().c_str(),
              int(h.audioIsRealDevice()));
  for (const char* ext : gv::desktop::requiredVulkanInstanceExtensions(
           h.window().nativeHandle().kind))
    std::printf("vulkan instance extension: %s\n", ext);

  int frames = 0;
  while (h.step([&](const gv::desktop::FrameInfo&) { ++frames; })) {
    if (h.input().pressed(gv::runtime::Control::key(
            std::uint32_t(gv::desktop::Key::Escape))))
      break;
    if (maxFrames && frames >= maxFrames) break;
  }
  std::printf("ran %d frames\n", frames);
  return 0;
}
