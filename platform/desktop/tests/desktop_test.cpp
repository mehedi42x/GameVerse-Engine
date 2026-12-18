// Desktop platform tests: headless window, input translation, Vulkan
// surface extension/create path (fake proc loader), audio backend
// contract (device may be absent -- then status must say why), host
// frame loop. Real X11 window is exercised when DISPLAY is set.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gv/desktop/host.hpp"
#include "gv/desktop/vulkan_surface.hpp"

static int failures = 0;
#define CHECK(cond)                                        \
  do {                                                     \
    if (!(cond)) {                                         \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                          \
    }                                                      \
  } while (0)

using namespace gv::desktop;
using gv::runtime::Control;

static void* fakeSurface = reinterpret_cast<void*>(std::uintptr_t(0xBEEF));
static std::uint32_t lastSType = 0;
static void* lastDisplay = nullptr;
static std::uintptr_t lastWindow = 0;
static int fakeCreate(void*, const void* info, const void*, void** surface) {
  struct Info { std::uint32_t sType; const void* pNext; std::uint32_t flags;
                void* a; std::uintptr_t b; };
  const auto* i = static_cast<const Info*>(info);
  lastSType = i->sType;
  lastDisplay = i->a;
  lastWindow = i->b;
  *surface = fakeSurface;
  return 0;
}
static void* fakeProc(void*, const char* name) {
  if (!std::strcmp(name, "vkCreateXlibSurfaceKHR") ||
      !std::strcmp(name, "vkCreateWin32SurfaceKHR") ||
      !std::strcmp(name, "vkCreateWaylandSurfaceKHR"))
    return reinterpret_cast<void*>(&fakeCreate);
  return nullptr;
}

int main() {
  // Headless window + injected events.
  {
    NullWindow w(WindowConfig{"t", 800, 600, true, false});
    w.inject({WindowEventType::Resized, 1024, 768});
    w.inject({WindowEventType::KeyDown, 0, 0, Key::W});
    std::vector<WindowEvent> ev;
    CHECK(w.pollEvents(ev));
    CHECK(ev.size() == 2);
    CHECK(w.width() == 1024 && w.height() == 768);
    CHECK(w.nativeHandle().kind == NativeWindowKind::None);
  }

  // Input translation: edges, mouse, focus-loss clears held keys.
  {
    gv::runtime::InputState s;
    s.beginFrame();
    applyWindowEvents(s, {{WindowEventType::KeyDown, 0, 0, Key::Space},
                          {WindowEventType::MouseButtonDown, 0, 0,
                           Key::Unknown, false, MouseButton::Left, 10, 20}});
    s.endFrame();
    CHECK(s.pressed(Control::key(std::uint32_t(Key::Space))));
    CHECK(s.down(Control::mouseButton(0)));
    CHECK(s.pointerX() == 10 && s.pointerY() == 20);
    s.beginFrame();
    applyWindowEvents(s, {{WindowEventType::FocusLost}});
    s.endFrame();
    CHECK(!s.down(Control::key(std::uint32_t(Key::Space))));
  }

  // Vulkan extensions + surface creation ABI.
  {
    auto ext = requiredVulkanInstanceExtensions(NativeWindowKind::X11);
    CHECK(ext.size() == 2 && !std::strcmp(ext[1], "VK_KHR_xlib_surface"));
    CHECK(requiredVulkanInstanceExtensions(NativeWindowKind::None).empty());
    auto extW = requiredVulkanInstanceExtensions(NativeWindowKind::Win32);
    CHECK(extW.size() == 2 && !std::strcmp(extW[1], "VK_KHR_win32_surface"));
    void* display = reinterpret_cast<void*>(std::uintptr_t(0x1234));
    auto surf = createVulkanSurface(
        reinterpret_cast<void*>(std::uintptr_t(0x99)), &fakeProc,
        {NativeWindowKind::X11, display, 42});
    CHECK(surf && surf.value() == fakeSurface);
    CHECK(lastSType == 1000004000u);
    CHECK(lastDisplay == display && lastWindow == 42);
    auto none = createVulkanSurface(
        reinterpret_cast<void*>(std::uintptr_t(0x99)), &fakeProc, {});
    CHECK(!none);  // headless fails closed
  }

  // Audio backend contract (no device in CI is fine, must be honest).
  {
    DesktopAudioBackend audio;
    std::printf("audio backend=%s available=%d status=%s\n",
                audio.backendName(), int(audio.available()),
                audio.status().c_str());
    if (!audio.available()) CHECK(!audio.status().empty());
    std::int16_t pcm[4] = {0, 1000, -1000, 0};
    auto buf = audio.createBuffer({48000, 1}, pcm);
    CHECK(buf.hasValue());
    auto voice = audio.startVoice({buf.value(), 1, 0, 1, false});
    CHECK(voice.hasValue());
    audio.updateVoice(voice.value(), 0.5f, 0.25f, 1.5f);
    audio.stopVoice(voice.value());
    audio.destroyBuffer(buf.value());
    CHECK(!audio.startVoice({99999, 1, 0, 1, false}));
  }

  // Host frame loop, headless.
  {
    HostConfig cfg;
    cfg.headless = true;
    auto host = DesktopHost::create(cfg);
    CHECK(host.hasValue());
    int frames = 0;
    for (int i = 0; i < 5; ++i)
      CHECK(host.value()->step(
          [&](const FrameInfo& f) { CHECK(f.width == 1280); ++frames; }));
    CHECK(frames == 5);
    CHECK(host.value()->frameIndex() == 5);
  }

  // Real window only when a display exists (local/Xvfb); CI headless
  // must fail with Unavailable, not crash or fake success.
  {
    auto win = createWindow(WindowConfig{"gv-test", 320, 240, true, false});
    if (std::getenv("DISPLAY")) {
      CHECK(win.hasValue());
      if (win) {
        std::vector<WindowEvent> ev;
        win.value()->pollEvents(ev);
        CHECK(win.value()->nativeHandle().kind != NativeWindowKind::None);
        std::printf("real window backend=%s\n", win.value()->backendName());
      }
    } else if (!win) {
      std::printf("no DISPLAY, window unavailable: %s\n",
                  win.error().message.c_str());
    }
  }

  std::printf(failures ? "desktop_test FAILED %d\n" : "desktop_test OK\n",
              failures);
  return failures ? 1 : 0;
}
// Platform controls: desktop has no touch buttons, WASD/Space/Shift map
// to the same ControlState, declared extra-button keys are reported.
#include "gv/desktop/controls.hpp"
namespace {
int platformControlsTest() {
  using namespace gv::desktop;
  auto prof = DesktopControls::profile();
  if (prof.showTouchControls || prof.showExtraTouchButtons) return 1;
  if (!gv::session::profileFor(gv::session::InputPlatform::Touch).showTouchControls) return 2;
  DesktopControls dc; std::vector<std::string> extra;
  WindowEvent w{}; w.type=WindowEventType::KeyDown; w.key=Key::W;
  WindowEvent sp{}; sp.type=WindowEventType::KeyDown; sp.key=Key::Space;
  WindowEvent f{}; f.type=WindowEventType::KeyDown; f.key=Key::F;
  dc.applyEvents({w,sp,f}, extra);
  auto c = dc.controls();
  if (!(c.joystickY>0.7f && c.jump)) return 3;
  if (extra.size()!=1 || extra[0]!="F") return 4;
  return 0;
}
struct PlatformControlsRun { PlatformControlsRun(){ if(int r=platformControlsTest()) std::exit(90+r);} } platformControlsRun;
}  // namespace
