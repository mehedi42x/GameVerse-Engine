#pragma once
// Desktop window abstraction (Linux/X11 today; Win32/Cocoa backends are
// honest stubs returning Unavailable until implemented; a headless null
// window always exists for tests/tools/CI). No game concepts: the window
// only reports size/focus/close and raw keyboard/mouse events; what keys
// mean is decided by the game package via runtime input bindings.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gv/runtime/core.hpp"

namespace gv::desktop {

// Generic physical key codes (position-based, layout independent-ish).
// Values are stable: game packages may bind actions to them.
enum class Key : std::uint32_t {
  Unknown = 0,
  Escape, Space, Enter, Tab, Backspace, Delete, Insert,
  Left, Right, Up, Down, Home, End, PageUp, PageDown,
  ShiftL, ShiftR, CtrlL, CtrlR, AltL, AltR, SuperL, SuperR,
  A, B, C, D, E, F, G, H, I, J, K, L, M,
  N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
  Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
  F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
  Minus, Equal, BracketL, BracketR, Semicolon, Apostrophe,
  Comma, Period, Slash, Backslash, Grave,
  Count
};

enum class MouseButton : std::uint32_t { Left = 0, Middle = 1, Right = 2,
                                         X1 = 3, X2 = 4 };

enum class WindowEventType {
  CloseRequested,
  Resized,       // width/height = new client size in pixels
  FocusGained,
  FocusLost,
  KeyDown,       // key, repeat flag in `repeat`
  KeyUp,         // key
  MouseMove,     // x/y in client pixels
  MouseButtonDown,  // button, x/y
  MouseButtonUp,    // button, x/y
  MouseWheel,    // wheel = notches (+up), x/y
};

struct WindowEvent {
  WindowEventType type = WindowEventType::CloseRequested;
  int width = 0, height = 0;
  Key key = Key::Unknown;
  bool repeat = false;
  MouseButton button = MouseButton::Left;
  float x = 0, y = 0;
  float wheel = 0;
};

// Native handles a renderer needs to create a Vulkan surface. Pointers
// are opaque here so this header needs no platform headers.
enum class NativeWindowKind { None, X11, Xcb, Wayland, Win32, Cocoa };
struct NativeWindowHandle {
  NativeWindowKind kind = NativeWindowKind::None;
  void* display = nullptr;        // Display* / wl_display* / HINSTANCE
  std::uintptr_t window = 0;      // Window / HWND / wl_surface* / NSView*
};

struct WindowConfig {
  std::string title = "GameVerse";
  int width = 1280;
  int height = 720;
  bool resizable = true;
  bool fullscreen = false;
};

class IWindow {
 public:
  virtual ~IWindow() = default;
  // Drain pending OS events (non-blocking). Returns false once the
  // window is closed/destroyed.
  virtual bool pollEvents(std::vector<WindowEvent>& out) = 0;
  virtual bool isOpen() const = 0;
  virtual void close() = 0;
  virtual int width() const = 0;
  virtual int height() const = 0;
  virtual bool focused() const = 0;
  virtual NativeWindowHandle nativeHandle() const = 0;
  virtual const char* backendName() const = 0;
};

// Real OS window for this platform. Fails with Unavailable (and a
// reason) when no display/backend exists -- never fakes a window.
runtime::Result<std::unique_ptr<IWindow>> createWindow(const WindowConfig& cfg);

// Headless window: no OS window, events are injected by the caller.
// Used by tests, tools, dedicated/headless hosts and CI.
class NullWindow : public IWindow {
 public:
  explicit NullWindow(WindowConfig cfg = {}) : cfg_(std::move(cfg)) {}
  bool pollEvents(std::vector<WindowEvent>& out) override {
    out.insert(out.end(), queue_.begin(), queue_.end());
    queue_.clear();
    return open_;
  }
  bool isOpen() const override { return open_; }
  void close() override { open_ = false; }
  int width() const override { return cfg_.width; }
  int height() const override { return cfg_.height; }
  bool focused() const override { return focused_; }
  NativeWindowHandle nativeHandle() const override { return {}; }
  const char* backendName() const override { return "null(headless)"; }

  void inject(WindowEvent e) {
    if (e.type == WindowEventType::Resized) {
      cfg_.width = e.width;
      cfg_.height = e.height;
    }
    if (e.type == WindowEventType::FocusGained) focused_ = true;
    if (e.type == WindowEventType::FocusLost) focused_ = false;
    if (e.type == WindowEventType::CloseRequested) open_ = false;
    queue_.push_back(e);
  }

 private:
  WindowConfig cfg_;
  std::vector<WindowEvent> queue_;
  bool open_ = true;
  bool focused_ = true;
};

}  // namespace gv::desktop
