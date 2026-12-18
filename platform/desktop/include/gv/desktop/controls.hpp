#pragma once
// Desktop controls (Roblox-style): keyboard/mouse drive the SAME
// session ControlState the mobile touch HUD writes. No touch buttons
// on desktop: fixed defaults map to keys, developer extra buttons
// fire from their declared "key". One game package, both platforms.
//
//   W/A/S/D + arrows  move        Space  jump
//   Shift (held)      sprint      C      sit toggle
//   X                 lie toggle  E      context action
//   Mouse drag        camera      Wheel  zoom (host applies)
//   Declared key      developer extra button / input action
#include <string>
#include <vector>

#include "gv/desktop/window.hpp"
#include "gv/session.hpp"

namespace gv::desktop {

class DesktopControls {
 public:
  // Feed one frame of window events. extraKeys receives declared-key
  // names pressed this frame (host calls session.pressHudButtonByKey).
  void applyEvents(const std::vector<WindowEvent>& events,
                   std::vector<std::string>& extraKeys) {
    mouseDX_ = mouseDY_ = wheel_ = 0.f;
    for (const auto& e : events) {
      switch (e.type) {
        case WindowEventType::KeyDown:
          if (!e.repeat) setKey(e.key, true, extraKeys);
          break;
        case WindowEventType::KeyUp: setKey(e.key, false, extraKeys); break;
        case WindowEventType::MouseButtonDown:
          dragging_ = true; lastX_ = e.x; lastY_ = e.y; break;
        case WindowEventType::MouseButtonUp: dragging_ = false; break;
        case WindowEventType::MouseMove:
          if (dragging_) {
            mouseDX_ += (e.x - lastX_) / 600.f;
            mouseDY_ += (e.y - lastY_) / 600.f;
          }
          lastX_ = e.x; lastY_ = e.y;
          break;
        case WindowEventType::MouseWheel: wheel_ += e.wheel; break;
        case WindowEventType::FocusLost: keys_ = {}; dragging_ = false; break;
        default: break;
      }
    }
  }
  session::ControlState controls() const {
    session::KeyMouseState k = keys_;
    k.mouseDX = mouseDX_; k.mouseDY = mouseDY_;
    return session::controlsFromKeyMouse(k);
  }
  float wheelZoom() const { return wheel_; }
  static constexpr session::PlatformInputProfile profile() {
    return session::profileFor(session::InputPlatform::KeyboardMouse);
  }

 private:
  void setKey(Key key, bool down, std::vector<std::string>& extra) {
    using K = Key;
    switch (key) {
      case K::W: case K::Up: keys_.forward = down; return;
      case K::S: case K::Down: keys_.back = down; return;
      case K::A: case K::Left: keys_.left = down; return;
      case K::D: case K::Right: keys_.right = down; return;
      case K::Space: keys_.jump = down; return;
      case K::ShiftL: case K::ShiftR: keys_.sprint = down; return;
      case K::C: keys_.sit = down; return;
      case K::X: keys_.lie = down; return;
      case K::E: keys_.context = down; return;
      default: break;
    }
    if (down && key >= K::A && key <= K::Z)
      extra.push_back(std::string(1, char('A' + (uint32_t(key) - uint32_t(K::A)))));
    else if (down && key >= K::Num0 && key <= K::Num9)
      extra.push_back(std::string(1, char('0' + (uint32_t(key) - uint32_t(K::Num0)))));
  }
  session::KeyMouseState keys_{};
  bool dragging_ = false;
  float lastX_ = 0, lastY_ = 0, mouseDX_ = 0, mouseDY_ = 0, wheel_ = 0;
};

}  // namespace gv::desktop
