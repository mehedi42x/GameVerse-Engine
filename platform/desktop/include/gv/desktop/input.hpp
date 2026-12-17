#pragma once
// Translate desktop window events into generic runtime input events.
// The engine assigns no meaning to keys/buttons; game packages bind
// named actions to Control codes (Key/MouseButton values above).
#include <cstdint>
#include <vector>

#include "gv/desktop/window.hpp"
#include "gv/runtime/input.hpp"

namespace gv::desktop {

// Feed one frame of window events into the runtime input state.
// Caller owns the frame model: state.beginFrame() before, and
// state.endFrame() after, calling this once per frame.
inline void applyWindowEvents(runtime::InputState& state,
                              const std::vector<WindowEvent>& events,
                              std::uint64_t timestampMs = 0) {
  for (const auto& e : events) {
    switch (e.type) {
      case WindowEventType::KeyDown:
        if (!e.repeat && e.key != Key::Unknown)
          state.applyEvent({runtime::Control::key(std::uint32_t(e.key)), 1.f,
                            timestampMs});
        break;
      case WindowEventType::KeyUp:
        if (e.key != Key::Unknown)
          state.applyEvent({runtime::Control::key(std::uint32_t(e.key)), 0.f,
                            timestampMs});
        break;
      case WindowEventType::MouseButtonDown:
        state.applyEvent(
            {runtime::Control::mouseButton(std::uint32_t(e.button)), 1.f,
             timestampMs});
        state.setPointer(e.x, e.y);
        break;
      case WindowEventType::MouseButtonUp:
        state.applyEvent(
            {runtime::Control::mouseButton(std::uint32_t(e.button)), 0.f,
             timestampMs});
        state.setPointer(e.x, e.y);
        break;
      case WindowEventType::MouseMove:
        state.setPointer(e.x, e.y);
        break;
      case WindowEventType::FocusLost:
        state.clear();  // no stuck keys after alt-tab
        break;
      default:
        break;
    }
  }
}

}  // namespace gv::desktop
