#pragma once
// Generic input: opaque device controls (kind + code), per-frame edge
// detection (pressed/released), analog axes with deadzone/smoothing,
// pointer tracking, named action bindings, and binary event
// recording/playback for deterministic replay. No fixed key meanings.
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "gv/runtime/core.hpp"

namespace gv::runtime {

enum class ControlKind : std::uint8_t {
  Key = 0,
  MouseButton = 1,
  GamepadButton = 2,
  GamepadAxis = 3,
  TouchContact = 4,
};

struct Control {
  ControlKind kind = ControlKind::Key;
  std::uint32_t code = 0;
  bool operator<(const Control& o) const {
    return kind != o.kind ? kind < o.kind : code < o.code;
  }
  bool operator==(const Control&) const = default;
  static Control key(std::uint32_t code) { return {ControlKind::Key, code}; }
  static Control mouseButton(std::uint32_t code) {
    return {ControlKind::MouseButton, code};
  }
  static Control padButton(std::uint32_t code) {
    return {ControlKind::GamepadButton, code};
  }
  static Control padAxis(std::uint32_t code) {
    return {ControlKind::GamepadAxis, code};
  }
  bool isAxis() const { return kind == ControlKind::GamepadAxis; }
};

struct InputEvent {
  Control control;
  float value = 0;  // digital: 0/1, axis: [-1,1]
  std::uint64_t timestampMs = 0;
};

// Frame model: beginFrame(); applyEvent()*; endFrame(); then query.
// pressed/released are true for exactly the frame the edge occurred.
class InputState {
 public:
  void beginFrame();
  void applyEvent(const InputEvent& event);
  void endFrame();

  bool down(Control c) const;
  bool pressed(Control c) const;
  bool released(Control c) const;
  float axis(Control c) const;  // deadzone+smoothing applied, [-1,1]
  float rawValue(Control c) const;

  void setAxisDeadzone(Control c, float deadzone);
  void setAxisSmoothing(Control c, float alpha);  // 1 = no smoothing

  void setPointer(float x, float y);
  float pointerX() const { return pointerX_; }
  float pointerY() const { return pointerY_; }
  float pointerDeltaX() const { return pointerDX_; }
  float pointerDeltaY() const { return pointerDY_; }

  const std::vector<InputEvent>& frameEvents() const { return events_; }
  void clear();  // drop all held state (e.g. focus loss)

 private:
  struct Slot {
    float value = 0;       // current raw
    float prevValue = 0;   // at last endFrame
    float smoothed = 0;
    float deadzone = 0.12f;
    float smoothing = 1.f;
    bool pressedEdge = false, releasedEdge = false;
  };
  std::map<Control, Slot> slots_;
  std::vector<InputEvent> events_;
  float pointerX_ = 0, pointerY_ = 0, pointerDX_ = 0, pointerDY_ = 0;
  bool pointerSeen_ = false;
};

// Named actions bound to any number of controls.
class InputMap {
 public:
  Status bind(std::string action, Control control);
  bool unbind(std::string_view action, Control control);
  void unbindAction(std::string_view action);
  std::vector<Control> bindings(std::string_view action) const;
  std::vector<std::string> actionsFor(Control control) const;  // conflicts
  bool actionDown(const InputState& s, std::string_view action) const;
  bool actionPressed(const InputState& s, std::string_view action) const;
  bool actionReleased(const InputState& s, std::string_view action) const;
  // Strongest-magnitude axis/digital value among bindings, signed.
  float actionValue(const InputState& s, std::string_view action) const;

 private:
  std::map<std::string, std::vector<Control>> map_;
};

// Binary event stream: u32 count, then per event
// {kind u8, reserved u8[3], code u32, valueBits u32, timestampMs u64}.
Result<std::vector<std::byte>> serializeEvents(
    const std::vector<InputEvent>& events);
Result<std::vector<InputEvent>> deserializeEvents(
    std::span<const std::byte> bytes, std::size_t maxEvents = 100000);

}  // namespace gv::runtime
