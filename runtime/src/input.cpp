#include "gv/runtime/input.hpp"

#include <algorithm>
#include <cstring>

namespace gv::runtime {

void InputState::beginFrame() {
  events_.clear();
  pointerDX_ = pointerDY_ = 0;
  for (auto& [control, slot] : slots_) {
    (void)control;
    slot.pressedEdge = slot.releasedEdge = false;
  }
}

void InputState::applyEvent(const InputEvent& event) {
  InputEvent e = event;
  e.value = e.control.isAxis() ? clampFinite(e.value, -1.f, 1.f, 0.f)
                               : (e.value != 0.f && isFinite(e.value) ? 1.f : 0.f);
  Slot& slot = slots_[e.control];
  bool wasDown = slot.value != 0.f;
  bool isDown = e.value != 0.f;
  if (!e.control.isAxis()) {
    if (isDown && !wasDown) slot.pressedEdge = true;
    if (!isDown && wasDown) slot.releasedEdge = true;
  }
  slot.value = e.value;
  if (events_.size() < 100000) events_.push_back(e);
}

void InputState::endFrame() {
  for (auto& [control, slot] : slots_) {
    if (control.isAxis()) {
      float v = slot.value;
      if (std::abs(v) < slot.deadzone) v = 0;
      else {
        // Rescale so the usable range still reaches +/-1.
        float sign = v > 0 ? 1.f : -1.f;
        v = sign * (std::abs(v) - slot.deadzone) / (1.f - slot.deadzone);
      }
      slot.smoothed += (v - slot.smoothed) * slot.smoothing;
      if (std::abs(slot.smoothed) < 1e-4f) slot.smoothed = 0;
    }
    slot.prevValue = slot.value;
  }
}

bool InputState::down(Control c) const {
  auto it = slots_.find(c);
  return it != slots_.end() && it->second.value != 0.f;
}
bool InputState::pressed(Control c) const {
  auto it = slots_.find(c);
  return it != slots_.end() && it->second.pressedEdge;
}
bool InputState::released(Control c) const {
  auto it = slots_.find(c);
  return it != slots_.end() && it->second.releasedEdge;
}
float InputState::axis(Control c) const {
  auto it = slots_.find(c);
  if (it == slots_.end()) return 0;
  return c.isAxis() ? it->second.smoothed : it->second.value;
}
float InputState::rawValue(Control c) const {
  auto it = slots_.find(c);
  return it == slots_.end() ? 0 : it->second.value;
}
void InputState::setAxisDeadzone(Control c, float deadzone) {
  slots_[c].deadzone = clampFinite(deadzone, 0.f, 0.9f, 0.12f);
}
void InputState::setAxisSmoothing(Control c, float alpha) {
  slots_[c].smoothing = clampFinite(alpha, 0.01f, 1.f, 1.f);
}
void InputState::setPointer(float x, float y) {
  x = finiteOr(x, pointerX_);
  y = finiteOr(y, pointerY_);
  if (pointerSeen_) {
    pointerDX_ += x - pointerX_;
    pointerDY_ += y - pointerY_;
  }
  pointerX_ = x;
  pointerY_ = y;
  pointerSeen_ = true;
}
void InputState::clear() {
  for (auto& [control, slot] : slots_) {
    (void)control;
    if (slot.value != 0.f) slot.releasedEdge = true;
    slot.value = 0;
    slot.smoothed = 0;
  }
}

Status InputMap::bind(std::string action, Control control) {
  if (action.empty() || action.size() > 128)
    return fail(ErrorCode::InvalidArgument, "bad action name");
  auto& list = map_[action];
  if (std::find(list.begin(), list.end(), control) != list.end())
    return fail(ErrorCode::AlreadyExists, "control already bound");
  list.push_back(control);
  return {};
}
bool InputMap::unbind(std::string_view action, Control control) {
  auto it = map_.find(std::string(action));
  if (it == map_.end()) return false;
  auto& list = it->second;
  auto pos = std::find(list.begin(), list.end(), control);
  if (pos == list.end()) return false;
  list.erase(pos);
  return true;
}
void InputMap::unbindAction(std::string_view action) {
  map_.erase(std::string(action));
}
std::vector<Control> InputMap::bindings(std::string_view action) const {
  auto it = map_.find(std::string(action));
  return it == map_.end() ? std::vector<Control>{} : it->second;
}
std::vector<std::string> InputMap::actionsFor(Control control) const {
  std::vector<std::string> out;
  for (const auto& [action, list] : map_)
    if (std::find(list.begin(), list.end(), control) != list.end())
      out.push_back(action);
  return out;
}
bool InputMap::actionDown(const InputState& s, std::string_view a) const {
  for (Control c : bindings(a))
    if (s.down(c)) return true;
  return false;
}
bool InputMap::actionPressed(const InputState& s, std::string_view a) const {
  for (Control c : bindings(a))
    if (s.pressed(c)) return true;
  return false;
}
bool InputMap::actionReleased(const InputState& s, std::string_view a) const {
  for (Control c : bindings(a))
    if (s.released(c)) return true;
  return false;
}
float InputMap::actionValue(const InputState& s, std::string_view a) const {
  float best = 0;
  for (Control c : bindings(a)) {
    float v = s.axis(c);
    if (std::abs(v) > std::abs(best)) best = v;
  }
  return best;
}

namespace {
void putU32(std::vector<std::byte>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void putU64(std::vector<std::byte>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
std::uint32_t getU32(std::span<const std::byte> b, std::size_t at) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i)
    v |= static_cast<std::uint32_t>(std::to_integer<unsigned>(b[at + i]))
         << (8 * i);
  return v;
}
std::uint64_t getU64(std::span<const std::byte> b, std::size_t at) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= static_cast<std::uint64_t>(std::to_integer<unsigned>(b[at + i]))
         << (8 * i);
  return v;
}
}  // namespace

Result<std::vector<std::byte>> serializeEvents(
    const std::vector<InputEvent>& events) {
  if (events.size() > 1000000)
    return failAs<std::vector<std::byte>>(ErrorCode::CapacityExceeded,
                                          "too many events");
  std::vector<std::byte> out;
  putU32(out, static_cast<std::uint32_t>(events.size()));
  for (const auto& e : events) {
    out.push_back(static_cast<std::byte>(e.control.kind));
    out.insert(out.end(), 3, std::byte{0});
    putU32(out, e.control.code);
    std::uint32_t bits = 0;
    float v = finiteOr(e.value, 0.f);
    std::memcpy(&bits, &v, 4);
    putU32(out, bits);
    putU64(out, e.timestampMs);
  }
  return out;
}

Result<std::vector<InputEvent>> deserializeEvents(
    std::span<const std::byte> bytes, std::size_t maxEvents) {
  auto bad = [](const char* m) {
    return failAs<std::vector<InputEvent>>(ErrorCode::CorruptData, m);
  };
  if (bytes.size() < 4) return bad("event stream truncated");
  std::uint32_t count = getU32(bytes, 0);
  if (count > maxEvents)
    return failAs<std::vector<InputEvent>>(ErrorCode::CapacityExceeded,
                                           "too many events");
  if (bytes.size() != 4 + static_cast<std::size_t>(count) * 20)
    return bad("event stream size mismatch");
  std::vector<InputEvent> out;
  out.reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    std::size_t at = 4 + static_cast<std::size_t>(i) * 20;
    auto kind = std::to_integer<unsigned>(bytes[at]);
    if (kind > static_cast<unsigned>(ControlKind::TouchContact))
      return bad("unknown control kind");
    InputEvent e;
    e.control.kind = static_cast<ControlKind>(kind);
    e.control.code = getU32(bytes, at + 4);
    std::uint32_t bits = getU32(bytes, at + 8);
    std::memcpy(&e.value, &bits, 4);
    if (!isFinite(e.value)) return bad("non-finite event value");
    e.timestampMs = getU64(bytes, at + 12);
    out.push_back(e);
  }
  return out;
}

}  // namespace gv::runtime
