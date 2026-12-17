#pragma once
// Thread-safe input state shared between the JNI entry points (called
// on the Android UI thread) and the Vulkan renderer (called from the
// Choreographer frame callback, also UI thread today, but the state is
// atomic so a future render thread does not need a redesign).
//
// Kotlin forwards raw Android values; all interpretation that can be
// tested headlessly lives here: keycode -> button mapping, axis
// dead-zone/clamping, touch drag accumulation. Android keycode numbers
// are duplicated as constants (from android.view.KeyEvent /
// MotionEvent) so this header stays platform-free and host-testable;
// GameSurfaceView/GameActivity pass the platform values through.
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>

namespace gv::host {

// android.view.MotionEvent action codes (masked).
inline constexpr int kTouchDown = 0;        // ACTION_DOWN
inline constexpr int kTouchUp = 1;          // ACTION_UP
inline constexpr int kTouchMove = 2;        // ACTION_MOVE
inline constexpr int kTouchCancel = 3;      // ACTION_CANCEL
inline constexpr int kTouchPointerDown = 5; // ACTION_POINTER_DOWN
inline constexpr int kTouchPointerUp = 6;   // ACTION_POINTER_UP

// android.view.KeyEvent action codes.
inline constexpr int kKeyDown = 0;
inline constexpr int kKeyUp = 1;

// Logical gamepad buttons (bit positions in InputState::buttons).
enum class PadButton : std::uint32_t {
  A = 1u << 0,
  B = 1u << 1,
  X = 1u << 2,
  Y = 1u << 3,
  L1 = 1u << 4,
  R1 = 1u << 5,
  L2 = 1u << 6,
  R2 = 1u << 7,
  Start = 1u << 8,
  Select = 1u << 9,
  DpadUp = 1u << 10,
  DpadDown = 1u << 11,
  DpadLeft = 1u << 12,
  DpadRight = 1u << 13,
  ThumbL = 1u << 14,
  ThumbR = 1u << 15,
};

// android.view.KeyEvent keycodes -> logical button (0 = unmapped).
inline std::uint32_t buttonForKeyCode(int key_code) {
  switch (key_code) {
    case 96: return std::uint32_t(PadButton::A);        // BUTTON_A
    case 97: return std::uint32_t(PadButton::B);        // BUTTON_B
    case 99: return std::uint32_t(PadButton::X);        // BUTTON_X
    case 100: return std::uint32_t(PadButton::Y);       // BUTTON_Y
    case 102: return std::uint32_t(PadButton::L1);      // BUTTON_L1
    case 103: return std::uint32_t(PadButton::R1);      // BUTTON_R1
    case 104: return std::uint32_t(PadButton::L2);      // BUTTON_L2
    case 105: return std::uint32_t(PadButton::R2);      // BUTTON_R2
    case 106: return std::uint32_t(PadButton::ThumbL);  // BUTTON_THUMBL
    case 107: return std::uint32_t(PadButton::ThumbR);  // BUTTON_THUMBR
    case 108: return std::uint32_t(PadButton::Start);   // BUTTON_START
    case 109: return std::uint32_t(PadButton::Select);  // BUTTON_SELECT
    case 19: return std::uint32_t(PadButton::DpadUp);   // DPAD_UP
    case 20: return std::uint32_t(PadButton::DpadDown); // DPAD_DOWN
    case 21: return std::uint32_t(PadButton::DpadLeft); // DPAD_LEFT
    case 22: return std::uint32_t(PadButton::DpadRight);// DPAD_RIGHT
    case 23: return std::uint32_t(PadButton::A);        // DPAD_CENTER
    default: return 0;
  }
}

// Logical axes; Kotlin maps MotionEvent AXIS_* onto these indices.
enum class PadAxis : int {
  LeftX = 0, LeftY = 1, RightX = 2, RightY = 3,
  HatX = 4, HatY = 5, TriggerL = 6, TriggerR = 7,
};
inline constexpr int kPadAxisCount = 8;

// Clamp to [-1, 1], drop non-finite, apply a radial-ish dead zone per
// axis and rescale so full deflection still reaches 1.
inline float sanitizeAxis(float value, float dead_zone = 0.12f) {
  if (!std::isfinite(value)) return 0.f;
  float v = value < -1.f ? -1.f : (value > 1.f ? 1.f : value);
  float mag = std::fabs(v);
  if (mag <= dead_zone) return 0.f;
  float scaled = (mag - dead_zone) / (1.f - dead_zone);
  return v < 0.f ? -scaled : scaled;
}

struct InputSnapshot {
  std::uint32_t buttons = 0;
  float axes[kPadAxisCount] = {};
  int touch_count = 0;
  float touch_x = 0.f;  // normalised 0..1, last active pointer
  float touch_y = 0.f;
  float drag_dx = 0.f;  // accumulated since previous snapshot, normalised
  float drag_dy = 0.f;
  std::uint64_t touch_events = 0;
  std::uint64_t key_events = 0;
};

class InputState {
 public:
  // x/y normalised to 0..1 by Kotlin (raw pixels / view size).
  void onTouch(int action, int pointer_id, float x, float y,
               float /*pressure*/) {
    if (!std::isfinite(x) || !std::isfinite(y)) return;
    x = x < 0.f ? 0.f : (x > 1.f ? 1.f : x);
    y = y < 0.f ? 0.f : (y > 1.f ? 1.f : y);
    touch_events_.fetch_add(1, std::memory_order_relaxed);
    switch (action) {
      case kTouchDown:
      case kTouchPointerDown: {
        int count = touch_count_.load(std::memory_order_relaxed);
        if (count < 10) touch_count_.store(count + 1,
                                           std::memory_order_relaxed);
        if (primary_pointer_.load(std::memory_order_relaxed) < 0) {
          primary_pointer_.store(pointer_id, std::memory_order_relaxed);
          storeFloat(last_x_, x);
          storeFloat(last_y_, y);
        }
        storeFloat(touch_x_, x);
        storeFloat(touch_y_, y);
        break;
      }
      case kTouchMove: {
        storeFloat(touch_x_, x);
        storeFloat(touch_y_, y);
        if (pointer_id ==
            primary_pointer_.load(std::memory_order_relaxed)) {
          float dx = x - loadFloat(last_x_);
          float dy = y - loadFloat(last_y_);
          addFloat(drag_dx_, dx);
          addFloat(drag_dy_, dy);
          storeFloat(last_x_, x);
          storeFloat(last_y_, y);
        }
        break;
      }
      case kTouchUp:
      case kTouchPointerUp: {
        int count = touch_count_.load(std::memory_order_relaxed);
        touch_count_.store(count > 0 ? count - 1 : 0,
                           std::memory_order_relaxed);
        if (pointer_id ==
            primary_pointer_.load(std::memory_order_relaxed))
          primary_pointer_.store(-1, std::memory_order_relaxed);
        break;
      }
      case kTouchCancel:
        touch_count_.store(0, std::memory_order_relaxed);
        primary_pointer_.store(-1, std::memory_order_relaxed);
        break;
      default:
        break;
    }
  }

  // Returns the logical button bit that changed (0 if unmapped), so the
  // JNI layer can react (e.g. A button -> test tone) without re-mapping.
  std::uint32_t onKey(int key_code, int action) {
    std::uint32_t bit = buttonForKeyCode(key_code);
    if (bit == 0) return 0;
    key_events_.fetch_add(1, std::memory_order_relaxed);
    if (action == kKeyDown)
      buttons_.fetch_or(bit, std::memory_order_relaxed);
    else if (action == kKeyUp)
      buttons_.fetch_and(~bit, std::memory_order_relaxed);
    else
      return 0;
    return bit;
  }

  void onAxis(int axis_index, float value) {
    if (axis_index < 0 || axis_index >= kPadAxisCount) return;
    storeFloat(axes_[axis_index], sanitizeAxis(value));
  }

  void reset() {
    buttons_.store(0, std::memory_order_relaxed);
    touch_count_.store(0, std::memory_order_relaxed);
    primary_pointer_.store(-1, std::memory_order_relaxed);
    for (auto& axis : axes_) storeFloat(axis, 0.f);
    storeFloat(drag_dx_, 0.f);
    storeFloat(drag_dy_, 0.f);
  }

  // Non-consuming peeks for status reporting (snapshot() consumes the
  // drag deltas, so the overlay must not call it).
  std::uint32_t buttons() const {
    return buttons_.load(std::memory_order_relaxed);
  }
  int touchCount() const {
    return touch_count_.load(std::memory_order_relaxed);
  }
  float touchX() const { return loadFloat(touch_x_); }
  float touchY() const { return loadFloat(touch_y_); }
  std::uint64_t touchEvents() const {
    return touch_events_.load(std::memory_order_relaxed);
  }
  std::uint64_t keyEvents() const {
    return key_events_.load(std::memory_order_relaxed);
  }

  // Drag deltas are consumed by the snapshot (renderer applies them
  // once); everything else is level state.
  InputSnapshot snapshot() {
    InputSnapshot s;
    s.buttons = buttons_.load(std::memory_order_relaxed);
    for (int i = 0; i < kPadAxisCount; ++i)
      s.axes[i] = loadFloat(axes_[i]);
    s.touch_count = touch_count_.load(std::memory_order_relaxed);
    s.touch_x = loadFloat(touch_x_);
    s.touch_y = loadFloat(touch_y_);
    s.drag_dx = exchangeFloat(drag_dx_, 0.f);
    s.drag_dy = exchangeFloat(drag_dy_, 0.f);
    s.touch_events = touch_events_.load(std::memory_order_relaxed);
    s.key_events = key_events_.load(std::memory_order_relaxed);
    return s;
  }

 private:
  static void storeFloat(std::atomic<std::uint32_t>& slot, float v) {
    slot.store(std::bit_cast<std::uint32_t>(v), std::memory_order_relaxed);
  }
  static float loadFloat(const std::atomic<std::uint32_t>& slot) {
    return std::bit_cast<float>(slot.load(std::memory_order_relaxed));
  }
  static float exchangeFloat(std::atomic<std::uint32_t>& slot, float v) {
    return std::bit_cast<float>(
        slot.exchange(std::bit_cast<std::uint32_t>(v),
                      std::memory_order_relaxed));
  }
  static void addFloat(std::atomic<std::uint32_t>& slot, float delta) {
    std::uint32_t expected = slot.load(std::memory_order_relaxed);
    while (!slot.compare_exchange_weak(
        expected,
        std::bit_cast<std::uint32_t>(
            std::bit_cast<float>(expected) + delta),
        std::memory_order_relaxed)) {
      // compare_exchange_weak refreshed `expected`; retry with it.
    }
  }

  std::atomic<std::uint32_t> buttons_{0};
  std::atomic<std::uint32_t> axes_[kPadAxisCount]{};
  std::atomic<int> touch_count_{0};
  std::atomic<int> primary_pointer_{-1};
  std::atomic<std::uint32_t> touch_x_{0};
  std::atomic<std::uint32_t> touch_y_{0};
  std::atomic<std::uint32_t> last_x_{0};
  std::atomic<std::uint32_t> last_y_{0};
  std::atomic<std::uint32_t> drag_dx_{0};
  std::atomic<std::uint32_t> drag_dy_{0};
  std::atomic<std::uint64_t> touch_events_{0};
  std::atomic<std::uint64_t> key_events_{0};
};

}  // namespace gv::host
