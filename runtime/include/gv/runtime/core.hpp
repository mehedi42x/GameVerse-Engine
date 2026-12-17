#pragma once
// Core primitives for the generic native runtime: errors/results, small math
// types, hashing, a deterministic RNG, a fixed-step clock and a generational
// slot map. No application/game concepts live here (or anywhere in runtime/).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gv::runtime {

struct Version {
  std::uint16_t major = 0, minor = 0, patch = 0;
  auto operator<=>(const Version&) const = default;
};
inline constexpr Version kRuntimeVersion{0, 1, 0};

enum class ErrorCode {
  Ok = 0,
  InvalidArgument,
  OutOfRange,
  NotFound,
  AlreadyExists,
  CapacityExceeded,
  CorruptData,
  UnsupportedVersion,
  PermissionDenied,
  BudgetExceeded,
  Unavailable,
  InvalidState,
};

struct Error {
  ErrorCode code = ErrorCode::Ok;
  std::string message;
  bool ok() const { return code == ErrorCode::Ok; }
  static Error make(ErrorCode c, std::string msg) { return {c, std::move(msg)}; }
};

template <typename T>
class Result {
 public:
  Result(T value) : value_(std::move(value)) {}
  Result(Error error) : error_(std::move(error)) {}
  bool hasValue() const { return value_.has_value(); }
  explicit operator bool() const { return hasValue(); }
  const T& value() const& { return *value_; }
  T& value() & { return *value_; }
  T&& value() && { return std::move(*value_); }
  const Error& error() const { return error_; }

 private:
  std::optional<T> value_;
  Error error_{};
};

template <>
class Result<void> {
 public:
  Result() = default;
  Result(Error error) : error_(std::move(error)) {}
  bool hasValue() const { return error_.ok(); }
  explicit operator bool() const { return hasValue(); }
  const Error& error() const { return error_; }

 private:
  Error error_{};
};
using Status = Result<void>;

inline Status fail(ErrorCode code, std::string message) {
  return Status(Error::make(code, std::move(message)));
}
template <typename T>
Result<T> failAs(ErrorCode code, std::string message) {
  return Result<T>(Error::make(code, std::move(message)));
}

// --- scalar helpers -------------------------------------------------------
inline bool isFinite(float v) { return std::isfinite(v); }
inline float finiteOr(float v, float fallback) {
  return std::isfinite(v) ? v : fallback;
}
inline float clampFinite(float v, float lo, float hi, float fallback) {
  if (!std::isfinite(v)) return fallback;
  return std::clamp(v, lo, hi);
}
inline float lerp(float a, float b, float t) {
  return a + (b - a) * clampFinite(t, 0.f, 1.f, 0.f);
}

// --- math -----------------------------------------------------------------
struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(Vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  Vec3 operator/(float s) const {
    return s == 0.f ? Vec3{} : Vec3{x / s, y / s, z / s};
  }
  Vec3& operator+=(Vec3 o) { x += o.x; y += o.y; z += o.z; return *this; }
  Vec3& operator-=(Vec3 o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
  bool operator==(Vec3 o) const { return x == o.x && y == o.y && z == o.z; }
  float dot(Vec3 o) const { return x * o.x + y * o.y + z * o.z; }
  Vec3 cross(Vec3 o) const {
    return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
  }
  float length() const { return std::hypot(x, y, z); }
  float lengthSquared() const { return dot(*this); }
  Vec3 normalized() const {
    float l = length();
    return (std::isfinite(l) && l > 0.f) ? (*this) / l : Vec3{};
  }
  bool isFinite() const {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
  }
  Vec3 sanitized(float maxAbs) const { return sanitized(maxAbs, Vec3{}); }
  Vec3 sanitized(float maxAbs, Vec3 fallback) const {
    if (!isFinite()) return fallback;
    auto c = [&](float v) { return std::clamp(v, -maxAbs, maxAbs); };
    return {c(x), c(y), c(z)};
  }
  static Vec3 lerp(Vec3 a, Vec3 b, float t) {
    return {runtime::lerp(a.x, b.x, t), runtime::lerp(a.y, b.y, t),
            runtime::lerp(a.z, b.z, t)};
  }
  Vec3 componentMul(Vec3 o) const { return {x * o.x, y * o.y, z * o.z}; }
};

struct Quat {
  float x = 0, y = 0, z = 0, w = 1;
  static Quat identity() { return {}; }
  static Quat fromAxisAngle(Vec3 axis, float radians) {
    Vec3 a = axis.normalized();
    if (a.lengthSquared() == 0.f || !std::isfinite(radians)) return {};
    float half = radians * 0.5f;
    float s = std::sin(half);
    return Quat{a.x * s, a.y * s, a.z * s, std::cos(half)}.normalized();
  }
  float dot(Quat o) const { return x * o.x + y * o.y + z * o.z + w * o.w; }
  float length() const { return std::hypot(std::hypot(x, y), std::hypot(z, w)); }
  Quat normalized() const {
    float l = length();
    if (!std::isfinite(l) || l <= 0.f) return {};
    return {x / l, y / l, z / l, w / l};
  }
  Quat conjugate() const { return {-x, -y, -z, w}; }
  Quat operator*(Quat o) const {
    return Quat{w * o.x + x * o.w + y * o.z - z * o.y,
                w * o.y - x * o.z + y * o.w + z * o.x,
                w * o.z + x * o.y - y * o.x + z * o.w,
                w * o.w - x * o.x - y * o.y - z * o.z}
        .normalized();
  }
  Vec3 rotate(Vec3 v) const {
    Quat q = normalized();
    Vec3 u{q.x, q.y, q.z};
    return v + u.cross(u.cross(v) + v * q.w) * 2.f;
  }
  static Quat slerp(Quat a, Quat b, float t) {
    a = a.normalized();
    b = b.normalized();
    float d = a.dot(b);
    if (d < 0.f) { b = {-b.x, -b.y, -b.z, -b.w}; d = -d; }
    t = clampFinite(t, 0.f, 1.f, 0.f);
    if (d > 0.9995f) {
      return Quat{lerp(a.x, b.x, t), lerp(a.y, b.y, t), lerp(a.z, b.z, t),
                  lerp(a.w, b.w, t)}
          .normalized();
    }
    float theta = std::acos(std::clamp(d, -1.f, 1.f));
    float s = std::sin(theta);
    float wa = std::sin((1.f - t) * theta) / s;
    float wb = std::sin(t * theta) / s;
    return Quat{a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb,
                a.w * wa + b.w * wb}
        .normalized();
  }
};

struct Transform {
  Vec3 position{};
  Quat rotation{};
  Vec3 scale{1, 1, 1};
  static Transform identity() { return {}; }
  Transform compose(const Transform& local) const {
    Transform out;
    out.position = position + rotation.rotate(scale.componentMul(local.position));
    out.rotation = rotation * local.rotation;
    out.scale = scale.componentMul(local.scale);
    return out;
  }
  Vec3 apply(Vec3 p) const {
    return position + rotation.rotate(scale.componentMul(p));
  }
  static Transform blend(const Transform& a, const Transform& b, float t) {
    return {Vec3::lerp(a.position, b.position, t),
            Quat::slerp(a.rotation, b.rotation, t),
            Vec3::lerp(a.scale, b.scale, t)};
  }
};

// --- hashing --------------------------------------------------------------
inline std::uint64_t fnv1a64(std::span<const std::byte> data) {
  std::uint64_t h = 1469598103934665603ull;
  for (std::byte b : data) {
    h ^= static_cast<std::uint64_t>(std::to_integer<unsigned char>(b));
    h *= 1099511628211ull;
  }
  return h;
}
inline std::uint64_t fnv1a64(std::string_view s) {
  return fnv1a64(std::as_bytes(std::span<const char>(s.data(), s.size())));
}
inline std::uint32_t crc32(std::span<const std::byte> data) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::byte b : data) {
    crc ^= std::to_integer<unsigned char>(b);
    for (int i = 0; i < 8; ++i)
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
  }
  return crc ^ 0xFFFFFFFFu;
}

// Deterministic RNG (SplitMix64): same seed -> same sequence on every platform.
class Rng {
 public:
  explicit Rng(std::uint64_t seed = 0x9E3779B97F4A7C15ull) : state_(seed) {}
  std::uint64_t nextU64() {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  std::uint32_t nextU32() { return static_cast<std::uint32_t>(nextU64() >> 32); }
  float nextFloat() {  // [0,1)
    return static_cast<float>(nextU64() >> 40) * (1.f / 16777216.f);
  }
  float range(float lo, float hi) { return lo + (hi - lo) * nextFloat(); }
  std::uint32_t rangeU32(std::uint32_t lo, std::uint32_t hiInclusive) {
    if (hiInclusive <= lo) return lo;
    return lo + nextU32() % (hiInclusive - lo + 1);
  }

 private:
  std::uint64_t state_;
};

// Fixed-step simulation clock: converts variable frame dt into a bounded
// number of fixed steps; excess time is dropped (and accounted), never
// allowed to spiral.
class FixedStepClock {
 public:
  explicit FixedStepClock(double stepSeconds = 1.0 / 60.0, int maxSteps = 5)
      : step_(stepSeconds > 0 && std::isfinite(stepSeconds) ? stepSeconds
                                                            : 1.0 / 60.0),
        maxSteps_(std::clamp(maxSteps, 1, 240)) {}
  int advance(double frameDt) {
    if (!std::isfinite(frameDt) || frameDt <= 0) return 0;
    accumulator_ += std::min(frameDt, 1.0);
    int steps = static_cast<int>(accumulator_ / step_);
    if (steps > maxSteps_) {
      dropped_ += accumulator_ - maxSteps_ * step_;
      steps = maxSteps_;
      accumulator_ = 0;
    } else {
      accumulator_ -= steps * step_;
    }
    totalSteps_ += static_cast<std::uint64_t>(steps);
    return steps;
  }
  double stepSeconds() const { return step_; }
  double alpha() const { return accumulator_ / step_; }  // interpolation [0,1)
  double droppedSeconds() const { return dropped_; }
  std::uint64_t totalSteps() const { return totalSteps_; }
  double simulatedSeconds() const {
    return static_cast<double>(totalSteps_) * step_;
  }
  void reset() { accumulator_ = dropped_ = 0; totalSteps_ = 0; }

 private:
  double step_;
  int maxSteps_;
  double accumulator_ = 0, dropped_ = 0;
  std::uint64_t totalSteps_ = 0;
};

// Generational handle: stale handles are detectable after slot reuse.
struct Handle {
  static constexpr std::uint32_t kInvalid = 0xFFFFFFFFu;
  std::uint32_t index = kInvalid;
  std::uint32_t generation = 0;
  bool valid() const { return index != kInvalid; }
  bool operator==(const Handle&) const = default;
};

template <typename T>
class SlotMap {
 public:
  Handle insert(T value) {
    std::uint32_t idx;
    if (!free_.empty()) {
      idx = free_.back();
      free_.pop_back();
      slots_[idx] = std::move(value);
    } else {
      idx = static_cast<std::uint32_t>(slots_.size());
      slots_.push_back(std::move(value));
      generations_.push_back(1);
    }
    ++size_;
    return {idx, generations_[idx]};
  }
  T* get(Handle h) {
    return const_cast<T*>(static_cast<const SlotMap*>(this)->get(h));
  }
  const T* get(Handle h) const {
    if (!h.valid() || h.index >= slots_.size() ||
        generations_[h.index] != h.generation || !slots_[h.index])
      return nullptr;
    return &*slots_[h.index];
  }
  bool remove(Handle h) {
    if (!get(h)) return false;
    slots_[h.index].reset();
    if (++generations_[h.index] == 0) generations_[h.index] = 1;
    free_.push_back(h.index);
    --size_;
    return true;
  }
  std::size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  template <typename F>
  void forEach(F&& fn) {
    for (std::uint32_t i = 0; i < slots_.size(); ++i)
      if (slots_[i]) fn(Handle{i, generations_[i]}, *slots_[i]);
  }

 private:
  std::vector<std::optional<T>> slots_;
  std::vector<std::uint32_t> generations_;
  std::vector<std::uint32_t> free_;
  std::size_t size_ = 0;
};

}  // namespace gv::runtime
