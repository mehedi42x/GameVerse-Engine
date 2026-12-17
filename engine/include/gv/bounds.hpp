#pragma once
// Engine bounds & resource limits (Security Phase 5, Tasks 037-044).
// Every value that crosses a trust boundary (scene package, developer
// script, network state, asset manifest) must pass through helpers here
// before it sizes an allocation, indexes memory, or drives a loop.
// Rules: reject or clamp -- never let NaN/inf/huge values reach an int
// cast, an allocation size, or a loop bound (all are UB / DoS vectors).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace gv::bounds {

// Hard ceilings. Sized generously above shipped content (large shipped scenes
// ~1,400 platforms, FarmVerse scene JSON ~350 KiB) so legitimate games
// never hit them, while a hostile package cannot exhaust memory/CPU.
inline constexpr std::size_t kMaxEntities = 65536;
inline constexpr std::size_t kMaxSceneBytes = 4u << 20;      // 4 MiB JSON
inline constexpr std::size_t kMaxSceneArrayItems = 32768;    // per array
inline constexpr std::size_t kMaxSolidsPerStep = 65536;
inline constexpr float kMaxCoord = 10000.f;                  // world units
inline constexpr float kMaxObjectSize = 1000.f;
inline constexpr int kMaxRenderDim = 4096;
inline constexpr std::size_t kMaxRenderPixels = 1920u * 1080u * 2u;
inline constexpr std::size_t kMaxDrawQueue = 65536;
inline constexpr std::size_t kMaxParticles = 65536;
inline constexpr std::size_t kMaxBatchItems = 262144;
inline constexpr std::size_t kMaxBatchGroups = 4096;
inline constexpr std::size_t kMaxAssets = 4096;
inline constexpr std::size_t kMaxAssetIdBytes = 128;
inline constexpr std::size_t kMaxProfilerNames = 256;
inline constexpr float kMaxFallSpeed = 50.f;   // m/s, terminal velocity
inline constexpr float kMaxRiseSpeed = 20.f;
inline constexpr float kMaxFrameDt = 1.f / 20.f;  // physics step ceiling

// Overflow-checked arithmetic for sizes/offsets from untrusted input.
template <typename T>
constexpr bool checkedAdd(T a, T b, T& out) {
  if (b > std::numeric_limits<T>::max() - a) return false;
  out = static_cast<T>(a + b);
  return true;
}
template <typename T>
constexpr bool checkedMul(T a, T b, T& out) {
  if (a != 0 && b > std::numeric_limits<T>::max() / a) return false;
  out = static_cast<T>(a * b);
  return true;
}

// True iff [offset, offset+len) lies inside a buffer of `total` bytes.
// The subtraction form cannot overflow, unlike offset+len<=total.
constexpr bool checkedSlice(std::size_t total, std::size_t offset,
                            std::size_t len) {
  return offset <= total && len <= total - offset;
}

inline float finiteOr(float v, float fallback) {
  return std::isfinite(v) ? v : fallback;
}
// NaN/inf -> fallback; otherwise clamp into [lo, hi].
inline float clampFinite(float v, float lo, float hi, float fallback) {
  if (!std::isfinite(v)) return fallback;
  return v < lo ? lo : (v > hi ? hi : v);
}
inline float clampCoord(float v) {
  return clampFinite(v, -kMaxCoord, kMaxCoord, 0.f);
}
// Frame dt: NaN/negative/zero -> 0 (no step); huge -> ceiling. A hostile
// or stalled frame can never teleport physics or explode substep counts.
inline float sanitizeDt(float dt, float max_dt = kMaxFrameDt) {
  if (!std::isfinite(dt) || dt <= 0.f) return 0.f;
  return dt > max_dt ? max_dt : dt;
}

// Bounded resource counter (entities, draw calls, host calls, bytes...).
// acquire() is all-or-nothing; release() reports over-release instead of
// silently masking a double-free/double-release bug.
class Quota {
 public:
  explicit Quota(std::size_t cap) : cap_(cap) {}
  bool acquire(std::size_t n = 1) {
    if (n > cap_ - used_) return false;  // used_ <= cap_ invariant
    used_ += n;
    if (used_ > peak_) peak_ = used_;
    return true;
  }
  bool release(std::size_t n = 1) {
    if (n > used_) return false;
    used_ -= n;
    return true;
  }
  std::size_t used() const { return used_; }
  std::size_t cap() const { return cap_; }
  std::size_t peak() const { return peak_; }
  bool full() const { return used_ >= cap_; }

 private:
  std::size_t cap_, used_ = 0, peak_ = 0;
};

}  // namespace gv::bounds
