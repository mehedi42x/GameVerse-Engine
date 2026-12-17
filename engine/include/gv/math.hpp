#pragma once
#include <cmath>
namespace gv {
struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  bool isFinite() const {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
  }
  // hypot avoids overflow to inf for large-but-finite components.
  float length() const { return std::hypot(x, y, z); }
  Vec3 normalized() const {
    float l = length();
    if (!std::isfinite(l) || l <= 0.f) return {};
    return {x / l, y / l, z / l};
  }
  // Replace non-finite components with 0 and clamp per axis: the
  // sanitizer for positions/velocities arriving from untrusted state.
  Vec3 sanitized(float max_abs) const {
    auto c = [&](float v) {
      if (!std::isfinite(v)) return 0.f;
      return v < -max_abs ? -max_abs : (v > max_abs ? max_abs : v);
    };
    return {c(x), c(y), c(z)};
  }
};
}  // namespace gv
