#pragma once
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
namespace gv {
struct AABB {
  Vec3 min, max;
  bool overlaps(const AABB& o) const {
    return min.x < o.max.x && max.x > o.min.x && min.y < o.max.y &&
           max.y > o.min.y && min.z < o.max.z && max.z > o.min.z;
  }
};
inline AABB boxAABB(Vec3 c, Vec3 s) {
  c = c.sanitized(bounds::kMaxCoord);
  s = s.sanitized(bounds::kMaxObjectSize);
  if (s.x < 0) s.x = 0;
  if (s.y < 0) s.y = 0;
  if (s.z < 0) s.z = 0;
  return {{c.x - s.x / 2, c.y - s.y / 2, c.z - s.z / 2},
          {c.x + s.x / 2, c.y + s.y / 2, c.z + s.z / 2}};
}
struct Character {
  Vec3 pos, vel;
  float half = 0.35f, height = 1.8f;
  bool grounded = false;
  AABB aabb() const {
    return {{pos.x - half, pos.y, pos.z - half},
            {pos.x + half, pos.y + height, pos.z + half}};
  }
};
// Protected character controller: walk 4.2 sprint 6 jump 1.20m (matches live game).
// Hardened: dt/velocity/position are sanitized and substeps + solids are
// capped, so hostile state (NaN, dt=1e30, fall speed 1e9) can neither UB
// in an int cast nor turn one step into an unbounded loop.
class CharacterController {
 public:
  static constexpr float WALK = 4.2f, SPRINT = 6.f, GRAVITY = 18.f, JUMP = 6.57f;
  static constexpr int kMaxSubsteps = 32;
  static void step(Character& c, Vec3 wish, bool sprint, bool jump, float dt,
                   const std::vector<AABB>& solids) {
    dt = bounds::sanitizeDt(dt);
    if (dt <= 0.f) return;
    c.pos = c.pos.sanitized(bounds::kMaxCoord);
    c.half = bounds::clampFinite(c.half, 0.05f, 2.f, 0.35f);
    c.height = bounds::clampFinite(c.height, 0.1f, 5.f, 1.8f);
    wish.y = 0;
    float sp = sprint ? SPRINT : WALK;
    Vec3 v = wish.sanitized(1.f).normalized() * sp;
    c.vel.x = v.x;
    c.vel.z = v.z;
    c.vel.y = bounds::clampFinite(c.vel.y, -bounds::kMaxFallSpeed,
                                  bounds::kMaxRiseSpeed, 0.f);
    if (jump && c.grounded) { c.vel.y = JUMP; c.grounded = false; }
    c.vel.y = std::max(c.vel.y - GRAVITY * dt, -bounds::kMaxFallSpeed);
    double fastest = std::max({std::abs(c.vel.x), std::abs(c.vel.y),
                               std::abs(c.vel.z)});
    int steps = static_cast<int>(std::ceil(fastest * dt / 0.1));
    steps = std::clamp(steps, 1, kMaxSubsteps);
    float sdt = dt / steps;
    const std::size_t n_solids =
        std::min(solids.size(), bounds::kMaxSolidsPerStep);
    c.grounded = false;
    for (int i = 0; i < steps; i++) {
      c.pos.x += c.vel.x * sdt;
      for (std::size_t k = 0; k < n_solids; k++) {
        const AABB& s = solids[k];
        if (c.aabb().overlaps(s)) {
          c.pos.x = c.vel.x > 0 ? s.min.x - c.half - 0.001f
                                : s.max.x + c.half + 0.001f;
          c.vel.x = 0;
        }
      }
      c.pos.z += c.vel.z * sdt;
      for (std::size_t k = 0; k < n_solids; k++) {
        const AABB& s = solids[k];
        if (c.aabb().overlaps(s)) {
          c.pos.z = c.vel.z > 0 ? s.min.z - c.half - 0.001f
                                : s.max.z + c.half + 0.001f;
          c.vel.z = 0;
        }
      }
      c.pos.y += c.vel.y * sdt;
      for (std::size_t k = 0; k < n_solids; k++) {
        const AABB& s = solids[k];
        if (c.aabb().overlaps(s)) {
          if (c.vel.y <= 0) { c.pos.y = s.max.y; c.grounded = true; }
          else c.pos.y = s.min.y - c.height - 0.001f;
          c.vel.y = 0;
        }
      }
    }
    c.pos = c.pos.sanitized(bounds::kMaxCoord);
    if (c.pos.y <= 0) {
      c.pos.y = 0;
      if (c.vel.y < 0) c.vel.y = 0;
      c.grounded = true;
    }
  }
};
}  // namespace gv
