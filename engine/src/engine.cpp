#include "gv/engine.hpp"
#include "gv/bounds.hpp"
#include <algorithm>
namespace gv {
// Sanitized step: hostile dt/input/state can neither NaN-poison the
// player nor teleport it (dt ceiling, input clamp, terminal velocity,
// world-coordinate clamp). Legit 60 Hz play is unchanged.
void Physics::step(Body& b, float dt) {
  dt = bounds::sanitizeDt(dt);
  if (dt <= 0.f) return;
  b.pos = b.pos.sanitized(bounds::kMaxCoord);
  b.vel.x = bounds::clampFinite(b.vel.x, -bounds::kMaxFallSpeed,
                                bounds::kMaxFallSpeed, 0.f);
  b.vel.z = bounds::clampFinite(b.vel.z, -bounds::kMaxFallSpeed,
                                bounds::kMaxFallSpeed, 0.f);
  b.vel.y = bounds::clampFinite(b.vel.y, -bounds::kMaxFallSpeed,
                                bounds::kMaxRiseSpeed, 0.f);
  b.vel.y = std::max(b.vel.y - 18.f * dt, -bounds::kMaxFallSpeed);
  b.pos = (b.pos + b.vel * dt).sanitized(bounds::kMaxCoord);
  if (b.pos.y <= 0) { b.pos.y = 0; b.vel.y = 0; b.grounded = true; }
}
void Engine::tick(float dt, const Input& in) {
  dt = bounds::sanitizeDt(dt, 1.f / 30.f);
  if (dt <= 0.f) return;
  Vec3 wish{bounds::clampFinite(in.moveX, -1.f, 1.f, 0.f), 0,
            bounds::clampFinite(in.moveZ, -1.f, 1.f, 0.f)};
  Vec3 d = wish.normalized() * 4.2f;
  player.vel.x = d.x;
  player.vel.z = d.z;
  if (in.jump && player.grounded) {
    player.vel.y = 6.57f;
    player.grounded = false;
  }
  Physics::step(player, dt);
}
}  // namespace gv
