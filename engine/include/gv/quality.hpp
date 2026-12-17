#pragma once
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>
namespace gv {
// LOD with hysteresis (never auto-Low quality: only mesh detail tiers).
struct LodSelector {
  float nearDist = 40.f, farDist = 90.f, hysteresis = 6.f;
  int current = 0;  // 0 high, 1 medium, 2 far
  int update(float dist) {
    current = std::clamp(current, 0, 2);
    if (!std::isfinite(dist)) return current;
    if (dist < 0) dist = 0;
    if (current == 0 && dist > nearDist + hysteresis) current = 1;
    else if (current == 1 && dist < nearDist - hysteresis) current = 0;
    else if (current == 1 && dist > farDist + hysteresis) current = 2;
    else if (current == 2 && dist < farDist - hysteresis) current = 1;
    return current;
  }
};
// Frustum-ish culling: distance + view-cone test (cheap, conservative).
inline bool visible(const Vec3& cam, const Vec3& forward, const Vec3& pos,
                    float radius, float maxDist) {
  if (!cam.isFinite() || !forward.isFinite() || !pos.isFinite())
    return false;
  radius = bounds::clampFinite(radius, 0.f, 1000000.f, 0.f);
  maxDist = bounds::clampFinite(maxDist, 0.f, 1000000.f, 0.f);
  Vec3 d{pos.x - cam.x, pos.y - cam.y, pos.z - cam.z};
  float dist = d.length();
  if (!std::isfinite(dist) || dist > maxDist + radius) return false;
  if (dist <= radius) return true;
  float cosang = (d.x * forward.x + d.y * forward.y + d.z * forward.z) /
                 (dist * std::max(0.0001f, forward.length()));
  return cosang > -0.35f;  // wide cone, avoids pop-in at screen edges
}
// Static batching key: group draw items by material/texture id.
// Bounded: returns false past group/item caps instead of growing forever.
// (Treat `groups` as read-only outside add() so the item count stays true.)
struct Batcher {
  std::unordered_map<uint32_t, std::vector<uint32_t>> groups;
  size_t total_ = 0;
  bool add(uint32_t materialId, uint32_t itemId) {
    if (total_ >= bounds::kMaxBatchItems) return false;
    auto it = groups.find(materialId);
    if (it == groups.end()) {
      if (groups.size() >= bounds::kMaxBatchGroups) return false;
      it = groups.emplace(materialId, std::vector<uint32_t>{}).first;
    }
    it->second.push_back(itemId);
    total_++;
    return true;
  }
  size_t drawCalls() const { return groups.size(); }
  size_t items() const { return total_; }
};
// Fixed-capacity particle pool (no per-frame allocation). Capacity is
// clamped to [1, kMaxParticles]: cap 0 previously crashed spawn (mod 0).
struct Particle { Vec3 pos, vel; float life = 0; };
struct ParticlePool {
  std::vector<Particle> pool;
  size_t cursor = 0;
  explicit ParticlePool(size_t cap = 1024)
      : pool(std::clamp(cap, size_t{1}, bounds::kMaxParticles)) {}
  void spawn(Vec3 p, Vec3 v, float life) {
    pool[cursor] = {p.sanitized(bounds::kMaxCoord), v.sanitized(1000.f),
                    bounds::clampFinite(life, 0.f, 60.f, 0.f)};
    cursor = (cursor + 1) % pool.size();
  }
  void update(float dt) {
    dt = bounds::sanitizeDt(dt, 1.f);  // bounded; pos/vel/life clamped too
    if (dt <= 0.f) return;
    for (auto& p : pool)
      if (p.life > 0) {
        p.life -= dt;
        p.pos = (p.pos + p.vel * dt).sanitized(bounds::kMaxCoord);
      }
  }
  size_t alive() const {
    size_t n = 0;
    for (auto& p : pool) if (p.life > 0) ++n;
    return n;
  }
};
}  // namespace gv
