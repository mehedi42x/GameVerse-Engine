#pragma once
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>
namespace gv {
// Animation state machine (protected Boy/Girl states)
enum class AnimState { Idle, Walk, Run, Jump, Fall, Sit, Lie };
class Animation {
  AnimState s_ = AnimState::Idle;
  float t_ = 0;

 public:
  AnimState state() const { return s_; }
  float time() const { return t_; }
  void update(float speed, bool grounded, float vy, bool sit = false,
              bool lie = false, float dt = 0.016f) {
    speed = bounds::finiteOr(speed, 0.f);
    vy = bounds::finiteOr(vy, 0.f);
    AnimState n = lie ? AnimState::Lie
                  : sit ? AnimState::Sit
                  : !grounded ? (vy > 0 ? AnimState::Jump : AnimState::Fall)
                  : speed > 5 ? AnimState::Run
                  : speed > 0.2f ? AnimState::Walk
                                 : AnimState::Idle;
    if (n != s_) { s_ = n; t_ = 0; }
    else t_ = std::min(t_ + bounds::sanitizeDt(dt, 1.f), 3600.f);
  }
  float blend() const { return std::min(1.f, t_ / 0.18f); }
};
// Orbit camera, settings zoom percent (100%=5m), follow default off handled by app
struct OrbitCamera {
  Vec3 target;
  float yaw = 0, pitch = 0.35f, distance = 5.f;
  void setZoomPercent(float p) {
    distance = 5.f * 100.f / bounds::clampFinite(p, 50.f, 200.f, 100.f);
  }
  Vec3 position() const {
    float y = bounds::finiteOr(yaw, 0.f);
    float p = bounds::clampFinite(pitch, -1.45f, 1.45f, 0.35f);
    float d = bounds::clampFinite(distance, 0.5f, 50.f, 5.f);
    Vec3 t = target.sanitized(bounds::kMaxCoord);
    float cp = std::cos(p);
    return {t.x + std::sin(y) * cp * d, t.y + std::sin(p) * d,
            t.z + std::cos(y) * cp * d};
  }
  Vec3 forward() const {
    float y = bounds::finiteOr(yaw, 0.f);
    return Vec3{-std::sin(y), 0, -std::cos(y)}.normalized();
  }
};
// Input abstraction
struct InputState {
  float moveX = 0, moveZ = 0, camDX = 0, camDY = 0;
  bool jump = false, sprint = false, sit = false, lie = false;
};
// Audio interface (platform impl pending)
class IAudio {
 public:
  virtual ~IAudio() = default;
  virtual void play(const std::string& id, float volume) = 0;
  virtual void setMasterVolume(float) = 0;
};
class NullAudio : public IAudio {
 public:
  int played = 0;
  float vol = 1;
  void play(const std::string&, float) override {
    if (played < INT_MAX) played++;
  }
  void setMasterVolume(float v) override {
    vol = bounds::clampFinite(v, 0.f, 1.f, vol);
  }
};
// Asset manager: cache + refcount + budget eviction (metadata level).
// Hardened: byte accounting is overflow-safe (bytes > budget rejected
// outright; used_ <= budget_ invariant), id/kind/count/refs are capped.
struct AssetInfo {
  std::string id, kind;
  size_t bytes = 0;
  int refs = 0;
};
class AssetManager {
  std::unordered_map<std::string, AssetInfo> cache_;
  size_t budget_, used_ = 0;

 public:
  explicit AssetManager(size_t budget = 64u << 20) : budget_(budget) {}
  bool acquire(const std::string& id, const std::string& kind, size_t bytes) {
    if (id.empty() || id.size() > bounds::kMaxAssetIdBytes ||
        kind.size() > 32 || bytes > budget_)
      return false;
    auto it = cache_.find(id);
    if (it != cache_.end()) {
      if (it->second.refs >= INT_MAX) return false;
      it->second.refs++;
      return true;
    }
    auto evictUnreferenced = [&] {
      for (auto i = cache_.begin(); i != cache_.end();) {
        if (i->second.refs == 0) {
          used_ -= i->second.bytes;
          i = cache_.erase(i);
        } else ++i;
      }
    };
    if (bytes > budget_ - used_ || cache_.size() >= bounds::kMaxAssets)
      evictUnreferenced();
    if (bytes > budget_ - used_ || cache_.size() >= bounds::kMaxAssets)
      return false;
    cache_[id] = {id, kind, bytes, 1};
    used_ += bytes;
    return true;
  }
  void release(const std::string& id) {
    auto it = cache_.find(id);
    if (it != cache_.end() && it->second.refs > 0) it->second.refs--;
  }
  size_t used() const { return used_; }
  size_t count() const { return cache_.size(); }
};
// Profiling: distinct names capped so untrusted labels cannot grow the
// maps without bound; names truncated.
class Profiler {
  std::unordered_map<std::string, double> tot_;
  std::unordered_map<std::string, long long> cnt_;

 public:
  struct Scope {
    Profiler& p;
    std::string n;
    std::chrono::steady_clock::time_point t0;
    Scope(Profiler& p_, const std::string& n_)
        : p(p_), n(n_.substr(0, 64)), t0(std::chrono::steady_clock::now()) {}
    ~Scope() {
      if (!p.tot_.count(n) && p.tot_.size() >= bounds::kMaxProfilerNames)
        return;
      double ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
      p.tot_[n] += ms;
      p.cnt_[n]++;
    }
  };
  double avgMs(const std::string& n) const {
    auto i = tot_.find(n.substr(0, 64));
    if (i == tot_.end()) return 0;
    long long c = cnt_.at(i->first);
    return c > 0 ? i->second / c : 0;
  }
  long long samples(const std::string& n) const {
    auto i = cnt_.find(n.substr(0, 64));
    return i == cnt_.end() ? 0 : i->second;
  }
};
}  // namespace gv
