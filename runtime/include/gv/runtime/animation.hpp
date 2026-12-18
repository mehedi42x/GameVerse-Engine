#pragma once
// Generic keyframe animation: scalar/Vec3/quaternion tracks, clips with
// per-target transforms and time markers, a player with crossfade, pose
// blending, and a joint hierarchy evaluated to world transforms. Targets
// are opaque ids -- what they mean is the caller's business.
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "gv/runtime/core.hpp"

namespace gv::runtime {

enum class LoopMode { Once, Loop, PingPong };
enum class Interpolation { Linear, Step };

// Maps a raw time to clip-local time under a loop mode. Returns the local
// time; `finished` is set for Once past the end.
float wrapTime(float time, float duration, LoopMode mode, bool* finished = nullptr);

template <typename T>
struct Keyframe {
  float time = 0;
  T value{};
};

template <typename T>
class Track {
 public:
  // Keys must be added in nondecreasing time order.
  Status addKey(float time, T value) {
    if (!isFinite(time) || time < 0)
      return fail(ErrorCode::InvalidArgument, "bad key time");
    if (!keys_.empty() && time < keys_.back().time)
      return fail(ErrorCode::InvalidArgument, "keys out of order");
    keys_.push_back({time, value});
    return {};
  }
  bool empty() const { return keys_.empty(); }
  std::size_t keyCount() const { return keys_.size(); }
  float duration() const { return keys_.empty() ? 0 : keys_.back().time; }
  void setInterpolation(Interpolation i) { interp_ = i; }

  std::optional<T> sample(float time) const {
    if (keys_.empty()) return std::nullopt;
    if (time <= keys_.front().time) return keys_.front().value;
    if (time >= keys_.back().time) return keys_.back().value;
    std::size_t hi = 1;
    while (hi < keys_.size() && keys_[hi].time < time) ++hi;
    if (hi >= keys_.size()) return keys_.back().value;
    const auto& a = keys_[hi - 1];
    const auto& b = keys_[hi];
    if (interp_ == Interpolation::Step || b.time <= a.time) return a.value;
    float t = (time - a.time) / (b.time - a.time);
    return blendValue(a.value, b.value, t);
  }

 private:
  static float blendValue(float a, float b, float t) { return lerp(a, b, t); }
  static Vec3 blendValue(Vec3 a, Vec3 b, float t) { return Vec3::lerp(a, b, t); }
  static Quat blendValue(Quat a, Quat b, float t) { return Quat::slerp(a, b, t); }
  std::vector<Keyframe<T>> keys_;
  Interpolation interp_ = Interpolation::Linear;
};

using ScalarTrack = Track<float>;
using Vec3Track = Track<Vec3>;
using QuatTrack = Track<Quat>;

struct NodeTrack {
  Vec3Track translation;
  QuatTrack rotation;
  Vec3Track scale;
  bool empty() const {
    return translation.empty() && rotation.empty() && scale.empty();
  }
};

struct ClipMarker {
  float time = 0;
  std::string name;
};

struct Clip {
  std::string name;
  float duration = 0;  // seconds; derived from tracks if left 0 at finalize
  std::map<std::uint32_t, NodeTrack> tracks;  // target id -> track
  std::vector<ClipMarker> markers;
  Status finalize();  // validates + derives duration, sorts markers
};

using Pose = std::map<std::uint32_t, Transform>;
Pose sampleClip(const Clip& clip, float time);
Pose blendPoses(const Pose& a, const Pose& b, float weightB);

struct MarkerEvent {
  std::string name;
  float time = 0;
};

class AnimationPlayer {
 public:
  void play(Clip clip, LoopMode mode = LoopMode::Loop, float speed = 1.f);
  // Crossfade from the current pose/clip to a new clip over `seconds`.
  void crossFade(Clip clip, float seconds, LoopMode mode = LoopMode::Loop,
                 float speed = 1.f);
  void pause() { playing_ = false; }
  void resume() { playing_ = true; }
  bool playing() const { return playing_; }
  bool finished() const { return finished_; }
  void seek(float time);
  float time() const { return time_; }
  void setSpeed(float speed) { speed_ = clampFinite(speed, -8.f, 8.f, 1.f); }
  bool hasClip() const { return current_.has_value(); }

  // Advance; returns markers crossed this update (current clip only).
  std::vector<MarkerEvent> update(float dt);
  Pose pose() const;

 private:
  std::optional<Clip> current_, previous_;
  LoopMode mode_ = LoopMode::Loop, prevMode_ = LoopMode::Loop;
  float time_ = 0, prevTime_ = 0, speed_ = 1;
  float fadeDuration_ = 0, fadeElapsed_ = 0;
  bool playing_ = false, finished_ = false;
};

// Joint hierarchy: parent must precede child (parent < index) or be -1,
// which makes cycles unrepresentable.
struct Joint {
  std::string name;
  std::int32_t parent = -1;
  Transform bindLocal{};
};
class Skeleton {
 public:
  static constexpr std::size_t kMaxJoints = 256;
  Status addJoint(Joint joint);
  std::size_t jointCount() const { return joints_.size(); }
  const std::vector<Joint>& joints() const { return joints_; }
  std::optional<std::size_t> findJoint(std::string_view name) const;
  // World transform per joint; pose entries (by joint index) override bind.
  std::vector<Transform> worldTransforms(const Pose& pose) const;

 private:
  std::vector<Joint> joints_;
};

}  // namespace gv::runtime
