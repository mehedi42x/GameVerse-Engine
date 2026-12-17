#include "gv/runtime/animation.hpp"

#include <algorithm>
#include <cmath>

namespace gv::runtime {

float wrapTime(float time, float duration, LoopMode mode, bool* finished) {
  if (finished) *finished = false;
  if (!isFinite(time)) return 0;
  if (!isFinite(duration) || duration <= 0) return 0;
  switch (mode) {
    case LoopMode::Once:
      if (time >= duration && finished) *finished = true;
      return clampFinite(time, 0.f, duration, 0.f);
    case LoopMode::Loop: {
      float t = std::fmod(time, duration);
      return t < 0 ? t + duration : t;
    }
    case LoopMode::PingPong: {
      float period = duration * 2.f;
      float t = std::fmod(time, period);
      if (t < 0) t += period;
      return t <= duration ? t : period - t;
    }
  }
  return 0;
}

Status Clip::finalize() {
  float derived = 0;
  for (auto& [target, track] : tracks) {
    (void)target;
    derived = std::max({derived, track.translation.duration(),
                        track.rotation.duration(), track.scale.duration()});
  }
  if (duration <= 0 || !isFinite(duration)) duration = derived;
  if (duration < 0 || !isFinite(duration))
    return fail(ErrorCode::InvalidArgument, "bad clip duration");
  for (const auto& marker : markers)
    if (!isFinite(marker.time) || marker.time < 0 || marker.time > duration)
      return fail(ErrorCode::InvalidArgument, "marker outside clip");
  std::sort(markers.begin(), markers.end(),
            [](const ClipMarker& a, const ClipMarker& b) {
              return a.time < b.time;
            });
  return {};
}

Pose sampleClip(const Clip& clip, float time) {
  Pose pose;
  float t = clampFinite(time, 0.f, std::max(clip.duration, 0.f), 0.f);
  for (const auto& [target, track] : clip.tracks) {
    if (track.empty()) continue;
    Transform tr;
    if (auto v = track.translation.sample(t)) tr.position = *v;
    if (auto v = track.rotation.sample(t)) tr.rotation = *v;
    if (auto v = track.scale.sample(t)) tr.scale = *v;
    pose[target] = tr;
  }
  return pose;
}

Pose blendPoses(const Pose& a, const Pose& b, float weightB) {
  float w = clampFinite(weightB, 0.f, 1.f, 0.f);
  Pose out = a;
  for (const auto& [target, tr] : b) {
    auto it = out.find(target);
    out[target] = it == out.end()
                      ? Transform::blend(Transform::identity(), tr, w)
                      : Transform::blend(it->second, tr, w);
  }
  if (w < 1.f) {
    // Targets only in `a` fade towards identity.
    for (auto& [target, tr] : out)
      if (!b.contains(target))
        tr = Transform::blend(tr, Transform::identity(), w);
  }
  return out;
}

void AnimationPlayer::play(Clip clip, LoopMode mode, float speed) {
  clip.finalize();
  current_ = std::move(clip);
  previous_.reset();
  mode_ = mode;
  time_ = 0;
  fadeDuration_ = fadeElapsed_ = 0;
  finished_ = false;
  playing_ = true;
  setSpeed(speed);
}

void AnimationPlayer::crossFade(Clip clip, float seconds, LoopMode mode,
                                float speed) {
  if (!current_ || !isFinite(seconds) || seconds <= 0.f) {
    play(std::move(clip), mode, speed);
    return;
  }
  clip.finalize();
  previous_ = current_;
  prevMode_ = mode_;
  prevTime_ = time_;
  current_ = std::move(clip);
  mode_ = mode;
  time_ = 0;
  fadeDuration_ = seconds;
  fadeElapsed_ = 0;
  finished_ = false;
  playing_ = true;
  setSpeed(speed);
}

void AnimationPlayer::seek(float time) {
  if (!current_) return;
  time_ = wrapTime(time, current_->duration, mode_, &finished_);
}

std::vector<MarkerEvent> AnimationPlayer::update(float rawDt) {
  std::vector<MarkerEvent> events;
  float dt = clampFinite(rawDt, 0.f, 1.f, 0.f);
  if (!playing_ || !current_ || dt == 0.f) return events;
  if (previous_) {
    prevTime_ = wrapTime(prevTime_ + dt * speed_, previous_->duration,
                         prevMode_);
    fadeElapsed_ += dt;
    if (fadeElapsed_ >= fadeDuration_) previous_.reset();
  }
  float before = time_;
  float rawAfter = before + dt * speed_;
  bool done = false;
  time_ = wrapTime(rawAfter, current_->duration, mode_, &done);
  if (done) {
    finished_ = true;
    playing_ = false;
  }
  // Markers crossed in (before, rawAfter], handling loop wrap once.
  float duration = current_->duration;
  for (const auto& marker : current_->markers) {
    bool crossed = false;
    if (speed_ >= 0) {
      if (mode_ == LoopMode::Loop && rawAfter >= duration && duration > 0)
        crossed = marker.time > before || marker.time <= time_;
      else
        crossed = marker.time > before && marker.time <= rawAfter;
    } else {
      crossed = marker.time < before && marker.time >= rawAfter;
    }
    if (crossed) events.push_back({marker.name, marker.time});
  }
  return events;
}

Pose AnimationPlayer::pose() const {
  if (!current_) return {};
  Pose pose = sampleClip(*current_, time_);
  if (previous_ && fadeDuration_ > 0) {
    float w = clampFinite(fadeElapsed_ / fadeDuration_, 0.f, 1.f, 1.f);
    pose = blendPoses(sampleClip(*previous_, prevTime_), pose, w);
  }
  return pose;
}

Status Skeleton::addJoint(Joint joint) {
  if (joints_.size() >= kMaxJoints)
    return fail(ErrorCode::CapacityExceeded, "too many joints");
  if (joint.parent < -1 ||
      joint.parent >= static_cast<std::int32_t>(joints_.size()))
    return fail(ErrorCode::InvalidArgument,
                "parent must precede child (or be -1)");
  if (!joint.name.empty() && findJoint(joint.name))
    return fail(ErrorCode::AlreadyExists, "duplicate joint name");
  joints_.push_back(std::move(joint));
  return {};
}

std::optional<std::size_t> Skeleton::findJoint(std::string_view name) const {
  for (std::size_t i = 0; i < joints_.size(); ++i)
    if (joints_[i].name == name) return i;
  return std::nullopt;
}

std::vector<Transform> Skeleton::worldTransforms(const Pose& pose) const {
  std::vector<Transform> out;
  out.reserve(joints_.size());
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    Transform local = joints_[i].bindLocal;
    auto it = pose.find(static_cast<std::uint32_t>(i));
    if (it != pose.end()) local = it->second;
    if (joints_[i].parent < 0)
      out.push_back(local);
    else
      out.push_back(out[static_cast<std::size_t>(joints_[i].parent)].compose(local));
  }
  return out;
}

}  // namespace gv::runtime
