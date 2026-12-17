#include "gv/runtime/audio.hpp"

#include <algorithm>
#include <cmath>

namespace gv::runtime {

Result<std::uint32_t> NullAudioBackend::createBuffer(
    AudioFormat, std::span<const std::int16_t>) {
  if (!available_)
    return failAs<std::uint32_t>(ErrorCode::Unavailable, "audio unavailable");
  ++buffersCreated;
  return nextId_++;
}
void NullAudioBackend::destroyBuffer(std::uint32_t) { ++buffersDestroyed; }
Result<std::uint32_t> NullAudioBackend::startVoice(
    const BackendVoiceParams& p) {
  if (!available_)
    return failAs<std::uint32_t>(ErrorCode::Unavailable, "audio unavailable");
  ++voicesStarted;
  lastGain = p.gain;
  lastPan = p.pan;
  lastPitch = p.pitch;
  return nextId_++;
}
void NullAudioBackend::stopVoice(std::uint32_t) { ++voicesStopped; }
void NullAudioBackend::updateVoice(std::uint32_t, float gain, float pan,
                                   float pitch) {
  ++voiceUpdates;
  lastGain = gain;
  lastPan = pan;
  lastPitch = pitch;
}

float distanceGain(AttenuationModel model, float distance, float minDistance,
                   float maxDistance) {
  float d = clampFinite(distance, 0.f, 1e6f, 0.f);
  float mn = clampFinite(minDistance, 0.01f, 1e6f, 1.f);
  float mx = clampFinite(maxDistance, mn + 0.01f, 1e6f, mn + 1.f);
  switch (model) {
    case AttenuationModel::None:
      return 1.f;
    case AttenuationModel::Linear:
      if (d <= mn) return 1.f;
      if (d >= mx) return 0.f;
      return 1.f - (d - mn) / (mx - mn);
    case AttenuationModel::Inverse:
      return d <= mn ? 1.f : mn / (mn + (d - mn) * (mn / (mx - mn)) * 4.f);
    case AttenuationModel::Exponential: {
      if (d <= mn) return 1.f;
      float t = (d - mn) / (mx - mn);
      return std::exp(-4.f * t);
    }
  }
  return 1.f;
}

float computePan(Vec3 listenerPos, Vec3 listenerForward, Vec3 sourcePos) {
  Vec3 toSource = (sourcePos - listenerPos).normalized();
  Vec3 fwd = listenerForward.normalized();
  if (toSource.lengthSquared() == 0.f || fwd.lengthSquared() == 0.f) return 0;
  Vec3 right = fwd.cross(Vec3{0, 1, 0}).normalized();
  if (right.lengthSquared() == 0.f) return 0;
  return clampFinite(toSource.dot(right), -1.f, 1.f, 0.f);
}

std::size_t mixPcm16ToStereo(std::span<const std::int16_t> pcm,
                             AudioFormat format, float gain, float pan,
                             std::span<float> outStereo,
                             std::size_t outFrame) {
  if (!format.valid()) return 0;
  float g = clampFinite(gain, 0.f, 4.f, 0.f);
  float p = clampFinite(pan, -1.f, 1.f, 0.f);
  // Constant-power pan law.
  float angle = (p + 1.f) * 0.25f * 3.14159265358979f;
  float gainL = g * std::cos(angle), gainR = g * std::sin(angle);
  std::size_t frames = pcm.size() / format.channels;
  std::size_t outFrames = outStereo.size() / 2;
  std::size_t n = 0;
  for (; n < frames && outFrame + n < outFrames; ++n) {
    float l, r;
    if (format.channels == 1) {
      float s = pcm[n] / 32768.f;
      l = s * gainL;
      r = s * gainR;
    } else {
      l = pcm[2 * n] / 32768.f * gainL * 1.41421356f;
      r = pcm[2 * n + 1] / 32768.f * gainR * 1.41421356f;
    }
    float& ol = outStereo[2 * (outFrame + n)];
    float& orr = outStereo[2 * (outFrame + n) + 1];
    ol = clampFinite(ol + l, -1.f, 1.f, 0.f);
    orr = clampFinite(orr + r, -1.f, 1.f, 0.f);
  }
  return n;
}

Result<BufferId> AudioEngine::loadBuffer(AudioFormat format,
                                         std::span<const std::int16_t> pcm) {
  if (!format.valid() || pcm.empty() || pcm.size() % format.channels != 0)
    return failAs<BufferId>(ErrorCode::InvalidArgument, "bad audio buffer");
  auto backendId = backend_.createBuffer(format, pcm);
  if (!backendId) return Result<BufferId>(backendId.error());
  double frames = static_cast<double>(pcm.size() / format.channels);
  return buffers_.insert(
      {backendId.value(), frames / format.sampleRate});
}

bool AudioEngine::unloadBuffer(BufferId id) {
  BufferInfo* info = buffers_.get(id);
  if (!info) return false;
  std::vector<VoiceId> doomed;
  voices_.forEach([&](VoiceId vid, Voice& v) {
    if (v.buffer == id) doomed.push_back(vid);
  });
  for (VoiceId vid : doomed) stop(vid);
  backend_.destroyBuffer(info->backendId);
  return buffers_.remove(id);
}

float AudioEngine::computeGain(const Voice& v, Vec3 listenerPos,
                               Vec3 listenerForward, float& panOut) const {
  float gain = clampFinite(v.params.gain, 0.f, 4.f, 0.f) *
               busGain(v.params.bus) * v.fade;
  panOut = clampFinite(v.params.pan, -1.f, 1.f, 0.f);
  if (v.params.position) {
    float d = (*v.params.position - listenerPos).length();
    gain *= distanceGain(v.params.attenuation, d, v.params.minDistance,
                         v.params.maxDistance);
    panOut = computePan(listenerPos, listenerForward, *v.params.position);
  }
  return gain;
}

void AudioEngine::pushVoice(Voice& v, Vec3 listenerPos, Vec3 listenerForward) {
  float pan = 0;
  v.effectiveGain = computeGain(v, listenerPos, listenerForward, pan);
  backend_.updateVoice(v.backendId, v.effectiveGain * masterGain_, pan,
                       clampFinite(v.params.pitch, 0.05f, 8.f, 1.f));
}

Result<VoiceId> AudioEngine::play(BufferId buffer, const PlayParams& params) {
  BufferInfo* info = buffers_.get(buffer);
  if (!info) return failAs<VoiceId>(ErrorCode::NotFound, "unknown buffer");
  if (params.bus >= kMaxBuses)
    return failAs<VoiceId>(ErrorCode::InvalidArgument, "bus out of range");
  if (voices_.size() >= maxVoices_) {
    // Steal the lowest-priority, then oldest, voice -- but only if the new
    // voice is at least as important.
    std::optional<VoiceId> victim;
    int victimPriority = 0;
    std::uint64_t victimStarted = 0;
    voices_.forEach([&](VoiceId vid, Voice& v) {
      if (!victim || v.params.priority < victimPriority ||
          (v.params.priority == victimPriority &&
           v.startedAt < victimStarted)) {
        victim = vid;
        victimPriority = v.params.priority;
        victimStarted = v.startedAt;
      }
    });
    if (!victim || params.priority < victimPriority)
      return failAs<VoiceId>(ErrorCode::CapacityExceeded, "voice pool full");
    stop(*victim);
  }
  Voice voice;
  voice.buffer = buffer;
  voice.params = params;
  voice.fade = params.fadeInSeconds > 0 ? 0.f : 1.f;
  voice.fadeRate =
      params.fadeInSeconds > 0 ? 1.f / params.fadeInSeconds : 0.f;
  voice.startedAt = ++sequence_;
  float pan = 0;
  voice.effectiveGain = computeGain(voice, {}, {0, 0, -1}, pan);
  auto backendId = backend_.startVoice(
      {info->backendId, voice.effectiveGain * masterGain_, pan,
       clampFinite(params.pitch, 0.05f, 8.f, 1.f), params.loop});
  if (!backendId) return Result<VoiceId>(backendId.error());
  voice.backendId = backendId.value();
  return voices_.insert(voice);
}

bool AudioEngine::stop(VoiceId voice) {
  Voice* v = voices_.get(voice);
  if (!v) return false;
  backend_.stopVoice(v->backendId);
  return voices_.remove(voice);
}

bool AudioEngine::stopWithFade(VoiceId voice, float fadeSeconds) {
  Voice* v = voices_.get(voice);
  if (!v) return false;
  if (!isFinite(fadeSeconds) || fadeSeconds <= 0.f) return stop(voice);
  v->fadingOut = true;
  v->fadeRate = -v->fade / fadeSeconds;
  return true;
}

void AudioEngine::stopAll() {
  std::vector<VoiceId> all;
  voices_.forEach([&](VoiceId vid, Voice&) { all.push_back(vid); });
  for (VoiceId vid : all) stop(vid);
}

bool AudioEngine::setVoiceGain(VoiceId voice, float gain) {
  Voice* v = voices_.get(voice);
  if (!v) return false;
  v->params.gain = clampFinite(gain, 0.f, 4.f, v->params.gain);
  return true;
}
bool AudioEngine::setBusGain(std::uint32_t bus, float gain) {
  if (bus >= kMaxBuses) return false;
  busGains_[bus] = clampFinite(gain, 0.f, 4.f, busGains_[bus]);
  return true;
}
float AudioEngine::busGain(std::uint32_t bus) const {
  return bus < kMaxBuses ? busGains_[bus] : 0.f;
}
void AudioEngine::setMasterGain(float gain) {
  masterGain_ = clampFinite(gain, 0.f, 4.f, masterGain_);
  backend_.setMasterGain(masterGain_);
}
std::size_t AudioEngine::activeVoices() const { return voices_.size(); }
std::optional<float> AudioEngine::voiceEffectiveGain(VoiceId voice) const {
  const Voice* v = voices_.get(voice);
  if (!v) return std::nullopt;
  return v->effectiveGain;
}

void AudioEngine::update(float rawDt, Vec3 listenerPos, Vec3 listenerForward) {
  float dt = clampFinite(rawDt, 0.f, 1.f, 0.f);
  std::vector<VoiceId> finished;
  voices_.forEach([&](VoiceId vid, Voice& v) {
    if (v.fadeRate != 0.f) {
      v.fade = clampFinite(v.fade + v.fadeRate * dt, 0.f, 1.f, v.fade);
      if ((v.fadeRate > 0 && v.fade >= 1.f) ||
          (v.fadeRate < 0 && v.fade <= 0.f))
        v.fadeRate = 0;
    }
    BufferInfo* info = buffers_.get(v.buffer);
    double duration = info ? info->durationSeconds : 0;
    v.positionSeconds += dt * clampFinite(v.params.pitch, 0.05f, 8.f, 1.f);
    bool done = v.fadingOut && v.fade <= 0.f;
    if (!v.params.loop && duration > 0 && v.positionSeconds >= duration)
      done = true;
    if (v.params.loop && duration > 0 && v.positionSeconds >= duration)
      v.positionSeconds = std::fmod(v.positionSeconds, duration);
    if (done)
      finished.push_back(vid);
    else
      pushVoice(v, listenerPos, listenerForward);
  });
  for (VoiceId vid : finished) stop(vid);
}

}  // namespace gv::runtime
