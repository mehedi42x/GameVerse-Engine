#pragma once
// Audio interface: a platform backend abstraction (device output is the
// platform layer's job -- only a recording Null backend ships here), plus a
// generic engine front-end owning buffers, a capped voice pool with
// priority stealing, buses, fades, distance attenuation and stereo panning.
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "gv/runtime/core.hpp"

namespace gv::runtime {

struct AudioFormat {
  std::uint32_t sampleRate = 48000;
  std::uint32_t channels = 1;  // 1 or 2
  bool valid() const {
    return sampleRate >= 8000 && sampleRate <= 192000 &&
           (channels == 1 || channels == 2);
  }
};

struct BackendVoiceParams {
  std::uint32_t buffer = 0;
  float gain = 1, pan = 0, pitch = 1;
  bool loop = false;
};

class IAudioBackend {
 public:
  virtual ~IAudioBackend() = default;
  virtual bool available() const = 0;
  virtual Result<std::uint32_t> createBuffer(
      AudioFormat format, std::span<const std::int16_t> pcm) = 0;
  virtual void destroyBuffer(std::uint32_t buffer) = 0;
  virtual Result<std::uint32_t> startVoice(const BackendVoiceParams& p) = 0;
  virtual void stopVoice(std::uint32_t voice) = 0;
  virtual void updateVoice(std::uint32_t voice, float gain, float pan,
                           float pitch) = 0;
  virtual void setMasterGain(float gain) = 0;
};

// Headless backend: records calls, produces no sound, reports available so
// engine logic can be exercised in tests/tools. Honest about that in name.
class NullAudioBackend : public IAudioBackend {
 public:
  bool available() const override { return available_; }
  bool available_ = true;
  Result<std::uint32_t> createBuffer(AudioFormat,
                                     std::span<const std::int16_t>) override;
  void destroyBuffer(std::uint32_t) override;
  Result<std::uint32_t> startVoice(const BackendVoiceParams& p) override;
  void stopVoice(std::uint32_t) override;
  void updateVoice(std::uint32_t, float gain, float pan, float pitch) override;
  void setMasterGain(float gain) override { masterGain = gain; }

  int buffersCreated = 0, buffersDestroyed = 0;
  int voicesStarted = 0, voicesStopped = 0, voiceUpdates = 0;
  float masterGain = 1, lastGain = 0, lastPan = 0, lastPitch = 1;

 private:
  std::uint32_t nextId_ = 1;
};

enum class AttenuationModel { None, Linear, Inverse, Exponential };
// Gain in [0,1] for a source at `distance`; full gain inside minDistance,
// silent at/after maxDistance (Linear) or asymptotically approaching it.
float distanceGain(AttenuationModel model, float distance, float minDistance,
                   float maxDistance);
// Stereo pan in [-1,1] from listener orientation (forward normalized-ish).
float computePan(Vec3 listenerPos, Vec3 listenerForward, Vec3 sourcePos);

// Additive mix of PCM16 (mono or stereo) into a stereo float buffer with
// gain/pan. Returns frames mixed. Output is clamped to [-1,1] per sample.
std::size_t mixPcm16ToStereo(std::span<const std::int16_t> pcm,
                             AudioFormat format, float gain, float pan,
                             std::span<float> outStereo, std::size_t outFrame = 0);

using BufferId = Handle;
using VoiceId = Handle;

struct PlayParams {
  float gain = 1, pan = 0, pitch = 1;
  bool loop = false;
  int priority = 0;        // higher survives voice stealing
  std::uint32_t bus = 0;   // < kMaxBuses
  float fadeInSeconds = 0;
  // Spatial: if set, gain/pan derive from listener each update().
  std::optional<Vec3> position;
  AttenuationModel attenuation = AttenuationModel::Inverse;
  float minDistance = 1, maxDistance = 50;
};

class AudioEngine {
 public:
  static constexpr std::uint32_t kMaxBuses = 8;
  explicit AudioEngine(IAudioBackend& backend, std::size_t maxVoices = 32)
      : backend_(backend), maxVoices_(maxVoices ? maxVoices : 1) {
    busGains_.assign(kMaxBuses, 1.f);
  }
  AudioEngine(const AudioEngine&) = delete;
  AudioEngine& operator=(const AudioEngine&) = delete;

  Result<BufferId> loadBuffer(AudioFormat format,
                              std::span<const std::int16_t> pcm);
  bool unloadBuffer(BufferId id);  // also stops voices using it
  Result<VoiceId> play(BufferId buffer, const PlayParams& params = {});
  bool stop(VoiceId voice);
  bool stopWithFade(VoiceId voice, float fadeSeconds);
  void stopAll();
  bool setVoiceGain(VoiceId voice, float gain);
  bool setBusGain(std::uint32_t bus, float gain);
  float busGain(std::uint32_t bus) const;
  void setMasterGain(float gain);
  float masterGain() const { return masterGain_; }
  std::size_t activeVoices() const;
  std::optional<float> voiceEffectiveGain(VoiceId voice) const;

  // Advance fades/playback clocks, retire finished non-loop voices, and
  // refresh spatial gain/pan against the listener.
  void update(float dt, Vec3 listenerPos = {}, Vec3 listenerForward = {0, 0, -1});

 private:
  struct BufferInfo {
    std::uint32_t backendId = 0;
    double durationSeconds = 0;
  };
  struct Voice {
    std::uint32_t backendId = 0;
    BufferId buffer;
    PlayParams params;
    double positionSeconds = 0;
    float fade = 1;           // current fade multiplier
    float fadeRate = 0;       // per second, signed
    bool fadingOut = false;
    float effectiveGain = 0;  // last computed (pre-master)
    std::uint64_t startedAt = 0;
  };
  float computeGain(const Voice& v, Vec3 listenerPos, Vec3 listenerForward,
                    float& panOut) const;
  void pushVoice(Voice& v, Vec3 listenerPos, Vec3 listenerForward);

  IAudioBackend& backend_;
  std::size_t maxVoices_;
  SlotMap<BufferInfo> buffers_;
  SlotMap<Voice> voices_;
  std::vector<float> busGains_;
  float masterGain_ = 1;
  std::uint64_t sequence_ = 0;
};

}  // namespace gv::runtime
