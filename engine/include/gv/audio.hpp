#pragma once
// Engine-owned native audio system (increment).
//
// Real today (CPU, headless-testable): buses (music/sfx/voice + master),
// gain/pan math, distance attenuation, proximity voice bands matching the
// GameVerse voice rules, a capped voice pool with priority stealing,
// bounded WAV header parsing, and a pure float mixer kernel.
//
// NOT real yet: any device output. NullBackend honestly reports
// Unavailable and submits nothing. The platform backend (Android AAudio
// or OpenSL ES, chosen at integration time) implements IAudioBackend
// later; no code here claims sound reaches a speaker, and nothing is
// device-tested.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#include "gv/bounds.hpp"
#include "gv/math.hpp"

namespace gv::audio {

enum class Bus { Music = 0, Sfx = 1, Voice = 2 };
inline constexpr std::size_t kBusCount = 3;

enum class Status { Ok, Unavailable, InvalidFormat, InvalidArgument, PoolFull };

// ------------------------------------------------------- proximity voice
// GameVerse proximity-voice rules (metres): 0-5 loud, 5-10 normal,
// 10-15 quiet, 15-20 very quiet, >20 silent. Boundaries belong to the
// nearer (louder) band. Non-finite/negative distances are treated as
// silent/at-source respectively -- never as loud-by-accident for NaN.
enum class ProximityBand { Loud, Normal, Quiet, VeryQuiet, Silent };
inline ProximityBand proximityBand(float distance_m) {
  if (!std::isfinite(distance_m)) return ProximityBand::Silent;
  float d = std::max(distance_m, 0.f);
  if (d <= 5.f) return ProximityBand::Loud;
  if (d <= 10.f) return ProximityBand::Normal;
  if (d <= 15.f) return ProximityBand::Quiet;
  if (d <= 20.f) return ProximityBand::VeryQuiet;
  return ProximityBand::Silent;
}
inline float proximityGain(float distance_m) {
  switch (proximityBand(distance_m)) {
    case ProximityBand::Loud: return 1.0f;
    case ProximityBand::Normal: return 0.7f;
    case ProximityBand::Quiet: return 0.4f;
    case ProximityBand::VeryQuiet: return 0.15f;
    case ProximityBand::Silent: return 0.0f;
  }
  return 0.f;
}
inline constexpr float kVoiceMaxRangeM = 20.f;

// Smooth attenuation for positional SFX (not voice): 1 at/inside the
// reference distance, inverse falloff beyond, hard silence at max range.
inline float distanceGain(float distance_m, float ref_m = 1.f,
                          float max_m = 50.f) {
  if (!std::isfinite(distance_m) || !std::isfinite(ref_m) ||
      !std::isfinite(max_m) || ref_m <= 0.f || max_m <= ref_m)
    return 0.f;
  float d = std::max(distance_m, 0.f);
  if (d >= max_m) return 0.f;
  if (d <= ref_m) return 1.f;
  return ref_m / d;
}

// Equal-power stereo pan: pan -1 = hard left, 0 = centre, +1 = hard right.
struct StereoGain { float left = 0, right = 0; };
inline StereoGain panGains(float pan, float gain) {
  float p = bounds::clampFinite(pan, -1.f, 1.f, 0.f);
  float g = bounds::clampFinite(gain, 0.f, 4.f, 0.f);
  float angle = (p + 1.f) * 0.7853981633974483f;  // (p+1) * pi/4
  return {g * std::cos(angle), g * std::sin(angle)};
}
// Pan from world geometry: project (source-listener) onto listener right.
inline float panFromPosition(Vec3 listener, Vec3 listener_right,
                             Vec3 source) {
  Vec3 to{source.x - listener.x, source.y - listener.y,
          source.z - listener.z};
  if (!to.isFinite() || !listener_right.isFinite()) return 0.f;
  Vec3 dir = to.normalized();
  Vec3 right = listener_right.normalized();
  if (dir.length() == 0.f || right.length() == 0.f) return 0.f;
  float p = dir.x * right.x + dir.y * right.y + dir.z * right.z;
  return bounds::clampFinite(p, -1.f, 1.f, 0.f);
}
inline float distanceBetween(Vec3 a, Vec3 b) {
  if (!a.isFinite() || !b.isFinite())
    return std::numeric_limits<float>::infinity();
  return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

// ------------------------------------------------------------ sample fmt
struct SampleFormat {
  std::uint32_t sample_rate = 48000;
  std::uint16_t channels = 2;
  std::uint16_t bits_per_sample = 16;
  bool is_float = false;
  bool valid() const {
    if (sample_rate < 8000 || sample_rate > 192000) return false;
    if (channels < 1 || channels > 2) return false;
    if (is_float) return bits_per_sample == 32;
    return bits_per_sample == 8 || bits_per_sample == 16 ||
           bits_per_sample == 24 || bits_per_sample == 32;
  }
  std::uint32_t frameBytes() const {
    return std::uint32_t(channels) * (bits_per_sample / 8);
  }
};

struct WavInfo {
  SampleFormat format;
  std::size_t data_offset = 0;  // into the parsed buffer
  std::size_t data_bytes = 0;
  std::uint64_t frames = 0;
  double durationSeconds() const {
    return format.sample_rate
               ? double(frames) / double(format.sample_rate)
               : 0.0;
  }
};
// Bounded RIFF/WAVE parse: chunk sizes slice-checked, fmt validated,
// data chunk must lie inside the buffer and hold whole frames. Copies
// nothing; caller keeps the buffer alive. PCM (1) and IEEE float (3)
// only -- compressed formats are refused, not guessed at.
inline Status parseWav(std::span<const std::uint8_t> bytes, WavInfo& out,
                       std::size_t max_bytes = 64u << 20) {
  if (bytes.size() > max_bytes) return Status::InvalidArgument;
  if (bytes.size() < 44) return Status::InvalidFormat;
  auto tag = [&](std::size_t off, const char* t) {
    return std::memcmp(bytes.data() + off, t, 4) == 0;
  };
  auto rd16 = [&](std::size_t off) {
    std::uint16_t v;
    std::memcpy(&v, bytes.data() + off, 2);
    return v;
  };
  auto rd32 = [&](std::size_t off) {
    std::uint32_t v;
    std::memcpy(&v, bytes.data() + off, 4);
    return v;
  };
  if (!tag(0, "RIFF") || !tag(8, "WAVE")) return Status::InvalidFormat;
  std::uint64_t riff_end = std::uint64_t(rd32(4)) + 8;
  if (riff_end < 12 || riff_end > bytes.size())
    return Status::InvalidFormat;
  bool have_fmt = false, have_data = false;
  WavInfo info;
  std::size_t pos = 12;
  while (pos + 8 <= riff_end) {
    std::uint32_t chunk_size = rd32(pos + 4);
    std::size_t payload = pos + 8;
    if (!bounds::checkedSlice(bytes.size(), payload, chunk_size) ||
        payload + chunk_size > riff_end)
      return Status::InvalidFormat;  // truncated / overflowing chunk
    if (tag(pos, "fmt ")) {
      if (have_fmt || chunk_size < 16) return Status::InvalidFormat;
      std::uint16_t audio_format = rd16(payload);
      if (audio_format != 1 && audio_format != 3)
        return Status::InvalidFormat;
      info.format.is_float = audio_format == 3;
      info.format.channels = rd16(payload + 2);
      info.format.sample_rate = rd32(payload + 4);
      std::uint32_t byte_rate = rd32(payload + 8);
      std::uint16_t block_align = rd16(payload + 12);
      info.format.bits_per_sample = rd16(payload + 14);
      if (!info.format.valid()) return Status::InvalidFormat;
      if (block_align != info.format.frameBytes() ||
          std::uint64_t(byte_rate) !=
              std::uint64_t(info.format.sample_rate) * block_align)
        return Status::InvalidFormat;
      have_fmt = true;
    } else if (tag(pos, "data")) {
      if (have_data) return Status::InvalidFormat;
      info.data_offset = payload;
      info.data_bytes = chunk_size;
      have_data = true;
    }
    // Chunks are word-aligned: odd sizes carry one pad byte.
    std::size_t advance = 8 + std::size_t(chunk_size) + (chunk_size & 1);
    if (advance > riff_end - pos) break;
    pos += advance;
  }
  if (!have_fmt || !have_data) return Status::InvalidFormat;
  std::uint32_t frame = info.format.frameBytes();
  if (frame == 0 || info.data_bytes % frame != 0)
    return Status::InvalidFormat;
  info.frames = info.data_bytes / frame;
  if (info.frames == 0) return Status::InvalidFormat;
  out = info;
  return Status::Ok;
}

// ------------------------------------------------------------ voice pool
struct VoiceParams {
  Bus bus = Bus::Sfx;
  float gain = 1.f;          // linear, clamped [0, 2]
  float pan = 0.f;           // [-1, 1]
  bool positional = false;   // apply distance attenuation
  float distance_m = 0.f;    // for positional SFX / proximity voice
  int priority = 0;          // higher survives stealing
  bool looping = false;
};
struct VoiceState {
  bool active = false;
  VoiceParams params;
  std::uint64_t started_seq = 0;
  std::uint64_t frames_played = 0;
};
using VoiceHandle = std::uint64_t;  // 0 = invalid; generation-tagged
inline constexpr VoiceHandle kInvalidVoice = 0;

class Mixer {
 public:
  static constexpr std::size_t kMaxVoicesCap = 256;
  explicit Mixer(std::size_t max_voices = 64)
      : voices_(std::clamp<std::size_t>(max_voices, 1, kMaxVoicesCap)),
        generations_(voices_.size(), 1) {}

  void setMasterGain(float g) { master_ = clampGain(g, master_); }
  float masterGain() const { return master_; }
  void setBusGain(Bus bus, float g) {
    bus_gain_[idx(bus)] = clampGain(g, bus_gain_[idx(bus)]);
  }
  float busGain(Bus bus) const { return bus_gain_[idx(bus)]; }
  void setBusMuted(Bus bus, bool muted) { bus_muted_[idx(bus)] = muted; }
  // Music ducks under audible proximity voice (engine policy, testable).
  static constexpr float kMusicDuckFactor = 0.5f;

  std::size_t capacity() const { return voices_.size(); }
  std::size_t activeCount() const {
    std::size_t n = 0;
    for (const auto& v : voices_) n += v.active ? 1 : 0;
    return n;
  }

  // Start a voice. Proximity voice beyond 20 m is silent by rule, so it
  // is refused up front instead of wasting a pool slot. When the pool is
  // full, the lowest-priority (then quietest, then oldest) voice is
  // stolen only if the newcomer is at least its priority; otherwise the
  // newcomer is refused (kInvalidVoice).
  VoiceHandle play(const VoiceParams& params) {
    VoiceParams p = sanitize(params);
    if (p.bus == Bus::Voice && proximityGain(p.distance_m) == 0.f)
      return kInvalidVoice;
    std::size_t slot = voices_.size();
    for (std::size_t i = 0; i < voices_.size(); ++i)
      if (!voices_[i].active) { slot = i; break; }
    if (slot == voices_.size()) {
      std::size_t victim = 0;
      for (std::size_t i = 1; i < voices_.size(); ++i)
        if (stealBefore(voices_[i], voices_[victim])) victim = i;
      if (p.priority < voices_[victim].params.priority)
        return kInvalidVoice;
      slot = victim;
      bumpGeneration(slot);  // invalidate the stolen voice's handle
    }
    VoiceState& v = voices_[slot];
    v.active = true;
    v.params = p;
    v.started_seq = ++seq_;
    v.frames_played = 0;
    return handleFor(slot);
  }
  bool stop(VoiceHandle h) {
    VoiceState* v = resolve(h);
    if (!v) return false;
    v->active = false;
    bumpGeneration(slotOf(h));
    return true;
  }
  bool isPlaying(VoiceHandle h) const { return resolve(h) != nullptr; }
  bool setGain(VoiceHandle h, float g) {
    VoiceState* v = resolve(h);
    if (!v) return false;
    v->params.gain = bounds::clampFinite(g, 0.f, 2.f, v->params.gain);
    return true;
  }
  bool setPan(VoiceHandle h, float pan) {
    VoiceState* v = resolve(h);
    if (!v) return false;
    v->params.pan = bounds::clampFinite(pan, -1.f, 1.f, v->params.pan);
    return true;
  }
  // Live distance update (moving speaker/source). Voice that moves out
  // of range stays allocated but renders silent until it returns/stops.
  bool setDistance(VoiceHandle h, float distance_m) {
    VoiceState* v = resolve(h);
    if (!v || !std::isfinite(distance_m) || distance_m < 0) return false;
    v->params.distance_m = distance_m;
    v->params.positional = true;
    return true;
  }

  // Effective linear gain before pan: master * bus * voice * attenuation
  // (proximity band for voice bus, distance falloff for positional SFX,
  // music ducking while any voice-bus voice is audible).
  float effectiveGain(VoiceHandle h) const {
    const VoiceState* v = resolve(h);
    return v ? effectiveGain(*v) : 0.f;
  }
  StereoGain stereoGain(VoiceHandle h) const {
    const VoiceState* v = resolve(h);
    if (!v) return {};
    return panGains(v->params.pan, effectiveGain(*v));
  }
  bool anyAudibleVoice() const {
    for (const auto& v : voices_)
      if (v.active && v.params.bus == Bus::Voice &&
          proximityGain(v.params.distance_m) > 0.f &&
          !bus_muted_[idx(Bus::Voice)])
        return true;
    return false;
  }
  // Advance playback clocks (headless accounting; a platform backend
  // would call this with frames actually consumed by the device).
  void advanceFrames(std::uint64_t frames) {
    for (auto& v : voices_)
      if (v.active) v.frames_played += frames;
  }

 private:
  static std::size_t idx(Bus b) { return static_cast<std::size_t>(b); }
  static float clampGain(float g, float fallback) {
    return bounds::clampFinite(g, 0.f, 2.f, fallback);
  }
  static VoiceParams sanitize(VoiceParams p) {
    p.gain = bounds::clampFinite(p.gain, 0.f, 2.f, 0.f);
    p.pan = bounds::clampFinite(p.pan, -1.f, 1.f, 0.f);
    if (p.bus == Bus::Voice) p.positional = true;  // voice is proximity
    if (!std::isfinite(p.distance_m) || p.distance_m < 0)
      p.distance_m = p.bus == Bus::Voice
                         ? std::numeric_limits<float>::infinity()
                         : 0.f;
    return p;
  }
  float attenuation(const VoiceState& v) const {
    if (v.params.bus == Bus::Voice)
      return proximityGain(v.params.distance_m);
    if (v.params.positional) return distanceGain(v.params.distance_m);
    return 1.f;
  }
  float effectiveGain(const VoiceState& v) const {
    std::size_t b = idx(v.params.bus);
    if (bus_muted_[b]) return 0.f;
    float g = master_ * bus_gain_[b] * v.params.gain * attenuation(v);
    if (v.params.bus == Bus::Music && anyAudibleVoice())
      g *= kMusicDuckFactor;
    return bounds::clampFinite(g, 0.f, 4.f, 0.f);
  }
  bool stealBefore(const VoiceState& a, const VoiceState& b) const {
    if (a.params.priority != b.params.priority)
      return a.params.priority < b.params.priority;
    float ga = effectiveGain(a), gb = effectiveGain(b);
    if (ga != gb) return ga < gb;
    return a.started_seq < b.started_seq;
  }
  VoiceHandle handleFor(std::size_t slot) const {
    return (std::uint64_t(generations_[slot]) << 32) |
           std::uint64_t(slot + 1);
  }
  static std::size_t slotOf(VoiceHandle h) {
    return std::size_t(h & 0xffffffffu) - 1;
  }
  void bumpGeneration(std::size_t slot) {
    if (++generations_[slot] == 0) generations_[slot] = 1;
  }
  VoiceState* resolve(VoiceHandle h) {
    if (h == kInvalidVoice) return nullptr;
    std::size_t slot = slotOf(h);
    if (slot >= voices_.size()) return nullptr;
    if (generations_[slot] != std::uint32_t(h >> 32)) return nullptr;
    return voices_[slot].active ? &voices_[slot] : nullptr;
  }
  const VoiceState* resolve(VoiceHandle h) const {
    return const_cast<Mixer*>(this)->resolve(h);
  }

  std::vector<VoiceState> voices_;
  std::vector<std::uint32_t> generations_;
  std::array<float, kBusCount> bus_gain_{1.f, 1.f, 1.f};
  std::array<bool, kBusCount> bus_muted_{false, false, false};
  float master_ = 1.f;
  std::uint64_t seq_ = 0;
};

// Pure mixer kernel: add mono float samples into an interleaved stereo
// buffer with per-channel gains, sanitizing NaN/inf input to silence and
// hard-clamping the result to [-1, 1]. No allocation, no device.
inline void mixMonoIntoStereo(std::span<const float> mono,
                              std::span<float> stereo_interleaved,
                              StereoGain gains) {
  std::size_t frames = std::min(mono.size(), stereo_interleaved.size() / 2);
  float gl = bounds::clampFinite(gains.left, -4.f, 4.f, 0.f);
  float gr = bounds::clampFinite(gains.right, -4.f, 4.f, 0.f);
  for (std::size_t i = 0; i < frames; ++i) {
    float s = bounds::clampFinite(mono[i], -1.f, 1.f, 0.f);
    float& l = stereo_interleaved[2 * i];
    float& r = stereo_interleaved[2 * i + 1];
    l = bounds::clampFinite(l + s * gl, -1.f, 1.f, 0.f);
    r = bounds::clampFinite(r + s * gr, -1.f, 1.f, 0.f);
  }
}

// ------------------------------------------------------- platform backend
// Implemented later per platform (Android AAudio/OpenSL ES first).
// open() must fail honestly (Unavailable) when no device/context exists;
// write() receives interleaved float32 frames in the opened format.
class IAudioBackend {
 public:
  virtual ~IAudioBackend() = default;
  virtual const char* name() const = 0;
  virtual bool isAvailable() const = 0;
  virtual Status open(const SampleFormat& format) = 0;
  virtual Status write(std::span<const float> interleaved_frames) = 0;
  virtual void close() = 0;
};

// Headless backend: the only backend today. Reports Unavailable, accepts
// nothing, and counts nothing as played -- tests/CI must never mistake
// this for audible output.
class NullBackend : public IAudioBackend {
 public:
  const char* name() const override { return "null (headless, no device)"; }
  bool isAvailable() const override { return false; }
  Status open(const SampleFormat&) override { return Status::Unavailable; }
  Status write(std::span<const float>) override {
    return Status::Unavailable;
  }
  void close() override {}
  std::uint64_t framesSubmitted() const { return 0; }
};

}  // namespace gv::audio
