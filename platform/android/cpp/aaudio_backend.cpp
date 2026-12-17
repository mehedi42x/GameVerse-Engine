// AAudio backend via dlopen (see aaudio_backend.hpp). The AAudio C
// API types/constants used here are declared locally from the public
// NDK header <aaudio/AAudio.h> so no link-time dependency exists and
// the library still loads on API 24/25 devices.
#include "aaudio_backend.hpp"

#include <android/log.h>
#include <dlfcn.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>

#define GV_LOGI(...) \
  __android_log_print(ANDROID_LOG_INFO, "gv_audio", __VA_ARGS__)
#define GV_LOGE(...) \
  __android_log_print(ANDROID_LOG_ERROR, "gv_audio", __VA_ARGS__)

namespace gv::host {
namespace {

// <aaudio/AAudio.h> constants (stable ABI values).
constexpr int kAAudioOk = 0;
constexpr int kAAudioDirectionOutput = 0;
constexpr int kAAudioFormatFloat = 2;       // AAUDIO_FORMAT_PCM_FLOAT
constexpr int kAAudioSharingShared = 1;
constexpr int kAAudioPerformanceLowLatency = 12;  // AAUDIO_PERFORMANCE_MODE_LOW_LATENCY
constexpr int kAAudioUsageGame = 14;              // AAUDIO_USAGE_GAME
constexpr int kAAudioContentMusic = 2;            // AAUDIO_CONTENT_TYPE_MUSIC
constexpr int kAAudioCallbackContinue = 0;        // AAUDIO_CALLBACK_RESULT_CONTINUE
constexpr int kAAudioErrorDisconnected = -899;    // AAUDIO_ERROR_DISCONNECTED

using AAudioStreamBuilder = void;
using AAudioStream = void;
using DataCallback = int (*)(AAudioStream*, void*, void*, int);
using ErrorCallback = void (*)(AAudioStream*, void*, int);

}  // namespace

struct AAudioBackend::Api {
  void* library = nullptr;
  bool load_attempted = false;
  std::string load_error;

  int (*createStreamBuilder)(AAudioStreamBuilder**) = nullptr;
  void (*builderSetDirection)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetSampleRate)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetChannelCount)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetFormat)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetSharingMode)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetPerformanceMode)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetUsage)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetContentType)(AAudioStreamBuilder*, int) = nullptr;
  void (*builderSetDataCallback)(AAudioStreamBuilder*, DataCallback,
                                 void*) = nullptr;
  void (*builderSetErrorCallback)(AAudioStreamBuilder*, ErrorCallback,
                                  void*) = nullptr;
  int (*builderOpenStream)(AAudioStreamBuilder*, AAudioStream**) = nullptr;
  int (*builderDelete)(AAudioStreamBuilder*) = nullptr;
  int (*streamRequestStart)(AAudioStream*) = nullptr;
  int (*streamRequestStop)(AAudioStream*) = nullptr;
  int (*streamClose)(AAudioStream*) = nullptr;
  int (*streamGetSampleRate)(AAudioStream*) = nullptr;
  int (*streamGetChannelCount)(AAudioStream*) = nullptr;
  int (*streamGetFramesPerBurst)(AAudioStream*) = nullptr;
  int (*streamSetBufferSizeInFrames)(AAudioStream*, int) = nullptr;
  const char* (*convertResultToText)(int) = nullptr;

  bool load() {
    if (load_attempted) return library != nullptr;
    load_attempted = true;
    library = dlopen("libaaudio.so", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
      load_error = "libaaudio.so not present (Android API < 26?)";
      return false;
    }
    bool ok = true;
    auto sym = [&](const char* name, auto& slot) {
      slot = reinterpret_cast<std::decay_t<decltype(slot)>>(
          dlsym(library, name));
      if (slot == nullptr) {
        ok = false;
        load_error = std::string("missing AAudio symbol: ") + name;
      }
    };
    sym("AAudio_createStreamBuilder", createStreamBuilder);
    sym("AAudioStreamBuilder_setDirection", builderSetDirection);
    sym("AAudioStreamBuilder_setSampleRate", builderSetSampleRate);
    sym("AAudioStreamBuilder_setChannelCount", builderSetChannelCount);
    sym("AAudioStreamBuilder_setFormat", builderSetFormat);
    sym("AAudioStreamBuilder_setSharingMode", builderSetSharingMode);
    sym("AAudioStreamBuilder_setPerformanceMode", builderSetPerformanceMode);
    // setUsage/setContentType arrived in API 28; optional so API
    // 26/27 devices still get audio (defaults are acceptable).
    builderSetUsage = reinterpret_cast<decltype(builderSetUsage)>(
        dlsym(library, "AAudioStreamBuilder_setUsage"));
    builderSetContentType = reinterpret_cast<decltype(builderSetContentType)>(
        dlsym(library, "AAudioStreamBuilder_setContentType"));
    sym("AAudioStreamBuilder_setDataCallback", builderSetDataCallback);
    sym("AAudioStreamBuilder_setErrorCallback", builderSetErrorCallback);
    sym("AAudioStreamBuilder_openStream", builderOpenStream);
    sym("AAudioStreamBuilder_delete", builderDelete);
    sym("AAudioStream_requestStart", streamRequestStart);
    sym("AAudioStream_requestStop", streamRequestStop);
    sym("AAudioStream_close", streamClose);
    sym("AAudioStream_getSampleRate", streamGetSampleRate);
    sym("AAudioStream_getChannelCount", streamGetChannelCount);
    sym("AAudioStream_getFramesPerBurst", streamGetFramesPerBurst);
    sym("AAudioStream_setBufferSizeInFrames", streamSetBufferSizeInFrames);
    sym("AAudio_convertResultToText", convertResultToText);
    if (!ok) {
      dlclose(library);
      library = nullptr;
    }
    return ok;
  }

  std::string resultText(int result) const {
    if (convertResultToText != nullptr) {
      const char* text = convertResultToText(result);
      if (text != nullptr) return text;
    }
    return "AAudio result " + std::to_string(result);
  }
};

AAudioBackend::AAudioBackend() : api_(new Api()) {}
AAudioBackend::~AAudioBackend() {
  close();
  delete api_;
}

bool AAudioBackend::isAvailable() const {
  // Const-cast: load() caches the dlopen result; availability probing
  // is logically const for callers.
  return const_cast<Api*>(api_)->load();
}

gv::audio::Status AAudioBackend::open(const gv::audio::SampleFormat& format) {
  using gv::audio::Status;
  if (stream_ != nullptr && !disconnected_.load(std::memory_order_relaxed))
    return Status::Ok;  // already open
  if (stream_ != nullptr) close();  // disconnected stream: reopen fresh
  if (!format.valid() || !format.is_float || format.channels != 2) {
    last_error_ = "host backend requires float32 stereo";
    return Status::InvalidFormat;
  }
  if (!api_->load()) {
    last_error_ = api_->load_error;
    GV_LOGE("AAudio unavailable: %s", last_error_.c_str());
    return Status::Unavailable;
  }

  AAudioStreamBuilder* builder = nullptr;
  int result = api_->createStreamBuilder(&builder);
  if (result != kAAudioOk || builder == nullptr) {
    last_error_ = "AAudio_createStreamBuilder: " + api_->resultText(result);
    return Status::Unavailable;
  }
  api_->builderSetDirection(builder, kAAudioDirectionOutput);
  api_->builderSetSampleRate(builder, int(format.sample_rate));
  api_->builderSetChannelCount(builder, format.channels);
  api_->builderSetFormat(builder, kAAudioFormatFloat);
  // Shared mode: exclusive can fail when another app holds the device;
  // low-latency is a request, AAudio falls back gracefully.
  api_->builderSetSharingMode(builder, kAAudioSharingShared);
  api_->builderSetPerformanceMode(builder, kAAudioPerformanceLowLatency);
  if (api_->builderSetUsage != nullptr)
    api_->builderSetUsage(builder, kAAudioUsageGame);
  if (api_->builderSetContentType != nullptr)
    api_->builderSetContentType(builder, kAAudioContentMusic);
  api_->builderSetDataCallback(builder, &AAudioBackend::dataCallback, this);
  api_->builderSetErrorCallback(builder, &AAudioBackend::errorCallback, this);

  AAudioStream* stream = nullptr;
  result = api_->builderOpenStream(builder, &stream);
  api_->builderDelete(builder);
  if (result != kAAudioOk || stream == nullptr) {
    last_error_ = "AAudio openStream: " + api_->resultText(result);
    GV_LOGE("%s", last_error_.c_str());
    return Status::Unavailable;
  }

  sample_rate_ = api_->streamGetSampleRate(stream);
  channels_ = api_->streamGetChannelCount(stream);
  if (sample_rate_ <= 0 || channels_ != 2) {
    last_error_ = "AAudio stream format mismatch (rate " +
                  std::to_string(sample_rate_) + ", channels " +
                  std::to_string(channels_) + ")";
    api_->streamClose(stream);
    return Status::Unavailable;
  }
  int burst = api_->streamGetFramesPerBurst(stream);
  if (burst > 0) api_->streamSetBufferSizeInFrames(stream, burst * 2);

  ring_.clear();
  tone_frames_left_.store(0, std::memory_order_relaxed);
  result = api_->streamRequestStart(stream);
  if (result != kAAudioOk) {
    last_error_ = "AAudio requestStart: " + api_->resultText(result);
    api_->streamClose(stream);
    return Status::Unavailable;
  }
  stream_ = stream;
  disconnected_.store(false, std::memory_order_relaxed);
  callback_error_.store(0, std::memory_order_relaxed);
  last_error_.clear();
  GV_LOGI("AAudio open: %d Hz, %d ch, burst %d", sample_rate_, channels_,
          burst);
  return Status::Ok;
}

gv::audio::Status AAudioBackend::write(
    std::span<const float> interleaved_frames) {
  using gv::audio::Status;
  if (stream_ == nullptr) return Status::Unavailable;
  if (interleaved_frames.size() % std::size_t(channels_) != 0)
    return Status::InvalidArgument;
  std::size_t frames = interleaved_frames.size() / std::size_t(channels_);
  std::size_t accepted = ring_.write(interleaved_frames);
  return accepted == frames ? Status::Ok : Status::PoolFull;
}

void AAudioBackend::close() {
  if (stream_ == nullptr) return;
  void* stream = stream_;
  stream_ = nullptr;
  disconnected_.store(false, std::memory_order_relaxed);
  api_->streamRequestStop(stream);
  api_->streamClose(stream);
  GV_LOGI("AAudio closed after %llu frames",
          (unsigned long long)frames_played_.load());
}

bool AAudioBackend::playTone(float frequency_hz, int duration_ms,
                             float gain) {
  if (stream_ == nullptr) return false;
  if (!std::isfinite(frequency_hz) || frequency_hz < 20.f ||
      frequency_hz > 12000.f)
    return false;
  duration_ms = std::clamp(duration_ms, 10, 5000);
  gain = std::isfinite(gain) ? std::clamp(gain, 0.f, 1.f) : 0.f;
  tone_frequency_bits_.store(std::bit_cast<std::uint32_t>(frequency_hz),
                             std::memory_order_relaxed);
  tone_gain_bits_.store(std::bit_cast<std::uint32_t>(gain),
                        std::memory_order_relaxed);
  tone_frames_left_.store(sample_rate_ * duration_ms / 1000,
                          std::memory_order_relaxed);
  return true;
}

std::string AAudioBackend::status() const {
  int callback_error = callback_error_.load(std::memory_order_relaxed);
  if (stream_ != nullptr && callback_error != 0)
    return "AAudio error: " + api_->resultText(callback_error) +
           " (reopen on next start)";
  if (stream_ != nullptr)
    return "AAudio open: " + std::to_string(sample_rate_) + " Hz stereo, " +
           std::to_string(frames_played_.load()) + " frames played" +
           (ring_.droppedFrames() > 0
                ? ", " + std::to_string(ring_.droppedFrames()) + " dropped"
                : "");
  if (!last_error_.empty()) return "AAudio unavailable: " + last_error_;
  return const_cast<Api*>(api_)->load()
             ? "AAudio available, stream closed"
             : "AAudio unavailable: " + api_->load_error;
}

int AAudioBackend::dataCallback(void* /*stream*/, void* user_data,
                                void* audio_data, int num_frames) {
  auto* self = static_cast<AAudioBackend*>(user_data);
  return self->render(audio_data, num_frames);
}

void AAudioBackend::errorCallback(void* /*stream*/, void* user_data,
                                  int error) {
  auto* self = static_cast<AAudioBackend*>(user_data);
  // Called on a system thread; only record atomics + log. Recovery
  // (reopen on disconnect, e.g. headphones unplugged) happens on the
  // next open() from the Kotlin lifecycle, not here.
  self->callback_error_.store(error, std::memory_order_relaxed);
  if (error == kAAudioErrorDisconnected)
    self->disconnected_.store(true, std::memory_order_relaxed);
  GV_LOGE("AAudio error callback: %d", error);
}

int AAudioBackend::render(void* audio_data, int num_frames) {
  float* out = static_cast<float*>(audio_data);
  if (out == nullptr || num_frames <= 0) return kAAudioCallbackContinue;
  ring_.read(out, std::size_t(num_frames));  // silence-padded

  int tone_left = tone_frames_left_.load(std::memory_order_relaxed);
  if (tone_left > 0 && sample_rate_ > 0) {
    float frequency = std::bit_cast<float>(
        tone_frequency_bits_.load(std::memory_order_relaxed));
    float gain =
        std::bit_cast<float>(tone_gain_bits_.load(std::memory_order_relaxed));
    int tone_frames = std::min(tone_left, num_frames);
    const double step =
        2.0 * 3.14159265358979323846 * double(frequency) / sample_rate_;
    for (int i = 0; i < tone_frames; ++i) {
      // Short linear fade-out over the last 10 ms avoids a click.
      float envelope = 1.0f;
      int remaining = tone_left - i;
      int fade = sample_rate_ / 100;
      if (remaining < fade) envelope = float(remaining) / float(fade);
      float sample = gain * envelope * float(std::sin(tone_phase_));
      tone_phase_ += step;
      if (tone_phase_ > 2.0 * 3.14159265358979323846)
        tone_phase_ -= 2.0 * 3.14159265358979323846;
      for (int ch = 0; ch < channels_; ++ch) {
        float& slot = out[std::size_t(i * channels_ + ch)];
        slot = std::clamp(slot + sample, -1.0f, 1.0f);
      }
    }
    tone_frames_left_.store(tone_left - tone_frames,
                            std::memory_order_relaxed);
  }
  frames_played_.fetch_add(std::uint64_t(num_frames),
                           std::memory_order_relaxed);
  return kAAudioCallbackContinue;
}

}  // namespace gv::host
