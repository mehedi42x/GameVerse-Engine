#pragma once
// Android AAudio implementation of the engine audio interface
// (native/engine/include/gv/audio.hpp: gv::audio::IAudioBackend).
//
// AAudio exists from API 26; the app minSdk is 24, so libaaudio is
// loaded with dlopen/dlsym at runtime instead of linked. On API < 26
// or if the library/symbols are missing, open() returns
// Status::Unavailable and status() says why -- the same honest
// contract as gv::audio::NullBackend, never fake playback.
//
// Data path: write() (producer) -> AudioRing (SPSC) -> AAudio data
// callback (consumer, real-time: no locks/allocations) -> speaker.
// A built-in test tone (playTone) is mixed in the callback so device
// verification does not need game audio assets yet.
#include <atomic>
#include <cstdint>
#include <string>

#include "audio_ring.hpp"
#include "gv/audio.hpp"

namespace gv::host {

class AAudioBackend : public gv::audio::IAudioBackend {
 public:
  AAudioBackend();
  ~AAudioBackend() override;
  AAudioBackend(const AAudioBackend&) = delete;
  AAudioBackend& operator=(const AAudioBackend&) = delete;

  // gv::audio::IAudioBackend
  const char* name() const override { return "AAudio (dlopen, API 26+)"; }
  bool isAvailable() const override;
  gv::audio::Status open(const gv::audio::SampleFormat& format) override;
  gv::audio::Status write(std::span<const float> interleaved_frames) override;
  void close() override;

  bool isOpen() const { return stream_ != nullptr; }
  // Queue a sine test tone (mixed over ring audio). Returns false if
  // the stream is not open. Duration/gain are clamped.
  bool playTone(float frequency_hz, int duration_ms, float gain);
  std::string status() const;
  std::uint64_t framesPlayed() const {
    return frames_played_.load(std::memory_order_relaxed);
  }

 private:
  struct Api;  // dlopen'd AAudio function table (aaudio_backend.cpp)
  Api* api_;
  void* stream_ = nullptr;  // AAudioStream*
  AudioRing ring_{16384, 2};
  int sample_rate_ = 0;
  int channels_ = 2;
  std::string last_error_;  // owner thread only
  // Written by the AAudio error callback thread; read by status().
  std::atomic<int> callback_error_{0};
  std::atomic<bool> disconnected_{false};
  std::atomic<std::uint64_t> frames_played_{0};

  // Test-tone state, read by the audio callback.
  std::atomic<std::uint32_t> tone_frequency_bits_{0};
  std::atomic<std::uint32_t> tone_gain_bits_{0};
  std::atomic<int> tone_frames_left_{0};
  double tone_phase_ = 0.0;  // callback thread only

  // AAudio data callback trampoline (signature matches
  // AAudioStream_dataCallback; void* types keep AAudio headers out of
  // this header so the dlopen approach is self-contained).
  static int dataCallback(void* stream, void* user_data, void* audio_data,
                          int num_frames);
  static void errorCallback(void* stream, void* user_data, int error);
  int render(void* audio_data, int num_frames);
};

}  // namespace gv::host
