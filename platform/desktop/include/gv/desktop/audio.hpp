#pragma once
// Desktop audio backend implementing the runtime IAudioBackend.
// Linux: ALSA via dlopen (no link-time dependency; if libasound or a
// device is absent, available() is false and the host falls back to
// the runtime Null backend -- it never pretends sound is playing).
// Windows/macOS: honest Unavailable until WASAPI/CoreAudio backends
// land. Mixing (gain/pan/pitch/loop) happens in a small render thread
// feeding interleaved stereo S16 at 48 kHz.
#include <memory>
#include <string>

#include "gv/runtime/audio.hpp"

namespace gv::desktop {

class DesktopAudioBackend : public runtime::IAudioBackend {
 public:
  DesktopAudioBackend();
  ~DesktopAudioBackend() override;
  DesktopAudioBackend(const DesktopAudioBackend&) = delete;
  DesktopAudioBackend& operator=(const DesktopAudioBackend&) = delete;

  bool available() const override;
  // Why audio is unavailable ("" when available).
  std::string status() const;
  const char* backendName() const;

  runtime::Result<std::uint32_t> createBuffer(
      runtime::AudioFormat format,
      std::span<const std::int16_t> pcm) override;
  void destroyBuffer(std::uint32_t buffer) override;
  runtime::Result<std::uint32_t> startVoice(
      const runtime::BackendVoiceParams& p) override;
  void stopVoice(std::uint32_t voice) override;
  void updateVoice(std::uint32_t voice, float gain, float pan,
                   float pitch) override;
  void setMasterGain(float gain) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gv::desktop
