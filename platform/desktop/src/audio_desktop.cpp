#include "gv/desktop/audio.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__) && defined(GV_DESKTOP_ALSA)
#include <dlfcn.h>
#define GV_HAVE_ALSA_DLOPEN 1
#endif

namespace gv::desktop {
namespace {
constexpr std::uint32_t kRate = 48000;
constexpr std::size_t kFramesPerBlock = 512;
void silentAlsaError(const char*, int, const char*, int, const char*, ...) {}
float clampGain(float g) {
  return std::isfinite(g) ? std::clamp(g, 0.f, 4.f) : 0.f;
}
}  // namespace

struct DesktopAudioBackend::Impl {
  struct Buffer {
    runtime::AudioFormat format;
    std::vector<std::int16_t> pcm;
  };
  struct Voice {
    std::uint32_t buffer = 0;
    double pos = 0;  // frames into buffer
    float gain = 1, pan = 0, pitch = 1;
    bool loop = false;
    bool done = false;
  };

  std::mutex mutex;
  std::map<std::uint32_t, Buffer> buffers;
  std::map<std::uint32_t, Voice> voices;
  std::uint32_t nextId = 1;
  float masterGain = 1;
  bool deviceOpen = false;
  std::string status = "not initialised";
  std::atomic<bool> running{false};
  std::thread thread;

#ifdef GV_HAVE_ALSA_DLOPEN
  // Minimal ALSA PCM ABI via dlopen (snd_pcm_*), S16_LE interleaved.
  void* lib = nullptr;
  void* pcm = nullptr;
  using OpenFn = int (*)(void**, const char*, int, int);
  using SetParamsFn = int (*)(void*, int, int, unsigned, unsigned, int,
                              unsigned);
  using WriteiFn = long (*)(void*, const void*, unsigned long);
  using RecoverFn = int (*)(void*, int, int);
  using CloseFn = int (*)(void*);
  OpenFn openFn = nullptr;
  SetParamsFn setParamsFn = nullptr;
  WriteiFn writeiFn = nullptr;
  RecoverFn recoverFn = nullptr;
  CloseFn closeFn = nullptr;

  void freeAlsaConfig() {
    // ALSA caches parsed config globally; free it or LeakSanitizer
    // (correctly) reports it after a failed open / at shutdown.
    if (!lib) return;
    using FreeFn = int (*)();
    if (auto fn = reinterpret_cast<FreeFn>(
            dlsym(lib, "snd_config_update_free_global")))
      fn();
  }
  bool openDevice() {
    lib = dlopen("libasound.so.2", RTLD_NOW);
    if (!lib) lib = dlopen("libasound.so", RTLD_NOW);
    if (!lib) { status = "libasound not found"; return false; }
    openFn = reinterpret_cast<OpenFn>(dlsym(lib, "snd_pcm_open"));
    setParamsFn =
        reinterpret_cast<SetParamsFn>(dlsym(lib, "snd_pcm_set_params"));
    writeiFn = reinterpret_cast<WriteiFn>(dlsym(lib, "snd_pcm_writei"));
    recoverFn = reinterpret_cast<RecoverFn>(dlsym(lib, "snd_pcm_recover"));
    closeFn = reinterpret_cast<CloseFn>(dlsym(lib, "snd_pcm_close"));
    // Silence ALSA's own stderr config spam; we report via status().
    using ErrHandlerFn = int (*)(void (*)(const char*, int, const char*, int,
                                          const char*, ...));
    if (auto setHandler = reinterpret_cast<ErrHandlerFn>(
            dlsym(lib, "snd_lib_error_set_handler")))
      setHandler(&silentAlsaError);
    if (!openFn || !setParamsFn || !writeiFn || !closeFn) {
      status = "libasound missing snd_pcm symbols";
      return false;
    }
    // stream=0 playback, mode=0 blocking; format=2 S16_LE, access=3
    // RW_INTERLEAVED, channels=2, rate=48000, softResample=1, latency us.
    if (openFn(&pcm, "default", 0, 0) < 0) {
      status = "ALSA default device open failed";
      freeAlsaConfig();
      return false;
    }
    if (setParamsFn(pcm, 2, 3, 2, kRate, 1, 50000) < 0) {
      status = "ALSA set_params failed";
      closeFn(pcm);
      pcm = nullptr;
      return false;
    }
    status = "";
    return true;
  }

  void renderLoop() {
    std::vector<std::int16_t> block(kFramesPerBlock * 2);
    while (running.load()) {
      {
        std::lock_guard lock(mutex);
        std::fill(block.begin(), block.end(), 0);
        for (auto& [id, v] : voices) {
          (void)id;
          auto it = buffers.find(v.buffer);
          if (it == buffers.end()) { v.done = true; continue; }
          const Buffer& b = it->second;
          std::size_t totalFrames =
              b.format.channels ? b.pcm.size() / b.format.channels : 0;
          if (totalFrames == 0) { v.done = true; continue; }
          double step = double(b.format.sampleRate) / kRate *
                        std::clamp(v.pitch, 0.05f, 8.f);
          float gl = clampGain(v.gain * masterGain) *
                     (v.pan <= 0 ? 1.f : 1.f - v.pan);
          float gr = clampGain(v.gain * masterGain) *
                     (v.pan >= 0 ? 1.f : 1.f + v.pan);
          for (std::size_t f = 0; f < kFramesPerBlock; ++f) {
            if (v.pos >= double(totalFrames)) {
              if (v.loop) v.pos = 0;
              else { v.done = true; break; }
            }
            std::size_t src = std::size_t(v.pos);
            float l = b.pcm[src * b.format.channels] / 32768.f;
            float r = b.format.channels == 2
                          ? b.pcm[src * 2 + 1] / 32768.f
                          : l;
            block[f * 2] = std::int16_t(std::clamp(
                block[f * 2] / 32768.f + l * gl, -1.f, 1.f) * 32767.f);
            block[f * 2 + 1] = std::int16_t(std::clamp(
                block[f * 2 + 1] / 32768.f + r * gr, -1.f, 1.f) * 32767.f);
            v.pos += step;
          }
        }
        std::erase_if(voices, [](const auto& kv) { return kv.second.done; });
      }
      long written = writeiFn(pcm, block.data(), kFramesPerBlock);
      if (written < 0 && recoverFn) recoverFn(pcm, int(written), 1);
    }
  }
#endif
};

DesktopAudioBackend::DesktopAudioBackend() : impl_(std::make_unique<Impl>()) {
#ifdef GV_HAVE_ALSA_DLOPEN
  impl_->deviceOpen = impl_->openDevice();
  if (impl_->deviceOpen) {
    impl_->running.store(true);
    impl_->thread = std::thread([this] { impl_->renderLoop(); });
  }
#else
  impl_->status = "no desktop audio backend on this platform yet";
#endif
}

DesktopAudioBackend::~DesktopAudioBackend() {
#ifdef GV_HAVE_ALSA_DLOPEN
  impl_->running.store(false);
  if (impl_->thread.joinable()) impl_->thread.join();
  if (impl_->pcm && impl_->closeFn) impl_->closeFn(impl_->pcm);
  impl_->freeAlsaConfig();
  if (impl_->lib) dlclose(impl_->lib);
#endif
}

bool DesktopAudioBackend::available() const { return impl_->deviceOpen; }
std::string DesktopAudioBackend::status() const { return impl_->status; }
const char* DesktopAudioBackend::backendName() const {
#ifdef GV_HAVE_ALSA_DLOPEN
  return "alsa(dlopen)";
#else
  return "none";
#endif
}

runtime::Result<std::uint32_t> DesktopAudioBackend::createBuffer(
    runtime::AudioFormat format, std::span<const std::int16_t> pcm) {
  if (!format.valid() || pcm.empty())
    return runtime::Error::make(runtime::ErrorCode::InvalidArgument,
                                "bad audio format or empty PCM");
  std::lock_guard lock(impl_->mutex);
  std::uint32_t id = impl_->nextId++;
  impl_->buffers[id] = {format, {pcm.begin(), pcm.end()}};
  return id;
}
void DesktopAudioBackend::destroyBuffer(std::uint32_t buffer) {
  std::lock_guard lock(impl_->mutex);
  impl_->buffers.erase(buffer);
  std::erase_if(impl_->voices,
                [&](const auto& kv) { return kv.second.buffer == buffer; });
}
runtime::Result<std::uint32_t> DesktopAudioBackend::startVoice(
    const runtime::BackendVoiceParams& p) {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->buffers.count(p.buffer))
    return runtime::Error::make(runtime::ErrorCode::NotFound,
                                "unknown audio buffer");
  std::uint32_t id = impl_->nextId++;
  impl_->voices[id] = {p.buffer, 0, clampGain(p.gain),
                       std::clamp(p.pan, -1.f, 1.f),
                       std::clamp(p.pitch, 0.05f, 8.f), p.loop, false};
  return id;
}
void DesktopAudioBackend::stopVoice(std::uint32_t voice) {
  std::lock_guard lock(impl_->mutex);
  impl_->voices.erase(voice);
}
void DesktopAudioBackend::updateVoice(std::uint32_t voice, float gain,
                                      float pan, float pitch) {
  std::lock_guard lock(impl_->mutex);
  auto it = impl_->voices.find(voice);
  if (it == impl_->voices.end()) return;
  it->second.gain = clampGain(gain);
  it->second.pan = std::clamp(pan, -1.f, 1.f);
  it->second.pitch = std::clamp(pitch, 0.05f, 8.f);
}
void DesktopAudioBackend::setMasterGain(float gain) {
  std::lock_guard lock(impl_->mutex);
  impl_->masterGain = clampGain(gain);
}

}  // namespace gv::desktop
