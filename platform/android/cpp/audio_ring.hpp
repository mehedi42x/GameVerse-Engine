#pragma once
// Single-producer / single-consumer ring buffer of interleaved float32
// audio frames between gv::audio::IAudioBackend::write() (producer:
// game/mixer thread) and the AAudio data callback (consumer: audio
// thread, must never block or allocate).
//
// Capacity is a power of two frames; indices are monotonic counters so
// full/empty is unambiguous. Overflow drops the newest frames and
// counts them -- the callback would rather play silence than stall.
// Header-only/platform-free for host tests.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gv::host {

class AudioRing {
 public:
  // frames_capacity must be a power of two >= 64; rounded up if not.
  explicit AudioRing(std::size_t frames_capacity = 8192, int channels = 2)
      : channels_(channels < 1 ? 1 : (channels > 2 ? 2 : channels)) {
    std::size_t cap = 64;
    while (cap < frames_capacity) cap <<= 1;
    mask_ = cap - 1;
    buffer_.assign(cap * std::size_t(channels_), 0.f);
  }

  int channels() const { return channels_; }
  std::size_t capacityFrames() const { return mask_ + 1; }
  std::uint64_t droppedFrames() const {
    return dropped_.load(std::memory_order_relaxed);
  }

  std::size_t availableFrames() const {
    std::size_t head = head_.load(std::memory_order_acquire);
    std::size_t tail = tail_.load(std::memory_order_acquire);
    return head - tail;
  }

  // Producer side. Returns frames accepted; the rest are dropped and
  // counted. `interleaved` length must be a multiple of channels().
  std::size_t write(std::span<const float> interleaved) {
    std::size_t frames = interleaved.size() / std::size_t(channels_);
    std::size_t head = head_.load(std::memory_order_relaxed);
    std::size_t tail = tail_.load(std::memory_order_acquire);
    std::size_t free_frames = capacityFrames() - (head - tail);
    std::size_t accept = frames < free_frames ? frames : free_frames;
    for (std::size_t i = 0; i < accept; ++i) {
      std::size_t slot = (head + i) & mask_;
      for (int ch = 0; ch < channels_; ++ch)
        buffer_[slot * std::size_t(channels_) + std::size_t(ch)] =
            interleaved[i * std::size_t(channels_) + std::size_t(ch)];
    }
    head_.store(head + accept, std::memory_order_release);
    if (accept < frames)
      dropped_.fetch_add(frames - accept, std::memory_order_relaxed);
    return accept;
  }

  // Consumer side (audio callback). Fills `out` completely, padding
  // with silence on underrun; returns frames of real data copied.
  std::size_t read(float* out, std::size_t frames) {
    std::size_t tail = tail_.load(std::memory_order_relaxed);
    std::size_t head = head_.load(std::memory_order_acquire);
    std::size_t available = head - tail;
    std::size_t copy = frames < available ? frames : available;
    for (std::size_t i = 0; i < copy; ++i) {
      std::size_t slot = (tail + i) & mask_;
      for (int ch = 0; ch < channels_; ++ch)
        out[i * std::size_t(channels_) + std::size_t(ch)] =
            buffer_[slot * std::size_t(channels_) + std::size_t(ch)];
    }
    for (std::size_t i = copy; i < frames; ++i)
      for (int ch = 0; ch < channels_; ++ch)
        out[i * std::size_t(channels_) + std::size_t(ch)] = 0.f;
    tail_.store(tail + copy, std::memory_order_release);
    return copy;
  }

  void clear() {
    tail_.store(head_.load(std::memory_order_acquire),
                std::memory_order_release);
  }

 private:
  int channels_;
  std::size_t mask_ = 0;
  std::vector<float> buffer_;
  std::atomic<std::size_t> head_{0};  // producer counter (frames)
  std::atomic<std::size_t> tail_{0};  // consumer counter (frames)
  std::atomic<std::uint64_t> dropped_{0};
};

}  // namespace gv::host
