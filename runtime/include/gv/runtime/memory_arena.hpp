#pragma once
// Bump (arena) allocator over one fixed backing buffer: O(1) allocation,
// checkpoint/rollback, whole-arena reset. Individual frees do not exist and
// destructors are not run by the arena -- use it for trivially destructible
// or manually destroyed data (per-frame / per-load scratch).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

#include "gv/runtime/core.hpp"

namespace gv::runtime {

class Arena {
 public:
  struct Marker {
    std::size_t offset = 0;
  };

  explicit Arena(std::size_t capacityBytes)
      : capacity_(capacityBytes),
        buffer_(capacityBytes ? new std::byte[capacityBytes] : nullptr) {}
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&&) = delete;
  Arena& operator=(Arena&&) = delete;

  // Returns nullptr on overflow or invalid alignment (never throws, never
  // grows: the capacity is the budget).
  void* allocate(std::size_t bytes, std::size_t alignment = alignof(void*)) {
    if (!buffer_ || alignment == 0 || (alignment & (alignment - 1)) != 0)
      return nullptr;
    std::size_t base = reinterpret_cast<std::uintptr_t>(buffer_.get());
    std::size_t addr = base + offset_;
    std::size_t aligned = (addr + alignment - 1) & ~(alignment - 1);
    std::size_t pad = aligned - addr;
    if (bytes > capacity_ || pad > capacity_ - offset_ ||
        bytes > capacity_ - offset_ - pad)
      return nullptr;
    offset_ += pad + bytes;
    if (offset_ > peak_) peak_ = offset_;
    ++allocations_;
    std::byte* basePtr = buffer_.get();
    std::byte* result = basePtr + (offset_ - bytes);
    return static_cast<void*>(result);
  }

  std::span<std::byte> allocateBytes(std::size_t bytes,
                                     std::size_t alignment = 1) {
    void* p = allocate(bytes, alignment);
    if (!p) return {};
    return {static_cast<std::byte*>(p), bytes};
  }

  template <typename T>
  std::span<T> allocateArray(std::size_t count) {
    static_assert(std::is_trivially_destructible_v<T>,
                  "arena does not run destructors");
    if (count > SIZE_MAX / sizeof(T)) return {};
    void* p = allocate(count * sizeof(T), alignof(T));
    if (!p) return {};
    T* arr = static_cast<T*>(p);
    for (std::size_t i = 0; i < count; ++i) new (&arr[i]) T();
    return {arr, count};
  }

  Marker mark() const { return {offset_}; }
  // Roll back to a previous marker. Markers from after a reset, or beyond
  // current usage, are rejected.
  bool rollback(Marker m) {
    if (m.offset > offset_) return false;
    offset_ = m.offset;
    return true;
  }
  void reset() { offset_ = 0; }

  std::size_t capacity() const { return capacity_; }
  std::size_t used() const { return offset_; }
  std::size_t remaining() const { return capacity_ - offset_; }
  std::size_t peakUsed() const { return peak_; }
  std::uint64_t allocationCount() const { return allocations_; }
  bool owns(const void* p) const {
    if (!buffer_ || !p) return false;
    auto addr = reinterpret_cast<std::uintptr_t>(p);
    auto base = reinterpret_cast<std::uintptr_t>(buffer_.get());
    return addr >= base && addr < base + capacity_;
  }

 private:
  std::size_t capacity_;
  std::unique_ptr<std::byte[]> buffer_;
  std::size_t offset_ = 0, peak_ = 0;
  std::uint64_t allocations_ = 0;
};

// RAII checkpoint: rolls the arena back on scope exit unless released.
class ArenaScope {
 public:
  explicit ArenaScope(Arena& arena) : arena_(arena), marker_(arena.mark()) {}
  ~ArenaScope() {
    if (active_) arena_.rollback(marker_);
  }
  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;
  void release() { active_ = false; }

 private:
  Arena& arena_;
  Arena::Marker marker_;
  bool active_ = true;
};

}  // namespace gv::runtime
