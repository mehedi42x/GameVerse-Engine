#pragma once
// Asset manager: named byte assets with generational handles, refcounting,
// a byte budget with LRU eviction of unreferenced assets, synchronous or
// queued (pump-driven) loading through a pluggable source, and stats.
// Asset "kind" is an opaque caller string; bytes are never interpreted.
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gv/runtime/core.hpp"
#include "gv/runtime/package.hpp"  // validatePackagePath for asset names

namespace gv::runtime {

using AssetHandle = Handle;

struct LoadedAsset {
  std::string kind;
  std::vector<std::byte> bytes;
};

class IAssetSource {
 public:
  virtual ~IAssetSource() = default;
  virtual Result<LoadedAsset> load(std::string_view name) = 0;
};

// In-memory source (tests, tools, package-backed adapters can wrap this).
class MemoryAssetSource : public IAssetSource {
 public:
  void put(std::string name, std::string kind, std::vector<std::byte> bytes);
  void putText(std::string name, std::string kind, std::string_view text);
  Result<LoadedAsset> load(std::string_view name) override;
  int loadCount = 0;

 private:
  std::map<std::string, LoadedAsset> store_;
};

enum class AssetState { Pending, Ready, Failed };

struct AssetView {
  std::string name;
  std::string kind;
  AssetState state = AssetState::Pending;
  std::span<const std::byte> bytes;  // valid while the asset stays cached
  std::uint32_t refs = 0;
  std::string error;  // when Failed
};

struct AssetStats {
  std::uint64_t hits = 0, misses = 0, loads = 0, loadFailures = 0;
  std::uint64_t evictions = 0, evictedBytes = 0;
};

class AssetManager {
 public:
  explicit AssetManager(std::size_t budgetBytes = 64ull << 20,
                        IAssetSource* source = nullptr)
      : budget_(budgetBytes), source_(source) {}
  void setSource(IAssetSource* source) { source_ = source; }
  void setBudget(std::size_t budgetBytes) { budget_ = budgetBytes; }
  std::size_t budget() const { return budget_; }
  std::size_t usedBytes() const { return used_; }
  std::size_t assetCount() const { return entries_.size(); }
  const AssetStats& stats() const { return stats_; }

  // Insert already-loaded bytes. Returned handle owns one reference.
  Result<AssetHandle> registerAsset(std::string name, std::string kind,
                                    std::vector<std::byte> bytes);
  // Cached -> retain (+1 ref). Absent -> load via source now (+1 ref).
  Result<AssetHandle> acquire(std::string_view name);
  // Like acquire, but absent assets become Pending until pump() loads them.
  Result<AssetHandle> request(std::string_view name);
  // Process up to maxJobs pending loads; returns jobs completed.
  std::size_t pump(std::size_t maxJobs = 1);
  std::size_t pendingCount() const;

  bool retain(AssetHandle handle);
  bool release(AssetHandle handle);  // refcount--; evictable at 0
  std::optional<AssetView> get(AssetHandle handle) const;
  std::optional<AssetHandle> find(std::string_view name) const;  // no ref change
  // Drop a Failed entry so the next acquire retries the source.
  bool retry(std::string_view name);
  // Evict every unreferenced Ready asset; returns bytes freed.
  std::size_t evictUnused();

 private:
  struct Entry {
    std::string name, kind, error;
    std::vector<std::byte> bytes;
    AssetState state = AssetState::Pending;
    std::uint32_t refs = 0;
    std::uint64_t lastUsed = 0;
  };
  Result<AssetHandle> insertEntry(Entry entry);
  bool makeRoom(std::size_t incomingBytes);
  void touch(Entry& e) { e.lastUsed = ++tick_; }

  std::size_t budget_;
  IAssetSource* source_;
  SlotMap<Entry> entries_;
  std::map<std::string, AssetHandle> byName_;
  std::size_t used_ = 0;
  std::uint64_t tick_ = 0;
  AssetStats stats_;
};

// RAII reference: releases on destruction.
class AssetRef {
 public:
  AssetRef() = default;
  AssetRef(AssetManager& manager, AssetHandle handle)
      : manager_(&manager), handle_(handle) {}
  ~AssetRef() { reset(); }
  AssetRef(const AssetRef&) = delete;
  AssetRef& operator=(const AssetRef&) = delete;
  AssetRef(AssetRef&& o) noexcept : manager_(o.manager_), handle_(o.handle_) {
    o.manager_ = nullptr;
  }
  AssetRef& operator=(AssetRef&& o) noexcept {
    if (this != &o) {
      reset();
      manager_ = o.manager_;
      handle_ = o.handle_;
      o.manager_ = nullptr;
    }
    return *this;
  }
  void reset() {
    if (manager_ && handle_.valid()) manager_->release(handle_);
    manager_ = nullptr;
    handle_ = {};
  }
  AssetHandle handle() const { return handle_; }
  explicit operator bool() const { return manager_ && handle_.valid(); }

 private:
  AssetManager* manager_ = nullptr;
  AssetHandle handle_{};
};

}  // namespace gv::runtime
