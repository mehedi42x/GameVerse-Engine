#include "gv/runtime/asset_manager.hpp"

#include <algorithm>

namespace gv::runtime {

void MemoryAssetSource::put(std::string name, std::string kind,
                            std::vector<std::byte> bytes) {
  store_[std::move(name)] = {std::move(kind), std::move(bytes)};
}
void MemoryAssetSource::putText(std::string name, std::string kind,
                                std::string_view text) {
  std::vector<std::byte> bytes;
  for (char c : text) bytes.push_back(static_cast<std::byte>(c));
  put(std::move(name), std::move(kind), std::move(bytes));
}
Result<LoadedAsset> MemoryAssetSource::load(std::string_view name) {
  ++loadCount;
  auto it = store_.find(std::string(name));
  if (it == store_.end())
    return failAs<LoadedAsset>(ErrorCode::NotFound, "asset not in source");
  return it->second;
}

bool AssetManager::makeRoom(std::size_t incoming) {
  if (incoming > budget_) return false;
  while (used_ + incoming > budget_) {
    // Evict the least-recently-used unreferenced Ready asset.
    std::optional<AssetHandle> victim;
    std::uint64_t oldest = UINT64_MAX;
    entries_.forEach([&](AssetHandle h, Entry& e) {
      if (e.refs == 0 && e.state == AssetState::Ready && e.lastUsed < oldest) {
        oldest = e.lastUsed;
        victim = h;
      }
    });
    if (!victim) return false;
    Entry* e = entries_.get(*victim);
    used_ -= e->bytes.size();
    stats_.evictions++;
    stats_.evictedBytes += e->bytes.size();
    byName_.erase(e->name);
    entries_.remove(*victim);
  }
  return true;
}

Result<AssetHandle> AssetManager::insertEntry(Entry entry) {
  if (!validatePackagePath(entry.name))
    return failAs<AssetHandle>(ErrorCode::InvalidArgument, "invalid asset name");
  if (entry.kind.size() > 64)
    return failAs<AssetHandle>(ErrorCode::InvalidArgument, "kind too long");
  if (byName_.contains(entry.name))
    return failAs<AssetHandle>(ErrorCode::AlreadyExists, "asset already cached");
  if (entry.state == AssetState::Ready && !makeRoom(entry.bytes.size()))
    return failAs<AssetHandle>(ErrorCode::CapacityExceeded,
                               "asset exceeds budget");
  std::size_t bytes = entry.state == AssetState::Ready ? entry.bytes.size() : 0;
  entry.refs = 1;
  touch(entry);
  std::string name = entry.name;
  AssetHandle handle = entries_.insert(std::move(entry));
  byName_[name] = handle;
  used_ += bytes;
  return handle;
}

Result<AssetHandle> AssetManager::registerAsset(std::string name,
                                                std::string kind,
                                                std::vector<std::byte> bytes) {
  Entry entry;
  entry.name = std::move(name);
  entry.kind = std::move(kind);
  entry.bytes = std::move(bytes);
  entry.state = AssetState::Ready;
  return insertEntry(std::move(entry));
}

Result<AssetHandle> AssetManager::acquire(std::string_view name) {
  if (auto existing = find(name)) {
    Entry* e = entries_.get(*existing);
    if (e->state == AssetState::Failed)
      return failAs<AssetHandle>(ErrorCode::Unavailable, e->error);
    if (e->state == AssetState::Pending) {
      // Fall through to synchronous completion below via pump of this entry:
      // simplest correct route is to load it now.
      pump(pendingCount());
      e = entries_.get(*existing);
      if (!e || e->state != AssetState::Ready)
        return failAs<AssetHandle>(ErrorCode::Unavailable,
                                   e ? e->error : "asset evicted");
    }
    e->refs++;
    touch(*e);
    stats_.hits++;
    return *existing;
  }
  stats_.misses++;
  if (!source_)
    return failAs<AssetHandle>(ErrorCode::Unavailable, "no asset source");
  if (!validatePackagePath(name))
    return failAs<AssetHandle>(ErrorCode::InvalidArgument, "invalid asset name");
  auto loaded = source_->load(name);
  if (!loaded) {
    stats_.loadFailures++;
    return Result<AssetHandle>(loaded.error());
  }
  stats_.loads++;
  Entry entry;
  entry.name = std::string(name);
  entry.kind = loaded.value().kind;
  entry.bytes = std::move(loaded.value().bytes);
  entry.state = AssetState::Ready;
  return insertEntry(std::move(entry));
}

Result<AssetHandle> AssetManager::request(std::string_view name) {
  if (auto existing = find(name)) {
    Entry* e = entries_.get(*existing);
    e->refs++;
    touch(*e);
    stats_.hits++;
    return *existing;
  }
  stats_.misses++;
  Entry entry;
  entry.name = std::string(name);
  entry.state = AssetState::Pending;
  return insertEntry(std::move(entry));
}

std::size_t AssetManager::pendingCount() const {
  std::size_t n = 0;
  const_cast<SlotMap<Entry>&>(entries_).forEach(
      [&](AssetHandle, Entry& e) {
        if (e.state == AssetState::Pending) ++n;
      });
  return n;
}

std::size_t AssetManager::pump(std::size_t maxJobs) {
  std::size_t done = 0;
  // Collect first: loading may evict other entries.
  std::vector<AssetHandle> pending;
  entries_.forEach([&](AssetHandle h, Entry& e) {
    if (e.state == AssetState::Pending) pending.push_back(h);
  });
  for (AssetHandle h : pending) {
    if (done >= maxJobs) break;
    Entry* e = entries_.get(h);
    if (!e || e->state != AssetState::Pending) continue;
    ++done;
    if (!source_) {
      e->state = AssetState::Failed;
      e->error = "no asset source";
      stats_.loadFailures++;
      continue;
    }
    auto loaded = source_->load(e->name);
    if (!loaded) {
      e->state = AssetState::Failed;
      e->error = loaded.error().message;
      stats_.loadFailures++;
      continue;
    }
    if (!makeRoom(loaded.value().bytes.size())) {
      e->state = AssetState::Failed;
      e->error = "asset exceeds budget";
      stats_.loadFailures++;
      continue;
    }
    // makeRoom may have evicted entries but never this one (refs >= 1 for
    // requested assets; a released pending entry has refs 0 but is Pending,
    // and only Ready entries are evictable).
    e = entries_.get(h);
    if (!e) continue;
    e->kind = loaded.value().kind;
    e->bytes = std::move(loaded.value().bytes);
    e->state = AssetState::Ready;
    used_ += e->bytes.size();
    stats_.loads++;
    touch(*e);
  }
  return done;
}

bool AssetManager::retain(AssetHandle handle) {
  Entry* e = entries_.get(handle);
  if (!e || e->refs == UINT32_MAX) return false;
  e->refs++;
  touch(*e);
  return true;
}
bool AssetManager::release(AssetHandle handle) {
  Entry* e = entries_.get(handle);
  if (!e || e->refs == 0) return false;
  e->refs--;
  return true;
}
std::optional<AssetView> AssetManager::get(AssetHandle handle) const {
  const Entry* e = entries_.get(handle);
  if (!e) return std::nullopt;
  return AssetView{e->name, e->kind, e->state,
                   std::span<const std::byte>(e->bytes), e->refs, e->error};
}
std::optional<AssetHandle> AssetManager::find(std::string_view name) const {
  auto it = byName_.find(std::string(name));
  if (it == byName_.end()) return std::nullopt;
  if (!entries_.get(it->second)) return std::nullopt;
  return it->second;
}
bool AssetManager::retry(std::string_view name) {
  auto h = find(name);
  if (!h) return false;
  Entry* e = entries_.get(*h);
  if (e->state != AssetState::Failed) return false;
  byName_.erase(e->name);
  return entries_.remove(*h);
}
std::size_t AssetManager::evictUnused() {
  std::vector<AssetHandle> victims;
  entries_.forEach([&](AssetHandle h, Entry& e) {
    if (e.refs == 0 && e.state == AssetState::Ready) victims.push_back(h);
  });
  std::size_t freed = 0;
  for (AssetHandle h : victims) {
    Entry* e = entries_.get(h);
    if (!e) continue;
    freed += e->bytes.size();
    used_ -= e->bytes.size();
    stats_.evictions++;
    stats_.evictedBytes += e->bytes.size();
    byName_.erase(e->name);
    entries_.remove(h);
  }
  return freed;
}

}  // namespace gv::runtime
