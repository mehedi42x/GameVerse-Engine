#include "gv/runtime/package.hpp"

#include <algorithm>
#include <cstring>

namespace gv::runtime {
namespace {

// Explicit little-endian encode/decode: the format is identical on every
// host, and no unaligned/aliasing loads ever touch untrusted bytes.
void putU16(std::vector<std::byte>& out, std::uint16_t v) {
  out.push_back(static_cast<std::byte>(v & 0xFF));
  out.push_back(static_cast<std::byte>((v >> 8) & 0xFF));
}
void putU32(std::vector<std::byte>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void putU64(std::vector<std::byte>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void patchU64(std::vector<std::byte>& out, std::size_t at, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out[at + i] = static_cast<std::byte>((v >> (8 * i)) & 0xFF);
}
std::uint16_t getU16(std::span<const std::byte> b, std::size_t at) {
  return static_cast<std::uint16_t>(std::to_integer<unsigned>(b[at]) |
                                    (std::to_integer<unsigned>(b[at + 1]) << 8));
}
std::uint32_t getU32(std::span<const std::byte> b, std::size_t at) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i)
    v |= static_cast<std::uint32_t>(std::to_integer<unsigned>(b[at + i]))
         << (8 * i);
  return v;
}
std::uint64_t getU64(std::span<const std::byte> b, std::size_t at) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= static_cast<std::uint64_t>(std::to_integer<unsigned>(b[at + i]))
         << (8 * i);
  return v;
}
bool magicIs(std::span<const std::byte> b, const char (&magic)[5]) {
  return b.size() >= 4 && std::memcmp(b.data(), magic, 4) == 0;
}
void alignTo(std::vector<std::byte>& out, std::size_t alignment) {
  while (out.size() % alignment != 0) out.push_back(std::byte{0});
}
bool rangesOverlap(std::uint64_t aOff, std::uint64_t aSize, std::uint64_t bOff,
                   std::uint64_t bSize) {
  if (aSize == 0 || bSize == 0) return false;
  return aOff < bOff + bSize && bOff < aOff + aSize;
}

constexpr std::size_t kPackageHeader = 32;
constexpr std::size_t kModuleHeader = 44;
constexpr std::uint16_t kFormatVersion = 1;

}  // namespace

bool validatePackagePath(std::string_view name) {
  if (name.empty() || name.size() > 1024) return false;
  if (name.front() == '/' || name.back() == '/') return false;
  std::size_t segStart = 0;
  for (std::size_t i = 0; i <= name.size(); ++i) {
    if (i == name.size() || name[i] == '/') {
      std::string_view seg = name.substr(segStart, i - segStart);
      if (seg.empty() || seg == "." || seg == "..") return false;
      segStart = i + 1;
    } else {
      unsigned char c = static_cast<unsigned char>(name[i]);
      if (c < 0x20 || c == 0x7F || c == '\\' || c == ':') return false;
    }
  }
  return true;
}

const PackageEntry* Package::findEntry(std::string_view name) const {
  for (const auto& e : entries_)
    if (e.name == name) return &e;
  return nullptr;
}
std::optional<std::span<const std::byte>> Package::find(
    std::string_view name) const {
  const PackageEntry* e = findEntry(name);
  if (!e) return std::nullopt;
  return std::span<const std::byte>(bytes_.data() + e->offset,
                                    static_cast<std::size_t>(e->size));
}
bool Package::verifyEntryCrc(const PackageEntry& entry) const {
  if (entry.offset + entry.size > bytes_.size()) return false;
  return crc32(std::span<const std::byte>(
             bytes_.data() + entry.offset,
             static_cast<std::size_t>(entry.size))) == entry.crc;
}
bool Package::verifyAllCrc() const {
  for (const auto& e : entries_)
    if (!verifyEntryCrc(e)) return false;
  return true;
}

Result<Package> loadPackage(std::span<const std::byte> bytes,
                            const PackageLimits& limits, bool verifyCrc) {
  return loadPackage(std::vector<std::byte>(bytes.begin(), bytes.end()), limits,
                     verifyCrc);
}

Result<Package> loadPackage(std::vector<std::byte> bytes, const PackageLimits& limits,
                            bool verifyCrc) {
  auto bad = [](const char* msg) {
    return failAs<Package>(ErrorCode::CorruptData, msg);
  };
  std::span<const std::byte> b(bytes);
  if (b.size() > limits.maxPackageBytes)
    return failAs<Package>(ErrorCode::CapacityExceeded, "package too large");
  if (b.size() < kPackageHeader) return bad("package truncated (header)");
  if (!magicIs(b, "GVPK")) return bad("bad package magic");
  if (getU16(b, 4) != kFormatVersion)
    return failAs<Package>(ErrorCode::UnsupportedVersion,
                           "unsupported package version");
  if (getU16(b, 6) != kPackageHeader) return bad("bad header size");
  if (getU32(b, 8) != 0) return bad("unknown package flags");
  std::uint32_t count = getU32(b, 12);
  std::uint64_t dirOffset = getU64(b, 16);
  std::uint64_t totalSize = getU64(b, 24);
  if (count > limits.maxEntries)
    return failAs<Package>(ErrorCode::CapacityExceeded, "too many entries");
  if (totalSize != b.size()) return bad("total size mismatch");
  if (dirOffset < kPackageHeader || dirOffset > b.size())
    return bad("directory offset out of range");

  Package pkg;
  std::size_t cursor = static_cast<std::size_t>(dirOffset);
  std::uint64_t dirEnd = dirOffset;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (cursor + 32 > b.size()) return bad("directory truncated");
    std::uint16_t nameLen = getU16(b, cursor);
    std::uint16_t kind = getU16(b, cursor + 2);
    std::uint64_t offset = getU64(b, cursor + 4);
    std::uint64_t size = getU64(b, cursor + 12);
    std::uint32_t crc = getU32(b, cursor + 20);
    if (getU32(b, cursor + 24) != 0 || getU32(b, cursor + 28) != 0)
      return bad("reserved directory field nonzero");
    cursor += 32;
    if (nameLen == 0 || nameLen > limits.maxNameBytes)
      return bad("entry name length out of range");
    if (cursor + nameLen > b.size()) return bad("entry name truncated");
    std::string name(reinterpret_cast<const char*>(b.data() + cursor), nameLen);
    cursor += nameLen;
    if (!validatePackagePath(name)) return bad("invalid entry name");
    if (kind > static_cast<std::uint16_t>(EntryKind::Data))
      return bad("unknown entry kind");
    if (size > limits.maxEntryBytes)
      return failAs<Package>(ErrorCode::CapacityExceeded, "entry too large");
    if (offset > b.size() || size > b.size() - offset)
      return bad("entry range out of bounds");
    if (size > 0 && offset % 8 != 0) return bad("entry not 8-byte aligned");
    if (pkg.findEntry(name))
      return failAs<Package>(ErrorCode::AlreadyExists, "duplicate entry name");
    pkg.entries_.push_back(
        {std::move(name), static_cast<EntryKind>(kind), offset, size, crc});
    dirEnd = cursor;
  }
  // Blobs must not overlap the header, the directory, or each other.
  for (const auto& e : pkg.entries_) {
    if (rangesOverlap(e.offset, e.size, 0, dirEnd))
      return bad("entry overlaps header/directory");
    for (const auto& other : pkg.entries_) {
      if (&e == &other) continue;
      if (rangesOverlap(e.offset, e.size, other.offset, other.size))
        return bad("entries overlap");
    }
  }
  pkg.bytes_ = std::move(bytes);
  if (verifyCrc && !pkg.verifyAllCrc()) return bad("entry CRC mismatch");
  return pkg;
}

Status PackageWriter::add(std::string name, EntryKind kind,
                          std::span<const std::byte> data) {
  if (!validatePackagePath(name))
    return fail(ErrorCode::InvalidArgument, "invalid entry name");
  for (const auto& item : items_)
    if (item.name == name)
      return fail(ErrorCode::AlreadyExists, "duplicate entry name");
  items_.push_back(
      {std::move(name), kind, std::vector<std::byte>(data.begin(), data.end())});
  return {};
}

Result<std::vector<std::byte>> PackageWriter::build(const PackageLimits& limits) const {
  if (items_.size() > limits.maxEntries)
    return failAs<std::vector<std::byte>>(ErrorCode::CapacityExceeded,
                                          "too many entries");
  std::vector<const Item*> sorted;
  for (const auto& item : items_) sorted.push_back(&item);
  std::sort(sorted.begin(), sorted.end(),
            [](const Item* a, const Item* b) { return a->name < b->name; });
  for (const Item* item : sorted) {
    if (item->name.size() > limits.maxNameBytes)
      return failAs<std::vector<std::byte>>(ErrorCode::CapacityExceeded,
                                            "entry name too long");
    if (item->data.size() > limits.maxEntryBytes)
      return failAs<std::vector<std::byte>>(ErrorCode::CapacityExceeded,
                                            "entry too large");
  }
  std::uint64_t dirSize = 0;
  for (const Item* item : sorted) dirSize += 32 + item->name.size();
  std::uint64_t blobStart = kPackageHeader + dirSize;
  blobStart = (blobStart + 7) & ~std::uint64_t{7};

  std::vector<std::byte> out;
  out.insert(out.end(), {std::byte{'G'}, std::byte{'V'}, std::byte{'P'},
                         std::byte{'K'}});
  putU16(out, kFormatVersion);
  putU16(out, static_cast<std::uint16_t>(kPackageHeader));
  putU32(out, 0);  // flags
  putU32(out, static_cast<std::uint32_t>(sorted.size()));
  putU64(out, kPackageHeader);  // directory offset
  putU64(out, 0);               // total size, patched below

  std::uint64_t offset = blobStart;
  std::vector<std::uint64_t> offsets;
  for (const Item* item : sorted) {
    offsets.push_back(offset);
    offset += item->data.size();
    offset = (offset + 7) & ~std::uint64_t{7};
  }
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    const Item* item = sorted[i];
    putU16(out, static_cast<std::uint16_t>(item->name.size()));
    putU16(out, static_cast<std::uint16_t>(item->kind));
    putU64(out, offsets[i]);
    putU64(out, item->data.size());
    putU32(out, crc32(item->data));
    putU32(out, 0);
    putU32(out, 0);
    for (char c : item->name) out.push_back(static_cast<std::byte>(c));
  }
  alignTo(out, 8);
  for (const Item* item : sorted) {
    out.insert(out.end(), item->data.begin(), item->data.end());
    alignTo(out, 8);
  }
  if (!sorted.empty() && sorted.back()->data.empty()) {
    // Trailing alignment padding after an empty last blob is harmless, but
    // keep totalSize exact either way (patched from out.size()).
  }
  if (out.size() > limits.maxPackageBytes)
    return failAs<std::vector<std::byte>>(ErrorCode::CapacityExceeded,
                                          "package too large");
  patchU64(out, 24, out.size());
  return out;
}

bool ModuleImage::hasExport(std::string_view name) const {
  return std::find(exports.begin(), exports.end(), name) != exports.end();
}

namespace {
bool validSymbolName(std::string_view s) {
  if (s.empty() || s.size() > 128) return false;
  for (char ch : s) {
    unsigned char c = static_cast<unsigned char>(ch);
    bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '$';
    if (!ok) return false;
  }
  return true;
}
}  // namespace

Result<std::vector<std::byte>> encodeModule(
    std::uint32_t abiVersion, const std::vector<std::string>& imports,
    const std::vector<std::string>& exports, std::span<const std::byte> code,
    std::uint32_t memoryBytes, std::uint32_t stackBytes) {
  for (const auto& s : imports)
    if (!validSymbolName(s))
      return failAs<std::vector<std::byte>>(ErrorCode::InvalidArgument,
                                            "invalid import name");
  for (const auto& s : exports)
    if (!validSymbolName(s))
      return failAs<std::vector<std::byte>>(ErrorCode::InvalidArgument,
                                            "invalid export name");
  std::vector<std::byte> strings;
  for (const auto* list : {&imports, &exports})
    for (const auto& s : *list) {
      putU16(strings, static_cast<std::uint16_t>(s.size()));
      for (char c : s) strings.push_back(static_cast<std::byte>(c));
    }
  std::uint32_t codeOffset =
      static_cast<std::uint32_t>(kModuleHeader + strings.size());
  std::vector<std::byte> out;
  out.insert(out.end(), {std::byte{'G'}, std::byte{'V'}, std::byte{'M'},
                         std::byte{'D'}});
  putU16(out, kFormatVersion);
  putU16(out, static_cast<std::uint16_t>(kModuleHeader));
  putU32(out, abiVersion);
  putU32(out, 0);  // flags
  putU32(out, static_cast<std::uint32_t>(imports.size()));
  putU32(out, static_cast<std::uint32_t>(exports.size()));
  putU32(out, memoryBytes);
  putU32(out, stackBytes);
  putU32(out, static_cast<std::uint32_t>(kModuleHeader));  // strings offset
  putU32(out, codeOffset);
  putU32(out, static_cast<std::uint32_t>(code.size()));
  out.insert(out.end(), strings.begin(), strings.end());
  out.insert(out.end(), code.begin(), code.end());
  return out;
}

Result<ModuleImage> parseModule(
    std::span<const std::byte> b, const SandboxLimits& rawLimits,
    const std::unordered_set<std::string>* allowedImports,
    std::uint32_t expectedAbiVersion) {
  SandboxLimits limits = clampSandboxLimits(rawLimits);
  auto bad = [](const char* msg) {
    return failAs<ModuleImage>(ErrorCode::CorruptData, msg);
  };
  if (b.size() > limits.maxModuleBytes)
    return failAs<ModuleImage>(ErrorCode::CapacityExceeded, "module too large");
  if (b.size() < kModuleHeader) return bad("module truncated (header)");
  if (!magicIs(b, "GVMD")) return bad("bad module magic");
  if (getU16(b, 4) != kFormatVersion)
    return failAs<ModuleImage>(ErrorCode::UnsupportedVersion,
                               "unsupported module version");
  if (getU16(b, 6) != kModuleHeader) return bad("bad header size");
  ModuleImage img;
  img.abiVersion = getU32(b, 8);
  if (expectedAbiVersion != 0 && img.abiVersion != expectedAbiVersion)
    return failAs<ModuleImage>(ErrorCode::UnsupportedVersion, "ABI mismatch");
  if (getU32(b, 12) != 0) return bad("unknown module flags");
  std::uint32_t importCount = getU32(b, 16);
  std::uint32_t exportCount = getU32(b, 20);
  img.memoryBytes = getU32(b, 24);
  img.stackBytes = getU32(b, 28);
  std::uint32_t stringsOffset = getU32(b, 32);
  std::uint32_t codeOffset = getU32(b, 36);
  std::uint32_t codeSize = getU32(b, 40);
  if (importCount > limits.maxImports || exportCount > limits.maxExports)
    return failAs<ModuleImage>(ErrorCode::CapacityExceeded,
                               "too many imports/exports");
  if (img.memoryBytes > limits.memoryBytes || img.stackBytes > limits.stackBytes)
    return failAs<ModuleImage>(ErrorCode::BudgetExceeded,
                               "declared memory/stack over limit");
  if (stringsOffset != kModuleHeader) return bad("strings offset invalid");
  if (codeOffset < stringsOffset || codeOffset > b.size())
    return bad("code offset out of range");
  if (codeSize != b.size() - codeOffset) return bad("code size mismatch");

  std::size_t cursor = stringsOffset;
  auto readNames = [&](std::uint32_t count,
                       std::vector<std::string>& out) -> bool {
    std::unordered_set<std::string> seen;
    for (std::uint32_t i = 0; i < count; ++i) {
      if (cursor + 2 > codeOffset) return false;
      std::uint16_t len = getU16(b, cursor);
      cursor += 2;
      if (len == 0 || len > 128 || cursor + len > codeOffset) return false;
      std::string name(reinterpret_cast<const char*>(b.data() + cursor), len);
      cursor += len;
      if (!validSymbolName(name)) return false;
      if (!seen.insert(name).second) return false;
      out.push_back(std::move(name));
    }
    return true;
  };
  if (!readNames(importCount, img.imports)) return bad("invalid import table");
  if (!readNames(exportCount, img.exports)) return bad("invalid export table");
  if (cursor != codeOffset) return bad("string table size mismatch");
  if (allowedImports) {
    Status st = validateImports(img.imports, *allowedImports, limits);
    if (!st) return Result<ModuleImage>(st.error());
  }
  img.code = b.subspan(codeOffset, codeSize);
  return img;
}

}  // namespace gv::runtime
