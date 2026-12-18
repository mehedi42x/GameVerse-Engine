#pragma once
// Native .gvpkg (formatVersion 2) reader — C++ mirror of
// packages/game-package/src/native.ts. Layout spec lives there and in
// docs/NATIVE_PACKAGE_MIGRATION.md; constants below must stay in sync.
//
// Zero-copy: sections/assets are spans into the caller's buffer (mmap or
// downloaded bytes owned by the platform layer). Every offset/length is
// bounds-checked before use; a hostile container yields ok=false with a
// reason, never UB. Hash verification is injected (IHash in
// gv/cloud_download.hpp) because the engine links no crypto library yet:
// the platform supplies SHA-256 (Android/JNI, host tests).
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gv::gvpkg {

inline constexpr std::uint8_t kMagic[8] = {'G', 'V', 'P', 'K', 'G', 0, 0, 0};
inline constexpr char kTrailerMagic[8] = {'G', 'V', 'P', 'K', 'G', 'E', 'N', 'D'};
inline constexpr std::uint16_t kFormatVersion = 2;
inline constexpr std::size_t kHeaderSize = 64;
inline constexpr std::size_t kSectionEntrySize = 56;
inline constexpr std::size_t kTrailerSize = 40;
inline constexpr std::size_t kMaxSections = 16;
inline constexpr std::size_t kMaxContainerBytes = 128u * 1024u * 1024u;
inline constexpr std::size_t kMaxAssets = 500;

enum class SectionType : std::uint32_t {
  Manifest = 1, Declarations = 2, Index = 3, Assets = 4, Signature = 5,
};

struct Section {
  SectionType type;
  std::span<const std::uint8_t> payload;
  std::span<const std::uint8_t> sha256;  // 32 bytes, from the table
};

struct Asset {
  std::string path;
  std::string kind;
  std::uint64_t offset = 0;  // relative to assets section
  std::uint64_t size = 0;
  std::string sha256Hex;
};

struct Package {
  bool ok = false;
  std::string error;
  std::uint32_t flags = 0;
  std::vector<Section> sections;
  std::vector<Asset> assets;
  std::span<const std::uint8_t> trailerSha256;  // hash of all preceding bytes

  const Section* find(SectionType t) const {
    for (const auto& s : sections) if (s.type == t) return &s;
    return nullptr;
  }
  std::string_view manifestJson() const { return json(SectionType::Manifest); }
  std::string_view declarationsJson() const { return json(SectionType::Declarations); }
  std::span<const std::uint8_t> assetBytes(const Asset& a) const {
    const Section* blob = find(SectionType::Assets);
    if (!blob || a.offset + a.size > blob->payload.size()) return {};
    return blob->payload.subspan(static_cast<std::size_t>(a.offset),
                                 static_cast<std::size_t>(a.size));
  }

 private:
  std::string_view json(SectionType t) const {
    const Section* s = find(t);
    if (!s) return {};
    return {reinterpret_cast<const char*>(s->payload.data()), s->payload.size()};
  }
};

inline bool isNativePackage(std::span<const std::uint8_t> b) {
  return b.size() >= 8 && std::memcmp(b.data(), kMagic, 8) == 0;
}

namespace detail {
inline std::uint16_t u16(std::span<const std::uint8_t> b, std::size_t at) {
  return static_cast<std::uint16_t>(b[at] | (b[at + 1] << 8));
}
inline std::uint32_t u32(std::span<const std::uint8_t> b, std::size_t at) {
  return static_cast<std::uint32_t>(b[at]) |
         (static_cast<std::uint32_t>(b[at + 1]) << 8) |
         (static_cast<std::uint32_t>(b[at + 2]) << 16) |
         (static_cast<std::uint32_t>(b[at + 3]) << 24);
}
inline std::uint64_t u64(std::span<const std::uint8_t> b, std::size_t at) {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | b[at + static_cast<std::size_t>(i)];
  return v;
}
// Minimal bounded scan of the index JSON: entries are converter-produced
// with stable keys, but every value is still range-checked by the caller.
inline bool jsonString(std::string_view s, std::string_view key, std::size_t from,
                       std::string& out, std::size_t& end) {
  const std::string needle = "\"" + std::string(key) + "\":\"";
  const std::size_t p = s.find(needle, from);
  if (p == std::string_view::npos) return false;
  const std::size_t start = p + needle.size();
  const std::size_t close = s.find('"', start);
  if (close == std::string_view::npos || close - start > 256) return false;
  out = std::string(s.substr(start, close - start));
  end = close;
  return true;
}
inline bool jsonUint(std::string_view s, std::string_view key, std::size_t from,
                     std::uint64_t& out, std::size_t& end) {
  const std::string needle = "\"" + std::string(key) + "\":";
  const std::size_t p = s.find(needle, from);
  if (p == std::string_view::npos) return false;
  std::size_t i = p + needle.size();
  if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
  std::uint64_t v = 0;
  for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
    if (v > (UINT64_MAX - 9) / 10) return false;  // overflow
    v = v * 10 + static_cast<std::uint64_t>(s[i] - '0');
  }
  out = v;
  end = i;
  return true;
}
}  // namespace detail

// Structural parse only. Callers MUST then verify trailer + section +
// asset hashes (cloud_download.hpp does this before install/launch).
inline Package parse(std::span<const std::uint8_t> b) {
  Package pkg;
  auto fail = [&](const char* why) { pkg.error = why; return pkg; };
  if (!isNativePackage(b)) return fail("bad magic (not a native v2 .gvpkg)");
  if (b.size() < kHeaderSize + kTrailerSize) return fail("truncated container");
  if (b.size() > kMaxContainerBytes) return fail("container over size limit");
  if (detail::u16(b, 8) != kFormatVersion) return fail("unsupported formatVersion");
  if (detail::u16(b, 10) != kHeaderSize) return fail("bad header size");
  pkg.flags = detail::u32(b, 12);
  // Format v2.0: only bit1 (declarations) is defined. Bit0 claims a
  // signature section, which is reserved/unused and never verified
  // here -- fail closed instead of accepting an unverified claim.
  // Authenticity is the server-published manifest Ed25519 signature.
  if (pkg.flags & ~std::uint32_t{0b10}) {
    return fail("unsupported header flags (signature section reserved in v2.0)");
  }
  const std::uint32_t sectionCount = detail::u32(b, 16);
  const std::uint64_t totalSize = detail::u64(b, 24);
  const std::uint64_t tableOffset = detail::u64(b, 32);
  const std::uint64_t trailerOffset = detail::u64(b, 40);
  if (sectionCount < 1 || sectionCount > kMaxSections) return fail("bad section count");
  if (totalSize != b.size()) return fail("header totalSize != actual size");
  if (tableOffset != kHeaderSize ||
      tableOffset + sectionCount * kSectionEntrySize > b.size()) {
    return fail("section table out of bounds");
  }
  if (trailerOffset + kTrailerSize != b.size() ||
      trailerOffset < tableOffset + sectionCount * kSectionEntrySize) {
    return fail("trailer out of bounds");
  }
  if (std::memcmp(b.data() + trailerOffset + 32, kTrailerMagic, 8) != 0) {
    return fail("bad trailer magic");
  }
  pkg.trailerSha256 = b.subspan(static_cast<std::size_t>(trailerOffset), 32);

  for (std::uint32_t i = 0; i < sectionCount; ++i) {
    const std::size_t at = static_cast<std::size_t>(tableOffset) + i * kSectionEntrySize;
    const auto type = static_cast<SectionType>(detail::u32(b, at));
    if (type != SectionType::Manifest && type != SectionType::Declarations &&
        type != SectionType::Index && type != SectionType::Assets) {
      // Includes Signature (5, reserved/unverified in v2.0) and any
      // unknown/future section type: fail closed.
      return fail("unsupported section type (signature reserved in v2.0)");
    }
    const std::uint64_t offset = detail::u64(b, at + 8);
    const std::uint64_t length = detail::u64(b, at + 16);
    if (pkg.find(type)) return fail("duplicate section type");
    if (offset < tableOffset + sectionCount * kSectionEntrySize ||
        offset > trailerOffset || length > trailerOffset - offset) {
      return fail("section out of bounds");
    }
    pkg.sections.push_back(Section{
        type,
        b.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(length)),
        b.subspan(at + 24, 32)});
  }
  if (!pkg.find(SectionType::Manifest) || !pkg.find(SectionType::Index) ||
      !pkg.find(SectionType::Assets)) {
    return fail("missing required section");
  }

  const Section* index = pkg.find(SectionType::Index);
  const std::string_view indexJson(
      reinterpret_cast<const char*>(index->payload.data()), index->payload.size());
  const std::size_t blobSize = pkg.find(SectionType::Assets)->payload.size();
  std::size_t cursor = 0;
  while (true) {
    Asset a;
    std::size_t end = cursor;
    const std::size_t pathPos = indexJson.find("\"path\":\"", cursor);
    if (pathPos == std::string_view::npos) break;
    if (!detail::jsonString(indexJson, "path", cursor, a.path, end)) break;
    // Converter writes keys sorted (kind,mime,offset,path,sha256,size),
    // so kind/offset precede path: search the enclosing object instead.
    const std::size_t objStart = indexJson.rfind('{', pathPos);
    const std::size_t from = objStart == std::string_view::npos ? cursor : objStart;
    std::size_t e2 = from;
    if (!detail::jsonString(indexJson, "kind", from, a.kind, e2) ||
        !detail::jsonUint(indexJson, "offset", from, a.offset, e2) ||
        !detail::jsonString(indexJson, "sha256", end, a.sha256Hex, e2) ||
        !detail::jsonUint(indexJson, "size", end, a.size, e2)) {
      return fail("malformed asset index entry");
    }
    if (a.path.empty() || a.path.size() > 256 ||
        a.path.find("..") != std::string::npos || a.path.front() == '/' ||
        a.path.find('\\') != std::string::npos) {
      return fail("unsafe asset path in index");
    }
    if (a.offset > blobSize || a.size > blobSize - a.offset) {
      return fail("asset range out of bounds");
    }
    if (pkg.assets.size() >= kMaxAssets) return fail("too many assets");
    pkg.assets.push_back(std::move(a));
    cursor = e2;
  }
  if (pkg.assets.empty()) return fail("asset index is empty");
  pkg.ok = true;
  return pkg;
}

}  // namespace gv::gvpkg
