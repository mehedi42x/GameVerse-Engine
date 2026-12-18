#pragma once
// Module/package binary format + loader (see runtime/README.md for the spec).
//
// Package ("GVPK", little-endian, version 1):
//   header 32B: magic, version u16, headerSize u16, flags u32,
//               entryCount u32, directoryOffset u64, totalSize u64
//   directory:  entryCount records of
//               {nameLen u16, kind u16, offset u64, size u64, crc32 u32,
//                reserved u32, name bytes}
//   blobs:      8-byte aligned, non-overlapping, outside header+directory
// Module ("GVMD", version 1) is one entry kind inside a package:
//   header 44B: magic, version u16, headerSize u16, abiVersion u32,
//               flags u32, importCount u32, exportCount u32,
//               memoryBytes u32, stackBytes u32, stringsOffset u32,
//               codeOffset u32, codeSize u32
//   strings:    imports then exports, each {len u16, bytes}
//   code:       opaque bytes (never executed by this loader; a sandboxed
//               interpreter/JIT host owns execution, native code is refused
//               by policy -- there is deliberately no dlopen path here).
// All parsing is bounds-checked against explicit limits; corrupt input is
// rejected, never partially loaded.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "gv/runtime/core.hpp"
#include "gv/runtime/sandbox_limits.hpp"

namespace gv::runtime {

enum class EntryKind : std::uint16_t {
  Unknown = 0,
  Module = 1,
  Asset = 2,
  Manifest = 3,
  Data = 4,
};

struct PackageLimits {
  std::uint64_t maxPackageBytes = 64ull << 20;
  std::uint32_t maxEntries = 4096;
  std::uint32_t maxNameBytes = 255;
  std::uint64_t maxEntryBytes = 32ull << 20;
};

// Entry names are relative, '/'-separated paths. Rejects absolute paths,
// ".."/"." segments, empty segments, backslashes and control characters.
bool validatePackagePath(std::string_view name);

struct PackageEntry {
  std::string name;
  EntryKind kind = EntryKind::Unknown;
  std::uint64_t offset = 0;
  std::uint64_t size = 0;
  std::uint32_t crc = 0;
};

class Package {
 public:
  Package() = default;
  const std::vector<PackageEntry>& entries() const { return entries_; }
  std::size_t sizeBytes() const { return bytes_.size(); }
  const PackageEntry* findEntry(std::string_view name) const;
  std::optional<std::span<const std::byte>> find(std::string_view name) const;
  bool verifyEntryCrc(const PackageEntry& entry) const;
  bool verifyAllCrc() const;

 private:
  friend Result<Package> loadPackage(std::vector<std::byte>, const PackageLimits&, bool);
  std::vector<std::byte> bytes_;  // owned; entry spans view into this
  std::vector<PackageEntry> entries_;
};

// Takes ownership of the bytes (entry views stay valid for the Package's
// lifetime). verifyCrc=true (default) rejects any entry whose CRC mismatches.
Result<Package> loadPackage(std::vector<std::byte> bytes,
                            const PackageLimits& limits = {}, bool verifyCrc = true);
Result<Package> loadPackage(std::span<const std::byte> bytes,
                            const PackageLimits& limits = {}, bool verifyCrc = true);

class PackageWriter {
 public:
  Status add(std::string name, EntryKind kind, std::span<const std::byte> data);
  // Deterministic: entries are sorted by name, blobs 8-byte aligned.
  Result<std::vector<std::byte>> build(const PackageLimits& limits = {}) const;
  std::size_t entryCount() const { return items_.size(); }

 private:
  struct Item {
    std::string name;
    EntryKind kind;
    std::vector<std::byte> data;
  };
  std::vector<Item> items_;
};

// --- module image ---------------------------------------------------------
struct ModuleImage {
  std::uint32_t abiVersion = 0;
  std::uint32_t memoryBytes = 0;
  std::uint32_t stackBytes = 0;
  std::vector<std::string> imports;
  std::vector<std::string> exports;
  std::span<const std::byte> code;  // view into the parsed buffer
  bool hasExport(std::string_view name) const;
};

Result<std::vector<std::byte>> encodeModule(
    std::uint32_t abiVersion, const std::vector<std::string>& imports,
    const std::vector<std::string>& exports, std::span<const std::byte> code,
    std::uint32_t memoryBytes, std::uint32_t stackBytes);

// Parse + validate a module image against sandbox limits. If allowedImports
// is non-null, imports are deny-by-default checked against it. The returned
// code span views into `bytes`, which must outlive the ModuleImage.
Result<ModuleImage> parseModule(
    std::span<const std::byte> bytes, const SandboxLimits& limits = {},
    const std::unordered_set<std::string>* allowedImports = nullptr,
    std::uint32_t expectedAbiVersion = 0);  // 0 = any

}  // namespace gv::runtime
