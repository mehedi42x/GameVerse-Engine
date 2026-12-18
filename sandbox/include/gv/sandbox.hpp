#pragma once
// GameVerse script sandbox: ABI/package validation + fuel/memory limits.
// This is the native host-side gate for developer modules (Phase 5/7).
// Honest scope: validates a module *descriptor* (manifest of a WASM module:
// imports/exports/memory) and enforces execution budgets. The WASM runtime
// itself (WAMR/wasm3/Wasmtime) is not yet integrated — see
// docs/GAMEVERSE_SCRIPT_SANDBOX.md. Untrusted native code is never loaded.
// Deny by default: exact import/export allowlists, capability per import,
// hard ceilings no caller-supplied Limits can raise.
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "gv/bounds.hpp"
#include "gv/isolation.hpp"
#include "gv/sdk.hpp"
#include "gv/sdk_validation.hpp"

namespace gv::sandbox {

struct Limits {
  std::uint64_t fuel = 200000;          // instruction/step budget per call
  std::uint32_t memory_bytes = 4u << 20;  // 4 MiB linear memory cap
  std::uint32_t stack_bytes = 64u << 10;  // 64 KiB stack cap
  std::uint32_t max_imports = 64;
  std::uint32_t max_module_bytes = 2u << 20;
  std::uint32_t call_depth = 32;
};

// Absolute ceilings: a buggy/hostile caller passing huge Limits cannot
// widen the sandbox past these, whatever it asks for.
inline Limits clampLimits(Limits lim) {
  auto cap = [](auto v, auto hi) { return v > hi ? hi : v; };
  lim.fuel = cap(lim.fuel, std::uint64_t{10000000});
  lim.memory_bytes = cap(lim.memory_bytes, 16u << 20);
  lim.stack_bytes = cap(lim.stack_bytes, 256u << 10);
  lim.max_imports = cap(lim.max_imports, 128u);
  lim.max_module_bytes = cap(lim.max_module_bytes, 8u << 20);
  lim.call_depth = cap(lim.call_depth, 64u);
  return lim;
}

struct Import { std::string module; std::string name; };
struct ModuleDescriptor {
  std::string format;                 // must be "wasm"
  std::uint32_t abi_version = 0;
  std::uint32_t sdk_version = 0;
  std::uint32_t declared_capabilities = 0;
  std::uint32_t memory_bytes = 0;
  std::uint32_t stack_bytes = 0;
  std::uint32_t module_bytes = 0;
  std::vector<Import> imports;
  std::vector<std::string> exports;
};

struct Validation {
  bool ok = false;
  std::vector<std::string> errors;
  std::vector<std::string> warnings;  // e.g. unused declared capability
};

// Host import allowlist: "gv" module only, EXACT function names mapped to
// their required capability (see sdk_validation.hpp). Prefix names such
// as economy_mint_gvcoin / npc_admin / save_wipe are unknown -> denied.
inline std::uint32_t requiredCapability(const std::string& name) {
  return sdk::requiredCapabilityFor(name);
}

namespace detail {
// Untrusted names are never echoed raw into errors/logs (log injection):
// strip controls, cap length.
inline std::string safeEcho(const std::string& s) {
  std::string out;
  for (char ch : s) {
    if (out.size() >= 32) { out += "..."; break; }
    auto c = static_cast<unsigned char>(ch);
    out += (c >= 0x20 && c < 0x7F) ? ch : '?';
  }
  return out;
}
inline bool isEventExport(const std::string& e) {
  return e == "gv_on_start" || e == "gv_on_update" ||
         e == "gv_on_collect" || e == "gv_on_touch";
}
}  // namespace detail

inline Validation validateModule(const ModuleDescriptor& m, const Limits& lim_in = {}) {
  const Limits lim = clampLimits(lim_in);
  Validation v;
  auto err = [&](std::string e) { v.errors.push_back(std::move(e)); };
  if (m.format != "wasm") err("module format must be wasm (native DLL/SO/executable rejected)");
  if (m.abi_version != sdk::kAbiVersion) err("ABI version mismatch");
  if (m.sdk_version == 0 || m.sdk_version > sdk::kSdkVersion) err("SDK version unsupported");
  if (!sdk::validCapabilityMask(m.declared_capabilities))
    err("declared capabilities contain unknown/forged bits");
  if (m.module_bytes == 0 || m.module_bytes > lim.max_module_bytes) err("module size over quota");
  if (m.memory_bytes == 0 || m.memory_bytes > lim.memory_bytes) err("linear memory missing or over limit");
  if (m.stack_bytes == 0 || m.stack_bytes > lim.stack_bytes) err("stack missing or over limit");
  if (m.imports.size() > lim.max_imports) err("too many imports");
  if (m.exports.size() > 16) err("too many exports");

  std::uint32_t used_capabilities = 0;
  std::vector<std::string> seen_imports;
  for (const auto& im : m.imports) {
    if (im.module.size() > 64 || im.name.size() > 64) {
      err("import name too long");
      continue;
    }
    std::string key = im.module + "." + im.name;
    bool dup = false;
    for (const auto& s : seen_imports) dup = dup || s == key;
    if (dup) { err("duplicate import " + detail::safeEcho(key)); continue; }
    seen_imports.push_back(key);
    if (im.module != "gv") {  // wasi_snapshot_preview1, env, GV, "gv " denied
      err("import module '" + detail::safeEcho(im.module) +
          "' denied (no WASI/filesystem/network)");
      continue;
    }
    std::uint32_t need = requiredCapability(im.name);
    if (need == 0) err("unknown host import gv." + detail::safeEcho(im.name));
    else if ((m.declared_capabilities & need) != need)
      err("import gv." + detail::safeEcho(im.name) + " without declared capability");
    else
      used_capabilities |= need;
  }
  // Least privilege: declared-but-unused capability is suspicious, warn.
  if (std::uint32_t unused = m.declared_capabilities & ~used_capabilities)
    if (sdk::validCapabilityMask(m.declared_capabilities) && unused)
      v.warnings.push_back("declared capabilities not used by any import");

  bool has_event = false;
  std::vector<std::string> seen_exports;
  for (const auto& e : m.exports) {
    bool dup = false;
    for (const auto& s : seen_exports) dup = dup || s == e;
    if (dup) { err("duplicate export " + detail::safeEcho(e)); continue; }
    seen_exports.push_back(e);
    if (detail::isEventExport(e)) has_event = true;
    else if (e != "memory")  // _start/main/anything else: not our ABI
      err("unknown export " + detail::safeEcho(e) + " denied");
  }
  if (!has_event) err("module exports no gv_on_* event");
  v.ok = v.errors.empty();
  return v;
}

// Fuel meter: host decrements per executed step / API call; exhaustion is a
// safe script failure, never an engine crash (Task 073/078).
inline constexpr std::uint64_t kFuelPerHostCall = 50;
class Fuel {
 public:
  explicit Fuel(std::uint64_t budget) : remaining_(budget) {}
  bool consume(std::uint64_t n = 1) {
    if (n > remaining_) { remaining_ = 0; return false; }
    remaining_ -= n; return true;
  }
  bool consumeHostCall() { return consume(kFuelPerHostCall); }
  std::uint64_t remaining() const { return remaining_; }
  bool exhausted() const { return remaining_ == 0; }
 private:
  std::uint64_t remaining_;
};

// Bounded allocator accounting for script-visible memory (Task 072).
class MemoryBudget {
 public:
  explicit MemoryBudget(std::uint32_t cap) : cap_(cap) {}
  bool allocate(std::uint32_t n) {
    if (n > cap_ - used_) return false;  // used_ <= cap_ invariant
    used_ += n;
    if (used_ > peak_) peak_ = used_;
    return true;
  }
  // Over-release (double-free) is reported, not silently clamped.
  bool tryRelease(std::uint32_t n) {
    if (n > used_) return false;
    used_ -= n;
    return true;
  }
  void release(std::uint32_t n) { (void)tryRelease(n); }  // legacy clamp-free
  std::uint32_t used() const { return used_; }
  std::uint32_t peak() const { return peak_; }
 private:
  std::uint32_t cap_, used_ = 0, peak_ = 0;
};

// ---- Guest-memory access (the classic host-bridge escape) ------------
// Guest pointers are offsets into linear memory, never host pointers.
// Every read/write is bounds-checked with overflow-safe arithmetic.
inline bool guestSlice(std::size_t total, std::uint32_t offset,
                       std::uint32_t len) {
  return bounds::checkedSlice(total, offset, len);
}
// Read a NUL-terminated guest string: must terminate inside linear memory
// and within max_len, and pass SDK text validation. Unterminated or
// oversized strings are rejected, never truncated-and-trusted.
inline bool readGuestString(const std::uint8_t* base, std::size_t total,
                            std::uint32_t offset, std::size_t max_len,
                            std::string& out) {
  out.clear();
  if (!base || offset >= total) return false;
  std::size_t avail = total - offset;
  std::size_t scan = avail < max_len + 1 ? avail : max_len + 1;
  const void* nul = std::memchr(base + offset, '\0', scan);
  if (!nul) return false;  // unterminated within bounds/quota
  std::size_t len = static_cast<const std::uint8_t*>(nul) - (base + offset);
  out.assign(reinterpret_cast<const char*>(base + offset), len);
  return sdk::validText(out, max_len);
}
inline bool writeGuestBytes(std::uint8_t* base, std::size_t total,
                            std::uint32_t offset, const void* data,
                            std::size_t len) {
  if (!base || (!data && len != 0)) return false;
  if (!bounds::checkedSlice(total, offset, len)) return false;
  if (len) std::memcpy(base + offset, data, len);
  return true;
}

// ---- Re-entrancy / call-depth guard -----------------------------------
// A host callback that re-enters the script (or vice versa) must not grow
// the native stack without bound.
class DepthTracker {
 public:
  explicit DepthTracker(std::uint32_t max_depth = Limits{}.call_depth)
      : max_(clampLimits(Limits{.call_depth = max_depth}).call_depth) {}
  bool enter() {
    if (depth_ >= max_) return false;
    ++depth_;
    return true;
  }
  void exit() { if (depth_ > 0) --depth_; }
  std::uint32_t depth() const { return depth_; }
 private:
  std::uint32_t max_, depth_ = 0;
};
class CallDepthGuard {
 public:
  explicit CallDepthGuard(DepthTracker& t) : t_(t), ok_(t.enter()) {}
  ~CallDepthGuard() { if (ok_) t_.exit(); }
  CallDepthGuard(const CallDepthGuard&) = delete;
  CallDepthGuard& operator=(const CallDepthGuard&) = delete;
  bool ok() const { return ok_; }
 private:
  DepthTracker& t_;
  bool ok_;
};

// Per-invocation host-call quota: caps API-call flooding (message spam,
// spawn storms, save/economy hammering) independently of fuel.
class HostCallBudget {
 public:
  HostCallBudget(std::uint32_t max_calls = 256,
                 std::uint32_t max_bytes = 64u << 10)
      : calls_(max_calls), bytes_(max_bytes) {}
  bool charge(std::uint32_t payload_bytes = 0) {
    if (!calls_.acquire()) return false;
    if (!bytes_.acquire(payload_bytes)) { (void)calls_.release(); return false; }
    return true;
  }
  std::size_t callsUsed() const { return calls_.used(); }
  std::size_t bytesUsed() const { return bytes_.used(); }
 private:
  bounds::Quota calls_, bytes_;
};

// Per-module quarantine: repeated faults disable the module (host reset
// only); exceptions never cross the boundary. See gv/isolation.hpp.
using ModuleQuarantine = isolation::FaultLatch;
template <typename F>
isolation::CallStatus invokeModule(ModuleQuarantine& q, Fuel& fuel, F&& fn) {
  if (!fuel.consumeHostCall()) {
    q.recordFault();
    return isolation::CallStatus::Fault;
  }
  return isolation::invokeIsolated(q, std::forward<F>(fn));
}

}  // namespace gv::sandbox
