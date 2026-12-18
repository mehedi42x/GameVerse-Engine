#pragma once
// WASM runtime evaluation + integration scaffold (extends sandbox.hpp).
//
// Honest scope:
//  * REAL today: binary module validation -- magic/version, section
//    framing/order, bounds-checked LEB128, import/export/memory parsing --
//    feeding the existing descriptor gate in sandbox.hpp (exact gv.*
//    import allowlist + capability check). This is the publish/load gate
//    and needs no runtime. It is unit-tested with hand-built modules.
//  * NOT integrated: actually executing a module. No WAMR/wasm3/Wasmtime
//    is vendored or linked yet, so makeDefaultRuntime() returns
//    UnavailableRuntime, whose load/call fail with WasmStatus::Unavailable
//    (after validation, so a bad module is still reported as invalid).
//    Developer scripts therefore do NOT run natively yet; the transition
//    validator remains backend clogic.ts. Never claim otherwise.
//  * The candidate matrix below is evaluation data for the integration
//    decision, summarised from each project's public docs as of writing.
//    Re-verify licence/size/Android support against the pinned version
//    before vendoring anything.
//
// Security posture is unchanged from sandbox.hpp: deny by default, no
// WASI/filesystem/network imports, hard ceilings clampLimits() enforces,
// fuel + linear-memory caps are mandatory runtime features (a runtime
// that cannot enforce both is disqualified, see recommendRuntime()).
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "gv/bounds.hpp"
#include "gv/sandbox.hpp"

namespace gv::sandbox {

// ---- Runtime candidates (evaluation data) -------------------------------
enum class RuntimeKind { None, Wamr, Wasm3, Wasmtime };
enum class Support { No, Partial, Yes };

struct RuntimeCandidate {
  RuntimeKind kind;
  const char* name;
  const char* licence;        // SPDX-ish; verify before vendoring
  Support interpreter;
  Support aot;                // ahead-of-time compiled modules
  Support jit;                // runtime JIT (needs executable memory)
  Support fuel_metering;      // instruction/fuel budget enforcement
  Support memory_limits;      // host-enforced linear-memory ceiling
  Support android_arm64;
  std::uint32_t approx_footprint_kb;  // runtime only, order of magnitude
  const char* notes;
};

inline constexpr std::array<RuntimeCandidate, 3> kRuntimeCandidates{{
    {RuntimeKind::Wamr, "WAMR (wasm-micro-runtime)",
     "Apache-2.0 WITH LLVM-exception", Support::Yes, Support::Yes,
     Support::Yes, Support::Partial, Support::Yes, Support::Yes, 200,
     "Embedded-first; interpreter/AOT/JIT selectable per build. Fuel is "
     "instruction-count based and must be enabled/verified in the pinned "
     "build. Small footprint suits low-end Android. Current favourite."},
    {RuntimeKind::Wasm3, "wasm3", "MIT", Support::Yes, Support::No,
     Support::No, Support::Partial, Support::Partial, Support::Yes, 100,
     "Interpreter only, tiny and portable. No AOT/JIT; per-instruction "
     "fuel and memory ceilings need host-side workarounds. Fallback if "
     "WAMR integration stalls; expect slower script loops."},
    {RuntimeKind::Wasmtime, "Wasmtime", "Apache-2.0 WITH LLVM-exception",
     Support::No, Support::Yes, Support::Yes, Support::Yes, Support::Yes,
     Support::Partial, 15000,
     "Best fuel/resource-limiter story and sandbox maturity, but a large "
     "Rust/Cranelift footprint and weaker Android packaging story. Better "
     "fit for a future server-side validator than the phone client."},
}};

inline const RuntimeCandidate* findCandidate(RuntimeKind kind) {
  for (const auto& c : kRuntimeCandidates)
    if (c.kind == kind) return &c;
  return nullptr;
}

struct RuntimeConstraints {
  bool allow_jit = false;        // mobile: avoid W^X / exec-memory issues
  bool require_aot = false;
  bool require_fuel = true;      // non-negotiable for untrusted scripts
  bool require_memory_limits = true;
  std::uint32_t max_footprint_kb = 2048;  // phone client budget
};

// Deterministic recommendation: hard-filter on constraints, then prefer
// AOT-capable, then smallest footprint. Returns RuntimeKind::None when no
// candidate satisfies the constraints (caller must not silently relax
// fuel/memory requirements to make one fit).
inline RuntimeKind recommendRuntime(const RuntimeConstraints& want) {
  const RuntimeCandidate* best = nullptr;
  for (const auto& c : kRuntimeCandidates) {
    if (c.approx_footprint_kb > want.max_footprint_kb) continue;
    if (want.require_aot && c.aot != Support::Yes) continue;
    if (want.require_fuel && c.fuel_metering == Support::No) continue;
    if (want.require_memory_limits && c.memory_limits == Support::No)
      continue;
    if (!want.allow_jit && c.interpreter != Support::Yes &&
        c.aot != Support::Yes)
      continue;  // JIT-only runtime on a no-JIT target
    if (!best || (c.aot == Support::Yes && best->aot != Support::Yes) ||
        (c.aot == best->aot &&
         c.approx_footprint_kb < best->approx_footprint_kb))
      best = &c;
  }
  return best ? best->kind : RuntimeKind::None;
}

// ---- Binary module parsing ----------------------------------------------
inline constexpr std::uint32_t kWasmPageBytes = 64u << 10;
inline constexpr std::uint32_t kMaxTypes = 1024;
inline constexpr std::uint32_t kMaxFunctions = 8192;
inline constexpr std::uint32_t kMaxGlobals = 1024;
inline constexpr std::uint32_t kMaxTables = 16;

struct ParsedImport {
  std::string module;
  std::string name;
  std::uint8_t kind = 0;  // 0 func, 1 table, 2 memory, 3 global
};
struct ParsedExport {
  std::string name;
  std::uint8_t kind = 0;
  std::uint32_t index = 0;
};
struct ParsedModule {
  bool ok = false;
  std::vector<std::string> errors;
  std::vector<ParsedImport> imports;
  std::vector<ParsedExport> exports;
  bool has_memory = false;
  std::uint32_t memory_min_pages = 0;
  bool memory_has_max = false;
  std::uint32_t memory_max_pages = 0;
  std::uint32_t function_count = 0;  // defined (excl. imports)
  bool has_start = false;
};

namespace detail {
// Bounds-checked cursor over untrusted module bytes. Every read checks
// remaining length first; LEB128 is capped at 5 bytes / u32 range so a
// crafted encoding cannot overflow the accumulator.
struct Cursor {
  const std::uint8_t* p;
  std::size_t size;
  std::size_t pos = 0;
  std::size_t remaining() const { return size - pos; }  // pos <= size
  bool byte(std::uint8_t& out) {
    if (remaining() < 1) return false;
    out = p[pos++];
    return true;
  }
  bool bytes(std::size_t n, const std::uint8_t*& out) {
    if (!bounds::checkedSlice(size, pos, n)) return false;
    out = p + pos;
    pos += n;
    return true;
  }
  bool u32leb(std::uint32_t& out) {
    std::uint64_t value = 0;
    for (int i = 0; i < 5; ++i) {
      std::uint8_t b = 0;
      if (!byte(b)) return false;
      value |= static_cast<std::uint64_t>(b & 0x7F) << (7 * i);
      if (!(b & 0x80)) {
        if (value > 0xFFFFFFFFull) return false;
        out = static_cast<std::uint32_t>(value);
        return true;
      }
    }
    return false;  // >5 bytes: not a u32 LEB128
  }
  // Length-prefixed UTF-8 name, length capped before any allocation.
  bool name(std::string& out, std::size_t max_len = 256) {
    std::uint32_t len = 0;
    if (!u32leb(len) || len > max_len) return false;
    const std::uint8_t* raw = nullptr;
    if (!bytes(len, raw)) return false;
    out.assign(reinterpret_cast<const char*>(raw), len);
    return sdk::validUtf8(out);
  }
  bool skip(std::size_t n) {
    const std::uint8_t* ignored = nullptr;
    return bytes(n, ignored);
  }
};
// Canonical section order rank (datacount=12 sits between elem and code).
inline int sectionRank(std::uint8_t id) {
  switch (id) {
    case 1: return 1;   // type
    case 2: return 2;   // import
    case 3: return 3;   // function
    case 4: return 4;   // table
    case 5: return 5;   // memory
    case 6: return 6;   // global
    case 7: return 7;   // export
    case 8: return 8;   // start
    case 9: return 9;   // element
    case 12: return 10; // datacount
    case 10: return 11; // code
    case 11: return 12; // data
    default: return -1;
  }
}
// limits ::= flag:byte min:u32 [max:u32]. Only plain 32-bit limits are
// accepted: shared-memory (0x02/0x03) and memory64 (0x04/0x05) flags are
// rejected -- our sandbox has neither threads nor 64-bit addressing.
inline bool parseLimits(Cursor& c, std::uint32_t& min_v, bool& has_max,
                        std::uint32_t& max_v) {
  std::uint8_t flag = 0;
  if (!c.byte(flag) || flag > 1) return false;
  if (!c.u32leb(min_v)) return false;
  has_max = flag == 1;
  max_v = 0;
  if (has_max && (!c.u32leb(max_v) || max_v < min_v)) return false;
  return true;
}
}  // namespace detail

// Parse + structurally validate a WASM binary. This is deliberately a
// gate, not a full spec validator: it checks everything the sandbox
// policy depends on (imports, exports, memory, start, counts) and the
// framing of everything else. The runtime still does its own full
// validation at load time; never execute on this parse alone.
inline ParsedModule parseWasmModule(const std::uint8_t* data,
                                    std::size_t size) {
  ParsedModule out;
  auto err = [&](const char* e) { out.errors.push_back(e); };
  if (!data || size < 8) {
    err("module too small for wasm header");
    return out;
  }
  if (data[0] != 0x00 || data[1] != 'a' || data[2] != 's' || data[3] != 'm')
    err("bad magic (not a wasm module)");
  if (data[4] != 0x01 || data[5] != 0 || data[6] != 0 || data[7] != 0)
    err("unsupported wasm version (only version 1)");
  if (!out.errors.empty()) return out;

  detail::Cursor c{data, size, 8};
  int last_rank = 0;
  bool seen_code = false;
  std::uint32_t code_count = 0, imported_funcs = 0, imported_memories = 0;
  while (c.remaining() > 0) {
    std::uint8_t id = 0;
    std::uint32_t section_size = 0;
    if (!c.byte(id) || !c.u32leb(section_size)) {
      err("truncated section header");
      break;
    }
    if (section_size > c.remaining()) {
      err("section size overruns module");
      break;
    }
    detail::Cursor s{c.p + c.pos, section_size, 0};
    if (id == 0) {  // custom: name + payload, allowed anywhere, ignored
      std::string custom_name;
      if (!s.name(custom_name)) err("malformed custom section");
    } else {
      int rank = detail::sectionRank(id);
      if (rank < 0) {
        err("unknown section id");
      } else if (rank <= last_rank) {
        err("section out of order or duplicated");
      } else {
        last_rank = rank;
        std::uint32_t count = 0;
        switch (id) {
          case 1:  // type: count only, bodies skipped by framing
            if (!s.u32leb(count) || count > kMaxTypes)
              err("type section count invalid/over quota");
            break;
          case 2: {  // import
            if (!s.u32leb(count)) { err("malformed import section"); break; }
            if (count > clampLimits(Limits{}).max_imports * 2)
              err("too many imports");
            for (std::uint32_t i = 0; i < count; ++i) {
              ParsedImport im;
              if (!s.name(im.module) || !s.name(im.name) ||
                  !s.byte(im.kind) || im.kind > 3) {
                err("malformed import entry");
                break;
              }
              bool ok = true;
              if (im.kind == 0) {  // func: type index
                std::uint32_t type_idx = 0;
                ok = s.u32leb(type_idx);
                imported_funcs++;
              } else if (im.kind == 1) {  // table: elemtype + limits
                std::uint8_t elem = 0;
                std::uint32_t mn = 0, mx = 0; bool hm = false;
                ok = s.byte(elem) && detail::parseLimits(s, mn, hm, mx);
              } else if (im.kind == 2) {  // memory: limits
                std::uint32_t mn = 0, mx = 0; bool hm = false;
                ok = detail::parseLimits(s, mn, hm, mx);
                imported_memories++;
              } else {  // global: valtype + mutability
                std::uint8_t vt = 0, mut = 0;
                ok = s.byte(vt) && s.byte(mut) && mut <= 1;
              }
              if (!ok) { err("malformed import descriptor"); break; }
              out.imports.push_back(std::move(im));
            }
            break;
          }
          case 3:  // function: vec of type indices
            if (!s.u32leb(count) || count > kMaxFunctions)
              err("function section count invalid/over quota");
            else {
              out.function_count = count;
              for (std::uint32_t i = 0; i < count; ++i) {
                std::uint32_t type_idx = 0;
                if (!s.u32leb(type_idx)) {
                  err("malformed function section");
                  break;
                }
              }
            }
            break;
          case 4:  // table
            if (!s.u32leb(count) || count > kMaxTables)
              err("table section count invalid/over quota");
            break;
          case 5: {  // memory: exactly the sandbox's linear memory
            if (!s.u32leb(count)) { err("malformed memory section"); break; }
            if (count != 1) {
              err("module must define exactly one memory");
              break;
            }
            out.has_memory = true;
            if (!detail::parseLimits(s, out.memory_min_pages,
                                     out.memory_has_max,
                                     out.memory_max_pages))
              err("malformed memory limits");
            break;
          }
          case 6:  // global
            if (!s.u32leb(count) || count > kMaxGlobals)
              err("global section count invalid/over quota");
            break;
          case 7: {  // export
            if (!s.u32leb(count)) { err("malformed export section"); break; }
            if (count > 64) err("too many exports");
            for (std::uint32_t i = 0; i < count; ++i) {
              ParsedExport ex;
              if (!s.name(ex.name) || !s.byte(ex.kind) || ex.kind > 3 ||
                  !s.u32leb(ex.index)) {
                err("malformed export entry");
                break;
              }
              out.exports.push_back(std::move(ex));
            }
            break;
          }
          case 8: {  // start
            std::uint32_t func_idx = 0;
            out.has_start = true;
            if (!s.u32leb(func_idx)) err("malformed start section");
            break;
          }
          case 10: {  // code: count + sized bodies (framing only)
            seen_code = true;
            if (!s.u32leb(code_count) || code_count > kMaxFunctions) {
              err("code section count invalid/over quota");
              break;
            }
            for (std::uint32_t i = 0; i < code_count; ++i) {
              std::uint32_t body_size = 0;
              if (!s.u32leb(body_size) || !s.skip(body_size)) {
                err("code body overruns section");
                break;
              }
            }
            break;
          }
          default:  // element/datacount/data: framing-checked, skipped
            break;
        }
      }
    }
    c.pos += section_size;  // section_size <= remaining, checked above
  }
  if (imported_memories > 0)
    err("imported memory denied (module must define its own)");
  if (seen_code != (out.function_count > 0) ||
      (seen_code && code_count != out.function_count))
    err("function/code section count mismatch");
  std::uint64_t total_funcs =
      std::uint64_t{imported_funcs} + out.function_count;
  for (const auto& ex : out.exports)
    if (ex.kind == 0 && ex.index >= total_funcs)
      err("exported function index out of range");
  out.ok = out.errors.empty();
  return out;
}

// Manifest fields that live outside the binary (package metadata). The
// binary itself supplies imports/exports/memory/module size.
struct ModuleManifest {
  std::uint32_t abi_version = sdk::kAbiVersion;
  std::uint32_t sdk_version = sdk::kSdkVersion;
  std::uint32_t declared_capabilities = 0;
  std::uint32_t stack_bytes = 32u << 10;
};

// Full load/publish gate for raw module bytes: size quota -> binary parse
// -> policy checks the descriptor cannot express (start section, non-func
// imports, memory maximum) -> existing descriptor validation (import
// allowlist + capabilities). Fuel is a per-call budget, checked here only
// for sanity (a zero-fuel limit would make every call fail).
inline Validation validateModuleBytes(const std::uint8_t* data,
                                      std::size_t size,
                                      const ModuleManifest& manifest,
                                      const Limits& limits_in = {},
                                      ParsedModule* parsed_out = nullptr) {
  const Limits lim = clampLimits(limits_in);
  Validation v;
  if (!data || size == 0 || size > lim.max_module_bytes) {
    v.errors.push_back("module size zero or over quota");
    return v;
  }
  if (lim.fuel == 0) v.errors.push_back("fuel limit must be positive");
  ParsedModule parsed = parseWasmModule(data, size);
  if (parsed_out) *parsed_out = parsed;
  for (const auto& e : parsed.errors) v.errors.push_back(e);
  if (!parsed.ok) return v;

  if (parsed.has_start)
    v.errors.push_back("start section denied (entry is gv_on_* exports)");
  if (!parsed.has_memory)
    v.errors.push_back("module defines no linear memory");
  std::uint64_t memory_bytes =
      std::uint64_t{parsed.memory_min_pages} * kWasmPageBytes;
  if (memory_bytes > lim.memory_bytes)
    v.errors.push_back("initial linear memory over limit");
  if (parsed.memory_has_max) {
    std::uint64_t max_bytes =
        std::uint64_t{parsed.memory_max_pages} * kWasmPageBytes;
    if (max_bytes > lim.memory_bytes)
      v.errors.push_back("declared memory maximum over limit");
  } else {
    // Not fatal: the runtime's memory limiter is the enforcement point,
    // but flag it so integration cannot forget to configure one.
    v.warnings.push_back(
        "memory has no declared maximum; runtime limiter must cap growth");
  }
  for (const auto& im : parsed.imports)
    if (im.kind != 0)
      v.errors.push_back("only function imports allowed (no table/memory/"
                         "global imports)");
  for (const auto& ex : parsed.exports)
    if (ex.kind != 0 && ex.kind != 2)
      v.errors.push_back("only function/memory exports allowed");

  ModuleDescriptor desc;
  desc.format = "wasm";
  desc.abi_version = manifest.abi_version;
  desc.sdk_version = manifest.sdk_version;
  desc.declared_capabilities = manifest.declared_capabilities;
  desc.memory_bytes = static_cast<std::uint32_t>(
      memory_bytes > 0xFFFFFFFFull ? 0xFFFFFFFFull : memory_bytes);
  desc.stack_bytes = manifest.stack_bytes;
  desc.module_bytes = static_cast<std::uint32_t>(size);
  for (const auto& im : parsed.imports)
    if (im.kind == 0) desc.imports.push_back(Import{im.module, im.name});
  for (const auto& ex : parsed.exports) desc.exports.push_back(ex.name);
  Validation inner = validateModule(desc, lim);
  for (auto& e : inner.errors) v.errors.push_back(std::move(e));
  for (auto& w : inner.warnings) v.warnings.push_back(std::move(w));
  v.ok = v.errors.empty();
  return v;
}

// ---- Runtime interface ----------------------------------------------------
enum class WasmStatus {
  Ok = 0,
  Unavailable,    // no runtime integrated/compiled in: nothing executed
  InvalidModule,  // failed validateModuleBytes
  Denied,         // export not in the gv_on_* ABI / capability missing
  OutOfFuel,      // budget exhausted: safe script failure, not a crash
  Trap,           // guest trapped (div by zero, OOB memory, unreachable)
  NotFound,       // unknown module handle / export
  QuotaExceeded,
};
inline const char* toString(WasmStatus s) {
  switch (s) {
    case WasmStatus::Ok: return "ok";
    case WasmStatus::Unavailable: return "unavailable";
    case WasmStatus::InvalidModule: return "invalid-module";
    case WasmStatus::Denied: return "denied";
    case WasmStatus::OutOfFuel: return "out-of-fuel";
    case WasmStatus::Trap: return "trap";
    case WasmStatus::NotFound: return "not-found";
    case WasmStatus::QuotaExceeded: return "quota-exceeded";
  }
  return "unknown";
}

using ModuleHandle = std::uint32_t;
inline constexpr ModuleHandle kInvalidModule = 0;
inline constexpr std::size_t kMaxCallArgs = 8;

struct CallRequest {
  std::string_view export_name;          // must be a gv_on_* event
  const std::int32_t* args = nullptr;    // i32 args (ABI v1 events)
  std::size_t arg_count = 0;
  std::uint64_t fuel_budget = 0;         // 0 = use the module's limit
};
struct CallResult {
  WasmStatus status = WasmStatus::Unavailable;
  std::int32_t value = 0;
  std::uint64_t fuel_used = 0;
};

// One runtime instance hosts many modules; each module is isolated
// (own linear memory, own fuel per call, quarantine on repeated faults
// via ModuleQuarantine in sandbox.hpp). Implementations must enforce:
// clampLimits() ceilings, fuel per call, memory ceiling on growth, and
// host imports exactly as validated -- no ambient WASI.
class IWasmRuntime {
 public:
  virtual ~IWasmRuntime() = default;
  virtual RuntimeKind kind() const = 0;
  virtual bool available() const = 0;
  // Validates first (validateModuleBytes); on Ok, *out is a live handle.
  virtual WasmStatus loadModule(const std::uint8_t* data, std::size_t size,
                                const ModuleManifest& manifest, Limits limits,
                                ModuleHandle& out) = 0;
  virtual CallResult callExport(ModuleHandle module,
                                const CallRequest& request) = 0;
  virtual void unloadModule(ModuleHandle module) = 0;  // unknown = no-op
  virtual std::size_t loadedModules() const = 0;
};

// Honest placeholder until a runtime is vendored: validation still runs
// (so publish/load errors are real), execution always reports
// Unavailable. It never fabricates a successful call.
class UnavailableRuntime : public IWasmRuntime {
 public:
  RuntimeKind kind() const override { return RuntimeKind::None; }
  bool available() const override { return false; }
  WasmStatus loadModule(const std::uint8_t* data, std::size_t size,
                        const ModuleManifest& manifest, Limits limits,
                        ModuleHandle& out) override {
    out = kInvalidModule;
    Validation v = validateModuleBytes(data, size, manifest, limits);
    return v.ok ? WasmStatus::Unavailable : WasmStatus::InvalidModule;
  }
  CallResult callExport(ModuleHandle, const CallRequest&) override {
    return CallResult{WasmStatus::Unavailable, 0, 0};
  }
  void unloadModule(ModuleHandle) override {}
  std::size_t loadedModules() const override { return 0; }
};

// Factory seam for integration: when WAMR is vendored behind
// GV_HAS_WAMR, return it here; until then the unavailable runtime.
// (No fake backend is compiled in behind a macro that does nothing.)
inline std::unique_ptr<IWasmRuntime> makeDefaultRuntime() {
  return std::make_unique<UnavailableRuntime>();
}

}  // namespace gv::sandbox
