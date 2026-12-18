#pragma once
// Minimal safe WASM interpreter: executes a deliberately small i32 subset.
//
// Honest scope:
//  * REAL execution (unlike UnavailableRuntime in wasm_runtime.hpp), but
//    only for the subset below. Anything outside it is rejected at load
//    time, before any instruction runs -- never partially executed.
//  * Subset: i32 value type only; functions with <=8 i32 params and
//    <=1 i32 result; block/loop/if-else/br/br_if/br_table/return/call;
//    drop/select; local/global get/set/tee; one defined linear memory
//    with i32 load/store (8/16/32, sign/zero extend), memory.size/grow;
//    i32 arithmetic/comparison/bit ops; active data segments; i32
//    globals with i32.const initialisers. Block types are empty or i32
//    (single-byte encoding); blocks take no parameters.
//  * NOT supported (load-time rejection): i64/f32/f64/v128, tables,
//    call_indirect, element segments, passive data, start section,
//    imported memory/table/globals, multi-value, threads/atomics, SIMD,
//    tail calls, GC, exceptions, memory64/shared memory, WASI or any
//    non-"gv" import module.
//  * Host imports: module must be exactly "gv", name must be an exact
//    entry of sdk::kHostFunctions, the declared capability must cover it
//    (validateModuleBytes gate runs first), and the import signature
//    must match the canonical i32 signature for that host function
//    (hostSignature() below). Host functions whose SDK signature needs
//    float/Vec3 (teleport, player_position, time_seconds, spawn_object,
//    set_object_position) are therefore not callable from this subset.
//  * Safety: every module is fully pre-decoded and structurally checked
//    (immediates in range, block nesting matched, unsupported opcodes
//    rejected) before instantiation. Execution is fuel-metered (1 per
//    instruction, kFuelPerHostCall extra per host call), call depth,
//    operand stack, locals, control nesting, host-call count, function/
//    type/global/instruction counts and linear memory (initial size and
//    memory.grow) are all hard-capped. Guest memory accesses are
//    bounds-checked with 64-bit effective addresses; guest pointers are
//    offsets, never host pointers. No native code is generated or loaded.
//  * A trap (div-by-zero, OOB, unreachable, out of fuel, host denial)
//    stops the call; memory/global writes and host side effects already
//    performed are NOT rolled back. The instance stays loaded and may be
//    called again. Re-entering the same instance from a host callback
//    is denied.
//  * This is a fallback/reference interpreter for small developer
//    scripts, not a spec-complete WASM engine and not a replacement for
//    a vetted runtime (WAMR etc.) for arbitrary compiler output: real
//    clang/Rust output typically uses call_indirect, tables and
//    multi-value block types, which this subset rejects.
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "gv/wasm_runtime.hpp"  // validateModuleBytes gate + WasmStatus

namespace gv::sandbox::interp {

// Interpreter-specific ceilings (on top of clampLimits()).
inline constexpr std::size_t kMaxTypes = 256;
inline constexpr std::size_t kMaxFunctions = 1024;    // imported + defined
inline constexpr std::size_t kMaxGlobals = 256;
inline constexpr std::size_t kMaxParams = 8;          // == kMaxCallArgs
inline constexpr std::size_t kMaxLocals = 256;        // params + declared
inline constexpr std::size_t kMaxOperandStack = 1024;
inline constexpr std::size_t kMaxControlDepth = 256;
inline constexpr std::size_t kMaxInstructions = 262144;  // all functions
inline constexpr std::size_t kMaxDataSegments = 1024;
inline constexpr std::size_t kMaxBrTableTargets = 256;
inline constexpr std::uint32_t kMaxHostCallsPerCall = 256;

struct FuncType {
  std::uint8_t params = 0;
  std::uint8_t results = 0;  // 0 or 1 in this subset
};

// Canonical i32 signature for a gv.* host function, or false if the
// function is unknown or needs non-i32 types (float/Vec3) in the SDK.
// String arguments/results cross as i32 offsets into linear memory.
inline bool hostSignature(std::string_view name, FuncType& out) {
  struct Entry { const char* name; std::uint8_t params; std::uint8_t results; };
  static constexpr Entry kTable[] = {
      {"message", 1, 0},          {"score", 0, 1},
      {"add_score", 1, 0},        {"collected_count", 0, 1},
      {"lives", 0, 1},            {"heal", 1, 0},
      {"damage", 1, 0},           {"win", 0, 0},
      {"lose", 0, 0},             {"random_int", 1, 1},
      {"play_sound", 1, 0},       {"destroy_object", 1, 1},
      {"npc_set_state", 2, 1},    {"npc_say", 2, 1},
      {"quest_start", 1, 1},      {"quest_complete", 1, 1},
      {"inventory_count", 1, 1},  {"inventory_add", 2, 1},
      {"inventory_remove", 2, 1}, {"shop_open", 1, 1},
      {"farm_plant", 2, 1},       {"farm_harvest", 1, 1},
      {"ui_show_message", 1, 1},  {"ui_set_hud_text", 2, 1},
      {"room_player_count", 0, 1},{"room_broadcast_event", 2, 1},
      {"save_set_int", 2, 1},     {"save_get_int", 2, 1},
      {"economy_spend_gcoin", 2, 1}, {"economy_gcoin_balance", 0, 1},
  };
  for (const auto& e : kTable) {
    if (name == e.name) {
      out = FuncType{e.params, e.results};
      return true;
    }
  }
  return false;
}

// Host callback: invoked only for exact-allowlist gv.* imports whose
// capability was declared. `memory`/`memory_size` expose the guest
// linear memory for the duration of the call only (read strings with
// sandbox::readGuestString; never retain the pointer). Return false to
// deny the call (guest traps with Denied). Exceptions are caught and
// turned into a trap; they never cross into the guest.
using HostFn = std::function<bool(std::string_view name,
                                  const std::int32_t* args, std::size_t argc,
                                  std::int32_t& result,
                                  const std::uint8_t* memory,
                                  std::size_t memory_size)>;

struct InterpResult {
  WasmStatus status = WasmStatus::Unavailable;
  std::int32_t value = 0;       // valid when status == Ok and result arity 1
  bool has_value = false;
  std::uint64_t fuel_used = 0;
  std::string error;            // trap/denial reason (no guest data echoed)
};

namespace detail {

struct Instr {
  std::uint8_t op = 0;
  std::int32_t imm = 0;         // const value / index / label depth
  std::uint32_t imm2 = 0;       // memarg offset
  std::uint32_t jump = 0;       // block/if: else pc (or end pc); else: end pc
  std::uint32_t jump2 = 0;      // block/if/loop: matching end pc
  std::uint8_t arity = 0;       // block result arity (0/1)
  std::vector<std::uint32_t> targets;  // br_table label depths
};

struct Function {
  FuncType type{};
  bool imported = false;
  std::string import_name;      // imported only: exact gv.* name
  std::uint32_t declared_locals = 0;
  std::vector<Instr> code;      // defined only, ends with `end`
};

struct Global {
  bool mutable_ = false;
  std::int32_t value = 0;
};

struct Trap {
  WasmStatus status;
  const char* message;
};

// Bounds-checked cursor with signed LEB128 for i32.const.
struct Reader {
  const std::uint8_t* p;
  std::size_t size;
  std::size_t pos = 0;
  std::size_t remaining() const { return size - pos; }
  bool byte(std::uint8_t& out) {
    if (remaining() < 1) return false;
    out = p[pos++];
    return true;
  }
  bool peek(std::uint8_t& out) const {
    if (remaining() < 1) return false;
    out = p[pos];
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
    return false;
  }
  bool s32leb(std::int32_t& out) {
    std::int64_t value = 0;
    int shift = 0;
    for (int i = 0; i < 5; ++i) {
      std::uint8_t b = 0;
      if (!byte(b)) return false;
      value |= static_cast<std::int64_t>(b & 0x7F) << shift;
      shift += 7;
      if (!(b & 0x80)) {
        if (shift < 64 && (b & 0x40))
          value = static_cast<std::int64_t>(
              static_cast<std::uint64_t>(value) |
              (~std::uint64_t{0} << shift));  // sign-extend, unsigned shift
        if (value < std::numeric_limits<std::int32_t>::min() ||
            value > std::numeric_limits<std::int32_t>::max())
          return false;
        out = static_cast<std::int32_t>(value);
        return true;
      }
    }
    return false;
  }
  bool name(std::string& out, std::size_t max_len = 256) {
    std::uint32_t len = 0;
    if (!u32leb(len) || len > max_len || len > remaining()) return false;
    out.assign(reinterpret_cast<const char*>(p + pos), len);
    pos += len;
    return sdk::validUtf8(out);
  }
  bool skip(std::size_t n) {
    if (n > remaining()) return false;
    pos += n;
    return true;
  }
};

inline int sectionRank(std::uint8_t id) {
  switch (id) {
    case 1: return 1;   case 2: return 2;   case 3: return 3;
    case 4: return 4;   case 5: return 5;   case 6: return 6;
    case 7: return 7;   case 8: return 8;   case 9: return 9;
    case 12: return 10; case 10: return 11; case 11: return 12;
    default: return -1;
  }
}

}  // namespace detail

class Interpreter {
 public:
  void setHost(HostFn host) { host_ = std::move(host); }
  bool loaded() const { return loaded_; }
  const std::string& lastError() const { return last_error_; }
  std::size_t memorySize() const { return memory_.size(); }
  std::size_t memoryCap() const { return memory_cap_; }
  const std::uint8_t* memoryData() const {
    return memory_.empty() ? nullptr : memory_.data();
  }
  // Host-side inspection copy; false if the slice is out of bounds.
  bool readMemory(std::uint32_t offset, std::uint8_t* out,
                  std::size_t len) const {
    if (!out && len != 0) return false;
    if (!bounds::checkedSlice(memory_.size(), offset, len)) return false;
    if (len) std::memcpy(out, memory_.data() + offset, len);
    return true;
  }

  // Validate (existing gate first) + pre-decode + instantiate.
  // Fail-closed: a failed load clears any previously loaded module.
  WasmStatus load(const std::uint8_t* data, std::size_t size,
                  const ModuleManifest& manifest, const Limits& limits_in = {}) {
    clear();
    limits_ = clampLimits(limits_in);
    declared_capabilities_ = manifest.declared_capabilities;
    Validation v = validateModuleBytes(data, size, manifest, limits_);
    if (!v.ok) {
      last_error_ = v.errors.empty() ? "invalid module" : v.errors.front();
      return WasmStatus::InvalidModule;
    }
    std::string err;
    if (!parseAndInstantiate(data, size, err)) {
      clear();
      last_error_ = std::move(err);
      return WasmStatus::InvalidModule;
    }
    loaded_ = true;
    last_error_.clear();
    return WasmStatus::Ok;
  }

  void unload() { clear(); }

  // Call an exported gv_on_* function. fuel_budget 0 = module limit;
  // a larger budget is clamped to the module limit, never widened.
  InterpResult callExport(std::string_view name, const std::int32_t* args,
                          std::size_t argc, std::uint64_t fuel_budget = 0) {
    InterpResult r;
    if (!loaded_) {
      r.status = WasmStatus::NotFound;
      r.error = "no module loaded";
      return r;
    }
    if (executing_) {
      r.status = WasmStatus::Denied;
      r.error = "re-entrant call into same instance denied";
      return r;
    }
    std::uint32_t func_index = 0;
    bool found = false;
    for (const auto& e : export_list_)  // <=16 exports by the gate
      if (e.first == name) { func_index = e.second; found = true; break; }
    if (!found) {
      r.status = WasmStatus::NotFound;
      r.error = "export not found";
      return r;
    }
    const detail::Function& fn = functions_[func_index];
    if (argc != fn.type.params || (argc != 0 && !args)) {
      r.status = WasmStatus::Denied;
      r.error = "argument count does not match export signature";
      return r;
    }
    std::uint64_t budget = fuel_budget == 0 ? limits_.fuel : fuel_budget;
    if (budget > limits_.fuel) budget = limits_.fuel;
    fuel_ = Fuel(budget);
    host_calls_ = 0;
    executing_ = true;
    try {
      std::int32_t value = execute(func_index, args, argc, 1);
      r.status = WasmStatus::Ok;
      r.has_value = fn.type.results != 0;
      r.value = r.has_value ? value : 0;
    } catch (const detail::Trap& t) {
      r.status = t.status;
      r.error = t.message;
      last_error_ = t.message;
    }
    executing_ = false;
    r.fuel_used = budget - fuel_.remaining();
    return r;
  }

 private:
  void clear() {
    loaded_ = false;
    functions_.clear();
    globals_.clear();
    export_list_.clear();
    memory_.clear();
    memory_cap_ = 0;
  }

  bool parseAndInstantiate(const std::uint8_t* data, std::size_t size,
                           std::string& err);
  std::int32_t execute(std::uint32_t func_index, const std::int32_t* args,
                       std::size_t argc, std::uint32_t depth);

  HostFn host_;
  Limits limits_{};
  std::uint32_t declared_capabilities_ = 0;
  bool loaded_ = false;
  bool executing_ = false;
  std::vector<detail::Function> functions_;
  std::vector<detail::Global> globals_;
  std::vector<std::uint8_t> memory_;
  std::size_t memory_cap_ = 0;
  // Export name -> function index (gv_on_* only; memory export is not
  // callable and is not stored here).
  std::vector<std::pair<std::string, std::uint32_t>> export_list_;
  Fuel fuel_{0};
  std::uint32_t host_calls_ = 0;
  std::string last_error_;
};

namespace detail {

// Pre-decode one function body. Rejects unsupported opcodes/immediates
// and unmatched blocks; resolves else/end jump targets.
inline bool decodeBody(Reader& r, Function& fn, std::size_t num_functions,
                       const std::vector<Global>& globals,
                       std::size_t& total_instructions, std::string& err) {
  auto fail = [&](const char* e) { err = e; return false; };
  const std::uint32_t num_locals = fn.type.params + fn.declared_locals;
  struct Open { std::uint32_t pc; std::uint8_t op; bool has_else; };
  std::vector<Open> open;
  while (true) {
    if (fn.code.size() + total_instructions > kMaxInstructions)
      return fail("instruction count over quota");
    std::uint8_t op = 0;
    if (!r.byte(op)) return fail("truncated function body");
    Instr in;
    in.op = op;
    const std::uint32_t pc = static_cast<std::uint32_t>(fn.code.size());
    switch (op) {
      case 0x00: case 0x01:  // unreachable, nop
      case 0x0F:             // return
      case 0x1A:             // drop
      case 0x1B:             // select (untyped)
        break;
      case 0x02: case 0x03: case 0x04: {  // block, loop, if
        std::uint8_t bt = 0;
        if (!r.byte(bt)) return fail("truncated block type");
        if (bt == 0x40) in.arity = 0;
        else if (bt == 0x7F) in.arity = 1;
        else return fail("unsupported block type (only empty/i32)");
        if (open.size() >= kMaxControlDepth)
          return fail("control nesting over quota");
        open.push_back(Open{pc, op, false});
        break;
      }
      case 0x05: {  // else
        if (open.empty() || open.back().op != 0x04 || open.back().has_else)
          return fail("else without matching if");
        open.back().has_else = true;
        Instr& if_in = fn.code[open.back().pc];
        if_in.jump = pc;              // if-false lands here, then +1
        in.arity = if_in.arity;
        break;
      }
      case 0x0B: {  // end
        if (open.empty()) {           // function end: must be last byte
          fn.code.push_back(in);
          total_instructions += fn.code.size();
          if (r.remaining() != 0) return fail("trailing bytes in body");
          return true;
        }
        Open o = open.back();
        open.pop_back();
        if (o.op == 0x04 && fn.code[o.pc].arity != 0 && !o.has_else)
          return fail("if with result requires else");
        Instr& block_in = fn.code[o.pc];
        block_in.jump2 = pc;
        if (!o.has_else) block_in.jump = pc;  // if-false -> end
        if (o.has_else) fn.code[block_in.jump].jump = pc;  // else -> end
        in.arity = block_in.arity;
        break;
      }
      case 0x0C: case 0x0D: {  // br, br_if
        std::uint32_t depth = 0;
        if (!r.u32leb(depth) || depth > open.size())
          return fail("branch label depth out of range");
        in.imm = static_cast<std::int32_t>(depth);
        break;
      }
      case 0x0E: {  // br_table
        std::uint32_t count = 0;
        if (!r.u32leb(count) || count > kMaxBrTableTargets)
          return fail("br_table target count over quota");
        for (std::uint32_t i = 0; i <= count; ++i) {
          std::uint32_t depth = 0;
          if (!r.u32leb(depth) || depth > open.size())
            return fail("br_table label depth out of range");
          in.targets.push_back(depth);
        }
        break;
      }
      case 0x10: {  // call
        std::uint32_t idx = 0;
        if (!r.u32leb(idx) || idx >= num_functions)
          return fail("call target out of range");
        in.imm = static_cast<std::int32_t>(idx);
        break;
      }
      case 0x1C: {  // select (typed): exactly one i32 type
        std::uint32_t count = 0;
        std::uint8_t t = 0;
        if (!r.u32leb(count) || count != 1 || !r.byte(t) || t != 0x7F)
          return fail("unsupported typed select");
        in.op = 0x1B;
        break;
      }
      case 0x20: case 0x21: case 0x22: {  // local.get/set/tee
        std::uint32_t idx = 0;
        if (!r.u32leb(idx) || idx >= num_locals)
          return fail("local index out of range");
        in.imm = static_cast<std::int32_t>(idx);
        break;
      }
      case 0x23: case 0x24: {  // global.get/set
        std::uint32_t idx = 0;
        if (!r.u32leb(idx) || idx >= globals.size())
          return fail("global index out of range");
        if (op == 0x24 && !globals[idx].mutable_)
          return fail("global.set on immutable global");
        in.imm = static_cast<std::int32_t>(idx);
        break;
      }
      case 0x28: case 0x2C: case 0x2D: case 0x2E: case 0x2F:  // loads
      case 0x36: case 0x3A: case 0x3B: {                     // stores
        std::uint32_t align = 0, offset = 0;
        if (!r.u32leb(align) || !r.u32leb(offset))
          return fail("truncated memarg");
        std::uint32_t natural = (op == 0x28 || op == 0x36) ? 2
            : (op == 0x2E || op == 0x2F || op == 0x3B) ? 1 : 0;
        if (align > natural) return fail("memarg alignment too large");
        in.imm2 = offset;
        break;
      }
      case 0x3F: case 0x40: {  // memory.size / memory.grow
        std::uint8_t reserved = 0;
        if (!r.byte(reserved) || reserved != 0)
          return fail("bad memory.size/grow reserved byte");
        break;
      }
      case 0x41: {  // i32.const
        if (!r.s32leb(in.imm)) return fail("bad i32.const");
        break;
      }
      default:
        if ((op >= 0x45 && op <= 0x4F) ||   // i32 comparisons
            (op >= 0x67 && op <= 0x78) ||   // i32 arithmetic/bit ops
            op == 0xC0 || op == 0xC1)       // i32.extend8/16_s
          break;
        return fail("unsupported opcode in i32 subset");
    }
    fn.code.push_back(std::move(in));
  }
}

}  // namespace detail

inline bool Interpreter::parseAndInstantiate(const std::uint8_t* data,
                                             std::size_t size,
                                             std::string& err) {
  auto fail = [&](const char* e) { err = e; return false; };
  if (!data || size < 8 || data[0] != 0x00 || data[1] != 'a' ||
      data[2] != 's' || data[3] != 'm' || data[4] != 0x01 || data[5] != 0 ||
      data[6] != 0 || data[7] != 0)
    return fail("bad wasm header");
  detail::Reader top{data, size, 8};
  std::vector<FuncType> types;
  std::vector<std::uint32_t> defined_type_idx;
  std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> data_segs;
  std::uint32_t mem_min_pages = 0, mem_max_pages = 0;
  bool has_memory = false, mem_has_max = false;
  bool seen_code = false;
  std::size_t total_instructions = 0;
  int last_rank = 0;

  while (top.remaining() > 0) {
    std::uint8_t id = 0;
    std::uint32_t section_size = 0;
    if (!top.byte(id) || !top.u32leb(section_size) ||
        section_size > top.remaining())
      return fail("truncated section");
    detail::Reader s{top.p + top.pos, section_size, 0};
    top.pos += section_size;
    if (id == 0) {  // custom section: name must be well-formed, skipped
      std::string custom;
      if (!s.name(custom)) return fail("malformed custom section");
      continue;
    }
    int rank = detail::sectionRank(id);
    if (rank < 0 || rank <= last_rank)
      return fail("section out of order/duplicated/unknown");
    last_rank = rank;
    std::uint32_t count = 0;
    switch (id) {
      case 1: {  // type
        if (!s.u32leb(count) || count > kMaxTypes)
          return fail("type count over quota");
        for (std::uint32_t i = 0; i < count; ++i) {
          std::uint8_t form = 0;
          if (!s.byte(form) || form != 0x60) return fail("bad type form");
          FuncType ft;
          std::uint32_t n = 0;
          if (!s.u32leb(n) || n > kMaxParams)
            return fail("param count over quota");
          ft.params = static_cast<std::uint8_t>(n);
          for (std::uint32_t j = 0; j < n; ++j) {
            std::uint8_t t = 0;
            if (!s.byte(t) || t != 0x7F)
              return fail("non-i32 parameter type unsupported");
          }
          if (!s.u32leb(n) || n > 1)
            return fail("multi-value results unsupported");
          ft.results = static_cast<std::uint8_t>(n);
          for (std::uint32_t j = 0; j < n; ++j) {
            std::uint8_t t = 0;
            if (!s.byte(t) || t != 0x7F)
              return fail("non-i32 result type unsupported");
          }
          types.push_back(ft);
        }
        break;
      }
      case 2: {  // import: gv.* host functions only, exact allowlist
        if (!s.u32leb(count) || count > limits_.max_imports)
          return fail("import count over quota");
        for (std::uint32_t i = 0; i < count; ++i) {
          std::string module, name;
          std::uint8_t kind = 0;
          std::uint32_t type_idx = 0;
          if (!s.name(module, 64) || !s.name(name, 64) || !s.byte(kind) ||
              kind != 0 || !s.u32leb(type_idx) || type_idx >= types.size())
            return fail("malformed/non-function import");
          if (module != "gv")
            return fail("import module denied (no WASI)");
          if (!sdk::authorizeCall(declared_capabilities_, name))
            return fail("host import not in exact allowlist/capability");
          FuncType want;
          if (!hostSignature(name, want))
            return fail("host import needs non-i32 signature (unsupported)");
          FuncType got = types[type_idx];
          if (got.params != want.params || got.results != want.results)
            return fail("host import signature mismatch");
          if (functions_.size() >= kMaxFunctions)
            return fail("function count over quota");
          detail::Function fn;
          fn.type = got;
          fn.imported = true;
          fn.import_name = name;
          functions_.push_back(std::move(fn));
        }
        break;
      }
      case 3: {  // function declarations
        if (!s.u32leb(count) ||
            functions_.size() + count > kMaxFunctions)
          return fail("function count over quota");
        for (std::uint32_t i = 0; i < count; ++i) {
          std::uint32_t type_idx = 0;
          if (!s.u32leb(type_idx) || type_idx >= types.size())
            return fail("function type index out of range");
          defined_type_idx.push_back(type_idx);
        }
        break;
      }
      case 5: {  // memory: exactly one, defined by the module
        if (!s.u32leb(count) || count != 1)
          return fail("module must define exactly one memory");
        std::uint8_t flag = 0;
        if (!s.byte(flag) || flag > 1 || !s.u32leb(mem_min_pages))
          return fail("bad memory limits");
        mem_has_max = flag == 1;
        if (mem_has_max &&
            (!s.u32leb(mem_max_pages) || mem_max_pages < mem_min_pages))
          return fail("bad memory maximum");
        has_memory = true;
        break;
      }
      case 6: {  // global: i32, i32.const initialiser only
        if (!s.u32leb(count) || count > kMaxGlobals)
          return fail("global count over quota");
        for (std::uint32_t i = 0; i < count; ++i) {
          std::uint8_t t = 0, mut = 0, op = 0, end = 0;
          detail::Global g;
          std::int32_t init = 0;
          if (!s.byte(t) || t != 0x7F || !s.byte(mut) || mut > 1 ||
              !s.byte(op) || op != 0x41 || !s.s32leb(init) ||
              !s.byte(end) || end != 0x0B)
            return fail("unsupported global (i32.const init only)");
          g.mutable_ = mut == 1;
          g.value = init;
          globals_.push_back(g);
        }
        break;
      }
      case 7: {  // export
        if (!s.u32leb(count) || count > 64)
          return fail("export count over quota");
        for (std::uint32_t i = 0; i < count; ++i) {
          std::string name;
          std::uint8_t kind = 0;
          std::uint32_t idx = 0;
          if (!s.name(name, 64) || !s.byte(kind) || !s.u32leb(idx))
            return fail("malformed export");
          if (kind == 0) {
            if (idx >= functions_.size() + defined_type_idx.size())
              return fail("export function index out of range");
            // Gate already restricted names to gv_on_*; re-check.
            if (name != "gv_on_start" && name != "gv_on_update" &&
                name != "gv_on_collect" && name != "gv_on_touch")
              return fail("export name denied");
            for (const auto& e : export_list_)
              if (e.first == name) return fail("duplicate export");
            export_list_.push_back({name, idx});
          } else if (kind != 2 || idx != 0) {
            return fail("only function/memory exports allowed");
          }
        }
        break;
      }
      case 10: {  // code
        seen_code = true;
        if (!s.u32leb(count) || count != defined_type_idx.size())
          return fail("function/code count mismatch");
        // Materialise defined functions first so call targets resolve.
        std::size_t first_defined = functions_.size();
        for (std::uint32_t t : defined_type_idx) {
          detail::Function fn;
          fn.type = types[t];
          functions_.push_back(std::move(fn));
        }
        for (std::uint32_t i = 0; i < count; ++i) {
          std::uint32_t body_size = 0;
          if (!s.u32leb(body_size) || body_size > s.remaining())
            return fail("code body overruns section");
          detail::Reader body{s.p + s.pos, body_size, 0};
          s.pos += body_size;
          detail::Function& fn = functions_[first_defined + i];
          std::uint32_t local_groups = 0;
          if (!body.u32leb(local_groups) || local_groups > kMaxLocals)
            return fail("locals count over quota");
          std::uint32_t declared = 0;
          for (std::uint32_t g = 0; g < local_groups; ++g) {
            std::uint32_t n = 0;
            std::uint8_t t = 0;
            if (!body.u32leb(n) || !body.byte(t) || t != 0x7F)
              return fail("non-i32 local unsupported");
            declared += n;
            if (declared > kMaxLocals) return fail("locals over quota");
          }
          if (fn.type.params + declared > kMaxLocals)
            return fail("locals over quota");
          fn.declared_locals = declared;
          if (!detail::decodeBody(body, fn, functions_.size(), globals_,
                                  total_instructions, err))
            return false;
        }
        break;
      }
      case 11: {  // data: active segments on memory 0 only
        if (!s.u32leb(count) || count > kMaxDataSegments)
          return fail("data segment count over quota");
        for (std::uint32_t i = 0; i < count; ++i) {
          std::uint32_t flag = 0;
          if (!s.u32leb(flag) || flag == 1)
            return fail("passive data segments unsupported");
          if (flag == 2) {
            std::uint32_t mem_idx = 0;
            if (!s.u32leb(mem_idx) || mem_idx != 0)
              return fail("data segment memory index denied");
          } else if (flag != 0) {
            return fail("bad data segment flag");
          }
          std::uint8_t op = 0, end = 0;
          std::int32_t offset = 0;
          if (!s.byte(op) || op != 0x41 || !s.s32leb(offset) ||
              !s.byte(end) || end != 0x0B || offset < 0)
            return fail("unsupported data offset expression");
          std::uint32_t len = 0;
          if (!s.u32leb(len) || len > s.remaining())
            return fail("data segment overruns section");
          std::vector<std::uint8_t> bytes(s.p + s.pos, s.p + s.pos + len);
          s.pos += len;
          data_segs.push_back(
              {static_cast<std::uint32_t>(offset), std::move(bytes)});
        }
        break;
      }
      default:  // table/elem/start/datacount
        return fail("unsupported section in i32 subset");
    }
    if (s.remaining() != 0) return fail("trailing bytes in section");
  }
  if (!has_memory) return fail("module defines no linear memory");
  if (seen_code != !defined_type_idx.empty())
    return fail("function/code section mismatch");
  if (export_list_.empty()) return fail("no gv_on_* export");

  // Memory cap: declared maximum and the (clamped) host limit both bind.
  std::uint64_t cap = limits_.memory_bytes;
  if (mem_has_max) {
    std::uint64_t declared =
        std::uint64_t{mem_max_pages} * kWasmPageBytes;
    if (declared < cap) cap = declared;
  }
  std::uint64_t initial = std::uint64_t{mem_min_pages} * kWasmPageBytes;
  if (initial > cap) return fail("initial memory over cap");
  memory_cap_ = static_cast<std::size_t>(cap);
  memory_.assign(static_cast<std::size_t>(initial), 0);
  for (const auto& seg : data_segs) {
    if (!bounds::checkedSlice(memory_.size(), seg.first, seg.second.size()))
      return fail("data segment out of bounds");
    if (!seg.second.empty())
      std::memcpy(memory_.data() + seg.first, seg.second.data(),
                  seg.second.size());
  }
  return true;
}

inline std::int32_t Interpreter::execute(std::uint32_t func_index,
                                         const std::int32_t* args,
                                         std::size_t argc,
                                         std::uint32_t depth) {
  const detail::Function& fn = functions_[func_index];
  if (depth > limits_.call_depth)
    throw detail::Trap{WasmStatus::Trap, "call depth exceeded"};
  if (fn.imported) {
    if (!host_)
      throw detail::Trap{WasmStatus::Denied, "no host bound for import"};
    if (++host_calls_ > kMaxHostCallsPerCall)
      throw detail::Trap{WasmStatus::QuotaExceeded, "host call quota"};
    if (!fuel_.consumeHostCall())
      throw detail::Trap{WasmStatus::OutOfFuel, "out of fuel (host call)"};
    std::int32_t result = 0;
    bool ok = false;
    try {
      ok = host_(fn.import_name, args, argc, result, memoryData(),
                 memory_.size());
    } catch (...) {
      throw detail::Trap{WasmStatus::Trap, "host callback exception"};
    }
    if (!ok) throw detail::Trap{WasmStatus::Denied, "host denied call"};
    return result;
  }

  std::vector<std::int32_t> locals(fn.type.params + fn.declared_locals, 0);
  for (std::size_t i = 0; i < argc; ++i) locals[i] = args[i];
  std::vector<std::int32_t> stack;
  stack.reserve(64);
  struct Control {
    std::uint8_t op;          // block/loop/if
    std::uint8_t arity;
    std::size_t height;       // operand height on entry
    std::uint32_t start_pc;
    std::uint32_t end_pc;
  };
  std::vector<Control> control;
  auto trap = [](const char* m) {
    return detail::Trap{WasmStatus::Trap, m};
  };
  auto push = [&](std::int32_t v) {
    if (stack.size() >= kMaxOperandStack)
      throw detail::Trap{WasmStatus::QuotaExceeded, "operand stack quota"};
    stack.push_back(v);
  };
  auto pop = [&]() -> std::int32_t {
    if (stack.empty()) throw trap("operand stack underflow");
    std::int32_t v = stack.back();
    stack.pop_back();
    return v;
  };
  auto finish = [&]() -> std::int32_t {
    if (stack.size() < fn.type.results)
      throw trap("missing function result");
    return fn.type.results ? stack.back() : 0;
  };
  // Branch to label `label_depth`; returns true if it exits the function.
  auto branch = [&](std::uint32_t label_depth, std::uint32_t& pc) -> bool {
    if (label_depth == control.size()) return true;  // function label
    std::size_t idx = control.size() - 1 - label_depth;
    Control target = control[idx];
    if (target.op == 0x03) {  // loop: carries no params in this subset
      if (stack.size() < target.height) throw trap("stack underflow");
      stack.resize(target.height);
      control.resize(idx + 1);
      pc = target.start_pc + 1;
    } else {                  // block/if: carries its result
      if (stack.size() < target.height + target.arity)
        throw trap("stack underflow at branch");
      std::int32_t carried = target.arity ? stack.back() : 0;
      stack.resize(target.height);
      if (target.arity) stack.push_back(carried);
      control.resize(idx);
      pc = target.end_pc + 1;
    }
    return false;
  };
  auto load_mem = [&](std::uint32_t offset, std::size_t width) {
    std::uint32_t addr = static_cast<std::uint32_t>(pop());
    std::uint64_t eff = std::uint64_t{addr} + offset;
    if (eff + width > memory_.size()) throw trap("memory load OOB");
    std::uint32_t v = 0;  // WASM memory is little-endian, assemble bytes
    for (std::size_t i = 0; i < width; ++i)
      v |= std::uint32_t{memory_[static_cast<std::size_t>(eff) + i]}
           << (8 * i);
    return v;
  };
  auto store_mem = [&](std::uint32_t offset, std::size_t width) {
    std::uint32_t value = static_cast<std::uint32_t>(pop());
    std::uint32_t addr = static_cast<std::uint32_t>(pop());
    std::uint64_t eff = std::uint64_t{addr} + offset;
    if (eff + width > memory_.size()) throw trap("memory store OOB");
    for (std::size_t i = 0; i < width; ++i)
      memory_[static_cast<std::size_t>(eff) + i] =
          static_cast<std::uint8_t>(value >> (8 * i));
  };

  std::uint32_t pc = 0;
  while (true) {
    if (pc >= fn.code.size()) break;  // jump past end = return
    if (!fuel_.consume(1))
      throw detail::Trap{WasmStatus::OutOfFuel, "out of fuel"};
    const detail::Instr& in = fn.code[pc];
    switch (in.op) {
      case 0x00: throw trap("unreachable executed");
      case 0x01: ++pc; break;  // nop
      case 0x02: case 0x03: {  // block, loop
        control.push_back(Control{in.op, in.arity, stack.size(), pc,
                                  in.jump2});
        ++pc;
        break;
      }
      case 0x04: {  // if
        if (pop() != 0) {
          control.push_back(Control{in.op, in.arity, stack.size(), pc,
                                    in.jump2});
          ++pc;
        } else if (fn.code[in.jump].op == 0x05) {  // has else
          control.push_back(Control{in.op, in.arity, stack.size(), pc,
                                    in.jump2});
          pc = in.jump + 1;
        } else {  // no else: result arity must be 0 (checked by height)
          if (in.arity != 0)
            throw trap("if without else produced no result");
          pc = in.jump2 + 1;
        }
        break;
      }
      case 0x05: {  // else: fallthrough from then-branch exits the if
        if (control.empty()) throw trap("else without if");
        Control c = control.back();
        if (stack.size() != c.height + c.arity)
          throw trap("stack height mismatch at else");
        std::int32_t carried = c.arity ? stack.back() : 0;
        stack.resize(c.height);
        if (c.arity) stack.push_back(carried);
        control.pop_back();
        pc = in.jump + 1;
        break;
      }
      case 0x0B: {  // end
        if (control.empty()) {  // function end
          if (stack.size() != fn.type.results)
            throw trap("stack height mismatch at function end");
          return finish();
        }
        Control c = control.back();
        control.pop_back();
        if (stack.size() != c.height + c.arity)
          throw trap("stack height mismatch at block end");
        std::int32_t carried = c.arity ? stack.back() : 0;
        stack.resize(c.height);
        if (c.arity) stack.push_back(carried);
        ++pc;
        break;
      }
      case 0x0C: {  // br
        std::uint32_t next = pc;
        if (branch(static_cast<std::uint32_t>(in.imm), next))
          return finish();
        pc = next;
        break;
      }
      case 0x0D: {  // br_if
        if (pop() != 0) {
          std::uint32_t next = pc;
          if (branch(static_cast<std::uint32_t>(in.imm), next))
            return finish();
          pc = next;
        } else {
          ++pc;
        }
        break;
      }
      case 0x0E: {  // br_table
        std::uint32_t index = static_cast<std::uint32_t>(pop());
        std::uint32_t label = index < in.targets.size() - 1
                                  ? in.targets[index]
                                  : in.targets.back();
        std::uint32_t next = pc;
        if (branch(label, next)) return finish();
        pc = next;
        break;
      }
      case 0x0F: return finish();  // return
      case 0x10: {                 // call
        const detail::Function& callee = functions_[in.imm];
        if (stack.size() < callee.type.params)
          throw trap("stack underflow at call");
        std::int32_t call_args[kMaxParams] = {};
        for (std::size_t i = 0; i < callee.type.params; ++i)
          call_args[i] = stack[stack.size() - callee.type.params + i];
        stack.resize(stack.size() - callee.type.params);
        std::int32_t result =
            execute(static_cast<std::uint32_t>(in.imm), call_args,
                    callee.type.params, depth + 1);
        if (callee.type.results) push(result);
        ++pc;
        break;
      }
      case 0x1A: (void)pop(); ++pc; break;  // drop
      case 0x1B: {                          // select
        std::int32_t cond = pop();
        std::int32_t b = pop();
        std::int32_t a = pop();
        push(cond != 0 ? a : b);
        ++pc;
        break;
      }
      case 0x20: push(locals[in.imm]); ++pc; break;
      case 0x21: locals[in.imm] = pop(); ++pc; break;
      case 0x22: {  // local.tee
        if (stack.empty()) throw trap("operand stack underflow");
        locals[in.imm] = stack.back();
        ++pc;
        break;
      }
      case 0x23: push(globals_[in.imm].value); ++pc; break;
      case 0x24: globals_[in.imm].value = pop(); ++pc; break;
      case 0x28: push(static_cast<std::int32_t>(load_mem(in.imm2, 4)));
        ++pc; break;
      case 0x2C: push(static_cast<std::int8_t>(load_mem(in.imm2, 1)));
        ++pc; break;
      case 0x2D: push(load_mem(in.imm2, 1) & 0xFF); ++pc; break;
      case 0x2E: push(static_cast<std::int16_t>(load_mem(in.imm2, 2)));
        ++pc; break;
      case 0x2F: push(load_mem(in.imm2, 2) & 0xFFFF); ++pc; break;
      case 0x36: store_mem(in.imm2, 4); ++pc; break;
      case 0x3A: store_mem(in.imm2, 1); ++pc; break;
      case 0x3B: store_mem(in.imm2, 2); ++pc; break;
      case 0x3F:  // memory.size (pages)
        push(static_cast<std::int32_t>(memory_.size() / kWasmPageBytes));
        ++pc;
        break;
      case 0x40: {  // memory.grow: old pages or -1, never past cap
        std::uint32_t delta = static_cast<std::uint32_t>(pop());
        std::size_t old_pages = memory_.size() / kWasmPageBytes;
        std::uint64_t new_bytes =
            std::uint64_t{old_pages + delta} * kWasmPageBytes;
        if (delta > (memory_cap_ / kWasmPageBytes) ||
            new_bytes > memory_cap_) {
          push(-1);
        } else {
          memory_.resize(static_cast<std::size_t>(new_bytes), 0);
          push(static_cast<std::int32_t>(old_pages));
        }
        ++pc;
        break;
      }
      case 0x41: push(in.imm); ++pc; break;
      case 0x45: push(pop() == 0 ? 1 : 0); ++pc; break;  // i32.eqz
      case 0xC0: push(static_cast<std::int8_t>(pop())); ++pc; break;
      case 0xC1: push(static_cast<std::int16_t>(pop())); ++pc; break;
      default: {
        // Binary i32 ops 0x46..0x4F and 0x6A..0x78; unary 0x67..0x69.
        if (in.op >= 0x67 && in.op <= 0x69) {
          std::uint32_t a = static_cast<std::uint32_t>(pop());
          std::uint32_t r = 0;
          if (in.op == 0x67) {          // clz
            r = 32;
            for (std::uint32_t m = 0x80000000u; m && !(a & m); m >>= 1)
              --r;
            r = 32 - r;
            if (a == 0) r = 32;
          } else if (in.op == 0x68) {   // ctz
            r = 0;
            while (r < 32 && !(a & (1u << r))) ++r;
          } else {                      // popcnt
            r = 0;
            for (std::uint32_t v = a; v; v &= v - 1) ++r;
          }
          push(static_cast<std::int32_t>(r));
          ++pc;
          break;
        }
        std::int32_t b = pop();
        std::int32_t a = pop();
        std::uint32_t ua = static_cast<std::uint32_t>(a);
        std::uint32_t ub = static_cast<std::uint32_t>(b);
        std::uint32_t r = 0;
        switch (in.op) {
          case 0x46: r = a == b; break;
          case 0x47: r = a != b; break;
          case 0x48: r = a < b; break;
          case 0x49: r = ua < ub; break;
          case 0x4A: r = a > b; break;
          case 0x4B: r = ua > ub; break;
          case 0x4C: r = a <= b; break;
          case 0x4D: r = ua <= ub; break;
          case 0x4E: r = a >= b; break;
          case 0x4F: r = ua >= ub; break;
          case 0x6A: r = ua + ub; break;
          case 0x6B: r = ua - ub; break;
          case 0x6C: r = ua * ub; break;
          case 0x6D:  // div_s
            if (b == 0) throw trap("integer divide by zero");
            if (a == std::numeric_limits<std::int32_t>::min() && b == -1)
              throw trap("integer overflow");
            r = static_cast<std::uint32_t>(a / b);
            break;
          case 0x6E:  // div_u
            if (ub == 0) throw trap("integer divide by zero");
            r = ua / ub;
            break;
          case 0x6F:  // rem_s
            if (b == 0) throw trap("integer divide by zero");
            r = (a == std::numeric_limits<std::int32_t>::min() && b == -1)
                    ? 0
                    : static_cast<std::uint32_t>(a % b);
            break;
          case 0x70:  // rem_u
            if (ub == 0) throw trap("integer divide by zero");
            r = ua % ub;
            break;
          case 0x71: r = ua & ub; break;
          case 0x72: r = ua | ub; break;
          case 0x73: r = ua ^ ub; break;
          case 0x74: r = ua << (ub & 31); break;
          case 0x75: r = static_cast<std::uint32_t>(a >> (ub & 31)); break;
          case 0x76: r = ua >> (ub & 31); break;
          case 0x77: {  // rotl
            std::uint32_t s = ub & 31;
            r = s ? (ua << s) | (ua >> (32 - s)) : ua;
            break;
          }
          case 0x78: {  // rotr
            std::uint32_t s = ub & 31;
            r = s ? (ua >> s) | (ua << (32 - s)) : ua;
            break;
          }
          default: throw trap("unsupported opcode at runtime");
        }
        push(static_cast<std::int32_t>(r));
        ++pc;
        break;
      }
    }
  }
  throw trap("fell off end of function");
}

}  // namespace gv::sandbox::interp
