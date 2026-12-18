// WASM i32 interpreter + GPU skinning tests.
// Always-on asserts (see security_phase567_test.cpp). Modules are
// hand-built bytes; expected values are computed independently here.
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
// Always-on check: assert() is compiled out under NDEBUG (Release), which
// would silently drop side effects inside assert(...) and skip the test.
// GV_CHECK always evaluates its condition exactly once and aborts on failure.
#define GV_CHECK(cond)                                                     \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, \
                   #cond);                                                 \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "gv/gpu_skinning.hpp"
#include "gv/wasm_interpreter.hpp"

using namespace gv;
using Bytes = std::vector<std::uint8_t>;
static const float kNaN = std::numeric_limits<float>::quiet_NaN();
static const float kInf = std::numeric_limits<float>::infinity();
static bool near(float a, float b, float eps = 1e-5f) {
  return std::fabs(a - b) <= eps;
}

// ---------------- WASM module builder ----------------
static void putU32(Bytes& b, std::uint32_t v) {
  do {
    std::uint8_t byte = v & 0x7F;
    v >>= 7;
    if (v) byte |= 0x80;
    b.push_back(byte);
  } while (v);
}
static void putS32(Bytes& b, std::int32_t v) {
  while (true) {
    std::uint8_t byte = static_cast<std::uint8_t>(v) & 0x7F;
    v >>= 7;  // arithmetic
    bool done = (v == 0 && !(byte & 0x40)) || (v == -1 && (byte & 0x40));
    if (!done) byte |= 0x80;
    b.push_back(byte);
    if (done) break;
  }
}
static void putName(Bytes& b, const std::string& s) {
  putU32(b, static_cast<std::uint32_t>(s.size()));
  b.insert(b.end(), s.begin(), s.end());
}
static void putSection(Bytes& b, std::uint8_t id, const Bytes& payload) {
  b.push_back(id);
  putU32(b, static_cast<std::uint32_t>(payload.size()));
  b.insert(b.end(), payload.begin(), payload.end());
}
static Bytes i32c(std::int32_t v) { Bytes b{0x41}; putS32(b, v); return b; }
static Bytes cat(std::initializer_list<Bytes> parts) {
  Bytes out;
  for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

struct Mod {
  std::vector<std::pair<int, int>> types;  // (params, results), all i32
  std::vector<std::tuple<std::string, std::string, int>> imports;
  std::vector<int> funcs;                  // type index per defined func
  std::uint32_t mem_min = 1, mem_max = 2;
  bool mem_has_max = true;
  std::vector<std::pair<bool, std::int32_t>> globals;  // (mutable, init)
  std::vector<std::pair<std::string, int>> exports;    // func exports
  std::vector<Bytes> codes;  // body incl. locals vec, excl. size prefix
  std::vector<std::pair<std::uint32_t, Bytes>> data;
  Bytes build() const {
    Bytes m{0x00, 'a', 's', 'm', 0x01, 0, 0, 0};
    if (!types.empty()) {
      Bytes s;
      putU32(s, static_cast<std::uint32_t>(types.size()));
      for (auto [params, results] : types) {
        s.push_back(0x60);
        putU32(s, params);
        for (int i = 0; i < params; ++i) s.push_back(0x7F);
        putU32(s, results);
        for (int i = 0; i < results; ++i) s.push_back(0x7F);
      }
      putSection(m, 1, s);
    }
    if (!imports.empty()) {
      Bytes s;
      putU32(s, static_cast<std::uint32_t>(imports.size()));
      for (const auto& [module, name, type_idx] : imports) {
        putName(s, module);
        putName(s, name);
        s.push_back(0);
        putU32(s, type_idx);
      }
      putSection(m, 2, s);
    }
    if (!funcs.empty()) {
      Bytes s;
      putU32(s, static_cast<std::uint32_t>(funcs.size()));
      for (int t : funcs) putU32(s, t);
      putSection(m, 3, s);
    }
    {
      Bytes s{1};
      if (mem_has_max) {
        s.push_back(1);
        putU32(s, mem_min);
        putU32(s, mem_max);
      } else {
        s.push_back(0);
        putU32(s, mem_min);
      }
      putSection(m, 5, s);
    }
    if (!globals.empty()) {
      Bytes s;
      putU32(s, static_cast<std::uint32_t>(globals.size()));
      for (auto [mut, init] : globals) {
        s.push_back(0x7F);
        s.push_back(mut ? 1 : 0);
        Bytes init_expr = i32c(init);
        s.insert(s.end(), init_expr.begin(), init_expr.end());
        s.push_back(0x0B);
      }
      putSection(m, 6, s);
    }
    if (!exports.empty()) {
      Bytes s;
      putU32(s, static_cast<std::uint32_t>(exports.size()));
      for (const auto& [name, idx] : exports) {
        putName(s, name);
        s.push_back(0);
        putU32(s, idx);
      }
      putSection(m, 7, s);
    }
    if (!codes.empty()) {
      Bytes s;
      putU32(s, static_cast<std::uint32_t>(codes.size()));
      for (const auto& body : codes) {
        putU32(s, static_cast<std::uint32_t>(body.size()));
        s.insert(s.end(), body.begin(), body.end());
      }
      putSection(m, 10, s);
    }
    if (!data.empty()) {
      Bytes s;
      putU32(s, static_cast<std::uint32_t>(data.size()));
      for (const auto& [offset, bytes] : data) {
        putU32(s, 0);
        Bytes off = i32c(static_cast<std::int32_t>(offset));
        s.insert(s.end(), off.begin(), off.end());
        s.push_back(0x0B);
        putU32(s, static_cast<std::uint32_t>(bytes.size()));
        s.insert(s.end(), bytes.begin(), bytes.end());
      }
      putSection(m, 11, s);
    }
    return m;
  }
};
// Body with `locals` extra i32 locals and the given instruction bytes
// (which must end with the function `end`).
static Bytes body(int locals, Bytes instrs) {
  Bytes b;
  if (locals == 0) {
    b.push_back(0);
  } else {
    b.push_back(1);
    putU32(b, locals);
    b.push_back(0x7F);
  }
  b.insert(b.end(), instrs.begin(), instrs.end());
  return b;
}
static sandbox::ModuleManifest manifest(std::uint32_t caps = 0) {
  sandbox::ModuleManifest mf;
  mf.declared_capabilities = caps;
  return mf;
}
static sandbox::interp::Interpreter loadOk(const Bytes& m,
                                           std::uint32_t caps = 0,
                                           const sandbox::Limits& lim = {}) {
  sandbox::interp::Interpreter interp;
  auto st = interp.load(m.data(), m.size(), manifest(caps), lim);
  GV_CHECK(st == sandbox::WasmStatus::Ok);
  GV_CHECK(interp.loaded());
  return interp;
}
static std::int32_t callOk(sandbox::interp::Interpreter& interp,
                           const char* name,
                           const std::vector<std::int32_t>& args = {}) {
  auto r = interp.callExport(name, args.data(), args.size());
  GV_CHECK(r.status == sandbox::WasmStatus::Ok);
  GV_CHECK(r.fuel_used > 0);
  return r.value;
}

// ---------------- WASM: execution ----------------
static void testWasmArithmeticAndControl() {
  Mod mod;
  mod.types = {{2, 1}, {1, 1}, {0, 1}};
  mod.funcs = {0, 1, 1, 1, 1, 2};
  mod.exports = {{"gv_on_start", 0}, {"gv_on_update", 1},
                 {"gv_on_collect", 2}, {"gv_on_touch", 3}};
  // add(a,b)
  mod.codes.push_back(body(0, cat({{0x20, 0x00, 0x20, 0x01, 0x6A, 0x0B}})));
  // sum 1..n with block/loop/br_if (locals: acc=1, i=2)
  mod.codes.push_back(body(2, cat({
      i32c(0), {0x21, 0x01}, i32c(1), {0x21, 0x02},
      {0x02, 0x40, 0x03, 0x40},
      {0x20, 0x02, 0x20, 0x00, 0x4A, 0x0D, 0x01},       // i>n -> exit
      {0x20, 0x01, 0x20, 0x02, 0x6A, 0x21, 0x01},       // acc += i
      {0x20, 0x02}, i32c(1), {0x6A, 0x21, 0x02},        // i += 1
      {0x0C, 0x00, 0x0B, 0x0B, 0x20, 0x01, 0x0B}})));
  // sign(n): if/else with i32 result
  mod.codes.push_back(body(0, cat({
      {0x20, 0x00}, i32c(0), {0x48, 0x04, 0x7F}, i32c(-1),
      {0x05}, i32c(1), {0x0B, 0x0B}})));
  // br_table dispatch (local result=1, preset 30)
  Bytes br_table{0x0E};
  putU32(br_table, 2);
  putU32(br_table, 0); putU32(br_table, 1); putU32(br_table, 2);
  mod.codes.push_back(body(1, cat({
      i32c(30), {0x21, 0x01, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x20, 0x00},
      br_table,
      {0x0B}, i32c(10), {0x21, 0x01, 0x0C, 0x01, 0x0B},
      i32c(20), {0x21, 0x01, 0x0C, 0x00, 0x0B, 0x20, 0x01, 0x0B}})));
  // select(cond): 111 if cond else 222
  mod.codes.push_back(body(0, cat({
      i32c(111), i32c(222), {0x20, 0x00, 0x1B, 0x0B}})));
  // arithmetic mix: (17%5) + (17/5)*10 + popcnt(0xF0) + clz(1) - ctz(8)
  mod.codes.push_back(body(0, cat({
      i32c(17), i32c(5), {0x6F}, i32c(17), i32c(5), {0x6D}, i32c(10),
      {0x6C, 0x6A}, i32c(0xF0), {0x69, 0x6A}, i32c(1), {0x67, 0x6A},
      i32c(8), {0x68, 0x6B, 0x0B}})));
  auto interp = loadOk(mod.build());
  GV_CHECK(callOk(interp, "gv_on_start", {19, 23}) == 42);
  GV_CHECK(callOk(interp, "gv_on_start", {-5, 5}) == 0);
  GV_CHECK(callOk(interp, "gv_on_update", {100}) == 5050);
  GV_CHECK(callOk(interp, "gv_on_update", {0}) == 0);
  GV_CHECK(callOk(interp, "gv_on_collect", {-5}) == -1);
  GV_CHECK(callOk(interp, "gv_on_collect", {5}) == 1);
  GV_CHECK(callOk(interp, "gv_on_touch", {0}) == 10);
  GV_CHECK(callOk(interp, "gv_on_touch", {1}) == 20);
  GV_CHECK(callOk(interp, "gv_on_touch", {7}) == 30);
  // Non-exported defined functions are not callable by index/name.
  auto missing = interp.callExport("gv_on_nope", nullptr, 0);
  GV_CHECK(missing.status == sandbox::WasmStatus::NotFound);
  // Arithmetic mix + select via a second module (exports are gv_on_*).
  Mod mod2;
  mod2.types = {{0, 1}, {1, 1}};
  mod2.funcs = {0, 1};
  mod2.exports = {{"gv_on_start", 0}, {"gv_on_update", 1}};
  mod2.codes = {mod.codes[5], mod.codes[4]};
  auto interp2 = loadOk(mod2.build());
  GV_CHECK(callOk(interp2, "gv_on_start") == 64);
  GV_CHECK(callOk(interp2, "gv_on_update", {1}) == 111);
  GV_CHECK(callOk(interp2, "gv_on_update", {0}) == 222);
  std::int32_t one = 1;
  auto wrong_args = interp.callExport("gv_on_start", &one, 1);
  GV_CHECK(wrong_args.status == sandbox::WasmStatus::Denied);
}

static void testWasmCallGlobalMemory() {
  Mod mod;
  mod.types = {{0, 1}, {1, 1}};
  mod.funcs = {0, 0, 0, 0, 1, 0};
  mod.globals = {{true, 10}};
  mod.exports = {{"gv_on_start", 0}, {"gv_on_update", 2},
                 {"gv_on_collect", 3}, {"gv_on_touch", 4}};
  mod.data = {{16, Bytes{'h', 'i', 0}}};
  // f0: call f1 (bump global, return it)
  mod.codes.push_back(body(0, cat({{0x10, 0x01, 0x0B}})));
  // f1: global += 5; return global
  mod.codes.push_back(body(0, cat({
      {0x23, 0x00}, i32c(5), {0x6A, 0x24, 0x00, 0x23, 0x00, 0x0B}})));
  // f2: store 0x12345678 at 0, load8_u at offset 1 -> 0x56;
  //     plus data byte at 16 ('h') -> 0x56 + 'h'
  mod.codes.push_back(body(0, cat({
      i32c(0), i32c(0x12345678), {0x36, 0x02, 0x00},
      i32c(0), {0x2D, 0x00, 0x01},
      i32c(16), {0x2D, 0x00, 0x00}, {0x6A, 0x0B}})));
  // f3: memory.size
  mod.codes.push_back(body(0, cat({{0x3F, 0x00, 0x0B}})));
  // f4: memory.grow(param)
  mod.codes.push_back(body(0, cat({{0x20, 0x00, 0x40, 0x00, 0x0B}})));
  // f5: OOB load at 65536 (past 1 page; valid after grow to 2)
  mod.codes.push_back(body(0, cat({i32c(65536), {0x28, 0x02, 0x00, 0x0B}})));
  auto interp = loadOk(mod.build());
  GV_CHECK(interp.memorySize() == 65536);
  GV_CHECK(interp.memoryCap() == 2 * 65536);
  GV_CHECK(callOk(interp, "gv_on_start") == 15);
  GV_CHECK(callOk(interp, "gv_on_start") == 20);  // state persists
  GV_CHECK(callOk(interp, "gv_on_update") == 0x56 + 'h');
  std::uint8_t stored[4] = {};
  GV_CHECK(interp.readMemory(0, stored, 4));
  GV_CHECK(stored[0] == 0x78 && stored[3] == 0x12);  // little-endian
  GV_CHECK(!interp.readMemory(65535, stored, 4));     // host slice check
  GV_CHECK(callOk(interp, "gv_on_collect") == 1);     // size: 1 page
  GV_CHECK(callOk(interp, "gv_on_touch", {1}) == 1);  // grow -> old pages
  GV_CHECK(interp.memorySize() == 2 * 65536);
  GV_CHECK(callOk(interp, "gv_on_touch", {1}) == -1);        // declared max
  GV_CHECK(callOk(interp, "gv_on_touch", {1 << 20}) == -1);  // huge delta
  GV_CHECK(callOk(interp, "gv_on_collect") == 2);
}

static void testWasmTrapsAndFuel() {
  Mod mod;
  mod.types = {{0, 1}, {0, 0}};
  mod.funcs = {0, 0, 0, 1, 0};
  mod.exports = {{"gv_on_start", 0}, {"gv_on_update", 1},
                 {"gv_on_collect", 2}, {"gv_on_touch", 3}};
  mod.codes.push_back(body(0, cat({i32c(1), i32c(0), {0x6D, 0x0B}})));
  mod.codes.push_back(body(0, cat({{0x00, 0x0B}})));  // unreachable
  // infinite loop
  mod.codes.push_back(body(0, cat({{0x03, 0x40, 0x0C, 0x00, 0x0B},
                                   i32c(7), {0x0B}})));
  // self-recursion
  mod.codes.push_back(body(0, cat({{0x10, 0x03, 0x0B}})));
  // OOB load
  mod.codes.push_back(body(0, cat({i32c(70000), {0x28, 0x02, 0x00, 0x0B}})));
  auto interp = loadOk(mod.build());
  auto r = interp.callExport("gv_on_start", nullptr, 0);
  GV_CHECK(r.status == sandbox::WasmStatus::Trap);
  r = interp.callExport("gv_on_update", nullptr, 0);
  GV_CHECK(r.status == sandbox::WasmStatus::Trap);
  r = interp.callExport("gv_on_collect", nullptr, 0, 1000);
  GV_CHECK(r.status == sandbox::WasmStatus::OutOfFuel);
  GV_CHECK(r.fuel_used == 1000);
  // Budget above the module limit is clamped, not widened: default
  // fuel is 200000, so an infinite loop still terminates.
  r = interp.callExport("gv_on_collect", nullptr, 0, 1ull << 40);
  GV_CHECK(r.status == sandbox::WasmStatus::OutOfFuel);
  GV_CHECK(r.fuel_used == sandbox::Limits{}.fuel);
  r = interp.callExport("gv_on_touch", nullptr, 0);
  GV_CHECK(r.status == sandbox::WasmStatus::Trap);  // call depth
  // Instance survives traps and stays callable.
  GV_CHECK(interp.loaded());
}

static void testWasmHostImports() {
  Mod mod;
  mod.types = {{1, 0}, {0, 1}, {1, 1}};
  mod.imports = {{"gv", "add_score", 0}, {"gv", "score", 1},
                 {"gv", "message", 0}};
  mod.funcs = {2};
  mod.exports = {{"gv_on_start", 3}};
  mod.data = {{16, Bytes{'h', 'e', 'l', 'l', 'o', 0}}};
  // add_score(param); message(16); return score()
  mod.codes.push_back(body(0, cat({
      {0x20, 0x00, 0x10, 0x00}, i32c(16), {0x10, 0x02, 0x10, 0x01, 0x0B}})));
  std::uint32_t caps = sdk::bits(sdk::Capability::Score) |
                       sdk::bits(sdk::Capability::Message);
  auto interp = loadOk(mod.build(), caps);
  // No host bound: denied, not faked.
  std::int32_t arg = 5;
  auto r = interp.callExport("gv_on_start", &arg, 1);
  GV_CHECK(r.status == sandbox::WasmStatus::Denied);

  int score = 100;
  std::string seen_message;
  interp.setHost([&](std::string_view name, const std::int32_t* args,
                     std::size_t argc, std::int32_t& result,
                     const std::uint8_t* memory, std::size_t memory_size) {
    if (name == "add_score") { score += args[0]; return true; }
    if (name == "score") { result = score; return true; }
    if (name == "message") {
      return sandbox::readGuestString(memory, memory_size,
                                      static_cast<std::uint32_t>(args[0]),
                                      512, seen_message);
    }
    (void)argc;
    return false;  // anything else denied
  });
  GV_CHECK(callOk(interp, "gv_on_start", {7}) == 107);
  GV_CHECK(seen_message == "hello");
  // Host denial propagates as Denied.
  interp.setHost([](std::string_view, const std::int32_t*, std::size_t,
                    std::int32_t&, const std::uint8_t*, std::size_t) {
    return false;
  });
  r = interp.callExport("gv_on_start", &arg, 1);
  GV_CHECK(r.status == sandbox::WasmStatus::Denied);
  // Host exception becomes a trap, never propagates.
  interp.setHost([](std::string_view, const std::int32_t*, std::size_t,
                    std::int32_t&, const std::uint8_t*, std::size_t) -> bool {
    throw 42;
  });
  r = interp.callExport("gv_on_start", &arg, 1);
  GV_CHECK(r.status == sandbox::WasmStatus::Trap);
}

static void expectLoadFail(const Mod& mod, std::uint32_t caps = 0,
                           const sandbox::Limits& lim = {}) {
  Bytes m = mod.build();
  sandbox::interp::Interpreter interp;
  GV_CHECK(interp.load(m.data(), m.size(), manifest(caps), lim) ==
         sandbox::WasmStatus::InvalidModule);
  GV_CHECK(!interp.loaded());
  GV_CHECK(!interp.lastError().empty());
}
static Mod simpleMod(Bytes code, int params = 0, int results = 1) {
  Mod mod;
  mod.types = {{params, results}};
  mod.funcs = {0};
  mod.exports = {{"gv_on_start", 0}};
  mod.codes = {body(0, std::move(code))};
  return mod;
}
static void testWasmRejected() {
  // WASI import (no WASI, exact gv module only).
  {
    Mod mod = simpleMod(cat({i32c(0), {0x0B}}));
    mod.types.push_back({0, 0});
    mod.imports = {{"wasi_snapshot_preview1", "fd_write", 1}};
    mod.exports = {{"gv_on_start", 1}};
    expectLoadFail(mod, sdk::kAllCapabilities);
  }
  // Unknown gv.* name (prefix escape) denied by exact allowlist.
  {
    Mod mod = simpleMod(cat({i32c(0), {0x0B}}));
    mod.types.push_back({0, 0});
    mod.imports = {{"gv", "economy_mint_gvcoin", 1}};
    mod.exports = {{"gv_on_start", 1}};
    expectLoadFail(mod, sdk::kAllCapabilities);
  }
  // Known import without declared capability.
  {
    Mod mod = simpleMod(cat({i32c(0), {0x0B}}));
    mod.types.push_back({1, 0});
    mod.imports = {{"gv", "message", 1}};
    mod.exports = {{"gv_on_start", 1}};
    expectLoadFail(mod, 0);
  }
  // Host function needing float/Vec3 signature: unsupported in subset.
  {
    Mod mod = simpleMod(cat({i32c(0), {0x0B}}));
    mod.types.push_back({3, 0});
    mod.imports = {{"gv", "teleport", 1}};
    mod.exports = {{"gv_on_start", 1}};
    expectLoadFail(mod, sdk::bits(sdk::Capability::Teleport));
  }
  // Import signature mismatch (gv.score is ()->i32, declared (i32)->i32).
  {
    Mod mod = simpleMod(cat({i32c(0), {0x0B}}));
    mod.types.push_back({1, 1});
    mod.imports = {{"gv", "score", 1}};
    mod.exports = {{"gv_on_start", 1}};
    expectLoadFail(mod, sdk::bits(sdk::Capability::Score));
  }
  // Unsupported opcodes rejected at load, before any execution.
  expectLoadFail(simpleMod(cat({{0x43, 0, 0, 0, 0, 0x0B}})));  // f32.const
  expectLoadFail(simpleMod(cat({i32c(0), {0x11, 0x00, 0x00, 0x0B}})));
  expectLoadFail(simpleMod(cat({{0x20, 0x09, 0x0B}})));  // local OOB
  expectLoadFail(simpleMod(cat({{0x0C, 0x05, 0x0B}})));  // label OOB
  expectLoadFail(simpleMod(cat({{0x02, 0x40, 0x0B}})));  // missing result
  // global.set on immutable global.
  {
    Mod mod = simpleMod(cat({i32c(1), {0x24, 0x00, 0x23, 0x00, 0x0B}}));
    mod.globals = {{false, 3}};
    expectLoadFail(mod);
  }
  // Data segment past initial memory.
  {
    Mod mod = simpleMod(cat({i32c(0), {0x0B}}));
    mod.data = {{65535, Bytes{1, 2}}};
    expectLoadFail(mod);
  }
  // Declared memory maximum over the host limit (gate).
  {
    Mod mod = simpleMod(cat({i32c(0), {0x0B}}));
    mod.mem_min = 1;
    mod.mem_max = 64;  // 4 MiB max, limit below is 64 KiB
    sandbox::Limits lim;
    lim.memory_bytes = 65536;
    expectLoadFail(mod, 0, lim);
  }
  // Truncated / garbage input.
  {
    sandbox::interp::Interpreter interp;
    Bytes junk{0x00, 'a', 's'};
    GV_CHECK(interp.load(junk.data(), junk.size(), manifest()) ==
           sandbox::WasmStatus::InvalidModule);
    GV_CHECK(interp.load(nullptr, 0, manifest()) ==
           sandbox::WasmStatus::InvalidModule);
  }
  // Failed load clears a previously loaded module (fail closed).
  {
    Mod good = simpleMod(cat({i32c(9), {0x0B}}));
    auto interp = loadOk(good.build());
    GV_CHECK(callOk(interp, "gv_on_start") == 9);
    Bytes junk{1, 2, 3};
    GV_CHECK(interp.load(junk.data(), junk.size(), manifest()) ==
           sandbox::WasmStatus::InvalidModule);
    GV_CHECK(!interp.loaded());
    auto r = interp.callExport("gv_on_start", nullptr, 0);
    GV_CHECK(r.status == sandbox::WasmStatus::NotFound);
  }
  // Host signature table agrees with the exact allowlist for i32 hosts
  // and rejects float/Vec3 hosts + unknown names.
  sandbox::interp::FuncType ft;
  GV_CHECK(sandbox::interp::hostSignature("message", ft) &&
         ft.params == 1 && ft.results == 0);
  GV_CHECK(!sandbox::interp::hostSignature("teleport", ft));
  GV_CHECK(!sandbox::interp::hostSignature("economy_mint_gvcoin", ft));
  GV_CHECK(!sandbox::interp::hostSignature("message ", ft));
}

// ---------------- Skinning ----------------
using namespace gpu::skin;
using gpu::GpuStatus;
static SkinnedVertex vertex(Vec3 pos, Vec3 normal,
                            std::uint8_t j0, float w0,
                            std::uint8_t j1 = 0, float w1 = 0.f) {
  SkinnedVertex v;
  v.position[0] = pos.x; v.position[1] = pos.y; v.position[2] = pos.z;
  v.normal[0] = normal.x; v.normal[1] = normal.y; v.normal[2] = normal.z;
  v.joints[0] = j0; v.weights[0] = w0;
  v.joints[1] = j1; v.weights[1] = w1;
  v.weights[2] = 0.f; v.weights[3] = 0.f;
  return v;
}
static void testSkinningMatrices() {
  Mat4 id = Mat4::identity();
  Vec3 p = transformPoint(id, {1, 2, 3});
  GV_CHECK(near(p.x, 1) && near(p.y, 2) && near(p.z, 3));
  // multiply applies right operand first: T * R rotates then translates.
  const float kHalfPi = 1.57079632679f;
  Mat4 tr = multiply(Mat4::translation(10, 0, 0), Mat4::rotationZ(kHalfPi));
  p = transformPoint(tr, {1, 0, 0});  // (1,0,0)->(0,1,0)->(10,1,0)
  GV_CHECK(near(p.x, 10, 1e-4f) && near(p.y, 1, 1e-4f) && near(p.z, 0));
  // Inverse round-trips; singular rejected.
  Mat4 m = multiply(Mat4::translation(3, -2, 5),
                    multiply(Mat4::rotationY(0.7f), Mat4::scale(2, 2, 2)));
  Mat4 inv;
  GV_CHECK(inverse(m, inv));
  Mat4 should_be_id = multiply(m, inv);
  for (int i = 0; i < 16; ++i)
    GV_CHECK(near(should_be_id.m[i], id.m[i], 1e-4f));
  Mat4 singular = Mat4::scale(1, 0, 1);
  Mat4 untouched = Mat4::translation(9, 9, 9);
  Mat4 out = untouched;
  GV_CHECK(!inverse(singular, out));
  GV_CHECK(out.m[12] == 9);
  Mat4 nan_mat = id;
  nan_mat.m[0] = kNaN;
  GV_CHECK(!inverse(nan_mat, out));
  GV_CHECK(!nan_mat.isFinite());

  // Hierarchy: root translated, child rotated; cycle/forward rejected.
  std::int32_t parents[2] = {-1, 0};
  Mat4 local[2] = {Mat4::translation(0, 5, 0), Mat4::rotationZ(kHalfPi)};
  Mat4 world[2];
  GV_CHECK(computeWorldMatrices(parents, local, 2, world) == GpuStatus::Ok);
  p = transformPoint(world[1], {1, 0, 0});
  GV_CHECK(near(p.x, 0, 1e-4f) && near(p.y, 6, 1e-4f));
  std::int32_t cycle[2] = {1, 0};
  GV_CHECK(computeWorldMatrices(cycle, local, 2, world) ==
         GpuStatus::InvalidArgument);
  std::int32_t bad_parent[1] = {-2};
  GV_CHECK(computeWorldMatrices(bad_parent, local, 1, world) ==
         GpuStatus::InvalidArgument);
  GV_CHECK(computeWorldMatrices(parents, local, kMaxSkinJoints + 1, world) ==
         GpuStatus::QuotaExceeded);

  // Joint = world * inverseBind: identity world + bind offset cancels.
  Mat4 bind_world[1] = {Mat4::translation(0, 5, 0)};
  Mat4 inverse_bind[1];
  GV_CHECK(inverse(bind_world[0], inverse_bind[0]));
  Mat4 joint[1];
  GV_CHECK(computeJointMatrices(bind_world, inverse_bind, 1, joint) ==
         GpuStatus::Ok);
  p = transformPoint(joint[0], {1, 2, 3});  // bind pose: unchanged
  GV_CHECK(near(p.x, 1) && near(p.y, 2) && near(p.z, 3));
  // Packing is a checked column-major copy.
  float packed[16] = {};
  GV_CHECK(packJointMatrices(joint, 1, packed, 16) == GpuStatus::Ok);
  GV_CHECK(std::memcmp(packed, joint[0].m, sizeof(packed)) == 0);
  GV_CHECK(packJointMatrices(joint, 1, packed, 15) ==
         GpuStatus::QuotaExceeded);
  GV_CHECK(packJointMatrices(nullptr, 1, packed, 16) ==
         GpuStatus::InvalidArgument);
}

static void testSkinningCpuReference() {
  const float kHalfPi = 1.57079632679f;
  Mat4 joints[2] = {Mat4::translation(10, 0, 0), Mat4::rotationZ(kHalfPi)};
  SkinnedResult out;
  // Single influence: pure translation, normal unchanged.
  GV_CHECK(skinVertex(vertex({1, 2, 3}, {0, 0, 1}, 0, 1.f), joints, 2, out));
  GV_CHECK(near(out.position.x, 11) && near(out.position.y, 2));
  GV_CHECK(near(out.normal.z, 1));
  // 50/50 blend of translation and rotation (blended matrix):
  // M = 0.5*T(10,0,0) + 0.5*Rz90; p=(2,0,0) -> x=0.5*2+5=6? compute:
  // T*p=(12,0,0), R*p=(0,2,0); blended-matrix result = average = (6,1,0).
  GV_CHECK(skinVertex(vertex({2, 0, 0}, {1, 0, 0}, 0, 0.5f, 1, 0.5f),
                    joints, 2, out));
  GV_CHECK(near(out.position.x, 6, 1e-4f) && near(out.position.y, 1, 1e-4f));
  // Normal: mat3(M)*(1,0,0) = (0.5,0.5,0) normalised.
  GV_CHECK(near(out.normal.x, 0.70710678f, 1e-4f));
  GV_CHECK(near(out.normal.y, 0.70710678f, 1e-4f));
  GV_CHECK(near(out.normal.length(), 1.f, 1e-4f));
  // Unnormalised weights (2,2) behave exactly like (0.5,0.5).
  SkinnedResult out2;
  GV_CHECK(skinVertex(vertex({2, 0, 0}, {1, 0, 0}, 0, 2.f, 1, 2.f),
                    joints, 2, out2));
  GV_CHECK(near(out2.position.x, out.position.x));
  GV_CHECK(near(out2.position.y, out.position.y));
  // Batch form.
  SkinnedVertex verts[2] = {vertex({0, 0, 0}, {0, 1, 0}, 0, 1.f),
                            vertex({1, 0, 0}, {0, 1, 0}, 1, 1.f)};
  SkinnedResult results[2];
  GV_CHECK(skinVertices(verts, 2, joints, 2, results) == GpuStatus::Ok);
  GV_CHECK(near(results[0].position.x, 10));
  GV_CHECK(near(results[1].position.y, 1, 1e-4f));
  GV_CHECK(skinVertices(verts, kMaxSkinnedVertices + 1, joints, 2, results) ==
         GpuStatus::QuotaExceeded);
  GV_CHECK(validateSkinnedMesh(verts, 2, 2) == GpuStatus::Ok);

  // Invalid vertices are rejected, never skinned into garbage.
  GV_CHECK(!validateSkinnedVertex(vertex({0, 0, 0}, {0, 1, 0}, 5, 1.f), 2));
  GV_CHECK(!validateSkinnedVertex(vertex({0, 0, 0}, {0, 1, 0}, 0, 0.f), 2));
  GV_CHECK(!validateSkinnedVertex(
      vertex({0, 0, 0}, {0, 1, 0}, 0, -0.5f, 1, 1.5f), 2));
  GV_CHECK(!validateSkinnedVertex(vertex({kNaN, 0, 0}, {0, 1, 0}, 0, 1.f), 2));
  GV_CHECK(!validateSkinnedVertex(vertex({0, 0, 0}, {0, 0, 0}, 0, 1.f), 2));
  SkinnedVertex bad_weight = vertex({0, 0, 0}, {0, 1, 0}, 0, kInf);
  GV_CHECK(!skinVertex(bad_weight, joints, 2, out));
  GV_CHECK(!skinVertex(verts[0], nullptr, 2, out));
  GV_CHECK(!skinVertex(verts[0], joints, 0, out));
  GV_CHECK(validateSkinnedMesh(verts, 2, kMaxSkinJoints + 1) ==
         GpuStatus::InvalidArgument);
}

static void testSkinningShaderAndCaps() {
  GV_CHECK(sizeof(SkinnedVertex) == 56);
  GV_CHECK(kSkinnedVertexLayout.size() == 6);
  for (const auto& attr : kSkinnedVertexLayout) {
    GV_CHECK(std::strstr(kSkinningVertexShader, attr.name) != nullptr);
    std::string loc =
        "layout(location = " + std::to_string(attr.location) + ")";
    GV_CHECK(std::strstr(kSkinningVertexShader, loc.c_str()) != nullptr);
  }
  // Shader joint array size must equal the CPU cap.
  std::string array_decl =
      "u_joint_matrices[" + std::to_string(kMaxSkinJoints) + "]";
  GV_CHECK(std::strstr(kSkinningVertexShader, array_decl.c_str()) != nullptr);
  GV_CHECK(std::strstr(kSkinningVertexShader, "uvec4 a_joints") != nullptr);
  GV_CHECK(gpu::validateShaderSource(kSkinningVertexShader,
                                   gpu::kMaxShaderBytes));
  // Varyings match the existing fragment shader.
  for (const char* varying : {"v_uv", "v_color", "v_light"}) {
    GV_CHECK(std::strstr(kSkinningVertexShader, varying) != nullptr);
    GV_CHECK(std::strstr(gpu::kFragmentShader, varying) != nullptr);
  }
  // Caps: ES 3.0 minimums (16 attribs, 224 uniform vectors) pass.
  std::vector<std::string> reasons;
  SkinningCaps es3_min{16, 224};
  GV_CHECK(validateSkinningCaps(es3_min, &reasons) == GpuStatus::Ok);
  GV_CHECK(reasons.empty());
  GV_CHECK(kRequiredVertexUniformVectors <= 224);
  SkinningCaps low_uniforms{16, 128};
  GV_CHECK(validateSkinningCaps(low_uniforms, &reasons) ==
         GpuStatus::CapsTooLow);
  GV_CHECK(!reasons.empty());
  SkinningCaps low_attribs{4, 224};  // unskinned layout only
  GV_CHECK(validateSkinningCaps(low_attribs, nullptr) ==
         GpuStatus::CapsTooLow);
  SkinningCaps zero{};
  GV_CHECK(validateSkinningCaps(zero, nullptr) == GpuStatus::CapsTooLow);
  // GpuCaps overload: attribs checked on top of base requirements.
  gpu::GpuCaps caps{3, 0, 4096, 4096, 16, 32, 4};
  GV_CHECK(validateSkinningCaps(caps, nullptr) == GpuStatus::Ok);
  caps.max_vertex_attribs = 4;
  GV_CHECK(validateSkinningCaps(caps, nullptr) == GpuStatus::CapsTooLow);
}

int main() {
  try {
    testWasmArithmeticAndControl();
    testWasmCallGlobalMemory();
    testWasmTrapsAndFuel();
    testWasmHostImports();
    testWasmRejected();
    testSkinningMatrices();
    testSkinningCpuReference();
    testSkinningShaderAndCaps();
  } catch (...) {
    return 1;
  }
  return 0;
}
