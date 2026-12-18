// GPU abstraction / GLES3 scaffold + WASM runtime scaffold tests.
// Always-on asserts (see security_phase567_test.cpp for why): these cover
// the CPU-side halves that are real today -- caps validation, batching/
// culling stats, binary WASM parsing + sandbox gate, runtime choice
// matrix, and the honest Unavailable behaviour of both backends when no
// GL context / WASM runtime is compiled in.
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
#include <vector>
#include "gv/gpu_renderer.hpp"
#include "gv/wasm_runtime.hpp"

using namespace gv;
static const float kNaN = std::numeric_limits<float>::quiet_NaN();
static const float kInf = std::numeric_limits<float>::infinity();

// ---------------- GPU: layout, shaders, caps ----------------
static void testLayoutAndShaders() {
  GV_CHECK(sizeof(gpu::GpuVertex) == 36);
  GV_CHECK(gpu::kVertexLayout.size() == 4);
  GV_CHECK(gpu::kVertexLayout[0].location == 0 &&
         gpu::kVertexLayout[0].offset == 0);
  GV_CHECK(gpu::kVertexLayout[3].offset == 32 &&
         gpu::kVertexLayout[3].normalized);
  // Every layout attribute must exist in the vertex shader by name and
  // location, or the GL backend would silently feed garbage.
  for (const auto& attr : gpu::kVertexLayout) {
    GV_CHECK(std::strstr(gpu::kVertexShader, attr.name) != nullptr);
    std::string loc = "layout(location = " +
                      std::to_string(attr.location) + ")";
    GV_CHECK(std::strstr(gpu::kVertexShader, loc.c_str()) != nullptr);
  }
  GV_CHECK(gpu::validateShaderSource(gpu::kVertexShader,
                                   gpu::kMaxShaderBytes));
  GV_CHECK(gpu::validateShaderSource(gpu::kFragmentShader,
                                   gpu::kMaxShaderBytes));
  GV_CHECK(!gpu::validateShaderSource(nullptr, gpu::kMaxShaderBytes));
  GV_CHECK(!gpu::validateShaderSource("", gpu::kMaxShaderBytes));
  GV_CHECK(!gpu::validateShaderSource("#version 100\nvoid main(){}",
                                    gpu::kMaxShaderBytes));  // ES 2.0
  GV_CHECK(!gpu::validateShaderSource(gpu::kVertexShader, 8));  // over cap
}

static void testCaps() {
  gpu::GpuCaps good{3, 0, 4096, 4096, 16, 32, 4};
  std::vector<std::string> reasons;
  GV_CHECK(gpu::validateCaps(good, {}, &reasons) == gpu::GpuStatus::Ok);
  GV_CHECK(reasons.empty());
  gpu::GpuCaps es2 = good; es2.major_version = 2;
  GV_CHECK(gpu::validateCaps(es2, {}, &reasons) ==
         gpu::GpuStatus::CapsTooLow);
  GV_CHECK(!reasons.empty());
  gpu::GpuCaps tiny_tex = good; tiny_tex.max_texture_size = 1024;
  GV_CHECK(gpu::validateCaps(tiny_tex, {}, nullptr) ==
         gpu::GpuStatus::CapsTooLow);
  gpu::GpuCaps no_attribs = good; no_attribs.max_vertex_attribs = 2;
  GV_CHECK(gpu::validateCaps(no_attribs, {}, nullptr) ==
         gpu::GpuStatus::CapsTooLow);
  gpu::GpuCaps zero{};  // failed driver query must fail closed
  GV_CHECK(gpu::validateCaps(zero, {}, nullptr) ==
         gpu::GpuStatus::CapsTooLow);
  gpu::GpuCaps negative = good; negative.max_texture_units = -1;
  GV_CHECK(gpu::validateCaps(negative, {}, nullptr) ==
         gpu::GpuStatus::CapsTooLow);
  gpu::GpuCaps es31 = good; es31.minor_version = 1;  // newer is fine
  GV_CHECK(gpu::validateCaps(es31, {}, nullptr) == gpu::GpuStatus::Ok);
}

// ---------------- GPU: batching / culling / validation ----------------
static gpu::GpuDrawItem item(std::uint32_t material, Vec3 center,
                             std::uint32_t offset, std::uint32_t count) {
  gpu::GpuDrawItem it;
  it.material_id = material;
  it.center = center;
  it.radius = 1.f;
  it.index_offset = offset;
  it.index_count = count;
  return it;
}

static void testBatchPlanner() {
  gpu::BatchPlanner planner;
  const std::size_t total_indices = 36;  // 12 triangles available
  // Camera at origin looking -z; visible() cone is wide, so "behind"
  // means far behind / beyond max distance.
  GV_CHECK(planner.add(item(2, {0, 0, -10}, 0, 6), total_indices));
  GV_CHECK(planner.add(item(1, {1, 0, -10}, 6, 6), total_indices));
  GV_CHECK(planner.add(item(2, {2, 0, -10}, 12, 3), total_indices));
  GV_CHECK(planner.add(item(1, {0, 0, -5000}, 15, 3), total_indices));
  // Invalid items are dropped, never queued:
  GV_CHECK(!planner.add(item(1, {kNaN, 0, -10}, 18, 3), total_indices));
  GV_CHECK(!planner.add(item(1, {0, 0, -10}, 34, 6), total_indices));  // OOB
  GV_CHECK(!planner.add(item(1, {0, 0, -10}, 18, 4), total_indices));  // %3
  GV_CHECK(!planner.add(item(1, {0, 0, -10}, 18, 0), total_indices));
  auto bad_radius = item(1, {0, 0, -10}, 18, 3);
  bad_radius.radius = kInf;
  GV_CHECK(!planner.add(bad_radius, total_indices));

  const auto& batches = planner.build({0, 0, 0}, {0, 0, -1}, 300.f);
  const auto& stats = planner.stats();
  GV_CHECK(stats.submitted == 9);
  GV_CHECK(stats.dropped == 5);
  GV_CHECK(stats.culled == 1);          // the -5000 item
  GV_CHECK(batches.size() == 2);        // materials 1 and 2
  GV_CHECK(stats.batches == 2);
  GV_CHECK(stats.draw_calls == 3);      // one per kept item, honest count
  GV_CHECK(stats.triangles == (6 + 6 + 3) / 3);
  // Deterministic order: material 1 batch first.
  GV_CHECK(batches[0].material_id == 1 && batches[0].item_count == 1);
  GV_CHECK(batches[1].material_id == 2 && batches[1].item_count == 2);
  GV_CHECK(batches[1].index_count == 9);

  planner.clear();
  GV_CHECK(planner.stats().submitted == 0 && planner.items().empty());
  const auto& empty = planner.build({0, 0, 0}, {0, 0, -1}, 300.f);
  GV_CHECK(empty.empty() && planner.stats().triangles == 0);
}

static void testGeometryValidation() {
  gpu::GpuVertex verts[3]{};
  std::uint32_t idx[3] = {0, 1, 2};
  GV_CHECK(gpu::validateGeometry(verts, 3, idx, 3) == gpu::GpuStatus::Ok);
  idx[2] = 3;  // == vertex_count: out of range
  GV_CHECK(gpu::validateGeometry(verts, 3, idx, 3) ==
         gpu::GpuStatus::InvalidArgument);
  idx[2] = 2;
  verts[1].position[0] = kNaN;
  GV_CHECK(gpu::validateGeometry(verts, 3, idx, 3) ==
         gpu::GpuStatus::InvalidArgument);
  verts[1].position[0] = 0.f;
  GV_CHECK(gpu::validateGeometry(nullptr, 3, idx, 3) ==
         gpu::GpuStatus::InvalidArgument);
  GV_CHECK(gpu::validateGeometry(verts, gpu::kMaxVerticesPerFrame + 1, idx,
                               3) == gpu::GpuStatus::QuotaExceeded);
  GV_CHECK(gpu::validateGeometry(verts, 3, idx, 4) ==
         gpu::GpuStatus::InvalidArgument);  // not whole triangles
  GV_CHECK(gpu::validateGeometry(nullptr, 0, nullptr, 0) ==
         gpu::GpuStatus::Ok);  // empty frame is legal (clear only)
}

static void testGles3BackendHonesty() {
  gpu::Gles3Renderer renderer;
#ifdef GV_HAS_GLES3
  // With GL compiled in but no current context in this test process,
  // init must fail closed (caps query returns zeros), never crash or
  // claim success. (On a device harness with a real context this branch
  // is not exercised; device testing is still required -- see README.)
  GV_CHECK(renderer.available());
  GV_CHECK(renderer.init(640, 360) != gpu::GpuStatus::Ok ||
         renderer.initialized());
#else
  GV_CHECK(!renderer.available());
  GV_CHECK(renderer.init(640, 360) == gpu::GpuStatus::Unavailable);
  GV_CHECK(!renderer.lastError().empty());
  gpu::FrameInput frame;
  gpu::GpuFrameStats stats;
  stats.draw_calls = 999;  // must be reset, not left as a fake result
  GV_CHECK(renderer.renderFrame(frame, stats) ==
         gpu::GpuStatus::Unavailable);
  GV_CHECK(stats.draw_calls == 0 && stats.triangles == 0);
  GV_CHECK(renderer.resize(10, 10) == gpu::GpuStatus::Unavailable);
  renderer.shutdown();  // idempotent, safe when never initialised
  renderer.shutdown();
#endif
}

// ---------------- WASM: module builder ----------------
using Bytes = std::vector<std::uint8_t>;
static void putU32(Bytes& b, std::uint32_t v) {  // LEB128
  do {
    std::uint8_t byte = v & 0x7F;
    v >>= 7;
    if (v) byte |= 0x80;
    b.push_back(byte);
  } while (v);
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
static Bytes header() { return {0x00, 'a', 's', 'm', 0x01, 0, 0, 0}; }

// Minimal valid GameVerse module: imports gv.message, defines 16..64
// pages of memory, exports memory + gv_on_start.
static Bytes goodModule() {
  Bytes m = header();
  putSection(m, 1, {1, 0x60, 0, 0});              // type: () -> ()
  Bytes imports; putU32(imports, 1);
  putName(imports, "gv"); putName(imports, "message");
  imports.push_back(0); putU32(imports, 0);       // func, type 0
  putSection(m, 2, imports);
  putSection(m, 3, {1, 0});                       // function: type 0
  putSection(m, 5, {1, 1, 16, 64});               // memory 16..64 pages
  Bytes exports; putU32(exports, 2);
  putName(exports, "memory"); exports.push_back(2); putU32(exports, 0);
  putName(exports, "gv_on_start"); exports.push_back(0); putU32(exports, 1);
  putSection(m, 7, exports);
  putSection(m, 10, {1, 2, 0, 0x0B});             // code: locals=0, end
  return m;
}
static sandbox::ModuleManifest manifest() {
  sandbox::ModuleManifest mf;
  mf.declared_capabilities = sdk::bits(sdk::Capability::Message);
  return mf;
}
static sandbox::Validation validate(const Bytes& m,
                                    sandbox::ModuleManifest mf = manifest(),
                                    const sandbox::Limits& lim = {}) {
  return sandbox::validateModuleBytes(m.data(), m.size(), mf, lim);
}

static void testWasmGoodModule() {
  Bytes m = goodModule();
  sandbox::ParsedModule parsed;
  auto v = sandbox::validateModuleBytes(m.data(), m.size(), manifest(), {},
                                        &parsed);
  GV_CHECK(v.ok);
  GV_CHECK(parsed.ok && parsed.has_memory && parsed.memory_has_max);
  GV_CHECK(parsed.memory_min_pages == 16 && parsed.memory_max_pages == 64);
  GV_CHECK(parsed.imports.size() == 1 && parsed.imports[0].module == "gv");
  GV_CHECK(parsed.exports.size() == 2);
  // Unavailable runtime: valid module -> Unavailable (not fake success),
  // invalid module -> InvalidModule (validation is real).
  auto runtime = sandbox::makeDefaultRuntime();
  GV_CHECK(!runtime->available());
  GV_CHECK(runtime->kind() == sandbox::RuntimeKind::None);
  sandbox::ModuleHandle handle = 123;
  GV_CHECK(runtime->loadModule(m.data(), m.size(), manifest(), {}, handle) ==
         sandbox::WasmStatus::Unavailable);
  GV_CHECK(handle == sandbox::kInvalidModule);
  GV_CHECK(runtime->loadedModules() == 0);
  sandbox::CallRequest req{"gv_on_start", nullptr, 0, 0};
  GV_CHECK(runtime->callExport(handle, req).status ==
         sandbox::WasmStatus::Unavailable);
  runtime->unloadModule(handle);  // no-op, no crash
}

static void testWasmRejectedModules() {
  { Bytes m = goodModule(); m[1] = 'x';           // bad magic
    GV_CHECK(!validate(m).ok); }
  { Bytes m = goodModule(); m[4] = 0x02;          // version 2
    GV_CHECK(!validate(m).ok); }
  { Bytes m = {0x00, 'a', 's'};                   // truncated header
    GV_CHECK(!validate(m).ok); }
  { Bytes m = goodModule(); m.resize(m.size() - 1);  // truncated section
    GV_CHECK(!validate(m).ok); }
  { Bytes m = header();                            // section size overrun
    m.insert(m.end(), {1, 0x7F, 0x60});
    GV_CHECK(!validate(m).ok); }
  { Bytes m = header();                            // LEB128 > u32
    m.insert(m.end(), {1, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F, 0});
    GV_CHECK(!validate(m).ok); }
  { Bytes m = header();                            // unknown section id
    putSection(m, 99, {0});
    GV_CHECK(!validate(m).ok); }
  { Bytes m = header();                            // duplicate section
    putSection(m, 1, {1, 0x60, 0, 0});
    putSection(m, 1, {1, 0x60, 0, 0});
    GV_CHECK(!validate(m).ok); }
  { Bytes m = header();                            // out of order
    putSection(m, 3, {1, 0});
    putSection(m, 1, {1, 0x60, 0, 0});
    GV_CHECK(!validate(m).ok); }
  { // WASI import: the classic sandbox escape, denied by allowlist.
    Bytes m = header();
    putSection(m, 1, {1, 0x60, 0, 0});
    Bytes imports; putU32(imports, 1);
    putName(imports, "wasi_snapshot_preview1"); putName(imports, "fd_write");
    imports.push_back(0); putU32(imports, 0);
    putSection(m, 2, imports);
    putSection(m, 3, {1, 0});
    putSection(m, 5, {1, 1, 16, 64});
    Bytes exports; putU32(exports, 2);
    putName(exports, "memory"); exports.push_back(2); putU32(exports, 0);
    putName(exports, "gv_on_start"); exports.push_back(0); putU32(exports, 1);
    putSection(m, 7, exports);
    putSection(m, 10, {1, 2, 0, 0x0B});
    GV_CHECK(!validate(m).ok);
  }
  { // Unknown gv.* import (prefix-escape attempt).
    Bytes m = goodModule();
    auto v = validate(m, [] {
      auto mf = manifest();
      mf.declared_capabilities = sdk::kAllCapabilities;
      return mf;
    }());
    GV_CHECK(v.ok);  // baseline: extra caps only warn
    Bytes evil = header();
    putSection(evil, 1, {1, 0x60, 0, 0});
    Bytes imports; putU32(imports, 1);
    putName(imports, "gv"); putName(imports, "economy_mint_gvcoin");
    imports.push_back(0); putU32(imports, 0);
    putSection(evil, 2, imports);
    putSection(evil, 3, {1, 0});
    putSection(evil, 5, {1, 1, 16, 64});
    Bytes exports; putU32(exports, 2);
    putName(exports, "memory"); exports.push_back(2); putU32(exports, 0);
    putName(exports, "gv_on_start"); exports.push_back(0); putU32(exports, 1);
    putSection(evil, 7, exports);
    putSection(evil, 10, {1, 2, 0, 0x0B});
    auto mf = manifest();
    mf.declared_capabilities = sdk::kAllCapabilities;
    GV_CHECK(!validate(evil, mf).ok);
  }
  { // Capability not declared for gv.message.
    auto mf = manifest();
    mf.declared_capabilities = 0;
    GV_CHECK(!validate(goodModule(), mf).ok);
  }
  { // Memory minimum over the 4 MiB default limit (128 pages = 8 MiB).
    Bytes m = header();
    putSection(m, 1, {1, 0x60, 0, 0});
    putSection(m, 3, {1, 0});
    putSection(m, 5, {1, 1, 128, 128});
    Bytes exports; putU32(exports, 1);
    putName(exports, "gv_on_start"); exports.push_back(0); putU32(exports, 0);
    putSection(m, 7, exports);
    putSection(m, 10, {1, 2, 0, 0x0B});
    auto mf = manifest();
    mf.declared_capabilities = 0;
    GV_CHECK(!validate(m, mf).ok);
  }
  { // Memory with no maximum: allowed, but warned (limiter must cap).
    Bytes m = header();
    putSection(m, 1, {1, 0x60, 0, 0});
    putSection(m, 3, {1, 0});
    putSection(m, 5, {1, 0, 16});  // flag 0: min only
    Bytes exports; putU32(exports, 2);
    putName(exports, "memory"); exports.push_back(2); putU32(exports, 0);
    putName(exports, "gv_on_start"); exports.push_back(0); putU32(exports, 0);
    putSection(m, 7, exports);
    putSection(m, 10, {1, 2, 0, 0x0B});
    auto mf = manifest();
    mf.declared_capabilities = 0;
    auto v = validate(m, mf);
    GV_CHECK(v.ok);
    GV_CHECK(!v.warnings.empty());
  }
  { // Shared-memory limits flag rejected.
    Bytes m = header();
    putSection(m, 5, {1, 3, 16, 64});
    GV_CHECK(!validate(m).ok);
  }
  { // Start section denied (entry must be gv_on_* exports).
    Bytes m = header();
    putSection(m, 1, {1, 0x60, 0, 0});
    putSection(m, 3, {1, 0});
    putSection(m, 5, {1, 1, 16, 64});
    Bytes exports; putU32(exports, 1);
    putName(exports, "gv_on_start"); exports.push_back(0); putU32(exports, 0);
    putSection(m, 7, exports);
    putSection(m, 8, {0});  // start func 0
    putSection(m, 10, {1, 2, 0, 0x0B});
    auto mf = manifest();
    mf.declared_capabilities = 0;
    GV_CHECK(!validate(m, mf).ok);
  }
  { // Function/code count mismatch.
    Bytes m = header();
    putSection(m, 1, {1, 0x60, 0, 0});
    putSection(m, 3, {2, 0, 0});
    putSection(m, 5, {1, 1, 16, 64});
    putSection(m, 10, {1, 2, 0, 0x0B});
    GV_CHECK(!validate(m).ok);
  }
  { // Exported function index out of range.
    Bytes m = header();
    putSection(m, 1, {1, 0x60, 0, 0});
    putSection(m, 3, {1, 0});
    putSection(m, 5, {1, 1, 16, 64});
    Bytes exports; putU32(exports, 1);
    putName(exports, "gv_on_start"); exports.push_back(0); putU32(exports, 9);
    putSection(m, 7, exports);
    putSection(m, 10, {1, 2, 0, 0x0B});
    GV_CHECK(!validate(m).ok);
  }
  { // Oversized module vs a tight caller limit; and zero fuel limit.
    sandbox::Limits lim;
    lim.max_module_bytes = 16;
    GV_CHECK(!validate(goodModule(), manifest(), lim).ok);
    sandbox::Limits no_fuel;
    no_fuel.fuel = 0;
    GV_CHECK(!validate(goodModule(), manifest(), no_fuel).ok);
    // Caller cannot widen past clampLimits ceilings either:
    sandbox::Limits huge;
    huge.memory_bytes = 1u << 30;
    GV_CHECK(sandbox::clampLimits(huge).memory_bytes == (16u << 20));
  }
  { // Null/empty input.
    GV_CHECK(!sandbox::validateModuleBytes(nullptr, 0, manifest()).ok);
    Bytes empty;
    GV_CHECK(!validate(empty).ok);
  }
}

// ---------------- WASM: runtime choice matrix ----------------
static void testRuntimeMatrix() {
  GV_CHECK(sandbox::kRuntimeCandidates.size() == 3);
  for (const auto& c : sandbox::kRuntimeCandidates) {
    GV_CHECK(c.name && c.licence && c.notes);
    GV_CHECK(sandbox::findCandidate(c.kind) == &c);
    // Every candidate must at least be able to bound memory somehow;
    // a candidate with neither fuel nor memory limits is disqualified.
    GV_CHECK(c.fuel_metering != sandbox::Support::No ||
           c.memory_limits != sandbox::Support::No);
  }
  GV_CHECK(sandbox::findCandidate(sandbox::RuntimeKind::None) == nullptr);
  // Default phone-client constraints -> WAMR (AOT + small + Android).
  GV_CHECK(sandbox::recommendRuntime({}) == sandbox::RuntimeKind::Wamr);
  // Tiny footprint, no AOT requirement -> wasm3 fits where WAMR may not.
  sandbox::RuntimeConstraints tiny;
  tiny.max_footprint_kb = 150;
  GV_CHECK(sandbox::recommendRuntime(tiny) == sandbox::RuntimeKind::Wasm3);
  // AOT required + tiny footprint: nothing fits; must say so, not relax.
  sandbox::RuntimeConstraints impossible = tiny;
  impossible.require_aot = true;
  GV_CHECK(sandbox::recommendRuntime(impossible) ==
         sandbox::RuntimeKind::None);
  // Server-side budget (huge footprint allowed) still prefers the
  // AOT-capable smallest runtime for the client profile; Wasmtime only
  // wins if constraints change -- footprint ordering keeps WAMR first.
  sandbox::RuntimeConstraints server;
  server.max_footprint_kb = 1u << 20;
  server.allow_jit = true;
  GV_CHECK(sandbox::recommendRuntime(server) == sandbox::RuntimeKind::Wamr);
}

int main() {
  testLayoutAndShaders();
  testCaps();
  testBatchPlanner();
  testGeometryValidation();
  testGles3BackendHonesty();
  testWasmGoodModule();
  testWasmRejectedModules();
  testRuntimeMatrix();
  return 0;
}
