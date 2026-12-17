// Security Phase 5-7 tests: engine bounds/resource limits/crash
// isolation, SDK capability validation, sandbox escape attempts.
// Every "attack" case asserts safe rejection, never a crash.
// Security tests must run even in Release builds: existing suites use
// assert(), which NDEBUG silently disables. Keep ours always-on.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "gv/bounds.hpp"
#include "gv/engine.hpp"
#include "gv/isolation.hpp"
#include "gv/physics.hpp"
#include "gv/quality.hpp"
#include "gv/renderer.hpp"
#include "gv/sandbox.hpp"
#include "gv/scene_loader.hpp"
#include "gv/sdk_validation.hpp"
#include "gv/systems.hpp"
#include "gv/visual_ir.hpp"

using namespace gv;
static const float kNaN = std::numeric_limits<float>::quiet_NaN();
static const float kInf = std::numeric_limits<float>::infinity();

static sandbox::ModuleDescriptor good() {
  sandbox::ModuleDescriptor m;
  m.format = "wasm";
  m.abi_version = sdk::kAbiVersion;
  m.sdk_version = 1;
  m.declared_capabilities = sdk::Capability::Message | sdk::Capability::Score;
  m.memory_bytes = 1 << 20;
  m.stack_bytes = 32 << 10;
  m.module_bytes = 100000;
  m.imports = {{"gv", "message"}, {"gv", "add_score"}};
  m.exports = {"memory", "gv_on_start"};
  return m;
}

static void testBounds() {
  std::size_t out = 0;
  assert(bounds::checkedAdd(std::size_t{3}, std::size_t{4}, out) && out == 7);
  assert(!bounds::checkedAdd(std::numeric_limits<std::size_t>::max(),
                             std::size_t{1}, out));
  assert(!bounds::checkedMul(std::numeric_limits<std::size_t>::max() / 2 + 1,
                             std::size_t{2}, out));
  assert(bounds::checkedSlice(100, 90, 10));
  assert(!bounds::checkedSlice(100, 90, 11));
  assert(!bounds::checkedSlice(100, std::numeric_limits<std::size_t>::max(), 2));
  assert(bounds::sanitizeDt(kNaN) == 0 && bounds::sanitizeDt(-1) == 0 &&
         bounds::sanitizeDt(kInf) == 0 &&
         bounds::sanitizeDt(1e30f) == bounds::kMaxFrameDt);
  bounds::Quota q(10);
  assert(q.acquire(10) && !q.acquire(1) && q.peak() == 10);
  assert(!q.release(11));  // over-release reported, not masked
  assert(q.release(10) && q.used() == 0);
}

static void testEngineBounds() {
  // ECS cap + invalid id.
  Registry reg(3);
  assert(reg.create() != kInvalidEntity);
  assert(reg.create() != kInvalidEntity);
  auto third = reg.create();
  assert(third != kInvalidEntity && reg.create() == kInvalidEntity);
  assert(!reg.alive(kInvalidEntity) && reg.destroy(third) &&
         !reg.alive(third) && reg.create() != kInvalidEntity);

  // Math: NaN/inf cannot poison normalization; huge length stays finite.
  assert((Vec3{kNaN, 0, 0}.normalized().x == 0));
  assert((Vec3{kInf, 0, 0}.normalized().length() == 0));
  assert((std::isfinite(Vec3{1e30f, 1e30f, 0}.length())));
  assert((Vec3{kNaN, 5e9f, -5e9f}.sanitized(100).x == 0));
  assert((Vec3{0, 5e9f, 0}.sanitized(100).y == 100));

  // Character controller: hostile dt/wish/velocity/position.
  std::vector<AABB> solids{boxAABB({0, -0.5f, 0}, {20, 1, 20})};
  Character c; c.pos = {0, 0, 0}; c.grounded = true;
  CharacterController::step(c, {1, 0, 0}, false, false, kNaN, solids);
  assert(c.pos.x == 0);  // NaN dt = no step
  CharacterController::step(c, {kNaN, 0, kInf}, false, false, 1.f / 60, solids);
  assert(c.pos.isFinite() && c.pos.x == 0 && c.pos.z == 0);
  float before = c.pos.x;
  CharacterController::step(c, {1, 0, 0}, true, false, 1e30f, solids);
  assert(c.pos.x - before <= CharacterController::SPRINT * bounds::kMaxFrameDt + 0.01f);
  Character fall; fall.pos = {0, 100, 0}; fall.vel.y = -1e9f;
  CharacterController::step(fall, {0, 0, 0}, false, false, 1.f / 60, solids);
  assert(fall.vel.y >= -bounds::kMaxFallSpeed && fall.pos.isFinite());
  Character nan_pos; nan_pos.pos = {kNaN, kInf, 0};
  CharacterController::step(nan_pos, {0, 0, 0}, false, false, 1.f / 60, solids);
  assert(nan_pos.pos.isFinite());

  // Engine tick: hostile dt/input bounded, state stays finite.
  Engine e;
  e.tick(kNaN, {kNaN, kInf, true});
  assert(e.player.pos.isFinite());
  e.tick(1e30f, {1000, 1000, false});
  assert(e.player.pos.length() <= 4.2f / 30.f + 0.01f);

  // Renderer: dimension/pixel caps, checked pixel, NaN box dropped.
  SoftwareRenderer tiny(0, -5);
  assert(tiny.width() >= 1 && tiny.height() >= 1);
  SoftwareRenderer huge(100000, 100000);
  assert(huge.width() <= bounds::kMaxRenderDim);
  assert(static_cast<std::size_t>(huge.width()) * huge.height() <=
         bounds::kMaxRenderPixels);
  assert(huge.pixel(-1, 0).a == 0 && huge.pixel(0, 999999).a == 0);
  SoftwareRenderer r(8, 8);
  r.beginFrame();
  r.drawBox({{kNaN, 0, 0}, {1, 1, 1}, {255, 0, 0, 255}});
  r.drawBox({{0, 0, 0}, {kInf, 1, 1}, {255, 0, 0, 255}});
  for (std::size_t i = 0; i < bounds::kMaxDrawQueue + 10; i++)
    r.drawBox({{0, 0, 0}, {1, 1, 1}, {0, 255, 0, 255}});
  auto st = r.endFrame();
  assert(st.dropped >= 12);
  assert(static_cast<std::size_t>(st.drawCalls) <= bounds::kMaxDrawQueue);

  // Scene loader: oversize, non-finite/huge/negative fields, item cap,
  // unterminated-object payload, overlong/control-char type.
  assert(!SceneLoader::load(std::string(bounds::kMaxSceneBytes + 1, 'x')).ok);
  auto sc = SceneLoader::load(
      R"({"format":"3d","spawn":{"x":nan,"y":1e999,"z":0},"voidY":-1e999,)"
      R"("platforms":[{"x":1e999,"y":0,"z":0,"sx":-5,"sy":1e999,"sz":2}],"objects":[]})");
  assert(sc.ok && sc.spawn.isFinite() && sc.platforms.size() == 1);
  assert(sc.platforms[0].pos.isFinite());
  assert(sc.platforms[0].size.x >= 0 &&
         sc.platforms[0].size.y <= bounds::kMaxObjectSize);
  assert(sc.voidY >= -1000.f);
  std::string many = R"({"format":"3d","platforms":[],"objects":[)";
  for (int i = 0; i < 40000; i++) many += (i ? ",{\"x\":0}" : "{\"x\":0}");
  many += "]}";
  auto capped = SceneLoader::load(many);
  assert(capped.ok && capped.objects.size() == bounds::kMaxSceneArrayItems);
  std::string braces = R"({"format":"3d","platforms":[)" + std::string(100000, '{');
  auto unterminated = SceneLoader::load(braces);  // must return, not hang
  assert(unterminated.ok && unterminated.platforms.empty());
  std::string long_type = "{\"format\":\"3d\",\"objects\":[{\"type\":\"" +
                          std::string(500, 'a') + "\x01" + "\"}]}";
  auto lt = SceneLoader::load(long_type);
  assert(lt.ok && lt.objects.size() == 1 && lt.objects[0].type.size() <= 64);

  // Systems: asset overflow/caps, profiler cap, camera/animation/audio NaN.
  AssetManager am(1000);
  assert(!am.acquire("x", "model", std::numeric_limits<std::size_t>::max()));
  assert(!am.acquire("x", "model", 1001));
  assert(!am.acquire(std::string(129, 'a'), "model", 1));
  assert(!am.acquire("", "model", 1));
  assert(am.acquire("m", "model", 600) && !am.acquire("big", "model", 600));
  am.release("m");
  assert(am.acquire("big", "model", 600) && am.used() == 600);
  AssetManager many_assets(1u << 26);
  for (std::size_t i = 0; i < bounds::kMaxAssets; i++)
    assert(many_assets.acquire("a" + std::to_string(i), "m", 1));
  assert(!many_assets.acquire("one-too-many", "m", 1));  // all referenced
  Profiler pr;
  for (int i = 0; i < 300; i++) { Profiler::Scope s(pr, "n" + std::to_string(i)); }
  assert(pr.samples("n0") == 1 && pr.samples("n299") == 0);
  OrbitCamera cam;
  cam.setZoomPercent(kNaN);
  assert(cam.distance == 5.f);
  cam.yaw = kNaN; cam.pitch = kInf; cam.distance = 1e30f;
  cam.target = {kNaN, 0, 0};
  assert(cam.position().isFinite() && cam.forward().isFinite());
  Animation an;
  an.update(kNaN, true, kNaN, false, false, kInf);
  assert(an.state() == AnimState::Idle && std::isfinite(an.time()));
  NullAudio au;
  au.setMasterVolume(kNaN);
  assert(au.vol == 1.f);
  au.setMasterVolume(5.f);
  assert(au.vol == 1.f);

  // Quality: pool cap 0/huge, batcher caps, NaN culling/LOD.
  ParticlePool zero(0);
  zero.spawn({0, 0, 0}, {1, 0, 0}, 1);  // previously mod-by-zero crash
  assert(zero.alive() == 1);
  ParticlePool big(std::numeric_limits<std::size_t>::max());
  assert(big.pool.size() == bounds::kMaxParticles);
  ParticlePool pp(4);
  pp.spawn({kNaN, 0, 0}, {kInf, 0, 0}, kNaN);
  assert(pp.alive() == 0 && pp.pool[0].pos.isFinite());
  Batcher b;
  for (std::uint32_t i = 0; i < bounds::kMaxBatchGroups; i++)
    assert(b.add(i, i));
  assert(!b.add(999999, 1));       // new group past cap
  assert(b.add(0, 12345));         // existing group still ok
  LodSelector lod;
  assert(lod.update(kNaN) == 0 && lod.update(-5) == 0);
  assert(!visible({0, 0, 0}, {0, 0, 1}, {kNaN, 0, 10}, 1, 100));
  assert(!visible({0, 0, 0}, {0, 0, 1}, {0, 0, 10}, kNaN, kNaN));
}

static void testSdkCapability() {
  assert(sdk::validCapabilityMask(sdk::kAllCapabilities));
  assert(!sdk::validCapabilityMask(sdk::kAllCapabilities | (1u << 16)));
  assert(sdk::kHostFunctionCount == 35);
  for (const auto& f : sdk::kHostFunctions) {
    assert(sdk::findHostFunction(f.name) == &f);
    assert(sdk::authorizeCall(sdk::kAllCapabilities, f.name));
    assert(!sdk::authorizeCall(0, f.name));  // no capability declared
  }
  // Exact names only: prefixes/extensions/lookalikes are not functions.
  for (const char* name : {"economy_mint_gvcoin", "economy_spend_gcoin2",
                           "npc_admin", "save_wipe", "room_kick_player",
                           "spawn_object_admin", "message_all", "Message",
                           " message", "message ", "", "gv.message"})
    assert(!sdk::authorizeCall(sdk::kAllCapabilities, name));
  assert(!sdk::authorizeCall(sdk::kAllCapabilities | (1u << 20), "message"));

  // Argument validation.
  assert(sdk::validText("hello\nworld"));
  assert(sdk::validText("হ্যালো"));  // valid UTF-8
  assert(!sdk::validText(""));
  assert(!sdk::validText(std::string(513, 'a')));
  assert(!sdk::validText("bad\x1b[31m"));       // escape injection
  assert(!sdk::validText(std::string("a\0b", 3)));
  assert(!sdk::validText("\xff\xfe"));          // invalid UTF-8
  assert(!sdk::validText("\xc0\x80"));          // overlong NUL
  assert(!sdk::validText("\xed\xa0\x80"));      // surrogate
  assert(sdk::validId("quest_1-2.3"));
  for (const char* id : {"../etc/passwd", "a/b", "a\\b", "..", ".hidden",
                         "a..b", "", "has space", "a:b", "https://x", "a?b=1"})
    assert(!sdk::validId(id));
  assert(!sdk::validId(std::string(65, 'a')));
  assert(!sdk::validEconomyAmount(0));
  assert(!sdk::validEconomyAmount(-100));  // negative spend = mint attempt
  assert(sdk::validEconomyAmount(100));
  assert(!sdk::validHealDamage(-1) && sdk::validHealDamage(10));
  assert(!sdk::validRandomBound(0) && !sdk::validRandomBound(-5));
  assert(!sdk::validScoreDelta(sdk::kMaxScoreDelta + 1));
  assert(sdk::saturatingAddScore(sdk::kMaxScore, sdk::kMaxScoreDelta) ==
         sdk::kMaxScore);
  assert(sdk::saturatingAddScore(-sdk::kMaxScore, -sdk::kMaxScoreDelta) ==
         -sdk::kMaxScore);
  assert(sdk::validVec3({1, 2, 3}));
  assert(!sdk::validVec3({kNaN, 0, 0}) && !sdk::validVec3({10001, 0, 0}));
  assert(!sdk::validObjectId(sdk::kInvalidObject));
}

static void testSandboxEscape() {
  assert(sandbox::validateModule(good()).ok);

  // Prefix-escape imports stay denied even with EVERY capability declared.
  for (const char* name : {"economy_mint_gvcoin", "economy_grant",
                           "npc_admin", "npc_say_all", "save_wipe_all",
                           "save_set_int2", "room_kick", "room_broadcast_admin",
                           "spawn_object2", "destroy_all_objects",
                           "quest_complete_all", "inventory_add_gold",
                           "ui_admin_panel", "teleport_home", "farm_steal",
                           "shop_free_items", "play_sound_loop_forever",
                           "set_object_position_all", "heal_all_players"}) {
    auto m = good();
    m.declared_capabilities = sdk::kAllCapabilities;
    m.imports.push_back({"gv", name});
    assert(!sandbox::validateModule(m).ok);
  }
  // Foreign/lookalike import modules.
  for (const std::string& mod : std::vector<std::string>{
       "wasi_snapshot_preview1", "env", "GV", "gv ", " gv", "", "gv.evil",
        std::string("gv\0x", 4), "filesystem", "network"}) {
    auto m = good();
    m.imports.push_back({mod, "message"});
    assert(!sandbox::validateModule(m).ok);
  }
  // Embedded NUL / control chars in import name; errors never echo controls.
  {
    auto m = good();
    m.imports.push_back({"gv", std::string("message\0evil", 12)});
    m.imports.push_back({"gv", "evil\nFAKE LOG LINE"});
    auto v = sandbox::validateModule(m);
    assert(!v.ok);
    for (const auto& e : v.errors)
      for (char ch : e) assert(ch >= 0x20 && ch < 0x7F);
  }
  // Duplicates, unknown exports, forged capabilities, missing event.
  { auto m = good(); m.imports.push_back({"gv", "message"});
    assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.exports.push_back("gv_on_start");
    assert(!sandbox::validateModule(m).ok); }
  for (const char* e : {"_start", "main", "gv_on_admin", "malloc", "system"}) {
    auto m = good(); m.exports.push_back(e);
    assert(!sandbox::validateModule(m).ok);
  }
  { auto m = good(); m.declared_capabilities |= (1u << 20);
    assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.exports = {"memory"};
    assert(!sandbox::validateModule(m).ok); }
  // Capability separation: UI needs Ui, not Message; economy needs Economy.
  { auto m = good(); m.imports.push_back({"gv", "ui_show_message"});
    assert(!sandbox::validateModule(m).ok);
    m.declared_capabilities |= sdk::bits(sdk::Capability::Ui);
    assert(sandbox::validateModule(m).ok); }
  { auto m = good(); m.imports.push_back({"gv", "economy_spend_gcoin"});
    assert(!sandbox::validateModule(m).ok); }
  // Zero/huge sizes and caller attempts to raise the ceilings.
  { auto m = good(); m.memory_bytes = 0; assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.stack_bytes = 0; assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.module_bytes = 0; assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.memory_bytes = 64u << 20;
    sandbox::Limits huge; huge.memory_bytes = 1u << 30;
    assert(!sandbox::validateModule(m, huge).ok); }  // hard ceiling wins
  { auto m = good(); m.format = "elf"; assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.abi_version = 99; assert(!sandbox::validateModule(m).ok); }
  // Unused declared capability: warning, still valid.
  { auto m = good();
    m.declared_capabilities |= sdk::bits(sdk::Capability::Economy);
    auto v = sandbox::validateModule(m);
    assert(v.ok && !v.warnings.empty()); }

  // Guest-memory bounds: offset+len wrap, unterminated, oversize, control.
  std::vector<std::uint8_t> mem(1024, 0);
  std::memcpy(mem.data() + 10, "hello", 6);
  std::string out;
  assert(sandbox::readGuestString(mem.data(), mem.size(), 10, 512, out) &&
         out == "hello");
  assert(!sandbox::guestSlice(1024, 0xFFFFFFFFu, 2));
  assert(!sandbox::readGuestString(mem.data(), mem.size(), 1024, 512, out));
  assert(!sandbox::readGuestString(mem.data(), mem.size(), 0xFFFFFFFFu, 512, out));
  std::vector<std::uint8_t> unterminated(64, 'a');
  assert(!sandbox::readGuestString(unterminated.data(), unterminated.size(),
                                   0, 512, out));
  assert(!sandbox::readGuestString(mem.data(), mem.size(), 10, 3, out));
  mem[20] = 0x1B; mem[21] = 'x'; mem[22] = 0;
  assert(!sandbox::readGuestString(mem.data(), mem.size(), 20, 512, out));
  assert(!sandbox::writeGuestBytes(mem.data(), mem.size(), 1020, "hello!", 6));
  assert(sandbox::writeGuestBytes(mem.data(), mem.size(), 100, "ok", 3));
  assert(sandbox::readGuestString(mem.data(), mem.size(), 100, 512, out) &&
         out == "ok");
  assert(!sandbox::writeGuestBytes(nullptr, 0, 0, "x", 1));

  // Depth, host-call budget, fuel, memory double-release.
  sandbox::DepthTracker depth(2);
  {
    sandbox::CallDepthGuard g1(depth);
    assert(g1.ok());
    sandbox::CallDepthGuard g2(depth);
    assert(g2.ok());
    sandbox::CallDepthGuard g3(depth);
    assert(!g3.ok());  // recursion past cap refused
  }
  assert(depth.depth() == 0);
  sandbox::HostCallBudget budget(2, 10);
  assert(budget.charge(6) && budget.charge(4));
  assert(!budget.charge(0));  // call cap
  sandbox::HostCallBudget budget2(10, 5);
  assert(!budget2.charge(6) && budget2.callsUsed() == 0);  // rolled back
  sandbox::Fuel fuel(sandbox::kFuelPerHostCall);
  assert(fuel.consumeHostCall() && !fuel.consumeHostCall());
  sandbox::MemoryBudget mb(100);
  assert(mb.allocate(60) && mb.peak() == 60);
  assert(!mb.tryRelease(61));  // double-free/over-release reported
  assert(mb.tryRelease(60) && mb.used() == 0);

  // Crash isolation + quarantine: exceptions contained, repeat faults
  // disable the module, host reset re-enables, success clears streak.
  assert(!isolation::safeCall([] { throw std::runtime_error("boom"); }));
  sandbox::ModuleQuarantine q(3);
  sandbox::Fuel plenty(1000000);
  int calls = 0;
  auto boom = [&] { calls++; throw std::runtime_error("script fault"); };
  assert(sandbox::invokeModule(q, plenty, boom) ==
         isolation::CallStatus::Fault);
  assert(sandbox::invokeModule(q, plenty, boom) ==
         isolation::CallStatus::Fault);
  assert(sandbox::invokeModule(q, plenty, [&] { calls++; }) ==
         isolation::CallStatus::Ok);  // streak cleared
  assert(!q.tripped());
  sandbox::invokeModule(q, plenty, boom);
  sandbox::invokeModule(q, plenty, boom);
  sandbox::invokeModule(q, plenty, boom);
  assert(q.tripped());
  int before_calls = calls;
  assert(sandbox::invokeModule(q, plenty, [&] { calls++; }) ==
         isolation::CallStatus::Quarantined);
  assert(calls == before_calls);  // quarantined module not invoked
  q.reset();
  assert(sandbox::invokeModule(q, plenty, [&] { calls++; }) ==
         isolation::CallStatus::Ok);
  sandbox::Fuel empty(0);
  assert(sandbox::invokeModule(q, empty, [&] { calls++; }) ==
         isolation::CallStatus::Fault);  // fuel exhaustion = safe fault
}

static void testVisualEscape() {
  auto graphWith = [](visual::Node action) {
    visual::Graph g;
    g.nodes = {{"e", visual::NodeType::OnStart}, action};
    g.edges = {{"e", action.id}};
    return g;
  };
  assert(visual::compile(graphWith({"a", visual::NodeType::AddScore, 10})).ok);
  // Negative heal is damage in disguise; unbounded teleport; control text;
  // path-like sound id; duplicate event; branch misuse; edge flood.
  assert(!visual::compile(graphWith({"a", visual::NodeType::Heal, -100})).ok);
  visual::Node tp{"a", visual::NodeType::Teleport, 0, "", kInf, 0, 0};
  assert(!visual::compile(graphWith(tp)).ok);
  visual::Node msg{"a", visual::NodeType::Message, 0, "hi\x1b[31m"};
  assert(!visual::compile(graphWith(msg)).ok);
  visual::Node snd{"a", visual::NodeType::PlaySound, 0, "../../etc/passwd"};
  assert(!visual::compile(graphWith(snd)).ok);
  {
    visual::Graph g;
    g.nodes = {{"e1", visual::NodeType::OnStart},
               {"e2", visual::NodeType::OnStart}};
    assert(!visual::compile(g).ok);
  }
  {
    visual::Graph g;
    g.nodes = {{"e", visual::NodeType::OnStart},
               {"b", visual::NodeType::BranchScoreAtLeast, 1},
               {"w", visual::NodeType::Win}};
    g.edges = {{"e", "b"}, {"b", "w", "next"}};
    assert(!visual::compile(g).ok);
  }
  {
    visual::Graph g = graphWith({"a", visual::NodeType::Win});
    for (int i = 0; i < 601; i++) g.edges.push_back({"e", "a"});
    assert(!visual::compile(g).ok);
  }

  // Hand-crafted tampered programs: bad jumps, unknown ops, self-loop,
  // throwing host hooks -- all safe failures, host never sees unknown op.
  visual::Host host{[] { return 0; }, [](const visual::Instr&) {}};
  auto programWith = [](visual::Instr i) {
    visual::Program p;
    p.events["gv_on_start"] = {i};
    return p;
  };
  visual::Instr jmp{"jmp"}; jmp.jump = -1;
  assert(!visual::run(programWith(jmp), "gv_on_start", host));
  jmp.jump = 999;
  assert(!visual::run(programWith(jmp), "gv_on_start", host));
  jmp.jump = 0;  // self-loop burns fuel, then safe-fails
  assert(!visual::run(programWith(jmp), "gv_on_start", host, 100));
  bool host_saw = false;
  visual::Host spy{[] { return 0; },
                   [&](const visual::Instr&) { host_saw = true; }};
  assert(!visual::run(programWith(visual::Instr{"economy_mint_gvcoin"}),
                      "gv_on_start", spy));
  assert(!host_saw);
  visual::Host throwing{[] { return 0; },
                        [](const visual::Instr&) {
                          throw std::runtime_error("host fault");
                        }};
  assert(!visual::run(programWith(visual::Instr{"win"}), "gv_on_start",
                      throwing));
  visual::Instr branch{"branch_score_ge", 1};
  branch.jump = 1;
  visual::Host throwing_score{
      []() -> int { throw std::runtime_error("score fault"); },
      [](const visual::Instr&) {}};
  assert(!visual::run(programWith(branch), "gv_on_start", throwing_score));
}

int main() {
  testBounds();
  testEngineBounds();
  testSdkCapability();
  testSandboxEscape();
  testVisualEscape();
  return 0;
}
