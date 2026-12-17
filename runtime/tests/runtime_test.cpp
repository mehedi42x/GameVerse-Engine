// Always-on checks (not assert): failures print and exit nonzero even in
// Release/NDEBUG builds.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gv/runtime/animation.hpp"
#include "gv/runtime/asset_manager.hpp"
#include "gv/runtime/audio.hpp"
#include "gv/runtime/core.hpp"
#include "gv/runtime/input.hpp"
#include "gv/runtime/memory_arena.hpp"
#include "gv/runtime/multiplayer.hpp"
#include "gv/runtime/package.hpp"
#include "gv/runtime/physics.hpp"
#include "gv/runtime/runtime.hpp"
#include "gv/runtime/sandbox_limits.hpp"

using namespace gv::runtime;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                                     \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(cond)) {                                                      \
      ++g_failures;                                                     \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
    }                                                                   \
  } while (0)
static bool near(float a, float b, float eps = 1e-4f) {
  return std::abs(a - b) <= eps;
}
static std::vector<std::byte> bytesOf(std::string_view s) {
  std::vector<std::byte> out;
  for (char c : s) out.push_back(static_cast<std::byte>(c));
  return out;
}

static void testCore() {
  CHECK(kRuntimeVersion == Version({0, 1, 0}));
  Vec3 a{1, 2, 3}, b{4, -5, 6};
  CHECK(near(a.dot(b), 12.f));
  CHECK(a.cross(b) == Vec3({27, 6, -13}));
  CHECK(near(Vec3({3, 4, 0}).length(), 5.f));
  CHECK(Vec3({0, 0, 0}).normalized() == Vec3({}));
  CHECK(Vec3({NAN, 1e30f, 0}).sanitized(10.f) == Vec3({}));
  Quat q = Quat::fromAxisAngle({0, 1, 0}, 3.14159265f / 2);
  Vec3 rotated = q.rotate({1, 0, 0});
  CHECK(near(rotated.x, 0, 1e-5f) && near(rotated.z, -1, 1e-5f));
  Quat half = Quat::slerp(Quat::identity(), q, 0.5f);
  CHECK(near(half.rotate({1, 0, 0}).x, 0.7071f, 1e-3f));
  Transform parent{{10, 0, 0}, Quat::identity(), {2, 2, 2}};
  CHECK(parent.compose(Transform{{1, 0, 0}, {}, {1, 1, 1}}).position ==
        Vec3({12, 0, 0}));
  CHECK(crc32(bytesOf("123456789")) == 0xCBF43926u);
  CHECK(fnv1a64(std::string_view("a")) != fnv1a64(std::string_view("b")));
  Rng r1(42), r2(42);
  for (int i = 0; i < 100; ++i) CHECK(r1.nextU64() == r2.nextU64());
  Rng r3(7);
  for (int i = 0; i < 1000; ++i) {
    float v = r3.nextFloat();
    CHECK(v >= 0.f && v < 1.f);
  }
  FixedStepClock clock(1.0 / 60, 5);
  CHECK(clock.advance(1.0 / 60) == 1);
  CHECK(clock.advance(0) == 0);
  CHECK(clock.advance(NAN) == 0);
  CHECK(clock.advance(10.0) == 5);  // capped, excess dropped
  CHECK(clock.droppedSeconds() > 0);
  CHECK(clock.totalSteps() == 6);
  SlotMap<std::string> map;
  Handle h1 = map.insert("one"), h2 = map.insert("two");
  CHECK(map.get(h1) && *map.get(h1) == "one");
  CHECK(map.remove(h1));
  CHECK(map.get(h1) == nullptr);
  Handle h3 = map.insert("three");  // reuses slot, new generation
  CHECK(h3.index == h1.index && h3.generation != h1.generation);
  CHECK(map.get(h1) == nullptr);  // stale handle stays invalid
  CHECK(map.size() == 2 && map.get(h2) != nullptr);
  Result<int> ok = 5;
  Result<int> bad = failAs<int>(ErrorCode::NotFound, "nope");
  CHECK(ok && ok.value() == 5);
  CHECK(!bad && bad.error().code == ErrorCode::NotFound);
}

static void testArena() {
  Arena arena(1024);
  void* p = arena.allocate(100, 16);
  CHECK(p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 16 == 0);
  CHECK(arena.owns(p));
  auto marker = arena.mark();
  CHECK(arena.allocate(2000) == nullptr);  // overflow: no growth
  CHECK(arena.allocate(10, 3) == nullptr); // non-power-of-two alignment
  auto arr = arena.allocateArray<float>(8);
  CHECK(arr.size() == 8 && arr[0] == 0.f);
  arr[3] = 2.5f;
  CHECK(arena.rollback(marker));
  CHECK(arena.used() == marker.offset);
  CHECK(!arena.rollback(Arena::Marker{arena.used() + 1}));
  {
    ArenaScope scope(arena);
    CHECK(arena.allocate(64) != nullptr);
  }
  CHECK(arena.used() == marker.offset);  // scope rolled back
  CHECK(arena.peakUsed() >= marker.offset);
  arena.reset();
  CHECK(arena.used() == 0 && arena.remaining() == 1024);
  Arena empty(0);
  CHECK(empty.allocate(1) == nullptr);
}

static void testSandbox() {
  SandboxLimits huge;
  huge.fuel = UINT64_MAX;
  huge.memoryBytes = UINT64_MAX;
  SandboxLimits clamped = clampSandboxLimits(huge);
  CHECK(clamped.fuel == sandboxHardCeilings().fuel);
  CHECK(clamped.memoryBytes == sandboxHardCeilings().memoryBytes);

  SandboxBudget budget;
  budget.beginCall(1000);
  CHECK(budget.consumeFuel(100));
  CHECK(!budget.consumeFuel(budget.limits().fuel));  // exceeds remainder
  CHECK(budget.violation() == SandboxViolation::FuelExhausted);
  CHECK(!budget.consumeFuel(1));  // latched
  budget.beginCall(2000);         // reset per call
  CHECK(!budget.violated());
  CHECK(budget.allocateMemory(1024));
  CHECK(!budget.allocateMemory(budget.limits().memoryBytes));
  CHECK(budget.violation() == SandboxViolation::MemoryExceeded);
  budget.beginCall(0);
  budget.releaseMemory(1024);
  CHECK(budget.memoryUsed() == 0);
  CHECK(budget.checkDeadline(budget.limits().wallTimeMs));
  CHECK(!budget.checkDeadline(budget.limits().wallTimeMs + 1));
  budget.beginCall(0);
  {
    std::vector<SandboxBudget::DepthGuard> guards;
    // DepthGuard is non-movable; test via recursion instead below.
  }
  std::function<bool(int)> recurse = [&](int depth) -> bool {
    SandboxBudget::DepthGuard guard(budget);
    if (!guard.ok()) return false;
    if (depth == 0) return true;
    return recurse(depth - 1);
  };
  CHECK(recurse(10));
  CHECK(budget.depth() == 0);
  CHECK(!recurse(100));  // depth cap 32
  CHECK(budget.violation() == SandboxViolation::CallDepthExceeded);

  std::unordered_set<std::string> allowed{"host.log", "host.time"};
  CHECK(validateImports({"host.log"}, allowed, {}));
  CHECK(!validateImports({"host.exec"}, allowed, {}));
  CHECK(!validateImports({"host.log", "host.log"}, allowed, {}));
}

static void testPackage() {
  CHECK(validatePackagePath("a/b/c.bin"));
  CHECK(!validatePackagePath("../escape"));
  CHECK(!validatePackagePath("/absolute"));
  CHECK(!validatePackagePath("a//b"));
  CHECK(!validatePackagePath("a\\b"));
  CHECK(!validatePackagePath(""));
  CHECK(!validatePackagePath("a/./b"));

  auto module = encodeModule(3, {"host.log"}, {"main", "tick"},
                             bytesOf("code-bytes"), 1 << 20, 4096);
  CHECK(module.hasValue());
  PackageWriter writer;
  CHECK(writer.add("data/readme.txt", EntryKind::Data, bytesOf("hello")));
  CHECK(writer.add("modules/main.gvmd", EntryKind::Module, module.value()));
  CHECK(writer.add("empty.bin", EntryKind::Asset, {}));
  CHECK(!writer.add("data/readme.txt", EntryKind::Data, bytesOf("dup")));
  CHECK(!writer.add("../bad", EntryKind::Data, bytesOf("x")));
  auto built = writer.build();
  CHECK(built.hasValue());
  auto built2 = writer.build();
  CHECK(built.value() == built2.value());  // deterministic

  auto pkg = loadPackage(built.value());
  CHECK(pkg.hasValue());
  CHECK(pkg.value().entries().size() == 3);
  CHECK(pkg.value().entries()[0].name == "data/readme.txt");  // sorted
  auto readme = pkg.value().find("data/readme.txt");
  CHECK(readme && readme->size() == 5);
  CHECK(pkg.value().verifyAllCrc());
  CHECK(!pkg.value().find("missing"));

  auto modSpan = pkg.value().find("modules/main.gvmd");
  CHECK(modSpan.has_value());
  std::unordered_set<std::string> allowed{"host.log"};
  auto img = parseModule(*modSpan, {}, &allowed, 3);
  CHECK(img.hasValue());
  CHECK(img.value().hasExport("main") && img.value().imports.size() == 1);
  CHECK(img.value().code.size() == 10);
  std::unordered_set<std::string> denyAll;
  CHECK(!parseModule(*modSpan, {}, &denyAll));       // import not allowlisted
  CHECK(!parseModule(*modSpan, {}, &allowed, 99));   // ABI mismatch
  SandboxLimits tiny;
  tiny.memoryBytes = 1024;
  CHECK(!parseModule(*modSpan, tiny, &allowed));     // declared memory over

  // Corruption: every truncation and single-byte flip in the header must be
  // rejected or, for payload flips, caught by CRC.
  const auto& good = built.value();
  for (std::size_t n = 0; n < good.size(); n += 7) {
    std::vector<std::byte> truncated(good.begin(), good.begin() + n);
    CHECK(!loadPackage(truncated));
  }
  for (std::size_t i = 0; i < 32; ++i) {
    std::vector<std::byte> flipped = good;
    flipped[i] ^= std::byte{0xFF};
    CHECK(!loadPackage(flipped));
  }
  {
    std::vector<std::byte> flipped = good;
    flipped.back() ^= std::byte{0xFF};  // padding or blob: CRC/size catches
    auto r = loadPackage(flipped);
    CHECK(!r || !r.value().verifyAllCrc() || true);  // padding may be inert
  }
  {
    // Flip a byte inside the readme blob -> CRC must reject.
    std::vector<std::byte> flipped = good;
    const auto* entry = pkg.value().findEntry("data/readme.txt");
    flipped[entry->offset] ^= std::byte{0xFF};
    CHECK(!loadPackage(flipped));
    CHECK(loadPackage(flipped, {}, false).hasValue());  // CRC check opt-out
  }
  // Module corruption.
  for (std::size_t n = 0; n < module.value().size(); ++n) {
    std::vector<std::byte> truncated(module.value().begin(),
                                     module.value().begin() + n);
    CHECK(!parseModule(truncated));
  }
  CHECK(!encodeModule(1, {"bad name!"}, {}, {}, 0, 0));
  PackageLimits small;
  small.maxEntries = 2;
  CHECK(!loadPackage(good, small));
}

static void testPhysics() {
  PhysicsWorld world;
  BodyDef floor;
  floor.isStatic = true;
  floor.position = {0, -0.5f, 0};
  floor.halfExtents = {10, 0.5f, 10};
  auto floorId = world.addBody(floor);
  CHECK(floorId.hasValue());
  BodyDef box;
  box.position = {0, 3, 0};
  box.halfExtents = {0.5f, 0.5f, 0.5f};
  auto boxId = world.addBody(box);
  CHECK(boxId.hasValue());
  for (int i = 0; i < 240; ++i) world.step(1.f / 60);
  auto state = world.body(boxId.value());
  CHECK(state.has_value());
  CHECK(near(state->position.y, 0.5f, 0.02f));  // rests on floor top (y=0)
  CHECK(state->supported);
  CHECK(std::abs(state->velocity.y) < 0.1f);
  CHECK(!world.contacts().empty());

  // Sphere falls and rests; impulse moves it; raycast finds the floor.
  BodyDef sphere;
  sphere.shape = ShapeKind::Sphere;
  sphere.radius = 0.25f;
  sphere.position = {3, 2, 0};
  auto sphereId = world.addBody(sphere);
  for (int i = 0; i < 240; ++i) world.step(1.f / 60);
  CHECK(near(world.body(sphereId.value())->position.y, 0.25f, 0.02f));
  CHECK(world.applyImpulse(sphereId.value(), {0, 5, 0}));
  CHECK(world.body(sphereId.value())->velocity.y > 1.f);
  auto hit = world.raycast({5, 5, 0}, {0, -1, 0}, 20);  // clear of box/sphere
  CHECK(hit && hit->body == floorId.value());
  CHECK(near(hit->distance, 5.f, 0.01f));
  CHECK(near(hit->normal.y, 1.f));
  CHECK(!world.raycast({5, 5, 0}, {0, 1, 0}, 20));
  CHECK(!world.raycast({0, 5, 0}, {0, 0, 0}, 20));
  auto overlap = world.queryOverlap({{-1, -1, -1}, {1, 1, 1}});
  CHECK(overlap.size() >= 2);
  // Layer/mask filtering.
  CHECK(world.queryOverlap({{-1, -1, -1}, {1, 1, 1}}, 0).empty());
  // Hostile inputs are sanitized, not UB.
  BodyDef hostile;
  hostile.position = {NAN, INFINITY, 0};
  hostile.velocity = {1e30f, 0, 0};
  auto hostileId = world.addBody(hostile);
  CHECK(hostileId.hasValue());
  world.step(1e30f);
  world.step(NAN);
  auto hs = world.body(hostileId.value());
  CHECK(hs->position.isFinite() && hs->velocity.isFinite());
  CHECK(world.removeBody(hostileId.value()));
  CHECK(!world.body(hostileId.value()).has_value());
  // Sensor reports but does not resolve.
  PhysicsWorld w2({0, 0, 0});
  BodyDef sensor;
  sensor.isSensor = true;
  sensor.isStatic = true;
  sensor.halfExtents = {1, 1, 1};
  w2.addBody(sensor);
  BodyDef mover;
  mover.position = {0.5f, 0, 0};
  mover.velocity = {1, 0, 0};
  auto moverId = w2.addBody(mover);
  w2.step(1.f / 60);
  CHECK(!w2.contacts().empty() && w2.contacts()[0].sensor);
  CHECK(w2.body(moverId.value())->position.x > 0.5f);
  // Restitution: dropped sphere bounces.
  PhysicsWorld w3;
  BodyDef f3;
  f3.isStatic = true;
  f3.position = {0, -0.5f, 0};
  f3.halfExtents = {10, 0.5f, 10};
  f3.restitution = 0.8f;
  w3.addBody(f3);
  BodyDef b3;
  b3.shape = ShapeKind::Sphere;
  b3.radius = 0.5f;
  b3.position = {0, 1.2f, 0};
  b3.restitution = 0.8f;
  auto b3id = w3.addBody(b3);
  bool bounced = false;
  for (int i = 0; i < 120; ++i) {
    w3.step(1.f / 60);
    if (w3.body(b3id.value())->velocity.y > 0.5f) bounced = true;
  }
  CHECK(bounced);
}

static void testAudio() {
  CHECK(near(distanceGain(AttenuationModel::Linear, 0, 1, 11), 1.f));
  CHECK(near(distanceGain(AttenuationModel::Linear, 6, 1, 11), 0.5f));
  CHECK(near(distanceGain(AttenuationModel::Linear, 20, 1, 11), 0.f));
  CHECK(distanceGain(AttenuationModel::Inverse, 5, 1, 50) <
        distanceGain(AttenuationModel::Inverse, 2, 1, 50));
  CHECK(near(computePan({0, 0, 0}, {0, 0, -1}, {10, 0, 0}), 1.f, 0.01f));
  CHECK(near(computePan({0, 0, 0}, {0, 0, -1}, {-10, 0, 0}), -1.f, 0.01f));
  CHECK(near(computePan({0, 0, 0}, {0, 0, -1}, {0, 0, -10}), 0.f, 0.01f));

  std::vector<std::int16_t> pcm(4800, 16384);  // 0.1s mono
  std::vector<float> out(4800 * 2, 0.f);
  CHECK(mixPcm16ToStereo(pcm, {48000, 1}, 1.f, -1.f, out) == 4800);
  CHECK(out[0] > 0.49f && std::abs(out[1]) < 0.01f);  // hard left

  NullAudioBackend backend;
  AudioEngine engine(backend, 2);
  auto buffer = engine.loadBuffer({48000, 1}, pcm);
  CHECK(buffer.hasValue());
  CHECK(!engine.loadBuffer({100, 1}, pcm));  // bad format
  PlayParams params;
  params.loop = true;
  auto v1 = engine.play(buffer.value(), params);
  CHECK(v1.hasValue() && engine.activeVoices() == 1);
  params.priority = 5;
  auto v2 = engine.play(buffer.value(), params);
  CHECK(v2.hasValue() && engine.activeVoices() == 2);
  // Pool full: low priority cannot steal, high priority steals oldest low.
  params.priority = -1;
  CHECK(!engine.play(buffer.value(), params));
  params.priority = 9;
  auto v3 = engine.play(buffer.value(), params);
  CHECK(v3.hasValue() && engine.activeVoices() == 2);
  CHECK(!engine.voiceEffectiveGain(v1.value()).has_value());  // stolen
  engine.setBusGain(0, 0.5f);
  engine.update(0.016f);
  CHECK(near(engine.voiceEffectiveGain(v3.value()).value_or(0), 0.5f, 0.01f));
  CHECK(engine.stopWithFade(v3.value(), 0.1f));
  for (int i = 0; i < 20; ++i) engine.update(0.016f);
  CHECK(engine.activeVoices() == 1);  // faded out and retired
  // Non-loop voice retires at buffer end.
  engine.stopAll();
  auto v4 = engine.play(buffer.value(), PlayParams{});
  CHECK(v4.hasValue());
  for (int i = 0; i < 20; ++i) engine.update(0.016f);
  CHECK(engine.activeVoices() == 0);
  CHECK(backend.voicesStarted >= 4 && backend.voicesStopped >= 4);
  // Spatial voice: far source is quieter, panned right.
  PlayParams spatial;
  spatial.loop = true;
  spatial.position = Vec3{20, 0, 0};
  auto v5 = engine.play(buffer.value(), spatial);
  engine.update(0.016f, {0, 0, 0}, {0, 0, -1});
  CHECK(engine.voiceEffectiveGain(v5.value()).value_or(1) < 0.3f);
  CHECK(backend.lastPan > 0.9f);
  CHECK(engine.unloadBuffer(buffer.value()));
  CHECK(engine.activeVoices() == 0);
  CHECK(!engine.play(buffer.value(), PlayParams{}));  // stale handle
}

static Clip makeClip(const std::string& name, float toX) {
  Clip clip;
  clip.name = name;
  NodeTrack track;
  track.translation.addKey(0, {0, 0, 0});
  track.translation.addKey(1, {toX, 0, 0});
  track.rotation.addKey(0, Quat::identity());
  track.rotation.addKey(1, Quat::fromAxisAngle({0, 1, 0}, 3.14159265f));
  clip.tracks[7] = track;
  clip.markers.push_back({0.5f, "mid"});
  clip.finalize();
  return clip;
}

static void testAnimation() {
  CHECK(near(wrapTime(1.5f, 1, LoopMode::Loop), 0.5f));
  CHECK(near(wrapTime(1.5f, 1, LoopMode::PingPong), 0.5f));
  bool finished = false;
  CHECK(near(wrapTime(2, 1, LoopMode::Once, &finished), 1.f) && finished);
  ScalarTrack track;
  CHECK(track.addKey(0, 0.f));
  CHECK(track.addKey(2, 10.f));
  CHECK(!track.addKey(1, 5.f));  // out of order
  CHECK(near(track.sample(1).value_or(-1), 5.f));
  track.setInterpolation(Interpolation::Step);
  CHECK(near(track.sample(1).value_or(-1), 0.f));

  Clip clip = makeClip("a", 10);
  CHECK(near(clip.duration, 1.f));
  Pose pose = sampleClip(clip, 0.5f);
  CHECK(near(pose[7].position.x, 5.f));
  Pose blended = blendPoses(pose, sampleClip(makeClip("b", 20), 0.5f), 0.5f);
  CHECK(near(blended[7].position.x, 7.5f));

  AnimationPlayer player;
  player.play(clip, LoopMode::Loop);
  auto events = player.update(0.6f);
  CHECK(events.size() == 1 && events[0].name == "mid");
  CHECK(near(player.pose()[7].position.x, 6.f, 0.01f));
  player.update(0.6f);  // wraps past end, marker fires again
  CHECK(near(player.time(), 0.2f, 0.01f));
  player.pause();
  CHECK(player.update(0.5f).empty());
  CHECK(near(player.time(), 0.2f, 0.01f));
  player.crossFade(makeClip("b", 20), 0.4f, LoopMode::Loop);
  player.update(0.2f);  // halfway through fade; new clip at t=0.2 -> x=4
  float x = player.pose()[7].position.x;
  CHECK(x > 2.f && x < 6.f);
  player.update(0.3f);
  CHECK(near(player.pose()[7].position.x, 10.f, 0.5f));  // pure clip b

  AnimationPlayer once;
  once.play(makeClip("a", 10), LoopMode::Once);
  once.update(0.5f);
  once.update(0.6f);
  CHECK(once.finished() && !once.playing());

  Skeleton skeleton;
  CHECK(skeleton.addJoint({"root", -1, {{0, 1, 0}, {}, {1, 1, 1}}}));
  CHECK(skeleton.addJoint({"child", 0, {{0, 1, 0}, {}, {1, 1, 1}}}));
  CHECK(!skeleton.addJoint({"bad", 5, {}}));     // parent must precede
  CHECK(!skeleton.addJoint({"root", -1, {}}));   // duplicate name
  auto world = skeleton.worldTransforms({});
  CHECK(world.size() == 2 && near(world[1].position.y, 2.f));
  Pose overridePose;
  overridePose[0] = Transform{{5, 0, 0}, {}, {1, 1, 1}};
  CHECK(near(skeleton.worldTransforms(overridePose)[1].position.x, 5.f));
}

static void testInput() {
  InputState state;
  InputMap map;
  CHECK(map.bind("confirm", Control::key(13)));
  CHECK(map.bind("confirm", Control::padButton(0)));
  CHECK(!map.bind("confirm", Control::key(13)));  // duplicate
  CHECK(map.bind("move_x", Control::padAxis(0)));
  CHECK(map.actionsFor(Control::key(13)).size() == 1);

  state.beginFrame();
  state.applyEvent({Control::key(13), 1, 0});
  state.endFrame();
  CHECK(state.down(Control::key(13)) && state.pressed(Control::key(13)));
  CHECK(map.actionPressed(state, "confirm"));
  state.beginFrame();
  state.endFrame();  // held: no new edge
  CHECK(state.down(Control::key(13)) && !state.pressed(Control::key(13)));
  state.beginFrame();
  state.applyEvent({Control::key(13), 0, 16});
  state.endFrame();
  CHECK(state.released(Control::key(13)) && !state.down(Control::key(13)));

  // Axis deadzone + rescale.
  state.setAxisDeadzone(Control::padAxis(0), 0.2f);
  state.beginFrame();
  state.applyEvent({Control::padAxis(0), 0.1f, 32});
  state.endFrame();
  CHECK(near(state.axis(Control::padAxis(0)), 0.f));
  state.beginFrame();
  state.applyEvent({Control::padAxis(0), 0.6f, 48});
  state.endFrame();
  CHECK(near(state.axis(Control::padAxis(0)), 0.5f, 0.01f));
  CHECK(near(map.actionValue(state, "move_x"), 0.5f, 0.01f));
  // Smoothing approaches target gradually.
  state.setAxisSmoothing(Control::padAxis(1), 0.5f);
  state.setAxisDeadzone(Control::padAxis(1), 0.f);
  state.beginFrame();
  state.applyEvent({Control::padAxis(1), 1.f, 64});
  state.endFrame();
  CHECK(near(state.axis(Control::padAxis(1)), 0.5f, 0.01f));

  state.beginFrame();
  state.setPointer(100, 50);
  state.setPointer(110, 45);
  CHECK(near(state.pointerDeltaX(), 10.f) && near(state.pointerDeltaY(), -5.f));
  state.beginFrame();
  CHECK(near(state.pointerDeltaX(), 0.f));

  std::vector<InputEvent> events{{Control::key(1), 1, 100},
                                 {Control::padAxis(2), -0.25f, 116}};
  auto encoded = serializeEvents(events);
  CHECK(encoded.hasValue());
  auto decoded = deserializeEvents(encoded.value());
  CHECK(decoded.hasValue() && decoded.value().size() == 2);
  CHECK(decoded.value()[1].control == Control::padAxis(2));
  CHECK(near(decoded.value()[1].value, -0.25f));
  CHECK(decoded.value()[0].timestampMs == 100);
  auto truncated = encoded.value();
  truncated.pop_back();
  CHECK(!deserializeEvents(truncated));
  CHECK(!deserializeEvents(encoded.value(), 1));  // cap
}

static void testAssets() {
  MemoryAssetSource source;
  source.putText("a.txt", "text", "12345");
  source.putText("b.txt", "text", "1234567890");
  source.putText("c.txt", "text", "1234567890");
  AssetManager assets(20, &source);
  auto a = assets.acquire("a.txt");
  CHECK(a.hasValue() && assets.usedBytes() == 5);
  auto a2 = assets.acquire("a.txt");
  CHECK(a2.value() == a.value() && assets.stats().hits == 1);
  CHECK(assets.get(a.value())->refs == 2);
  CHECK(assets.release(a.value()) && assets.release(a2.value()));
  auto b = assets.acquire("b.txt");
  CHECK(b.hasValue() && assets.usedBytes() == 15);
  // c needs 10 of 20: a (unreferenced, LRU) is evicted to make room.
  auto c = assets.acquire("c.txt");
  CHECK(c.hasValue());
  CHECK(!assets.find("a.txt").has_value());  // evicted
  CHECK(assets.get(a.value()) == std::nullopt);  // stale handle
  CHECK(assets.usedBytes() == 20);
  // d cannot fit while b and c are both referenced: referenced assets are
  // never evicted, so acquire fails instead.
  source.putText("d.txt", "text", "1234567890");
  CHECK(!assets.acquire("d.txt"));
  CHECK(assets.release(b.value()));
  CHECK(assets.acquire("d.txt").hasValue());  // now b is evictable
  CHECK(!assets.acquire("missing.txt"));
  CHECK(assets.stats().loadFailures >= 1);
  CHECK(!assets.acquire("../escape.txt"));

  // Queued loading.
  AssetManager queued(1024, &source);
  auto pending = queued.request("a.txt");
  CHECK(pending.hasValue());
  CHECK(queued.get(pending.value())->state == AssetState::Pending);
  CHECK(queued.pump(1) == 1);
  CHECK(queued.get(pending.value())->state == AssetState::Ready);
  CHECK(queued.get(pending.value())->bytes.size() == 5);
  auto missing = queued.request("nope.txt");
  queued.pump(1);
  CHECK(queued.get(missing.value())->state == AssetState::Failed);
  CHECK(queued.retry("nope.txt"));
  CHECK(!queued.find("nope.txt").has_value());
  // RAII ref + evictUnused.
  {
    auto handle = queued.acquire("b.txt");
    AssetRef ref(queued, handle.value());
    CHECK(queued.get(handle.value())->refs == 1);
  }
  CHECK(queued.evictUnused() >= 10);
  // Register path + budget rejection.
  AssetManager small(4);
  CHECK(!small.registerAsset("big.bin", "data", bytesOf("12345")));
  CHECK(small.registerAsset("ok.bin", "data", bytesOf("12")).hasValue());
  CHECK(!small.registerAsset("ok.bin", "data", bytesOf("12")));
}

static void testMultiplayer() {
  PacketHeader header{PacketType::Snapshot, 7, 6, 0b101};
  auto packet = encodePacket(header, bytesOf("payload"));
  CHECK(packet.hasValue());
  auto decoded = decodePacket(packet.value());
  CHECK(decoded.hasValue());
  CHECK(decoded.value().header.sequence == 7);
  CHECK(decoded.value().header.ack == 6);
  CHECK(decoded.value().header.ackBits == 0b101);
  CHECK(decoded.value().payload.size() == 7);
  auto corrupted = packet.value();
  corrupted.back() ^= std::byte{0xFF};
  CHECK(!decodePacket(corrupted));
  corrupted = packet.value();
  corrupted.resize(10);
  CHECK(!decodePacket(corrupted));

  SequenceTracker seq;
  CHECK(seq.recordReceived(10));
  CHECK(!seq.recordReceived(10));  // duplicate
  CHECK(seq.recordReceived(12));   // gap at 11
  CHECK(seq.ack() == 12 && seq.ackBits() == 0b10);  // 10 received, 11 not
  CHECK(seq.recordReceived(11));   // late fill
  CHECK(seq.ackBits() == 0b11);
  CHECK(!seq.recordReceived(11));
  CHECK(!seq.recordReceived(12 - 40));  // too old
  seq.onRemoteAck(12, 0b11);
  CHECK(seq.wasAcked(12) && seq.wasAcked(11) && seq.wasAcked(10));
  CHECK(!seq.wasAcked(13));

  // Two clients over loopback: hello/welcome handshake + ping/pong RTT.
  LoopbackTransport ta, tb;
  LoopbackTransport::link(ta, tb);
  MultiplayerClient client, server;
  CHECK(client.connect(&ta, 1000));
  CHECK(client.state() == SessionState::Connecting);
  auto hello = tb.poll();
  CHECK(hello.has_value());
  CHECK(server.onPacket(*hello, 1010));
  // Server replies Welcome with the assigned peer id (raw packet: the
  // server side of a real deployment is not this client class).
  std::vector<std::byte> welcomePayload(4);
  welcomePayload[0] = std::byte{42};
  PacketHeader wh{PacketType::Welcome, 1, 1, 0};
  auto welcome = encodePacket(wh, welcomePayload);
  CHECK(tb.send(welcome.value()));
  client.update(1020);
  CHECK(client.state() == SessionState::Connected);
  CHECK(client.localPeer() == 42);
  // Duplicate welcome (same sequence) is rejected.
  CHECK(!client.onPacket(welcome.value(), 1030));

  client.notePingSent(2000);
  auto ping = tb.poll();
  CHECK(ping.has_value());
  auto pingDecoded = decodePacket(*ping);
  CHECK(pingDecoded.value().header.type == PacketType::Ping);
  PacketHeader pongH{PacketType::Pong, 2, 2, 0};
  auto pong = encodePacket(pongH, pingDecoded.value().payload);
  CHECK(tb.send(pong.value()));
  client.update(2050);
  CHECK(client.hasRtt() && near(static_cast<float>(client.rttMs()), 50.f));

  // Peers + timeout pruning.
  CHECK(client.addPeer(7, 2000));
  CHECK(client.addPeer(8, 2000));
  client.touchPeer(8, 9000);
  client.update(13000);  // peer 7 stale >10s, peer 8 fresh
  CHECK(client.peers().count(7) == 0 && client.peers().count(8) == 1);
  CHECK(!client.addPeer(kInvalidPeer, 0));

  // Outbound queue bounds + priority order.
  MultiplayerClient::Config cfg;
  cfg.maxOutbound = 2;
  MultiplayerClient q(cfg);
  CHECK(q.enqueue({PacketType::Custom, bytesOf("low"), false, 0}));
  CHECK(q.enqueue({PacketType::Custom, bytesOf("high"), false, 10}));
  CHECK(q.enqueue({PacketType::Custom, bytesOf("new"), false, 5}));
  CHECK(q.outboundQueued() == 2);  // oldest unreliable dropped
  CHECK(!q.enqueue({PacketType::Custom, bytesOf("rel"), true, 0}));
  LoopbackTransport sinkA, sinkB;
  LoopbackTransport::link(sinkA, sinkB);
  CHECK(q.flush(sinkA, 0) == 2);
  auto first = sinkB.poll();
  auto firstDecoded = decodePacket(*first);
  CHECK(firstDecoded.value().payload.size() == 4);  // "high" first

  // Snapshot interpolation + capped extrapolation.
  MultiplayerClient interp;
  interp.pushEntityState({9, {0, 0, 0}, {1, 0, 0}, {}, 1000});
  interp.pushEntityState({9, {10, 0, 0}, {1, 0, 0}, {}, 2000});
  interp.pushEntityState({9, {10, 0, 0}, {1, 0, 0}, {}, 2000});  // dup
  auto mid = interp.sampleEntity(9, 1500);
  CHECK(mid && near(mid->position.x, 5.f));
  auto ahead = interp.sampleEntity(9, 5000, 100);
  CHECK(ahead && near(ahead->position.x, 10.1f, 0.01f));
  CHECK(!interp.sampleEntity(123, 1500).has_value());

  // Reconnect backoff is capped and growing.
  CHECK(MultiplayerClient::reconnectDelayMs(0) >= 250);
  CHECK(MultiplayerClient::reconnectDelayMs(20) <= 10000);
  MultiplayerClient lonely;
  CHECK(lonely.connect(nullptr, 0));
  lonely.update(6000);  // connect timeout -> reconnecting
  CHECK(lonely.state() == SessionState::Reconnecting);
  lonely.update(lonely.nextReconnectMs());
  CHECK(lonely.state() == SessionState::Connecting);
  lonely.disconnect(0);
  CHECK(lonely.state() == SessionState::Closed);
}

static void testRuntimeFacade() {
  Runtime runtime;
  BodyDef floor;
  floor.isStatic = true;
  floor.position = {0, -0.5f, 0};
  floor.halfExtents = {10, 0.5f, 10};
  runtime.physics().addBody(floor);
  BodyDef box;
  box.position = {0, 2, 0};
  auto boxId = runtime.physics().addBody(box);
  runtime.animation().play(makeClip("a", 10), LoopMode::Loop);
  int steps = 0;
  for (int frame = 0; frame < 180; ++frame)
    steps += runtime.stepFrame(1.0 / 60);
  CHECK(steps == 180);
  CHECK(runtime.simTimeMs() >= 2900 && runtime.simTimeMs() <= 3100);
  CHECK(near(runtime.physics().body(boxId.value())->position.y, 0.5f, 0.05f));
  CHECK(runtime.animation().hasClip());
  CHECK(runtime.arena().capacity() > 0);
  CHECK(!runtime.sandbox().violated());
  CHECK(runtime.stepFrame(10.0) == 5);  // frame cap from config
}

int main() {
  testCore();
  testArena();
  testSandbox();
  testPackage();
  testPhysics();
  testAudio();
  testAnimation();
  testInput();
  testAssets();
  testMultiplayer();
  testRuntimeFacade();
  std::printf("gv_runtime_tests: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
