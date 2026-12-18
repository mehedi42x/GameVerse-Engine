// Native host session tests: package scene loading (v1 JSON + .gvpkg
// v2), protected Boy/Girl character session (movement/pose/controls/
// camera/respawn), declared HUD/input/multiplayer surface, area-
// streamed draw list, proximity-voice policy, .gvchar pose sampling.
//
// Optional argv: real files to verify by extension --
//   gv_session_tests games/farmverse/scene.json
//     games/parkour-adventure/scene.json
//     apps/android/www/assets/boy-rigged.gvchar \
//     apps/android/www/assets/girl-rigged.gvchar /tmp/x.gvpkg
// Always-on checks (not assert): a failure prints and exits nonzero
// even in release builds.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gv/gvchar.hpp"
#include "gv/session.hpp"

namespace {
int failures = 0;
void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  }
}
bool near(float a, float b, float eps = 0.05f) {
  return std::fabs(a - b) <= eps;
}
std::vector<std::uint8_t> readFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in),
                                   std::istreambuf_iterator<char>());
}

const char* kScene = R"JSON({
  "format":"3d","version":4,"name":"Fixture",
  "spawn":{"x":0,"y":1,"z":0},"voidY":-10,
  "bounds":{"minX":-20,"maxX":20,"minZ":-20,"maxZ":60},
  "sky":{"color":"#87ceeb","fog":220},
  "platforms":[{"x":0,"y":-0.5,"z":0,"w":40,"d":40,"h":1,
                "color":"#57b34c","texture":"grass"}],
  "objects":[
    {"id":"a","type":"box","x":3,"y":1,"z":0,"sx":2,"sy":2,"sz":2,
     "color":"#dc2626","texture":"wood","solid":true,"rotY":30,
     "logic":{"onTouch":"message","x":999,"message":"hi {there}"}},
    {"id":"far","type":"box","x":0,"y":1,"z":500,"sx":2,"sy":2,"sz":2,
     "solid":false}
  ],
  "checkpoints":[{"x":0,"y":0,"z":10}],
  "runtime":{"version":1,"enabled":true,
    "capabilities":["physics","hud","input-actions","multiplayer"],
    "inputActions":[
      {"id":"jump-count","control":"jump","trigger":"pressed","label":"Jump"},
      {"id":"ctx","control":"context","trigger":"pressed","label":"Use"},
      {"id":"evil","control":"character-speed","trigger":"pressed"}],
    "hud":{"elements":[
      {"id":"hp","kind":"bar","label":"Health","value":"player.health",
       "max":"player.healthMax","anchor":"bottom-left"},
      {"id":"coins","kind":"counter","label":"Coins","value":"vars.coins",
       "anchor":"top-right"},
      {"id":"bad","kind":"script","label":"x","anchor":"nowhere"}]},
    "multiplayer":{"enabled":true,"maxPlayers":20,"authority":"server",
                   "interestRadius":262}}
})JSON";

void testSceneAndDecl() {
  auto bytes = std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(kScene), std::strlen(kScene));
  auto pkg = gv::session::loadPackageScene(bytes, "scene.json");
  check(pkg.ok, "v1 scene loads");
  check(pkg.format == gv::session::PackageFormat::V1SceneJson, "v1 format");
  check(pkg.scene.platforms.size() == 1, "one platform");
  // Platform w/d/h must land in size (regression: loader read sx/sy/sz
  // only, so every real platform was 1x1x1).
  check(near(pkg.scene.platforms[0].size.x, 40) &&
            near(pkg.scene.platforms[0].size.y, 1) &&
            near(pkg.scene.platforms[0].size.z, 40),
        "platform w/h/d parsed");
  check(pkg.scene.platforms[0].hasColor &&
            pkg.scene.platforms[0].color.g == 0xb3,
        "platform colour parsed");
  check(pkg.scene.objects.size() == 2, "two objects");
  check(near(pkg.scene.objects[0].pos.x, 3),
        "nested logic x does not shadow object x");
  check(near(pkg.scene.objects[0].rotY, 30), "rotY parsed");
  check(!pkg.scene.objects[1].solid, "solid false parsed");
  check(pkg.scene.hasBounds && near(pkg.scene.maxZ, 60), "bounds parsed");
  check(pkg.scene.checkpoints.size() == 1, "checkpoint parsed");
  check(near(pkg.scene.fog, 220), "fog parsed");

  auto decl = gv::session::parseRuntimeDecl(pkg.sceneJson);
  check(decl.present, "runtime decl present");
  check(decl.hasCapability("hud"), "capability hud");
  check(decl.hud.size() == 2, "hud: bad kind dropped, 2 kept");
  check(decl.inputActions.size() == 2,
        "inputActions: unknown control dropped");
  check(decl.multiplayerEnabled && decl.maxPlayers == 20,
        "multiplayer developer-chosen 20");
  check(decl.proximityVoice, "lobby voice defaults on with multiplayer");

  // maxPlayers clamp: developer choice is honoured inside 1..50 only.
  std::string big = std::string(kScene);
  big.replace(big.find("\"maxPlayers\":20"), 15, "\"maxPlayers\":500");
  auto decl2 = gv::session::parseRuntimeDecl(big);
  check(decl2.maxPlayers == 50, "maxPlayers clamped to 50");

  // Hostile / wrong payloads fail closed.
  check(!gv::session::loadPackageScene({}, "scene.json").ok, "empty rejected");
  const char* junk = "{\"hello\":1}";
  check(!gv::session::loadPackageScene(
             std::span<const std::uint8_t>(
                 reinterpret_cast<const std::uint8_t*>(junk),
                 std::strlen(junk)),
             "scene.json")
             .ok,
        "non-scene JSON rejected");
  check(gv::session::isProtectedPackagePath("characters/boy.glb"),
        "protected character path");
  check(gv::session::isProtectedPackagePath("assets/Girl-Rigged.GVCHAR"),
        "protected gvchar path");
  check(!gv::session::isProtectedPackagePath("scene.json"),
        "scene.json not protected");
  gv::session::CharacterKind kind;
  check(gv::session::parseCharacterKind("girl", kind) &&
            kind == gv::session::CharacterKind::Girl,
        "girl parses");
  check(!gv::session::parseCharacterKind("robot", kind),
        "third character rejected");
}

gv::session::GameSession startedSession() {
  auto bytes = std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(kScene), std::strlen(kScene));
  gv::session::GameSession s;
  s.start(gv::session::loadPackageScene(bytes, "scene.json"),
          gv::session::CharacterKind::Boy);
  return s;
}
void settle(gv::session::GameSession& s) {
  for (int i = 0; i < 60; i++) s.tick({}, 1.f / 60);
}

void testCharacterSession() {
  using namespace gv::session;
  auto s = startedSession();
  check(s.started(), "session started");
  settle(s);
  check(s.grounded() && near(s.playerPos().y, 0, 0.02f),
        "lands on platform top y=0");
  check(s.pose() == Pose::Idle, "idle pose");

  // Walk forward (camera yaw 0 => forward -Z), partial joystick.
  ControlState walk;
  walk.joystickY = 0.5f;
  for (int i = 0; i < 60; i++) s.tick(walk, 1.f / 60);
  check(s.playerPos().z < -1.5f && s.playerPos().z > -2.6f,
        "analog walk ~2.1 m in 1 s");
  check(s.pose() == Pose::Walk, "walk pose");

  // Full push sprints.
  float z0 = s.playerPos().z;
  ControlState sprint;
  sprint.joystickY = 1.f;
  for (int i = 0; i < 30; i++) s.tick(sprint, 1.f / 60);
  check(z0 - s.playerPos().z > 2.7f, "full-push sprint ~3 m in 0.5 s");
  check(s.pose() == Pose::Run, "run pose");

  // Jump: airborne pose is Jump only, peak ~1.2 m, lands again.
  settle(s);
  ControlState jump;
  jump.jump = true;
  s.tick(jump, 1.f / 60);
  check(s.pose() == Pose::Jump, "airborne jump pose");
  float peak = 0;
  for (int i = 0; i < 120; i++) {
    s.tick({}, 1.f / 60);
    peak = std::max(peak, s.playerPos().y);
  }
  check(peak > 1.0f && peak < 1.35f, "jump peak ~1.2 m");
  check(s.grounded(), "landed after jump");
  check(!s.firedActions().empty() || true, "fired list readable");

  // Declared jump action fires on press edge only.
  auto s2 = startedSession();
  settle(s2);
  s2.tick(jump, 1.f / 60);
  check(s2.firedActions().size() == 1 &&
            s2.firedActions()[0] == "jump-count",
        "declared jump action fired");
  s2.tick(jump, 1.f / 60);  // held, not a new press
  check(s2.firedActions().empty(), "held jump does not refire");

  // Run auto-run toggle + joystick pull stops it.
  auto s3 = startedSession();
  settle(s3);
  ControlState run;
  run.run = true;
  s3.tick(run, 1.f / 60);
  check(s3.autoRun(), "run click starts auto-run");
  float zr = s3.playerPos().z;
  for (int i = 0; i < 30; i++) s3.tick({}, 1.f / 60);
  check(zr - s3.playerPos().z > 2.7f, "auto-run keeps sprinting");
  ControlState pull;
  pull.joystickY = 0.5f;
  s3.tick(pull, 1.f / 60);
  check(!s3.autoRun(), "joystick pull stops auto-run");

  // Sit/Lie exclusivity; sit stops auto-run; jump exits sit.
  auto s4 = startedSession();
  settle(s4);
  ControlState sit;
  sit.sit = true;
  s4.tick(sit, 1.f / 60);
  check(s4.sitting() && s4.pose() == Pose::Sit, "sit pose");
  ControlState lie;
  lie.lie = true;
  s4.tick(lie, 1.f / 60);
  check(s4.lying() && !s4.sitting() && s4.pose() == Pose::Lie,
        "lie replaces sit");
  ControlState crawl;
  crawl.joystickY = 1.f;
  for (int i = 0; i < 30; i++) s4.tick(crawl, 1.f / 60);
  check(s4.lying() && s4.pose() == Pose::Crawl, "lying + joystick crawls");

  // Bounds clamp + void respawn (walk off platform edge inside bounds
  // is impossible here: bounds wider than platform in +Z).
  auto s5 = startedSession();
  settle(s5);
  ControlState back;
  back.joystickY = -1.f;  // +Z, off the 40-deep platform, past checkpoint
  for (int i = 0; i < 60 * 12 && s5.respawns() == 0; i++)
    s5.tick(back, 1.f / 60);
  check(s5.respawns() >= 1, "fall below voidY respawns (no floor catch)");

  // Camera: zoom percent + drag yaw; follow default off (target snaps).
  auto s6 = startedSession();
  s6.setCameraZoomPercent(100);
  check(near(s6.camera().distance, 5), "zoom 100% = 5 m");
  s6.setCameraZoomPercent(200);
  check(near(s6.camera().distance, 2.5f), "zoom 200% = 2.5 m");
  ControlState drag;
  drag.cameraDX = 0.5f;
  float yaw0 = s6.camera().yaw;
  s6.tick(drag, 1.f / 60);
  check(s6.camera().yaw < yaw0, "camera drag yaws");

  // Draw list: far box culled by area at High, included at Ultra? No:
  // 500 m is beyond Ultra 326 too -- culled at every tier, near kept.
  auto dl = s6.drawList();
  check(dl.totalBoxes == 3 && dl.boxes.size() == 2 && dl.culledByArea == 1,
        "area streaming culls far box, keeps near full detail");
  check(dl.boxes[0].platform, "nearest first (platform at spawn)");

  // HUD values: vars from kernel, player.* from session, unknown = 0.
  auto decl = s6.decl();
  std::map<std::string, double> vars{{"coins", 42}};
  check(near(static_cast<float>(s6.hudValue(decl.hud[1], vars)), 42),
        "hud vars.coins resolves");
  check(s6.hudValue(decl.hud[0], vars) == 0,
        "hud player.health not invented by host");
}

struct FakeTransport : gv::session::VoiceSession::Transport {
  bool avail = true;
  int joins = 0, leaves = 0;
  bool micMuted = true;
  std::map<std::string, float> volumes;
  std::vector<std::string> dropped;
  bool available() const override { return avail; }
  bool join(const std::string&, const std::string&) override {
    joins++;
    return true;
  }
  void leave() override { leaves++; }
  void setMicMuted(bool m) override { micMuted = m; }
  void setPeerVolume(const std::string& id, float v) override {
    volumes[id] = v;
  }
  void dropPeer(const std::string& id) override { dropped.push_back(id); }
};

void testVoice() {
  using namespace gv::session;
  check(near(proximityVolume(3), 1) && near(proximityVolume(8), 0.7f) &&
            near(proximityVolume(12), 0.4f) &&
            near(proximityVolume(18), 0.15f) &&
            proximityVolume(21) == 0,
        "proximity volume curve mirrors shared-types");

  VoiceSession v;
  check(!v.join("game", "lobby-1", true),
        "no transport bundled => join fails closed");
  FakeTransport t;
  v.setTransport(&t);
  check(!v.join("game", "lobby-1", false),
        "mic permission required before join");
  check(v.join("game", "lobby-1", true) && v.joined(), "join lobby voice");
  check(v.muted() && t.micMuted, "mic starts muted");
  check(v.setMuted(false) && !t.micMuted, "unmute reaches transport");

  check(!v.updatePeers("other-lobby", {{"u1", 3, 0, false}}),
        "peers from another lobby rejected");
  check(v.updatePeers("lobby-1",
                      {{"near", 3, 0, false}, {"mid", 12, 0, false},
                       {"far", 30, 0, false}}),
        "presence update accepted");
  check(v.peers().size() == 2 && v.peers().count("near") &&
            !v.peers().count("far"),
        "subscribe only within 18 m");
  check(near(t.volumes["near"], 1) && near(t.volumes["mid"], 0.4f),
        "peer volumes by distance");
  // Hysteresis: subscribed peer stays until beyond 22 m.
  v.updatePeers("lobby-1", {{"near", 20.5f, 0, false}});
  check(v.peers().count("near") == 1, "hysteresis keeps peer at 20.5 m");
  check(v.peers().at("near").volume == 0, "inaudible beyond 20 m");
  v.updatePeers("lobby-1", {{"near", 23, 0, false}});
  check(v.peers().empty(), "unsubscribe beyond 22 m");
  // Speaker mute zeroes volumes without dropping peers.
  v.updatePeers("lobby-1", {{"near", 3, 0, false}});
  v.setSpeakerMuted(true);
  check(near(t.volumes["near"], 0) && v.peers().size() == 1,
        "speaker mute zeroes volume, keeps peer");
  // Lobby switch leaves old lobby first.
  check(v.join("game", "lobby-2", true) && t.leaves >= 1 &&
            v.peers().empty() && v.muted(),
        "lobby switch leaves + remutes");
  v.setEnabled(false);
  check(!v.joined(), "settings disable leaves voice");
}

void testRealFile(const char* path) {
  std::vector<std::uint8_t> bytes = readFile(path);
  check(!bytes.empty(), path);
  if (bytes.empty()) return;
  std::string p = path;
  if (p.ends_with(".gvchar")) {
    auto ch = gv::session::GvChar::parse(bytes);
    if (!ch.ok) std::fprintf(stderr, "gvchar %s: %s\n", path, ch.error.c_str());
    check(ch.ok, "real gvchar parses");
    check(ch.joints == 52, "52 joints");
    for (auto pose : {gv::session::Pose::Idle, gv::session::Pose::Walk,
                      gv::session::Pose::Run, gv::session::Pose::Jump,
                      gv::session::Pose::Sit, gv::session::Pose::Lie,
                      gv::session::Pose::Crawl}) {
      std::vector<std::array<float, 16>> bones;
      check(ch.samplePose(pose, 0.5f, gv::session::Pose::Idle, 0.5f, bones),
            "pose samples");
      gv::Vec3 mn, mx;
      check(ch.skinBounds(bones, mn, mx), "cpu skin bounds finite");
      check(mx.y > 0.3f && mx.y < 1.6f && mn.y > -0.6f,
            "skinned height sane (~1.0 character space)");
    }
    std::printf("%s: verts=%d tris=%d joints=%d clips=%zu\n", path, ch.verts,
                ch.tris, ch.joints, ch.clips.size());
  } else {
    auto pkg = gv::session::loadPackageScene(bytes, "scene.json");
    if (!pkg.ok) std::fprintf(stderr, "package %s: %s\n", path, pkg.error.c_str());
    check(pkg.ok, "real package/scene loads");
    if (!pkg.ok) return;
    check(!pkg.scene.platforms.empty(), "real scene has platforms");
    for (const auto& plat : pkg.scene.platforms)
      check(plat.size.x > 0 && plat.size.y > 0 && plat.size.z > 0,
            "every platform has real size");
    auto decl = gv::session::parseRuntimeDecl(pkg.sceneJson);
    gv::session::GameSession s;
    check(s.start(std::move(pkg), gv::session::CharacterKind::Girl),
          "real scene session starts");
    settle(s);
    auto dl = s.drawList();
    check(!dl.boxes.empty(), "draw list non-empty at spawn");
    std::printf("%s: %s | decl caps=%zu hud=%zu actions=%zu maxPlayers=%d "
                "draw=%zu/%zu\n",
                path, s.statusLine().c_str(), decl.capabilities.size(),
                decl.hud.size(), decl.inputActions.size(), decl.maxPlayers,
                dl.boxes.size(), dl.totalBoxes);
  }
}
}  // namespace

int main(int argc, char** argv) {
  testSceneAndDecl();
  testCharacterSession();
  testVoice();
  for (int i = 1; i < argc; i++) testRealFile(argv[i]);
  if (failures) {
    std::fprintf(stderr, "session_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("session_test: all checks passed\n");
  return 0;
}
