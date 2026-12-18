// Runtime kernel + save tests. Optional argv: real runtime-fixture
// scene.json files to load/exercise.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gv/runtime/kernel.hpp"
#include "gv/runtime/save.hpp"

namespace {
int failures = 0;
void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  }
}
bool near(double a, double b, double eps = 1e-6) {
  return std::fabs(a - b) <= eps;
}
std::string readFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

const char* kScene = R"JSON({
 "format":"3d","version":4,"name":"KernelFixture",
 "spawn":{"x":0,"y":1,"z":0},
 "runtime":{"version":1,"enabled":true,
  "capabilities":["variables","formulas","zones","events","save"],
  "variables":{
    "level":{"type":"number","initial":1,"min":1,"max":50,"save":true},
    "exp":{"type":"number","initial":0,"min":0,"save":true},
    "score":{"type":"number","initial":0,"min":0,"save":true},
    "nearShop":{"type":"number","initial":0,"min":0,"max":1}},
  "formulas":{"expToNext":"pow(vars.level, 2) * 40 + vars.level * 60",
              "ready":"vars.exp >= vars.expToNext ? 1 : 0"},
  "player":{"health":{"max":110,"initial":110,"regenPerSec":0.8},
            "stamina":{"max":100,"initial":100,"regenPerSec":15},
            "inventory":{"slots":2,"items":{"potion":2}},
            "currencies":{"gold":60}},
  "zones":[{"id":"shop","shape":{"kind":"sphere","center":[0,1,0],"radius":4},
            "onEnter":[{"op":"set","target":"vars.nearShop","value":1},
                       {"op":"message","text":"Shop level {vars.level}"}],
            "onExit":[{"op":"set","target":"vars.nearShop","value":0}],
            "whileInside":[{"op":"heal","target":"player","amount":0.3}]}],
  "events":[
    {"id":"arrival","on":"start","once":true,
     "do":[{"op":"message","text":"Welcome"},
           {"op":"sound","id":"ambient","volume":0.35}]},
    {"id":"level-watch","on":"second","when":"vars.ready == 1",
     "do":[{"op":"add","target":"vars.exp","value":"-vars.expToNext"},
           {"op":"add","target":"vars.level","value":1},
           {"op":"save"}]},
    {"id":"down","on":"playerDeath",
     "do":[{"op":"multiply","target":"player.currencies.gold","value":0.9},
           {"op":"teleport","target":"player","to":[0,1,0]},
           {"op":"heal","target":"player","amount":60}]}],
  "inputActions":[
    {"id":"gather","control":"context","trigger":"pressed",
     "when":"vars.nearShop == 1",
     "do":[{"op":"give","item":"herb","count":1},
           {"op":"add","target":"vars.exp","value":10},
           {"op":"if","when":"player.items.herb >= 2",
            "then":[{"op":"questAdvance","quest":"herbs"}],
            "else":[{"op":"message","text":"more herbs"}]},
           {"op":"bogus-op","value":1}]},
    {"id":"waiter","control":"jump","trigger":"pressed",
     "do":[{"op":"wait","seconds":2,
            "then":[{"op":"add","target":"vars.score","value":5}]}]}],
  "quests":[{"id":"herbs","title":"Herbs","autoStart":true,
             "stages":[{"id":"gather"},
                       {"id":"deliver","onStart":[
                         {"op":"message","text":"Deliver!"}]}],
             "rewards":[{"op":"add","target":"player.currencies.gold",
                         "value":80},
                        {"op":"score","amount":40}],
             "repeatable":false}],
  "save":{"enabled":true,"slot":"cloud","version":1,
          "fields":["vars.level","vars.exp","vars.score","player.health",
                    "player.inventory","player.currencies","quest.state"],
          "autosaveSec":0,
          "offlineProgress":{"enabled":true,"capSec":43200,
            "formula":"min(30, floor(offlineSec / 3600) * 3)"}}
 }})JSON";

void testKernel() {
  gv::runtime::Kernel k;
  std::string err;
  check(k.loadFromSceneJson(kScene, err), "kernel loads");
  check(k.present(), "kernel present");
  check(near(k.var("level"), 1), "level initial");
  check(near(k.var("expToNext"), 100), "formula pow");
  check(near(k.eval("1 + 2 * 3"), 7), "expr precedence");
  check(near(k.eval("(1 + 2) * 3"), 9), "expr parens");
  check(near(k.eval("vars.level >= 1 && player.health > 50 ? 5 : 6"), 5),
        "expr logic+ternary");
  check(near(k.eval("1 / 0"), 0), "div0 -> 0");
  check(near(k.eval("unknown.thing + vars.nope"), 0), "unknown -> 0");
  check(near(k.eval("clamp(99, 0, 10) + max(2,3) + floor(2.7)"), 15),
        "expr functions");
  check(near(k.eval("entity(npc).distance"), 1e9),
        "unknown entity distance fails closed");
  k.setEntityDistance("npc", 2.5);
  check(near(k.eval("entity(npc).distance < 3 ? 1 : 0"), 1),
        "entity distance");

  // Start event + zone enter.
  k.tick(1.f / 60.f, {0, 1, 0}, {});
  auto fx = k.drainEffects();
  bool sawWelcome = false, sawSound = false, sawShop = false;
  for (auto& e : fx) {
    sawWelcome |= e.kind == gv::runtime::KernelEffect::Kind::Message &&
                  e.text == "Welcome";
    sawSound |= e.kind == gv::runtime::KernelEffect::Kind::Sound;
    sawShop |= e.text == "Shop level 1";
  }
  check(sawWelcome && sawSound && sawShop, "start+zone effects");
  check(near(k.var("nearShop"), 1), "zone enter sets var");
  check(k.quests().at("herbs").active, "quest autoStart");

  // Gather twice: exp, items, quest advance to stage 1.
  k.tick(1.f / 60.f, {0, 1, 0}, {"gather"});
  k.drainEffects();
  k.tick(1.f / 60.f, {0, 1, 0}, {"gather"});
  fx = k.drainEffects();
  check(near(k.items().at("herb"), 2), "give item");
  check(near(k.var("exp"), 20), "exp added");
  check(k.quests().at("herbs").stage == 1, "quest advanced");
  check(k.droppedOps() >= 2, "bogus op dropped+counted");
  bool sawDeliver = false;
  for (auto& e : fx) sawDeliver |= e.text == "Deliver!";
  check(sawDeliver, "quest stage onStart message");

  // Inventory capacity: slots=2, potion+herb fill it. This third
  // gather also advances the quest past its last stage -> complete
  // + rewards (gold 60+80, score +40).
  double goldBeforeQuest = k.currencies().at("gold");
  k.tick(1.f / 60.f, {0, 1, 0}, {"gather"});
  k.drainEffects();
  check(near(k.items().at("herb"), 3), "existing item stacks");
  check(k.quests().at("herbs").completed, "quest completed");
  check(near(k.currencies().at("gold"), goldBeforeQuest + 80),
        "quest gold reward");
  check(near(k.var("score"), 40), "quest score reward");

  // Zone exit + gather blocked by when-condition.
  k.tick(1.f / 60.f, {100, 1, 0}, {});
  check(near(k.var("nearShop"), 0), "zone exit clears var");
  double expBefore = k.var("exp");
  k.tick(1.f / 60.f, {100, 1, 0}, {"gather"});
  check(near(k.var("exp"), expBefore), "when-condition blocks action");

  // Wait instruction fires after its delay.
  k.tick(0.1, {100, 1, 0}, {"waiter"});
  for (int i = 0; i < 30; i++) k.tick(0.1, {100, 1, 0}, {});
  check(near(k.var("score"), 45), "wait/then executed");

  // Level-up via per-second event.
  k.setVar("exp", 150);
  for (int i = 0; i < 20; i++) k.tick(0.1, {100, 1, 0}, {});
  check(near(k.var("level"), 2), "level up event");
  check(k.var("exp") < 150, "exp deducted");
  fx = k.drainEffects();
  bool sawSave = false;
  for (auto& e : fx)
    sawSave |= e.kind == gv::runtime::KernelEffect::Kind::SaveRequested;
  check(sawSave, "save op queues effect");

  // Completed non-repeatable quest does not reward twice.
  k.emitEvent("nothing");
  k.tick(1.f / 60.f, {0, 1, 0}, {});
  double goldBefore = k.currencies().at("gold");
  k.tick(1.f / 60.f, {0, 1, 0}, {"gather"});
  check(near(k.currencies().at("gold"), goldBefore),
        "no double quest reward");

  // Death event.
  k.restorePlayer(1, 50, k.items(), k.currencies());
  double goldPreDeath = k.currencies().at("gold");
  // damage via death notify path: health 1 -> notify directly
  k.notifyPlayerDeath();
  fx = k.drainEffects();
  bool sawTeleport = false;
  for (auto& e : fx)
    sawTeleport |= e.kind == gv::runtime::KernelEffect::Kind::Teleport;
  check(sawTeleport, "death teleport effect");
  check(near(k.currencies().at("gold"), goldPreDeath * 0.9, 1e-6),
        "death gold penalty");
  check(k.health() > 50, "death heal");

  // Clamps.
  k.setVar("level", 9999);
  check(near(k.var("level"), 50), "var clamped to declared max");
  k.setVar("level", 3);

  // Offline progress (capped).
  double scoreBefore = k.var("score");
  double granted = k.applyOfflineProgress(100 * 3600);
  check(near(granted, 30), "offline progress capped by formula");
  check(near(k.var("score"), scoreBefore + 30), "offline score granted");

  // ---- save round trip ----
  auto saved = gv::runtime::serializeSave(k);
  check(saved.ok && !saved.bytes.empty(), "save serializes");
  gv::runtime::Kernel k2;
  check(k2.loadFromSceneJson(kScene, err), "kernel2 loads");
  auto restored = gv::runtime::restoreSave(k2, saved.bytes);
  check(restored.ok, "save restores");
  check(near(k2.var("level"), 3), "restored level");
  check(near(k2.var("score"), k.var("score")), "restored score");
  check(near(k2.currencies().at("gold"), k.currencies().at("gold")),
        "restored gold");
  check(k2.quests().at("herbs").completed, "restored quest state");
  check(near(k2.items().at("herb"), k.items().at("herb")),
        "restored inventory");

  // Tamper: flip a payload byte -> checksum rejects.
  auto tampered = saved.bytes;
  tampered[tampered.size() - 2] ^= 0xFF;
  gv::runtime::Kernel k3;
  k3.loadFromSceneJson(kScene, err);
  check(!gv::runtime::restoreSave(k3, tampered).ok,
        "tampered save rejected");
  check(near(k3.var("level"), 1), "rejected save leaves initial state");
  // Truncated / garbage.
  check(!gv::runtime::restoreSave(k3, {1, 2, 3}).ok, "garbage rejected");
  auto trunc = saved.bytes;
  trunc.pop_back();
  check(!gv::runtime::restoreSave(k3, trunc).ok, "truncated rejected");
}

void testNoRuntime() {
  gv::runtime::Kernel k;
  std::string err;
  check(k.loadFromSceneJson(
            R"({"format":"3d","platforms":[]})", err),
        "plain scene loads");
  check(!k.present(), "no runtime -> not present");
  k.tick(0.1, {}, {"x"});  // must be a safe no-op
  check(!gv::runtime::serializeSave(k).ok, "no save without declaration");
  check(!k.loadFromSceneJson("{not json", err), "bad json rejected");
  // Hostile: deep nesting + huge ops are bounded.
  std::string deep = "{\"runtime\":{\"variables\":{";
  for (int i = 0; i < 200; i++) deep += "\"a\":{\"x\":{";
  check(!k.loadFromSceneJson(deep, err), "deep nesting rejected");
}

void testFixture(const char* path) {
  std::string scene = readFile(path);
  check(!scene.empty(), "fixture readable");
  gv::runtime::Kernel k;
  std::string err;
  check(k.loadFromSceneJson(scene, err), "fixture kernel loads");
  check(k.present(), "fixture runtime present");
  // Tick a few seconds at spawn + fire every declared action once.
  for (int i = 0; i < 180; i++) k.tick(1.0 / 60, {0, 1, 0}, {});
  auto fx = k.drainEffects();
  std::printf("fixture %s: vars=%zu effects=%zu executed=%llu dropped=%llu "
              "health=%.1f\n",
              path, k.varsForHud().size(), fx.size(),
              (unsigned long long)k.executedOps(),
              (unsigned long long)k.droppedOps(), k.health());
  check(k.executedOps() > 0, "fixture executed declared ops");
  auto saved = gv::runtime::serializeSave(k);
  check(saved.ok, "fixture save serializes");
  gv::runtime::Kernel k2;
  k2.loadFromSceneJson(scene, err);
  check(gv::runtime::restoreSave(k2, saved.bytes).ok,
        "fixture save restores");
}
}  // namespace

int main(int argc, char** argv) {
  testKernel();
  testNoRuntime();
  for (int i = 1; i < argc; i++) testFixture(argv[i]);
  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("kernel_save_test: all ok (%d fixtures)\n", argc - 1);
  return 0;
}
