#pragma once
// Generic runtime kernel: executes a package's *declared* runtime
// surface (scene.runtime) -- variables, formulas, player stats /
// inventory / currencies, zones, events, input-action instruction
// lists, quests -- with no game concepts of its own. The app stays
// genre-blind: every name, threshold and instruction comes from the
// declaration; unknown ops/paths are dropped and counted, never
// invented. This is the "runtime kernel" gv/session.hpp refers to:
// it supplies vars.* for HUD resolution and consumes the session's
// fired input-action ids.
//
// Declared format (games/runtime-fixtures/*.scene.json):
//   variables: {name:{type,initial,min,max,save,replicate}}
//   formulas:  {name:"expr over vars.* / player.* / functions"}
//   player:    {health:{max,initial,regenPerSec}, stamina:{...},
//               inventory:{slots,items:{id:count}},
//               currencies:{id:amount}}
//   zones:     [{id,shape:{kind:box,center,size}|{kind:sphere,
//               center,radius},onEnter:[],onExit:[],whileInside:[]}]
//   events:    [{id,on:start|second|custom|playerDeath,name,once,
//               when:"expr",do:[instructions]}]
//   inputActions:[{id,control,trigger,when,do:[instructions]}]
//   quests:    [{id,title,autoStart,stages:[{id,objective,onStart}],
//               rewards:[instructions],repeatable}]
//   save:      {enabled,slot,version,fields:[...],autosaveSec,
//               offlineProgress:{enabled,capSec,formula}}
// Instructions: set/add/multiply/clamp (target vars.x |
// player.health | player.stamina | player.currencies.x), give/take
// (item,count), heal/damage (player or host effect), message
// ({vars.x} interpolation), sound/vfx/animation/dialogue/spawn/
// setComponent (host effects), teleport (host effect + kernel
// position), emit (custom event), if/then/else, wait/then (timed),
// questAdvance/questComplete, score, save, win/lose.
//
// Safety: declaration size/counts, expression length/depth, ops per
// tick and pending waits are all bounded (SandboxLimits-style caps
// below); a hostile declaration degrades to dropped ops, not a hang.
// Effects the kernel cannot perform itself (sound, dialogue UI,
// spawning, teleporting the session character, saving bytes) are
// queued as KernelEffect for the host -- the kernel never fakes
// having done them.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "gv/runtime/core.hpp"
#include "gv/runtime/json.hpp"

namespace gv::runtime {

struct KernelLimits {
  std::size_t maxVariables = 512;
  std::size_t maxFormulas = 256;
  std::size_t maxZones = 256;
  std::size_t maxEvents = 512;
  std::size_t maxInputActions = 256;
  std::size_t maxQuests = 128;
  std::size_t maxOpsPerTick = 4096;
  std::size_t maxPendingWaits = 256;
  std::size_t maxEffectsQueued = 1024;
  std::size_t maxExprLength = 1024;
};

struct KernelEffect {
  enum class Kind {
    Message, Sound, Vfx, Animation, Dialogue, Spawn, Teleport,
    SetComponent, DamageEntity, SaveRequested, Win, Lose,
  };
  Kind kind = Kind::Message;
  std::string id;      // sound/vfx/dialogue/prefab/entity id
  std::string text;    // message text (interpolated)
  std::string target;  // entity/component target
  Vec3 position{};     // teleport/spawn destination
  double amount = 0;   // damage/volume/etc.
  bool hasPosition = false;
};

struct QuestState {
  bool active = false;
  bool completed = false;
  int stage = 0;
  int completions = 0;
};

class Kernel {
 public:
  explicit Kernel(const KernelLimits& limits = {}) : limits_(limits) {}

  // Load scene.runtime from a full scene JSON document. Returns
  // false (with reason) only when the document itself is unparsable;
  // a scene without a runtime block loads as an empty kernel
  // (present()==false) so plain scenes keep working.
  bool loadFromSceneJson(std::string_view sceneJson, std::string& error);
  bool present() const { return present_; }
  void reset();

  // Per-frame advance. playerPos is the session character position
  // (zone tests); firedActionIds are session input-action ids whose
  // trigger fired this tick. Entity distances (for entity(id).
  // distance expressions) are host-supplied via setEntityDistance.
  void tick(double dtSeconds, Vec3 playerPos,
            const std::vector<std::string>& firedActionIds);
  void setEntityDistance(const std::string& id, double distance) {
    if (id.size() <= 128 && std::isfinite(distance))
      entityDistances_[id] = distance;
  }
  void emitEvent(const std::string& name);  // custom events
  void notifyPlayerDeath();

  // State access (HUD vars.*, save system, tests).
  double var(const std::string& name) const;       // vars + formulas
  std::map<std::string, double> varsForHud() const;
  bool setVar(const std::string& name, double value);  // clamped
  double health() const { return health_; }
  double healthMax() const { return healthMax_; }
  double stamina() const { return stamina_; }
  double staminaMax() const { return staminaMax_; }
  const std::map<std::string, double>& items() const { return items_; }
  const std::map<std::string, double>& currencies() const {
    return currencies_;
  }
  const std::map<std::string, QuestState>& quests() const {
    return questStates_;
  }
  bool finished() const { return won_ || lost_; }
  bool won() const { return won_; }
  bool lost() const { return lost_; }
  std::uint64_t droppedOps() const { return droppedOps_; }
  std::uint64_t executedOps() const { return executedOps_; }
  double elapsed() const { return elapsed_; }

  // Host effect queue (drained by the host each frame).
  std::vector<KernelEffect> drainEffects();
  // Zero-allocation drain for the frame loop: swaps the queue into
  // the caller's retained vector (both capacities survive), so a
  // steady-state frame allocates nothing here.
  void drainEffectsInto(std::vector<KernelEffect>& out);

  // Save declaration (consumed by gv/runtime/save.hpp).
  bool saveEnabled() const { return saveEnabled_; }
  int saveVersion() const { return saveVersion_; }
  double autosaveSec() const { return autosaveSec_; }
  const std::vector<std::string>& saveFields() const {
    return saveFields_;
  }
  // Names of variables declared save:true.
  std::vector<std::string> savedVariableNames() const;
  // Restore hooks used by the save system (all clamped/validated).
  void restorePlayer(double health, double stamina,
                     const std::map<std::string, double>& items,
                     const std::map<std::string, double>& currencies);
  void restoreQuest(const std::string& id, QuestState state);
  // Offline progress: evaluate the declared formula with offlineSec
  // bound (capped by declaration) and add the result to vars.score
  // when declared; returns the granted amount (0 when disabled).
  double applyOfflineProgress(double offlineSeconds);

  // Path/call resolution used by the expression parser.
  double resolvePath(std::string_view path) const;
  double resolveCall(const std::string& head, const std::string& id,
                     const std::string& field) const;
  // Expression evaluation (formulas/conditions); exposed for tests.
  // Unknown identifiers resolve to 0; division by zero yields 0;
  // non-finite results yield 0. Never throws, bounded recursion.
  double eval(std::string_view expr) const;

 private:
  struct Variable {
    double value = 0, initial = 0;
    double min = -1e18, max = 1e18;
    bool hasMin = false, hasMax = false, save = false;
  };
  struct Zone {
    std::string id;
    bool sphere = false;
    Vec3 center{}, size{1, 1, 1};
    float radius = 1;
    json::Value onEnter, onExit, whileInside;
    bool inside = false;
  };
  struct Event {
    std::string id, on, name, when;
    bool once = false, fired = false;
    json::Value doList;
  };
  struct InputAction {
    std::string id, when;
    json::Value doList;
  };
  struct Quest {
    std::string id;
    bool autoStart = false, repeatable = false;
    std::vector<json::Value> stageOnStart;  // per stage, may be null
    json::Value rewards;
  };
  struct PendingWait {
    double atElapsed = 0;
    json::Value thenList;
  };

  double evalValue(const json::Value& v) const;  // number or expr string
  void runInstructions(const json::Value& list, int depth);
  void runInstruction(const json::Value& ins, int depth);
  void queueEffect(KernelEffect effect);
  bool applyTarget(const std::string& target, const std::string& op,
                   double value, const json::Value& ins);
  void startQuest(const std::string& id, bool fromAdvance);
  void completeQuest(const std::string& id);
  std::string interpolate(const std::string& text) const;

  KernelLimits limits_;
  bool present_ = false;
  std::map<std::string, Variable> variables_;
  std::map<std::string, std::string> formulas_;
  double health_ = 100, healthMax_ = 100, healthRegen_ = 0;
  double stamina_ = 100, staminaMax_ = 100, staminaRegen_ = 0;
  int inventorySlots_ = 0;
  std::map<std::string, double> items_, currencies_;
  std::vector<Zone> zones_;
  std::vector<Event> events_;
  std::vector<InputAction> inputActions_;
  std::vector<Quest> quests_;
  std::map<std::string, QuestState> questStates_;
  std::vector<PendingWait> waits_;
  std::vector<KernelEffect> effects_;
  std::map<std::string, double> entityDistances_;
  bool saveEnabled_ = false;
  int saveVersion_ = 1;
  double autosaveSec_ = 0;
  std::vector<std::string> saveFields_;
  bool offlineEnabled_ = false;
  double offlineCapSec_ = 0;
  std::string offlineFormula_;
  double offlineSec_ = 0;  // bound only during applyOfflineProgress
  bool started_ = false, won_ = false, lost_ = false;
  double elapsed_ = 0, secondAccum_ = 0, autosaveAccum_ = 0;
  std::size_t opsThisTick_ = 0;
  std::uint64_t droppedOps_ = 0, executedOps_ = 0;
  Vec3 playerPos_{};
};

}  // namespace gv::runtime
