#pragma once
// Native host session: the generic-OS runtime wiring between a
// downloaded game package and the platform (Kotlin shell + Vulkan
// renderer + AAudio). Platform-free and header-only so it is fully
// testable headlessly; the JNI bridge is a thin adapter over this.
//
// Owner rules encoded here, not in games:
//  * The app supplies NO game concepts/formulas. A package declares
//    scene geometry + runtime declarations (capabilities, HUD slots,
//    input-action bindings, multiplayer size); this layer only
//    transports/validates them. Formula/instruction execution is the
//    generic runtime kernel's job and is NOT re-implemented or faked
//    here -- declared HUD values resolve only from host-supplied
//    generic state (player.* / vars.* supplied by the kernel).
//  * Exactly two protected characters (Boy/Girl). Movement speeds,
//    jump, animation-state selection, control buttons and camera are
//    engine-controlled; a package can never replace them (protected
//    asset paths are rejected at load, mirroring the publish rules).
//  * Quality is never lowered to gain speed: draw-list culling is
//    area streaming (load radius by quality tier, full detail inside
//    it), matching docs/AREA_STREAMING.md.
//  * Voice is proximity-only inside the current lobby: peers from any
//    other lobby are rejected, subscribe/unsubscribe use the shipped
//    18 m / 22 m hysteresis, volume mirrors shared-types
//    proximityVolume. Media transport (WebRTC) is an interface the
//    platform implements; this layer owns state/policy only.
#include "gv/bounds.hpp"
#include "gv/gvpkg.hpp"
#include "gv/math.hpp"
#include "gv/physics.hpp"
#include "gv/renderer.hpp"
#include "gv/scene_loader.hpp"
#include "gv/systems.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gv::session {

// ------------------------------------------------------------------
// Protected character identity (exactly two, platform-owned).
// ------------------------------------------------------------------
enum class CharacterKind { Boy, Girl };
inline bool parseCharacterKind(std::string_view s, CharacterKind& out) {
  if (s == "boy") { out = CharacterKind::Boy; return true; }
  if (s == "girl") { out = CharacterKind::Girl; return true; }
  return false;
}
inline const char* characterName(CharacterKind k) {
  return k == CharacterKind::Boy ? "boy" : "girl";
}
// Bundled platform asset for the character (never from a package).
inline const char* characterAssetPath(CharacterKind k) {
  return k == CharacterKind::Boy ? "boy-rigged.gvchar"
                                 : "girl-rigged.gvchar";
}

// Mirror of PROTECTED_PACKAGE_PATHS (packages/shared-types): a package
// asset targeting these may never load, even if publish checks were
// bypassed. Case-insensitive substring, same as the TS rule.
inline bool isProtectedPackagePath(std::string_view path) {
  static constexpr std::string_view kProtected[] = {
      "character/", "characters/", "engine/", "protected/",
      "boy.glb", "girl.glb", "character-controller", "animation-library",
      ".gvchar",  // rigged-character container is platform-only
  };
  std::string lower(path);
  for (char& c : lower)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  for (std::string_view p : kProtected)
    if (lower.find(p) != std::string::npos) return true;
  return false;
}

// ------------------------------------------------------------------
// Package -> scene loading.
//   v2: .gvpkg container; entry scene = asset at the manifest entry
//       path (hint), else the asset of kind "scene", else scene.json.
//   v1: raw scene JSON bytes (what the backend serves today and the
//       Kotlin download manager caches as package.json).
// Hash/authenticity verification happens before this (download client
// vs server contentHash; .gvpkg trailer/section hashes in
// cloud_download.hpp). This layer re-checks structure + protected
// paths and fails closed with a reason.
// ------------------------------------------------------------------
enum class PackageFormat { None, V1SceneJson, V2Gvpkg };

struct PackageScene {
  bool ok = false;
  std::string error;
  PackageFormat format = PackageFormat::None;
  std::string entryScene;
  std::size_t assetCount = 0;
  std::string manifestJson;      // v2 only; empty for v1
  std::string declarationsJson;  // v2 only; empty for v1
  LoadedScene scene;
  std::string sceneJson;  // owned; declarations are scanned from it
};

inline PackageScene loadPackageScene(std::span<const std::uint8_t> bytes,
                                     std::string_view entrySceneHint) {
  PackageScene out;
  auto fail = [&](const char* why) { out.error = why; return out; };
  if (bytes.empty()) return fail("empty package");
  if (bytes.size() > gvpkg::kMaxContainerBytes)
    return fail("package over size limit");

  if (gvpkg::isNativePackage(bytes)) {
    gvpkg::Package pkg = gvpkg::parse(bytes);
    if (!pkg.ok) return fail(pkg.error.c_str());
    out.format = PackageFormat::V2Gvpkg;
    out.assetCount = pkg.assets.size();
    out.manifestJson = std::string(pkg.manifestJson());
    out.declarationsJson = std::string(pkg.declarationsJson());
    const gvpkg::Asset* entry = nullptr;
    for (const auto& a : pkg.assets) {
      if (isProtectedPackagePath(a.path))
        return fail("package contains a protected platform path");
      if (!entrySceneHint.empty() && a.path == entrySceneHint) entry = &a;
    }
    if (!entry)
      for (const auto& a : pkg.assets)
        if (a.kind == "scene") { entry = &a; break; }
    if (!entry)
      for (const auto& a : pkg.assets)
        if (a.path == "scene.json") { entry = &a; break; }
    if (!entry) return fail("entry scene asset not in package");
    std::span<const std::uint8_t> sceneBytes = pkg.assetBytes(*entry);
    if (sceneBytes.empty() || sceneBytes.size() > bounds::kMaxSceneBytes)
      return fail("entry scene size out of bounds");
    out.entryScene = entry->path;
    out.sceneJson.assign(reinterpret_cast<const char*>(sceneBytes.data()),
                         sceneBytes.size());
  } else {
    // v1: the payload itself is the scene JSON document.
    if (bytes.size() > bounds::kMaxSceneBytes)
      return fail("scene over size limit");
    out.format = PackageFormat::V1SceneJson;
    out.entryScene =
        entrySceneHint.empty() ? "scene.json" : std::string(entrySceneHint);
    out.sceneJson.assign(reinterpret_cast<const char*>(bytes.data()),
                         bytes.size());
  }

  out.scene = SceneLoader::load(out.sceneJson);
  if (!out.scene.ok) return fail("scene parse failed (not scene format 3d)");
  out.ok = true;
  return out;
}

// ------------------------------------------------------------------
// Declared runtime surface (scene.runtime): capabilities, HUD slots,
// input-action bindings, multiplayer. Parsed with bounded scans;
// unknown controls/kinds/anchors are dropped (publish validation is
// the strict gate; the host never invents behaviour for them).
// ------------------------------------------------------------------
struct HudElement {
  std::string id, kind, label, anchor, valuePath, maxPath, action, icon;
  std::string key;  // desktop key for kind=button (e.g. "F"); mobile shows touch button
  double valueConst = 0, maxConst = 0;
  bool valueIsConst = false, maxIsConst = false;
};
struct InputActionDecl {
  std::string id, control, trigger, label;
  std::string key;  // optional desktop key binding (same package)
};
struct RuntimeDecl {
  bool present = false;
  std::vector<std::string> capabilities;
  std::vector<HudElement> hud;
  std::vector<InputActionDecl> inputActions;
  // Optional developer character tuning (scene.runtime.character).
  // Absent = platform defaults exactly (walk 4.2, sprint 6, scale 1).
  float walkSpeed = 4.2f, sprintSpeed = 6.f, characterScale = 1.f;
  bool multiplayerEnabled = false;
  int maxPlayers = 1;  // developer-chosen, clamped 1..50, never hardcoded
  bool proximityVoice = false;
  float interestRadius = 262.f;
  bool hasCapability(std::string_view cap) const {
    return std::find(capabilities.begin(), capabilities.end(), cap) !=
           capabilities.end();
  }
};

namespace detail {
// Offset of `"key":` in o (colon required, so a string value equal to
// the key name never matches), or npos.
inline size_t jsonKeyAt(std::string_view o, std::string_view key) {
  std::string needle = "\"" + std::string(key) + "\"";
  for (size_t at = o.find(needle); at != std::string_view::npos;
       at = o.find(needle, at + 1)) {
    size_t colon = at + needle.size();
    while (colon < o.size() &&
           (o[colon] == ' ' || o[colon] == '\t' || o[colon] == '\n' ||
            o[colon] == '\r'))
      colon++;
    if (colon < o.size() && o[colon] == ':') return at;
  }
  return std::string_view::npos;
}
// Brace-matched substring for `"key": {...}` / `"key": [...]` inside
// `s` (first occurrence at any depth; callers pass the runtime object
// text so nested same-name keys outside it cannot leak in).
inline std::string_view jsonBlock(std::string_view s, std::string_view key,
                                  char open, char close) {
  size_t p = jsonKeyAt(s, key);
  if (p == std::string_view::npos) return {};
  size_t b = s.find(open, p + key.size() + 2);
  if (b == std::string_view::npos) return {};
  int depth = 0;
  bool inStr = false;
  for (size_t i = b; i < s.size(); i++) {
    char c = s[i];
    if (inStr) {
      if (c == '\\') i++;
      else if (c == '"') inStr = false;
      continue;
    }
    if (c == '"') inStr = true;
    else if (c == open) depth++;
    else if (c == close && --depth == 0) return s.substr(b, i - b + 1);
  }
  return {};
}
// Top-level `{...}` objects of a JSON array text, capped.
inline std::vector<std::string_view> jsonObjects(std::string_view arr,
                                                 std::size_t cap) {
  std::vector<std::string_view> out;
  int depth = 0;
  bool inStr = false;
  size_t start = std::string_view::npos;
  for (size_t i = 0; i < arr.size() && out.size() < cap; i++) {
    char c = arr[i];
    if (inStr) {
      if (c == '\\') i++;
      else if (c == '"') inStr = false;
      continue;
    }
    if (c == '"') inStr = true;
    else if (c == '{') {
      if (depth == 0) start = i;
      depth++;
    } else if (c == '}' && --depth == 0 && start != std::string_view::npos) {
      out.push_back(arr.substr(start, i - start + 1));
      start = std::string_view::npos;
    }
  }
  return out;
}

inline bool jsonStr(std::string_view o, std::string_view key,
                    std::string& out, std::size_t maxLen = 128) {
  std::string needle = "\"" + std::string(key) + "\"";
  size_t p = jsonKeyAt(o, key);
  if (p == std::string_view::npos) return false;
  size_t colon = o.find(':', p + needle.size());
  if (colon == std::string_view::npos) return false;
  size_t q1 = o.find('"', colon);
  if (q1 == std::string_view::npos) return false;
  for (size_t i = colon + 1; i < q1; i++)
    if (o[i] != ' ' && o[i] != '\t' && o[i] != '\n' && o[i] != '\r')
      return false;  // value is not a string
  out.clear();
  for (size_t i = q1 + 1; i < o.size() && o[i] != '"'; i++) {
    if (o[i] == '\\' && i + 1 < o.size()) i++;  // keep escaped char literal
    if (out.size() >= maxLen) break;
    auto c = static_cast<unsigned char>(o[i]);
    out += (c >= 0x20 && c < 0x7F) ? o[i] : '?';
  }
  return true;
}
inline bool jsonNum(std::string_view o, std::string_view key, double& out) {
  std::string needle = "\"" + std::string(key) + "\"";
  size_t p = jsonKeyAt(o, key);
  if (p == std::string_view::npos) return false;
  size_t colon = o.find(':', p + needle.size());
  if (colon == std::string_view::npos) return false;
  std::string tmp(o.substr(colon + 1, 48));
  char* e = nullptr;
  out = std::strtod(tmp.c_str(), &e);
  return e != tmp.c_str() && std::isfinite(out);
}
inline bool jsonBool(std::string_view o, std::string_view key, bool& out) {
  std::string needle = "\"" + std::string(key) + "\"";
  size_t p = jsonKeyAt(o, key);
  if (p == std::string_view::npos) return false;
  size_t colon = o.find(':', p + needle.size());
  if (colon == std::string_view::npos) return false;
  std::string_view rest = o.substr(colon + 1);
  size_t i = 0;
  while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t')) i++;
  if (rest.substr(i, 4) == "true") { out = true; return true; }
  if (rest.substr(i, 5) == "false") { out = false; return true; }
  return false;
}
inline bool oneOf(std::string_view v, std::initializer_list<const char*> xs) {
  for (const char* x : xs)
    if (v == x) return true;
  return false;
}
}  // namespace detail

inline RuntimeDecl parseRuntimeDecl(std::string_view sceneJson) {
  RuntimeDecl d;
  std::string_view rt = detail::jsonBlock(sceneJson, "runtime", '{', '}');
  if (rt.empty()) return d;
  d.present = true;

  std::string_view caps = detail::jsonBlock(rt, "capabilities", '[', ']');
  bool inStr = false;
  std::string cur;
  for (size_t i = 0; i < caps.size() && d.capabilities.size() < 64; i++) {
    char c = caps[i];
    if (inStr) {
      if (c == '"') {
        if (!cur.empty() && cur.size() <= 48) d.capabilities.push_back(cur);
        cur.clear();
        inStr = false;
      } else if (cur.size() < 64) {
        cur += c;
      }
    } else if (c == '"') {
      inStr = true;
    }
  }

  std::string_view hudBlock = detail::jsonBlock(rt, "hud", '{', '}');
  std::string_view elements =
      detail::jsonBlock(hudBlock, "elements", '[', ']');
  for (std::string_view o : detail::jsonObjects(elements, 32)) {
    HudElement el;
    if (!detail::jsonStr(o, "id", el.id, 64) || el.id.empty()) continue;
    if (!detail::jsonStr(o, "kind", el.kind, 16) ||
        !detail::oneOf(el.kind, {"bar", "chip", "counter", "text", "button"}))
      continue;
    // Default engine buttons are protected: a game can never
    // declare/replace/restyle them, only ADD extra buttons.
    if (detail::oneOf(el.id, {"jump","run","sit","lie","context",
        "joystick","camera","chat","mic","speaker","settings","exit"}))
      continue;
    detail::jsonStr(o, "label", el.label, 128);
    detail::jsonStr(o, "action", el.action, 64);
    detail::jsonStr(o, "icon", el.icon, 64);
    detail::jsonStr(o, "key", el.key, 16);
    if (!detail::jsonStr(o, "anchor", el.anchor, 24) ||
        !detail::oneOf(el.anchor, {"top-left", "top-center", "top-right",
                                   "bottom-left", "bottom-center",
                                   "bottom-right", "center"}))
      el.anchor = "top-center";
    if (!detail::jsonStr(o, "value", el.valuePath, 96)) {
      double v;
      if (detail::jsonNum(o, "value", v)) {
        el.valueIsConst = true;
        el.valueConst = v;
      }
    }
    if (!detail::jsonStr(o, "max", el.maxPath, 96)) {
      double v;
      if (detail::jsonNum(o, "max", v)) {
        el.maxIsConst = true;
        el.maxConst = v;
      }
    }
    d.hud.push_back(std::move(el));
  }

  std::string_view actions =
      detail::jsonBlock(rt, "inputActions", '[', ']');
  for (std::string_view o : detail::jsonObjects(actions, 32)) {
    InputActionDecl a;
    if (!detail::jsonStr(o, "id", a.id, 64) || a.id.empty()) continue;
    // Engine controls a game may attach behaviour to. It can never
    // remove/replace/restyle the engine behaviour itself.
    if (!detail::jsonStr(o, "control", a.control, 24) ||
        !detail::oneOf(a.control, {"jump", "run", "sit", "lie", "context",
                                   "joystick", "camera", "hud-button"}))
      continue;
    if (!detail::jsonStr(o, "trigger", a.trigger, 16) ||
        !detail::oneOf(a.trigger, {"pressed", "held", "released", "axis"}))
      a.trigger = "pressed";
    detail::jsonStr(o, "label", a.label, 64);
    detail::jsonStr(o, "key", a.key, 16);
    d.inputActions.push_back(std::move(a));
  }

  std::string_view ch = detail::jsonBlock(rt, "character", '{', '}');
  if (!ch.empty()) {
    double v;
    if (detail::jsonNum(ch, "walkSpeed", v))
      d.walkSpeed = bounds::clampFinite(float(v), 0.5f, 12.f, 4.2f);
    if (detail::jsonNum(ch, "sprintSpeed", v))
      d.sprintSpeed = bounds::clampFinite(float(v), d.walkSpeed, 20.f, 6.f);
    if (detail::jsonNum(ch, "scale", v))
      d.characterScale = bounds::clampFinite(float(v), 0.5f, 2.5f, 1.f);
  }
  if (d.sprintSpeed < d.walkSpeed) d.sprintSpeed = d.walkSpeed;
  std::string_view mp = detail::jsonBlock(rt, "multiplayer", '{', '}');
  if (!mp.empty()) {
    bool enabled = false;
    if (detail::jsonBool(mp, "enabled", enabled))
      d.multiplayerEnabled = enabled;
    double v;
    if (detail::jsonNum(mp, "maxPlayers", v))
      d.maxPlayers =
          std::clamp(static_cast<int>(v), 1, 50);  // developer-chosen 1..50
    bool voice = false;
    if (detail::jsonBool(mp, "proximityVoice", voice))
      d.proximityVoice = voice;
    else
      d.proximityVoice = d.multiplayerEnabled;  // shipped games: lobby voice
    if (detail::jsonNum(mp, "interestRadius", v) && v > 0)
      d.interestRadius =
          bounds::clampFinite(static_cast<float>(v), 8.f, 10000.f, 262.f);
  }
  return d;
}

// ------------------------------------------------------------------
// Engine controls. The platform HUD writes ControlState; the session
// derives pressed edges + protected behaviours (Run auto-run toggle,
// Sit/Lie exclusivity). Games only observe via declared inputActions.
// ------------------------------------------------------------------
struct ControlState {
  float joystickX = 0, joystickY = 0;  // -1..1, Y up = forward
  float cameraDX = 0, cameraDY = 0;    // drag delta this frame (normalised)
  bool jump = false, run = false, sit = false, lie = false;
  bool context = false;
  bool sprint = false;  // held sprint (desktop Shift / gamepad stick-click)
};

// ------------------------------------------------------------------
// Platform input abstraction (Roblox-style): ONE game package, the
// host picks the control surface. Mobile = fixed touch buttons +
// joystick. Desktop = keyboard/mouse, NO touch buttons (developer
// extra buttons fire from their declared "key" instead). Gamepad =
// sticks/buttons, no touch buttons. Default engine controls are
// protected on every platform; developers only ADD extra buttons.
// ------------------------------------------------------------------
enum class InputPlatform { Touch, KeyboardMouse, Gamepad };
struct PlatformInputProfile {
  InputPlatform platform;
  bool showTouchControls;    // joystick + fixed default buttons
  bool showExtraTouchButtons;
  bool useKeyboardMouse;
  bool useGamepad;
};
constexpr PlatformInputProfile profileFor(InputPlatform p) {
  switch (p) {
    case InputPlatform::Touch: return {p, true, true, false, false};
    case InputPlatform::KeyboardMouse: return {p, false, false, true, false};
    case InputPlatform::Gamepad: return {p, false, false, false, true};
  }
  return {InputPlatform::Touch, true, true, false, false};
}
// Desktop keyboard/mouse state -> the same ControlState the touch
// HUD writes, so session/game logic never branches on platform.
struct KeyMouseState {
  bool forward=false, back=false, left=false, right=false;
  bool jump=false, sprint=false, sit=false, lie=false, context=false;
  float mouseDX=0, mouseDY=0;  // drag delta this frame (normalised)
};
inline ControlState controlsFromKeyMouse(const KeyMouseState& k) {
  ControlState c;
  c.joystickX = (k.right?1.f:0.f) - (k.left?1.f:0.f);
  c.joystickY = (k.forward?1.f:0.f) - (k.back?1.f:0.f);
  const float m = std::hypot(c.joystickX, c.joystickY);
  if (m > 1.f) { c.joystickX/=m; c.joystickY/=m; }
  // Full keyboard push = walk; Shift held = sprint (not auto-run toggle).
  if (!k.sprint && m > 0.f) { c.joystickX*=0.8f; c.joystickY*=0.8f; }
  c.cameraDX=k.mouseDX; c.cameraDY=k.mouseDY;
  c.jump=k.jump; c.sprint=k.sprint; c.sit=k.sit; c.lie=k.lie;
  c.context=k.context;
  return c;
}

enum class Pose { Idle, Walk, Run, Jump, Sit, Lie, Crawl };
inline const char* poseName(Pose p) {
  switch (p) {
    case Pose::Idle: return "idle";
    case Pose::Walk: return "walk";
    case Pose::Run: return "run";
    case Pose::Jump: return "jump";  // NEW procedural jump (gvchar)
    case Pose::Sit: return "sit";
    case Pose::Lie: return "prone";
    case Pose::Crawl: return "crawl";
  }
  return "idle";
}

// NEW procedural jump animation state (owner order 2026-12-18:
// old jump blend discarded). Phases: takeoff -> rise -> apex ->
// fall -> land, driven by real vertical velocity + timers.
struct JumpAnim {
  float vy = 0;        // vertical velocity m/s
  float airTime = 0;   // seconds airborne
  float landTime = 9;  // seconds since landing (9 = none)
  float landSpeed = 0; // downward speed at touchdown
  bool airborne = false;
};

struct QualitySettings {
  // Never auto-lowered: tiers only change streaming radii, detail
  // inside the radius is always full (docs/AREA_STREAMING.md).
  enum class Tier { Low, Medium, High, Ultra } tier = Tier::High;
  float loadRadius() const {
    switch (tier) {
      case Tier::Low: return 200.f;
      case Tier::Medium: return 300.f;
      case Tier::High: return 400.f;
      case Tier::Ultra: return 500.f;
    }
    return 400.f;
  }
  float unloadRadius() const { return loadRadius() + 96.f; }
};

struct DrawBoxItem {
  Vec3 center, size;
  Color color;
  float rotY = 0;
  bool platform = false;
  std::string texture;  // declared texture name (opaque to the app)
  std::string type;     // declared object type (renderer design)
  Color paint{255,255,255,255}, accent{255,255,255,255}, color2{255,255,255,255};
  bool hasPaint=false, hasAccent=false, hasColor2=false;
  std::string sign;
  std::vector<Color> goods;
  std::vector<ScenePart> parts;  // game-declared composite design
};
struct DrawList {
  std::vector<DrawBoxItem> boxes;  // nearest-first (streaming order)
  std::size_t totalBoxes = 0;
  std::size_t culledByArea = 0;
};

// ------------------------------------------------------------------
// One running game session (single local player; remote players are
// replicated state owned by the multiplayer layer, not simulated
// here). Fixed-step friendly: call tick() with frame dt, it clamps.
// ------------------------------------------------------------------
class GameSession {
 public:
  bool start(PackageScene package, CharacterKind kind) {
    if (!package.ok) return false;
    package_ = std::move(package);
    kind_ = kind;
    decl_ = parseRuntimeDecl(package_.sceneJson);
    solids_ = SceneLoader::solids(package_.scene);
    respawnPoint_ = package_.scene.spawn;
    character_ = Character{};
    character_.half *= decl_.characterScale;
    character_.height *= decl_.characterScale;
    character_.pos = respawnPoint_;
    character_.vel = {};
    character_.grounded = false;
    // Depenetrate spawn: if the declared spawn overlaps a solid,
    // lift straight up (never sideways-eject through a wall).
    for (int lift = 0; lift < 60; lift++) {
      bool overlap = false;
      for (const auto& solid : solids_)
        if (character_.aabb().overlaps(solid)) { overlap = true; break; }
      if (!overlap) break;
      character_.pos.y += 0.05f;
    }
    camera_ = OrbitCamera{};
    camera_.target = headTarget();
    pose_ = prevPose_ = Pose::Idle;
    poseTime_ = 0;
    animClock_ = 0;
    speed_ = 0;
    autoRun_ = false;
    sitting_ = lying_ = false;
    prev_ = ControlState{};
    respawns_ = 0;
    elapsed_ = 0;
    started_ = true;
    return true;
  }
  void stop() { started_ = false; }
  // Host/kernel-requested teleport (declared instruction effect).
  // Position is clamped to declared world bounds; velocity cleared.
  void teleport(Vec3 pos) {
    if (!started_ || !pos.isFinite()) return;
    character_.pos = pos.sanitized(bounds::kMaxCoord);
    if (package_.scene.hasBounds) {
      character_.pos.x = bounds::clampFinite(
          character_.pos.x, package_.scene.minX, package_.scene.maxX,
          character_.pos.x);
      character_.pos.z = bounds::clampFinite(
          character_.pos.z, package_.scene.minZ, package_.scene.maxZ,
          character_.pos.z);
    }
    character_.vel = {};
    character_.grounded = false;
  }
  bool started() const { return started_; }
  CharacterKind characterKind() const { return kind_; }
  const PackageScene& package() const { return package_; }
  const RuntimeDecl& decl() const { return decl_; }
  const Vec3& playerPos() const { return character_.pos; }
  const Vec3& playerVel() const { return character_.vel; }
  bool grounded() const { return character_.grounded; }
  float facingYaw() const { return facingYaw_; }
  Pose pose() const { return pose_; }
  Pose prevPose() const { return prevPose_; }
  // 0..1 crossfade into pose() (renderer pose sampling).
  float poseBlend() const {
    return std::min(1.f, float(poseTime_ / 0.18));
  }
  double poseTime() const { return poseTime_; }
  // Animation clock matched to ground speed (Capacitor gvAnimRate):
  // walk 4.2 m/s -> rate 3.37, sprint 6 -> 3.90 capped, idle 0.60.
  // Clip time scales live in gvchar (walk x0.97, run x0.52, ...),
  // so stride length matches ground speed: no foot-slide.
  double animTime() const { return animClock_; }
  float speed() const { return speed_; }
  const JumpAnim& jumpAnim() const { return jumpAnim_; }
  bool autoRun() const { return autoRun_; }
  bool sitting() const { return sitting_; }
  bool lying() const { return lying_; }
  int respawns() const { return respawns_; }
  double elapsed() const { return elapsed_; }
  const OrbitCamera& camera() const { return camera_; }

  // Settings (platform-owned, never game-declared).
  void setCameraZoomPercent(float p) { camera_.setZoomPercent(p); }
  void setCameraSensitivity(float s) {
    sensitivity_ = bounds::clampFinite(s, 0.1f, 4.f, 1.f);
  }
  void setCameraFollow(bool on) { follow_ = on; }  // default OFF (owner rule)
  void setInvertCamera(bool on) { invertCamera_ = on; }
  void setQuality(QualitySettings q) { quality_ = q; }
  const QualitySettings& quality() const { return quality_; }

  // Declared input actions whose trigger fired this tick (ids only;
  // executing their instruction lists is the runtime kernel's job).
  const std::vector<std::string>& firedActions() const { return fired_; }
  float characterScale() const { return decl_.characterScale; }
  // Extra declared HUD button pressed (host touch). Only ids the
  // game declared as kind=button are accepted; default engine
  // buttons never route through here.
  void pressHudButton(const std::string& id) {
    for (const auto& el : decl_.hud)
      if (el.kind == "button" && el.id == id) {
        pendingButtons_.push_back(el.action.empty() ? el.id : el.action);
        return;
      }
  }

  // Desktop: developer extra button fired by its declared key.
  // Returns true when a declared button/action matched.
  bool pressHudButtonByKey(const std::string& key) {
    if (key.empty()) return false;
    for (const auto& el : decl_.hud)
      if (el.kind == "button" && el.key == key) {
        pendingButtons_.push_back(el.action.empty() ? el.id : el.action);
        return true;
      }
    for (const auto& a : decl_.inputActions)
      if (!a.key.empty() && a.key == key) {
        pendingButtons_.push_back(a.id);
        return true;
      }
    return false;
  }
  // HUD elements visible on a platform: desktop/gamepad hide touch
  // buttons (key/gamepad fires them), everything else identical.
  std::vector<HudElement> hudForPlatform(InputPlatform p) const {
    auto prof = profileFor(p);
    std::vector<HudElement> out;
    for (const auto& el : decl_.hud)
      if (el.kind != "button" || prof.showExtraTouchButtons) out.push_back(el);
    return out;
  }

  void tick(const ControlState& in, float dt) {
    if (!started_) return;
    dt = bounds::sanitizeDt(dt, 1.f / 20.f);
    if (dt <= 0.f) return;
    elapsed_ += dt;
    fired_.clear();
    for (auto& b : pendingButtons_) fired_.push_back(b);
    pendingButtons_.clear();

    ControlState c = in;
    c.joystickX = bounds::clampFinite(c.joystickX, -1.f, 1.f, 0.f);
    c.joystickY = bounds::clampFinite(c.joystickY, -1.f, 1.f, 0.f);
    const float joyMag = std::hypot(c.joystickX, c.joystickY);
    const bool jumpPressed = c.jump && !prev_.jump;
    const bool runPressed = c.run && !prev_.run;
    const bool sitPressed = c.sit && !prev_.sit;
    const bool liePressed = c.lie && !prev_.lie;
    const bool contextPressed = c.context && !prev_.context;

    // Protected Run rule: click starts continuous auto-run; it stops
    // only on Run again, joystick pull, Sit, or Lie.
    if (runPressed) autoRun_ = !autoRun_;
    if (joyMag > 0.2f) autoRun_ = false;
    if (sitPressed) {
      sitting_ = !sitting_;
      if (sitting_) { lying_ = false; autoRun_ = false; }
    }
    if (liePressed) {
      lying_ = !lying_;
      if (lying_) { sitting_ = false; autoRun_ = false; }
    }
    if (jumpPressed && (sitting_ || lying_)) sitting_ = lying_ = false;
    if (joyMag > 0.2f && sitting_) sitting_ = false;
    // Lying + joystick = crawl (prone movement), still engine-paced.

    for (const auto& a : decl_.inputActions) {
      bool fire = false;
      if (a.trigger == "pressed")
        fire = (a.control == "jump" && jumpPressed) ||
               (a.control == "run" && runPressed) ||
               (a.control == "sit" && sitPressed) ||
               (a.control == "lie" && liePressed) ||
               (a.control == "context" && contextPressed);
      else if (a.trigger == "held")
        fire = (a.control == "jump" && c.jump) ||
               (a.control == "run" && (c.run || autoRun_)) ||
               (a.control == "sit" && sitting_) ||
               (a.control == "lie" && lying_) ||
               (a.control == "context" && c.context);
      else if (a.trigger == "released")
        fire = (a.control == "jump" && !c.jump && prev_.jump) ||
               (a.control == "run" && !c.run && prev_.run) ||
               (a.control == "sit" && !c.sit && prev_.sit) ||
               (a.control == "lie" && !c.lie && prev_.lie) ||
               (a.control == "context" && !c.context && prev_.context);
      else if (a.trigger == "axis")
        fire = (a.control == "joystick" && joyMag > 0.05f) ||
               (a.control == "camera" &&
                (std::fabs(c.cameraDX) > 0.f || std::fabs(c.cameraDY) > 0.f));
      if (fire) fired_.push_back(a.id);
    }

    // Camera drag (works while airborne too).
    // Owner/Capacitor convention: drag right turns camera right
    // (old app: cam.yaw -= dx). Invert setting flips both axes.
    const float inv = invertCamera_ ? -1.f : 1.f;
    camera_.yaw -= bounds::clampFinite(c.cameraDX, -1.f, 1.f, 0.f) *
                   3.2f * sensitivity_ * inv;
    camera_.pitch = bounds::clampFinite(
        camera_.pitch +
            bounds::clampFinite(c.cameraDY, -1.f, 1.f, 0.f) * 2.2f *
                sensitivity_ * inv,
        -0.35f, 1.25f, camera_.pitch);

    // Wish direction is camera-relative; auto-run drives forward.
    Vec3 fwd = camera_.forward();
    Vec3 right{-fwd.z, 0, fwd.x};
    Vec3 wish{};
    bool sprint = false;
    if (sitting_) {
      wish = {};
    } else if (autoRun_) {
      wish = fwd;
      sprint = true;
    } else if (joyMag > 0.05f) {
      wish = fwd * c.joystickY + right * c.joystickX;
      sprint = joyMag > 0.92f || c.sprint;  // full-push / Shift
      if (lying_) {  // crawl: same direction, walk pace cap via magnitude
        float m = std::min(wish.length(), 0.35f);
        wish = wish.normalized() * m;
        sprint = false;
      }
    }
    if (wish.length() > 0.01f)
      facingYaw_ = std::atan2(wish.x, wish.z);

    const bool wasGrounded = character_.grounded;
    const float prevVy = character_.vel.y;
    const float groundY = package_.scene.voidY - 100.f;
    CharacterController::step(character_, wish, sprint,
                              jumpPressed && !sitting_, dt, solids_,
                              groundY, decl_.walkSpeed, decl_.sprintSpeed);

    // World bounds clamp (declared; never a game concept).
    if (package_.scene.hasBounds) {
      character_.pos.x = bounds::clampFinite(
          character_.pos.x, package_.scene.minX, package_.scene.maxX,
          character_.pos.x);
      character_.pos.z = bounds::clampFinite(
          character_.pos.z, package_.scene.minZ, package_.scene.maxZ,
          character_.pos.z);
    }
    // Fall out of the world -> respawn (spawn, or last checkpoint the
    // player stood near; checkpoints are scene declarations).
    if (character_.pos.y < package_.scene.voidY) {
      character_.pos = respawnPoint_;
      character_.vel = {};
      character_.grounded = false;
      autoRun_ = false;
      respawns_++;
    } else if (character_.grounded) {
      for (Vec3 cp : package_.scene.checkpoints) {
        Vec3 d = character_.pos + Vec3{-cp.x, -cp.y, -cp.z};
        if (std::hypot(d.x, d.z) < 3.f && std::fabs(d.y) < 3.f)
          respawnPoint_ = cp;
      }
    }

    // Jump phase tracking for the procedural animation.
    jumpAnim_.vy = character_.vel.y;
    jumpAnim_.airborne = !character_.grounded;
    if (!character_.grounded) {
      if (wasGrounded) jumpAnim_.airTime = 0;  // takeoff
      jumpAnim_.airTime += dt;
      jumpAnim_.landTime = 9;
    } else {
      if (!wasGrounded && jumpAnim_.airTime > 0.05f) {
        jumpAnim_.landTime = 0;  // touchdown
        jumpAnim_.landSpeed = std::fabs(prevVy);
      } else if (jumpAnim_.landTime < 9) {
        jumpAnim_.landTime += dt;
      }
      jumpAnim_.airTime = 0;
    }
    const float speed = std::hypot(character_.vel.x, character_.vel.z);
    speed_ = speed;
    {
      float rate;
      if (lying_ && speed > 0.1f) rate = 1.25f;       // crawl
      else if (sitting_ && speed > 0.1f) rate = 1.6f;  // crouch-walk
      else rate = std::min(3.9f, 0.6f + speed * 0.66f);
      animClock_ += dt * rate;
    }
    Pose nextPose = (!character_.grounded || jumpAnim_.landTime < 0.24f)
                ? Pose::Jump  // airborne + landing absorb: jump anim only
                : sitting_ ? Pose::Sit
                : lying_ ? (speed > 0.2f ? Pose::Crawl : Pose::Lie)
                : speed > 5.f ? Pose::Run
                : speed > 0.2f ? Pose::Walk
                               : Pose::Idle;
    if (nextPose != pose_) { prevPose_ = pose_; pose_ = nextPose; poseTime_ = 0; }
    else poseTime_ += dt;

    // Camera target: snap by default; gradual follow only if the
    // player enabled it in settings (owner rule: default OFF).
    Vec3 want = headTarget();
    if (follow_) {
      float k = std::min(1.f, dt * 2.5f);  // very gradual
      camera_.target = camera_.target + (want + Vec3{-camera_.target.x,
                                                     -camera_.target.y,
                                                     -camera_.target.z}) *
                                            k;
    } else {
      camera_.target = want;
    }
    prev_ = c;
  }

  // Area-streamed draw list: every platform/object within the quality
  // load radius of the player, nearest first, full detail. Boxes
  // beyond it are culled (and counted), never quality-reduced.
  DrawList drawList() const {
    DrawList out;
    if (!started_) return out;
    const float radius = quality_.loadRadius();
    auto consider = [&](const SceneObject& o, bool platform) {
      out.totalBoxes++;
      Vec3 d = o.pos + Vec3{-character_.pos.x, -character_.pos.y,
                            -character_.pos.z};
      float dist = std::hypot(d.x, d.z);
      float reach = 0.5f * std::hypot(o.size.x, o.size.z);
      if (dist - reach > radius) {
        out.culledByArea++;
        return;
      }
      DrawBoxItem item{o.pos, o.size, o.color, o.rotY, platform, o.texture};
      item.type=o.type; item.paint=o.paint; item.accent=o.accent;
      item.color2=o.color2; item.hasPaint=o.hasPaint;
      item.hasAccent=o.hasAccent; item.hasColor2=o.hasColor2;
      item.sign=o.sign; item.goods=o.goods; item.parts=o.parts;
      out.boxes.push_back(std::move(item));
    };
    for (const auto& p : package_.scene.platforms) consider(p, true);
    for (const auto& o : package_.scene.objects) consider(o, false);
    std::sort(out.boxes.begin(), out.boxes.end(),
              [&](const DrawBoxItem& a, const DrawBoxItem& b) {
                auto d2 = [&](const DrawBoxItem& i) {
                  float dx = i.center.x - character_.pos.x;
                  float dz = i.center.z - character_.pos.z;
                  return dx * dx + dz * dz;
                };
                return d2(a) < d2(b);
              });
    return out;
  }

  // Resident draw list: load as much of the map as the device
  // memory budget allows, ONCE. No streaming churn: the caller
  // builds this mesh a single time and keeps it in RAM/GPU; it is
  // only rebuilt if the map did not fit and the player leaves the
  // resident area. Nearest objects first, full detail always --
  // the budget only decides how much map is resident, never
  // quality. Estimate is conservative (4 KiB per composite part:
  // packed vertices + indices + batch overhead).
  DrawList drawListResident(std::size_t budgetBytes) const {
    DrawList out;
    if (!started_) return out;
    std::vector<DrawBoxItem> all;
    auto add = [&](const SceneObject& o, bool platform) {
      out.totalBoxes++;
      DrawBoxItem item{o.pos, o.size, o.color, o.rotY, platform, o.texture};
      item.type=o.type; item.paint=o.paint; item.accent=o.accent;
      item.color2=o.color2; item.hasPaint=o.hasPaint;
      item.hasAccent=o.hasAccent; item.hasColor2=o.hasColor2;
      item.sign=o.sign; item.goods=o.goods; item.parts=o.parts;
      all.push_back(std::move(item));
    };
    for (const auto& pl : package_.scene.platforms) add(pl, true);
    for (const auto& o : package_.scene.objects) add(o, false);
    std::sort(all.begin(), all.end(),
              [&](const DrawBoxItem& a, const DrawBoxItem& b) {
                auto d2 = [&](const DrawBoxItem& i) {
                  float dx = i.center.x - character_.pos.x;
                  float dz = i.center.z - character_.pos.z;
                  return dx * dx + dz * dz;
                };
                return d2(a) < d2(b);
              });
    std::size_t used = 0;
    for (auto& item : all) {
      std::size_t est = (item.parts.empty() ? 1 : item.parts.size()) * 4096;
      if (!out.boxes.empty() && used + est > budgetBytes) {
        out.culledByArea++;
        continue;
      }
      used += est;
      out.boxes.push_back(std::move(item));
    }
    return out;
  }
  // Farthest scene object from spawn: far-plane sizing so the
  // whole resident map can render.
  float sceneExtentRadius() const {
    float r = quality_.loadRadius();
    auto consider = [&](const SceneObject& o) {
      float d = std::hypot(o.pos.x - package_.scene.spawn.x,
                           o.pos.z - package_.scene.spawn.z);
      r = std::max(r, d + 0.5f * std::hypot(o.size.x, o.size.z));
    };
    for (const auto& pl : package_.scene.platforms) consider(pl);
    for (const auto& o : package_.scene.objects) consider(o);
    return r;
  }

  // Generic HUD value resolution. `vars` is supplied by the runtime
  // kernel (declared game state); player.* comes from this session.
  // Unknown paths resolve to 0 -- never invented game meaning.
  double hudValue(const HudElement& el,
                  const std::map<std::string, double>& vars) const {
    if (el.valueIsConst) return el.valueConst;
    return resolvePath(el.valuePath, vars);
  }
  double hudMax(const HudElement& el,
                const std::map<std::string, double>& vars) const {
    if (el.maxIsConst) return el.maxConst;
    if (!el.maxPath.empty()) return resolvePath(el.maxPath, vars);
    return 0;
  }
  double resolvePath(const std::string& path,
                     const std::map<std::string, double>& vars) const {
    if (path == "player.x") return character_.pos.x;
    if (path == "player.y") return character_.pos.y;
    if (path == "player.z") return character_.pos.z;
    if (path == "player.speed")
      return std::hypot(character_.vel.x, character_.vel.z);
    if (path == "player.alive") return 1;
    // Kernel-supplied player stats (health/stamina) ride in vars.
    if (path.rfind("player.", 0) == 0) {
      auto it = vars.find(path);
      return it == vars.end() ? 0 : it->second;
    }
    if (path.rfind("vars.", 0) == 0) {
      auto it = vars.find(path.substr(5));
      return it == vars.end() ? 0 : it->second;
    }
    auto it = vars.find(path);
    return it == vars.end() ? 0 : it->second;
  }

  std::string statusLine() const {
    if (!started_) return "session: not started";
    char buf[320];
    std::snprintf(
        buf, sizeof(buf),
        "session: %s scene '%s' (%s, %zu platforms, %zu objects, "
        "%zu solids) %s at %.1f,%.1f,%.1f pose=%s respawns=%d",
        package_.format == PackageFormat::V2Gvpkg ? "gvpkg-v2" : "v1-json",
        package_.scene.name.c_str(), package_.entryScene.c_str(),
        package_.scene.platforms.size(), package_.scene.objects.size(),
        solids_.size(), characterName(kind_), character_.pos.x,
        character_.pos.y, character_.pos.z, poseName(pose_), respawns_);
    return buf;
  }

 private:
  Vec3 headTarget() const {
    return character_.pos + Vec3{0, 1.6f, 0};
  }
  bool started_ = false;
  PackageScene package_;
  RuntimeDecl decl_;
  std::vector<AABB> solids_;
  CharacterKind kind_ = CharacterKind::Boy;
  Character character_;
  Vec3 respawnPoint_{0, 1, 0};
  OrbitCamera camera_;
  QualitySettings quality_;
  float sensitivity_ = 1.f;
  bool invertCamera_ = false;
  bool follow_ = false;
  float facingYaw_ = 0;
  Pose pose_ = Pose::Idle;
  Pose prevPose_ = Pose::Idle;
  double poseTime_ = 0;
  double animClock_ = 0;
  float speed_ = 0;
  JumpAnim jumpAnim_{};
  bool autoRun_ = false, sitting_ = false, lying_ = false;
  ControlState prev_{};
  std::vector<std::string> fired_, pendingButtons_;
  int respawns_ = 0;
  double elapsed_ = 0;
};

// ------------------------------------------------------------------
// Proximity voice: state + policy. Transport (WebRTC mesh today,
// SFU/TURN later) and signaling (backend /api/voice/*) are platform
// interfaces; nothing here opens a microphone or a socket.
// ------------------------------------------------------------------
inline float proximityVolume(float distance) {
  if (!std::isfinite(distance) || distance > 20.f) return 0.f;
  if (distance <= 5.f) return 1.f;
  if (distance <= 10.f) return 0.7f;
  if (distance <= 15.f) return 0.4f;
  return 0.15f;
}
inline constexpr float kVoiceSubscribeDistance = 18.f;
inline constexpr float kVoiceUnsubscribeDistance = 22.f;

struct VoicePeer {
  std::string userId;
  float distance = 0;
  float volume = 0;      // after speaker mute
  bool subscribed = false;
};

class VoiceSession {
 public:
  enum class State { Idle, Joining, Joined, Leaving };
  // Platform transport hooks. Implementations must be honest: if no
  // WebRTC stack is bundled, available() is false and join() fails
  // closed instead of pretending to be in voice.
  struct Transport {
    virtual ~Transport() = default;
    virtual bool available() const = 0;
    virtual bool join(const std::string& gameId,
                      const std::string& lobbyId) = 0;
    virtual void leave() = 0;
    virtual void setMicMuted(bool muted) = 0;
    virtual void setPeerVolume(const std::string& userId, float v) = 0;
    virtual void dropPeer(const std::string& userId) = 0;
  };

  void setTransport(Transport* t) { transport_ = t; }
  void setEnabled(bool on) {  // settings toggle
    enabled_ = on;
    if (!on) leave();
  }
  bool enabled() const { return enabled_; }
  State state() const { return state_; }
  bool joined() const { return state_ == State::Joined; }
  bool muted() const { return muted_; }  // mic starts muted, always
  bool speakerMuted() const { return speakerMuted_; }
  const std::string& lobbyId() const { return lobbyId_; }
  const std::map<std::string, VoicePeer>& peers() const { return peers_; }

  // Join voice for exactly this game+lobby. Switching lobby leaves
  // the old one first (voice never leaks across lobbies).
  bool join(const std::string& gameId, const std::string& lobbyId,
             bool micPermissionGranted) {
    if (!enabled_ || gameId.empty() || lobbyId.empty()) return false;
    if (!micPermissionGranted) return false;  // ask first, never assume
    if (!transport_ || !transport_->available()) return false;
    if (joined() && gameId_ == gameId && lobbyId_ == lobbyId) return true;
    leave();
    state_ = State::Joining;
    if (!transport_->join(gameId, lobbyId)) {
      state_ = State::Idle;
      return false;
    }
    gameId_ = gameId;
    lobbyId_ = lobbyId;
    muted_ = true;
    transport_->setMicMuted(true);
    state_ = State::Joined;
    return true;
  }
  void leave() {
    if (state_ == State::Idle) return;
    state_ = State::Leaving;
    if (transport_) transport_->leave();
    peers_.clear();
    gameId_.clear();
    lobbyId_.clear();
    muted_ = true;
    state_ = State::Idle;
  }
  bool setMuted(bool muted) {
    if (!joined()) return false;
    muted_ = muted;
    if (transport_) transport_->setMicMuted(muted);
    return true;
  }
  void setSpeakerMuted(bool muted) {
    speakerMuted_ = muted;
    applyVolumes();
  }
  // Presence update from the signaling layer. Updates naming another
  // lobby are rejected wholesale (proximity voice is lobby-only).
  bool updatePeers(const std::string& lobbyId,
                   const std::vector<VoicePeer>& nearby) {
    if (!joined() || lobbyId != lobbyId_) return false;
    std::map<std::string, VoicePeer> next;
    for (const auto& p : nearby) {
      if (p.userId.empty() || p.userId.size() > 128) continue;
      if (!std::isfinite(p.distance) || p.distance < 0) continue;
      auto old = peers_.find(p.userId);
      bool was = old != peers_.end() && old->second.subscribed;
      bool sub = was ? p.distance <= kVoiceUnsubscribeDistance
                     : p.distance <= kVoiceSubscribeDistance;
      if (!sub) {
        if (was && transport_) transport_->dropPeer(p.userId);
        continue;
      }
      VoicePeer peer = p;
      peer.subscribed = true;
      peer.volume = speakerMuted_ ? 0.f : proximityVolume(p.distance);
      next[p.userId] = peer;
      if (transport_) transport_->setPeerVolume(p.userId, peer.volume);
    }
    for (const auto& [id, peer] : peers_)
      if (peer.subscribed && !next.count(id) && transport_)
        transport_->dropPeer(id);  // left lobby / stale presence
    peers_ = std::move(next);
    return true;
  }
  std::string statusLine() const {
    char buf[192];
    const char* s = state_ == State::Joined    ? "joined"
                    : state_ == State::Joining ? "joining"
                    : state_ == State::Leaving ? "leaving"
                                               : "idle";
    std::snprintf(buf, sizeof(buf),
                  "voice: %s%s lobby=%s peers=%zu mic=%s speaker=%s", s,
                  transport_ && transport_->available()
                      ? ""
                      : " (no transport bundled)",
                  lobbyId_.empty() ? "-" : lobbyId_.c_str(), peers_.size(),
                  muted_ ? "muted" : "live",
                  speakerMuted_ ? "muted" : "on");
    return buf;
  }

 private:
  void applyVolumes() {
    for (auto& [id, peer] : peers_) {
      peer.volume = speakerMuted_ ? 0.f : proximityVolume(peer.distance);
      if (transport_) transport_->setPeerVolume(id, peer.volume);
    }
  }
  Transport* transport_ = nullptr;
  bool enabled_ = true;
  State state_ = State::Idle;
  std::string gameId_, lobbyId_;
  bool muted_ = true, speakerMuted_ = false;
  std::map<std::string, VoicePeer> peers_;
};

}  // namespace gv::session
