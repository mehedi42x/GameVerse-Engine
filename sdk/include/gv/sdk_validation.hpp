#pragma once
// SDK capability + argument validation (Security Phase 6, Tasks 045-052).
// The host bridge MUST validate every developer-script call with these
// helpers before acting: capability declared, exact host-function name,
// bounded/typed arguments. Deny by default; unknown anything is denied.
#include <cmath>
#include <cstdint>
#include <string_view>
#include "gv/sdk.hpp"

namespace gv::sdk {

// Every capability bit that exists in ABI v1. A declared mask carrying
// any other bit is forged/future and must be rejected, not ignored.
inline constexpr std::uint32_t kAllCapabilities =
    bits(Capability::Message) | bits(Capability::Score) |
    bits(Capability::Health) | bits(Capability::Teleport) |
    bits(Capability::QueryPlayer) | bits(Capability::Sound) |
    bits(Capability::Objects) | bits(Capability::Npc) |
    bits(Capability::Quest) | bits(Capability::Inventory) |
    bits(Capability::Shop) | bits(Capability::Farming) |
    bits(Capability::Ui) | bits(Capability::Multiplayer) |
    bits(Capability::Save) | bits(Capability::Economy);

constexpr bool validCapabilityMask(std::uint32_t mask) {
  return (mask & ~kAllCapabilities) == 0;
}
constexpr bool hasCapability(std::uint32_t mask, Capability c) {
  return (mask & bits(c)) == bits(c);
}

// Canonical host-function table: EXACT names only. Prefix matching is a
// sandbox escape (economy_mint_gvcoin, npc_admin, save_wipe_all would
// pass an economy_/npc_/save_ prefix check), so it is never used here.
// Keep in sync with the declarations in sdk.hpp (test enforces count).
struct HostFunction {
  const char* name;
  Capability capability;
};
inline constexpr HostFunction kHostFunctions[] = {
    {"message", Capability::Message},
    {"score", Capability::Score},
    {"add_score", Capability::Score},
    {"collected_count", Capability::Score},
    {"lives", Capability::Health},
    {"heal", Capability::Health},
    {"damage", Capability::Health},
    {"win", Capability::Health},
    {"lose", Capability::Health},
    {"teleport", Capability::Teleport},
    {"player_position", Capability::QueryPlayer},
    {"time_seconds", Capability::QueryPlayer},
    {"random_int", Capability::QueryPlayer},
    {"play_sound", Capability::Sound},
    {"spawn_object", Capability::Objects},
    {"destroy_object", Capability::Objects},
    {"set_object_position", Capability::Objects},
    {"npc_set_state", Capability::Npc},
    {"npc_say", Capability::Npc},
    {"quest_start", Capability::Quest},
    {"quest_complete", Capability::Quest},
    {"inventory_count", Capability::Inventory},
    {"inventory_add", Capability::Inventory},
    {"inventory_remove", Capability::Inventory},
    {"shop_open", Capability::Shop},
    {"farm_plant", Capability::Farming},
    {"farm_harvest", Capability::Farming},
    {"ui_show_message", Capability::Ui},
    {"ui_set_hud_text", Capability::Ui},
    {"room_player_count", Capability::Multiplayer},
    {"room_broadcast_event", Capability::Multiplayer},
    {"save_set_int", Capability::Save},
    {"save_get_int", Capability::Save},
    {"economy_spend_gcoin", Capability::Economy},
    {"economy_gcoin_balance", Capability::Economy},
};
inline constexpr std::size_t kHostFunctionCount =
    sizeof(kHostFunctions) / sizeof(kHostFunctions[0]);

inline const HostFunction* findHostFunction(std::string_view name) {
  for (const auto& f : kHostFunctions)
    if (name == f.name) return &f;
  return nullptr;  // unknown -> denied
}
// Required capability bits for an import name; 0 = unknown/denied.
inline std::uint32_t requiredCapabilityFor(std::string_view name) {
  const HostFunction* f = findHostFunction(name);
  return f ? bits(f->capability) : 0;
}
// Full gate for one host call: known function + capability declared.
inline bool authorizeCall(std::uint32_t declared_mask, std::string_view name) {
  return validCapabilityMask(declared_mask) &&
         (declared_mask & requiredCapabilityFor(name)) ==
             requiredCapabilityFor(name) &&
         requiredCapabilityFor(name) != 0;
}

// ---- Argument limits -------------------------------------------------
inline constexpr std::size_t kMaxTextBytes = 512;
inline constexpr std::size_t kMaxIdBytes = 64;
inline constexpr int kMaxScoreDelta = 100000;
inline constexpr int kMaxScore = 1000000000;
inline constexpr int kMaxHealDamage = 1000;
inline constexpr int kMaxInventoryDelta = 10000;
inline constexpr int kMaxEconomyAmount = 1000000;  // G Coin per call
inline constexpr int kMaxRandomBound = 1000000;
inline constexpr float kMaxSdkCoord = 10000.f;

// Strict UTF-8 (rejects overlong forms, surrogates, >U+10FFFF) so text
// cannot smuggle invalid sequences into UI/logs/other players' clients.
inline bool validUtf8(std::string_view s) {
  std::size_t i = 0;
  while (i < s.size()) {
    auto c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; continue; }
    std::uint32_t cp; std::size_t len;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; if (cp < 2) return false; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
    else return false;
    if (i + len > s.size()) return false;
    for (std::size_t j = 1; j < len; ++j) {
      auto cc = static_cast<unsigned char>(s[i + j]);
      if ((cc & 0xC0) != 0x80) return false;
      cp = (cp << 6) | (cc & 0x3F);
    }
    if (len == 3 && cp < 0x800) return false;
    if (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) return false;
    if (cp >= 0xD800 && cp <= 0xDFFF) return false;  // surrogate
    i += len;
  }
  return true;
}

// Player-visible text: bounded, valid UTF-8, no control chars except
// newline (blocks terminal/log escape injection and NUL truncation).
inline bool validText(std::string_view s, std::size_t max_bytes = kMaxTextBytes) {
  if (s.empty() || s.size() > max_bytes) return false;
  for (char ch : s) {
    auto c = static_cast<unsigned char>(ch);
    if ((c < 0x20 && c != '\n') || c == 0x7F) return false;
  }
  return validUtf8(s);
}

// Identifiers (quest/item/shop/sound/save-key/event names): a tight
// charset with no path separators, so an id can never become a path,
// URL, or query fragment on the host/server side.
inline bool validId(std::string_view s) {
  if (s.empty() || s.size() > kMaxIdBytes) return false;
  if (s.front() == '.' || s.back() == '.') return false;
  if (s.find("..") != std::string_view::npos) return false;
  for (char ch : s) {
    bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
              (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.';
    if (!ok) return false;
  }
  return true;
}

constexpr bool validAmount(int v, int lo, int hi) { return v >= lo && v <= hi; }
constexpr bool validScoreDelta(int v) {
  return validAmount(v, -kMaxScoreDelta, kMaxScoreDelta);
}
constexpr bool validHealDamage(int v) { return validAmount(v, 0, kMaxHealDamage); }
constexpr bool validInventoryDelta(int v) {
  return validAmount(v, 1, kMaxInventoryDelta);
}
// Economy spends must be strictly positive: a negative "spend" is a mint.
constexpr bool validEconomyAmount(int v) {
  return validAmount(v, 1, kMaxEconomyAmount);
}
constexpr bool validRandomBound(int v) { return validAmount(v, 1, kMaxRandomBound); }
constexpr bool validObjectId(ObjectId id) { return id != kInvalidObject; }
constexpr bool validPlotId(int id) { return validAmount(id, 0, 100000); }

inline bool validVec3(Vec3 p, float max_coord = kMaxSdkCoord) {
  auto ok = [&](float v) { return std::isfinite(v) && v >= -max_coord && v <= max_coord; };
  return ok(p.x) && ok(p.y) && ok(p.z);
}

// Score arithmetic that saturates instead of overflowing (UB / wrap to
// negative could bypass win thresholds or economy checks).
constexpr int saturatingAddScore(int score, int delta) {
  long long r = static_cast<long long>(score) + delta;
  if (r > kMaxScore) return kMaxScore;
  if (r < -kMaxScore) return -kMaxScore;
  return static_cast<int>(r);
}

}  // namespace gv::sdk
