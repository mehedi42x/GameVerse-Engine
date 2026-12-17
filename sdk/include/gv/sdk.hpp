#pragma once
// GameVerse Developer C++20 SDK — sandbox ABI v1 (capability based).
// Developer gameplay code is compiled to a restricted WebAssembly module
// (target pipeline) and may ONLY reach the engine through these host imports.
// No filesystem, network, process, or native-library access is granted.
// Protected Boy/Girl model, skeleton, movement and animation are NOT in
// this SDK and cannot be replaced by developer code (Task 065).
#include <cstdint>

namespace gv::sdk {

inline constexpr std::uint32_t kAbiVersion = 1;
inline constexpr std::uint32_t kSdkVersion = 1;

enum class Capability : std::uint32_t {
  None = 0, Message = 1u << 0, Score = 1u << 1, Health = 1u << 2,
  Teleport = 1u << 3, QueryPlayer = 1u << 4, Sound = 1u << 5,
  Objects = 1u << 6, Npc = 1u << 7, Quest = 1u << 8, Inventory = 1u << 9,
  Shop = 1u << 10, Farming = 1u << 11, Ui = 1u << 12, Multiplayer = 1u << 13,
  Save = 1u << 14, Economy = 1u << 15,
};
constexpr std::uint32_t bits(Capability c) { return static_cast<std::uint32_t>(c); }
constexpr std::uint32_t operator|(Capability a, Capability b) { return bits(a) | bits(b); }

struct Vec3 { float x = 0, y = 0, z = 0; };
enum class Result : int { Ok = 0, Denied = 1, Invalid = 2, Quota = 3, Unsupported = 4 };
using ObjectId = std::uint32_t;
using NpcId = std::uint32_t;
inline constexpr ObjectId kInvalidObject = 0;

void message(const char* text);
int score(); void add_score(int n);
int lives(); void heal(int n); void damage(int n);
void win(); void lose();
void teleport(Vec3 pos);
Vec3 player_position();
float time_seconds();
int random_int(int max_exclusive);
int collected_count();
void play_sound(const char* name);

Result spawn_object(const char* archetype, Vec3 pos, ObjectId* out);
Result destroy_object(ObjectId id);
Result set_object_position(ObjectId id, Vec3 pos);
Result npc_set_state(NpcId id, const char* state);
Result npc_say(NpcId id, const char* text);

Result quest_start(const char* quest_id);
Result quest_complete(const char* quest_id);
int inventory_count(const char* item_id);
Result inventory_add(const char* item_id, int count);
Result inventory_remove(const char* item_id, int count);
Result shop_open(const char* shop_id);
Result farm_plant(int plot_id, const char* crop_id);
Result farm_harvest(int plot_id);

Result ui_show_message(const char* text);
Result ui_set_hud_text(const char* slot, const char* text);
int room_player_count();
Result room_broadcast_event(const char* event_name, int value);
Result save_set_int(const char* key, int value);
int save_get_int(const char* key, int fallback);
// Economy: G Coin only, server-authorized; developers can never mint GV Coin.
Result economy_spend_gcoin(int amount, const char* reason);
int economy_gcoin_balance();

// Back-compat aliases for the earlier skeleton header.
inline float player_x() { return player_position().x; }
inline float player_y() { return player_position().y; }
inline float player_z() { return player_position().z; }
inline float time() { return time_seconds(); }

}  // namespace gv::sdk

extern "C" {
void gv_on_start();
void gv_on_update(float dt);
void gv_on_collect(int id);
void gv_on_touch(int id);
}
