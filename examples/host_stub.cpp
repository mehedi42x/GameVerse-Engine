// Reference host stub for SDK examples/tests only. Production host is the
// engine + sandbox capability bridge; this records calls in memory.
#include "gv/sdk.hpp"
#include <map>
#include <string>
namespace { int g_score = 0, g_lives = 3, g_gcoin = 0; std::map<std::string,int> g_inv, g_save; }
namespace gv::sdk {
void message(const char*) {}
int score() { return g_score; } void add_score(int n) { g_score += n; }
int lives() { return g_lives; } void heal(int) { ++g_lives; } void damage(int) { --g_lives; }
void win() {} void lose() {}
void teleport(Vec3) {}
Vec3 player_position() { return {1, 0, 2}; }
float time_seconds() { return 0; }
int random_int(int m) { return m > 0 ? 0 : 0; }
int collected_count() { return 0; }
void play_sound(const char*) {}
Result spawn_object(const char*, Vec3, ObjectId* out) { if (out) *out = 1; return Result::Ok; }
Result destroy_object(ObjectId) { return Result::Ok; }
Result set_object_position(ObjectId, Vec3) { return Result::Ok; }
Result npc_set_state(NpcId, const char*) { return Result::Ok; }
Result npc_say(NpcId, const char*) { return Result::Ok; }
Result quest_start(const char*) { return Result::Ok; }
Result quest_complete(const char*) { return Result::Ok; }
int inventory_count(const char* id) { return g_inv[id ? id : ""]; }
Result inventory_add(const char* id, int n) { g_inv[id ? id : ""] += n; return Result::Ok; }
Result inventory_remove(const char* id, int n) {
  auto& v = g_inv[id ? id : ""]; if (v < n) return Result::Denied; v -= n; return Result::Ok;
}
Result shop_open(const char*) { return Result::Ok; }
Result farm_plant(int, const char*) { return Result::Ok; }
Result farm_harvest(int) { return Result::Ok; }
Result ui_show_message(const char*) { return Result::Ok; }
Result ui_set_hud_text(const char*, const char*) { return Result::Ok; }
int room_player_count() { return 1; }
Result room_broadcast_event(const char*, int) { return Result::Ok; }
Result save_set_int(const char* k, int v) { g_save[k ? k : ""] = v; return Result::Ok; }
int save_get_int(const char* k, int fb) { auto it = g_save.find(k ? k : ""); return it == g_save.end() ? fb : it->second; }
Result economy_spend_gcoin(int n, const char*) { if (n < 0 || n > g_gcoin) return Result::Denied; g_gcoin -= n; return Result::Ok; }
int economy_gcoin_balance() { return g_gcoin; }
}  // namespace gv::sdk
