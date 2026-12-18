// Declared-field save system. See save.hpp.
#include "gv/runtime/save.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

#include "gv/runtime/json.hpp"

namespace gv::runtime {
namespace {

std::string num(double v) {
  char buf[64];
  if (v == std::floor(v) && std::fabs(v) < 1e15)
    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
  else
    std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}
void putU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; i++) out.push_back(std::uint8_t(v >> (8 * i)));
}
std::uint32_t getU32(const std::vector<std::uint8_t>& in, std::size_t at) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; i++) v |= std::uint32_t(in[at + i]) << (8 * i);
  return v;
}
std::string mapJson(const std::map<std::string, double>& m) {
  std::string out = "{";
  bool first = true;
  for (const auto& [k, v] : m) {
    if (!first) out += ",";
    first = false;
    out += "\"" + json::escape(k) + "\":" + num(v);
  }
  return out + "}";
}

}  // namespace

SaveResult serializeSave(const Kernel& kernel) {
  SaveResult result;
  if (!kernel.present()) {
    result.error = "no runtime declaration loaded";
    return result;
  }
  std::set<std::string> fields(kernel.saveFields().begin(),
                               kernel.saveFields().end());
  std::set<std::string> varNames;
  for (const std::string& n : kernel.savedVariableNames())
    varNames.insert(n);
  for (const std::string& f : fields)
    if (f.rfind("vars.", 0) == 0) varNames.insert(f.substr(5));

  std::string payload = "{\"version\":" + num(kernel.saveVersion()) +
                        ",\"elapsed\":" + num(kernel.elapsed()) +
                        ",\"vars\":{";
  bool first = true;
  for (const std::string& name : varNames) {
    if (!first) payload += ",";
    first = false;
    payload += "\"" + json::escape(name) + "\":" + num(kernel.var(name));
  }
  payload += "}";
  bool wantHealth = fields.empty() || fields.count("player.health");
  bool wantStamina = fields.count("player.stamina");
  bool wantInventory = fields.empty() || fields.count("player.inventory");
  bool wantCurrencies =
      fields.empty() || fields.count("player.currencies");
  bool wantQuests = fields.empty() || fields.count("quest.state");
  if (wantHealth) payload += ",\"health\":" + num(kernel.health());
  if (wantStamina) payload += ",\"stamina\":" + num(kernel.stamina());
  if (wantInventory)
    payload += ",\"items\":" + mapJson(kernel.items());
  if (wantCurrencies)
    payload += ",\"currencies\":" + mapJson(kernel.currencies());
  if (wantQuests) {
    payload += ",\"quests\":{";
    bool qfirst = true;
    for (const auto& [id, st] : kernel.quests()) {
      if (!qfirst) payload += ",";
      qfirst = false;
      payload += "\"" + json::escape(id) + "\":{\"active\":" +
                 (st.active ? "true" : "false") + ",\"completed\":" +
                 (st.completed ? "true" : "false") +
                 ",\"stage\":" + num(st.stage) +
                 ",\"completions\":" + num(st.completions) + "}";
    }
    payload += "}";
  }
  payload += "}";
  if (payload.size() > kMaxSaveBytes) {
    result.error = "save payload over size limit";
    return result;
  }
  result.bytes.assign({'G', 'V', 'S', 'A', 'V', 'E', '1', 0});
  putU32(result.bytes, std::uint32_t(payload.size()));
  putU32(result.bytes,
         crc32(std::as_bytes(std::span<const char>(payload.data(),
                                                   payload.size()))));
  result.bytes.insert(result.bytes.end(), payload.begin(), payload.end());
  result.ok = true;
  return result;
}

SaveResult restoreSave(Kernel& kernel,
                       const std::vector<std::uint8_t>& bytes) {
  SaveResult result;
  auto fail = [&](const char* why) {
    result.error = why;
    return result;
  };
  if (!kernel.present()) return fail("no runtime declaration loaded");
  if (bytes.size() < 16 || bytes.size() > kMaxSaveBytes + 16)
    return fail("save size out of bounds");
  if (std::memcmp(bytes.data(), "GVSAVE1\0", 8) != 0)
    return fail("bad save magic");
  std::uint32_t len = getU32(bytes, 8);
  std::uint32_t crc = getU32(bytes, 12);
  if (len == 0 || 16ull + len != bytes.size())
    return fail("save length mismatch");
  std::string payload(reinterpret_cast<const char*>(bytes.data() + 16),
                      len);
  if (crc32(std::as_bytes(std::span<const char>(payload.data(),
                                                payload.size()))) != crc)
    return fail("save checksum mismatch (corrupt or tampered)");
  json::Value root;
  if (!json::parse(payload, root) || !root.isObject())
    return fail("save payload unparsable");
  int version = int(root.find("version") ? root.find("version")->num(-1)
                                         : -1);
  if (version != kernel.saveVersion())
    return fail("save version does not match declaration");

  int restored = 0;
  if (const json::Value* vars = root.find("vars");
      vars && vars->isObject())
    for (const auto& [name, v] : vars->object)
      if (v.isNumber() && kernel.setVar(name, v.number)) restored++;
  double health = root.find("health") ? root.find("health")->num(
                                            kernel.health())
                                      : kernel.health();
  double stamina = root.find("stamina") ? root.find("stamina")->num(
                                              kernel.stamina())
                                        : kernel.stamina();
  auto readMap = [](const json::Value* v) {
    std::map<std::string, double> out;
    if (v && v->isObject())
      for (const auto& [k, val] : v->object)
        if (val.isNumber() && out.size() < 4096) out[k] = val.number;
    return out;
  };
  bool hasItems = root.find("items") != nullptr;
  bool hasCurrencies = root.find("currencies") != nullptr;
  kernel.restorePlayer(
      health, stamina,
      hasItems ? readMap(root.find("items")) : kernel.items(),
      hasCurrencies ? readMap(root.find("currencies"))
                    : kernel.currencies());
  if (root.find("health")) restored++;
  if (hasItems) restored++;
  if (hasCurrencies) restored++;
  if (const json::Value* quests = root.find("quests");
      quests && quests->isObject())
    for (const auto& [id, q] : quests->object) {
      if (!q.isObject()) continue;
      QuestState st;
      st.active = q.find("active") && q.find("active")->booleanOr(false);
      st.completed =
          q.find("completed") && q.find("completed")->booleanOr(false);
      st.stage = int(q.find("stage") ? q.find("stage")->num() : 0);
      st.completions =
          int(q.find("completions") ? q.find("completions")->num() : 0);
      kernel.restoreQuest(id, st);
      restored++;
    }
  result.ok = true;
  result.restoredFields = restored;
  return result;
}

}  // namespace gv::runtime
