// Generic runtime kernel implementation. See kernel.hpp.
#include "gv/runtime/kernel.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace gv::runtime {
namespace {

bool finite(double v) { return std::isfinite(v); }
double sane(double v) { return finite(v) ? v : 0.0; }
bool validName(const std::string& s) {
  if (s.empty() || s.size() > 128) return false;
  for (char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' ||
          c == '-' || c == '.'))
      return false;
  return true;
}

}  // namespace

void Kernel::reset() {
  *this = Kernel(limits_);
}

bool Kernel::loadFromSceneJson(std::string_view sceneJson,
                               std::string& error) {
  KernelLimits limits = limits_;
  reset();
  limits_ = limits;
  json::Value root;
  if (!json::parse(sceneJson, root) || !root.isObject()) {
    error = "scene JSON unparsable";
    return false;
  }
  const json::Value* rt = root.find("runtime");
  if (!rt || !rt->isObject() || !rt->booleanOr(true)) {
    // No runtime block (or explicitly disabled): empty kernel.
    if (rt && rt->isObject()) {
      const json::Value* en = rt->find("enabled");
      if (en && !en->booleanOr(true)) return true;
    }
    return true;
  }
  present_ = true;

  if (const json::Value* vars = rt->find("variables");
      vars && vars->isObject()) {
    for (const auto& [name, decl] : vars->object) {
      if (variables_.size() >= limits_.maxVariables) break;
      if (!validName(name) || !decl.isObject()) continue;
      Variable v;
      v.initial = sane(decl.find("initial") ? decl.find("initial")->num()
                                            : 0);
      if (const json::Value* mn = decl.find("min");
          mn && mn->isNumber()) { v.hasMin = true; v.min = mn->number; }
      if (const json::Value* mx = decl.find("max");
          mx && mx->isNumber()) { v.hasMax = true; v.max = mx->number; }
      if (const json::Value* sv = decl.find("save"))
        v.save = sv->booleanOr(false);
      v.value = v.initial;
      if (v.hasMin) v.value = std::max(v.value, v.min);
      if (v.hasMax) v.value = std::min(v.value, v.max);
      variables_[name] = v;
    }
  }
  if (const json::Value* f = rt->find("formulas");
      f && f->isObject()) {
    for (const auto& [name, expr] : f->object) {
      if (formulas_.size() >= limits_.maxFormulas) break;
      if (validName(name) && expr.isString() &&
          expr.string.size() <= limits_.maxExprLength)
        formulas_[name] = expr.string;
    }
  }
  if (const json::Value* player = rt->find("player");
      player && player->isObject()) {
    auto stat = [&](const char* key, double& cur, double& max,
                    double& regen) {
      const json::Value* s = player->find(key);
      if (!s || !s->isObject()) return;
      max = std::clamp(sane(s->find("max") ? s->find("max")->num(max)
                                           : max),
                       1.0, 1e9);
      cur = std::clamp(
          sane(s->find("initial") ? s->find("initial")->num(max) : max),
          0.0, max);
      regen = std::clamp(sane(s->find("regenPerSec")
                                  ? s->find("regenPerSec")->num()
                                  : 0),
                         -1e6, 1e6);
    };
    stat("health", health_, healthMax_, healthRegen_);
    stat("stamina", stamina_, staminaMax_, staminaRegen_);
    if (const json::Value* inv = player->find("inventory");
        inv && inv->isObject()) {
      inventorySlots_ = int(std::clamp(
          inv->find("slots") ? inv->find("slots")->num() : 0, 0.0, 10000.0));
      if (const json::Value* items = inv->find("items");
          items && items->isObject())
        for (const auto& [id, count] : items->object)
          if (validName(id) && count.isNumber())
            items_[id] = std::clamp(sane(count.number), 0.0, 1e9);
    }
    if (const json::Value* cur = player->find("currencies");
        cur && cur->isObject())
      for (const auto& [id, amount] : cur->object)
        if (validName(id) && amount.isNumber())
          currencies_[id] = std::clamp(sane(amount.number), -1e12, 1e12);
  }
  if (const json::Value* zones = rt->find("zones");
      zones && zones->isArray()) {
    for (const json::Value& z : zones->array) {
      if (zones_.size() >= limits_.maxZones) break;
      if (!z.isObject()) continue;
      Zone zone;
      zone.id = z.find("id") ? z.find("id")->str() : "";
      const json::Value* shape = z.find("shape");
      if (!shape || !shape->isObject()) continue;
      zone.sphere = shape->find("kind") &&
                    shape->find("kind")->str() == "sphere";
      auto vec3 = [](const json::Value* v, Vec3 fallback) {
        if (!v || !v->isArray() || v->array.size() < 3) return fallback;
        return Vec3{float(sane(v->array[0].num())),
                    float(sane(v->array[1].num())),
                    float(sane(v->array[2].num()))};
      };
      zone.center = vec3(shape->find("center"), Vec3{});
      zone.size = vec3(shape->find("size"), Vec3{1, 1, 1});
      zone.radius = float(std::clamp(
          shape->find("radius") ? shape->find("radius")->num(1) : 1, 0.0,
          1e6));
      if (const json::Value* v = z.find("onEnter")) zone.onEnter = *v;
      if (const json::Value* v = z.find("onExit")) zone.onExit = *v;
      if (const json::Value* v = z.find("whileInside"))
        zone.whileInside = *v;
      zones_.push_back(std::move(zone));
    }
  }
  if (const json::Value* events = rt->find("events");
      events && events->isArray()) {
    for (const json::Value& e : events->array) {
      if (events_.size() >= limits_.maxEvents) break;
      if (!e.isObject()) continue;
      Event ev;
      ev.id = e.find("id") ? e.find("id")->str() : "";
      ev.on = e.find("on") ? e.find("on")->str() : "";
      ev.name = e.find("name") ? e.find("name")->str() : "";
      ev.when = e.find("when") ? e.find("when")->str() : "";
      ev.once = e.find("once") && e.find("once")->booleanOr(false);
      if (const json::Value* d = e.find("do")) ev.doList = *d;
      if (ev.on == "start" || ev.on == "second" || ev.on == "custom" ||
          ev.on == "playerDeath")
        events_.push_back(std::move(ev));
    }
  }
  if (const json::Value* actions = rt->find("inputActions");
      actions && actions->isArray()) {
    for (const json::Value& a : actions->array) {
      if (inputActions_.size() >= limits_.maxInputActions) break;
      if (!a.isObject()) continue;
      InputAction act;
      act.id = a.find("id") ? a.find("id")->str() : "";
      act.when = a.find("when") ? a.find("when")->str() : "";
      if (const json::Value* d = a.find("do")) act.doList = *d;
      if (!act.id.empty()) inputActions_.push_back(std::move(act));
    }
  }
  if (const json::Value* quests = rt->find("quests");
      quests && quests->isArray()) {
    for (const json::Value& q : quests->array) {
      if (quests_.size() >= limits_.maxQuests) break;
      if (!q.isObject()) continue;
      Quest quest;
      quest.id = q.find("id") ? q.find("id")->str() : "";
      if (!validName(quest.id)) continue;
      quest.autoStart =
          q.find("autoStart") && q.find("autoStart")->booleanOr(false);
      quest.repeatable =
          q.find("repeatable") && q.find("repeatable")->booleanOr(false);
      if (const json::Value* stages = q.find("stages");
          stages && stages->isArray())
        for (const json::Value& st : stages->array) {
          json::Value onStart;
          if (st.isObject() && st.find("onStart"))
            onStart = *st.find("onStart");
          quest.stageOnStart.push_back(std::move(onStart));
        }
      if (quest.stageOnStart.empty())
        quest.stageOnStart.push_back(json::Value{});
      if (const json::Value* r = q.find("rewards")) quest.rewards = *r;
      questStates_[quest.id] = QuestState{};
      quests_.push_back(std::move(quest));
    }
  }
  if (const json::Value* save = rt->find("save");
      save && save->isObject()) {
    saveEnabled_ =
        save->find("enabled") && save->find("enabled")->booleanOr(false);
    saveVersion_ = int(std::clamp(
        save->find("version") ? save->find("version")->num(1) : 1, 1.0,
        1000.0));
    autosaveSec_ = std::clamp(
        save->find("autosaveSec") ? save->find("autosaveSec")->num() : 0,
        0.0, 86400.0);
    if (const json::Value* fields = save->find("fields");
        fields && fields->isArray())
      for (const json::Value& f : fields->array)
        if (f.isString() && f.string.size() <= 128 &&
            saveFields_.size() < 512)
          saveFields_.push_back(f.string);
    if (const json::Value* off = save->find("offlineProgress");
        off && off->isObject()) {
      offlineEnabled_ =
          off->find("enabled") && off->find("enabled")->booleanOr(false);
      offlineCapSec_ = std::clamp(
          off->find("capSec") ? off->find("capSec")->num() : 0, 0.0, 1e9);
      offlineFormula_ =
          off->find("formula") ? off->find("formula")->str() : "";
    }
  }
  return true;
}

// ------------------------------------------------------------------
// Expression evaluation.
// Grammar: ternary -> or -> and -> comparison -> additive ->
// multiplicative -> unary -> power -> primary. Identifiers:
// vars.x / formulas, player.health|stamina|healthMax|staminaMax,
// player.items.x, player.currencies.x, quest(id).active|stage|
// completed, entity(id).distance, offlineSec, true/false.
// Functions: min/max/clamp/floor/ceil/abs/sqrt/pow.
// ------------------------------------------------------------------
namespace {
struct ExprParser {
  const Kernel& kernel;
  std::string_view s;
  std::size_t pos = 0;
  int depth = 0;
  // Formula recursion guard (formulas may reference formulas).
  static thread_local int formulaDepth;

  void ws() {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos])))
      pos++;
  }
  bool eat(std::string_view tok) {
    ws();
    if (s.substr(pos, tok.size()) == tok) { pos += tok.size(); return true; }
    return false;
  }
  double parse() {
    double v = ternary();
    return sane(v);
  }
  double ternary() {
    if (++depth > 64) { depth--; return 0; }
    double cond = logicOr();
    double out = cond;
    if (eat("?")) {
      double a = ternary();
      eat(":");
      double b = ternary();
      out = cond != 0 ? a : b;
    }
    depth--;
    return out;
  }
  double logicOr() {
    double v = logicAnd();
    while (eat("||")) { double r = logicAnd(); v = (v != 0 || r != 0) ? 1 : 0; }
    return v;
  }
  double logicAnd() {
    double v = comparison();
    while (eat("&&")) { double r = comparison(); v = (v != 0 && r != 0) ? 1 : 0; }
    return v;
  }
  double comparison() {
    double v = additive();
    while (true) {
      if (eat("==")) v = v == additive() ? 1 : 0;
      else if (eat("!=")) v = v != additive() ? 1 : 0;
      else if (eat("<=")) v = v <= additive() ? 1 : 0;
      else if (eat(">=")) v = v >= additive() ? 1 : 0;
      else if (eat("<")) v = v < additive() ? 1 : 0;
      else if (eat(">")) v = v > additive() ? 1 : 0;
      else break;
    }
    return v;
  }
  double additive() {
    double v = multiplicative();
    while (true) {
      if (eat("+")) v += multiplicative();
      else if (eat("-")) v -= multiplicative();
      else break;
    }
    return sane(v);
  }
  double multiplicative() {
    double v = unary();
    while (true) {
      if (eat("*")) v *= unary();
      else if (eat("/")) { double d = unary(); v = d == 0 ? 0 : v / d; }
      else if (eat("%")) {
        double d = unary();
        v = d == 0 ? 0 : std::fmod(v, d);
      } else break;
    }
    return sane(v);
  }
  double unary() {
    if (eat("-")) return -unary();
    if (eat("+")) return unary();
    if (eat("!")) return unary() == 0 ? 1 : 0;
    return power();
  }
  double power() {
    double base = primary();
    if (eat("^")) return sane(std::pow(base, unary()));
    return base;
  }
  double primary() {
    ws();
    if (pos >= s.size()) return 0;
    if (eat("(")) {
      double v = ternary();
      eat(")");
      return v;
    }
    if (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.') {
      std::size_t start = pos;
      while (pos < s.size() &&
             (std::isdigit(static_cast<unsigned char>(s[pos])) ||
              s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' ||
              ((s[pos] == '+' || s[pos] == '-') && pos > start &&
               (s[pos - 1] == 'e' || s[pos - 1] == 'E'))))
        pos++;
      return sane(std::strtod(std::string(s.substr(start, pos - start)).c_str(),
                              nullptr));
    }
    // Identifier path: name(.name)* or name(args) or quest(id).field
    std::size_t start = pos;
    while (pos < s.size() &&
           (std::isalnum(static_cast<unsigned char>(s[pos])) ||
            s[pos] == '_' || s[pos] == '-'))
      pos++;
    if (pos == start) { pos++; return 0; }
    std::string head(s.substr(start, pos - start));
    if (head == "true") return 1;
    if (head == "false") return 0;
    ws();
    if (pos < s.size() && s[pos] == '(' &&
        (head == "quest" || head == "entity")) {
      pos++;  // (
      std::size_t idStart = pos;
      while (pos < s.size() && s[pos] != ')') pos++;
      std::string id(s.substr(idStart, pos - idStart));
      // trim spaces
      while (!id.empty() && id.back() == ' ') id.pop_back();
      while (!id.empty() && id.front() == ' ') id.erase(id.begin());
      if (pos < s.size()) pos++;  // )
      std::string field;
      if (eat(".")) {
        std::size_t fs = pos;
        while (pos < s.size() &&
               (std::isalnum(static_cast<unsigned char>(s[pos])) ||
                s[pos] == '_'))
          pos++;
        field = std::string(s.substr(fs, pos - fs));
      }
      return kernel.resolveCall(head, id, field);
    }
    if (pos < s.size() && s[pos] == '(') {  // function call
      pos++;
      std::vector<double> args;
      if (!eat(")")) {
        while (true) {
          args.push_back(ternary());
          if (eat(",")) continue;
          eat(")");
          break;
        }
      }
      auto arg = [&](std::size_t i) { return i < args.size() ? args[i] : 0.0; };
      if (head == "min") return std::min(arg(0), arg(1));
      if (head == "max") return std::max(arg(0), arg(1));
      if (head == "clamp")
        return std::clamp(arg(0), std::min(arg(1), arg(2)),
                          std::max(arg(1), arg(2)));
      if (head == "floor") return std::floor(arg(0));
      if (head == "ceil") return std::ceil(arg(0));
      if (head == "abs") return std::fabs(arg(0));
      if (head == "sqrt") return arg(0) > 0 ? std::sqrt(arg(0)) : 0;
      if (head == "pow") return sane(std::pow(arg(0), arg(1)));
      return 0;  // unknown function
    }
    std::string path = head;
    while (eat(".")) {
      std::size_t fs = pos;
      while (pos < s.size() &&
             (std::isalnum(static_cast<unsigned char>(s[pos])) ||
              s[pos] == '_' || s[pos] == '-'))
        pos++;
      if (pos == fs) break;
      path += ".";
      path += s.substr(fs, pos - fs);
    }
    return kernel.resolvePath(path);
  }
};
thread_local int ExprParser::formulaDepth = 0;
}  // namespace

double Kernel::resolveCall(const std::string& head, const std::string& id,
                           const std::string& field) const {
  if (head == "quest") {
    auto it = questStates_.find(id);
    if (it == questStates_.end()) return 0;
    if (field == "active") return it->second.active ? 1 : 0;
    if (field == "completed") return it->second.completed ? 1 : 0;
    if (field == "stage") return it->second.stage;
    return 0;
  }
  if (head == "entity") {
    if (field == "distance") {
      auto it = entityDistances_.find(id);
      // Unknown distance = far away, so range checks fail closed.
      return it == entityDistances_.end() ? 1e9 : it->second;
    }
    return 0;
  }
  return 0;
}

double Kernel::resolvePath(std::string_view path) const {
  if (path == "offlineSec") return offlineSec_;
  if (path.rfind("vars.", 0) == 0) return var(std::string(path.substr(5)));
  if (path == "player.health") return health_;
  if (path == "player.healthMax") return healthMax_;
  if (path == "player.stamina") return stamina_;
  if (path == "player.staminaMax") return staminaMax_;
  if (path.rfind("player.items.", 0) == 0) {
    auto it = items_.find(std::string(path.substr(13)));
    return it == items_.end() ? 0 : it->second;
  }
  if (path.rfind("player.currencies.", 0) == 0) {
    auto it = currencies_.find(std::string(path.substr(18)));
    return it == currencies_.end() ? 0 : it->second;
  }
  return var(std::string(path));  // bare name = variable/formula
}

double Kernel::eval(std::string_view expr) const {
  if (expr.empty() || expr.size() > limits_.maxExprLength) return 0;
  ExprParser p{*this, expr};
  return p.parse();
}

double Kernel::var(const std::string& name) const {
  auto v = variables_.find(name);
  if (v != variables_.end()) return v->second.value;
  auto f = formulas_.find(name);
  if (f != formulas_.end()) {
    if (ExprParser::formulaDepth >= 16) return 0;  // cycle guard
    ExprParser::formulaDepth++;
    double out = eval(f->second);
    ExprParser::formulaDepth--;
    return out;
  }
  return 0;
}

std::map<std::string, double> Kernel::varsForHud() const {
  std::map<std::string, double> out;
  for (const auto& [name, v] : variables_) out[name] = v.value;
  for (const auto& [name, expr] : formulas_) out[name] = var(name);
  out["player.health"] = health_;
  out["player.healthMax"] = healthMax_;
  out["player.stamina"] = stamina_;
  out["player.staminaMax"] = staminaMax_;
  return out;
}

bool Kernel::setVar(const std::string& name, double value) {
  auto it = variables_.find(name);
  if (it == variables_.end() || !finite(value)) return false;
  Variable& v = it->second;
  v.value = value;
  if (v.hasMin) v.value = std::max(v.value, v.min);
  if (v.hasMax) v.value = std::min(v.value, v.max);
  return true;
}

double Kernel::evalValue(const json::Value& v) const {
  if (v.isNumber()) return sane(v.number);
  if (v.isString()) return eval(v.string);
  if (v.type == json::Value::Type::Bool) return v.boolean ? 1 : 0;
  return 0;
}

void Kernel::queueEffect(KernelEffect effect) {
  if (effects_.size() >= limits_.maxEffectsQueued) {
    droppedOps_++;
    return;
  }
  effects_.push_back(std::move(effect));
}
std::vector<KernelEffect> Kernel::drainEffects() {
  std::vector<KernelEffect> out;
  drainEffectsInto(out);
  return out;
}
void Kernel::drainEffectsInto(std::vector<KernelEffect>& out) {
  out.clear();
  out.swap(effects_);  // effects_ keeps out's old capacity
}

std::string Kernel::interpolate(const std::string& text) const {
  std::string out;
  for (std::size_t i = 0; i < text.size();) {
    if (text[i] == '{') {
      std::size_t close = text.find('}', i);
      if (close != std::string::npos && close - i <= 128) {
        double v = resolvePath(
            std::string_view(text).substr(i + 1, close - i - 1));
        char buf[64];
        if (v == std::floor(v) && std::fabs(v) < 1e15)
          std::snprintf(buf, sizeof(buf), "%lld",
                        static_cast<long long>(v));
        else
          std::snprintf(buf, sizeof(buf), "%.2f", v);
        out += buf;
        i = close + 1;
        continue;
      }
    }
    out += text[i++];
  }
  return out;
}

bool Kernel::applyTarget(const std::string& target, const std::string& op,
                         double value, const json::Value& ins) {
  auto apply = [&](double current) {
    if (op == "set") return value;
    if (op == "add") return current + value;
    if (op == "multiply") return current * value;
    if (op == "clamp") {
      double mn = ins.find("min") ? evalValue(*ins.find("min")) : -1e18;
      double mx = ins.find("max") ? evalValue(*ins.find("max")) : 1e18;
      return std::clamp(current, std::min(mn, mx), std::max(mn, mx));
    }
    return current;
  };
  if (target.rfind("vars.", 0) == 0) {
    std::string name = target.substr(5);
    auto it = variables_.find(name);
    if (it == variables_.end()) return false;
    return setVar(name, sane(apply(it->second.value)));
  }
  if (target == "player.health") {
    health_ = std::clamp(sane(apply(health_)), 0.0, healthMax_);
    return true;
  }
  if (target == "player.stamina") {
    stamina_ = std::clamp(sane(apply(stamina_)), 0.0, staminaMax_);
    return true;
  }
  if (target.rfind("player.currencies.", 0) == 0) {
    std::string id = target.substr(18);
    if (!validName(id)) return false;
    currencies_[id] =
        std::clamp(sane(apply(currencies_[id])), -1e12, 1e12);
    return true;
  }
  if (target.rfind("player.items.", 0) == 0) {
    std::string id = target.substr(13);
    if (!validName(id)) return false;
    items_[id] = std::clamp(sane(apply(items_[id])), 0.0, 1e9);
    return true;
  }
  return false;
}

void Kernel::startQuest(const std::string& id, bool /*fromAdvance*/) {
  for (const Quest& q : quests_) {
    if (q.id != id) continue;
    QuestState& st = questStates_[id];
    if (st.active) return;
    if (st.completed && !q.repeatable) return;
    st.active = true;
    st.completed = false;
    st.stage = 0;
    if (!q.stageOnStart.empty()) runInstructions(q.stageOnStart[0], 1);
    return;
  }
}
void Kernel::completeQuest(const std::string& id) {
  for (const Quest& q : quests_) {
    if (q.id != id) continue;
    QuestState& st = questStates_[id];
    if (!st.active && st.completed && !q.repeatable) return;
    st.active = false;
    st.completed = true;
    st.completions++;
    runInstructions(q.rewards, 1);
    return;
  }
}

void Kernel::runInstructions(const json::Value& list, int depth) {
  if (!list.isArray() || depth > 16) return;
  for (const json::Value& ins : list.array) runInstruction(ins, depth);
}

void Kernel::runInstruction(const json::Value& ins, int depth) {
  if (!ins.isObject()) { droppedOps_++; return; }
  if (++opsThisTick_ > limits_.maxOpsPerTick) { droppedOps_++; return; }
  std::string op = ins.find("op") ? ins.find("op")->str() : "";
  auto strField = [&](const char* k) {
    return ins.find(k) ? ins.find(k)->str() : std::string{};
  };
  auto numField = [&](const char* k, double fallback = 0) {
    return ins.find(k) ? evalValue(*ins.find(k)) : fallback;
  };
  executedOps_++;

  if (op == "set" || op == "add" || op == "multiply" || op == "clamp") {
    double value = numField("value");
    if (!applyTarget(strField("target"), op, value, ins)) droppedOps_++;
  } else if (op == "give" || op == "take") {
    std::string item = strField("item");
    double count = std::clamp(numField("count", 1), 0.0, 1e6);
    if (!validName(item)) { droppedOps_++; return; }
    if (op == "give" && inventorySlots_ > 0 &&
        !items_.count(item) &&
        int(items_.size()) >= inventorySlots_) {
      droppedOps_++;  // inventory full: declared capacity honoured
      return;
    }
    items_[item] = std::clamp(
        items_[item] + (op == "give" ? count : -count), 0.0, 1e9);
  } else if (op == "heal" || op == "damage") {
    double amount = std::clamp(numField("amount"), -1e9, 1e9);
    std::string target = strField("target");
    if (target.empty() || target == "player") {
      health_ = std::clamp(health_ + (op == "heal" ? amount : -amount),
                           0.0, healthMax_);
      if (health_ <= 0) notifyPlayerDeath();
    } else {
      KernelEffect e;
      e.kind = KernelEffect::Kind::DamageEntity;
      e.target = target;
      e.amount = op == "damage" ? amount : -amount;
      queueEffect(std::move(e));
    }
  } else if (op == "message") {
    KernelEffect e;
    e.kind = KernelEffect::Kind::Message;
    e.text = interpolate(strField("text"));
    queueEffect(std::move(e));
  } else if (op == "sound" || op == "vfx" || op == "dialogue" ||
             op == "animation") {
    KernelEffect e;
    e.kind = op == "sound" ? KernelEffect::Kind::Sound
             : op == "vfx" ? KernelEffect::Kind::Vfx
             : op == "dialogue" ? KernelEffect::Kind::Dialogue
                                 : KernelEffect::Kind::Animation;
    e.id = strField("id");
    if (e.id.empty()) e.id = strField("clip");
    e.target = strField("target");
    e.amount = numField("volume", 1);
    queueEffect(std::move(e));
  } else if (op == "teleport") {
    KernelEffect e;
    e.kind = KernelEffect::Kind::Teleport;
    e.target = strField("target");
    if (const json::Value* to = ins.find("to");
        to && to->isArray() && to->array.size() >= 3) {
      e.position = Vec3{float(sane(to->array[0].num())),
                        float(sane(to->array[1].num())),
                        float(sane(to->array[2].num()))};
      e.hasPosition = true;
      if (e.target.empty() || e.target == "player")
        playerPos_ = e.position;
    }
    queueEffect(std::move(e));
  } else if (op == "spawn") {
    KernelEffect e;
    e.kind = KernelEffect::Kind::Spawn;
    e.id = strField("prefab");
    e.amount = std::clamp(numField("count", 1), 0.0, 1000.0);
    if (const json::Value* at = ins.find("at");
        at && at->isArray() && at->array.size() >= 3) {
      e.position = Vec3{float(sane(at->array[0].num())),
                        float(sane(at->array[1].num())),
                        float(sane(at->array[2].num()))};
      e.hasPosition = true;
    }
    queueEffect(std::move(e));
  } else if (op == "setComponent") {
    KernelEffect e;
    e.kind = KernelEffect::Kind::SetComponent;
    e.target = strField("target");
    e.id = strField("component") + "." + strField("field");
    e.amount = numField("value");
    queueEffect(std::move(e));
  } else if (op == "emit") {
    emitEvent(strField("event"));
  } else if (op == "if") {
    bool cond = eval(strField("when")) != 0;
    const json::Value* branch =
        ins.find(cond ? "then" : "else");
    if (branch) runInstructions(*branch, depth + 1);
  } else if (op == "wait") {
    if (waits_.size() >= limits_.maxPendingWaits) {
      droppedOps_++;
      return;
    }
    PendingWait w;
    w.atElapsed = elapsed_ +
                  std::clamp(numField("seconds"), 0.0, 86400.0);
    if (const json::Value* then = ins.find("then")) w.thenList = *then;
    waits_.push_back(std::move(w));
  } else if (op == "questStart") {
    startQuest(strField("quest"), false);
  } else if (op == "questAdvance") {
    std::string id = strField("quest");
    for (const Quest& q : quests_) {
      if (q.id != id) continue;
      QuestState& st = questStates_[id];
      if (!st.active) { startQuest(id, true); break; }
      st.stage++;
      if (st.stage >= int(q.stageOnStart.size())) {
        completeQuest(id);
      } else {
        runInstructions(q.stageOnStart[std::size_t(st.stage)], depth + 1);
      }
      break;
    }
  } else if (op == "questComplete") {
    completeQuest(strField("quest"));
  } else if (op == "score") {
    if (variables_.count("score"))
      setVar("score", variables_["score"].value + numField("amount"));
    else
      droppedOps_++;
  } else if (op == "save") {
    KernelEffect e;
    e.kind = KernelEffect::Kind::SaveRequested;
    queueEffect(std::move(e));
  } else if (op == "win" || op == "lose") {
    won_ = op == "win";
    lost_ = op == "lose";
    KernelEffect e;
    e.kind = won_ ? KernelEffect::Kind::Win : KernelEffect::Kind::Lose;
    e.text = interpolate(strField("message"));
    queueEffect(std::move(e));
  } else {
    droppedOps_++;  // unknown op: dropped, never invented
    executedOps_--;
  }
}

void Kernel::emitEvent(const std::string& name) {
  if (name.empty() || name.size() > 128) return;
  for (Event& ev : events_) {
    if (ev.on != "custom" || ev.name != name) continue;
    if (ev.once && ev.fired) continue;
    if (!ev.when.empty() && eval(ev.when) == 0) continue;
    ev.fired = true;
    runInstructions(ev.doList, 0);
  }
}
void Kernel::notifyPlayerDeath() {
  for (Event& ev : events_) {
    if (ev.on != "playerDeath") continue;
    if (ev.once && ev.fired) continue;
    if (!ev.when.empty() && eval(ev.when) == 0) continue;
    ev.fired = true;
    runInstructions(ev.doList, 0);
  }
}

void Kernel::tick(double dtSeconds, Vec3 playerPos,
                  const std::vector<std::string>& firedActionIds) {
  if (!present_) return;
  double dt = finite(dtSeconds) ? std::clamp(dtSeconds, 0.0, 0.25) : 0;
  opsThisTick_ = 0;
  playerPos_ = playerPos;
  elapsed_ += dt;

  if (!started_) {
    started_ = true;
    for (const Quest& q : quests_)
      if (q.autoStart) startQuest(q.id, false);
    for (Event& ev : events_) {
      if (ev.on != "start") continue;
      if (ev.once && ev.fired) continue;
      if (!ev.when.empty() && eval(ev.when) == 0) continue;
      ev.fired = true;
      runInstructions(ev.doList, 0);
    }
  }

  // Regen (declared rates; health regen never revives from 0 --
  // death handling is the declaration's playerDeath event).
  if (health_ > 0)
    health_ = std::clamp(health_ + healthRegen_ * dt, 0.0, healthMax_);
  stamina_ = std::clamp(stamina_ + staminaRegen_ * dt, 0.0, staminaMax_);

  // Input actions: session reports trigger edges; kernel checks the
  // declared condition and runs the declared instructions.
  for (const std::string& id : firedActionIds)
    for (const InputAction& act : inputActions_) {
      if (act.id != id) continue;
      if (!act.when.empty() && eval(act.when) == 0) continue;
      runInstructions(act.doList, 0);
    }

  // Zones: enter/exit edges each tick; whileInside at 1 Hz (the
  // declared amounts are per-second effects, e.g. heal 0.3).
  secondAccum_ += dt;
  bool secondTick = secondAccum_ >= 1.0;
  if (secondTick) secondAccum_ = std::fmod(secondAccum_, 1.0);
  for (Zone& z : zones_) {
    bool inside;
    if (z.sphere) {
      Vec3 d = playerPos + Vec3{-z.center.x, -z.center.y, -z.center.z};
      inside = d.length() <= z.radius;
    } else {
      inside = std::fabs(playerPos.x - z.center.x) <= z.size.x / 2 &&
               std::fabs(playerPos.y - z.center.y) <= z.size.y / 2 &&
               std::fabs(playerPos.z - z.center.z) <= z.size.z / 2;
    }
    if (inside && !z.inside) runInstructions(z.onEnter, 0);
    if (!inside && z.inside) runInstructions(z.onExit, 0);
    if (inside && secondTick) runInstructions(z.whileInside, 0);
    z.inside = inside;
  }

  if (secondTick)
    for (Event& ev : events_) {
      if (ev.on != "second") continue;
      if (ev.once && ev.fired) continue;
      if (!ev.when.empty() && eval(ev.when) == 0) continue;
      ev.fired = true;
      runInstructions(ev.doList, 0);
    }

  // Timed waits.
  for (std::size_t i = 0; i < waits_.size();) {
    if (elapsed_ >= waits_[i].atElapsed) {
      json::Value then = std::move(waits_[i].thenList);
      waits_.erase(waits_.begin() + long(i));
      runInstructions(then, 0);
    } else {
      i++;
    }
  }

  // Declared autosave.
  if (saveEnabled_ && autosaveSec_ > 0) {
    autosaveAccum_ += dt;
    if (autosaveAccum_ >= autosaveSec_) {
      autosaveAccum_ = 0;
      KernelEffect e;
      e.kind = KernelEffect::Kind::SaveRequested;
      queueEffect(std::move(e));
    }
  }
}

std::vector<std::string> Kernel::savedVariableNames() const {
  std::vector<std::string> out;
  for (const auto& [name, v] : variables_)
    if (v.save) out.push_back(name);
  return out;
}
void Kernel::restorePlayer(double health, double stamina,
                           const std::map<std::string, double>& items,
                           const std::map<std::string, double>& currencies) {
  health_ = std::clamp(sane(health), 0.0, healthMax_);
  stamina_ = std::clamp(sane(stamina), 0.0, staminaMax_);
  // Snapshot first: callers may pass items()/currencies() themselves,
  // which alias the members cleared below.
  const auto itemsSnapshot = items;
  const auto currenciesSnapshot = currencies;
  items_.clear();
  for (const auto& [id, count] : itemsSnapshot)
    if (validName(id))
      items_[id] = std::clamp(sane(count), 0.0, 1e9);
  currencies_.clear();
  for (const auto& [id, amount] : currenciesSnapshot)
    if (validName(id))
      currencies_[id] = std::clamp(sane(amount), -1e12, 1e12);
}
void Kernel::restoreQuest(const std::string& id, QuestState state) {
  if (!questStates_.count(id)) return;  // undeclared quest: ignore
  state.stage = std::clamp(state.stage, 0, 10000);
  state.completions = std::clamp(state.completions, 0, 1000000);
  questStates_[id] = state;
}
double Kernel::applyOfflineProgress(double offlineSeconds) {
  if (!offlineEnabled_ || offlineFormula_.empty()) return 0;
  offlineSec_ = std::clamp(sane(offlineSeconds), 0.0,
                           offlineCapSec_ > 0 ? offlineCapSec_ : 0.0);
  double granted = std::clamp(sane(eval(offlineFormula_)), 0.0, 1e12);
  offlineSec_ = 0;
  if (granted > 0 && variables_.count("score"))
    setVar("score", variables_["score"].value + granted);
  return granted;
}

}  // namespace gv::runtime
