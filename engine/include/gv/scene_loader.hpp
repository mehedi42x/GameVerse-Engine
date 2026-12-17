#pragma once
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include "gv/physics.hpp"
#include "gv/renderer.hpp"
#include <cstdlib>
#include <string>
#include <vector>
namespace gv {
struct SceneObject {
  Vec3 pos, size{1, 1, 1};
  std::string type;
  bool solid = true;
};
struct LoadedScene {
  Vec3 spawn{0, 1, 0};
  std::vector<SceneObject> platforms, objects;
  float voidY = -20;
  bool ok = false;
};
// Minimal scene-v4 JSON reader (numbers/strings by key scan). Full JSON lib
// integration pending. Hardened against hostile packages: input size,
// per-array item count, object span, type length, and every numeric field
// are bounded/clamped; unterminated objects stop the scan (a "{{{{..."
// payload must not turn parsing quadratic).
class SceneLoader {
  static bool numAfter(const std::string& s, const std::string& key,
                       size_t from, float& out, size_t* end = nullptr) {
    auto p = s.find("\"" + key + "\"", from);
    if (p == std::string::npos) return false;
    auto c = s.find(':', p);
    if (c == std::string::npos) return false;
    char* e = nullptr;
    out = std::strtof(s.c_str() + c + 1, &e);  // may yield inf/nan: clamped by callers
    if (end) *end = static_cast<size_t>(e - s.c_str());
    return e != s.c_str() + c + 1;
  }
  static float coord(const std::string& o, const char* key, float fallback) {
    float v;
    return numAfter(o, key, 0, v) ? bounds::clampCoord(v) : fallback;
  }
  static float sizeOf(const std::string& o, const char* key, float fallback) {
    float v;
    return numAfter(o, key, 0, v)
               ? bounds::clampFinite(v, 0.f, bounds::kMaxObjectSize, fallback)
               : fallback;
  }
  static std::vector<SceneObject> array(const std::string& s,
                                        const std::string& key) {
    std::vector<SceneObject> out;
    auto p = s.find("\"" + key + "\"");
    if (p == std::string::npos) return out;
    auto b = s.find('[', p);
    if (b == std::string::npos) return out;
    size_t i = b;
    int depth = 0;
    while (i < s.size()) {
      if (s[i] == '[') depth++;
      if (s[i] == ']' && --depth == 0) break;
      if (s[i] == '{') {
        size_t j = i;
        int d = 0;
        while (j < s.size()) {
          if (s[j] == '{') d++;
          if (s[j] == '}' && --d == 0) break;
          j++;
        }
        if (j >= s.size()) break;  // unterminated: stop, never rescan
        if (j - i <= 16384 && out.size() < bounds::kMaxSceneArrayItems) {
          std::string o = s.substr(i, j - i + 1);
          SceneObject so;
          so.pos = {coord(o, "x", 0), coord(o, "y", 0), coord(o, "z", 0)};
          so.size = {sizeOf(o, "sx", 1), sizeOf(o, "sy", 1), sizeOf(o, "sz", 1)};
          auto t = o.find("\"type\"");
          if (t != std::string::npos) {
            auto colon = o.find(':', t);
            auto q1 = colon == std::string::npos
                          ? std::string::npos
                          : o.find('"', colon + 1);
            auto q2 = q1 == std::string::npos ? std::string::npos
                                              : o.find('"', q1 + 1);
            if (q1 != std::string::npos && q2 != std::string::npos) {
              std::string raw = o.substr(q1 + 1, q2 - q1 - 1);
              for (char ch : raw) {
                if (so.type.size() >= 64) break;
                auto c = static_cast<unsigned char>(ch);
                so.type += (c >= 0x20 && c < 0x7F) ? ch : '?';
              }
            }
          }
          if (o.find("\"solid\":false") != std::string::npos ||
              o.find("\"solid\": false") != std::string::npos)
            so.solid = false;
          out.push_back(std::move(so));
        }
        i = j;
        if (out.size() >= bounds::kMaxSceneArrayItems) break;
      }
      i++;
    }
    return out;
  }

 public:
  static LoadedScene load(const std::string& json) {
    LoadedScene sc;
    if (json.empty() || json.size() > bounds::kMaxSceneBytes) return sc;
    if (json.find("\"format\"") == std::string::npos) return sc;
    auto sp = json.find("\"spawn\"");
    float v;
    if (sp != std::string::npos) {
      if (numAfter(json, "x", sp, v)) sc.spawn.x = bounds::clampCoord(v);
      if (numAfter(json, "y", sp, v)) sc.spawn.y = bounds::clampCoord(v);
      if (numAfter(json, "z", sp, v)) sc.spawn.z = bounds::clampCoord(v);
    }
    if (numAfter(json, "voidY", 0, v))
      sc.voidY = bounds::clampFinite(v, -1000.f, 1000.f, -20.f);
    sc.platforms = array(json, "platforms");
    sc.objects = array(json, "objects");
    sc.ok = true;
    return sc;
  }
  static std::vector<AABB> solids(const LoadedScene& sc) {
    std::vector<AABB> o;
    o.reserve(std::min(sc.platforms.size() + sc.objects.size(),
                       bounds::kMaxSolidsPerStep));
    for (auto& p : sc.platforms) {
      if (o.size() >= bounds::kMaxSolidsPerStep) return o;
      o.push_back(boxAABB(p.pos, p.size));
    }
    for (auto& ob : sc.objects) {
      if (o.size() >= bounds::kMaxSolidsPerStep) return o;
      if (ob.solid) o.push_back(boxAABB(ob.pos, ob.size));
    }
    return o;
  }
};
}  // namespace gv
