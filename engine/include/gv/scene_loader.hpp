#pragma once
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include "gv/physics.hpp"
#include "gv/renderer.hpp"
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <map>
#include <vector>
namespace gv {
// One scene-v4 box. Platforms declare w/d/h, objects declare sx/sy/sz;
// both land in `size`. Colour/texture/rotY are render declarations only
// (the app stays genre-blind: `type`/`texture` are opaque strings).
// One declarative composite part (game-declared design). Coordinates
// and sizes are fractions of the owning object's size. shape is a
// generic primitive: box/sphere/cone/cylinder/segment. color may be
// a hex value or an instance placeholder ($color/$paint/$accent/
// $color2/$goodsN) resolved by the renderer. The app knows no
// game-specific design: any developer-declared composite renders.
struct ScenePart {
  std::string shape = "box";
  Vec3 pos{0,0,0}, size{1,1,1}, end{0,0,0};
  float r = 0, pitch = 0, shade = 1;
  int seg = 0;
  std::string color = "$color";
  std::string texture = "none";
};
struct SceneObject {
  Vec3 pos, size{1, 1, 1};
  std::string type;
  std::string texture;
  Color color{255, 255, 255, 255};
  bool hasColor = false;
  float rotY = 0;
  bool solid = true;
  // Declared design fields (opaque to app logic, used by renderer
  // to reproduce the package's declared look: store paint etc.)
  Color paint{255,255,255,255}, accent{255,255,255,255}, color2{255,255,255,255};
  bool hasPaint=false, hasAccent=false, hasColor2=false;
  std::string sign;
  std::vector<Color> goods;
  std::string composite;              // scene.composites id, if any
  std::vector<ScenePart> parts;       // resolved composite/direct parts
};
struct LoadedScene {
  std::string name;
  int version = 0;
  Vec3 spawn{0, 1, 0};
  std::vector<SceneObject> platforms, objects;
  std::vector<Vec3> checkpoints;
  float voidY = -20;
  // World bounds (XZ); hasBounds=false when the scene declares none.
  bool hasBounds = false;
  float minX = 0, maxX = 0, minZ = 0, maxZ = 0;
  std::map<std::string, std::vector<ScenePart>> composites;
  Color sky{0x87, 0xCE, 0xEB, 255};
  float fog = 0;  // declared fog distance, 0 = none declared
  bool ok = false;
};
// Minimal scene-v4 JSON reader. Full JSON lib integration pending.
// Hardened against hostile packages: input size, per-array item count,
// object span, string length, and every numeric field are bounded/
// clamped; unterminated objects stop the scan (a "{{{{..." payload must
// not turn parsing quadratic). Fields are read at the object's top
// level only, so nested logic/animation objects can never shadow the
// box's own x/y/z/size.
class SceneLoader {
  // Finds `"key":` at brace-depth 1 of object text `o` (which starts
  // with '{'); returns offset just past ':' or npos.
  static size_t topField(std::string_view o, std::string_view key) {
    int depth = 0;
    for (size_t i = 0; i < o.size(); i++) {
      char c = o[i];
      if (c == '{' || c == '[') depth++;
      else if (c == '}' || c == ']') depth--;
      else if (c == '"') {
        // Skip the whole string (braces inside strings are not depth).
        size_t close = i + 1;
        while (close < o.size() && o[close] != '"') {
          if (o[close] == '\\') close++;
          close++;
        }
        if (close >= o.size()) return std::string_view::npos;
        if (depth == 1 && o.substr(i + 1, close - i - 1) == key) {
          size_t colon = close + 1;
          while (colon < o.size() &&
                 (o[colon] == ' ' || o[colon] == '\t' || o[colon] == '\n' ||
                  o[colon] == '\r'))
            colon++;
          if (colon < o.size() && o[colon] == ':') return colon + 1;
          // else: the string was a value equal to the key name; keep
          // scanning for the real key.
        }
        i = close;
      }
    }
    return std::string_view::npos;
  }
  static bool topNum(std::string_view o, std::string_view key, float& out) {
    size_t at = topField(o, key);
    if (at == std::string_view::npos) return false;
    // strtof needs NUL termination; copy a bounded window.
    char buf[64];
    size_t n = std::min(o.size() - at, sizeof(buf) - 1);
    std::string tmp(o.substr(at, n));
    char* e = nullptr;
    out = std::strtof(tmp.c_str(), &e);  // may yield inf/nan: clamped by callers
    return e != tmp.c_str();
  }
  static bool topString(std::string_view o, std::string_view key,
                        std::string& out, size_t maxLen = 64) {
    size_t at = topField(o, key);
    if (at == std::string_view::npos) return false;
    size_t q1 = o.find('"', at);
    if (q1 == std::string_view::npos) return false;
    // The value must be a string, not a later key: only whitespace
    // may precede the opening quote.
    for (size_t i = at; i < q1; i++)
      if (o[i] != ' ' && o[i] != '\t' && o[i] != '\n' && o[i] != '\r')
        return false;
    out.clear();
    for (size_t i = q1 + 1; i < o.size() && o[i] != '"'; i++) {
      if (out.size() >= maxLen) break;
      auto c = static_cast<unsigned char>(o[i]);
      out += (c >= 0x20 && c < 0x7F) ? o[i] : '?';
    }
    return true;
  }
  static bool topBool(std::string_view o, std::string_view key, bool& out) {
    size_t at = topField(o, key);
    if (at == std::string_view::npos) return false;
    while (at < o.size() && (o[at] == ' ' || o[at] == '\t')) at++;
    if (o.substr(at, 4) == "true") { out = true; return true; }
    if (o.substr(at, 5) == "false") { out = false; return true; }
    return false;
  }
  static float coord(std::string_view o, const char* key, float fallback) {
    float v;
    return topNum(o, key, v) ? bounds::clampCoord(v) : fallback;
  }
  static float sizeOf(std::string_view o, const char* a, const char* b,
                      float fallback) {
    float v;
    if (topNum(o, a, v) || topNum(o, b, v))
      return bounds::clampFinite(v, 0.f, bounds::kMaxObjectSize, fallback);
    return fallback;
  }
  // "#rrggbb" / "#rgb" -> Color. Anything else leaves `out` untouched.
  static bool parseHexColor(const std::string& s, Color& out) {
    if (s.size() != 7 && s.size() != 4) return false;
    if (s[0] != '#') return false;
    auto nib = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return c - 'a' + 10;
      if (c >= 'A' && c <= 'F') return c - 'A' + 10;
      return -1;
    };
    if (s.size() == 7) {
      int r1 = nib(s[1]), r2 = nib(s[2]), g1 = nib(s[3]), g2 = nib(s[4]),
          b1 = nib(s[5]), b2 = nib(s[6]);
      if ((r1 | r2 | g1 | g2 | b1 | b2) < 0) return false;
      out = Color{static_cast<uint8_t>(r1 * 16 + r2),
                  static_cast<uint8_t>(g1 * 16 + g2),
                  static_cast<uint8_t>(b1 * 16 + b2), 255};
    } else {
      int r = nib(s[1]), g = nib(s[2]), b = nib(s[3]);
      if ((r | g | b) < 0) return false;
      out = Color{static_cast<uint8_t>(r * 17), static_cast<uint8_t>(g * 17),
                  static_cast<uint8_t>(b * 17), 255};
    }
    return true;
  }
  // Brace-matched object text starting at s[at]=='{', or empty.
  static std::string_view objectAt(std::string_view s, size_t at) {
    if (at >= s.size() || s[at] != '{') return {};
    int depth = 0;
    bool inStr = false;
    for (size_t i = at; i < s.size(); i++) {
      char c = s[i];
      if (inStr) {
        if (c == '\\') i++;
        else if (c == '"') inStr = false;
        continue;
      }
      if (c == '"') inStr = true;
      else if (c == '{') depth++;
      else if (c == '}' && --depth == 0)
        return s.substr(at, i - at + 1);
    }
    return {};
  }
  // Object text for a top-level `"key": {...}` of the scene root.
  static std::string_view rootObject(const std::string& s, const char* key) {
    size_t at = topField(std::string_view(s), key);
    if (at == std::string_view::npos) return {};
    size_t brace = s.find('{', at);
    if (brace == std::string::npos) return {};
    return objectAt(s, brace);
  }
  static std::vector<SceneObject> array(const std::string& s,
                                        const std::string& key) {
    std::vector<SceneObject> out;
    size_t at = topField(std::string_view(s), key);
    if (at == std::string_view::npos) return out;
    size_t b = s.find('[', at);
    if (b == std::string::npos) return out;
    size_t i = b;
    int depth = 0;
    bool inStr = false;
    while (i < s.size()) {
      char c = s[i];
      if (inStr) {
        if (c == '\\') i++;
        else if (c == '"') inStr = false;
        i++;
        continue;
      }
      if (c == '"') inStr = true;
      else if (c == '[') depth++;
      else if (c == ']' && --depth == 0) break;
      else if (c == '{' && depth == 1) {
        std::string_view o = objectAt(s, i);
        if (o.empty()) break;  // unterminated: stop, never rescan
        if (o.size() <= 65536 && out.size() < bounds::kMaxSceneArrayItems) {
          SceneObject so;
          so.pos = {coord(o, "x", 0), coord(o, "y", 0), coord(o, "z", 0)};
          // Objects: sx/sy/sz. Platforms: w/h/d (width/height/depth).
          so.size = {sizeOf(o, "sx", "w", 1), sizeOf(o, "sy", "h", 1),
                     sizeOf(o, "sz", "d", 1)};
          topString(o, "type", so.type);
          topString(o, "texture", so.texture);
          std::string hex;
          if (topString(o, "color", hex, 16))
            so.hasColor = parseHexColor(hex, so.color);
          float rot;
          if (topNum(o, "rotY", rot))
            so.rotY = bounds::clampFinite(rot, -3600.f, 3600.f, 0.f);
          if (topString(o, "paint", hex, 16)) so.hasPaint = parseHexColor(hex, so.paint);
          if (topString(o, "accent", hex, 16)) so.hasAccent = parseHexColor(hex, so.accent);
          if (topString(o, "color2", hex, 16)) so.hasColor2 = parseHexColor(hex, so.color2);
          topString(o, "sign", so.sign, 48);
          topString(o, "composite", so.composite, 64);
          so.parts = parseParts(o);
          { size_t g = topField(o, "goods");
            if (g != std::string_view::npos) {
              size_t e = o.find(']', g);
              std::string_view arr = o.substr(g, (e==std::string_view::npos?o.size():e)-g);
              for (size_t i=0;i+7<=arr.size() && so.goods.size()<8;i++)
                if (arr[i]=='#') { Color c; if (parseHexColor(std::string(arr.substr(i,7)), c)) so.goods.push_back(c); }
            } }
          bool solid = true;
          if (topBool(o, "solid", solid)) so.solid = solid;
          out.push_back(std::move(so));
        }
        i += o.size() - 1;
        if (out.size() >= bounds::kMaxSceneArrayItems) break;
      }
      i++;
    }
    return out;
  }

  static std::vector<ScenePart> parseParts(std::string_view holder) {
    std::vector<ScenePart> out;
    size_t at = topField(holder, "parts");
    if (at == std::string_view::npos) return out;
    size_t b = holder.find('[', at);
    if (b == std::string::npos) return out;
    size_t i = b; int depth = 0; bool inStr = false;
    while (i < holder.size()) {
      char c = holder[i];
      if (inStr) { if (c=='\\') i++; else if (c=='"') inStr=false; i++; continue; }
      if (c=='"') inStr=true;
      else if (c=='[') depth++;
      else if (c==']' && --depth==0) break;
      else if (c=='{' && depth==1) {
        std::string_view o = objectAt(holder, i);
        if (o.empty()) break;
        if (out.size() < 256) {
          ScenePart part;
          topString(o, "shape", part.shape, 16);
          auto num=[&](const char* k, float fb){ float v; return topNum(o,k,v)?bounds::clampFinite(v,-100.f,100.f,fb):fb; };
          part.pos={num("x",0),num("y",0),num("z",0)};
          part.size={num("sx",1),num("sy",1),num("sz",1)};
          part.end={num("x2",0),num("y2",0),num("z2",0)};
          part.r=num("r",0); part.pitch=num("pitch",0);
          part.shade=bounds::clampFinite(num("shade",1),0.f,4.f,1.f);
          part.seg=int(bounds::clampFinite(num("seg",0),0.f,32.f,0.f));
          topString(o, "color", part.color, 16);
          topString(o, "texture", part.texture, 32);
          out.push_back(std::move(part));
        }
        i += o.size()-1;
      }
      i++;
    }
    return out;
  }
  static std::map<std::string, std::vector<ScenePart>> parseComposites(
      const std::string& json) {
    std::map<std::string, std::vector<ScenePart>> out;
    std::string_view root = rootObject(json, "composites");
    if (root.empty()) return out;
    size_t i = 1;
    while (i < root.size() && out.size() < 128) {
      size_t q1 = root.find('"', i);
      if (q1 == std::string_view::npos) break;
      size_t q2 = root.find('"', q1+1);
      if (q2 == std::string_view::npos) break;
      std::string key(root.substr(q1+1, q2-q1-1));
      size_t brace = root.find('{', q2);
      if (brace == std::string_view::npos) break;
      std::string_view body = objectAt(root, brace);
      if (body.empty()) break;
      if (!key.empty() && key.size() <= 64)
        out[key] = parseParts(body);
      i = brace + body.size();
    }
    return out;
  }

 public:
  static LoadedScene load(const std::string& json) {
    LoadedScene sc;
    if (json.empty() || json.size() > bounds::kMaxSceneBytes) return sc;
    std::string format;
    if (!topString(std::string_view(json), "format", format) ||
        format != "3d")
      return sc;
    float v;
    if (topNum(std::string_view(json), "version", v))
      sc.version = static_cast<int>(bounds::clampFinite(v, 0.f, 1000.f, 0.f));
    topString(std::string_view(json), "name", sc.name, 128);
    if (std::string_view spawn = rootObject(json, "spawn"); !spawn.empty())
      sc.spawn = {coord(spawn, "x", 0), coord(spawn, "y", 1),
                  coord(spawn, "z", 0)};
    if (topNum(std::string_view(json), "voidY", v))
      sc.voidY = bounds::clampFinite(v, -1000.f, 1000.f, -20.f);
    if (std::string_view b = rootObject(json, "bounds"); !b.empty()) {
      float minX, maxX, minZ, maxZ;
      if (topNum(b, "minX", minX) && topNum(b, "maxX", maxX) &&
          topNum(b, "minZ", minZ) && topNum(b, "maxZ", maxZ) &&
          std::isfinite(minX) && std::isfinite(maxX) && std::isfinite(minZ) &&
          std::isfinite(maxZ) && minX < maxX && minZ < maxZ) {
        sc.hasBounds = true;
        sc.minX = bounds::clampCoord(minX);
        sc.maxX = bounds::clampCoord(maxX);
        sc.minZ = bounds::clampCoord(minZ);
        sc.maxZ = bounds::clampCoord(maxZ);
      }
    }
    if (std::string_view sky = rootObject(json, "sky"); !sky.empty()) {
      std::string hex;
      if (topString(sky, "color", hex, 16)) parseHexColor(hex, sc.sky);
      if (topNum(sky, "fog", v))
        sc.fog = bounds::clampFinite(v, 0.f, 10000.f, 0.f);
    }
    sc.composites = parseComposites(json);
    sc.platforms = array(json, "platforms");
    sc.objects = array(json, "objects");
    for (auto& o : sc.objects)
      if (o.parts.empty() && !o.composite.empty()) {
        auto it = sc.composites.find(o.composite);
        if (it != sc.composites.end()) o.parts = it->second;
      }
    for (const auto& cp : array(json, "checkpoints"))
      sc.checkpoints.push_back(cp.pos);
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
