#pragma once
// Rigged-character glTF 2.0 / GLB loader (native increment).
//
// Dependency-free, bounded, CPU-side only: parses + validates untrusted
// developer assets into plain structs, and provides pure skinning /
// animation-sampling math. It does NOT upload to the GPU, does NOT fetch
// external URIs (ever), and is not a renderer. GPU skinning and a real
// platform Boy/Girl rig asset are still pending -- nothing here claims
// otherwise.
//
// Protected characters: exactly two platform characters exist (Boy/Girl).
// A model loaded through the developer entry points is permanently marked
// AssetTrust::DeveloperUntrusted and can only be assigned Prop/Npc roles.
// Binding as a protected character requires a PlatformAssetId from the
// closed allowlist enum below plus a model loaded through
// loadPlatformCharacter(); a developer-supplied string/id can never
// become a PlatformAssetId, so there is no path for a developer glTF to
// replace Boy/Girl model, rig, movement, or animation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gv/bounds.hpp"
#include "gv/math.hpp"

namespace gv::gltf {

// ---------------------------------------------------------------- caps
struct Limits {
  std::size_t max_file_bytes = 32u << 20;    // whole GLB / glTF document
  std::size_t max_json_bytes = 8u << 20;
  std::size_t max_data_uri_bytes = 16u << 20;  // decoded, per buffer
  std::size_t max_buffers = 16;
  std::size_t max_buffer_views = 4096;
  std::size_t max_accessors = 4096;
  std::size_t max_nodes = 4096;
  std::size_t max_node_depth = 128;
  std::size_t max_meshes = 1024;
  std::size_t max_primitives_total = 4096;
  std::size_t max_vertices_total = 1'000'000;
  std::size_t max_indices_total = 3'000'000;
  std::size_t max_skins = 64;
  std::size_t max_joints_per_skin = 128;
  std::size_t max_animations = 64;
  std::size_t max_channels_per_animation = 1024;
  std::size_t max_keyframes_per_sampler = 100'000;
  std::size_t max_name_bytes = 256;
  float max_coord = bounds::kMaxCoord;
};

enum class Error {
  Ok = 0,
  TooLarge,
  Truncated,
  BadMagic,
  BadVersion,
  BadChunk,
  BadJson,
  Unsupported,       // valid glTF feature we deliberately do not implement
  ExternalUri,       // any non-data: URI (never fetched)
  OutOfBounds,       // accessor/bufferView/index escaping its buffer/mesh
  Overflow,          // integer overflow in size/offset arithmetic
  InvalidReference,  // index into nodes/meshes/skins/... out of range
  InvalidValue,      // NaN/inf, negative weight, bad enum, cycle, ...
  ProtectedCharacterRefused,
};

inline const char* errorName(Error e) {
  switch (e) {
    case Error::Ok: return "ok";
    case Error::TooLarge: return "too_large";
    case Error::Truncated: return "truncated";
    case Error::BadMagic: return "bad_magic";
    case Error::BadVersion: return "bad_version";
    case Error::BadChunk: return "bad_chunk";
    case Error::BadJson: return "bad_json";
    case Error::Unsupported: return "unsupported";
    case Error::ExternalUri: return "external_uri";
    case Error::OutOfBounds: return "out_of_bounds";
    case Error::Overflow: return "overflow";
    case Error::InvalidReference: return "invalid_reference";
    case Error::InvalidValue: return "invalid_value";
    case Error::ProtectedCharacterRefused: return "protected_character_refused";
  }
  return "unknown";
}

// ------------------------------------------------------- protected guard
enum class AssetTrust { DeveloperUntrusted, Platform };
enum class ProtectedCharacter { Boy, Girl };
// Closed allowlist of platform-owned character assets. Adding a value is
// a platform code change, never something a developer package can do.
enum class PlatformAssetId { BoyV1, GirlV1 };
enum class ModelRole { Prop, Npc, ProtectedPlayerCharacter };

inline std::optional<ProtectedCharacter> characterFor(PlatformAssetId id) {
  switch (id) {
    case PlatformAssetId::BoyV1: return ProtectedCharacter::Boy;
    case PlatformAssetId::GirlV1: return ProtectedCharacter::Girl;
  }
  return std::nullopt;
}

// ----------------------------------------------------------------- math
struct Vec2 { float x = 0, y = 0; };
struct Quat {
  float x = 0, y = 0, z = 0, w = 1;
  bool isFinite() const {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
           std::isfinite(w);
  }
  float length() const { return std::hypot(std::hypot(x, y), std::hypot(z, w)); }
  Quat normalized() const {
    float l = length();
    if (!std::isfinite(l) || l <= 1e-8f) return {};
    return {x / l, y / l, z / l, w / l};
  }
};
inline Vec3 lerpVec3(Vec3 a, Vec3 b, float t) {
  t = bounds::clampFinite(t, 0.f, 1.f, 0.f);
  return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
          a.z + (b.z - a.z) * t};
}
inline Quat slerpQuat(Quat a, Quat b, float t) {
  t = bounds::clampFinite(t, 0.f, 1.f, 0.f);
  a = a.normalized();
  b = b.normalized();
  float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  if (dot < 0.f) {  // shortest arc
    b = {-b.x, -b.y, -b.z, -b.w};
    dot = -dot;
  }
  dot = std::min(dot, 1.f);
  if (dot > 0.9995f) {  // near-parallel: nlerp is accurate enough
    return Quat{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t}
        .normalized();
  }
  float theta = std::acos(dot);
  float s = std::sin(theta);
  float wa = std::sin((1.f - t) * theta) / s;
  float wb = std::sin(t * theta) / s;
  return Quat{a.x * wa + b.x * wb, a.y * wa + b.y * wb,
              a.z * wa + b.z * wb, a.w * wa + b.w * wb}
      .normalized();
}

// Column-major 4x4, matching glTF matrix / inverse-bind-matrix layout.
struct Mat4 {
  std::array<float, 16> m{};
  static Mat4 identity() {
    Mat4 r{};
    r.m = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    return r;
  }
  bool isFinite() const {
    for (float v : m)
      if (!std::isfinite(v)) return false;
    return true;
  }
};
inline Mat4 multiply(const Mat4& a, const Mat4& b) {  // a * b
  Mat4 r{};
  for (int c = 0; c < 4; ++c)
    for (int row = 0; row < 4; ++row) {
      float s = 0;
      for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
      r.m[c * 4 + row] = s;
    }
  return r;
}
inline Mat4 mat4FromTrs(Vec3 t, Quat q, Vec3 s) {
  q = q.normalized();
  float x = q.x, y = q.y, z = q.z, w = q.w;
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, xz = x * z, yz = y * z;
  float wx = w * x, wy = w * y, wz = w * z;
  Mat4 r = Mat4::identity();
  r.m[0] = (1 - 2 * (yy + zz)) * s.x;
  r.m[1] = 2 * (xy + wz) * s.x;
  r.m[2] = 2 * (xz - wy) * s.x;
  r.m[4] = 2 * (xy - wz) * s.y;
  r.m[5] = (1 - 2 * (xx + zz)) * s.y;
  r.m[6] = 2 * (yz + wx) * s.y;
  r.m[8] = 2 * (xz + wy) * s.z;
  r.m[9] = 2 * (yz - wx) * s.z;
  r.m[10] = (1 - 2 * (xx + yy)) * s.z;
  r.m[12] = t.x;
  r.m[13] = t.y;
  r.m[14] = t.z;
  return r;
}
inline Vec3 transformPoint(const Mat4& a, Vec3 p) {
  float x = a.m[0] * p.x + a.m[4] * p.y + a.m[8] * p.z + a.m[12];
  float y = a.m[1] * p.x + a.m[5] * p.y + a.m[9] * p.z + a.m[13];
  float z = a.m[2] * p.x + a.m[6] * p.y + a.m[10] * p.z + a.m[14];
  float w = a.m[3] * p.x + a.m[7] * p.y + a.m[11] * p.z + a.m[15];
  if (std::isfinite(w) && std::fabs(w) > 1e-8f && w != 1.f) {
    x /= w; y /= w; z /= w;
  }
  return {x, y, z};
}
inline Vec3 transformDirection(const Mat4& a, Vec3 p) {
  return {a.m[0] * p.x + a.m[4] * p.y + a.m[8] * p.z,
          a.m[1] * p.x + a.m[5] * p.y + a.m[9] * p.z,
          a.m[2] * p.x + a.m[6] * p.y + a.m[10] * p.z};
}

// ---------------------------------------------------------------- model
struct NodePose {
  Vec3 translation{};
  Quat rotation{};
  Vec3 scale{1, 1, 1};
};
struct Node {
  std::string name;
  std::vector<int> children;
  NodePose pose;
  std::optional<Mat4> matrix;  // if set, pose is ignored (glTF rule)
  int mesh = -1;
  int skin = -1;
};
struct Primitive {
  std::vector<Vec3> positions;
  std::vector<Vec3> normals;   // empty if absent
  std::vector<Vec2> uvs;       // empty if absent
  std::vector<std::uint32_t> indices;
  std::vector<std::array<std::uint16_t, 4>> joints;  // empty if unskinned
  std::vector<std::array<float, 4>> weights;         // empty if unskinned
  bool skinned() const { return !joints.empty(); }
};
struct Mesh {
  std::string name;
  std::vector<Primitive> primitives;
};
struct Skin {
  std::string name;
  std::vector<int> joints;                 // node indices, <=128
  std::vector<Mat4> inverse_bind_matrices; // same length as joints
  int skeleton = -1;
};
enum class AnimPath { Translation, Rotation, Scale };
enum class Interpolation { Linear, Step };
struct AnimSampler {
  std::vector<float> times;   // seconds, non-decreasing, >= 0
  std::vector<float> values;  // 3 (T/S) or 4 (R) floats per keyframe
  Interpolation interpolation = Interpolation::Linear;
};
struct AnimChannel {
  int sampler = -1;
  int node = -1;
  AnimPath path = AnimPath::Translation;
};
struct Animation {
  std::string name;
  std::vector<AnimSampler> samplers;
  std::vector<AnimChannel> channels;
  float duration = 0;
};
struct Model {
  AssetTrust trust = AssetTrust::DeveloperUntrusted;
  std::optional<PlatformAssetId> platform_id;  // set only for platform loads
  std::vector<Node> nodes;
  std::vector<int> scene_roots;
  std::vector<Mesh> meshes;
  std::vector<Skin> skins;
  std::vector<Animation> animations;
  std::size_t total_vertices = 0;
  std::size_t total_indices = 0;
};
struct LoadResult {
  bool ok = false;
  Error error = Error::BadJson;
  std::string message;
  Model model;
};

// Role assignment is the enforcement point: developer models may be props
// or NPCs, never the protected player character.
inline Error assignModelRole(const Model& model, ModelRole role) {
  if (role != ModelRole::ProtectedPlayerCharacter) return Error::Ok;
  if (model.trust != AssetTrust::Platform || !model.platform_id ||
      !characterFor(*model.platform_id))
    return Error::ProtectedCharacterRefused;
  return Error::Ok;
}
// Bind a specific protected character. Refuses developer models outright,
// and refuses a platform asset bound to the wrong character (Boy asset
// cannot stand in for Girl or vice versa).
inline Error bindProtectedCharacter(ProtectedCharacter who,
                                    const Model& model) {
  if (assignModelRole(model, ModelRole::ProtectedPlayerCharacter) !=
      Error::Ok)
    return Error::ProtectedCharacterRefused;
  if (characterFor(*model.platform_id) != who)
    return Error::ProtectedCharacterRefused;
  return Error::Ok;
}

namespace detail {

// ---------------------------------------------------------- mini JSON
// Bounded recursive-descent JSON: depth/node/string caps, no duplicate-key
// tricks relied upon (first match wins on lookup), numbers must be finite.
struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool boolean = false;
  double number = 0;
  std::string str;
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> fields;
  const Json* find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& f : fields)
      if (f.first == key) return &f.second;
    return nullptr;
  }
  bool isObject() const { return type == Type::Object; }
  bool isArray() const { return type == Type::Array; }
};

struct JsonParser {
  std::string_view s;
  std::size_t pos = 0;
  std::size_t nodes_left = 400'000;
  static constexpr std::size_t kMaxDepth = 64;
  static constexpr std::size_t kMaxString = 1u << 20;

  void ws() {
    while (pos < s.size() &&
           (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' ||
            s[pos] == '\r'))
      ++pos;
  }
  bool consume(char c) {
    ws();
    if (pos < s.size() && s[pos] == c) { ++pos; return true; }
    return false;
  }
  bool literal(std::string_view lit) {
    if (s.substr(pos, lit.size()) == lit) { pos += lit.size(); return true; }
    return false;
  }
  bool parseString(std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
      char c = s[pos++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return false;
      if (c != '\\') {
        out += c;
      } else {
        if (pos >= s.size()) return false;
        char e = s[pos++];
        switch (e) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            auto hex4 = [&](std::uint32_t& v) {
              if (pos + 4 > s.size()) return false;
              v = 0;
              for (int i = 0; i < 4; ++i) {
                char h = s[pos++];
                v <<= 4;
                if (h >= '0' && h <= '9') v |= std::uint32_t(h - '0');
                else if (h >= 'a' && h <= 'f') v |= std::uint32_t(h - 'a' + 10);
                else if (h >= 'A' && h <= 'F') v |= std::uint32_t(h - 'A' + 10);
                else return false;
              }
              return true;
            };
            std::uint32_t cp = 0;
            if (!hex4(cp)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF) {  // surrogate pair
              if (pos + 2 > s.size() || s[pos] != '\\' || s[pos + 1] != 'u')
                return false;
              pos += 2;
              std::uint32_t lo = 0;
              if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
              return false;
            }
            if (cp < 0x80) {
              out += static_cast<char>(cp);
            } else if (cp < 0x800) {
              out += static_cast<char>(0xC0 | (cp >> 6));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            } else if (cp < 0x10000) {
              out += static_cast<char>(0xE0 | (cp >> 12));
              out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
              out += static_cast<char>(0xF0 | (cp >> 18));
              out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
              out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            }
            break;
          }
          default: return false;
        }
      }
      if (out.size() > kMaxString) return false;
    }
    return false;  // unterminated
  }
  bool parseNumber(double& out) {
    std::size_t start = pos;
    if (pos < s.size() && s[pos] == '-') ++pos;
    if (pos >= s.size()) return false;
    if (s[pos] == '0') {
      ++pos;
    } else if (s[pos] >= '1' && s[pos] <= '9') {
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    } else {
      return false;
    }
    if (pos < s.size() && s[pos] == '.') {
      ++pos;
      if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
      ++pos;
      if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
      if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    // Manual conversion: locale-independent, overflow -> non-finite check.
    std::string_view tok = s.substr(start, pos - start);
    bool neg = tok[0] == '-';
    if (neg) tok.remove_prefix(1);
    double v = 0;
    std::size_t i = 0;
    for (; i < tok.size() && tok[i] >= '0' && tok[i] <= '9'; ++i)
      v = v * 10 + (tok[i] - '0');
    if (i < tok.size() && tok[i] == '.') {
      ++i;
      double place = 0.1;
      for (; i < tok.size() && tok[i] >= '0' && tok[i] <= '9'; ++i) {
        v += (tok[i] - '0') * place;
        place *= 0.1;
      }
    }
    long exp10 = 0;
    if (i < tok.size() && (tok[i] == 'e' || tok[i] == 'E')) {
      ++i;
      bool eneg = false;
      if (i < tok.size() && (tok[i] == '+' || tok[i] == '-'))
        eneg = tok[i++] == '-';
      for (; i < tok.size() && tok[i] >= '0' && tok[i] <= '9'; ++i) {
        exp10 = exp10 * 10 + (tok[i] - '0');
        if (exp10 > 400) return false;  // would be inf / 0 anyway
      }
      if (eneg) exp10 = -exp10;
    }
    v *= std::pow(10.0, static_cast<double>(exp10));
    out = neg ? -v : v;
    return std::isfinite(out);
  }
  bool parseValue(Json& out, std::size_t depth) {
    if (depth > kMaxDepth || nodes_left == 0) return false;
    --nodes_left;
    ws();
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '{') {
      ++pos;
      out.type = Json::Type::Object;
      if (consume('}')) return true;
      while (true) {
        ws();
        std::string key;
        if (!parseString(key)) return false;
        if (!consume(':')) return false;
        Json v;
        if (!parseValue(v, depth + 1)) return false;
        out.fields.emplace_back(std::move(key), std::move(v));
        if (out.fields.size() > 100'000) return false;
        if (consume('}')) return true;
        if (!consume(',')) return false;
      }
    }
    if (c == '[') {
      ++pos;
      out.type = Json::Type::Array;
      if (consume(']')) return true;
      while (true) {
        Json v;
        if (!parseValue(v, depth + 1)) return false;
        out.items.push_back(std::move(v));
        if (out.items.size() > 200'000) return false;
        if (consume(']')) return true;
        if (!consume(',')) return false;
      }
    }
    if (c == '"') {
      out.type = Json::Type::String;
      return parseString(out.str);
    }
    if (literal("true")) { out.type = Json::Type::Bool; out.boolean = true; return true; }
    if (literal("false")) { out.type = Json::Type::Bool; out.boolean = false; return true; }
    if (literal("null")) { out.type = Json::Type::Null; return true; }
    out.type = Json::Type::Number;
    return parseNumber(out.number);
  }
  bool parse(Json& out) {
    if (!parseValue(out, 0)) return false;
    ws();
    return pos == s.size();
  }
};

// ------------------------------------------------------------- helpers
inline bool getU64(const Json& obj, const char* key, std::uint64_t& out,
                   std::uint64_t fallback, bool& present) {
  present = false;
  const Json* v = obj.find(key);
  if (!v) { out = fallback; return true; }
  present = true;
  if (v->type != Json::Type::Number || v->number < 0 ||
      v->number > 9007199254740991.0 || std::floor(v->number) != v->number)
    return false;
  out = static_cast<std::uint64_t>(v->number);
  return true;
}
inline bool getIndex(const Json& obj, const char* key, int& out) {
  out = -1;
  const Json* v = obj.find(key);
  if (!v) return true;
  if (v->type != Json::Type::Number || v->number < 0 ||
      v->number > std::numeric_limits<int>::max() ||
      std::floor(v->number) != v->number)
    return false;
  out = static_cast<int>(v->number);
  return true;
}
inline std::string getName(const Json& obj, std::size_t cap) {
  const Json* v = obj.find("name");
  if (!v || v->type != Json::Type::String) return {};
  return v->str.substr(0, cap);
}
inline bool finiteFloats(const Json* arr, std::size_t n, float* out) {
  if (!arr || !arr->isArray() || arr->items.size() != n) return false;
  for (std::size_t i = 0; i < n; ++i) {
    const Json& v = arr->items[i];
    if (v.type != Json::Type::Number || !std::isfinite(v.number) ||
        v.number > std::numeric_limits<float>::max() ||
        v.number < -std::numeric_limits<float>::max())
      return false;
    out[i] = static_cast<float>(v.number);
  }
  return true;
}

inline int base64Val(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}
// Decode a data: URI (base64 only). Anything else is an external URI and
// is refused -- this loader never touches the network or filesystem.
inline Error decodeDataUri(std::string_view uri, std::size_t cap,
                           std::vector<std::uint8_t>& out) {
  if (!uri.starts_with("data:")) return Error::ExternalUri;
  std::size_t comma = uri.find(',');
  if (comma == std::string_view::npos) return Error::InvalidValue;
  std::string_view meta = uri.substr(5, comma - 5);
  if (!meta.ends_with(";base64")) return Error::Unsupported;
  std::string_view b64 = uri.substr(comma + 1);
  if (b64.size() % 4 != 0) return Error::InvalidValue;
  std::size_t decoded_cap = (b64.size() / 4) * 3;
  if (decoded_cap > cap) return Error::TooLarge;
  out.clear();
  out.reserve(decoded_cap);
  for (std::size_t i = 0; i < b64.size(); i += 4) {
    int v[4];
    int pad = 0;
    for (int k = 0; k < 4; ++k) {
      char c = b64[i + k];
      if (c == '=') { v[k] = 0; ++pad; }
      else {
        if (pad) return Error::InvalidValue;
        v[k] = base64Val(c);
        if (v[k] < 0) return Error::InvalidValue;
      }
    }
    if (pad > 2) return Error::InvalidValue;
    std::uint32_t triple = (std::uint32_t(v[0]) << 18) |
                           (std::uint32_t(v[1]) << 12) |
                           (std::uint32_t(v[2]) << 6) | std::uint32_t(v[3]);
    out.push_back(static_cast<std::uint8_t>(triple >> 16));
    if (pad < 2) out.push_back(static_cast<std::uint8_t>(triple >> 8));
    if (pad < 1) out.push_back(static_cast<std::uint8_t>(triple));
  }
  if (out.size() > cap) return Error::TooLarge;
  return Error::Ok;
}

struct BufferViewInfo {
  int buffer = -1;
  std::uint64_t offset = 0, length = 0, stride = 0;  // stride 0 = packed
};
struct AccessorInfo {
  int buffer_view = -1;
  std::uint64_t offset = 0, count = 0;
  int component_type = 0;
  int components = 0;
  bool normalized = false;
};

inline int componentSize(int ct) {
  switch (ct) {
    case 5120: case 5121: return 1;   // byte / ubyte
    case 5122: case 5123: return 2;   // short / ushort
    case 5125: case 5126: return 4;   // uint / float
    default: return 0;
  }
}
inline int typeComponents(std::string_view t) {
  if (t == "SCALAR") return 1;
  if (t == "VEC2") return 2;
  if (t == "VEC3") return 3;
  if (t == "VEC4") return 4;
  if (t == "MAT4") return 16;
  return 0;  // MAT2/MAT3 unsupported here
}

struct Loader {
  Limits lim;
  std::vector<std::vector<std::uint8_t>> buffers;  // owned decoded bytes
  std::vector<BufferViewInfo> views;
  std::vector<AccessorInfo> accessors;
  Error err = Error::Ok;
  std::string msg;
  bool fail(Error e, std::string m) { err = e; msg = std::move(m); return false; }

  // Raw pointer to element i, component c of an accessor, bounds-checked
  // once up front by validateAccessor(); still slice-checked here.
  const std::uint8_t* elemPtr(const AccessorInfo& a, std::uint64_t i) const {
    const BufferViewInfo& v = views[std::size_t(a.buffer_view)];
    const auto& buf = buffers[std::size_t(v.buffer)];
    std::uint64_t elem = std::uint64_t(componentSize(a.component_type)) *
                         std::uint64_t(a.components);
    std::uint64_t stride = v.stride ? v.stride : elem;
    std::uint64_t off = v.offset + a.offset + i * stride;
    if (off > buf.size() || elem > buf.size() - off) return nullptr;
    return buf.data() + off;
  }
  bool validateAccessor(const AccessorInfo& a) {
    if (a.buffer_view < 0 ||
        std::size_t(a.buffer_view) >= views.size())
      return fail(Error::InvalidReference, "accessor bufferView");
    const BufferViewInfo& v = views[std::size_t(a.buffer_view)];
    std::uint64_t elem = std::uint64_t(componentSize(a.component_type)) *
                         std::uint64_t(a.components);
    if (elem == 0) return fail(Error::Unsupported, "accessor type");
    if (v.stride && (v.stride < elem || v.stride > 252 || v.stride % 4))
      return fail(Error::InvalidValue, "bufferView byteStride");
    if (a.count == 0) return true;
    std::uint64_t stride = v.stride ? v.stride : elem;
    std::uint64_t span = 0, total = 0;
    if (!bounds::checkedMul(a.count - 1, stride, span) ||
        !bounds::checkedAdd(span, elem, span) ||
        !bounds::checkedAdd(a.offset, span, total))
      return fail(Error::Overflow, "accessor size");
    if (total > v.length)
      return fail(Error::OutOfBounds, "accessor escapes bufferView");
    return true;
  }
  // Read one component as float (normalized ints mapped to [0,1]/[-1,1]).
  bool readFloat(const AccessorInfo& a, std::uint64_t i, int c, float& out) {
    const std::uint8_t* p = elemPtr(a, i);
    if (!p) return fail(Error::OutOfBounds, "accessor read");
    p += std::size_t(c) * std::size_t(componentSize(a.component_type));
    auto rd16 = [&] {
      std::uint16_t v;
      std::memcpy(&v, p, 2);
      return v;
    };
    auto rd32 = [&] {
      std::uint32_t v;
      std::memcpy(&v, p, 4);
      return v;
    };
    switch (a.component_type) {
      case 5126: { float f; std::memcpy(&f, p, 4); out = f; break; }
      case 5121: out = a.normalized ? p[0] / 255.f : float(p[0]); break;
      case 5123: out = a.normalized ? rd16() / 65535.f : float(rd16()); break;
      case 5125: out = float(rd32()); break;
      case 5120: {
        auto v = static_cast<std::int8_t>(p[0]);
        out = a.normalized ? std::max(v / 127.f, -1.f) : float(v);
        break;
      }
      case 5122: {
        auto v = static_cast<std::int16_t>(rd16());
        out = a.normalized ? std::max(v / 32767.f, -1.f) : float(v);
        break;
      }
      default: return fail(Error::Unsupported, "componentType");
    }
    return std::isfinite(out) ||
           fail(Error::InvalidValue, "non-finite attribute");
  }
  bool readUint(const AccessorInfo& a, std::uint64_t i, std::uint32_t& out) {
    const std::uint8_t* p = elemPtr(a, i);
    if (!p) return fail(Error::OutOfBounds, "index read");
    switch (a.component_type) {
      case 5121: out = p[0]; return true;
      case 5123: { std::uint16_t v; std::memcpy(&v, p, 2); out = v; return true; }
      case 5125: { std::uint32_t v; std::memcpy(&v, p, 4); out = v; return true; }
      default: return fail(Error::Unsupported, "index componentType");
    }
  }
};

inline bool parseDocument(Loader& L, const Json& root,
                          std::optional<std::span<const std::uint8_t>> bin,
                          Model& model) {
  if (!root.isObject()) return L.fail(Error::BadJson, "root not object");
  const Json* asset = root.find("asset");
  const Json* version = asset ? asset->find("version") : nullptr;
  if (!version || version->type != Json::Type::String ||
      !version->str.starts_with("2."))
    return L.fail(Error::BadVersion, "asset.version must be 2.x");
  if (root.find("extensionsRequired"))
    return L.fail(Error::Unsupported, "extensionsRequired not supported");

  // Images: never fetched; external URI is a hard refusal, data URI is
  // size-capped and otherwise ignored (textures are a later increment).
  if (const Json* images = root.find("images")) {
    if (!images->isArray() || images->items.size() > 1024)
      return L.fail(Error::InvalidValue, "images");
    for (const Json& img : images->items) {
      if (const Json* uri = img.find("uri")) {
        if (uri->type != Json::Type::String)
          return L.fail(Error::InvalidValue, "image uri");
        std::vector<std::uint8_t> scratch;
        Error e = decodeDataUri(uri->str, L.lim.max_data_uri_bytes, scratch);
        if (e != Error::Ok) return L.fail(e, "image uri refused");
      }
    }
  }

  // Buffers
  const Json* buffers = root.find("buffers");
  std::size_t nbuf = buffers && buffers->isArray() ? buffers->items.size() : 0;
  if (buffers && !buffers->isArray())
    return L.fail(Error::BadJson, "buffers");
  if (nbuf > L.lim.max_buffers) return L.fail(Error::TooLarge, "buffers");
  L.buffers.resize(nbuf);
  for (std::size_t i = 0; i < nbuf; ++i) {
    const Json& b = buffers->items[i];
    std::uint64_t declared = 0;
    bool present = false;
    if (!b.isObject() || !getU64(b, "byteLength", declared, 0, present) ||
        !present)
      return L.fail(Error::InvalidValue, "buffer byteLength");
    if (declared > L.lim.max_file_bytes)
      return L.fail(Error::TooLarge, "buffer byteLength");
    const Json* uri = b.find("uri");
    if (!uri) {
      // Only buffer 0 of a GLB may omit uri (it is the BIN chunk).
      if (i != 0 || !bin)
        return L.fail(Error::InvalidValue, "buffer without uri outside GLB");
      if (declared > bin->size())
        return L.fail(Error::OutOfBounds, "buffer 0 larger than BIN chunk");
      L.buffers[i].assign(bin->begin(),
                          bin->begin() + std::ptrdiff_t(declared));
    } else {
      if (uri->type != Json::Type::String)
        return L.fail(Error::InvalidValue, "buffer uri");
      Error e = decodeDataUri(uri->str, L.lim.max_data_uri_bytes,
                              L.buffers[i]);
      if (e != Error::Ok) return L.fail(e, "buffer uri refused");
      if (L.buffers[i].size() < declared)
        return L.fail(Error::Truncated, "data URI shorter than byteLength");
      L.buffers[i].resize(std::size_t(declared));
    }
  }

  // BufferViews
  const Json* views = root.find("bufferViews");
  if (views && !views->isArray()) return L.fail(Error::BadJson, "bufferViews");
  std::size_t nview = views ? views->items.size() : 0;
  if (nview > L.lim.max_buffer_views)
    return L.fail(Error::TooLarge, "bufferViews");
  L.views.resize(nview);
  for (std::size_t i = 0; i < nview; ++i) {
    const Json& v = views->items[i];
    BufferViewInfo& out = L.views[i];
    bool p1 = false, p2 = false;
    if (!v.isObject() || !getIndex(v, "buffer", out.buffer) ||
        out.buffer < 0 || std::size_t(out.buffer) >= nbuf ||
        !getU64(v, "byteOffset", out.offset, 0, p1) ||
        !getU64(v, "byteLength", out.length, 0, p2) || !p2 ||
        !getU64(v, "byteStride", out.stride, 0, p1))
      return L.fail(Error::InvalidValue, "bufferView fields");
    std::uint64_t end = 0;
    if (!bounds::checkedAdd(out.offset, out.length, end))
      return L.fail(Error::Overflow, "bufferView range");
    if (end > L.buffers[std::size_t(out.buffer)].size())
      return L.fail(Error::OutOfBounds, "bufferView escapes buffer");
  }

  // Accessors
  const Json* accs = root.find("accessors");
  if (accs && !accs->isArray()) return L.fail(Error::BadJson, "accessors");
  std::size_t nacc = accs ? accs->items.size() : 0;
  if (nacc > L.lim.max_accessors) return L.fail(Error::TooLarge, "accessors");
  L.accessors.resize(nacc);
  for (std::size_t i = 0; i < nacc; ++i) {
    const Json& a = accs->items[i];
    AccessorInfo& out = L.accessors[i];
    bool present = false;
    std::uint64_t ct = 0;
    if (!a.isObject() || a.find("sparse"))
      return L.fail(Error::Unsupported, "sparse accessors");
    const Json* type = a.find("type");
    if (!getIndex(a, "bufferView", out.buffer_view) ||
        !getU64(a, "byteOffset", out.offset, 0, present) ||
        !getU64(a, "count", out.count, 0, present) || !present ||
        !getU64(a, "componentType", ct, 0, present) || !present ||
        !type || type->type != Json::Type::String)
      return L.fail(Error::InvalidValue, "accessor fields");
    out.component_type = static_cast<int>(ct);
    out.components = typeComponents(type->str);
    if (componentSize(out.component_type) == 0 || out.components == 0)
      return L.fail(Error::Unsupported, "accessor component/type");
    if (const Json* n = a.find("normalized"))
      out.normalized = n->type == Json::Type::Bool && n->boolean;
    if (out.count > 100'000'000)
      return L.fail(Error::TooLarge, "accessor count");
    if (out.buffer_view >= 0 && !L.validateAccessor(out)) return false;
    if (out.buffer_view < 0 && out.count > 0)
      return L.fail(Error::Unsupported, "accessor without bufferView");
  }
  auto accAt = [&](int idx) -> const AccessorInfo* {
    if (idx < 0 || std::size_t(idx) >= L.accessors.size()) return nullptr;
    return &L.accessors[std::size_t(idx)];
  };

  // Meshes
  const Json* meshes = root.find("meshes");
  if (meshes && !meshes->isArray()) return L.fail(Error::BadJson, "meshes");
  std::size_t nmesh = meshes ? meshes->items.size() : 0;
  if (nmesh > L.lim.max_meshes) return L.fail(Error::TooLarge, "meshes");
  std::size_t prim_total = 0;
  model.meshes.resize(nmesh);
  for (std::size_t mi = 0; mi < nmesh; ++mi) {
    const Json& mj = meshes->items[mi];
    Mesh& mesh = model.meshes[mi];
    mesh.name = getName(mj, L.lim.max_name_bytes);
    const Json* prims = mj.find("primitives");
    if (!prims || !prims->isArray() || prims->items.empty())
      return L.fail(Error::InvalidValue, "mesh primitives");
    prim_total += prims->items.size();
    if (prim_total > L.lim.max_primitives_total)
      return L.fail(Error::TooLarge, "primitives");
    for (const Json& pj : prims->items) {
      Primitive prim;
      std::uint64_t mode = 4;
      bool present = false;
      if (!getU64(pj, "mode", mode, 4, present) || mode != 4)
        return L.fail(Error::Unsupported, "only TRIANGLES primitives");
      const Json* attrs = pj.find("attributes");
      if (!attrs || !attrs->isObject())
        return L.fail(Error::InvalidValue, "primitive attributes");
      auto attrIdx = [&](const char* key) {
        int idx = -1;
        if (!getIndex(*attrs, key, idx)) return -2;
        return idx;
      };
      int pos_i = attrIdx("POSITION");
      const AccessorInfo* pos = accAt(pos_i);
      if (!pos || pos->component_type != 5126 || pos->components != 3)
        return L.fail(Error::InvalidValue, "POSITION must be float VEC3");
      if (pos->count == 0 ||
          pos->count > L.lim.max_vertices_total - model.total_vertices)
        return L.fail(Error::TooLarge, "vertex cap");
      std::size_t nv = std::size_t(pos->count);
      prim.positions.resize(nv);
      for (std::size_t i = 0; i < nv; ++i) {
        float f[3];
        for (int c = 0; c < 3; ++c)
          if (!L.readFloat(*pos, i, c, f[c])) return false;
        Vec3 p{f[0], f[1], f[2]};
        if (std::fabs(p.x) > L.lim.max_coord ||
            std::fabs(p.y) > L.lim.max_coord ||
            std::fabs(p.z) > L.lim.max_coord)
          return L.fail(Error::InvalidValue, "position beyond coord cap");
        prim.positions[i] = p;
      }
      model.total_vertices += nv;

      int nrm_i = attrIdx("NORMAL");
      if (nrm_i >= 0) {
        const AccessorInfo* a = accAt(nrm_i);
        if (!a || a->component_type != 5126 || a->components != 3 ||
            a->count != nv)
          return L.fail(Error::InvalidValue, "NORMAL");
        prim.normals.resize(nv);
        for (std::size_t i = 0; i < nv; ++i) {
          float f[3];
          for (int c = 0; c < 3; ++c)
            if (!L.readFloat(*a, i, c, f[c])) return false;
          prim.normals[i] = Vec3{f[0], f[1], f[2]}.normalized();
        }
      }
      int uv_i = attrIdx("TEXCOORD_0");
      if (uv_i >= 0) {
        const AccessorInfo* a = accAt(uv_i);
        if (!a || a->components != 2 || a->count != nv)
          return L.fail(Error::InvalidValue, "TEXCOORD_0");
        prim.uvs.resize(nv);
        for (std::size_t i = 0; i < nv; ++i) {
          float f[2];
          for (int c = 0; c < 2; ++c)
            if (!L.readFloat(*a, i, c, f[c])) return false;
          prim.uvs[i] = {f[0], f[1]};
        }
      }
      int joints_i = attrIdx("JOINTS_0");
      int weights_i = attrIdx("WEIGHTS_0");
      if ((joints_i >= 0) != (weights_i >= 0))
        return L.fail(Error::InvalidValue, "JOINTS_0/WEIGHTS_0 must pair");
      if (joints_i >= 0) {
        const AccessorInfo* ja = accAt(joints_i);
        const AccessorInfo* wa = accAt(weights_i);
        if (!ja || ja->components != 4 || ja->count != nv ||
            (ja->component_type != 5121 && ja->component_type != 5123) ||
            !wa || wa->components != 4 || wa->count != nv)
          return L.fail(Error::InvalidValue, "JOINTS_0/WEIGHTS_0");
        prim.joints.resize(nv);
        prim.weights.resize(nv);
        for (std::size_t i = 0; i < nv; ++i) {
          float sum = 0;
          for (int c = 0; c < 4; ++c) {
            float jf = 0, wf = 0;
            if (!L.readFloat(*ja, i, c, jf) ||
                !L.readFloat(*wa, i, c, wf))
              return false;
            if (jf < 0 || jf > 65535.f || std::floor(jf) != jf)
              return L.fail(Error::InvalidValue, "joint index");
            if (wf < 0.f || wf > 1.0001f)
              return L.fail(Error::InvalidValue, "skin weight range");
            prim.joints[i][std::size_t(c)] =
                static_cast<std::uint16_t>(jf);
            prim.weights[i][std::size_t(c)] = wf;
            sum += wf;
          }
          if (sum <= 1e-6f)
            return L.fail(Error::InvalidValue, "skin weights sum to zero");
        }
      }
      int idx_i = -1;
      if (!getIndex(pj, "indices", idx_i))
        return L.fail(Error::InvalidValue, "indices field");
      if (idx_i >= 0) {
        const AccessorInfo* a = accAt(idx_i);
        if (!a || a->components != 1 || a->count % 3 != 0)
          return L.fail(Error::InvalidValue, "indices accessor");
        if (a->count > L.lim.max_indices_total - model.total_indices)
          return L.fail(Error::TooLarge, "index cap");
        prim.indices.resize(std::size_t(a->count));
        for (std::size_t i = 0; i < prim.indices.size(); ++i) {
          std::uint32_t v = 0;
          if (!L.readUint(*a, i, v)) return false;
          if (v >= nv)
            return L.fail(Error::OutOfBounds, "index beyond vertex count");
          prim.indices[i] = v;
        }
        model.total_indices += prim.indices.size();
      } else {
        if (nv % 3 != 0)
          return L.fail(Error::InvalidValue, "non-indexed triangle count");
        if (nv > L.lim.max_indices_total - model.total_indices)
          return L.fail(Error::TooLarge, "index cap");
        prim.indices.resize(nv);
        for (std::size_t i = 0; i < nv; ++i)
          prim.indices[i] = static_cast<std::uint32_t>(i);
        model.total_indices += nv;
      }
      mesh.primitives.push_back(std::move(prim));
    }
  }

  // Nodes
  const Json* nodes = root.find("nodes");
  if (nodes && !nodes->isArray()) return L.fail(Error::BadJson, "nodes");
  std::size_t nnode = nodes ? nodes->items.size() : 0;
  if (nnode > L.lim.max_nodes) return L.fail(Error::TooLarge, "nodes");
  model.nodes.resize(nnode);
  for (std::size_t i = 0; i < nnode; ++i) {
    const Json& nj = nodes->items[i];
    Node& node = model.nodes[i];
    node.name = getName(nj, L.lim.max_name_bytes);
    if (!getIndex(nj, "mesh", node.mesh) ||
        !getIndex(nj, "skin", node.skin))
      return L.fail(Error::InvalidValue, "node mesh/skin field");
    if (node.mesh >= int(nmesh))
      return L.fail(Error::InvalidReference, "node mesh");
    if (const Json* ch = nj.find("children")) {
      if (!ch->isArray() || ch->items.size() > L.lim.max_nodes)
        return L.fail(Error::InvalidValue, "node children");
      for (const Json& c : ch->items) {
        if (c.type != Json::Type::Number || c.number < 0 ||
            c.number >= double(nnode) || std::floor(c.number) != c.number)
          return L.fail(Error::InvalidReference, "node child");
        node.children.push_back(static_cast<int>(c.number));
      }
    }
    float f[16];
    if (nj.find("matrix")) {
      if (!finiteFloats(nj.find("matrix"), 16, f))
        return L.fail(Error::InvalidValue, "node matrix");
      Mat4 m;
      std::copy(f, f + 16, m.m.begin());
      node.matrix = m;
    } else {
      if (nj.find("translation")) {
        if (!finiteFloats(nj.find("translation"), 3, f))
          return L.fail(Error::InvalidValue, "node translation");
        node.pose.translation = {f[0], f[1], f[2]};
      }
      if (nj.find("rotation")) {
        if (!finiteFloats(nj.find("rotation"), 4, f))
          return L.fail(Error::InvalidValue, "node rotation");
        Quat q{f[0], f[1], f[2], f[3]};
        if (q.length() <= 1e-8f)
          return L.fail(Error::InvalidValue, "zero quaternion");
        node.pose.rotation = q.normalized();
      }
      if (nj.find("scale")) {
        if (!finiteFloats(nj.find("scale"), 3, f))
          return L.fail(Error::InvalidValue, "node scale");
        node.pose.scale = {f[0], f[1], f[2]};
      }
    }
  }
  // Hierarchy: single parent, acyclic, bounded depth (iterative DFS).
  {
    std::vector<int> parent(nnode, -2);
    std::vector<int> stack;
    std::vector<std::size_t> depth(nnode, 0);
    for (std::size_t i = 0; i < nnode; ++i)
      for (int c : model.nodes[i].children) {
        if (parent[std::size_t(c)] != -2)
          return L.fail(Error::InvalidValue, "node with two parents");
        parent[std::size_t(c)] = static_cast<int>(i);
      }
    std::size_t visited = 0;
    for (std::size_t i = 0; i < nnode; ++i) {
      if (parent[i] != -2) continue;
      stack.push_back(static_cast<int>(i));
      depth[i] = 0;
      while (!stack.empty()) {
        int cur = stack.back();
        stack.pop_back();
        if (++visited > nnode)
          return L.fail(Error::InvalidValue, "node cycle");
        if (depth[std::size_t(cur)] > L.lim.max_node_depth)
          return L.fail(Error::TooLarge, "node depth");
        for (int c : model.nodes[std::size_t(cur)].children) {
          depth[std::size_t(c)] = depth[std::size_t(cur)] + 1;
          stack.push_back(c);
        }
      }
    }
    if (visited != nnode)
      return L.fail(Error::InvalidValue, "node cycle (unreachable nodes)");
  }

  // Scene roots
  if (const Json* scenes = root.find("scenes")) {
    std::uint64_t scene_idx = 0;
    bool present = false;
    if (!scenes->isArray() ||
        !getU64(root, "scene", scene_idx, 0, present) ||
        scene_idx >= scenes->items.size())
      return L.fail(Error::InvalidReference, "scene");
    const Json* roots = scenes->items[std::size_t(scene_idx)].find("nodes");
    if (roots) {
      if (!roots->isArray())
        return L.fail(Error::InvalidValue, "scene nodes");
      for (const Json& r : roots->items) {
        if (r.type != Json::Type::Number || r.number < 0 ||
            r.number >= double(nnode) || std::floor(r.number) != r.number)
          return L.fail(Error::InvalidReference, "scene root");
        model.scene_roots.push_back(static_cast<int>(r.number));
      }
    }
  }

  // Skins
  const Json* skins = root.find("skins");
  if (skins && !skins->isArray()) return L.fail(Error::BadJson, "skins");
  std::size_t nskin = skins ? skins->items.size() : 0;
  if (nskin > L.lim.max_skins) return L.fail(Error::TooLarge, "skins");
  model.skins.resize(nskin);
  for (std::size_t i = 0; i < nskin; ++i) {
    const Json& sj = skins->items[i];
    Skin& skin = model.skins[i];
    skin.name = getName(sj, L.lim.max_name_bytes);
    if (!getIndex(sj, "skeleton", skin.skeleton) ||
        skin.skeleton >= int(nnode))
      return L.fail(Error::InvalidReference, "skin skeleton");
    const Json* joints = sj.find("joints");
    if (!joints || !joints->isArray() || joints->items.empty())
      return L.fail(Error::InvalidValue, "skin joints");
    if (joints->items.size() > L.lim.max_joints_per_skin)
      return L.fail(Error::TooLarge, "joints per skin cap (128)");
    std::vector<bool> seen(nnode, false);
    for (const Json& j : joints->items) {
      if (j.type != Json::Type::Number || j.number < 0 ||
          j.number >= double(nnode) || std::floor(j.number) != j.number)
        return L.fail(Error::InvalidReference, "skin joint node");
      int node_idx = static_cast<int>(j.number);
      if (seen[std::size_t(node_idx)])
        return L.fail(Error::InvalidValue, "duplicate skin joint");
      seen[std::size_t(node_idx)] = true;
      skin.joints.push_back(node_idx);
    }
    int ibm_i = -1;
    if (!getIndex(sj, "inverseBindMatrices", ibm_i))
      return L.fail(Error::InvalidValue, "inverseBindMatrices field");
    skin.inverse_bind_matrices.assign(skin.joints.size(),
                                      Mat4::identity());
    if (ibm_i >= 0) {
      const AccessorInfo* a = accAt(ibm_i);
      if (!a || a->component_type != 5126 || a->components != 16 ||
          a->count != skin.joints.size())
        return L.fail(Error::InvalidValue, "inverseBindMatrices accessor");
      for (std::size_t j = 0; j < skin.joints.size(); ++j) {
        Mat4 m;
        for (int c = 0; c < 16; ++c)
          if (!L.readFloat(*a, j, c, m.m[std::size_t(c)])) return false;
        if (!m.isFinite())
          return L.fail(Error::InvalidValue, "inverse bind matrix");
        skin.inverse_bind_matrices[j] = m;
      }
    }
  }
  for (const Node& node : model.nodes) {
    if (node.skin >= int(nskin))
      return L.fail(Error::InvalidReference, "node skin");
    if (node.skin >= 0 && node.mesh >= 0) {
      std::size_t nj = model.skins[std::size_t(node.skin)].joints.size();
      for (const Primitive& p :
           model.meshes[std::size_t(node.mesh)].primitives)
        for (const auto& j4 : p.joints)
          for (std::uint16_t j : j4)
            if (j >= nj)
              return L.fail(Error::OutOfBounds,
                            "JOINTS_0 beyond skin joint count");
    }
  }

  // Animations (TRS channels only; morph weights / cubic spline refused)
  const Json* anims = root.find("animations");
  if (anims && !anims->isArray()) return L.fail(Error::BadJson, "animations");
  std::size_t nanim = anims ? anims->items.size() : 0;
  if (nanim > L.lim.max_animations)
    return L.fail(Error::TooLarge, "animations");
  model.animations.resize(nanim);
  for (std::size_t i = 0; i < nanim; ++i) {
    const Json& aj = anims->items[i];
    Animation& anim = model.animations[i];
    anim.name = getName(aj, L.lim.max_name_bytes);
    const Json* samplers = aj.find("samplers");
    const Json* channels = aj.find("channels");
    if (!samplers || !samplers->isArray() || !channels ||
        !channels->isArray() ||
        channels->items.size() > L.lim.max_channels_per_animation ||
        samplers->items.size() > L.lim.max_channels_per_animation)
      return L.fail(Error::InvalidValue, "animation samplers/channels");
    // Channels first: sampler value arity depends on the channel path.
    std::vector<int> sampler_arity(samplers->items.size(), 0);
    for (const Json& cj : channels->items) {
      AnimChannel ch;
      const Json* target = cj.find("target");
      const Json* path = target ? target->find("path") : nullptr;
      if (!target || !path || path->type != Json::Type::String ||
          !getIndex(cj, "sampler", ch.sampler) || ch.sampler < 0 ||
          std::size_t(ch.sampler) >= samplers->items.size() ||
          !getIndex(*target, "node", ch.node) || ch.node < 0 ||
          ch.node >= int(nnode))
        return L.fail(Error::InvalidReference, "animation channel");
      int arity = 0;
      if (path->str == "translation") { ch.path = AnimPath::Translation; arity = 3; }
      else if (path->str == "scale") { ch.path = AnimPath::Scale; arity = 3; }
      else if (path->str == "rotation") { ch.path = AnimPath::Rotation; arity = 4; }
      else return L.fail(Error::Unsupported, "animation path (weights?)");
      int& slot = sampler_arity[std::size_t(ch.sampler)];
      if (slot != 0 && slot != arity)
        return L.fail(Error::InvalidValue, "sampler shared across paths");
      slot = arity;
      anim.channels.push_back(ch);
    }
    anim.samplers.resize(samplers->items.size());
    for (std::size_t si = 0; si < samplers->items.size(); ++si) {
      const Json& sj = samplers->items[si];
      AnimSampler& sampler = anim.samplers[si];
      int in_i = -1, out_i = -1;
      if (!getIndex(sj, "input", in_i) || !getIndex(sj, "output", out_i))
        return L.fail(Error::InvalidValue, "sampler input/output");
      const AccessorInfo* in = accAt(in_i);
      const AccessorInfo* out = accAt(out_i);
      if (!in || in->component_type != 5126 || in->components != 1 ||
          in->count == 0 || in->count > L.lim.max_keyframes_per_sampler ||
          !out || out->component_type != 5126)
        return L.fail(Error::InvalidValue, "sampler accessors");
      int arity = sampler_arity[si];
      if (arity == 0) arity = out->components;  // unreferenced sampler
      if (out->components != arity || out->count != in->count)
        return L.fail(Error::InvalidValue, "sampler output arity/count");
      if (const Json* interp = sj.find("interpolation")) {
        if (interp->type != Json::Type::String)
          return L.fail(Error::InvalidValue, "interpolation");
        if (interp->str == "LINEAR") sampler.interpolation = Interpolation::Linear;
        else if (interp->str == "STEP") sampler.interpolation = Interpolation::Step;
        else return L.fail(Error::Unsupported, "CUBICSPLINE interpolation");
      }
      sampler.times.resize(std::size_t(in->count));
      for (std::size_t k = 0; k < sampler.times.size(); ++k) {
        if (!L.readFloat(*in, k, 0, sampler.times[k])) return false;
        if (sampler.times[k] < 0 ||
            (k > 0 && sampler.times[k] < sampler.times[k - 1]))
          return L.fail(Error::InvalidValue, "keyframe times order");
      }
      sampler.values.resize(std::size_t(out->count) * std::size_t(arity));
      for (std::size_t k = 0; k < std::size_t(out->count); ++k)
        for (int c = 0; c < arity; ++c)
          if (!L.readFloat(*out, k, c,
                           sampler.values[k * std::size_t(arity) +
                                          std::size_t(c)]))
            return false;
      if (!sampler.times.empty())
        anim.duration = std::max(anim.duration, sampler.times.back());
    }
  }
  return true;
}

inline LoadResult finish(Loader& L, Model&& model, AssetTrust trust,
                         std::optional<PlatformAssetId> platform_id) {
  LoadResult r;
  r.ok = true;
  r.error = Error::Ok;
  model.trust = trust;
  model.platform_id = platform_id;
  r.model = std::move(model);
  (void)L;
  return r;
}
inline LoadResult failure(Error e, std::string m) {
  LoadResult r;
  r.ok = false;
  r.error = e;
  r.message = std::move(m);
  return r;
}

inline LoadResult loadJsonText(std::string_view text,
                               std::optional<std::span<const std::uint8_t>> bin,
                               const Limits& lim, AssetTrust trust,
                               std::optional<PlatformAssetId> platform_id) {
  if (text.size() > lim.max_json_bytes)
    return failure(Error::TooLarge, "JSON size cap");
  JsonParser parser{text};
  Json root;
  if (!parser.parse(root)) return failure(Error::BadJson, "JSON parse");
  Loader L;
  L.lim = lim;
  Model model;
  if (!parseDocument(L, root, bin, model))
    return failure(L.err, L.msg);
  return finish(L, std::move(model), trust, platform_id);
}

inline LoadResult loadGlbBytes(std::span<const std::uint8_t> bytes,
                               const Limits& lim, AssetTrust trust,
                               std::optional<PlatformAssetId> platform_id) {
  if (bytes.size() > lim.max_file_bytes)
    return failure(Error::TooLarge, "file size cap");
  if (bytes.size() < 12) return failure(Error::Truncated, "GLB header");
  auto rd32 = [&](std::size_t off) {
    std::uint32_t v;
    std::memcpy(&v, bytes.data() + off, 4);
    return v;
  };
  if (rd32(0) != 0x46546C67u) return failure(Error::BadMagic, "GLB magic");
  if (rd32(4) != 2) return failure(Error::BadVersion, "GLB version");
  if (std::uint64_t(rd32(8)) != bytes.size())
    return failure(Error::BadChunk, "GLB length field != file size");
  std::size_t pos = 12;
  std::optional<std::string_view> json_text;
  std::optional<std::span<const std::uint8_t>> bin;
  bool first = true;
  while (pos < bytes.size()) {
    if (bytes.size() - pos < 8)
      return failure(Error::Truncated, "chunk header");
    std::uint32_t chunk_len = rd32(pos);
    std::uint32_t chunk_type = rd32(pos + 4);
    if (chunk_len % 4 != 0)
      return failure(Error::BadChunk, "chunk length not multiple of 4");
    if (!bounds::checkedSlice(bytes.size(), pos + 8, chunk_len))
      return failure(Error::Truncated, "chunk overruns file");
    std::span<const std::uint8_t> payload =
        bytes.subspan(pos + 8, chunk_len);
    if (chunk_type == 0x4E4F534Au) {  // JSON
      if (!first || json_text)
        return failure(Error::BadChunk, "JSON chunk must be first/unique");
      json_text = std::string_view(
          reinterpret_cast<const char*>(payload.data()), payload.size());
    } else if (chunk_type == 0x004E4942u) {  // BIN\0
      if (bin) return failure(Error::BadChunk, "duplicate BIN chunk");
      bin = payload;
    }
    // Unknown chunks are skipped (bounded above), per glTF spec.
    first = false;
    pos += 8 + chunk_len;
  }
  if (!json_text) return failure(Error::BadChunk, "missing JSON chunk");
  return loadJsonText(*json_text, bin, lim, trust, platform_id);
}

}  // namespace detail

// ------------------------------------------------------------ entry points
// Developer assets: always DeveloperUntrusted, whatever the file claims.
inline LoadResult loadDeveloperGlb(std::span<const std::uint8_t> bytes,
                                   const Limits& lim = {}) {
  return detail::loadGlbBytes(bytes, lim, AssetTrust::DeveloperUntrusted,
                              std::nullopt);
}
inline LoadResult loadDeveloperGltfJson(std::string_view text,
                                        const Limits& lim = {}) {
  if (text.size() > lim.max_file_bytes)
    return detail::failure(Error::TooLarge, "file size cap");
  return detail::loadJsonText(text, std::nullopt, lim,
                              AssetTrust::DeveloperUntrusted, std::nullopt);
}
inline LoadResult loadDeveloperAuto(std::span<const std::uint8_t> bytes,
                                    const Limits& lim = {}) {
  if (bytes.size() >= 4 && bytes[0] == 'g' && bytes[1] == 'l' &&
      bytes[2] == 'T' && bytes[3] == 'F')
    return loadDeveloperGlb(bytes, lim);
  return loadDeveloperGltfJson(
      std::string_view(reinterpret_cast<const char*>(bytes.data()),
                       bytes.size()),
      lim);
}
// Platform character assets: the ONLY way trust=Platform is minted, and
// only for an allowlisted id chosen by platform code. (Asset provenance /
// signature verification of the bytes themselves is a platform-pipeline
// concern outside this loader; no real Boy/Girl rig asset ships yet.)
inline LoadResult loadPlatformCharacter(
    PlatformAssetId id, std::span<const std::uint8_t> glb_bytes,
    const Limits& lim = {}) {
  if (!characterFor(id))
    return detail::failure(Error::ProtectedCharacterRefused,
                           "unknown platform asset id");
  return detail::loadGlbBytes(glb_bytes, lim, AssetTrust::Platform, id);
}

// ------------------------------------------------- skinning / animation
// Global (model-space) transform per node. `pose_override`, when given,
// must be sized nodes.size(); entries replace node TRS (matrix nodes keep
// their matrix). Returns empty on a malformed model (cycle/bad index) --
// loader-produced models are pre-validated, hand-built ones may not be.
inline std::vector<Mat4> computeGlobalTransforms(
    const Model& model,
    const std::vector<std::optional<NodePose>>* pose_override = nullptr) {
  std::size_t n = model.nodes.size();
  if (pose_override && pose_override->size() != n) return {};
  std::vector<Mat4> global(n, Mat4::identity());
  std::vector<int> parent(n, -1);
  for (std::size_t i = 0; i < n; ++i)
    for (int c : model.nodes[i].children) {
      if (c < 0 || std::size_t(c) >= n || parent[std::size_t(c)] != -1)
        return {};
      parent[std::size_t(c)] = static_cast<int>(i);
    }
  std::vector<int> order;
  order.reserve(n);
  std::vector<int> stack;
  for (std::size_t i = 0; i < n; ++i)
    if (parent[i] == -1) stack.push_back(static_cast<int>(i));
  while (!stack.empty()) {
    int cur = stack.back();
    stack.pop_back();
    order.push_back(cur);
    for (int c : model.nodes[std::size_t(cur)].children) stack.push_back(c);
  }
  if (order.size() != n) return {};  // cycle
  for (int idx : order) {
    const Node& node = model.nodes[std::size_t(idx)];
    Mat4 local;
    if (node.matrix) {
      local = *node.matrix;
    } else {
      NodePose pose = node.pose;
      if (pose_override && (*pose_override)[std::size_t(idx)])
        pose = *(*pose_override)[std::size_t(idx)];
      local = mat4FromTrs(pose.translation, pose.rotation, pose.scale);
    }
    int p = parent[std::size_t(idx)];
    global[std::size_t(idx)] =
        p < 0 ? local : multiply(global[std::size_t(p)], local);
  }
  return global;
}

// Joint matrices in model space: global(joint) * inverseBindMatrix.
// (If a renderer draws the skinned mesh under its node transform, it must
// pre-multiply by inverse(meshNodeGlobal) itself; CPU skinning here works
// purely in model space, matching the glTF spec formula.)
inline std::vector<Mat4> computeJointMatrices(
    const Model& model, std::size_t skin_index,
    const std::vector<Mat4>& globals) {
  if (skin_index >= model.skins.size() ||
      globals.size() != model.nodes.size())
    return {};
  const Skin& skin = model.skins[skin_index];
  if (skin.inverse_bind_matrices.size() != skin.joints.size()) return {};
  std::vector<Mat4> out;
  out.reserve(skin.joints.size());
  for (std::size_t j = 0; j < skin.joints.size(); ++j) {
    int node = skin.joints[j];
    if (node < 0 || std::size_t(node) >= globals.size()) return {};
    out.push_back(multiply(globals[std::size_t(node)],
                           skin.inverse_bind_matrices[j]));
  }
  return out;
}

// CPU linear-blend skinning of one vertex. Weights are renormalized;
// a zero/degenerate weight sum returns the bind-pose position rather
// than collapsing the vertex to the origin. Out-of-range joint indices
// are ignored (loader rejects them; this guards hand-built models).
inline Vec3 skinVertex(Vec3 pos, const std::array<std::uint16_t, 4>& joints,
                       const std::array<float, 4>& weights,
                       const std::vector<Mat4>& joint_matrices) {
  Vec3 acc{};
  float sum = 0;
  for (int c = 0; c < 4; ++c) {
    float w = weights[std::size_t(c)];
    std::size_t j = joints[std::size_t(c)];
    if (!std::isfinite(w) || w <= 0 || j >= joint_matrices.size()) continue;
    Vec3 p = transformPoint(joint_matrices[j], pos);
    if (!p.isFinite()) continue;
    acc = acc + p * w;
    sum += w;
  }
  if (sum <= 1e-8f) return pos;
  return acc * (1.f / sum);
}
inline Vec3 skinNormal(Vec3 n, const std::array<std::uint16_t, 4>& joints,
                       const std::array<float, 4>& weights,
                       const std::vector<Mat4>& joint_matrices) {
  Vec3 acc{};
  float sum = 0;
  for (int c = 0; c < 4; ++c) {
    float w = weights[std::size_t(c)];
    std::size_t j = joints[std::size_t(c)];
    if (!std::isfinite(w) || w <= 0 || j >= joint_matrices.size()) continue;
    acc = acc + transformDirection(joint_matrices[j], n) * w;
    sum += w;
  }
  if (sum <= 1e-8f) return n.normalized();
  return acc.normalized();
}

// Sample one animation at `time` (clamped to [0, duration]) into a pose
// override vector sized nodes.size(), seeded from each node's rest pose.
// Translation/scale lerp, rotation slerp, STEP holds the previous key.
inline bool sampleAnimation(const Model& model, std::size_t anim_index,
                            float time,
                            std::vector<std::optional<NodePose>>& pose) {
  if (anim_index >= model.animations.size()) return false;
  const Animation& anim = model.animations[anim_index];
  pose.assign(model.nodes.size(), std::nullopt);
  for (std::size_t i = 0; i < model.nodes.size(); ++i)
    pose[i] = model.nodes[i].pose;
  float t = bounds::clampFinite(time, 0.f, anim.duration, 0.f);
  for (const AnimChannel& ch : anim.channels) {
    if (ch.sampler < 0 ||
        std::size_t(ch.sampler) >= anim.samplers.size() || ch.node < 0 ||
        std::size_t(ch.node) >= model.nodes.size())
      return false;
    const AnimSampler& s = anim.samplers[std::size_t(ch.sampler)];
    if (s.times.empty()) return false;
    int arity = ch.path == AnimPath::Rotation ? 4 : 3;
    if (s.values.size() != s.times.size() * std::size_t(arity)) return false;
    // Locate keyframe segment [k, k+1).
    std::size_t k = 0;
    if (t >= s.times.back()) {
      k = s.times.size() - 1;
    } else {
      auto it = std::upper_bound(s.times.begin(), s.times.end(), t);
      k = std::size_t(it - s.times.begin()) - 1;
    }
    auto valueAt = [&](std::size_t key, int c) {
      return s.values[key * std::size_t(arity) + std::size_t(c)];
    };
    float alpha = 0;
    std::size_t k2 = k;
    if (s.interpolation == Interpolation::Linear &&
        k + 1 < s.times.size()) {
      float span = s.times[k + 1] - s.times[k];
      alpha = span > 1e-8f ? (t - s.times[k]) / span : 0.f;
      k2 = k + 1;
    }
    NodePose& target = *pose[std::size_t(ch.node)];
    if (ch.path == AnimPath::Rotation) {
      Quat a{valueAt(k, 0), valueAt(k, 1), valueAt(k, 2), valueAt(k, 3)};
      Quat b{valueAt(k2, 0), valueAt(k2, 1), valueAt(k2, 2), valueAt(k2, 3)};
      target.rotation = slerpQuat(a, b, alpha);
    } else {
      Vec3 a{valueAt(k, 0), valueAt(k, 1), valueAt(k, 2)};
      Vec3 b{valueAt(k2, 0), valueAt(k2, 1), valueAt(k2, 2)};
      Vec3 v = lerpVec3(a, b, alpha);
      if (ch.path == AnimPath::Translation) target.translation = v;
      else target.scale = v;
    }
  }
  return true;
}

}  // namespace gv::gltf
