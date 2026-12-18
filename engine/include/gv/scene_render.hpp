#pragma once
// Platform-free textured-scene + skinned-character render abstraction.
//
// This is the CPU side of the native render path: it turns the
// session's area-streamed draw list (boxes with declared colour /
// texture / rotY) into one merged, texture-batched vertex/index
// buffer, generates the declared procedural textures (grass / wood /
// stone / metal / brick / lava / checker / none -- the texture names
// shipped scenes declare) with full mip chains, extracts the
// protected Boy/Girl .gvchar mesh into GPU-ready skinned vertices,
// and provides both skinning paths:
//   * GPU: bone matrices packed for a uniform buffer (<=64 joints,
//     covers the shipped 52-joint Boy/Girl; Vulkan guarantees a
//     16 KiB uniform range, 64*64 B = 4 KiB) -- the vertex shader
//     blends 4 influences;
//   * CPU: the identical blend on the CPU, producing textured
//     vertices for devices/hosts without a usable GPU skinning path
//     (and as the headless reference the GPU path is checked
//     against).
// The Vulkan renderer (apps/android-kotlin/.../vulkan_renderer.cpp,
// mirrored in GameVerse-Engine/renderer/vulkan) uploads exactly
// these buffers/textures; nothing here talks to a GPU, so all of it
// is testable headlessly (tests/scene_render_test.cpp).
//
// Honest limits: scene geometry is boxes (scene format v4 declares
// boxes; arbitrary meshes are not in the format yet). Declared
// texture names map to procedural textures generated here -- a
// package-supplied texture image asset is not in the scene format
// yet either; unknown names fall back to a neutral checker, never
// to a crash or a blank. The character atlas texture is supplied by
// the platform (boy/girl-rigged.webp decoded by the shell); without
// it the character renders with a neutral procedural atlas so the
// silhouette/pose is still visible and status says so.
#include "gv/bounds.hpp"
#include "gv/gvchar.hpp"
#include "gv/math.hpp"
#include "gv/renderer.hpp"  // Color
#include "gv/session.hpp"   // DrawList / Pose / CharacterKind

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace gv::render {

// ------------------------------------------------------------------
// Column-major 4x4 (GLSL/Vulkan push-constant layout, y-down NDC).
// ------------------------------------------------------------------
struct Mat4 {
  std::array<float, 16> m{};
  static Mat4 identity() {
    Mat4 r{};
    r.m = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    return r;
  }
  float at(int row, int col) const { return m[std::size_t(col * 4 + row)]; }
  float& at(int row, int col) { return m[std::size_t(col * 4 + row)]; }
  bool isFinite() const {
    for (float v : m)
      if (!std::isfinite(v)) return false;
    return true;
  }
};
inline Mat4 multiply(const Mat4& a, const Mat4& b) {
  Mat4 r{};
  for (int c = 0; c < 4; c++)
    for (int row = 0; row < 4; row++) {
      float s = 0;
      for (int k = 0; k < 4; k++) s += a.at(row, k) * b.at(k, c);
      r.at(row, c) = s;
    }
  return r;
}
inline Mat4 translate(float x, float y, float z) {
  Mat4 r = Mat4::identity();
  r.at(0, 3) = x; r.at(1, 3) = y; r.at(2, 3) = z;
  return r;
}
inline Mat4 scale(float x, float y, float z) {
  Mat4 r{};
  r.m = {x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1};
  return r;
}
inline Mat4 rotateY(float rad) {
  float c = std::cos(rad), s = std::sin(rad);
  Mat4 r = Mat4::identity();
  r.at(0, 0) = c; r.at(0, 2) = s; r.at(2, 0) = -s; r.at(2, 2) = c;
  return r;
}
// Vulkan perspective (NDC y down, z in [0,1]); invalid inputs fall
// back instead of producing NaNs that would blank the frame.
inline Mat4 perspective(float fovYRad, float aspect, float nearZ,
                        float farZ) {
  if (!std::isfinite(fovYRad) || fovYRad <= 0.01f || fovYRad >= 3.13f)
    fovYRad = 1.0471976f;
  if (!std::isfinite(aspect) || aspect <= 0) aspect = 16.f / 9.f;
  if (!std::isfinite(nearZ) || nearZ <= 0) nearZ = 0.1f;
  if (!std::isfinite(farZ) || farZ <= nearZ) farZ = nearZ + 300.f;
  float f = 1.f / std::tan(fovYRad * 0.5f);
  Mat4 r{};
  r.at(0, 0) = f / aspect;
  r.at(1, 1) = -f;  // Vulkan NDC y is down
  r.at(2, 2) = farZ / (nearZ - farZ);
  r.at(2, 3) = (farZ * nearZ) / (nearZ - farZ);
  r.at(3, 2) = -1.f;
  return r;
}
// Right-handed look-at (camera looks down -Z in view space).
inline Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
  Vec3 f = (target + Vec3{-eye.x, -eye.y, -eye.z}).normalized();
  if (f.length() == 0) f = {0, 0, -1};
  Vec3 s = Vec3{f.y * up.z - f.z * up.y, f.z * up.x - f.x * up.z,
                f.x * up.y - f.y * up.x}
               .normalized();
  if (s.length() == 0) s = {1, 0, 0};
  Vec3 u{s.y * f.z - s.z * f.y, s.z * f.x - s.x * f.z,
         s.x * f.y - s.y * f.x};
  Mat4 r = Mat4::identity();
  r.at(0, 0) = s.x; r.at(0, 1) = s.y; r.at(0, 2) = s.z;
  r.at(1, 0) = u.x; r.at(1, 1) = u.y; r.at(1, 2) = u.z;
  r.at(2, 0) = -f.x; r.at(2, 1) = -f.y; r.at(2, 2) = -f.z;
  r.at(0, 3) = -(s.x * eye.x + s.y * eye.y + s.z * eye.z);
  r.at(1, 3) = -(u.x * eye.x + u.y * eye.y + u.z * eye.z);
  r.at(2, 3) = f.x * eye.x + f.y * eye.y + f.z * eye.z;
  return r;
}
// View-projection for the session orbit camera. Far plane covers the
// area-streaming load radius so streamed geometry is never clipped
// by the projection (quality is never lowered to gain speed).
inline Mat4 cameraViewProj(const OrbitCamera& cam, float aspect,
                           float loadRadius) {
  float farZ = std::max(60.f, bounds::clampFinite(loadRadius, 10.f,
                                                   2000.f, 262.f) * 1.6f);
  return multiply(perspective(1.0471976f, aspect, 0.1f, farZ),
                  lookAt(cam.position(), cam.target, Vec3{0, 1, 0}));
}

// ------------------------------------------------------------------
// Textures: RGBA8, sRGB-encoded colour values (uploaded as
// VK_FORMAT_R8G8B8A8_SRGB by the Vulkan path).
// ------------------------------------------------------------------
struct TextureImage {
  std::string key;
  int width = 0, height = 0;
  std::vector<std::uint8_t> rgba;  // width*height*4
  bool ok() const {
    return width > 0 && height > 0 && width <= 4096 && height <= 4096 &&
           rgba.size() == std::size_t(width) * std::size_t(height) * 4;
  }
  int mipLevels() const {
    int levels = 1, w = width, h = height;
    while (w > 1 || h > 1) { w = std::max(1, w / 2); h = std::max(1, h / 2); levels++; }
    return levels;
  }
};
// Box-filter mip chain (level 0 = the image itself). Deterministic.
inline std::vector<TextureImage> generateMips(const TextureImage& base) {
  std::vector<TextureImage> levels;
  if (!base.ok()) return levels;
  levels.push_back(base);
  while (levels.back().width > 1 || levels.back().height > 1) {
    const TextureImage& src = levels.back();
    TextureImage dst;
    dst.key = base.key;
    dst.width = std::max(1, src.width / 2);
    dst.height = std::max(1, src.height / 2);
    dst.rgba.resize(std::size_t(dst.width) * dst.height * 4);
    for (int y = 0; y < dst.height; y++)
      for (int x = 0; x < dst.width; x++) {
        int sum[4] = {0, 0, 0, 0}, n = 0;
        for (int dy = 0; dy < 2; dy++)
          for (int dx = 0; dx < 2; dx++) {
            int sx = std::min(src.width - 1, x * 2 + dx);
            int sy = std::min(src.height - 1, y * 2 + dy);
            const std::uint8_t* p =
                &src.rgba[(std::size_t(sy) * src.width + sx) * 4];
            for (int c = 0; c < 4; c++) sum[c] += p[c];
            n++;
          }
        std::uint8_t* q = &dst.rgba[(std::size_t(y) * dst.width + x) * 4];
        for (int c = 0; c < 4; c++) q[c] = std::uint8_t(sum[c] / n);
      }
    levels.push_back(std::move(dst));
    if (levels.size() > 16) break;
  }
  return levels;
}

namespace detail {
inline std::uint32_t hash2(int x, int y, std::uint32_t seed) {
  std::uint32_t h = seed ^ (std::uint32_t(x) * 374761393u) ^
                    (std::uint32_t(y) * 668265263u);
  h = (h ^ (h >> 13)) * 1274126177u;
  return h ^ (h >> 16);
}
inline float noise(int x, int y, std::uint32_t seed) {
  return float(hash2(x, y, seed) & 0xFFFF) / 65535.f;
}
inline std::uint8_t clampByte(float v) {
  return std::uint8_t(std::clamp(v, 0.f, 255.f));
}
}  // namespace detail

// Procedural texture for a declared scene texture name. Deterministic
// (same name -> same pixels on every device), tileable, 128x128.
// "none"/empty = flat white (vertex colour shows through). Unknown
// names get a neutral checker so a typo is visible, not invisible.
inline TextureImage proceduralTexture(const std::string& name) {
  TextureImage img;
  img.key = name.empty() ? "none" : name;
  img.width = img.height = 128;
  img.rgba.resize(128u * 128u * 4u);
  auto put = [&](int x, int y, float r, float g, float b) {
    std::uint8_t* p = &img.rgba[(std::size_t(y) * 128 + x) * 4];
    p[0] = detail::clampByte(r); p[1] = detail::clampByte(g);
    p[2] = detail::clampByte(b); p[3] = 255;
  };
  for (int y = 0; y < 128; y++)
    for (int x = 0; x < 128; x++) {
      float n = detail::noise(x, y, 7), n2 = detail::noise(x / 4, y / 4, 13);
      if (name == "grass") {
        float blade = detail::noise(x, y / 3, 21);
        put(x, y, 205 + 35 * n2, 235 + 20 * blade, 200 + 30 * n);
      } else if (name == "wood") {
        float grain = 0.5f + 0.5f * std::sin((y + 6 * n2) * 0.55f);
        float plank = (y % 32 == 0) ? 0.55f : 1.f;
        put(x, y, (215 + 35 * grain) * plank, (190 + 30 * grain) * plank,
            (160 + 25 * grain) * plank);
      } else if (name == "stone") {
        float cell = detail::noise(x / 16, y / 16, 31);
        float v = 118 + 46 * cell + 18 * (n - 0.5f);
        put(x, y, v, v, v + 6);
      } else if (name == "metal") {
        float brush = detail::noise(x, y / 8, 41);
        float rivet = ((x % 32 == 4 || x % 32 == 27) &&
                       (y % 32 == 4 || y % 32 == 27)) ? 0.6f : 1.f;
        float v = (150 + 42 * brush) * rivet;
        put(x, y, v * 0.92f, v * 0.97f, v * 1.08f);
      } else if (name == "brick") {
        int row = y / 16, off = (row % 2) * 16;
        bool mortar = (y % 16 == 0) || ((x + off) % 32 == 0);
        if (mortar) put(x, y, 196, 188, 178);
        else {
          float v = detail::noise((x + off) / 32, row, 53);
          put(x, y, 158 + 44 * v, 74 + 24 * v, 58 + 16 * n);
        }
      } else if (name == "lava") {
        float crust = detail::noise(x / 6, y / 6, 61);
        if (crust > 0.62f) put(x, y, 255, 140 + 90 * n, 24);
        else put(x, y, 92 + 60 * crust, 30 + 26 * crust, 18);
      } else if (name == "checker") {
        bool dark = ((x / 16) + (y / 16)) % 2 == 0;
        float v = dark ? 205.f : 245.f;
        put(x, y, v, v, v);
      } else if (name.empty() || name == "none") {
        put(x, y, 255, 255, 255);
      } else {  // unknown declared name: visible neutral checker
        bool dark = ((x / 16) + (y / 16)) % 2 == 0;
        float v = dark ? 150.f : 205.f;
        put(x, y, v, v * 0.94f, v * 1.05f);
      }
    }
  return img;
}
// Neutral character atlas used only until the platform supplies the
// real Boy/Girl atlas (status must say which one is in use).
inline TextureImage fallbackCharacterAtlas() {
  TextureImage img = proceduralTexture("checker");
  img.key = "character-fallback";
  return img;
}

// ------------------------------------------------------------------
// Scene mesh: merged boxes, batched by texture key.
// ------------------------------------------------------------------
// Packed 28-byte vertex (was 48): pos float3, normal int8x4 SNORM,
// uv float2, colour uint8x4 UNORM. Vertex fetch bandwidth on the
// Mali-G52 was a real frame cost at 100k+ tris; the shader inputs
// (vec3/vec3/vec2/vec4) are unchanged, only attribute formats.
struct SceneVertex {
  float pos[3];
  std::int8_t normal[4];   // xyz SNORM, w pad
  float uv[2];
  std::uint8_t color[4];   // declared colour RGBA8
  void setNormal(float x, float y, float z) {
    auto q = [](float v) {
      float c = v < -1.f ? -1.f : v > 1.f ? 1.f : v;
      return std::int8_t(c * 127.f);
    };
    normal[0] = q(x); normal[1] = q(y); normal[2] = q(z); normal[3] = 0;
  }
  void setColor(std::uint8_t r, std::uint8_t g, std::uint8_t b,
                std::uint8_t a) {
    color[0] = r; color[1] = g; color[2] = b; color[3] = a;
  }
};
static_assert(sizeof(SceneVertex) == 28, "scene vertex layout");
struct SceneBatch {
  std::string textureKey;
  // Stable small id assigned once at mesh build (sorted by key).
  // The frame loop groups by this integer -- no per-frame string
  // compares or sorting (big-engine draw-list practice).
  std::uint32_t textureId = 0;
  std::uint32_t firstIndex = 0, indexCount = 0;
};
// One instanced plain box: 40 B vs 24 merged vertices (672 B).
struct BoxInstance {
  float center[3];
  float size[3];
  float rot[2];  // cos, sin of rotY
  std::uint8_t color[4];
  std::uint8_t pad[4];
};
static_assert(sizeof(BoxInstance) == 40, "box instance layout");
struct InstanceBatch {
  std::string textureKey;
  std::uint32_t textureId = 0;
  std::uint32_t firstInstance = 0, instanceCount = 0;
};
struct SceneMesh {
  std::vector<SceneVertex> vertices;
  std::vector<std::uint32_t> indices;
  std::vector<SceneBatch> batches;  // one draw per texture key
  // Plain declared boxes are instanced (one template draw per
  // texture/cell); composites and curved primitives stay merged.
  std::vector<BoxInstance> instances;
  std::vector<InstanceBatch> instanceBatches;
  // Spatial cells (32 m grid): same merged geometry, grouped so the
  // renderer frustum-culls whole off-screen cells instead of drawing
  // the entire loaded area every frame (quality unchanged: every
  // visible triangle is identical, only off-screen work is skipped).
  struct Cell {
    float min[3], max[3];
    std::vector<SceneBatch> batches;
    std::vector<InstanceBatch> instanceBatches;
  };
  std::vector<Cell> cells;
  std::size_t boxes = 0;
  bool empty() const { return indices.empty() && instances.empty(); }
};
// Frustum planes from a view-projection matrix (Vulkan clip z in
// [0,w]). Plane: ax+by+cz+d >= 0 is inside.
struct Frustum { float plane[6][4]; };
inline Frustum frustumFromViewProj(const Mat4& vp) {
  Frustum f{};
  auto row = [&](int r, int c) { return vp.at(r, c); };
  const int sign[6] = {1,-1,1,-1,0,-1};
  const int axis[6] = {0,0,1,1,2,2};
  for (int i = 0; i < 6; i++)
    for (int c = 0; c < 4; c++)
      f.plane[i][c] = (i == 4) ? row(2, c)
                               : row(3, c) + sign[i] * row(axis[i], c);
  return f;
}
inline bool cellVisible(const Frustum& f, const SceneMesh::Cell& cell) {
  for (int i = 0; i < 6; i++) {
    const float* p = f.plane[i];
    // p-vertex: corner farthest along the plane normal.
    float x = p[0] >= 0 ? cell.max[0] : cell.min[0];
    float y = p[1] >= 0 ? cell.max[1] : cell.min[1];
    float z = p[2] >= 0 ? cell.max[2] : cell.min[2];
    if (p[0]*x + p[1]*y + p[2]*z + p[3] < 0) return false;
  }
  return true;
}

// One renderable declared object (session draw-list item).
struct RenderBox {
  Vec3 center, size{1, 1, 1};
  Color color{255, 255, 255, 255};
  float rotYDeg = 0;
  std::string texture;
  std::string type;
  Color paint{255,255,255,255}, accent{255,255,255,255}, color2{255,255,255,255};
  bool hasPaint=false, hasAccent=false, hasColor2=false;
  std::string sign;
  std::vector<Color> goods;
  std::vector<ScenePart> parts;
};
inline std::vector<RenderBox> renderBoxes(const session::DrawList& dl) {
  std::vector<RenderBox> out;
  out.reserve(dl.boxes.size());
  for (const auto& b : dl.boxes) {
    RenderBox r{b.center, b.size, b.color, b.rotY, b.texture};
    r.type=b.type; r.paint=b.paint; r.accent=b.accent; r.color2=b.color2;
    r.hasPaint=b.hasPaint; r.hasAccent=b.hasAccent; r.hasColor2=b.hasColor2;
    r.sign=b.sign; r.goods=b.goods; r.parts=b.parts;
    out.push_back(std::move(r));
  }
  return out;
}

namespace detail {
inline Color hexCol(unsigned rgb, float mul = 1.f) {
  auto ch = [&](int sh) {
    return std::uint8_t(std::clamp(((rgb >> sh) & 255) * mul, 0.f, 255.f));
  };
  return Color{ch(16), ch(8), ch(0), 255};
}
inline Color mulCol(Color c, float mul) {
  auto ch = [&](std::uint8_t v) {
    return std::uint8_t(std::clamp(v * mul, 0.f, 255.f));
  };
  return Color{ch(c.r), ch(c.g), ch(c.b), c.a};
}
// Primitive emitter in object-local space (origin = object centre,
// +Z = declared front), transformed by rotY + centre. This is the
// native port of the Capacitor drawObject/drawStoreRoom design:
// declared type -> designed geometry, never one plain box.
struct Emitter {
  SceneMesh& mesh;
  std::map<std::string, std::vector<std::uint32_t>>& batchIdx;
  Vec3 center; float cr, sr;
  float pitchPivot[3]={0,0,0}; float curPitch=0;
  std::string tex = "none";
  Emitter(SceneMesh& m, std::map<std::string, std::vector<std::uint32_t>>& b,
          const RenderBox& o)
      : mesh(m), batchIdx(b), center(o.center) {
    float rot = bounds::clampFinite(o.rotYDeg, -3600.f, 3600.f, 0.f) *
                3.14159265f / 180.f;
    cr = std::cos(rot); sr = std::sin(rot);
  }
  void vert(float x, float y, float z, float nx, float ny, float nz,
            float u, float v, Color c) {
    if (curPitch != 0) {
      float cp=std::cos(curPitch), sp=std::sin(curPitch);
      float dy=y-pitchPivot[1], dz=z-pitchPivot[2];
      y=pitchPivot[1]+dy*cp-dz*sp; z=pitchPivot[2]+dy*sp+dz*cp;
      float ny2=ny*cp-nz*sp; nz=ny*sp+nz*cp; ny=ny2;
    }
    SceneVertex sv{};
    sv.pos[0] = center.x + x * cr + z * sr;
    sv.pos[1] = center.y + y;
    sv.pos[2] = center.z - x * sr + z * cr;
    sv.setNormal(nx * cr + nz * sr, ny, -nx * sr + nz * cr);
    sv.uv[0] = u; sv.uv[1] = v;
    sv.setColor(c.r, c.g, c.b, c.a);
    mesh.vertices.push_back(sv);
  }
  std::vector<std::uint32_t>* triCache = nullptr;
  std::string triCacheTex;
  void tri(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    // Cache the batch vector: a std::map<std::string> lookup per
    // triangle made mesh rebuilds cost ~13 ms on desktop (far more
    // on a phone CPU) -- the periodic 8-10 FPS dip on area rebuild.
    const std::string& key = tex.empty() ? "none" : tex;
    if (triCache == nullptr || triCacheTex != key) {
      triCache = &batchIdx[key];
      triCacheTex = key;
    }
    triCache->push_back(a); triCache->push_back(b); triCache->push_back(c);
  }
  // Box, optional pitch about local X (roof slabs / awning).
  void box(float x, float y, float z, float sx, float sy, float sz,
           Color c, float pitch = 0) {
    if (sx <= 0 || sy <= 0 || sz <= 0) return;
    float cp = std::cos(pitch), sp = std::sin(pitch);
    struct Face { float n[3]; int u, v; float s; };
    static constexpr Face kF[6] = {{{1,0,0},2,1,1},{{-1,0,0},2,1,-1},
        {{0,1,0},0,2,1},{{0,-1,0},0,2,-1},{{0,0,1},0,1,1},{{0,0,-1},0,1,-1}};
    float half[3] = {sx/2, sy/2, sz/2}, size[3] = {sx, sy, sz};
    for (const Face& f : kF) {
      int na = f.n[0] ? 0 : (f.n[1] ? 1 : 2);
      std::uint32_t base = std::uint32_t(mesh.vertices.size());
      static constexpr float kC[4][2] = {{-1,-1},{1,-1},{1,1},{-1,1}};
      for (auto& cn : kC) {
        float l[3]; l[na] = f.s * half[na];
        l[f.u] = cn[0] * half[f.u]; l[f.v] = cn[1] * half[f.v];
        float py = l[1] * cp - l[2] * sp, pz = l[1] * sp + l[2] * cp;
        float ny = f.n[1] * cp - f.n[2] * sp, nz = f.n[1] * sp + f.n[2] * cp;
        vert(x + l[0], y + py, z + pz, f.n[0], ny, nz,
             (cn[0]*0.5f+0.5f) * size[f.u], (cn[1]*0.5f+0.5f) * size[f.v], c);
      }
      // Winding must match the outward normal on every face: the
      // (u,v) corner order is left-handed for x/y faces, right-
      // handed for z faces (verified numerically per shape).
      bool flip = (na != 2) != (f.s < 0);
      if (!flip) { tri(base,base+1,base+2); tri(base,base+2,base+3); }
      else { tri(base,base+2,base+1); tri(base,base+3,base+2); }
    }
  }
  void sphere(float x, float y, float z, float rx, float ry, float rz,
              Color c, int seg = 12) {
    int rings = std::max(4, seg / 2);
    std::uint32_t base = std::uint32_t(mesh.vertices.size());
    for (int i = 0; i <= rings; i++) {
      float phi = 3.14159265f * i / rings;
      for (int j = 0; j <= seg; j++) {
        float th = 2 * 3.14159265f * j / seg;
        float nx = std::sin(phi) * std::sin(th), ny = std::cos(phi),
              nz = std::sin(phi) * std::cos(th);
        vert(x + rx*nx, y + ry*ny, z + rz*nz, nx, ny, nz,
             float(j)/seg * 2, float(i)/rings * 2, c);
      }
    }
    for (int i = 0; i < rings; i++)
      for (int j = 0; j < seg; j++) {
        std::uint32_t a = base + i*(seg+1)+j, b = a+1, d = a+seg+1, e = d+1;
        tri(a,d,b); tri(b,d,e);
      }
  }
  void cone(float x, float y, float z, float rx, float rz, float h,
            Color c, int seg = 10, float pitch = 0) {
    pitchPivot[0]=x; pitchPivot[1]=y; pitchPivot[2]=z; curPitch=pitch;
    std::uint32_t base = std::uint32_t(mesh.vertices.size());
    vert(x, y + h/2, z, 0, 1, 0, 0.5f, 1, c);
    for (int j = 0; j <= seg; j++) {
      float th = 2 * 3.14159265f * j / seg;
      vert(x + rx*std::sin(th), y - h/2, z + rz*std::cos(th),
           std::sin(th), 0.3f, std::cos(th), float(j)/seg*2, 0, c);
    }
    for (int j = 0; j < seg; j++) tri(base, base+1+j, base+2+j);
    curPitch=0;
  }
  void cyl(float x, float y, float z, float rx, float rz, float h,
           Color c, int seg = 12, float pitch = 0) {
    pitchPivot[0]=x; pitchPivot[1]=y; pitchPivot[2]=z; curPitch=pitch;
    std::uint32_t base = std::uint32_t(mesh.vertices.size());
    for (int ring = 0; ring < 2; ring++)
      for (int j = 0; j <= seg; j++) {
        float th = 2 * 3.14159265f * j / seg;
        vert(x + rx*std::sin(th), y + (ring ? h/2 : -h/2),
             z + rz*std::cos(th), std::sin(th), 0, std::cos(th),
             float(j)/seg*2, float(ring), c);
      }
    for (int j = 0; j < seg; j++) {
      std::uint32_t a = base+j, b = a+1, d = a+seg+1, e = d+1;
      tri(a,b,d); tri(b,e,d);
    }
    // caps
    std::uint32_t cb = std::uint32_t(mesh.vertices.size());
    vert(x, y+h/2, z, 0,1,0, .5f,.5f, c);
    vert(x, y-h/2, z, 0,-1,0, .5f,.5f, c);
    for (int j = 0; j < seg; j++) {
      tri(cb, base+seg+1+j, base+seg+2+j);
      tri(cb+1, base+j+1, base+j);
    }
    curPitch=0;
  }
  // Segment (tapered cylinder between two local points) for
  // trunks/branches/awning scallops.
  void seg(float x1,float y1,float z1,float x2,float y2,float z2,
           float r, Color c, int n = 8) {
    float dx=x2-x1, dy=y2-y1, dz=z2-z1;
    float len = std::hypot(dx,dy,dz); if (len <= 0) return;
    float ux=dx/len, uy=dy/len, uz=dz/len;
    float ax = std::fabs(uy) < 0.9f ? 0 : 1, ay = std::fabs(uy) < 0.9f ? 1 : 0;
    float px = uy*0 - uz*ay, py = uz*ax - ux*0, pz = ux*ay - uy*ax;
    float pl = std::hypot(px,py,pz); if (pl<=0) return;
    px/=pl; py/=pl; pz/=pl;
    float qx = uy*pz-uz*py, qy = uz*px-ux*pz, qz = ux*py-uy*px;
    std::uint32_t base = std::uint32_t(mesh.vertices.size());
    for (int ring = 0; ring < 2; ring++) {
      float cx = ring?x2:x1, cy = ring?y2:y1, cz = ring?z2:z1;
      for (int j = 0; j <= n; j++) {
        float th = 2*3.14159265f*j/n, co=std::cos(th), si=std::sin(th);
        float nx = px*co+qx*si, ny = py*co+qy*si, nz = pz*co+qz*si;
        vert(cx+r*nx, cy+r*ny, cz+r*nz, nx, ny, nz, float(j)/n, float(ring), c);
      }
    }
    for (int j = 0; j < n; j++) {
      std::uint32_t a=base+j,b=a+1,d=a+n+1,e=d+1;
      tri(a,b,d); tri(b,e,d);
    }
  }
};
}  // namespace detail

// Build the merged mesh. Fully generic declarative rendering: the
// app knows only primitive shapes (box/sphere/cone/cylinder/
// segment). A game package declares any composite design as parts
// (scene.composites / object.parts, fractions of object size,
// colour placeholders $color/$paint/$accent/$color2/$goodsN), so a
// new developer design renders with no app update. Objects without
// parts render as their declared primitive shape.
inline Color resolvePartColor(const RenderBox& o, const ScenePart& part) {
  const std::string& c = part.color;
  Color base = o.color;
  if (c == "$paint" && o.hasPaint) base = o.paint;
  else if (c == "$accent" && o.hasAccent) base = o.accent;
  else if (c == "$color2" && o.hasColor2) base = o.color2;
  else if (c.rfind("$goods", 0) == 0 && !o.goods.empty()) {
    int idx = c.size() > 6 ? c[6] - '0' : 0;
    if (idx < 0) idx = 0;
    base = o.goods[std::size_t(idx) % o.goods.size()];
  } else if (!c.empty() && c[0] == '#') {
    auto nib = [](char ch) -> int {
      if (ch >= '0' && ch <= '9') return ch - '0';
      if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
      if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
      return -1;
    };
    if (c.size() == 7) {
      int v[6]; bool ok = true;
      for (int i = 0; i < 6; i++) { v[i] = nib(c[1+i]); ok = ok && v[i] >= 0; }
      if (ok) base = Color{std::uint8_t(v[0]*16+v[1]),
                           std::uint8_t(v[2]*16+v[3]),
                           std::uint8_t(v[4]*16+v[5]), 255};
    }
  }
  return detail::mulCol(base, part.shade);
}
inline SceneMesh buildSceneMesh(std::span<const RenderBox> boxes,
                                std::size_t* skipped = nullptr) {
  SceneMesh mesh;
  mesh.vertices.reserve(boxes.size() * 96);
  mesh.indices.reserve(boxes.size() * 144);
  // 32 m spatial cells for frustum culling (see SceneMesh::Cell).
  struct CellBuild {
    std::map<std::string, std::vector<std::uint32_t>> batchIdx;
    std::map<std::string, std::vector<BoxInstance>> instIdx;
    float min[3] = {1e30f,1e30f,1e30f}, max[3] = {-1e30f,-1e30f,-1e30f};
  };
  std::map<std::int64_t, CellBuild> cellBuild;
  for (const RenderBox& o : boxes) {
    if (!o.center.isFinite() || !o.size.isFinite() || o.size.x <= 0 ||
        o.size.y <= 0 || o.size.z <= 0) {
      if (skipped) (*skipped)++;
      continue;
    }
    mesh.boxes++;
    const std::int64_t cellKey =
        (std::int64_t(std::floor(o.center.x / 16.f)) << 32) |
        std::uint32_t(std::floor(o.center.z / 16.f));
    CellBuild& cell = cellBuild[cellKey];
    detail::Emitter e(mesh, cell.batchIdx, o);
    const std::size_t vertStart = mesh.vertices.size();
    // AABB expanded from the actually emitted vertices below, after
    // the object is built (accurate for composites/rotated parts).
    struct ExpandAabb {
      SceneMesh& mesh; CellBuild& cell; std::size_t start;
      ~ExpandAabb() {
        for (std::size_t i = start; i < mesh.vertices.size(); i++)
          for (int a = 0; a < 3; a++) {
            cell.min[a] = std::min(cell.min[a], mesh.vertices[i].pos[a]);
            cell.max[a] = std::max(cell.max[a], mesh.vertices[i].pos[a]);
          }
      }
    } expand{mesh, cell, vertStart};
    float sx=o.size.x, sy=o.size.y, sz=o.size.z;
    if (!o.parts.empty()) {
      for (const ScenePart& part : o.parts) {
        e.tex = part.texture.empty() ? "none" : part.texture;
        Color c = resolvePartColor(o, part);
        float x=part.pos.x*sx, y=part.pos.y*sy, z=part.pos.z*sz;
        float px=std::fabs(part.size.x*sx), py=std::fabs(part.size.y*sy),
              pz=std::fabs(part.size.z*sz);
        int seg = part.seg > 0 ? part.seg : 12;
        if (part.shape == "sphere")
          e.sphere(x,y,z,px/2,py/2,pz/2,c,seg);
        else if (part.shape == "cone")
          e.cone(x,y,z,px/2,pz/2,py,c,seg,part.pitch);
        else if (part.shape == "cylinder")
          e.cyl(x,y,z,px/2,pz/2,py,c,seg,part.pitch);
        else if (part.shape == "segment")
          e.seg(x,y,z,part.end.x*sx,part.end.y*sy,part.end.z*sz,
                std::fabs(part.r*sx),c,seg > 0 ? seg : 8);
        else
          e.box(x,y,z,px,py,pz,c,part.pitch);
      }
      continue;
    }
    e.tex = o.texture.empty() ? "none" : o.texture;
    if (o.type == "sphere") {
      float d=std::max({sx,sy,sz});
      e.sphere(0,0,0,sx/2,sy/2,sz/2,o.color,d<=0.7f?10:d<=1.5f?12:14);
    } else if (o.type == "cone") {
      e.cone(0,0,0,sx/2,sz/2,sy,o.color,10);
    } else if (o.type == "cylinder") {
      e.cyl(0,0,0,sx/2,sz/2,sy,o.color,12);
    } else {
      // Plain box: instanced. AABB from rotated half extents.
      BoxInstance inst{};
      inst.center[0] = o.center.x; inst.center[1] = o.center.y;
      inst.center[2] = o.center.z;
      inst.size[0] = sx; inst.size[1] = sy; inst.size[2] = sz;
      inst.rot[0] = e.cr; inst.rot[1] = e.sr;
      inst.color[0] = o.color.r; inst.color[1] = o.color.g;
      inst.color[2] = o.color.b; inst.color[3] = o.color.a;
      cell.instIdx[e.tex].push_back(inst);
      float hx = (std::fabs(e.cr) * sx + std::fabs(e.sr) * sz) / 2;
      float hz = (std::fabs(e.sr) * sx + std::fabs(e.cr) * sz) / 2;
      cell.min[0] = std::min(cell.min[0], o.center.x - hx);
      cell.max[0] = std::max(cell.max[0], o.center.x + hx);
      cell.min[1] = std::min(cell.min[1], o.center.y - sy / 2);
      cell.max[1] = std::max(cell.max[1], o.center.y + sy / 2);
      cell.min[2] = std::min(cell.min[2], o.center.z - hz);
      cell.max[2] = std::max(cell.max[2], o.center.z + hz);
    }
  }
  for (auto& [cellKey, cell] : cellBuild) {
    SceneMesh::Cell out;
    for (int i = 0; i < 3; i++) { out.min[i] = cell.min[i]; out.max[i] = cell.max[i]; }
    for (auto& [key, idx] : cell.batchIdx) {
      if (idx.empty()) continue;
      SceneBatch batch;
      batch.textureKey = key;
      batch.firstIndex = std::uint32_t(mesh.indices.size());
      batch.indexCount = std::uint32_t(idx.size());
      mesh.indices.insert(mesh.indices.end(), idx.begin(), idx.end());
      out.batches.push_back(batch);
      mesh.batches.push_back(std::move(batch));
    }
    for (auto& [key, insts] : cell.instIdx) {
      if (insts.empty()) continue;
      InstanceBatch batch;
      batch.textureKey = key;
      batch.firstInstance = std::uint32_t(mesh.instances.size());
      batch.instanceCount = std::uint32_t(insts.size());
      mesh.instances.insert(mesh.instances.end(), insts.begin(),
                            insts.end());
      out.instanceBatches.push_back(batch);
      mesh.instanceBatches.push_back(std::move(batch));
    }
    if (!out.batches.empty() || !out.instanceBatches.empty())
      mesh.cells.push_back(std::move(out));
  }
  // Assign texture ids once and pre-sort every cell's batches by
  // id, so the renderer only walks visible cells in order and
  // groups consecutive ids into one bind + indirect draw.
  {
    std::map<std::string, std::uint32_t> ids;
    for (auto& b : mesh.batches)
      if (!ids.count(b.textureKey))
        ids[b.textureKey] = std::uint32_t(ids.size());
    for (auto& b : mesh.instanceBatches)
      if (!ids.count(b.textureKey))
        ids[b.textureKey] = std::uint32_t(ids.size());
    for (auto& b : mesh.batches) b.textureId = ids[b.textureKey];
    for (auto& b : mesh.instanceBatches) b.textureId = ids[b.textureKey];
    for (auto& cell : mesh.cells) {
      for (auto& b : cell.batches) b.textureId = ids[b.textureKey];
      for (auto& b : cell.instanceBatches) b.textureId = ids[b.textureKey];
      std::sort(cell.batches.begin(), cell.batches.end(),
                [](const SceneBatch& a, const SceneBatch& b) {
                  return a.textureId < b.textureId;
                });
      std::sort(cell.instanceBatches.begin(), cell.instanceBatches.end(),
                [](const InstanceBatch& a, const InstanceBatch& b) {
                  return a.textureId < b.textureId;
                });
    }
    std::sort(mesh.batches.begin(), mesh.batches.end(),
              [](const SceneBatch& a, const SceneBatch& b) {
                return a.textureId < b.textureId;
              });
    std::sort(mesh.instanceBatches.begin(), mesh.instanceBatches.end(),
              [](const InstanceBatch& a, const InstanceBatch& b) {
                return a.textureId < b.textureId;
              });
  }
  return mesh;
}

// ------------------------------------------------------------------
// Skinned character (protected Boy/Girl).
// ------------------------------------------------------------------
inline constexpr int kMaxGpuJoints = 64;  // shipped rigs: 52 joints
struct SkinnedVertex {
  float pos[3];
  float normal[3];
  float uv[2];
  std::uint8_t joints[4];
  std::uint8_t weights[4];
};
static_assert(sizeof(SkinnedVertex) == 40, "skinned vertex layout");
struct CharacterMesh {
  bool ok = false;
  std::string error;
  int joints = 0;
  std::vector<SkinnedVertex> vertices;
  std::vector<std::uint32_t> indices;
};

// Extract GPU-ready skinned vertices from a parsed .gvchar.
// Normals are i8/127, UVs u16/65535 in the container.
inline CharacterMesh extractCharacterMesh(const session::GvChar& ch) {
  CharacterMesh out;
  if (!ch.ok) { out.error = "character asset not loaded"; return out; }
  if (ch.joints > kMaxGpuJoints) {
    out.error = "character joints exceed GPU skinning budget";
    return out;
  }
  auto pos = ch.sectionBytes("pos"), nrm = ch.sectionBytes("nrm"),
       uv = ch.sectionBytes("uv"), jnt = ch.sectionBytes("joints"),
       wgt = ch.sectionBytes("weights"), idx = ch.sectionBytes("idx");
  if (pos.size() < std::size_t(ch.verts) * 12 ||
      nrm.size() < std::size_t(ch.verts) * 3 ||
      uv.size() < std::size_t(ch.verts) * 4 ||
      jnt.size() < std::size_t(ch.verts) * 4 ||
      wgt.size() < std::size_t(ch.verts) * 4 ||
      idx.size() < std::size_t(ch.tris) * 6) {
    out.error = "character section missing/short";
    return out;
  }
  out.joints = ch.joints;
  out.vertices.resize(std::size_t(ch.verts));
  for (int i = 0; i < ch.verts; i++) {
    SkinnedVertex& v = out.vertices[std::size_t(i)];
    std::memcpy(v.pos, pos.data() + std::size_t(i) * 12, 12);
    for (int k = 0; k < 3; k++)
      v.normal[k] = std::int8_t(nrm[std::size_t(i) * 3 + k]) / 127.f;
    std::uint16_t u, w;
    std::memcpy(&u, uv.data() + std::size_t(i) * 4, 2);
    std::memcpy(&w, uv.data() + std::size_t(i) * 4 + 2, 2);
    v.uv[0] = u / 65535.f;
    v.uv[1] = w / 65535.f;
    std::memcpy(v.joints, jnt.data() + std::size_t(i) * 4, 4);
    std::memcpy(v.weights, wgt.data() + std::size_t(i) * 4, 4);
    for (float p : v.pos)
      if (!std::isfinite(p)) { out.error = "non-finite vertex"; return out; }
  }
  out.indices.resize(std::size_t(ch.tris) * 3);
  for (std::size_t i = 0; i < out.indices.size(); i++) {
    std::uint16_t v;
    std::memcpy(&v, idx.data() + i * 2, 2);
    if (v >= ch.verts) { out.error = "index out of range"; return out; }
    out.indices[i] = v;
  }
  out.ok = true;
  return out;
}

// Pack bone matrices for the GPU uniform buffer: kMaxGpuJoints mat4,
// identity-padded. Returns false on joint-count mismatch.
inline bool packBones(const std::vector<std::array<float, 16>>& bones,
                      std::array<float, kMaxGpuJoints * 16>& out) {
  if (bones.empty() || bones.size() > std::size_t(kMaxGpuJoints))
    return false;
  static_assert(kMaxGpuJoints * 16 == 1024, "bone UBO is 64 mat4");
  for (std::size_t j = 0; j < out.size() / 16; j++) {
    float* dst = &out[j * 16];
    if (j < bones.size()) {
      std::memcpy(dst, bones[j].data(), 64);
    } else {
      std::memset(dst, 0, 64);
      dst[0] = dst[5] = dst[10] = dst[15] = 1.f;
    }
  }
  return true;
}

// CPU skinning: identical 4-influence blend to the vertex shader.
// Output is textured scene vertices (colour = white tint) so the
// CPU path draws through the same textured pipeline as the scene.
// `model` places the character (position/facing/scale) in the world.
inline bool cpuSkin(const CharacterMesh& mesh,
                    const std::vector<std::array<float, 16>>& bones,
                    const Mat4& model, std::vector<SceneVertex>& out) {
  if (!mesh.ok || int(bones.size()) != mesh.joints) return false;
  out.resize(mesh.vertices.size());
  for (std::size_t i = 0; i < mesh.vertices.size(); i++) {
    const SkinnedVertex& v = mesh.vertices[i];
    float p[3] = {0, 0, 0}, n[3] = {0, 0, 0};
    float wsum = 0;
    for (int k = 0; k < 4; k++) {
      float w = v.weights[k] / 255.f;
      if (w == 0) continue;
      wsum += w;
      int j = std::min<int>(v.joints[k], mesh.joints - 1);
      const auto& b = bones[std::size_t(j)];
      for (int r = 0; r < 3; r++) {
        p[r] += w * (b[r] * v.pos[0] + b[4 + r] * v.pos[1] +
                     b[8 + r] * v.pos[2] + b[12 + r]);
        n[r] += w * (b[r] * v.normal[0] + b[4 + r] * v.normal[1] +
                     b[8 + r] * v.normal[2]);
      }
    }
    if (wsum <= 0) {  // unweighted vertex: keep bind position
      std::memcpy(p, v.pos, sizeof(p));
      std::memcpy(n, v.normal, sizeof(n));
    }
    SceneVertex& o = out[i];
    float on[3];
    for (int r = 0; r < 3; r++) {
      o.pos[r] = model.at(r, 0) * p[0] + model.at(r, 1) * p[1] +
                 model.at(r, 2) * p[2] + model.at(r, 3);
      on[r] = model.at(r, 0) * n[0] + model.at(r, 1) * n[1] +
              model.at(r, 2) * n[2];
    }
    float nl = std::hypot(on[0], on[1], on[2]);
    if (nl > 0)
      for (float& c : on) c /= nl;
    o.setNormal(on[0], on[1], on[2]);
    o.uv[0] = v.uv[0]; o.uv[1] = v.uv[1];
    o.setColor(255, 255, 255, 255);
    if (!std::isfinite(o.pos[0] + o.pos[1] + o.pos[2])) return false;
  }
  return true;
}

// Append one CPU-skinned character copy to existing world-space
// vertices/indices (remote players: many copies of the protected
// mesh in one draw). Indices are offset by the pre-append vertex
// count. On failure both outputs are left untouched.
inline bool cpuSkinAppend(const CharacterMesh& mesh,
                          const std::vector<std::array<float, 16>>& bones,
                          const Mat4& model,
                          std::vector<SceneVertex>& outVertices,
                          std::vector<std::uint32_t>& outIndices,
                          std::vector<SceneVertex>& scratch) {
  // Caller-owned scratch: capacity is retained across frames, so
  // remote-player skinning performs no per-frame allocation.
  if (!cpuSkin(mesh, bones, model, scratch)) return false;
  const std::vector<SceneVertex>& skinned = scratch;
  const std::uint32_t base = std::uint32_t(outVertices.size());
  outVertices.insert(outVertices.end(), skinned.begin(), skinned.end());
  outIndices.reserve(outIndices.size() + mesh.indices.size());
  for (std::uint32_t index : mesh.indices) outIndices.push_back(base + index);
  return true;
}
inline bool cpuSkinAppend(const CharacterMesh& mesh,
                          const std::vector<std::array<float, 16>>& bones,
                          const Mat4& model,
                          std::vector<SceneVertex>& outVertices,
                          std::vector<std::uint32_t>& outIndices) {
  std::vector<SceneVertex> scratch;
  return cpuSkinAppend(mesh, bones, model, outVertices, outIndices,
                       scratch);
}

// Character world transform: .gvchar model faces +X (same data as
// Capacitor rig; old queueRigged axis map: model +X -> local +Z,
// model Z -> local -X). Without axis map character walked sideways.
// Height ~1.0, feet y=0. Shipped character height is 1.7 m.
inline constexpr float kCharacterHeightM = 1.7f;
inline Mat4 characterModel(Vec3 feetPos, float facingYawRad,
                           float scale = 1.f) {
  float s = kCharacterHeightM * std::clamp(scale, 0.5f, 2.5f);
  Mat4 axis{};
  axis.m[2] = s;
  axis.m[5] = s;
  axis.m[8] = -s;
  axis.m[15] = 1.f;
  return multiply(translate(feetPos.x, feetPos.y, feetPos.z),
                  multiply(rotateY(facingYawRad), axis));
}

// Which skinning path a host should use. GPU when the renderer
// reports a working Vulkan device; CPU otherwise (never "none":
// the character must remain visible in the fallback).
enum class SkinningPath { Gpu, Cpu };
inline SkinningPath chooseSkinningPath(bool gpuRendererReady,
                                       int joints) {
  return (gpuRendererReady && joints > 0 && joints <= kMaxGpuJoints)
             ? SkinningPath::Gpu
             : SkinningPath::Cpu;
}

}  // namespace gv::render
