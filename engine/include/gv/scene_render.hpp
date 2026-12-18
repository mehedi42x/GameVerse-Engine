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
struct SceneVertex {
  float pos[3];
  float normal[3];
  float uv[2];
  float color[4];  // declared colour, linear-ish tint (sRGB/255)
};
static_assert(sizeof(SceneVertex) == 48, "scene vertex layout");
struct SceneBatch {
  std::string textureKey;
  std::uint32_t firstIndex = 0, indexCount = 0;
};
struct SceneMesh {
  std::vector<SceneVertex> vertices;
  std::vector<std::uint32_t> indices;
  std::vector<SceneBatch> batches;  // one draw per texture key
  std::size_t boxes = 0;
  bool empty() const { return indices.empty(); }
};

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
};
inline std::vector<RenderBox> renderBoxes(const session::DrawList& dl) {
  std::vector<RenderBox> out;
  out.reserve(dl.boxes.size());
  for (const auto& b : dl.boxes) {
    RenderBox r{b.center, b.size, b.color, b.rotY, b.texture};
    r.type=b.type; r.paint=b.paint; r.accent=b.accent; r.color2=b.color2;
    r.hasPaint=b.hasPaint; r.hasAccent=b.hasAccent; r.hasColor2=b.hasColor2;
    r.sign=b.sign; r.goods=b.goods;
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
    SceneVertex sv{};
    sv.pos[0] = center.x + x * cr + z * sr;
    sv.pos[1] = center.y + y;
    sv.pos[2] = center.z - x * sr + z * cr;
    sv.normal[0] = nx * cr + nz * sr; sv.normal[1] = ny;
    sv.normal[2] = -nx * sr + nz * cr;
    sv.uv[0] = u; sv.uv[1] = v;
    sv.color[0] = c.r / 255.f; sv.color[1] = c.g / 255.f;
    sv.color[2] = c.b / 255.f; sv.color[3] = c.a / 255.f;
    mesh.vertices.push_back(sv);
  }
  void tri(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    auto& idx = batchIdx[tex.empty() ? "none" : tex];
    idx.insert(idx.end(), {a, b, c});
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
      if (f.s > 0) { tri(base,base+1,base+2); tri(base,base+2,base+3); }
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
            Color c, int seg = 10) {
    std::uint32_t base = std::uint32_t(mesh.vertices.size());
    vert(x, y + h/2, z, 0, 1, 0, 0.5f, 1, c);
    for (int j = 0; j <= seg; j++) {
      float th = 2 * 3.14159265f * j / seg;
      vert(x + rx*std::sin(th), y - h/2, z + rz*std::cos(th),
           std::sin(th), 0.3f, std::cos(th), float(j)/seg*2, 0, c);
    }
    for (int j = 0; j < seg; j++) tri(base, base+2+j, base+1+j);
  }
  void cyl(float x, float y, float z, float rx, float rz, float h,
           Color c, int seg = 12) {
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

// Build the merged mesh with declared-type design geometry (the
// Capacitor design, ported): station = single-room mini-store,
// house, tree, cell plot bed, sign board, keeper figure, sphere/
// cone/cylinder shapes. UVs tile once per world metre on boxes.
inline SceneMesh buildSceneMesh(std::span<const RenderBox> boxes,
                                std::size_t* skipped = nullptr) {
  SceneMesh mesh;
  std::map<std::string, std::vector<std::uint32_t>> batchIdx;
  using detail::hexCol; using detail::mulCol;
  for (const RenderBox& o : boxes) {
    if (!o.center.isFinite() || !o.size.isFinite() || o.size.x <= 0 ||
        o.size.y <= 0 || o.size.z <= 0) {
      if (skipped) (*skipped)++;
      continue;
    }
    mesh.boxes++;
    detail::Emitter e(mesh, batchIdx, o);
    float sx=o.size.x, sy=o.size.y, sz=o.size.z;
    Color main = o.color;
    const std::string& t = o.type;
    e.tex = o.texture.empty() ? "none" : o.texture;
    if (t == "station") {
      // Single-room mini-store (owner reference): cream walls,
      // coloured pillars, striped scalloped awning, sign board,
      // wood counter, register, shelves+goods, Open sign board.
      Color trim = o.hasPaint ? o.paint : hexCol(0x7c3aed);
      Color accent = o.hasAccent ? o.accent : hexCol(0xa855f7);
      std::vector<Color> goods = o.goods.empty()
          ? std::vector<Color>{hexCol(0x22c55e),hexCol(0xf59e0b),hexCol(0x38bdf8)}
          : o.goods;
      float floorY=-sy/2, wallTop=floorY+3.25f, frontZ=sz/2-0.15f;
      Color cream=hexCol(0xfff7e8), warm=hexCol(0xfde8c8), white=hexCol(0xffffff);
      Color wood=hexCol(0xb07a45), woodD=hexCol(0x7c4a21), woodL=hexCol(0xc98d54);
      e.tex="none";
      e.box(0,floorY+0.06f,0.25f,sx+0.9f,0.12f,sz+1.1f,hexCol(0x9aa3b2));
      e.tex="wood"; e.box(0,floorY+0.16f,0,sx,0.10f,sz,wood); e.tex="none";
      e.box(0,floorY+1.625f,-sz/2+0.15f,sx,3.25f,0.3f,warm);
      for (int sd : {-1,1}) {
        e.box(sd*(sx/2-0.15f),floorY+1.625f,0,0.3f,3.25f,sz,cream);
        e.box(sd*(sx/2-0.28f),floorY+1.55f,frontZ,0.56f,3.10f,0.42f,trim);
        e.box(sd*(sx/2-0.28f),floorY+0.22f,frontZ+0.04f,0.72f,0.44f,0.54f,trim);
        e.box(sd*(sx/2-0.28f),floorY+3.02f,frontZ+0.04f,0.72f,0.30f,0.54f,trim);
      }
      e.box(0,wallTop-0.18f,frontZ,sx,0.36f,0.34f,cream);
      e.box(0,floorY+3.08f,sz*0.05f,1.7f,0.08f,0.55f,hexCol(0xfff3b0));
      e.box(0,wallTop+0.14f,0,sx+0.55f,0.28f,sz+0.55f,trim);
      e.box(0,wallTop+0.95f,frontZ-0.55f,sx*0.86f,1.18f,0.30f,trim);
      e.box(0,wallTop+0.95f,frontZ-0.36f,sx*0.80f,1.02f,0.06f,accent);
      int stripes=10; float awW=sx+0.7f, stripeW=awW/stripes;
      for (int ai=0;ai<stripes;ai++) {
        float ax=-awW/2+stripeW*(ai+0.5f);
        Color acol = ai%2 ? white : trim;
        e.box(ax,wallTop-0.28f,frontZ+0.52f,stripeW+0.02f,0.10f,1.35f,acol,0.42f);
        e.seg(ax,wallTop-0.55f,frontZ+1.02f,ax,wallTop-0.55f,frontZ+1.16f,
              stripeW*0.52f,acol,8);
      }
      e.tex="wood";
      e.box(0,floorY+0.62f,sz*0.20f,sx*0.86f,1.10f,0.62f,woodD);
      e.box(0,floorY+1.20f,sz*0.20f,sx*0.90f,0.10f,0.82f,woodL);
      for (int pi=0;pi<4;pi++)
        e.box(-sx*0.32f+pi*sx*0.21f,floorY+0.62f,sz*0.20f+0.34f,
              sx*0.17f,0.86f,0.05f,wood);
      e.tex="none";
      e.box(sx*0.30f,floorY+1.42f,sz*0.20f,0.62f,0.36f,0.10f,hexCol(0x1f2430));
      e.box(sx*0.30f,floorY+1.28f,sz*0.20f+0.10f,0.66f,0.08f,0.42f,hexCol(0x2b303c));
      for (int sh=0;sh<2;sh++) {
        float shelfY=floorY+1.55f+sh*0.85f;
        e.tex="wood"; e.box(-sx/2+0.62f,shelfY,-sz*0.08f,0.72f,0.08f,sz*0.52f,woodD);
        e.tex="none";
        for (int si=0;si<4;si++)
          e.box(-sx/2+0.62f,shelfY+0.27f,-sz*0.28f+si*sz*0.14f,
                0.52f,0.46f,0.40f,goods[(si+sh*2)%goods.size()]);
      }
      for (int gi=0;gi<3;gi++)
        e.box(-sx*0.34f+gi*0.52f,floorY+1.46f,sz*0.20f,0.44f,0.42f,0.40f,
              goods[gi%goods.size()]);
      e.box(sx/2+0.42f,floorY+2.62f,frontZ+0.30f,1.15f,0.10f,0.10f,hexCol(0x3b2f2f));
      e.box(sx/2+0.44f,floorY+1.82f,frontZ+0.30f,1.30f,0.82f,0.10f,hexCol(0xa16207));
    } else if (t == "house") {
      float wallH=sy*0.62f, wallY=-sy/2+wallH/2;
      e.tex="none";
      e.box(0,wallY,0,sx,wallH,sz,main);
      float roofY=-sy/2+wallH+sy*0.16f;
      e.box(0,roofY,sz*0.24f,sx*1.12f,sy*0.09f,sz*0.62f,hexCol(0xb45309),0.62f);
      e.box(0,roofY,-sz*0.24f,sx*1.12f,sy*0.09f,sz*0.62f,hexCol(0x92400e),-0.62f);
      e.box(sx*0.30f,sy*0.34f,-sz*0.16f,sx*0.14f,sy*0.30f,sz*0.14f,hexCol(0x78716c));
      e.box(0,-sy/2+wallH*0.36f,sz/2+0.03f,sx*0.24f,wallH*0.72f,0.08f,hexCol(0x7c4a21));
      e.sphere(sx*0.08f,-sy/2+wallH*0.36f,sz/2+0.09f,0.045f,0.045f,0.045f,hexCol(0xfbbf24),8);
      for (int sd : {-1,1}) {
        e.box(sd*sx*0.30f,wallY+wallH*0.12f,sz/2+0.03f,sx*0.22f,wallH*0.34f,0.07f,hexCol(0x7dd3fc));
        e.box(sd*sx*0.30f,wallY+wallH*0.12f,sz/2+0.11f,sx*0.24f,0.05f,0.04f,hexCol(0xffffff));
      }
    } else if (t == "tree" || t == "fruit-tree") {
      Color trunk=hexCol(0x6b4423), barkD=hexCol(0x4a2f18);
      e.tex="wood";
      e.seg(0,-sy/2,0,0,-sy*0.02f,0,sx*0.075f,trunk,8);
      for (int i=0;i<4;i++) {
        float ra=i*3.14159265f/2+0.35f;
        e.seg(0,-sy/2+0.10f,0,std::sin(ra)*sx*0.20f,-sy/2+0.02f,
              std::cos(ra)*sz*0.20f,sx*0.035f,barkD,6);
      }
      const float be[4][3]={{-0.34f,0.28f,0.10f},{0.34f,0.32f,-0.08f},
                            {-0.18f,0.42f,-0.22f},{0.20f,0.46f,0.20f}};
      for (auto& b:be)
        e.seg(0,-sy*0.04f,0,b[0]*sx,(b[1]-0.5f)*sy,b[2]*sz,sx*0.038f,trunk,6);
      e.tex="grass";
      e.sphere(0,sy*0.24f,0,sx*0.48f,sy*0.27f,sz*0.48f,main,12);
      e.sphere(-sx*0.30f,sy*0.10f,sz*0.14f,sx*0.32f,sy*0.20f,sz*0.32f,mulCol(main,0.82f),10);
      e.sphere(sx*0.30f,sy*0.14f,-sz*0.12f,sx*0.34f,sy*0.22f,sz*0.34f,mulCol(main,1.08f),10);
      e.sphere(-sx*0.16f,sy*0.38f,-sz*0.18f,sx*0.30f,sy*0.19f,sz*0.30f,hexCol(0x16a34a),10);
      e.sphere(sx*0.18f,sy*0.40f,sz*0.16f,sx*0.28f,sy*0.18f,sz*0.28f,hexCol(0x65a30d),10);
      e.sphere(0,sy*0.46f,0,sx*0.27f,sy*0.16f,sz*0.27f,mulCol(main,1.12f),10);
    } else if (t == "cell") {
      // Plot bed: declared colour (locked grass green / unlocked
      // soil brown), wood border, furrow rows on soil.
      e.box(0,0,0,sx,sy,sz,main);
      Color edge=hexCol(0x5b3a1a);
      e.tex="wood";
      e.box(0,sy*0.32f,sz/2-0.05f,sx+0.06f,sy*0.55f,0.18f,edge);
      e.box(0,sy*0.32f,-sz/2+0.05f,sx+0.06f,sy*0.55f,0.18f,edge);
      e.box(sx/2-0.05f,sy*0.32f,0,0.18f,sy*0.55f,sz+0.06f,edge);
      e.box(-sx/2+0.05f,sy*0.32f,0,0.18f,sy*0.55f,sz+0.06f,edge);
      e.tex="none";
      bool soil = main.r > main.g;  // brown unlocked bed
      if (soil)
        for (int i=-1;i<=1;i++)
          e.box(0,sy/2+0.03f,i*sz*0.28f,sx*0.86f,0.06f,sz*0.13f,hexCol(0x5f3a1c));
      else {  // locked: weeds like Capacitor drawGrow
        const float off[5][2]={{0,0},{-0.38f,-0.38f},{0.38f,-0.38f},{-0.38f,0.38f},{0.38f,0.38f}};
        for (auto& of:off)
          e.cone(of[0]*sx,sy/2+0.18f,of[1]*sz,0.14f,0.14f,0.36f,hexCol(0x65a30d),6);
      }
    } else if (t == "sign") {
      e.tex="wood";
      float pr=std::min(sx,sz)*0.16f+0.03f;
      e.cyl(0,-sy*0.24f,0,pr,pr,sy*0.52f,hexCol(0x7c4a21),10);
      e.box(0,sy*0.24f,0,sx,sy*0.52f,std::max(0.07f,sz*0.6f),main);
      e.tex="none";
      float pz=std::max(0.07f,sz*0.6f)/2+0.02f;
      e.box(0,sy*0.24f,pz,sx*0.88f,sy*0.44f,0.04f,hexCol(0xfef3c7));
      e.box(0,sy*0.24f,-pz,sx*0.88f,sy*0.44f,0.04f,hexCol(0xfef3c7));
    } else if (t == "npc" || t == "enemy") {
      // Keeper figure: legs, torso in declared colour, arms, head,
      // hair cap / hat. (Capacitor drawFigure proportions.)
      e.tex="none";
      float h=sy, w=sx;
      Color skin=hexCol(0xf2c49b), pants=hexCol(0x334155);
      for (int sd:{-1,1}) {
        e.box(sd*w*0.16f,-h/2+h*0.20f,0,w*0.24f,h*0.40f,w*0.26f,pants);
        e.box(sd*w*0.16f,-h/2+0.04f,0.03f,w*0.26f,0.08f,w*0.34f,hexCol(0x1f2430));
        e.box(sd*w*0.42f,-h/2+h*0.58f,0,w*0.18f,h*0.38f,w*0.20f,main);
        e.sphere(sd*w*0.42f,-h/2+h*0.36f,0,w*0.10f,w*0.10f,w*0.10f,skin,8);
      }
      e.box(0,-h/2+h*0.60f,0,w*0.62f,h*0.42f,w*0.36f,main);
      e.sphere(0,-h/2+h*0.90f,0,w*0.30f,h*0.13f,w*0.30f,skin,12);
      e.sphere(0,-h/2+h*0.96f,-w*0.05f,w*0.32f,h*0.10f,w*0.32f,hexCol(0x92400e),12);
      e.cyl(0,-h/2+h*0.99f,0,w*0.36f,w*0.36f,0.05f,main,12);
    } else if (t == "sphere") {
      float d=std::max({sx,sy,sz});
      e.sphere(0,0,0,sx/2,sy/2,sz/2,main,d<=0.7f?10:d<=1.5f?12:14);
    } else if (t == "cone") {
      e.cone(0,0,0,sx/2,sz/2,sy,main,10);
    } else if (t == "cylinder") {
      e.cyl(0,0,0,sx/2,sz/2,sy,main,12);
    } else if (t == "rock") {
      e.sphere(0,-sy*0.08f,0,sx*0.52f,sy*0.46f,sz*0.52f,main,11);
      e.sphere(-sx*0.30f,-sy*0.24f,sz*0.16f,sx*0.32f,sy*0.30f,sz*0.32f,mulCol(main,0.8f),10);
      e.sphere(sx*0.28f,-sy*0.18f,-sz*0.14f,sx*0.34f,sy*0.34f,sz*0.34f,mulCol(main,1.12f),10);
    } else if (t == "door") {
      Color frame=hexCol(0x7c4a21); e.tex="wood";
      e.box(-sx/2+sx*0.07f,0,0,sx*0.14f,sy,sz,frame);
      e.box(sx/2-sx*0.07f,0,0,sx*0.14f,sy,sz,frame);
      e.box(0,sy/2-sy*0.06f,0,sx,sy*0.12f,sz,frame);
      e.box(0,-sy*0.04f,0,sx*0.76f,sy*0.88f,sz*0.55f,main);
    } else if (t == "building") {
      float wallH=sy*0.58f, wallY=-sy/2+wallH/2; e.tex="none";
      e.box(0,wallY,0,sx,wallH,sz,main);
      float roofY=-sy/2+wallH+sy*0.15f;
      e.box(0,roofY,sz*0.26f,sx*1.10f,sy*0.09f,sz*0.58f,hexCol(0x7f1d1d),0.72f);
      e.box(0,roofY,-sz*0.26f,sx*1.10f,sy*0.09f,sz*0.58f,hexCol(0x991b1b),-0.72f);
      e.box(0,sy/2-sy*0.04f,0,sx*1.02f,sy*0.10f,sz*0.34f,hexCol(0x7f1d1d));
      float doorW=sx*0.42f, doorH=wallH*0.86f, doorY=-sy/2+doorH/2;
      e.box(0,doorY,sz/2+0.04f,doorW,doorH,0.09f,hexCol(0x991b1b));
      e.box(0,doorY,sz/2+0.10f,0.12f,doorH,0.05f,hexCol(0xffffff));
      e.cyl(sx*0.68f,-sy*0.06f,-sz*0.10f,sx*0.16f,sx*0.16f,sy*0.88f,hexCol(0xcbd5e1),14);
      e.cone(sx*0.68f,sy*0.44f,-sz*0.10f,sx*0.19f,sx*0.19f,sy*0.16f,hexCol(0x94a3b8),14);
    } else if (t == "island") {
      Color under = o.hasColor2 ? o.color2 : mulCol(main,0.55f);
      e.box(0,sy/2-0.13f,0,sx,0.28f,sz,main);
      e.tex="none";
      e.box(0,sy/2-0.36f,0,sx*1.015f,0.18f,sz*1.015f,mulCol(under,0.72f));
      e.cyl(0,sy/2-0.72f,0,sx*0.47f,sz*0.47f,0.55f,under,10);
      e.cyl(0,sy/2-1.18f,0,sx*0.38f,sz*0.38f,0.5f,mulCol(under,0.85f),10);
      e.cone(0,(sy/2-1.42f-sy/2)/2+0,0,sx*0.36f,sz*0.36f,sy-1.42f,mulCol(under,0.72f),10);
    } else if (t == "cloud") {
      e.sphere(0,0,0,sx*0.42f,sy*0.42f,sz*0.42f,main,11);
      e.sphere(-sx*0.34f,-sy*0.10f,sz*0.08f,sx*0.30f,sy*0.34f,sz*0.34f,mulCol(main,0.94f),10);
      e.sphere(sx*0.34f,-sy*0.08f,-sz*0.06f,sx*0.32f,sy*0.36f,sz*0.36f,main,10);
    } else if (t == "ladder") {
      e.box(-sx/2+0.07f,0,0,0.14f,sy,sz,main);
      e.box(sx/2-0.07f,0,0,0.14f,sy,sz,main);
      int rungs=std::max(2,int(sy/0.55f));
      for (int i=0;i<rungs;i++)
        e.box(0,-sy/2+(i+0.5f)*sy/rungs,0,sx-0.1f,0.11f,sz*0.8f,
              o.hasColor2?o.color2:hexCol(0xf59e0b));
    } else if (t == "spring") {
      e.cyl(0,-sy/2+0.10f,0,sx/2,sz/2,0.20f,hexCol(0x334155),14);
      e.cyl(0,-sy/2+0.32f,0,sx*0.30f,sz*0.30f,0.26f,hexCol(0x94a3b8),10);
      e.cyl(0,sy/2-0.11f,0,sx/2,sz/2,0.22f,main,14);
    } else if (t == "spike") {
      e.box(0,-sy/2+0.09f,0,sx,0.18f,sz,o.hasColor2?o.color2:hexCol(0x334155));
      int nx=std::max(1,int(std::round(sx/0.55f))), nz=std::max(1,int(std::round(sz/0.55f)));
      for (int ix=0;ix<nx;ix++) for (int iz=0;iz<nz;iz++)
        e.cone((ix-(nx-1)/2.f)*(sx/nx),-sy/2+0.18f+(sy-0.18f)/2,
               (iz-(nz-1)/2.f)*(sz/nz),std::min(0.24f,sx/nx*0.42f),
               std::min(0.24f,sz/nz*0.42f),sy-0.18f,main,7);
    } else {
      e.box(0,0,0,sx,sy,sz,main);  // box / platform / fence / road
    }
  }
  for (auto& [key, idx] : batchIdx) {
    if (idx.empty()) continue;
    SceneBatch batch;
    batch.textureKey = key;
    batch.firstIndex = std::uint32_t(mesh.indices.size());
    batch.indexCount = std::uint32_t(idx.size());
    mesh.indices.insert(mesh.indices.end(), idx.begin(), idx.end());
    mesh.batches.push_back(std::move(batch));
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
    for (int r = 0; r < 3; r++) {
      o.pos[r] = model.at(r, 0) * p[0] + model.at(r, 1) * p[1] +
                 model.at(r, 2) * p[2] + model.at(r, 3);
      o.normal[r] = model.at(r, 0) * n[0] + model.at(r, 1) * n[1] +
                    model.at(r, 2) * n[2];
    }
    float nl = std::hypot(o.normal[0], o.normal[1], o.normal[2]);
    if (nl > 0)
      for (float& c : o.normal) c /= nl;
    o.uv[0] = v.uv[0]; o.uv[1] = v.uv[1];
    o.color[0] = o.color[1] = o.color[2] = o.color[3] = 1.f;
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
                          std::vector<std::uint32_t>& outIndices) {
  std::vector<SceneVertex> skinned;
  if (!cpuSkin(mesh, bones, model, skinned)) return false;
  const std::uint32_t base = std::uint32_t(outVertices.size());
  outVertices.insert(outVertices.end(), skinned.begin(), skinned.end());
  outIndices.reserve(outIndices.size() + mesh.indices.size());
  for (std::uint32_t index : mesh.indices) outIndices.push_back(base + index);
  return true;
}

// Character world transform: .gvchar model faces +X (same data as
// Capacitor rig; old queueRigged axis map: model +X -> local +Z,
// model Z -> local -X). Without axis map character walked sideways.
// Height ~1.0, feet y=0. Shipped character height is 1.7 m.
inline constexpr float kCharacterHeightM = 1.7f;
inline Mat4 characterModel(Vec3 feetPos, float facingYawRad) {
  Mat4 axis{};  // columns: X->(0,0,s) Y->(0,s,0) Z->(-s,0,0)
  axis.m[2] = kCharacterHeightM;
  axis.m[5] = kCharacterHeightM;
  axis.m[8] = -kCharacterHeightM;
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
