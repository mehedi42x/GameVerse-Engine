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
        put(x, y, 52 + 40 * n2, 130 + 70 * blade, 44 + 30 * n);
      } else if (name == "wood") {
        float grain = 0.5f + 0.5f * std::sin((y + 6 * n2) * 0.55f);
        float plank = (y % 32 == 0) ? 0.55f : 1.f;
        put(x, y, (150 + 55 * grain) * plank, (102 + 36 * grain) * plank,
            (58 + 20 * grain) * plank);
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
        float v = dark ? 168.f : 232.f;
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

// One renderable box (session draw-list item + declared texture).
struct RenderBox {
  Vec3 center, size{1, 1, 1};
  Color color{255, 255, 255, 255};
  float rotYDeg = 0;
  std::string texture;
};
inline std::vector<RenderBox> renderBoxes(const session::DrawList& dl) {
  std::vector<RenderBox> out;
  out.reserve(dl.boxes.size());
  for (const auto& b : dl.boxes)
    out.push_back(RenderBox{b.center, b.size, b.color, b.rotY, b.texture});
  return out;
}

// Build the merged mesh. UVs tile once per world metre on each face
// so texture density is uniform regardless of box size (a 40 m
// platform does not stretch one grass tile over its whole top).
// Degenerate/non-finite boxes are skipped and counted in `skipped`.
inline SceneMesh buildSceneMesh(std::span<const RenderBox> boxes,
                                std::size_t* skipped = nullptr) {
  SceneMesh mesh;
  std::map<std::string, std::vector<const RenderBox*>> byTexture;
  for (const RenderBox& b : boxes) {
    if (!b.center.isFinite() || !b.size.isFinite() || b.size.x <= 0 ||
        b.size.y <= 0 || b.size.z <= 0) {
      if (skipped) (*skipped)++;
      continue;
    }
    byTexture[b.texture.empty() ? "none" : b.texture].push_back(&b);
  }
  // Face table: normal, and the two tangent axes with their extents.
  struct Face { float n[3]; int uAxis, vAxis; float sign; };
  static constexpr Face kFaces[6] = {
      {{1, 0, 0}, 2, 1, 1},  {{-1, 0, 0}, 2, 1, -1},
      {{0, 1, 0}, 0, 2, 1},  {{0, -1, 0}, 0, 2, -1},
      {{0, 0, 1}, 0, 1, 1},  {{0, 0, -1}, 0, 1, -1},
  };
  for (auto& [key, list] : byTexture) {
    SceneBatch batch;
    batch.textureKey = key;
    batch.firstIndex = std::uint32_t(mesh.indices.size());
    for (const RenderBox* bp : list) {
      const RenderBox& b = *bp;
      mesh.boxes++;
      float half[3] = {b.size.x / 2, b.size.y / 2, b.size.z / 2};
      float size[3] = {b.size.x, b.size.y, b.size.z};
      float center[3] = {b.center.x, b.center.y, b.center.z};
      float rot = bounds::clampFinite(b.rotYDeg, -3600.f, 3600.f, 0.f) *
                  3.14159265f / 180.f;
      float cr = std::cos(rot), sr = std::sin(rot);
      auto rotate = [&](float x, float z, float& ox, float& oz) {
        ox = x * cr + z * sr;
        oz = -x * sr + z * cr;
      };
      float col[4] = {b.color.r / 255.f, b.color.g / 255.f,
                      b.color.b / 255.f, b.color.a / 255.f};
      for (const Face& f : kFaces) {
        int nAxis = f.n[0] != 0 ? 0 : (f.n[1] != 0 ? 1 : 2);
        std::uint32_t base = std::uint32_t(mesh.vertices.size());
        // Corners (u,v) in {(-,-),(+,-),(+,+),(-,+)}; winding chosen
        // so the face is counter-clockwise seen from outside for
        // +faces and flipped for -faces (frontFace=CCW in Vulkan
        // after the y-flip projection; cull mode stays NONE in the
        // renderer until device-verified, so winding is cosmetic
        // for correctness today but kept right for backface culling).
        static constexpr float kCorner[4][2] = {
            {-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (auto& corner : kCorner) {
          float local[3];
          local[nAxis] = f.sign * half[nAxis];
          local[f.uAxis] = corner[0] * half[f.uAxis];
          local[f.vAxis] = corner[1] * half[f.vAxis];
          float rx, rz;
          rotate(local[0], local[2], rx, rz);
          float nx, nz;
          rotate(f.n[0], f.n[2], nx, nz);
          SceneVertex v{};
          v.pos[0] = center[0] + rx;
          v.pos[1] = center[1] + local[1];
          v.pos[2] = center[2] + rz;
          v.normal[0] = nx; v.normal[1] = f.n[1]; v.normal[2] = nz;
          v.uv[0] = (corner[0] * 0.5f + 0.5f) * size[f.uAxis];
          v.uv[1] = (corner[1] * 0.5f + 0.5f) * size[f.vAxis];
          std::memcpy(v.color, col, sizeof(col));
          mesh.vertices.push_back(v);
        }
        if (f.sign > 0) {
          mesh.indices.insert(mesh.indices.end(),
                              {base, base + 1, base + 2, base, base + 2,
                               base + 3});
        } else {
          mesh.indices.insert(mesh.indices.end(),
                              {base, base + 2, base + 1, base, base + 3,
                               base + 2});
        }
      }
    }
    batch.indexCount =
        std::uint32_t(mesh.indices.size()) - batch.firstIndex;
    if (batch.indexCount > 0) mesh.batches.push_back(std::move(batch));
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
