#pragma once
// GPU skeletal skinning: joint matrices + GLSL ES 3.00 vertex shader +
// CPU reference implementation that matches the shader's maths.
//
// Honest scope:
//  * REAL today (CPU, always compiled, unit-tested): Mat4 maths
//    (column-major, glUniformMatrix4fv-ready), world-matrix hierarchy
//    evaluation, joint matrix computation (world * inverseBind),
//    inverse, uniform packing, skinned-vertex validation, the CPU
//    reference skinner, shader source, and capability checks.
//  * The shader is source only here: compiling/linking it and issuing
//    draws belongs to the GLES3 backend (gpu_renderer.hpp) once it
//    grows a skinned pipeline; no GL symbol is referenced from this
//    header and nothing here claims pixels were drawn. The shader
//    pairs with gpu::kFragmentShader (same varyings/lighting).
//  * Developer code never supplies GLSL or joint data directly: joints,
//    inverse-bind matrices and weights come from the platform asset
//    pipeline (protected Boy/Girl rig) and are validated here before
//    any upload. Every count/index/weight is bounds-checked first.
//  * Caps: kMaxSkinJoints = 48. The shader declares
//    u_joint_matrices[48] = 192 vertex uniform vectors; with u_mvp (4)
//    and u_normal_matrix (3) that is 199, under the GLES 3.0 minimum
//    MAX_VERTEX_UNIFORM_VECTORS of 224. Larger skeletons must be split
//    into multiple draws by the asset pipeline, not uploaded whole.
//  * Blending model (CPU and shader identical): weights are normalised
//    by their sum, a blended matrix M = sum(w_i * joint[i]) is formed,
//    position = M * p, normal = normalize(mat3(M) * n). This assumes
//    joint matrices are rigid/uniform-scale; non-uniform scale makes
//    normals approximate (same limitation in both implementations).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "gv/gpu_renderer.hpp"  // GpuStatus/GpuCaps/validateShaderSource
#include "gv/math.hpp"

namespace gv::gpu::skin {

inline constexpr std::size_t kMaxSkinJoints = 48;
inline constexpr std::size_t kMaxInfluences = 4;
inline constexpr std::size_t kMaxSkinnedVertices = 262144;
// u_joint_matrices[48] (192 vec4) + u_mvp (4) + u_normal_matrix (3).
inline constexpr int kRequiredVertexUniformVectors =
    static_cast<int>(kMaxSkinJoints) * 4 + 4 + 3;  // 199 <= 224 (ES 3.0 min)
inline constexpr int kRequiredVertexAttribs = 6;   // locations 0..5
inline constexpr float kMinWeightSum = 1e-6f;
inline constexpr float kMaxMatrixElement = 1e6f;

// Column-major 4x4 (GL convention): m[col*4 + row].
struct Mat4 {
  float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  static Mat4 identity() { return Mat4{}; }
  static Mat4 translation(float x, float y, float z) {
    Mat4 r;
    r.m[12] = x; r.m[13] = y; r.m[14] = z;
    return r;
  }
  static Mat4 scale(float x, float y, float z) {
    Mat4 r;
    r.m[0] = x; r.m[5] = y; r.m[10] = z;
    return r;
  }
  static Mat4 rotationX(float radians) {
    Mat4 r;
    float c = std::cos(radians), s = std::sin(radians);
    r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c;
    return r;
  }
  static Mat4 rotationY(float radians) {
    Mat4 r;
    float c = std::cos(radians), s = std::sin(radians);
    r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c;
    return r;
  }
  static Mat4 rotationZ(float radians) {
    Mat4 r;
    float c = std::cos(radians), s = std::sin(radians);
    r.m[0] = c; r.m[1] = s; r.m[4] = -s; r.m[5] = c;
    return r;
  }
  bool isFinite() const {
    for (float v : m)
      if (!std::isfinite(v) || v > kMaxMatrixElement ||
          v < -kMaxMatrixElement)
        return false;
    return true;
  }
};

// a * b: applies b first, then a (column-vector convention).
inline Mat4 multiply(const Mat4& a, const Mat4& b) {
  Mat4 r;
  for (int col = 0; col < 4; ++col)
    for (int row = 0; row < 4; ++row) {
      float sum = 0.f;
      for (int k = 0; k < 4; ++k) sum += a.m[k * 4 + row] * b.m[col * 4 + k];
      r.m[col * 4 + row] = sum;
    }
  return r;
}

inline Vec3 transformPoint(const Mat4& a, Vec3 p) {
  float x = a.m[0] * p.x + a.m[4] * p.y + a.m[8] * p.z + a.m[12];
  float y = a.m[1] * p.x + a.m[5] * p.y + a.m[9] * p.z + a.m[13];
  float z = a.m[2] * p.x + a.m[6] * p.y + a.m[10] * p.z + a.m[14];
  float w = a.m[3] * p.x + a.m[7] * p.y + a.m[11] * p.z + a.m[15];
  if (w != 0.f && w != 1.f) { x /= w; y /= w; z /= w; }
  return {x, y, z};
}
inline Vec3 transformDirection(const Mat4& a, Vec3 d) {
  return {a.m[0] * d.x + a.m[4] * d.y + a.m[8] * d.z,
          a.m[1] * d.x + a.m[5] * d.y + a.m[9] * d.z,
          a.m[2] * d.x + a.m[6] * d.y + a.m[10] * d.z};
}

// General inverse (Gauss-Jordan, partial pivot). False on singular or
// non-finite input; `out` is untouched on failure.
inline bool inverse(const Mat4& in, Mat4& out) {
  if (!in.isFinite()) return false;
  float a[4][8];
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 4; ++col) a[row][col] = in.m[col * 4 + row];
    for (int col = 0; col < 4; ++col) a[row][4 + col] = row == col ? 1.f : 0.f;
  }
  for (int col = 0; col < 4; ++col) {
    int pivot = col;
    for (int row = col + 1; row < 4; ++row)
      if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
    if (std::fabs(a[pivot][col]) < 1e-12f) return false;  // singular
    if (pivot != col)
      for (int j = 0; j < 8; ++j) std::swap(a[pivot][j], a[col][j]);
    float inv_pivot = 1.f / a[col][col];
    for (int j = 0; j < 8; ++j) a[col][j] *= inv_pivot;
    for (int row = 0; row < 4; ++row) {
      if (row == col) continue;
      float factor = a[row][col];
      for (int j = 0; j < 8; ++j) a[row][j] -= factor * a[col][j];
    }
  }
  Mat4 result;
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 4; ++col)
      result.m[col * 4 + row] = a[row][4 + col];
  if (!result.isFinite()) return false;
  out = result;
  return true;
}

// World matrices from a joint hierarchy. Parents must precede children
// (parent[i] < i, or -1 for a root): that ordering makes cycles
// impossible by construction and evaluation a single forward pass.
inline GpuStatus computeWorldMatrices(const std::int32_t* parents,
                                      const Mat4* local, std::size_t count,
                                      Mat4* out_world) {
  if (count > kMaxSkinJoints) return GpuStatus::QuotaExceeded;
  if (count != 0 && (!parents || !local || !out_world))
    return GpuStatus::InvalidArgument;
  for (std::size_t i = 0; i < count; ++i) {
    if (!local[i].isFinite()) return GpuStatus::InvalidArgument;
    std::int32_t parent = parents[i];
    if (parent == -1) {
      out_world[i] = local[i];
    } else if (parent >= 0 && static_cast<std::size_t>(parent) < i) {
      out_world[i] = multiply(out_world[parent], local[i]);
      if (!out_world[i].isFinite()) return GpuStatus::InvalidArgument;
    } else {
      return GpuStatus::InvalidArgument;  // cycle / forward reference
    }
  }
  return GpuStatus::Ok;
}

// Joint (skin) matrices: joint[i] = world[i] * inverseBind[i].
inline GpuStatus computeJointMatrices(const Mat4* world,
                                      const Mat4* inverse_bind,
                                      std::size_t count, Mat4* out_joint) {
  if (count > kMaxSkinJoints) return GpuStatus::QuotaExceeded;
  if (count != 0 && (!world || !inverse_bind || !out_joint))
    return GpuStatus::InvalidArgument;
  for (std::size_t i = 0; i < count; ++i) {
    if (!world[i].isFinite() || !inverse_bind[i].isFinite())
      return GpuStatus::InvalidArgument;
    out_joint[i] = multiply(world[i], inverse_bind[i]);
    if (!out_joint[i].isFinite()) return GpuStatus::InvalidArgument;
  }
  return GpuStatus::Ok;
}

// Pack for glUniformMatrix4fv(loc, count, GL_FALSE, out): column-major
// already, so this is a checked copy. Capacity is in floats.
inline GpuStatus packJointMatrices(const Mat4* joints, std::size_t count,
                                   float* out, std::size_t out_capacity) {
  if (count > kMaxSkinJoints) return GpuStatus::QuotaExceeded;
  if (count != 0 && (!joints || !out)) return GpuStatus::InvalidArgument;
  if (out_capacity < count * 16) return GpuStatus::QuotaExceeded;
  for (std::size_t i = 0; i < count; ++i) {
    if (!joints[i].isFinite()) return GpuStatus::InvalidArgument;
    std::memcpy(out + i * 16, joints[i].m, sizeof(float) * 16);
  }
  return GpuStatus::Ok;
}

// ---- Skinned vertex layout (extends GpuVertex locations 0..3) ----------
struct SkinnedVertex {
  float position[3] = {0.f, 0.f, 0.f};
  float normal[3] = {0.f, 0.f, 1.f};
  float uv[2] = {0.f, 0.f};
  std::uint8_t color[4] = {255, 255, 255, 255};
  std::uint8_t joints[4] = {0, 0, 0, 0};   // location 4, uvec4 in shader
  float weights[4] = {1.f, 0.f, 0.f, 0.f}; // location 5
};
static_assert(sizeof(SkinnedVertex) == 56, "skinned vertex layout drift");
static_assert(offsetof(SkinnedVertex, joints) == 36, "layout drift");
static_assert(offsetof(SkinnedVertex, weights) == 40, "layout drift");

struct SkinAttribDesc {
  std::uint32_t location;
  const char* name;  // must match the shader declaration
  int components;
  bool integer;      // glVertexAttribIPointer (joints) vs Pointer
  std::size_t offset;
};
inline constexpr std::array<SkinAttribDesc, 6> kSkinnedVertexLayout{{
    {0, "a_position", 3, false, offsetof(SkinnedVertex, position)},
    {1, "a_normal", 3, false, offsetof(SkinnedVertex, normal)},
    {2, "a_uv", 2, false, offsetof(SkinnedVertex, uv)},
    {3, "a_color", 4, false, offsetof(SkinnedVertex, color)},
    {4, "a_joints", 4, true, offsetof(SkinnedVertex, joints)},
    {5, "a_weights", 4, false, offsetof(SkinnedVertex, weights)},
}};

// One vertex against a joint count: finite, joint indices in range for
// every influence with weight > 0, weights finite/non-negative with a
// usable sum, non-degenerate normal. Zero-weight influences may carry
// any joint index < kMaxSkinJoints (padding), matching shader behaviour
// of still indexing the uniform array with them.
inline bool validateSkinnedVertex(const SkinnedVertex& v,
                                  std::size_t joint_count) {
  if (joint_count == 0 || joint_count > kMaxSkinJoints) return false;
  for (float f : v.position) if (!std::isfinite(f)) return false;
  for (float f : v.uv) if (!std::isfinite(f)) return false;
  float normal_len2 = 0.f;
  for (float f : v.normal) {
    if (!std::isfinite(f)) return false;
    normal_len2 += f * f;
  }
  if (!(normal_len2 > 1e-12f) || !std::isfinite(normal_len2)) return false;
  float sum = 0.f;
  for (std::size_t i = 0; i < kMaxInfluences; ++i) {
    float w = v.weights[i];
    if (!std::isfinite(w) || w < 0.f || w > 4.f) return false;
    if (v.joints[i] >= kMaxSkinJoints) return false;
    if (w > 0.f && v.joints[i] >= joint_count) return false;
    sum += w;
  }
  return sum > kMinWeightSum && std::isfinite(sum);
}

inline GpuStatus validateSkinnedMesh(const SkinnedVertex* verts,
                                     std::size_t count,
                                     std::size_t joint_count) {
  if (count > kMaxSkinnedVertices) return GpuStatus::QuotaExceeded;
  if (joint_count == 0 || joint_count > kMaxSkinJoints)
    return GpuStatus::InvalidArgument;
  if (count != 0 && !verts) return GpuStatus::InvalidArgument;
  for (std::size_t i = 0; i < count; ++i)
    if (!validateSkinnedVertex(verts[i], joint_count))
      return GpuStatus::InvalidArgument;
  return GpuStatus::Ok;
}

// ---- CPU reference (must match kSkinningVertexShader maths) ------------
struct SkinnedResult {
  Vec3 position;
  Vec3 normal;  // normalised
};

// Blended-matrix skinning of one vertex. False on any invalid input
// (same checks as validateSkinnedVertex) or a degenerate result.
inline bool skinVertex(const SkinnedVertex& v, const Mat4* joints,
                       std::size_t joint_count, SkinnedResult& out) {
  if (!joints || !validateSkinnedVertex(v, joint_count)) return false;
  float sum = 0.f;
  for (float w : v.weights) sum += w;
  Mat4 blended;
  for (float& e : blended.m) e = 0.f;
  for (std::size_t i = 0; i < kMaxInfluences; ++i) {
    float w = v.weights[i] / sum;  // shader normalises identically
    if (w == 0.f) continue;
    const Mat4& j = joints[v.joints[i]];
    if (!j.isFinite()) return false;
    for (int e = 0; e < 16; ++e) blended.m[e] += w * j.m[e];
  }
  Vec3 pos = transformPoint(blended,
                            {v.position[0], v.position[1], v.position[2]});
  Vec3 nrm = transformDirection(blended,
                                {v.normal[0], v.normal[1], v.normal[2]});
  if (!pos.isFinite() || !nrm.isFinite()) return false;
  float len = nrm.length();
  if (!(len > 1e-12f) || !std::isfinite(len)) return false;
  out.position = pos;
  out.normal = {nrm.x / len, nrm.y / len, nrm.z / len};
  return true;
}

// Batch form; stops at the first invalid vertex (nothing is written
// past it; earlier results remain -- callers validate the mesh first
// with validateSkinnedMesh when all-or-nothing matters).
inline GpuStatus skinVertices(const SkinnedVertex* verts, std::size_t count,
                              const Mat4* joints, std::size_t joint_count,
                              SkinnedResult* out) {
  if (count > kMaxSkinnedVertices) return GpuStatus::QuotaExceeded;
  if (count != 0 && (!verts || !joints || !out))
    return GpuStatus::InvalidArgument;
  for (std::size_t i = 0; i < count; ++i)
    if (!skinVertex(verts[i], joints, joint_count, out[i]))
      return GpuStatus::InvalidArgument;
  return GpuStatus::Ok;
}

// ---- Shader (GLSL ES 3.00; pairs with gpu::kFragmentShader) -------------
// Joint count in the array size must equal kMaxSkinJoints (test checks).
inline constexpr const char* kSkinningVertexShader = R"GLSL(#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in uvec4 a_joints;
layout(location = 5) in vec4 a_weights;
uniform mat4 u_mvp;
uniform mat3 u_normal_matrix;
uniform mat4 u_joint_matrices[48];
out vec2 v_uv;
out vec4 v_color;
out float v_light;
void main() {
  v_uv = a_uv;
  v_color = a_color;
  float weight_sum = a_weights.x + a_weights.y + a_weights.z + a_weights.w;
  vec4 w = a_weights / max(weight_sum, 1e-6);
  mat4 skin = w.x * u_joint_matrices[a_joints.x]
            + w.y * u_joint_matrices[a_joints.y]
            + w.z * u_joint_matrices[a_joints.z]
            + w.w * u_joint_matrices[a_joints.w];
  vec3 skinned_pos = (skin * vec4(a_position, 1.0)).xyz;
  vec3 skinned_normal = mat3(skin) * a_normal;
  vec3 n = normalize(u_normal_matrix * skinned_normal);
  vec3 sun = normalize(vec3(0.4, 0.8, 0.45));
  v_light = 0.55 + 0.45 * max(dot(n, sun), 0.0);
  gl_Position = u_mvp * vec4(skinned_pos, 1.0);
}
)GLSL";

// ---- Capability checks ---------------------------------------------------
struct SkinningCaps {
  int max_vertex_attribs = 0;
  int max_vertex_uniform_vectors = 0;  // GL_MAX_VERTEX_UNIFORM_VECTORS
};

// Fail-closed: zero/negative (failed driver query) is CapsTooLow.
inline GpuStatus validateSkinningCaps(const SkinningCaps& caps,
                                      std::vector<std::string>* reasons) {
  bool ok = true;
  auto fail = [&](const char* what, int got, int need) {
    ok = false;
    if (reasons)
      reasons->push_back(std::string(what) + " " + std::to_string(got) +
                         " < required " + std::to_string(need));
  };
  if (caps.max_vertex_attribs < kRequiredVertexAttribs)
    fail("max_vertex_attribs", caps.max_vertex_attribs,
         kRequiredVertexAttribs);
  if (caps.max_vertex_uniform_vectors < kRequiredVertexUniformVectors)
    fail("max_vertex_uniform_vectors", caps.max_vertex_uniform_vectors,
         kRequiredVertexUniformVectors);
  return ok ? GpuStatus::Ok : GpuStatus::CapsTooLow;
}

// Convenience overload on the renderer's caps struct: checks attribs;
// uniform vectors are not in GpuCaps, so the caller must still query
// GL_MAX_VERTEX_UNIFORM_VECTORS and run the SkinningCaps check above
// before compiling the skinning program.
inline GpuStatus validateSkinningCaps(const GpuCaps& caps,
                                      std::vector<std::string>* reasons) {
  GpuStatus base = validateCaps(caps, GpuRequirements{}, reasons);
  if (caps.max_vertex_attribs < kRequiredVertexAttribs) {
    if (reasons)
      reasons->push_back("max_vertex_attribs " +
                         std::to_string(caps.max_vertex_attribs) +
                         " < required " +
                         std::to_string(kRequiredVertexAttribs) +
                         " (skinning layout)");
    return GpuStatus::CapsTooLow;
  }
  return base;
}

}  // namespace gv::gpu::skin
