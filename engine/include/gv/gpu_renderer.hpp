#pragma once
// GPU renderer abstraction + OpenGL ES 3.0 backend scaffold.
//
// Honest scope:
//  * The CPU-side half is real and always compiled: vertex layout, shader
//    sources, context-capability validation, frustum/distance culling and
//    material batching with stats (BatchPlanner). It is unit-tested.
//  * The GL half only exists when the build defines GV_HAS_GLES3 and links
//    a GLES 3.0 library (Android libGLESv3 / desktop ANGLE). Without it,
//    Gles3Renderer is an unavailable stub: every entry point returns
//    GpuStatus::Unavailable and no GL symbol is referenced. It never
//    pretends to have drawn anything; callers fall back to
//    SoftwareRenderer (renderer.hpp) or skip the frame.
//  * This class does NOT own an EGL context or window surface. The
//    platform layer (Kotlin/GLSurfaceView or NDK EGL) must create a
//    GLES 3.0 context, make it current on the render thread, then call
//    init(). All methods must run on that thread with the context current,
//    including shutdown()/destruction.
//  * Textures are not created here: GpuDrawItem::textureId is a GL texture
//    name owned by the asset layer (0 = untextured, vertex colour only).
//
// Bounds discipline (see bounds.hpp): every count/offset arriving from a
// scene package is validated before it sizes an upload or a draw call --
// finite vertices, checked index ranges, hard vertex/index/item ceilings.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include "gv/quality.hpp"  // visible() culling cone
#include "gv/renderer.hpp" // Color / RenderStats vocabulary

#ifdef GV_HAS_GLES3
#include <GLES3/gl3.h>
#endif

namespace gv::gpu {

// Per-frame ceilings. Generous vs shipped content (large shipped scenes ~1,400
// platforms, FarmVerse 60 plots/land) so real games never hit them.
inline constexpr std::size_t kMaxVerticesPerFrame = 1u << 20;   // 1M
inline constexpr std::size_t kMaxIndicesPerFrame = 3u << 20;    // 3M
inline constexpr std::size_t kMaxShaderBytes = 64u << 10;
inline constexpr int kMinViewportDim = 1;

enum class GpuStatus {
  Ok = 0,
  Unavailable,      // backend not compiled in / no context: nothing drawn
  NotInitialized,   // renderFrame before init() or after shutdown()
  InvalidArgument,  // non-finite / out-of-range input, rejected pre-GL
  QuotaExceeded,    // frame ceilings above
  CapsTooLow,       // context does not meet GpuRequirements
  ShaderFailed,     // compile/link error (see lastError())
  GlError,          // glGetError() reported a failure
};

inline const char* toString(GpuStatus s) {
  switch (s) {
    case GpuStatus::Ok: return "ok";
    case GpuStatus::Unavailable: return "unavailable";
    case GpuStatus::NotInitialized: return "not-initialized";
    case GpuStatus::InvalidArgument: return "invalid-argument";
    case GpuStatus::QuotaExceeded: return "quota-exceeded";
    case GpuStatus::CapsTooLow: return "caps-too-low";
    case GpuStatus::ShaderFailed: return "shader-failed";
    case GpuStatus::GlError: return "gl-error";
  }
  return "unknown";
}

// ---- Vertex layout -----------------------------------------------------
// Interleaved, tightly packed, one layout for all game geometry. Attribute
// locations are fixed in the shader (layout(location = N)) so no
// glGetAttribLocation lookup is needed and the layout is testable CPU-side.
struct GpuVertex {
  float position[3] = {0.f, 0.f, 0.f};
  float normal[3] = {0.f, 0.f, 1.f};
  float uv[2] = {0.f, 0.f};
  std::uint8_t color[4] = {255, 255, 255, 255};  // RGBA, normalized in shader
  bool isFinite() const {
    for (float v : position) if (!std::isfinite(v)) return false;
    for (float v : normal) if (!std::isfinite(v)) return false;
    for (float v : uv) if (!std::isfinite(v)) return false;
    return true;
  }
};
static_assert(sizeof(GpuVertex) == 36, "vertex layout must stay packed");
static_assert(offsetof(GpuVertex, position) == 0, "layout drift");
static_assert(offsetof(GpuVertex, normal) == 12, "layout drift");
static_assert(offsetof(GpuVertex, uv) == 24, "layout drift");
static_assert(offsetof(GpuVertex, color) == 32, "layout drift");

enum class AttribType { Float, UByte };
struct AttribDesc {
  std::uint32_t location;
  const char* name;        // must match the shader declaration
  int components;
  AttribType type;
  std::size_t offset;
  bool normalized;
};
inline constexpr std::array<AttribDesc, 4> kVertexLayout{{
    {0, "a_position", 3, AttribType::Float, offsetof(GpuVertex, position), false},
    {1, "a_normal", 3, AttribType::Float, offsetof(GpuVertex, normal), false},
    {2, "a_uv", 2, AttribType::Float, offsetof(GpuVertex, uv), false},
    {3, "a_color", 4, AttribType::UByte, offsetof(GpuVertex, color), true},
}};

// ---- Shader sources (GLSL ES 3.00) --------------------------------------
// Single lit/unlit-by-vertex-colour program: enough for boxes/characters/
// dense instanced grids. Lighting is a fixed directional term; no per-game shaders
// (developer code never supplies GLSL -- that would be an unreviewed GPU
// program from untrusted input).
inline constexpr const char* kVertexShader = R"GLSL(#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
uniform mat4 u_mvp;
uniform mat3 u_normal_matrix;
out vec2 v_uv;
out vec4 v_color;
out float v_light;
void main() {
  v_uv = a_uv;
  v_color = a_color;
  vec3 n = normalize(u_normal_matrix * a_normal);
  vec3 sun = normalize(vec3(0.4, 0.8, 0.45));
  v_light = 0.55 + 0.45 * max(dot(n, sun), 0.0);
  gl_Position = u_mvp * vec4(a_position, 1.0);
}
)GLSL";

inline constexpr const char* kFragmentShader = R"GLSL(#version 300 es
precision mediump float;
in vec2 v_uv;
in vec4 v_color;
in float v_light;
uniform sampler2D u_texture;
uniform float u_use_texture;
out vec4 frag_color;
void main() {
  vec4 tex = texture(u_texture, v_uv);
  vec4 base = mix(vec4(1.0), tex, u_use_texture);
  frag_color = vec4(base.rgb * v_color.rgb * v_light, base.a * v_color.a);
}
)GLSL";

// Cheap pre-compile sanity gate for any shader source (ours or future
// built-ins): bounded size, ES 3.00 version line first, no NUL bytes.
inline bool validateShaderSource(const char* src, std::size_t max_bytes) {
  if (!src) return false;
  std::size_t len = std::strlen(src);
  if (len == 0 || len > max_bytes || len > kMaxShaderBytes) return false;
  static constexpr char kVersion[] = "#version 300 es";
  if (std::strncmp(src, kVersion, sizeof(kVersion) - 1) != 0) return false;
  return std::memchr(src, '\0', len) == nullptr;  // strlen already ensures
}

// ---- Context capabilities ----------------------------------------------
struct GpuCaps {
  int major_version = 0;
  int minor_version = 0;
  int max_texture_size = 0;
  int max_renderbuffer_size = 0;
  int max_vertex_attribs = 0;
  int max_texture_units = 0;  // combined texture image units
  int max_draw_buffers = 0;
};
struct GpuRequirements {
  int major_version = 3;        // GLES 3.0 exactly the target floor
  int minor_version = 0;
  int max_texture_size = 2048;  // ES 3.0 spec minimum
  int max_vertex_attribs = 4;   // our layout; spec minimum is 16
  int max_texture_units = 1;
};
// Returns Ok, or CapsTooLow with one human-readable reason per shortfall.
// Negative/garbage caps (broken driver query) are shortfalls, not passes.
inline GpuStatus validateCaps(const GpuCaps& caps,
                              const GpuRequirements& req,
                              std::vector<std::string>* reasons) {
  auto fail = [&](const char* what, int got, int need) {
    if (reasons)
      reasons->push_back(std::string(what) + " " + std::to_string(got) +
                         " < required " + std::to_string(need));
  };
  bool ok = true;
  if (caps.major_version < req.major_version ||
      (caps.major_version == req.major_version &&
       caps.minor_version < req.minor_version)) {
    fail("GLES version", caps.major_version, req.major_version);
    ok = false;
  }
  if (caps.max_texture_size < req.max_texture_size) {
    fail("max_texture_size", caps.max_texture_size, req.max_texture_size);
    ok = false;
  }
  if (caps.max_vertex_attribs < req.max_vertex_attribs) {
    fail("max_vertex_attribs", caps.max_vertex_attribs,
         req.max_vertex_attribs);
    ok = false;
  }
  if (caps.max_texture_units < req.max_texture_units) {
    fail("max_texture_units", caps.max_texture_units, req.max_texture_units);
    ok = false;
  }
  return ok ? GpuStatus::Ok : GpuStatus::CapsTooLow;
}

// ---- Draw items, culling, batching (CPU side, always real) --------------
struct GpuDrawItem {
  std::uint32_t material_id = 0;  // batch key (with texture_id)
  std::uint32_t texture_id = 0;   // GL texture name, 0 = untextured
  Vec3 center{};                  // world space, for culling
  float radius = 0.f;             // bounding-sphere radius, world units
  std::uint32_t index_offset = 0; // into the frame index buffer
  std::uint32_t index_count = 0;  // multiple of 3
};

struct GpuFrameStats {
  std::size_t submitted = 0;  // items handed to the planner
  std::size_t culled = 0;     // valid but off-screen / too far
  std::size_t dropped = 0;    // invalid or over quota, never drawn
  std::size_t batches = 0;    // material groups after batching
  std::size_t draw_calls = 0; // glDrawElements calls == items kept (see below)
  std::size_t triangles = 0;
  std::size_t vertices_uploaded = 0;
  std::size_t indices_uploaded = 0;
};

// One batch = consecutive items sharing (material, texture) after sorting.
struct GpuBatch {
  std::uint32_t material_id = 0;
  std::uint32_t texture_id = 0;
  std::size_t first_item = 0;  // into BatchPlanner::items()
  std::size_t item_count = 0;
  std::size_t index_count = 0;
};

// Validates, culls and groups draw items. Deterministic output order
// (material, texture, index_offset) so frames and tests are reproducible.
// Reuse across frames: clear() keeps capacity.
class BatchPlanner {
 public:
  void clear() {
    items_.clear();
    batches_.clear();
    stats_ = {};
  }
  // total_indices bounds every item's [offset, offset+count) slice.
  // Returns false (item dropped, counted) on any invalid input.
  bool add(const GpuDrawItem& item, std::size_t total_indices) {
    stats_.submitted++;
    auto drop = [&] { stats_.dropped++; return false; };
    if (items_.size() >= bounds::kMaxBatchItems) return drop();
    if (!item.center.isFinite() || !std::isfinite(item.radius) ||
        item.radius < 0.f || item.radius > bounds::kMaxObjectSize)
      return drop();
    if (item.index_count == 0 || item.index_count % 3 != 0) return drop();
    if (!bounds::checkedSlice(total_indices, item.index_offset,
                              item.index_count))
      return drop();
    GpuDrawItem clean = item;
    clean.center = item.center.sanitized(bounds::kMaxCoord);
    items_.push_back(clean);
    return true;
  }
  // Cull against camera, sort into batches, finalise stats. Culled items
  // are removed; stats_.triangles counts only what will be drawn.
  const std::vector<GpuBatch>& build(const Vec3& camera_pos,
                                     const Vec3& camera_forward,
                                     float max_view_dist) {
    batches_.clear();
    std::vector<GpuDrawItem> kept;
    kept.reserve(items_.size());
    for (const auto& item : items_) {
      if (visible(camera_pos, camera_forward, item.center, item.radius,
                  max_view_dist))
        kept.push_back(item);
      else
        stats_.culled++;
    }
    std::sort(kept.begin(), kept.end(),
              [](const GpuDrawItem& a, const GpuDrawItem& b) {
                if (a.material_id != b.material_id)
                  return a.material_id < b.material_id;
                if (a.texture_id != b.texture_id)
                  return a.texture_id < b.texture_id;
                return a.index_offset < b.index_offset;
              });
    items_ = std::move(kept);
    stats_.triangles = 0;
    for (std::size_t i = 0; i < items_.size();) {
      std::size_t j = i;
      std::size_t indices = 0;
      while (j < items_.size() &&
             items_[j].material_id == items_[i].material_id &&
             items_[j].texture_id == items_[i].texture_id) {
        indices += items_[j].index_count;
        ++j;
      }
      if (batches_.size() >= bounds::kMaxBatchGroups) {
        // Over group quota: remaining items are dropped, not drawn.
        stats_.dropped += items_.size() - i;
        items_.resize(i);
        break;
      }
      batches_.push_back(GpuBatch{items_[i].material_id,
                                  items_[i].texture_id, i, j - i, indices});
      stats_.triangles += indices / 3;
      i = j;
    }
    stats_.batches = batches_.size();
    // Items in a batch may reference disjoint index ranges, so the backend
    // issues one glDrawElements per kept item (batching still saves state
    // changes: program/texture binds). Count honestly, do not claim
    // batches == draw calls until index ranges are merged at upload.
    stats_.draw_calls = items_.size();
    return batches_;
  }
  const std::vector<GpuDrawItem>& items() const { return items_; }
  const GpuFrameStats& stats() const { return stats_; }

 private:
  std::vector<GpuDrawItem> items_;
  std::vector<GpuBatch> batches_;
  GpuFrameStats stats_;
};

// Validate a whole frame's geometry before any upload: counts within
// ceilings, every vertex finite, every index inside the vertex range.
// O(n) by design -- a hostile scene must not reach the driver unchecked.
inline GpuStatus validateGeometry(const GpuVertex* vertices,
                                  std::size_t vertex_count,
                                  const std::uint32_t* indices,
                                  std::size_t index_count) {
  if (vertex_count > kMaxVerticesPerFrame ||
      index_count > kMaxIndicesPerFrame)
    return GpuStatus::QuotaExceeded;
  if ((vertex_count && !vertices) || (index_count && !indices))
    return GpuStatus::InvalidArgument;
  if (index_count % 3 != 0) return GpuStatus::InvalidArgument;
  for (std::size_t i = 0; i < vertex_count; ++i)
    if (!vertices[i].isFinite()) return GpuStatus::InvalidArgument;
  for (std::size_t i = 0; i < index_count; ++i)
    if (indices[i] >= vertex_count) return GpuStatus::InvalidArgument;
  return GpuStatus::Ok;
}

inline bool finiteMatrix(const float* m, std::size_t n) {
  if (!m) return false;
  for (std::size_t i = 0; i < n; ++i)
    if (!std::isfinite(m[i])) return false;
  return true;
}

// ---- Renderer interface --------------------------------------------------
struct FrameInput {
  const GpuVertex* vertices = nullptr;
  std::size_t vertex_count = 0;
  const std::uint32_t* indices = nullptr;
  std::size_t index_count = 0;
  const GpuDrawItem* items = nullptr;
  std::size_t item_count = 0;
  Vec3 camera_pos{};
  Vec3 camera_forward{0.f, 0.f, -1.f};
  float max_view_dist = 300.f;
  float mvp[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};  // column-major
  float normal_matrix[9] = {1,0,0, 0,1,0, 0,0,1};        // column-major
  Color clear_color{20, 24, 48, 255};
};

class IGpuRenderer {
 public:
  virtual ~IGpuRenderer() = default;
  virtual bool available() const = 0;  // backend compiled in
  virtual const char* backendName() const = 0;
  // width/height are the surface size; clamped to render bounds.
  virtual GpuStatus init(int width, int height) = 0;
  virtual GpuStatus resize(int width, int height) = 0;
  // On any non-Ok status nothing was presented; stats still report
  // culling/batching decisions when they were computed.
  virtual GpuStatus renderFrame(const FrameInput& frame,
                                GpuFrameStats& out_stats) = 0;
  virtual void shutdown() = 0;  // idempotent
  virtual const std::string& lastError() const = 0;
};

// ---- OpenGL ES 3.0 backend (or honest stub) ------------------------------
class Gles3Renderer : public IGpuRenderer {
 public:
  Gles3Renderer() = default;
  ~Gles3Renderer() override { shutdownImpl(); }
  Gles3Renderer(const Gles3Renderer&) = delete;
  Gles3Renderer& operator=(const Gles3Renderer&) = delete;

#ifdef GV_HAS_GLES3
  bool available() const override { return true; }
  const char* backendName() const override { return "opengl-es-3.0"; }

  // Query the current context. Caller must have made a GLES context
  // current; with none current every query returns 0 and validateCaps
  // fails closed (CapsTooLow) rather than guessing.
  static GpuCaps queryCaps() {
    GpuCaps caps;
    glGetIntegerv(GL_MAJOR_VERSION, &caps.major_version);
    glGetIntegerv(GL_MINOR_VERSION, &caps.minor_version);
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &caps.max_texture_size);
    glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &caps.max_renderbuffer_size);
    glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &caps.max_vertex_attribs);
    glGetIntegerv(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS,
                  &caps.max_texture_units);
    glGetIntegerv(GL_MAX_DRAW_BUFFERS, &caps.max_draw_buffers);
    (void)glGetError();  // drain: a failed query leaves caps at 0
    return caps;
  }

  GpuStatus init(int width, int height) override {
    if (initialized_) shutdown();
    caps_ = queryCaps();
    std::vector<std::string> reasons;
    if (validateCaps(caps_, GpuRequirements{}, &reasons) != GpuStatus::Ok) {
      last_error_ = reasons.empty() ? "caps too low" : reasons.front();
      return GpuStatus::CapsTooLow;
    }
    if (!validateShaderSource(kVertexShader, kMaxShaderBytes) ||
        !validateShaderSource(kFragmentShader, kMaxShaderBytes)) {
      last_error_ = "built-in shader failed source validation";
      return GpuStatus::ShaderFailed;
    }
    program_ = buildProgram();
    if (!program_) return GpuStatus::ShaderFailed;
    u_mvp_ = glGetUniformLocation(program_, "u_mvp");
    u_normal_ = glGetUniformLocation(program_, "u_normal_matrix");
    u_texture_ = glGetUniformLocation(program_, "u_texture");
    u_use_texture_ = glGetUniformLocation(program_, "u_use_texture");
    if (u_mvp_ < 0 || u_normal_ < 0 || u_texture_ < 0 || u_use_texture_ < 0) {
      last_error_ = "shader uniform missing (link optimised it out?)";
      shutdown();
      return GpuStatus::ShaderFailed;
    }
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glGenBuffers(1, &ebo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    for (const auto& attr : kVertexLayout) {
      glEnableVertexAttribArray(attr.location);
      glVertexAttribPointer(
          attr.location, attr.components,
          attr.type == AttribType::Float ? GL_FLOAT : GL_UNSIGNED_BYTE,
          attr.normalized ? GL_TRUE : GL_FALSE,
          static_cast<GLsizei>(sizeof(GpuVertex)),
          reinterpret_cast<const void*>(attr.offset));
    }
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    if (glGetError() != GL_NO_ERROR) {
      last_error_ = "GL error during init";
      shutdown();
      return GpuStatus::GlError;
    }
    initialized_ = true;
    return resize(width, height);
  }

  GpuStatus resize(int width, int height) override {
    if (!initialized_) return GpuStatus::NotInitialized;
    width_ = std::clamp(width, kMinViewportDim, bounds::kMaxRenderDim);
    height_ = std::clamp(height, kMinViewportDim, bounds::kMaxRenderDim);
    glViewport(0, 0, width_, height_);
    return glGetError() == GL_NO_ERROR ? GpuStatus::Ok : GpuStatus::GlError;
  }

  GpuStatus renderFrame(const FrameInput& frame,
                        GpuFrameStats& out_stats) override {
    out_stats = {};
    if (!initialized_) return GpuStatus::NotInitialized;
    if (frame.item_count > bounds::kMaxBatchItems)
      return GpuStatus::QuotaExceeded;
    if (frame.item_count && !frame.items) return GpuStatus::InvalidArgument;
    if (!frame.camera_pos.isFinite() || !frame.camera_forward.isFinite() ||
        !finiteMatrix(frame.mvp, 16) || !finiteMatrix(frame.normal_matrix, 9))
      return GpuStatus::InvalidArgument;
    if (GpuStatus s = validateGeometry(frame.vertices, frame.vertex_count,
                                       frame.indices, frame.index_count);
        s != GpuStatus::Ok)
      return s;

    planner_.clear();
    for (std::size_t i = 0; i < frame.item_count; ++i)
      planner_.add(frame.items[i], frame.index_count);
    const std::vector<GpuBatch>& batches = planner_.build(
        frame.camera_pos, frame.camera_forward, frame.max_view_dist);
    out_stats = planner_.stats();

    glClearColor(frame.clear_color.r / 255.f, frame.clear_color.g / 255.f,
                 frame.clear_color.b / 255.f, frame.clear_color.a / 255.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (batches.empty()) return GpuStatus::Ok;  // cleared frame, no draws

    std::size_t vbytes = 0, ibytes = 0;
    if (!bounds::checkedMul(frame.vertex_count, sizeof(GpuVertex), vbytes) ||
        !bounds::checkedMul(frame.index_count, sizeof(std::uint32_t), ibytes))
      return GpuStatus::QuotaExceeded;
    glUseProgram(program_);
    glUniformMatrix4fv(u_mvp_, 1, GL_FALSE, frame.mvp);
    glUniformMatrix3fv(u_normal_, 1, GL_FALSE, frame.normal_matrix);
    glUniform1i(u_texture_, 0);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vbytes),
                 frame.vertices, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(ibytes),
                 frame.indices, GL_DYNAMIC_DRAW);
    out_stats.vertices_uploaded = frame.vertex_count;
    out_stats.indices_uploaded = frame.index_count;

    const std::vector<GpuDrawItem>& items = planner_.items();
    for (const GpuBatch& batch : batches) {
      if (batch.texture_id) {
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, batch.texture_id);
        glUniform1f(u_use_texture_, 1.f);
      } else {
        glUniform1f(u_use_texture_, 0.f);
      }
      // One draw per item: items in a batch may reference disjoint index
      // ranges. Merging ranges at upload is a later optimisation.
      for (std::size_t k = 0; k < batch.item_count; ++k) {
        const GpuDrawItem& item = items[batch.first_item + k];
        const void* offset = reinterpret_cast<const void*>(
            static_cast<std::uintptr_t>(item.index_offset) *
            sizeof(std::uint32_t));
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(item.index_count),
                       GL_UNSIGNED_INT, offset);
      }
    }
    if (glGetError() != GL_NO_ERROR) {
      last_error_ = "GL error during frame";
      return GpuStatus::GlError;
    }
    return GpuStatus::Ok;
  }

  void shutdown() override { shutdownImpl(); }
  void shutdownImpl() {
    if (ebo_) glDeleteBuffers(1, &ebo_);
    if (vbo_) glDeleteBuffers(1, &vbo_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
    if (program_) glDeleteProgram(program_);
    ebo_ = vbo_ = vao_ = program_ = 0;
    initialized_ = false;
  }
  const std::string& lastError() const override { return last_error_; }
  const GpuCaps& caps() const { return caps_; }
  bool initialized() const { return initialized_; }

 private:
  GLuint compileShader(GLenum type, const char* src) {
    GLuint shader = glCreateShader(type);
    if (!shader) { last_error_ = "glCreateShader failed"; return 0; }
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) {
      char log[512] = {};
      GLsizei written = 0;
      glGetShaderInfoLog(shader, sizeof(log), &written, log);
      last_error_.assign(log, written > 0 ? written : 0);
      glDeleteShader(shader);
      return 0;
    }
    return shader;
  }
  GLuint buildProgram() {
    GLuint vs = compileShader(GL_VERTEX_SHADER, kVertexShader);
    if (!vs) return 0;
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, kFragmentShader);
    if (!fs) { glDeleteShader(vs); return 0; }
    GLuint program = glCreateProgram();
    if (!program) {
      glDeleteShader(vs); glDeleteShader(fs);
      last_error_ = "glCreateProgram failed";
      return 0;
    }
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (ok != GL_TRUE) {
      char log[512] = {};
      GLsizei written = 0;
      glGetProgramInfoLog(program, sizeof(log), &written, log);
      last_error_.assign(log, written > 0 ? written : 0);
      glDeleteProgram(program);
      return 0;
    }
    return program;
  }

  GpuCaps caps_{};
  GLuint program_ = 0, vao_ = 0, vbo_ = 0, ebo_ = 0;
  GLint u_mvp_ = -1, u_normal_ = -1, u_texture_ = -1, u_use_texture_ = -1;
  int width_ = 0, height_ = 0;
  bool initialized_ = false;
  BatchPlanner planner_;
  std::string last_error_;

#else  // !GV_HAS_GLES3 -- unavailable stub, references no GL symbols.
  bool available() const override { return false; }
  const char* backendName() const override { return "opengl-es-3.0 (not compiled in)"; }
  GpuStatus init(int, int) override {
    last_error_ = "GV_HAS_GLES3 not defined: GLES 3.0 backend not compiled in";
    return GpuStatus::Unavailable;
  }
  GpuStatus resize(int, int) override { return GpuStatus::Unavailable; }
  GpuStatus renderFrame(const FrameInput&, GpuFrameStats& out_stats) override {
    out_stats = {};
    return GpuStatus::Unavailable;  // nothing drawn; caller falls back
  }
  void shutdown() override { shutdownImpl(); }
  void shutdownImpl() {}
  const std::string& lastError() const override { return last_error_; }
  bool initialized() const { return false; }

 private:
  std::string last_error_ =
      "GV_HAS_GLES3 not defined: GLES 3.0 backend not compiled in";
#endif
};

}  // namespace gv::gpu
