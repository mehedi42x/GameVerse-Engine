#pragma once
// Minimal column-major 4x4 math for the native host MVP scene.
//
// Conventions (must match shaders/mvp.vert + Vulkan clip space):
//  * column-major storage: m[col * 4 + row], uploaded as-is in push
//    constants, where GLSL mat4 is also column-major;
//  * right-handed view space, camera looking down -Z;
//  * Vulkan NDC: x/y in [-1, 1] with y pointing DOWN, z in [0, 1].
//    perspective() therefore negates the usual OpenGL y scale and maps
//    depth to [0, 1] instead of [-1, 1]. Getting either wrong renders
//    the scene upside down / depth-clipped, which is exactly what the
//    host tests in tests/host_test.cpp pin down.
//
// Header-only and platform-free so it compiles and is tested on the
// desktop (see CMakeLists.txt GV_HOST_TESTS), not only under the NDK.
#include <array>
#include <cmath>

namespace gv::host {

struct Mat4 {
  std::array<float, 16> m{};  // column-major

  static Mat4 identity() {
    Mat4 r{};
    r.m = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    return r;
  }
  float& at(int row, int col) { return m[std::size_t(col * 4 + row)]; }
  float at(int row, int col) const { return m[std::size_t(col * 4 + row)]; }
};

// Returns a * b (apply b first, then a), column-major.
inline Mat4 multiply(const Mat4& a, const Mat4& b) {
  Mat4 r{};
  for (int col = 0; col < 4; ++col)
    for (int row = 0; row < 4; ++row) {
      float sum = 0.f;
      for (int k = 0; k < 4; ++k) sum += a.at(row, k) * b.at(k, col);
      r.at(row, col) = sum;
    }
  return r;
}

inline Mat4 translate(float x, float y, float z) {
  Mat4 r = Mat4::identity();
  r.at(0, 3) = x;
  r.at(1, 3) = y;
  r.at(2, 3) = z;
  return r;
}

inline Mat4 scale(float x, float y, float z) {
  Mat4 r{};
  r.m = {x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1};
  return r;
}

inline Mat4 rotateX(float radians) {
  const float c = std::cos(radians), s = std::sin(radians);
  Mat4 r = Mat4::identity();
  r.at(1, 1) = c;  r.at(1, 2) = -s;
  r.at(2, 1) = s;  r.at(2, 2) = c;
  return r;
}

inline Mat4 rotateY(float radians) {
  const float c = std::cos(radians), s = std::sin(radians);
  Mat4 r = Mat4::identity();
  r.at(0, 0) = c;  r.at(0, 2) = s;
  r.at(2, 0) = -s; r.at(2, 2) = c;
  return r;
}

inline Mat4 rotateZ(float radians) {
  const float c = std::cos(radians), s = std::sin(radians);
  Mat4 r = Mat4::identity();
  r.at(0, 0) = c;  r.at(0, 1) = -s;
  r.at(1, 0) = s;  r.at(1, 1) = c;
  return r;
}

// Vulkan perspective: fovY in radians, aspect = width/height,
// near/far positive distances. Invalid inputs fall back to a sane
// projection instead of producing NaNs that would blank the frame.
inline Mat4 perspective(float fov_y_rad, float aspect, float near_z,
                        float far_z) {
  if (!std::isfinite(fov_y_rad) || fov_y_rad <= 0.01f || fov_y_rad >= 3.13f)
    fov_y_rad = 1.0471976f;  // 60 degrees
  if (!std::isfinite(aspect) || aspect <= 0.f) aspect = 16.f / 9.f;
  if (!std::isfinite(near_z) || near_z <= 0.f) near_z = 0.1f;
  if (!std::isfinite(far_z) || far_z <= near_z) far_z = near_z + 100.f;
  const float f = 1.f / std::tan(fov_y_rad * 0.5f);
  Mat4 r{};
  r.at(0, 0) = f / aspect;
  r.at(1, 1) = -f;  // Vulkan NDC y is down; flip vs OpenGL.
  r.at(2, 2) = far_z / (near_z - far_z);
  r.at(2, 3) = (far_z * near_z) / (near_z - far_z);
  r.at(3, 2) = -1.f;
  return r;
}

// Orthographic projection for the 2D quad: x right, y up in world
// units, Vulkan depth [0, 1]. The y flip is folded in the same way as
// perspective() so "up" in world space is up on screen.
inline Mat4 ortho(float left, float right, float bottom, float top,
                  float near_z, float far_z) {
  Mat4 r = Mat4::identity();
  if (right == left || top == bottom || far_z == near_z) return r;
  r.at(0, 0) = 2.f / (right - left);
  r.at(0, 3) = -(right + left) / (right - left);
  r.at(1, 1) = -2.f / (top - bottom);  // Vulkan y-down flip.
  r.at(1, 3) = (top + bottom) / (top - bottom);
  r.at(2, 2) = 1.f / (near_z - far_z);
  r.at(2, 3) = near_z / (near_z - far_z);
  return r;
}

// Transforms a point (w = 1) and returns clip-space xyzw. Used by the
// host tests; the renderer itself only uploads matrices.
inline std::array<float, 4> transformPoint(const Mat4& m, float x, float y,
                                           float z) {
  std::array<float, 4> out{};
  const float in[4] = {x, y, z, 1.f};
  for (int row = 0; row < 4; ++row) {
    float sum = 0.f;
    for (int col = 0; col < 4; ++col) sum += m.at(row, col) * in[col];
    out[std::size_t(row)] = sum;
  }
  return out;
}

}  // namespace gv::host
