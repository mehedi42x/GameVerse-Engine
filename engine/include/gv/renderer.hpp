#pragma once
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace gv {
struct Color { uint8_t r = 255, g = 255, b = 255, a = 255; };
struct DrawBox { Vec3 center, size; Color color; };
struct RenderStats { int drawCalls = 0, triangles = 0, culled = 0, dropped = 0; };
class IRenderer {
 public:
  virtual ~IRenderer() = default;
  virtual void beginFrame() = 0;
  virtual void drawBox(const DrawBox&) = 0;
  virtual RenderStats endFrame() = 0;
};
// Headless/software renderer: painter-sorted projected rectangles, used for
// tests/preview fallback. NOT OpenGL ES.
// Hardened: dimensions/pixels/queue are capped (no w*h overflow or giant
// allocation), non-finite boxes are dropped before sort (NaN would break
// the sort comparator's strict weak ordering = UB), pixel() is checked.
class SoftwareRenderer : public IRenderer {
  int w_, h_;
  std::vector<Color> fb_;
  std::vector<DrawBox> queue_;
  RenderStats stats_;
  static int clampDim(int v) {
    return std::clamp(v, 1, bounds::kMaxRenderDim);
  }

 public:
  SoftwareRenderer(int w = 320, int h = 180)
      : w_(clampDim(w)), h_(clampDim(h)) {
    while (static_cast<std::size_t>(w_) * static_cast<std::size_t>(h_) >
           bounds::kMaxRenderPixels)
      h_ /= 2;
    fb_.assign(static_cast<std::size_t>(w_) * static_cast<std::size_t>(h_),
               Color{});
  }
  void beginFrame() override {
    std::fill(fb_.begin(), fb_.end(), Color{20, 24, 48, 255});
    queue_.clear();
    stats_ = {};
  }
  void drawBox(const DrawBox& b) override {
    if (!b.center.isFinite() || !b.size.isFinite() ||
        queue_.size() >= bounds::kMaxDrawQueue) {
      stats_.dropped++;
      return;
    }
    DrawBox clean = b;
    clean.center = b.center.sanitized(bounds::kMaxCoord);
    clean.size = b.size.sanitized(bounds::kMaxObjectSize);
    queue_.push_back(clean);
  }
  RenderStats endFrame() override {
    std::sort(queue_.begin(), queue_.end(),
              [](const DrawBox& a, const DrawBox& b) {
                return a.center.z > b.center.z;
              });
    for (auto& b : queue_) {
      double depth = std::max(1.0, static_cast<double>(b.center.z) + 10.0);
      auto proj = [](double v, int dim) {
        double r = v / 1.0;  // already scaled by caller
        return static_cast<int>(std::clamp(r, -2.0 * dim, 2.0 * dim));
      };
      int cx = proj(w_ / 2.0 + b.center.x / depth * w_, w_);
      int cy = proj(h_ / 2.0 - b.center.y / depth * h_, h_);
      int sx = std::max(1, proj(std::abs(b.size.x) / depth * w_, w_));
      int sy = std::max(1, proj(std::abs(b.size.y) / depth * h_, h_));
      if (cx + sx < 0 || cx - sx >= w_ || cy + sy < 0 || cy - sy >= h_) {
        stats_.culled++;
        continue;
      }
      for (int y = std::max(0, cy - sy); y < std::min(h_, cy + sy); y++)
        for (int x = std::max(0, cx - sx); x < std::min(w_, cx + sx); x++)
          fb_[static_cast<std::size_t>(y) * w_ + x] = b.color;
      stats_.drawCalls++;
      stats_.triangles += 12;
    }
    queue_.clear();
    return stats_;
  }
  Color pixel(int x, int y) const {
    if (x < 0 || y < 0 || x >= w_ || y >= h_) return Color{0, 0, 0, 0};
    return fb_[static_cast<std::size_t>(y) * w_ + x];
  }
  int width() const { return w_; }
  int height() const { return h_; }
};
}  // namespace gv
