// Desktop host tests for the platform-free native-host headers
// (host_math.hpp, input_state.hpp, audio_ring.hpp, shaders.hpp).
// These run anywhere with a C++20 compiler -- no NDK, no device --
// and pin the conventions the Android/Vulkan code relies on:
// Vulkan clip space (y down, z in [0,1]), column-major matrices,
// Android keycode mapping, axis dead zone, SPSC audio ring behaviour,
// and SPIR-V module structure. They do NOT prove anything about a
// real GPU, driver, or speaker; that needs a device build.
//
// Build: see ../CMakeLists.txt (GV_HOST_TESTS) or directly:
//   g++ -std=c++20 -Wall -Wextra -I.. host_test.cpp -o host_test
#include <cmath>
#include <cstdio>
#include <vector>

#include "audio_ring.hpp"
#include "host_math.hpp"
#include "input_state.hpp"
#include "shaders.hpp"

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}
bool near(float a, float b, float eps = 1e-4f) {
  return std::fabs(a - b) <= eps;
}
}  // namespace

int main() {
  using namespace gv::host;

  // --- math: identity / translate / multiply order -------------------
  auto p = transformPoint(Mat4::identity(), 1, 2, 3);
  check(near(p[0], 1) && near(p[1], 2) && near(p[2], 3) && near(p[3], 1),
        "identity transform");
  // multiply(a, b) applies b first: translate then scale vs reverse.
  Mat4 ts = multiply(translate(10, 0, 0), scale(2, 2, 2));
  p = transformPoint(ts, 1, 0, 0);
  check(near(p[0], 12), "multiply applies right operand first");
  Mat4 st = multiply(scale(2, 2, 2), translate(10, 0, 0));
  p = transformPoint(st, 1, 0, 0);
  check(near(p[0], 22), "multiply order matters");

  // --- math: rotation direction (right-handed, y up in view space) --
  p = transformPoint(rotateZ(1.5707963f), 1, 0, 0);  // +90 deg about Z
  check(near(p[0], 0) && near(p[1], 1), "rotateZ +90: x -> y");
  p = transformPoint(rotateY(1.5707963f), 0, 0, -1);  // camera forward
  check(near(p[0], -1) && near(p[2], 0), "rotateY +90: -z -> -x");

  // --- math: Vulkan perspective --------------------------------------
  Mat4 proj = perspective(1.0471976f, 16.f / 9.f, 0.1f, 100.f);
  auto ndc = [&](float x, float y, float z) {
    auto c = transformPoint(proj, x, y, z);
    return std::array<float, 3>{c[0] / c[3], c[1] / c[3], c[2] / c[3]};
  };
  auto near_pt = ndc(0, 0, -0.1f);
  auto far_pt = ndc(0, 0, -100.f);
  check(near(near_pt[2], 0.f, 1e-3f), "perspective: near maps to z=0");
  check(near(far_pt[2], 1.f, 1e-3f), "perspective: far maps to z=1");
  // Point above camera axis must land at negative NDC y (Vulkan y down
  // means up on screen is -1). This is the classic upside-down bug.
  auto up_pt = ndc(0, 1, -3);
  check(up_pt[1] < 0.f, "perspective: world up -> negative NDC y");
  auto right_pt = ndc(1, 0, -3);
  check(right_pt[0] > 0.f, "perspective: world right -> positive NDC x");
  // Invalid inputs must not produce NaN matrices.
  Mat4 bad = perspective(std::nanf(""), -1, 0, 0);
  bool finite = true;
  for (float v : bad.m) finite = finite && std::isfinite(v);
  check(finite, "perspective: invalid input stays finite");

  // --- math: ortho for the 2D quad ------------------------------------
  Mat4 ortho_m = ortho(-1.78f, 1.78f, -1, 1, 0.1f, 10.f);
  auto top = transformPoint(ortho_m, 0, 1, -1);
  check(near(top[1], -1.f), "ortho: world top -> NDC y=-1 (screen top)");
  auto bottom = transformPoint(ortho_m, 0, -1, -1);
  check(near(bottom[1], 1.f), "ortho: world bottom -> NDC y=+1");

  // --- input: key mapping ---------------------------------------------
  check(buttonForKeyCode(96) == std::uint32_t(PadButton::A), "key A");
  check(buttonForKeyCode(19) == std::uint32_t(PadButton::DpadUp),
        "key dpad up");
  check(buttonForKeyCode(4) == 0, "key BACK unmapped (Kotlin handles)");
  InputState input;
  input.onKey(96, kKeyDown);
  input.onKey(103, kKeyDown);  // R1
  auto snap = input.snapshot();
  check((snap.buttons & std::uint32_t(PadButton::A)) != 0, "A held");
  check((snap.buttons & std::uint32_t(PadButton::R1)) != 0, "R1 held");
  input.onKey(96, kKeyUp);
  snap = input.snapshot();
  check((snap.buttons & std::uint32_t(PadButton::A)) == 0, "A released");
  check(snap.key_events == 3, "key event count");

  // --- input: axis sanitising ------------------------------------------
  check(near(sanitizeAxis(0.05f), 0.f), "axis dead zone");
  check(near(sanitizeAxis(1.f), 1.f), "axis full deflection");
  check(near(sanitizeAxis(-1.f), -1.f), "axis full negative");
  check(near(sanitizeAxis(5.f), 1.f), "axis clamp");
  check(near(sanitizeAxis(std::nanf("")), 0.f), "axis NaN -> 0");
  input.onAxis(int(PadAxis::LeftX), 1.f);
  input.onAxis(99, 1.f);  // out of range: ignored, no crash
  snap = input.snapshot();
  check(near(snap.axes[int(PadAxis::LeftX)], 1.f), "axis stored");

  // --- input: touch drag accumulation + consumption --------------------
  InputState touch;
  touch.onTouch(kTouchDown, 0, 0.5f, 0.5f, 1.f);
  touch.onTouch(kTouchMove, 0, 0.6f, 0.4f, 1.f);
  touch.onTouch(kTouchMove, 0, 0.7f, 0.4f, 1.f);
  snap = touch.snapshot();
  check(snap.touch_count == 1, "touch count 1");
  check(near(snap.drag_dx, 0.2f, 1e-5f), "drag dx accumulated");
  check(near(snap.drag_dy, -0.1f, 1e-5f), "drag dy accumulated");
  snap = touch.snapshot();
  check(near(snap.drag_dx, 0.f) && near(snap.drag_dy, 0.f),
        "drag consumed by snapshot");
  touch.onTouch(kTouchPointerDown, 1, 0.2f, 0.2f, 1.f);
  touch.onTouch(kTouchUp, 0, 0.7f, 0.4f, 0.f);
  snap = touch.snapshot();
  check(snap.touch_count == 1, "multi-touch count after one up");
  touch.onTouch(kTouchCancel, 1, 0, 0, 0);
  snap = touch.snapshot();
  check(snap.touch_count == 0, "cancel clears touches");
  touch.onTouch(kTouchDown, 0, std::nanf(""), 0.5f, 1.f);
  check(touch.snapshot().touch_count == 0, "NaN touch rejected");

  // --- audio ring --------------------------------------------------------
  AudioRing ring(64, 2);
  check(ring.capacityFrames() == 64, "ring capacity");
  std::vector<float> in(64 * 2);
  for (std::size_t i = 0; i < 64; ++i) {
    in[i * 2] = float(i);
    in[i * 2 + 1] = -float(i);
  }
  check(ring.write(in) == 64, "ring accepts capacity");
  check(ring.write(in) == 0, "ring full drops newest");
  check(ring.droppedFrames() == 64, "ring drop counter");
  std::vector<float> out(80 * 2, 9.f);
  check(ring.read(out.data(), 80) == 64, "ring read real frames");
  check(near(out[0], 0) && near(out[2 * 63], 63) &&
            near(out[2 * 63 + 1], -63),
        "ring order preserved");
  check(near(out[2 * 64], 0) && near(out[2 * 79 + 1], 0),
        "ring underrun pads silence");
  // Wrap-around: write/read across the mask boundary repeatedly.
  AudioRing wrap(64, 1);
  bool wrap_ok = true;
  for (int round = 0; round < 50; ++round) {
    std::vector<float> chunk(40, float(round));
    wrap_ok = wrap_ok && wrap.write(chunk) == 40;
    std::vector<float> got(40, -1.f);
    wrap_ok = wrap_ok && wrap.read(got.data(), 40) == 40;
    wrap_ok = wrap_ok && near(got[0], float(round)) &&
              near(got[39], float(round));
  }
  check(wrap_ok, "ring wrap-around");

  // --- SPIR-V structure ---------------------------------------------------
  auto check_module = [&](const std::uint32_t* words, std::size_t count,
                          const char* label) {
    bool ok = count > 5 && words[0] == 0x07230203u &&
              words[1] == 0x00010000u && words[3] > 10;
    std::size_t i = 5;
    bool entry = false;
    while (ok && i < count) {
      std::size_t wc = words[i] >> 16;
      ok = wc >= 1 && i + wc <= count;
      if (ok && (words[i] & 0xFFFFu) == 15) entry = true;  // OpEntryPoint
      i += wc;
    }
    check(ok && i == count && entry, label);
  };
  check_module(kMvpVertexSpirv,
               sizeof(kMvpVertexSpirv) / sizeof(std::uint32_t),
               "vertex SPIR-V structure");
  check_module(kMvpFragmentSpirv,
               sizeof(kMvpFragmentSpirv) / sizeof(std::uint32_t),
               "fragment SPIR-V structure");
  check_module(kSceneVertexSpirv,
               sizeof(kSceneVertexSpirv) / sizeof(std::uint32_t),
               "scene vertex SPIR-V structure");
  check_module(kSkinnedVertexSpirv,
               sizeof(kSkinnedVertexSpirv) / sizeof(std::uint32_t),
               "skinned vertex SPIR-V structure");
  check_module(kSceneFragmentSpirv,
               sizeof(kSceneFragmentSpirv) / sizeof(std::uint32_t),
               "scene fragment SPIR-V structure");
  // Descriptor decorations: texture set0/binding0 in the fragment
  // shader, bones set0/binding1 in the skinned vertex shader.
  // OpDecorate=71, DescriptorSet=34, Binding=33.
  auto has_decorate = [](const std::uint32_t* words, std::size_t count,
                         std::uint32_t decoration, std::uint32_t value) {
    for (std::size_t i = 5; i < count;) {
      std::size_t wc = words[i] >> 16;
      if ((words[i] & 0xFFFFu) == 71 && wc == 4 &&
          words[i + 2] == decoration && words[i + 3] == value)
        return true;
      i += wc;
    }
    return false;
  };
  check(has_decorate(kSceneFragmentSpirv,
                     sizeof(kSceneFragmentSpirv) / sizeof(std::uint32_t),
                     33, 0),
        "scene frag texture binding 0");
  check(has_decorate(kSkinnedVertexSpirv,
                     sizeof(kSkinnedVertexSpirv) / sizeof(std::uint32_t),
                     33, 1),
        "skinned vert bones binding 1");
  check(has_decorate(kSkinnedVertexSpirv,
                     sizeof(kSkinnedVertexSpirv) / sizeof(std::uint32_t),
                     34, 0),
        "skinned vert descriptor set 0");

  if (failures == 0) std::printf("all host tests passed\n");
  return failures == 0 ? 0 : 1;
}
