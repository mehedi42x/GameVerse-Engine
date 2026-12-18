#pragma once
// Protected Boy/Girl character asset (.gvchar v1) reader + pose
// sampling, mirroring the shipped WebGL rig path
// (apps/android/www/index.html loadRig/pose sampling and
// scripts/check-*-lowpoly.mjs). Platform assets only: packages may
// never carry .gvchar (session::isProtectedPackagePath).
//
// Container: "GVCH1\0\0\0" + u32 headerLen + header JSON + sections.
// Sections: pos f32x3, nrm i8x3, uv u16x2, joints u8x4, weights u8x4,
// idx u16, ibm f32x16/joint, clip_<name> i16 (per frame per joint:
// tx,ty,tz in mm, qx,qy,qz,qw in 1/32767). Clips: idle/walk/run/
// prone/crawl at header fps. Sit is a NEW procedural pose built
// here (owner order 2026-12-18: old sit clip discarded, it floated
// at chair height with no chair). Jump is a NEW procedural
// animation (same order: old jump blend discarded): takeoff crouch
// + arm swing, rise stretch, apex tuck, fall prepare, land absorb,
// driven by session JumpAnim (vy/airTime/landTime). Animation time is the speed-matched anim clock from the
// session (Capacitor gvAnimRate + per-clip scales below), so gait
// stride matches ground speed exactly.
//
// This layer proves the native character input path headlessly
// (parse, sample, blend, CPU-skin bounds). Mesh extraction +
// CPU/GPU skinning live in gv/scene_render.hpp; the Vulkan renderer
// uploads and draws it (device verification still required).
#include "gv/bounds.hpp"
#include "gv/math.hpp"
#include "gv/session.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gv::session {

struct GvCharClip {
  int frames = 0;
  float duration = 0;
};

class GvChar {
 public:
  bool ok = false;
  std::string error;
  int verts = 0, tris = 0, joints = 0, fps = 15;
  std::vector<int> parent;
  std::vector<std::string> names;
  std::map<std::string, GvCharClip> clips;

  static GvChar parse(std::span<const std::uint8_t> bytes) {
    GvChar out;
    auto fail = [&](const char* why) { out.error = why; return out; };
    if (bytes.size() < 12 || bytes.size() > 16u * 1024u * 1024u)
      return fail("gvchar size out of bounds");
    if (std::memcmp(bytes.data(), "GVCH1\0\0\0", 8) != 0)
      return fail("bad gvchar magic");
    std::uint32_t headerLen = readU32(bytes, 8);
    if (headerLen == 0 || headerLen > 1024u * 1024u ||
        12ull + headerLen > bytes.size())
      return fail("gvchar header out of bounds");
    std::string_view head(
        reinterpret_cast<const char*>(bytes.data() + 12), headerLen);
    double v;
    if (!detail::jsonNum(head, "verts", v)) return fail("gvchar: no verts");
    out.verts = static_cast<int>(v);
    if (!detail::jsonNum(head, "tris", v)) return fail("gvchar: no tris");
    out.tris = static_cast<int>(v);
    if (!detail::jsonNum(head, "joints", v)) return fail("gvchar: no joints");
    out.joints = static_cast<int>(v);
    if (detail::jsonNum(head, "fps", v) && v > 0)
      out.fps = std::clamp(static_cast<int>(v), 1, 240);
    if (out.verts <= 0 || out.verts > 200000 || out.tris <= 0 ||
        out.tris > 400000 || out.joints <= 0 || out.joints > 128)
      return fail("gvchar counts out of bounds");

    // parent: [ints] (first occurrence; header key order is stable).
    std::string_view parentArr = detail::jsonBlock(head, "parent", '[', ']');
    if (parentArr.empty()) return fail("gvchar: no parent table");
    {
      std::string tmp(parentArr);
      const char* p = tmp.c_str();
      while (*p && static_cast<int>(out.parent.size()) < out.joints) {
        while (*p && !(*p == '-' || (*p >= '0' && *p <= '9'))) p++;
        if (!*p) break;
        char* e = nullptr;
        long n = std::strtol(p, &e, 10);
        if (e == p) break;
        out.parent.push_back(static_cast<int>(n));
        p = e;
      }
    }
    if (static_cast<int>(out.parent.size()) != out.joints)
      return fail("gvchar parent count != joints");
    for (int i = 0; i < out.joints; i++)
      if (out.parent[i] < -1 || out.parent[i] >= i)
        return fail("gvchar parent table not topological");

    // names: ["Hips","Spine",...] (procedural sit finds joints by name)
    {
      std::string_view namesArr = detail::jsonBlock(head, "names", '[', ']');
      for (size_t i = 0; i < namesArr.size();) {
        size_t q1 = namesArr.find('"', i);
        if (q1 == std::string_view::npos) break;
        size_t q2 = namesArr.find('"', q1 + 1);
        if (q2 == std::string_view::npos) break;
        out.names.emplace_back(namesArr.substr(q1 + 1, q2 - q1 - 1));
        i = q2 + 1;
      }
    }

    // sections: {"name":[offset,length],...}
    std::string_view sections =
        detail::jsonBlock(head, "sections", '{', '}');
    if (sections.empty()) return fail("gvchar: no sections");
    for (size_t i = 0; i < sections.size();) {
      size_t q1 = sections.find('"', i);
      if (q1 == std::string_view::npos) break;
      size_t q2 = sections.find('"', q1 + 1);
      if (q2 == std::string_view::npos) break;
      std::string name(sections.substr(q1 + 1, q2 - q1 - 1));
      size_t bracket = sections.find('[', q2);
      size_t close = sections.find(']', q2);
      if (bracket == std::string_view::npos ||
          close == std::string_view::npos || close < bracket)
        return fail("gvchar section entry malformed");
      std::string nums(sections.substr(bracket + 1, close - bracket - 1));
      char* e = nullptr;
      long long off = std::strtoll(nums.c_str(), &e, 10);
      long long len = (e && *e == ',') ? std::strtoll(e + 1, nullptr, 10) : -1;
      if (off < 0 || len < 0 ||
          static_cast<unsigned long long>(off) +
                  static_cast<unsigned long long>(len) >
              bytes.size())
        return fail("gvchar section out of bounds");
      out.sections_[name] = {static_cast<std::size_t>(off),
                             static_cast<std::size_t>(len)};
      i = close + 1;
    }
    auto need = [&](const char* name, std::size_t minBytes) {
      auto it = out.sections_.find(name);
      return it != out.sections_.end() && it->second.second >= minBytes;
    };
    if (!need("pos", out.verts * 12) || !need("nrm", out.verts * 3) ||
        !need("uv", out.verts * 4) || !need("joints", out.verts * 4) ||
        !need("weights", out.verts * 4) || !need("idx", out.tris * 6) ||
        !need("ibm", out.joints * 64))
      return fail("gvchar required section missing/short");

    // clips: {"idle":{"frames":N,"duration":D},...}
    std::string_view clipsBlock = detail::jsonBlock(head, "clips", '{', '}');
    if (clipsBlock.empty()) return fail("gvchar: no clips");
    for (size_t i = 0; i < clipsBlock.size();) {
      size_t q1 = clipsBlock.find('"', i);
      if (q1 == std::string_view::npos) break;
      size_t q2 = clipsBlock.find('"', q1 + 1);
      if (q2 == std::string_view::npos) break;
      std::string name(clipsBlock.substr(q1 + 1, q2 - q1 - 1));
      size_t brace = clipsBlock.find('{', q2);
      if (brace == std::string_view::npos) break;
      std::string_view obj;
      {
        int depth = 0;
        size_t j = brace;
        for (; j < clipsBlock.size(); j++) {
          if (clipsBlock[j] == '{') depth++;
          else if (clipsBlock[j] == '}' && --depth == 0) break;
        }
        if (j >= clipsBlock.size()) break;
        obj = clipsBlock.substr(brace, j - brace + 1);
      }
      GvCharClip clip;
      double frames = 0, duration = 0;
      if (detail::jsonNum(obj, "frames", frames) && frames > 0) {
        clip.frames = std::clamp(static_cast<int>(frames), 1, 100000);
        if (detail::jsonNum(obj, "duration", duration) && duration > 0)
          clip.duration = static_cast<float>(duration);
        std::string section = "clip_" + name;
        auto it = out.sections_.find(section);
        std::size_t want = static_cast<std::size_t>(clip.frames) *
                           static_cast<std::size_t>(out.joints) * 7 * 2;
        if (it == out.sections_.end() || it->second.second < want)
          return fail("gvchar clip section missing/short");
        out.clips[name] = clip;
      }
      i = brace + obj.size();
    }
    // Sit clip intentionally NOT required: procedural sit below.
    for (const char* required : {"idle", "walk", "run", "prone", "crawl"})
      if (!out.clips.count(required))
        return fail("gvchar required clip missing");

    out.bytes_.assign(bytes.begin(), bytes.end());
    out.ok = true;
    return out;
  }

  // Bone matrices (column-major 4x4 per joint) for a pose at time t,
  // crossfading from the previous pose like the shipped rig. Jump
  // is the new procedural phase animation. Returns false if not loaded.
  // animT: speed-matched animation clock (session::animTime), NOT
  // wall seconds. speed: ground m/s for idle/walk/run blending
  // (-1 = nominal speed for the pose, remote players).
  bool samplePose(Pose pose, float animT, Pose prevPose, float blend01,
                  std::vector<std::array<float, 16>>& bonesOut,
                  float speed = -1.f,
                  const JumpAnim& jump = JumpAnim{}) const {
    if (!ok) return false;
    std::vector<std::array<float, 7>> trs(joints);
    sampleTrs(pose, animT, speed, trs, jump);
    float b = bounds::clampFinite(blend01, 0.f, 1.f, 1.f);
    if (b < 1.f && prevPose != pose) {
      std::vector<std::array<float, 7>> prev(joints);
      sampleTrs(prevPose, animT, speed, prev, jump);
      for (int j = 0; j < joints; j++) {
        for (int k = 0; k < 3; k++)
          trs[j][k] = prev[j][k] + (trs[j][k] - prev[j][k]) * b;
        // Nlerp with hemisphere fix.
        float dot = 0;
        for (int k = 3; k < 7; k++) dot += prev[j][k] * trs[j][k];
        float sign = dot < 0 ? -1.f : 1.f;
        float len = 0;
        for (int k = 3; k < 7; k++) {
          trs[j][k] = prev[j][k] + (sign * trs[j][k] - prev[j][k]) * b;
          len += trs[j][k] * trs[j][k];
        }
        len = std::sqrt(len);
        if (len > 0)
          for (int k = 3; k < 7; k++) trs[j][k] /= len;
      }
    }
    bonesOut.assign(joints, {});
    std::vector<std::array<float, 16>> world(joints);
    for (int j = 0; j < joints; j++) {
      std::array<float, 16> local = trsToMat(trs[j]);
      world[j] = parent[j] < 0 ? local : mul(world[parent[j]], local);
      std::array<float, 16> ibm{};
      readSection("ibm", static_cast<std::size_t>(j) * 64, ibm.data(), 64);
      bonesOut[j] = mul(world[j], ibm);
    }
    return true;
  }

  // CPU-skin every vertex with the given bones; returns bounds.
  // (Headless proof + fallback path; GPU skinning is the renderer
  // increment.) Character space: height ~1.0, feet at y=0.
  bool skinBounds(const std::vector<std::array<float, 16>>& bones,
                  Vec3& minOut, Vec3& maxOut) const {
    if (!ok || static_cast<int>(bones.size()) != joints) return false;
    minOut = {1e9f, 1e9f, 1e9f};
    maxOut = {-1e9f, -1e9f, -1e9f};
    for (int vI = 0; vI < verts; vI++) {
      float p[3];
      readSection("pos", static_cast<std::size_t>(vI) * 12, p, 12);
      std::uint8_t js[4], ws[4];
      readSection("joints", static_cast<std::size_t>(vI) * 4, js, 4);
      readSection("weights", static_cast<std::size_t>(vI) * 4, ws, 4);
      Vec3 acc{};
      for (int k = 0; k < 4; k++) {
        float w = ws[k] / 255.f;
        if (w == 0) continue;
        int j = std::min<int>(js[k], joints - 1);
        const auto& b = bones[j];
        acc.x += w * (b[0] * p[0] + b[4] * p[1] + b[8] * p[2] + b[12]);
        acc.y += w * (b[1] * p[0] + b[5] * p[1] + b[9] * p[2] + b[13]);
        acc.z += w * (b[2] * p[0] + b[6] * p[1] + b[10] * p[2] + b[14]);
      }
      if (!acc.isFinite()) return false;
      minOut.x = std::min(minOut.x, acc.x);
      minOut.y = std::min(minOut.y, acc.y);
      minOut.z = std::min(minOut.z, acc.z);
      maxOut.x = std::max(maxOut.x, acc.x);
      maxOut.y = std::max(maxOut.y, acc.y);
      maxOut.z = std::max(maxOut.z, acc.z);
    }
    return true;
  }

  // Raw section bytes (renderer extraction: pos/nrm/uv/joints/
  // weights/idx). Empty span for an absent section.
  std::span<const std::uint8_t> sectionBytes(const char* name) const {
    auto it = sections_.find(name);
    if (it == sections_.end()) return {};
    return std::span<const std::uint8_t>(bytes_.data() + it->second.first,
                                         it->second.second);
  }

 private:
  static std::uint32_t readU32(std::span<const std::uint8_t> b,
                               std::size_t at) {
    return static_cast<std::uint32_t>(b[at]) |
           (static_cast<std::uint32_t>(b[at + 1]) << 8) |
           (static_cast<std::uint32_t>(b[at + 2]) << 16) |
           (static_cast<std::uint32_t>(b[at + 3]) << 24);
  }
  void readSection(const char* name, std::size_t offset, void* dst,
                   std::size_t n) const {
    auto it = sections_.find(name);
    if (it == sections_.end()) {
      std::memset(dst, 0, n);
      return;
    }
    std::size_t at = it->second.first + offset;
    if (at + n > bytes_.size()) {
      std::memset(dst, 0, n);
      return;
    }
    std::memcpy(dst, bytes_.data() + at, n);
  }
  void sampleClip(const std::string& name, float timeSec,
                  std::vector<std::array<float, 7>>& trs) const {
    auto it = clips.find(name);
    if (it == clips.end()) return;
    const GvCharClip& clip = it->second;
    float t = std::isfinite(timeSec) ? std::fabs(timeSec) : 0.f;
    float frameF = t * static_cast<float>(fps);
    int frame = static_cast<int>(frameF) % clip.frames;
    std::string section = "clip_" + name;
    for (int j = 0; j < joints; j++) {
      std::int16_t raw[7];
      readSection(section.c_str(),
                  (static_cast<std::size_t>(frame) * joints + j) * 14, raw,
                  14);
      trs[j] = {raw[0] / 1000.f, raw[1] / 1000.f, raw[2] / 1000.f,
                raw[3] / 32767.f, raw[4] / 32767.f, raw[5] / 32767.f,
                raw[6] / 32767.f};
      float len = std::sqrt(trs[j][3] * trs[j][3] + trs[j][4] * trs[j][4] +
                            trs[j][5] * trs[j][5] + trs[j][6] * trs[j][6]);
      if (len > 0)
        for (int k = 3; k < 7; k++) trs[j][k] /= len;
      else
        trs[j][6] = 1.f;
    }
  }
  int jointIndex(const char* name) const {
    for (int i = 0; i < static_cast<int>(names.size()); i++)
      if (names[i] == name) return i;
    return -1;
  }
  static std::array<float, 4> axisQuat(float ax, float ay, float az,
                                       float deg) {
    float half = deg * 0.008726646f;  // deg -> rad/2
    float s = std::sin(half);
    return {ax * s, ay * s, az * s, std::cos(half)};
  }
  // NEW procedural sit (old sit clip discarded): floor sit, hips
  // lowered to shin height, thighs forward horizontal, shins down,
  // feet flat on the ground, forearms resting toward knees, gentle
  // breathing. Model faces +X, up +Y: rotating a leg about +Z by
  // +88deg swings it from pointing down to pointing forward.
  void proceduralSit(float animT,
                     std::vector<std::array<float, 7>>& trs) const {
    sampleClip("idle", animT * 1.67f, trs);  // natural upper body
    float breathe = std::sin(animT * 2.2f) * 0.004f;
    int hips = jointIndex("Hips");
    if (hips >= 0) {
      trs[hips][0] = 0.f;
      trs[hips][1] = 0.30f + breathe;  // shin length: feet reach y~0
      trs[hips][2] = 0.f;
      auto q = axisQuat(0, 0, 1, 4.f);  // slight forward lean
      trs[hips][3] = q[0]; trs[hips][4] = q[1];
      trs[hips][5] = q[2]; trs[hips][6] = q[3];
    }
    for (const char* side : {"Right", "Left"}) {
      std::string up = std::string(side) + "UpLeg";
      std::string leg = std::string(side) + "Leg";
      std::string foot = std::string(side) + "Foot";
      std::string fore = std::string(side) + "ForeArm";
      int ui = jointIndex(up.c_str()), li = jointIndex(leg.c_str());
      int fi = jointIndex(foot.c_str()), ai = jointIndex(fore.c_str());
      if (ui >= 0) {
        auto q = axisQuat(0, 0, 1, 88.f);  // thigh forward
        trs[ui][3] = q[0]; trs[ui][4] = q[1];
        trs[ui][5] = q[2]; trs[ui][6] = q[3];
      }
      if (li >= 0) {
        auto q = axisQuat(0, 0, 1, -88.f);  // shin straight down
        trs[li][3] = q[0]; trs[li][4] = q[1];
        trs[li][5] = q[2]; trs[li][6] = q[3];
      }
      if (fi >= 0) {  // foot flat
        trs[fi][3] = 0.f; trs[fi][4] = 0.f;
        trs[fi][5] = 0.f; trs[fi][6] = 1.f;
      }
      if (ai >= 0) {  // forearm forward onto thigh
        auto q = axisQuat(0, 0, 1, 42.f);
        // Compose with idle forearm rotation (q * idle).
        float x = trs[ai][3], y = trs[ai][4], z = trs[ai][5],
              w = trs[ai][6];
        trs[ai][3] = q[3] * x + q[0] * w + q[1] * z - q[2] * y;
        trs[ai][4] = q[3] * y - q[0] * z + q[1] * w + q[2] * x;
        trs[ai][5] = q[3] * z + q[0] * y - q[1] * x + q[2] * w;
        trs[ai][6] = q[3] * w - q[0] * x - q[1] * y - q[2] * z;
      }
    }
  }

  void rotateJoint(std::vector<std::array<float, 7>>& trs,
                   const char* name, float ax, float ay, float az,
                   float deg) const {
    int i = jointIndex(name);
    if (i < 0 || deg == 0.f) return;
    auto q = axisQuat(ax, ay, az, deg);
    float x = trs[i][3], y = trs[i][4], z = trs[i][5], w = trs[i][6];
    trs[i][3] = q[3] * x + q[0] * w + q[1] * z - q[2] * y;
    trs[i][4] = q[3] * y - q[0] * z + q[1] * w + q[2] * x;
    trs[i][5] = q[3] * z + q[0] * y - q[1] * x + q[2] * w;
    trs[i][6] = q[3] * w - q[0] * x - q[1] * y - q[2] * z;
  }
  // NEW procedural jump. Model faces +X, up +Y, sides +-Z.
  // Rotate about Z = swing forward(+)/back(-); about X = raise
  // sideways (sign mirrored per arm). Keyframe params lerped by
  // phase so motion is smooth, never a static blend.
  void proceduralJump(const JumpAnim& j, float animT,
                      std::vector<std::array<float, 7>>& trs) const {
    sampleClip("idle", 0.35f, trs);  // clean neutral base
    struct K { float hips, lean, thighF, shinF, thighB, shinB,
               armSwing, armRaise, elbow, toe; };
    //            hips lean thF shF thB shB swing raise elbow toe
    K crouch{ -0.16f, 18,  55, -75,  40, -65, -55, 10, 25,  20};
    K launch{  0.03f, -6, -25,  -8, -35, -18, 120, 35, 10, -35};
    K rise  {  0.02f,  4,  48, -62, -28, -30,  95, 55, 30, -20};
    K apex  { -0.02f, 10,  62, -80,  25, -70,  35, 85, 45,   5};
    K fall  {  0.00f, 14,  30, -38,  12, -28, -15, 70, 35,  15};
    K land  { -0.20f, 26,  68, -92,  52, -82,  55, 25, 20,  10};
    K stand {  0.00f,  0,   0,   0,   0,   0,   0,  0,  0,   0};
    auto lerpK = [](const K& a, const K& b, float t) {
      t = std::clamp(t, 0.f, 1.f);
      t = t * t * (3 - 2 * t);  // smoothstep
      auto mix = [t](float x, float y) { return x + (y - x) * t; };
      return K{mix(a.hips, b.hips),       mix(a.lean, b.lean),
               mix(a.thighF, b.thighF),   mix(a.shinF, b.shinF),
               mix(a.thighB, b.thighB),   mix(a.shinB, b.shinB),
               mix(a.armSwing, b.armSwing), mix(a.armRaise, b.armRaise),
               mix(a.elbow, b.elbow),     mix(a.toe, b.toe)};
    };
    K k;
    if (!j.airborne && j.landTime < 0.24f) {
      // Land absorb: deep crouch then recover to stand.
      float t = j.landTime / 0.24f;
      float depth = std::clamp(0.7f + j.landSpeed * 0.06f, 0.7f, 1.15f);
      K deep = land; deep.hips *= depth;
      k = t < 0.35f ? lerpK(fall, deep, t / 0.35f)
                    : lerpK(deep, stand, (t - 0.35f) / 0.65f);
    } else if (j.airTime < 0.14f) {
      k = lerpK(crouch, launch, j.airTime / 0.14f);  // takeoff
    } else if (j.vy > 1.2f) {
      k = lerpK(launch, rise, std::clamp((6.57f - j.vy) / 5.4f, 0.f, 1.f));
    } else if (j.vy > -1.2f) {
      k = lerpK(rise, apex, 1.f - std::fabs(j.vy) / 1.2f);  // apex tuck
    } else {
      k = lerpK(apex, fall, std::clamp((-j.vy - 1.2f) / 4.5f, 0.f, 1.f));
    }
    (void)animT;
    int hips = jointIndex("Hips");
    if (hips >= 0) trs[hips][1] += k.hips;
    rotateJoint(trs, "Hips", 0, 0, 1, k.lean * 0.4f);
    rotateJoint(trs, "Spine", 0, 0, 1, k.lean * 0.35f);
    rotateJoint(trs, "Chest", 0, 0, 1, k.lean * 0.25f);
    rotateJoint(trs, "Head", 0, 0, 1, -k.lean * 0.5f);  // eyes forward
    // Front leg (left) + back leg (right): asymmetric, dynamic.
    rotateJoint(trs, "LeftUpLeg", 0, 0, 1, k.thighF);
    rotateJoint(trs, "LeftLeg", 0, 0, 1, k.shinF);
    rotateJoint(trs, "LeftFoot", 0, 0, 1, k.toe);
    rotateJoint(trs, "RightUpLeg", 0, 0, 1, k.thighB);
    rotateJoint(trs, "RightLeg", 0, 0, 1, k.shinB);
    rotateJoint(trs, "RightFoot", 0, 0, 1, k.toe);
    // Arms swing up on takeoff, wide for balance in air.
    rotateJoint(trs, "LeftArm", 0, 0, 1, k.armSwing);
    rotateJoint(trs, "RightArm", 0, 0, 1, k.armSwing * 0.92f);
    rotateJoint(trs, "LeftArm", 1, 0, 0, -k.armRaise);
    rotateJoint(trs, "RightArm", 1, 0, 0, k.armRaise);
    rotateJoint(trs, "LeftForeArm", 0, 0, 1, k.elbow);
    rotateJoint(trs, "RightForeArm", 0, 0, 1, k.elbow);
    normalizeQuats(trs);
  }
  static void blendInto(std::vector<std::array<float, 7>>& acc,
                        const std::vector<std::array<float, 7>>& src,
                        float weight, bool first) {
    for (size_t j = 0; j < acc.size(); j++) {
      if (first) {
        for (int k = 0; k < 3; k++) acc[j][k] = src[j][k] * weight;
        for (int k = 3; k < 7; k++) acc[j][k] = src[j][k] * weight;
        continue;
      }
      for (int k = 0; k < 3; k++) acc[j][k] += src[j][k] * weight;
      float dot = 0;
      for (int k = 3; k < 7; k++) dot += acc[j][k] * src[j][k];
      float sign = dot < 0 ? -1.f : 1.f;
      for (int k = 3; k < 7; k++) acc[j][k] += sign * src[j][k] * weight;
    }
  }
  static void normalizeQuats(std::vector<std::array<float, 7>>& trs) {
    for (auto& t : trs) {
      float len = std::sqrt(t[3] * t[3] + t[4] * t[4] + t[5] * t[5] +
                            t[6] * t[6]);
      if (len > 0)
        for (int k = 3; k < 7; k++) t[k] /= len;
      else
        t[6] = 1.f;
    }
  }
  // Exact Capacitor queueRigged blending + clip time scales:
  // idle animT*1.67, walk animT*0.97, run animT*0.52,
  // prone/crawl animT*0.9; moveW/runW from ground speed.
  void sampleTrs(Pose pose, float animT, float speed,
                 std::vector<std::array<float, 7>>& trs,
                 const JumpAnim& jump = JumpAnim{}) const {
    if (pose == Pose::Jump) {
      proceduralJump(jump, animT, trs);
      return;
    }
    if (pose == Pose::Sit) {
      proceduralSit(animT, trs);
      return;
    }
    if (pose == Pose::Lie || pose == Pose::Crawl) {
      sampleClip(poseName(pose), animT * 0.9f, trs);
      return;
    }
    float sp = speed >= 0.f ? speed
               : pose == Pose::Run ? 6.f
               : pose == Pose::Walk ? 4.2f : 0.f;
    float moveW = std::clamp((sp - 0.18f) / 1.0f, 0.f, 1.f);
    float runW = std::clamp((sp - 4.6f) / 1.2f, 0.f, 1.f);
    struct Part { const char* clip; float t; float w; };
    Part parts[3] = {{"idle", animT * 1.67f, (1 - moveW) * (1 - runW)},
                     {"walk", animT * 0.97f, moveW * (1 - runW)},
                     {"run", animT * 0.52f, runW}};
    bool first = true;
    for (const Part& part : parts) {
      if (part.w < 0.001f) continue;
      std::vector<std::array<float, 7>> src(joints);
      sampleClip(part.clip, part.t, src);
      blendInto(trs, src, part.w, first);
      first = false;
    }
    if (first) sampleClip("idle", animT * 1.67f, trs);
    normalizeQuats(trs);
  }
  static std::array<float, 16> trsToMat(const std::array<float, 7>& t) {
    float x = t[3], y = t[4], z = t[5], w = t[6];
    return {1 - 2 * (y * y + z * z), 2 * (x * y + z * w),
            2 * (x * z - y * w), 0,
            2 * (x * y - z * w), 1 - 2 * (x * x + z * z),
            2 * (y * z + x * w), 0,
            2 * (x * z + y * w), 2 * (y * z - x * w),
            1 - 2 * (x * x + y * y), 0,
            t[0], t[1], t[2], 1};
  }
  static std::array<float, 16> mul(const std::array<float, 16>& a,
                                   const std::array<float, 16>& b) {
    std::array<float, 16> o{};
    for (int c = 0; c < 4; c++)
      for (int r = 0; r < 4; r++)
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] +
                       a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  }
  std::map<std::string, std::pair<std::size_t, std::size_t>> sections_;
  std::vector<std::uint8_t> bytes_;
};

}  // namespace gv::session
