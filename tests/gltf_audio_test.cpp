// Rigged glTF loader + native audio tests. Synthetic in-memory fixtures
// only (no files, no network): a valid rigged/skinned/animated triangle
// GLB, malformed variants that must be rejected, protected Boy/Girl
// refusal, skinning/animation math, and headless audio behaviour.
// Always-on asserts (see security_phase567_test.cpp for why).
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>
#include "gv/audio.hpp"
#include "gv/gltf_loader.hpp"

using namespace gv;
static int g_checks = 0;
#define CHECK(cond)                                                     \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__,        \
                   __LINE__, #cond);                                    \
      std::abort();                                                     \
    }                                                                   \
  } while (0)
static bool near(float a, float b, float eps = 1e-4f) {
  return std::fabs(a - b) <= eps;
}
static bool nearVec(Vec3 a, Vec3 b, float eps = 1e-4f) {
  return near(a.x, b.x, eps) && near(a.y, b.y, eps) && near(a.z, b.z, eps);
}

// ------------------------------------------------------- GLB fixture
struct FixtureOpts {
  std::uint16_t index2 = 2;
  float weight0 = 1.f;  // vertex 0, joint 0
};
static void appendBytes(std::vector<std::uint8_t>& v, const void* p,
                        std::size_t n) {
  const auto* b = static_cast<const std::uint8_t*>(p);
  v.insert(v.end(), b, b + n);
}
template <typename T>
static void appendVal(std::vector<std::uint8_t>& v, T x) {
  appendBytes(v, &x, sizeof(T));
}
static void pad4(std::vector<std::uint8_t>& v, std::uint8_t fill = 0) {
  while (v.size() % 4) v.push_back(fill);
}

// One rigged triangle: nodes 0 root -> {1 joint0 -> 2 joint1, 3 mesh},
// skin joints [1,2] with identity inverse-bind matrices, one animation
// translating + rotating joint0 over [0,1]s.
static std::vector<std::uint8_t> makeGlb(const FixtureOpts& opts = {}) {
  std::vector<std::uint8_t> bin;
  struct View { std::size_t off, len; };
  std::vector<View> views;
  auto begin = [&] { return bin.size(); };
  auto end = [&](std::size_t off) {
    views.push_back({off, bin.size() - off});
    pad4(bin);
  };
  std::size_t o;
  o = begin();  // 0 positions
  for (float f : {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f})
    appendVal(bin, f);
  end(o);
  o = begin();  // 1 normals
  for (int i = 0; i < 3; ++i)
    for (float f : {0.f, 0.f, 1.f}) appendVal(bin, f);
  end(o);
  o = begin();  // 2 uvs
  for (float f : {0.f, 0.f, 1.f, 0.f, 1.f, 1.f}) appendVal(bin, f);
  end(o);
  o = begin();  // 3 joints (ubyte vec4)
  for (std::uint8_t j :
       {std::uint8_t(0), std::uint8_t(0), std::uint8_t(0), std::uint8_t(0),
        std::uint8_t(1), std::uint8_t(0), std::uint8_t(0), std::uint8_t(0),
        std::uint8_t(0), std::uint8_t(1), std::uint8_t(0), std::uint8_t(0)})
    appendVal(bin, j);
  end(o);
  o = begin();  // 4 weights
  for (float f : {opts.weight0, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.5f,
                  0.5f, 0.f, 0.f})
    appendVal(bin, f);
  end(o);
  o = begin();  // 5 indices (ushort)
  appendVal<std::uint16_t>(bin, 0);
  appendVal<std::uint16_t>(bin, 1);
  appendVal<std::uint16_t>(bin, opts.index2);
  end(o);
  o = begin();  // 6 inverse bind matrices (2 x identity)
  for (int m = 0; m < 2; ++m) {
    gltf::Mat4 id = gltf::Mat4::identity();
    for (float f : id.m) appendVal(bin, f);
  }
  end(o);
  o = begin();  // 7 animation times
  appendVal(bin, 0.f);
  appendVal(bin, 1.f);
  end(o);
  o = begin();  // 8 animation translations
  for (float f : {0.f, 0.f, 0.f, 2.f, 0.f, 0.f}) appendVal(bin, f);
  end(o);
  o = begin();  // 9 animation rotations: identity -> 90deg about Z
  float s = std::sin(0.7853981633974483f), c = std::cos(0.7853981633974483f);
  for (float f : {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, s, c}) appendVal(bin, f);
  end(o);

  std::ostringstream js;
  js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,"
        "\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":["
        "{\"name\":\"root\",\"children\":[1,3]},"
        "{\"name\":\"joint0\",\"children\":[2]},"
        "{\"name\":\"joint1\",\"translation\":[0,1,0]},"
        "{\"name\":\"meshNode\",\"mesh\":0,\"skin\":0}],"
        "\"meshes\":[{\"name\":\"tri\",\"primitives\":[{"
        "\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,"
        "\"JOINTS_0\":3,\"WEIGHTS_0\":4},\"indices\":5}]}],"
        "\"skins\":[{\"name\":\"skin\",\"joints\":[1,2],\"skeleton\":1,"
        "\"inverseBindMatrices\":6}],"
        "\"animations\":[{\"name\":\"wave\","
        "\"samplers\":[{\"input\":7,\"output\":8},"
        "{\"input\":7,\"output\":9,\"interpolation\":\"LINEAR\"}],"
        "\"channels\":["
        "{\"sampler\":0,\"target\":{\"node\":1,\"path\":\"translation\"}},"
        "{\"sampler\":1,\"target\":{\"node\":1,\"path\":\"rotation\"}}]}],"
        "\"buffers\":[{\"byteLength\":"
     << bin.size() << "}],\"bufferViews\":[";
  for (std::size_t i = 0; i < views.size(); ++i) {
    if (i) js << ",";
    js << "{\"buffer\":0,\"byteOffset\":" << views[i].off
       << ",\"byteLength\":" << views[i].len << "}";
  }
  js << "],\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},"
        "{\"bufferView\":3,\"componentType\":5121,\"count\":3,\"type\":\"VEC4\"},"
        "{\"bufferView\":4,\"componentType\":5126,\"count\":3,\"type\":\"VEC4\"},"
        "{\"bufferView\":5,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"},"
        "{\"bufferView\":6,\"componentType\":5126,\"count\":2,\"type\":\"MAT4\"},"
        "{\"bufferView\":7,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"},"
        "{\"bufferView\":8,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"},"
        "{\"bufferView\":9,\"componentType\":5126,\"count\":2,\"type\":\"VEC4\"}"
        "]}";
  std::string json = js.str();
  while (json.size() % 4) json += ' ';

  std::vector<std::uint8_t> glb;
  auto u32 = [&](std::uint32_t v) { appendVal(glb, v); };
  std::uint32_t total = std::uint32_t(12 + 8 + json.size() + 8 + bin.size());
  u32(0x46546C67u); u32(2); u32(total);
  u32(std::uint32_t(json.size())); u32(0x4E4F534Au);
  appendBytes(glb, json.data(), json.size());
  u32(std::uint32_t(bin.size())); u32(0x004E4942u);
  appendBytes(glb, bin.data(), bin.size());
  return glb;
}
static std::string glbJson(const std::vector<std::uint8_t>& glb) {
  std::uint32_t len;
  std::memcpy(&len, glb.data() + 12, 4);
  return std::string(reinterpret_cast<const char*>(glb.data() + 20), len);
}
static std::vector<std::uint8_t> withJson(
    const std::vector<std::uint8_t>& glb, std::string json) {
  // Rebuild keeping the original BIN chunk (last chunk of fixture).
  std::uint32_t json_len;
  std::memcpy(&json_len, glb.data() + 12, 4);
  std::size_t bin_chunk = 12 + 8 + json_len;
  while (json.size() % 4) json += ' ';
  std::vector<std::uint8_t> out;
  auto u32 = [&](std::uint32_t v) { appendVal(out, v); };
  u32(0x46546C67u); u32(2);
  u32(std::uint32_t(12 + 8 + json.size() + (glb.size() - bin_chunk)));
  u32(std::uint32_t(json.size())); u32(0x4E4F534Au);
  appendBytes(out, json.data(), json.size());
  out.insert(out.end(), glb.begin() + std::ptrdiff_t(bin_chunk), glb.end());
  return out;
}
static std::string replaceOnce(std::string s, const std::string& from,
                               const std::string& to) {
  std::size_t p = s.find(from);
  CHECK(p != std::string::npos);
  return s.replace(p, from.size(), to);
}

// ------------------------------------------------------------- glTF tests
static void testValidRiggedGlb() {
  auto glb = makeGlb();
  auto r = gltf::loadDeveloperGlb(glb);
  CHECK(r.ok);
  const gltf::Model& m = r.model;
  CHECK(m.trust == gltf::AssetTrust::DeveloperUntrusted);
  CHECK(!m.platform_id);
  CHECK(m.nodes.size() == 4);
  CHECK(m.scene_roots == std::vector<int>{0});
  CHECK(m.meshes.size() == 1 && m.meshes[0].primitives.size() == 1);
  const auto& prim = m.meshes[0].primitives[0];
  CHECK(prim.positions.size() == 3 && prim.normals.size() == 3 &&
        prim.uvs.size() == 3 && prim.indices.size() == 3);
  CHECK(prim.skinned() && prim.joints[1][0] == 1 &&
        near(prim.weights[2][0], 0.5f));
  CHECK(m.skins.size() == 1 && m.skins[0].joints.size() == 2 &&
        m.skins[0].inverse_bind_matrices.size() == 2);
  CHECK(m.animations.size() == 1 && near(m.animations[0].duration, 1.f));
  // loadDeveloperAuto sniffs GLB magic; JSON path parses the same doc
  // minus BIN (buffer without uri must then be refused, not fetched).
  CHECK(gltf::loadDeveloperAuto(glb).ok);
  auto json_only = gltf::loadDeveloperGltfJson(glbJson(glb));
  CHECK(!json_only.ok);
}

static void testSkinningAndAnimation() {
  auto r = gltf::loadDeveloperGlb(makeGlb());
  CHECK(r.ok);
  const gltf::Model& m = r.model;
  const auto& prim = m.meshes[0].primitives[0];

  // Identity pose: joint1 has a +Y translation, so vertex 1 (fully
  // joint1) moves up 1; vertex 0 (joint0, identity) is unchanged.
  auto globals = gltf::computeGlobalTransforms(m);
  CHECK(globals.size() == m.nodes.size());
  auto jm = gltf::computeJointMatrices(m, 0, globals);
  CHECK(jm.size() == 2);
  CHECK(nearVec(gltf::skinVertex(prim.positions[0], prim.joints[0],
                                 prim.weights[0], jm),
                prim.positions[0]));
  CHECK(nearVec(gltf::skinVertex(prim.positions[1], prim.joints[1],
                                 prim.weights[1], jm),
                Vec3{0, 2, 0}));
  // Degenerate weights return bind pose, never origin-collapse.
  CHECK(nearVec(gltf::skinVertex(Vec3{3, 4, 5}, {0, 0, 0, 0},
                                 {0, 0, 0, 0}, jm),
                Vec3{3, 4, 5}));

  // Rotated joint: joint0 +90deg about Z maps (1,0,0) -> (0,1,0).
  std::vector<std::optional<gltf::NodePose>> pose(m.nodes.size());
  for (std::size_t i = 0; i < m.nodes.size(); ++i) pose[i] = m.nodes[i].pose;
  float s = std::sin(0.7853981633974483f), c = std::cos(0.7853981633974483f);
  pose[1]->rotation = {0, 0, s, c};
  auto g2 = gltf::computeGlobalTransforms(m, &pose);
  auto jm2 = gltf::computeJointMatrices(m, 0, g2);
  CHECK(nearVec(gltf::skinVertex(Vec3{1, 0, 0}, {0, 0, 0, 0},
                                 {1, 0, 0, 0}, jm2),
                Vec3{0, 1, 0}));
  CHECK(nearVec(gltf::skinNormal(Vec3{1, 0, 0}, {0, 0, 0, 0},
                                 {1, 0, 0, 0}, jm2),
                Vec3{0, 1, 0}));

  // Animation midpoint: translation lerps to x=1, rotation slerps to
  // 45deg about Z; endpoints and clamping behave.
  std::vector<std::optional<gltf::NodePose>> sampled;
  CHECK(gltf::sampleAnimation(m, 0, 0.5f, sampled));
  CHECK(sampled[1] && near(sampled[1]->translation.x, 1.f));
  gltf::Mat4 rot = gltf::mat4FromTrs({}, sampled[1]->rotation, {1, 1, 1});
  float d = 0.70710678f;
  CHECK(nearVec(gltf::transformPoint(rot, Vec3{1, 0, 0}), Vec3{d, d, 0}));
  CHECK(gltf::sampleAnimation(m, 0, 99.f, sampled));  // clamped to end
  CHECK(near(sampled[1]->translation.x, 2.f));
  CHECK(!gltf::sampleAnimation(m, 7, 0.f, sampled));
  // STEP interpolation holds the previous keyframe.
  {
    auto step_glb = withJson(makeGlb(), replaceOnce(
        glbJson(makeGlb()), "\"LINEAR\"", "\"STEP\""));
    auto sr = gltf::loadDeveloperGlb(step_glb);
    CHECK(sr.ok);
    std::vector<std::optional<gltf::NodePose>> sp;
    CHECK(gltf::sampleAnimation(sr.model, 0, 0.5f, sp));
    CHECK(sp[1] && near(sp[1]->rotation.w, 1.f) &&
          near(sp[1]->rotation.z, 0.f));
  }
  // Slerp shortest-arc: negated quaternion is the same rotation.
  gltf::Quat q{0, 0, s, c};
  gltf::Quat same = gltf::slerpQuat(q, {-q.x, -q.y, -q.z, -q.w}, 0.5f);
  CHECK(near(std::fabs(same.z), s) && near(std::fabs(same.w), c));
}

static void testProtectedCharacterGuard() {
  auto glb = makeGlb();
  auto dev = gltf::loadDeveloperGlb(glb);
  CHECK(dev.ok);
  CHECK(gltf::assignModelRole(dev.model, gltf::ModelRole::Prop) ==
        gltf::Error::Ok);
  CHECK(gltf::assignModelRole(dev.model, gltf::ModelRole::Npc) ==
        gltf::Error::Ok);
  CHECK(gltf::assignModelRole(
            dev.model, gltf::ModelRole::ProtectedPlayerCharacter) ==
        gltf::Error::ProtectedCharacterRefused);
  CHECK(gltf::bindProtectedCharacter(gltf::ProtectedCharacter::Boy,
                                     dev.model) ==
        gltf::Error::ProtectedCharacterRefused);
  CHECK(gltf::bindProtectedCharacter(gltf::ProtectedCharacter::Girl,
                                     dev.model) ==
        gltf::Error::ProtectedCharacterRefused);
  // Even a hand-forged trust flag without an allowlisted id is refused.
  gltf::Model forged = dev.model;
  forged.trust = gltf::AssetTrust::Platform;
  CHECK(gltf::bindProtectedCharacter(gltf::ProtectedCharacter::Boy,
                                     forged) ==
        gltf::Error::ProtectedCharacterRefused);
  // Platform path: allowlisted enum id only, character must match.
  auto boy = gltf::loadPlatformCharacter(gltf::PlatformAssetId::BoyV1, glb);
  CHECK(boy.ok && boy.model.trust == gltf::AssetTrust::Platform);
  CHECK(gltf::bindProtectedCharacter(gltf::ProtectedCharacter::Boy,
                                     boy.model) == gltf::Error::Ok);
  CHECK(gltf::bindProtectedCharacter(gltf::ProtectedCharacter::Girl,
                                     boy.model) ==
        gltf::Error::ProtectedCharacterRefused);
}

static void testMalformedRejection() {
  auto glb = makeGlb();
  std::string json = glbJson(glb);
  auto expectFail = [&](const std::vector<std::uint8_t>& bytes,
                        gltf::Error e) {
    auto r = gltf::loadDeveloperGlb(bytes);
    CHECK(!r.ok);
    if (e != gltf::Error::Ok) CHECK(r.error == e);
  };
  { auto b = glb; b.pop_back(); expectFail(b, gltf::Error::BadChunk); }
  { auto b = glb; b.resize(8); expectFail(b, gltf::Error::Truncated); }
  { auto b = glb; b[0] = 'X'; expectFail(b, gltf::Error::BadMagic); }
  { auto b = glb; b[4] = 1; expectFail(b, gltf::Error::BadVersion); }
  { auto b = glb;  // JSON chunk length overruns file
    std::uint32_t huge = 0xFFFFFFFCu;
    std::memcpy(b.data() + 12, &huge, 4);
    expectFail(b, gltf::Error::Truncated); }
  { auto b = glb;  // file-size cap
    gltf::Limits lim; lim.max_file_bytes = 16;
    auto r = gltf::loadDeveloperGlb(b, lim);
    CHECK(!r.ok && r.error == gltf::Error::TooLarge); }
  // Accessor count escapes its bufferView.
  expectFail(withJson(glb, replaceOnce(json, "\"count\":3,\"type\":\"VEC3\"",
                                       "\"count\":3000,\"type\":\"VEC3\"")),
             gltf::Error::OutOfBounds);
  // BufferView length escapes the buffer (overflow-class value).
  expectFail(withJson(glb, replaceOnce(json, "\"byteLength\":36",
                                       "\"byteLength\":4000000000")),
             gltf::Error::OutOfBounds);
  // Vertex cap.
  { gltf::Limits lim; lim.max_vertices_total = 2;
    auto r = gltf::loadDeveloperGlb(glb, lim);
    CHECK(!r.ok && r.error == gltf::Error::TooLarge); }
  // Index beyond vertex count; zero skin-weight sum.
  expectFail(makeGlb(FixtureOpts{7, 1.f}), gltf::Error::OutOfBounds);
  expectFail(makeGlb(FixtureOpts{2, 0.f}), gltf::Error::InvalidValue);
  // Node cycle.
  CHECK(gltf::loadDeveloperGlb(withJson(glb, json)).ok);  // rebuild sanity
  {
    std::string cyclic =
        "{\"asset\":{\"version\":\"2.0\"},\"nodes\":["
        "{\"children\":[1]},{\"children\":[0]}]}";
    auto r = gltf::loadDeveloperGltfJson(cyclic);
    CHECK(!r.ok && r.error == gltf::Error::InvalidValue);
  }
  // Joint cap (129 > 128).
  {
    std::ostringstream doc;
    doc << "{\"asset\":{\"version\":\"2.0\"},\"nodes\":[{}],"
           "\"skins\":[{\"joints\":[";
    for (int i = 0; i < 129; ++i) doc << (i ? ",0" : "0");
    doc << "]}]}";
    auto r = gltf::loadDeveloperGltfJson(doc.str());
    CHECK(!r.ok && r.error == gltf::Error::TooLarge);
  }
  // External URIs are refused, never fetched (buffer and image).
  {
    std::string doc =
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":4,"
        "\"uri\":\"https://example.invalid/x.bin\"}]}";
    auto r = gltf::loadDeveloperGltfJson(doc);
    CHECK(!r.ok && r.error == gltf::Error::ExternalUri);
    std::string img =
        "{\"asset\":{\"version\":\"2.0\"},\"images\":[{\"uri\":"
        "\"../secret.png\"}]}";
    r = gltf::loadDeveloperGltfJson(img);
    CHECK(!r.ok && r.error == gltf::Error::ExternalUri);
  }
  // Data URI buffer: valid when small, capped when oversized.
  {
    std::string doc =
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":3,"
        "\"uri\":\"data:application/octet-stream;base64,AAAA\"}]}";
    CHECK(gltf::loadDeveloperGltfJson(doc).ok);
    gltf::Limits lim; lim.max_data_uri_bytes = 2;
    auto r = gltf::loadDeveloperGltfJson(doc, lim);
    CHECK(!r.ok && r.error == gltf::Error::TooLarge);
  }
  // Bad JSON / wrong version / extensionsRequired.
  CHECK(!gltf::loadDeveloperGltfJson("{not json").ok);
  CHECK(!gltf::loadDeveloperGltfJson(
             "{\"asset\":{\"version\":\"1.0\"}}").ok);
  auto ext = gltf::loadDeveloperGltfJson(
      "{\"asset\":{\"version\":\"2.0\"},\"extensionsRequired\":[\"X\"]}");
  CHECK(!ext.ok && ext.error == gltf::Error::Unsupported);
}

// ------------------------------------------------------------- audio tests
static void testProximityAndPan() {
  using namespace audio;
  CHECK(proximityBand(0) == ProximityBand::Loud);
  CHECK(proximityBand(5) == ProximityBand::Loud);
  CHECK(proximityBand(5.01f) == ProximityBand::Normal);
  CHECK(proximityBand(10) == ProximityBand::Normal);
  CHECK(proximityBand(15) == ProximityBand::Quiet);
  CHECK(proximityBand(20) == ProximityBand::VeryQuiet);
  CHECK(proximityBand(20.01f) == ProximityBand::Silent);
  CHECK(near(proximityGain(3), 1.f) && near(proximityGain(7), 0.7f) &&
        near(proximityGain(12), 0.4f) && near(proximityGain(18), 0.15f) &&
        proximityGain(25) == 0.f);
  CHECK(proximityGain(std::numeric_limits<float>::quiet_NaN()) == 0.f);
  CHECK(near(distanceGain(0.5f), 1.f) && near(distanceGain(2), 0.5f) &&
        distanceGain(50) == 0.f && distanceGain(100) == 0.f);
  StereoGain centre = panGains(0, 1);
  CHECK(near(centre.left, centre.right) && near(centre.left, 0.7071f, 1e-3f));
  StereoGain left = panGains(-1, 1);
  CHECK(near(left.left, 1.f) && near(left.right, 0.f, 1e-6f));
  StereoGain right = panGains(1, 0.5f);
  CHECK(near(right.right, 0.5f) && near(right.left, 0.f, 1e-6f));
  CHECK(near(panFromPosition({0, 0, 0}, {1, 0, 0}, {5, 0, 0}), 1.f));
  CHECK(near(panFromPosition({0, 0, 0}, {1, 0, 0}, {0, 0, -5}), 0.f));
  CHECK(near(distanceBetween({0, 0, 0}, {3, 4, 0}), 5.f));
}

static void testMixer() {
  using namespace audio;
  Mixer mixer(2);
  VoiceParams music; music.bus = Bus::Music; music.gain = 0.8f;
  auto h_music = mixer.play(music);
  CHECK(h_music != kInvalidVoice);
  CHECK(near(mixer.effectiveGain(h_music), 0.8f));

  VoiceParams voice; voice.bus = Bus::Voice; voice.distance_m = 7;
  auto h_voice = mixer.play(voice);
  CHECK(h_voice != kInvalidVoice);
  CHECK(near(mixer.effectiveGain(h_voice), 0.7f));       // normal band
  CHECK(near(mixer.effectiveGain(h_music), 0.4f));       // ducked x0.5
  CHECK(mixer.setDistance(h_voice, 25));                  // out of range
  CHECK(mixer.effectiveGain(h_voice) == 0.f);
  CHECK(near(mixer.effectiveGain(h_music), 0.8f));       // unducked
  CHECK(mixer.setDistance(h_voice, 3));
  CHECK(near(mixer.effectiveGain(h_voice), 1.f));

  // Pool full (2/2): low priority newcomer refused, high priority steals
  // the lowest-priority voice and invalidates its handle.
  VoiceParams low; low.bus = Bus::Sfx; low.priority = -1;
  CHECK(mixer.play(low) == kInvalidVoice);
  VoiceParams high; high.bus = Bus::Sfx; high.priority = 10;
  auto h_sfx = mixer.play(high);
  CHECK(h_sfx != kInvalidVoice);
  CHECK(mixer.activeCount() == 2);
  CHECK(!mixer.isPlaying(h_music) || !mixer.isPlaying(h_voice));
  CHECK(mixer.stop(h_sfx));
  CHECK(!mixer.isPlaying(h_sfx));
  CHECK(!mixer.stop(h_sfx));  // stale handle

  // Voice beyond 20 m is refused up front; buses/master/mute apply.
  Mixer m2(4);
  VoiceParams far; far.bus = Bus::Voice; far.distance_m = 21;
  CHECK(m2.play(far) == kInvalidVoice);
  VoiceParams sfx; sfx.bus = Bus::Sfx; sfx.gain = 0.5f; sfx.pan = -1;
  auto h = m2.play(sfx);
  m2.setBusGain(Bus::Sfx, 0.5f);
  m2.setMasterGain(0.5f);
  CHECK(near(m2.effectiveGain(h), 0.125f));
  StereoGain sg = m2.stereoGain(h);
  CHECK(near(sg.left, 0.125f) && near(sg.right, 0.f, 1e-6f));
  m2.setBusMuted(Bus::Sfx, true);
  CHECK(m2.effectiveGain(h) == 0.f);
  m2.setMasterGain(std::numeric_limits<float>::quiet_NaN());  // ignored
  CHECK(near(m2.masterGain(), 0.5f));

  // Mixer kernel: gains, NaN sanitized, hard clamp.
  std::vector<float> stereo(6, 0.f);
  float mono[3] = {0.5f, std::numeric_limits<float>::quiet_NaN(), 2.f};
  mixMonoIntoStereo(mono, stereo, {1.f, 0.5f});
  CHECK(near(stereo[0], 0.5f) && near(stereo[1], 0.25f));
  CHECK(stereo[2] == 0.f && stereo[3] == 0.f);
  CHECK(near(stereo[4], 1.f) && near(stereo[5], 0.5f));
}

static std::vector<std::uint8_t> makeWav(std::uint16_t channels = 2,
                                         std::uint32_t rate = 48000,
                                         std::uint16_t bits = 16,
                                         std::uint32_t frames = 480) {
  std::vector<std::uint8_t> w;
  auto tag = [&](const char* t) { appendBytes(w, t, 4); };
  std::uint32_t data_bytes = frames * channels * (bits / 8);
  tag("RIFF"); appendVal<std::uint32_t>(w, 36 + data_bytes); tag("WAVE");
  tag("fmt "); appendVal<std::uint32_t>(w, 16);
  appendVal<std::uint16_t>(w, 1);
  appendVal<std::uint16_t>(w, channels);
  appendVal<std::uint32_t>(w, rate);
  appendVal<std::uint32_t>(w, rate * channels * (bits / 8));
  appendVal<std::uint16_t>(w, std::uint16_t(channels * (bits / 8)));
  appendVal<std::uint16_t>(w, bits);
  tag("data"); appendVal<std::uint32_t>(w, data_bytes);
  w.resize(w.size() + data_bytes, 0);
  return w;
}
static void testWavAndBackend() {
  using namespace audio;
  WavInfo info;
  auto wav = makeWav();
  CHECK(parseWav(wav, info) == Status::Ok);
  CHECK(info.format.sample_rate == 48000 && info.format.channels == 2 &&
        info.frames == 480 && near(float(info.durationSeconds()), 0.01f));
  CHECK(info.data_offset == 44);
  { auto b = wav; b.resize(30);
    CHECK(parseWav(b, info) == Status::InvalidFormat); }
  { auto b = wav; b[0] = 'X';
    CHECK(parseWav(b, info) == Status::InvalidFormat); }
  { auto b = wav;  // data chunk claims more than the file holds
    std::uint32_t huge = 0xFFFFFFF0u;
    std::memcpy(b.data() + 40, &huge, 4);
    CHECK(parseWav(b, info) == Status::InvalidFormat); }
  { auto b = makeWav(2, 48000, 12);  // unsupported bit depth
    CHECK(parseWav(b, info) == Status::InvalidFormat); }
  { auto b = makeWav(9);  // too many channels
    CHECK(parseWav(b, info) == Status::InvalidFormat); }
  CHECK(parseWav(wav, info, 16) == Status::InvalidArgument);  // size cap

  NullBackend backend;
  CHECK(!backend.isAvailable());
  CHECK(backend.open(SampleFormat{}) == Status::Unavailable);
  float frames[4] = {0, 0, 0, 0};
  CHECK(backend.write(frames) == Status::Unavailable);
  CHECK(backend.framesSubmitted() == 0);
}

int main() {
  testValidRiggedGlb();
  testSkinningAndAnimation();
  testProtectedCharacterGuard();
  testMalformedRejection();
  testProximityAndPan();
  testMixer();
  testWavAndBackend();
  std::printf("gltf_audio_test: %d checks passed\n", g_checks);
  return 0;
}
