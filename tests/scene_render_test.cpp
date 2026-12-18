// Textured scene + skinned character render abstraction tests.
// Optional argv: real boy/girl .gvchar files to cross-check.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gv/scene_render.hpp"

namespace {
int failures = 0;
void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  }
}
bool near(float a, float b, float eps = 1e-4f) {
  return std::fabs(a - b) <= eps;
}
std::vector<std::uint8_t> readFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in),
                                   std::istreambuf_iterator<char>());
}

void testTextures() {
  for (const char* name :
       {"grass", "wood", "stone", "metal", "brick", "lava", "checker",
        "none", "", "unknown-tex"}) {
    auto img = gv::render::proceduralTexture(name);
    check(img.ok() && img.width == 128, "procedural texture ok");
    auto again = gv::render::proceduralTexture(name);
    check(img.rgba == again.rgba, "procedural texture deterministic");
    auto mips = gv::render::generateMips(img);
    check(int(mips.size()) == img.mipLevels() && mips.size() == 8,
          "mip chain 128->1");
    check(mips.back().width == 1 && mips.back().ok(), "mip tail 1x1");
  }
  auto grass = gv::render::proceduralTexture("grass");
  auto wood = gv::render::proceduralTexture("wood");
  check(grass.rgba != wood.rgba, "grass != wood pixels");
  // Grass is green-dominant on average.
  long r = 0, g = 0;
  for (std::size_t i = 0; i < grass.rgba.size(); i += 4) {
    r += grass.rgba[i];
    g += grass.rgba[i + 1];
  }
  check(g > r, "grass green dominant");
}

void testSceneMesh() {
  std::vector<gv::render::RenderBox> boxes = {
      {{0, -0.5f, 0}, {40, 1, 40}, {87, 179, 76, 255}, 0, "grass"},
      {{3, 1, 0}, {2, 2, 2}, {220, 38, 38, 255}, 30, "wood"},
      {{6, 1, 0}, {2, 2, 2}, {255, 255, 255, 255}, 0, "wood"},
      {{9, 1, 0}, {0, 2, 2}, {255, 255, 255, 255}, 0, "stone"},  // bad
      {{12, 1, 0}, {2, 2, 2}, {255, 255, 255, 255}, 0, ""},
  };
  std::size_t skipped = 0;
  auto mesh = gv::render::buildSceneMesh(boxes, &skipped);
  check(skipped == 1, "degenerate box skipped");
  check(mesh.boxes == 4, "4 boxes merged");
  check(mesh.instanceBatches.size() == 3, "instanced batches by texture (grass/wood/none)");
  check(mesh.instances.size() == 4 && mesh.vertices.empty(), "plain boxes instanced, no merged verts");
  check(mesh.indices.empty(), "instanced boxes need no merged indices");
  std::uint32_t total = 0;
  for (auto& b : mesh.instanceBatches) total += b.instanceCount;
  check(total == mesh.instances.size(), "instance batches cover all instances");
  check(mesh.instances[0].size[0] == 40.f, "instance carries size (uv scale in shader)");
  for (auto idx : mesh.indices)
    check(idx < mesh.vertices.size(), "index in range");
  // Top face of the 40 m platform tiles UV 0..40 (1 tile/metre).
  // UV tiles per metre via shader uvScale = face size (40 m top).
  check(near(mesh.instances[0].size[2], 40.f, 0.01f), "UV tiles per metre");
  // Rotated box: vertices stay within its circumscribed radius.
  // (wood batch is second; just check all finite + normals unit)
  for (auto& v : mesh.vertices) {
    check(std::isfinite(v.pos[0] + v.pos[1] + v.pos[2]), "finite pos");
    float nl = std::hypot(v.normal[0] / 127.f, v.normal[1] / 127.f,
                          v.normal[2] / 127.f);
    check(near(nl, 1.f, 0.02f), "unit normal (packed SNORM)");
  }
  // Camera VP: point in front of camera lands inside NDC, behind not.
  gv::OrbitCamera cam;
  cam.target = {0, 1.6f, 0};
  cam.yaw = 0;
  cam.pitch = 0.35f;
  cam.distance = 5;
  auto vp = gv::render::cameraViewProj(cam, 16.f / 9.f, 262.f);
  check(vp.isFinite(), "view-proj finite");
  auto project = [&](gv::Vec3 p) {
    std::array<float, 4> clip{};
    float in[4] = {p.x, p.y, p.z, 1};
    for (int row = 0; row < 4; row++)
      for (int c = 0; c < 4; c++) clip[row] += vp.at(row, c) * in[c];
    return clip;
  };
  auto front = project({0, 1.6f, 0});
  check(front[3] > 0 && std::fabs(front[0] / front[3]) < 1 &&
            std::fabs(front[1] / front[3]) < 1,
        "target projects inside NDC");
  auto behind = project(cam.position() + gv::Vec3{0, 0, 5});
  check(behind[3] < 0, "behind camera has negative w");
}

void testCharacter(const char* path) {
  auto bytes = readFile(path);
  check(!bytes.empty(), "gvchar readable");
  auto ch = gv::session::GvChar::parse(bytes);
  check(ch.ok, "gvchar parses");
  if (!ch.ok) return;
  check(ch.joints == 52, "52 joints");
  auto mesh = gv::render::extractCharacterMesh(ch);
  check(mesh.ok, "character mesh extracted");
  check(int(mesh.vertices.size()) == ch.verts, "verts match");
  check(int(mesh.indices.size()) == ch.tris * 3, "indices match");
  for (auto& v : mesh.vertices) {
    check(v.uv[0] >= 0 && v.uv[0] <= 1 && v.uv[1] >= 0 && v.uv[1] <= 1,
          "uv in [0,1]");
    int wsum = v.weights[0] + v.weights[1] + v.weights[2] + v.weights[3];
    check(wsum > 200 && wsum <= 260, "weights ~255");
    for (int k = 0; k < 4; k++)
      check(v.joints[k] < ch.joints, "joint index in range");
  }
  // Every pose: bones pack for GPU, CPU skin finite + sane height.
  for (auto pose : {gv::session::Pose::Idle, gv::session::Pose::Walk,
                    gv::session::Pose::Run, gv::session::Pose::Jump,
                    gv::session::Pose::Sit, gv::session::Pose::Lie,
                    gv::session::Pose::Crawl}) {
    std::vector<std::array<float, 16>> bones;
    check(ch.samplePose(pose, 0.5f, gv::session::Pose::Idle, 0.5f,
                        bones),
          "pose sampled");
    std::array<float, gv::render::kMaxGpuJoints * 16> packed{};
    check(gv::render::packBones(bones, packed), "bones pack for GPU UBO");
    check(std::memcmp(packed.data(), bones[0].data(), 64) == 0,
          "packed bone 0 identical");
    // Identity padding beyond joint count.
    check(packed[52 * 16] == 1.f && packed[52 * 16 + 5] == 1.f,
          "bone padding identity");
    std::vector<gv::render::SceneVertex> skinned;
    auto model = gv::render::characterModel({10, 0, 20}, 0.7f);
    check(gv::render::cpuSkin(mesh, bones, model, skinned),
          "cpu skin ok");
    float minY = 1e9, maxY = -1e9;
    for (auto& v : skinned) {
      minY = std::min(minY, v.pos[1]);
      maxY = std::max(maxY, v.pos[1]);
    }
    check(maxY - minY > 0.3f && maxY - minY < 2.2f,
          "skinned height sane (1.7m scale)");
    if (pose == gv::session::Pose::Idle)
      check(maxY > 1.2f && maxY < 2.0f, "idle height ~1.7m");
  }
  check(gv::render::chooseSkinningPath(true, 52) ==
            gv::render::SkinningPath::Gpu,
        "gpu path chosen when ready");
  check(gv::render::chooseSkinningPath(false, 52) ==
            gv::render::SkinningPath::Cpu,
        "cpu fallback when no gpu");
  check(gv::render::chooseSkinningPath(true, 200) ==
            gv::render::SkinningPath::Cpu,
        "cpu fallback over joint budget");
}

void testSessionDrawListTexture() {
  const char* scene = R"JSON({"format":"3d","version":4,"name":"T",
    "spawn":{"x":0,"y":1,"z":0},"voidY":-10,
    "platforms":[{"x":0,"y":-0.5,"z":0,"w":40,"d":40,"h":1,
                  "color":"#57b34c","texture":"grass"}],
    "objects":[{"x":3,"y":1,"z":0,"sx":2,"sy":2,"sz":2,
                "color":"#dc2626","texture":"wood","rotY":30}]})JSON";
  auto pkg = gv::session::loadPackageScene(
      std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(scene),
          std::strlen(scene)),
      "scene.json");
  check(pkg.ok, "scene loads");
  gv::session::GameSession session;
  check(session.start(pkg, gv::session::CharacterKind::Girl),
        "session starts");
  for (int i = 0; i < 30; i++)
    session.tick(gv::session::ControlState{}, 1.f / 60.f);
  auto dl = session.drawList();
  check(dl.boxes.size() == 2, "draw list 2 boxes");
  bool sawGrass = false, sawWood = false;
  for (auto& b : dl.boxes) {
    sawGrass |= b.texture == "grass";
    sawWood |= b.texture == "wood";
  }
  check(sawGrass && sawWood, "draw list carries declared textures");
  auto mesh = gv::render::buildSceneMesh(gv::render::renderBoxes(dl));
  check(mesh.instanceBatches.size() == 2, "session mesh 2 texture batches");
  check(session.poseBlend() >= 0 && session.poseBlend() <= 1,
        "pose blend in range");
}
void testCpuSkinAppend() {
  // Synthetic 1-joint triangle: remote-player append path.
  gv::render::CharacterMesh mesh;
  mesh.ok = true;
  mesh.joints = 1;
  mesh.vertices = {
      {{0, 0, 0}, {0, 1, 0}, {0, 0}, {0, 0, 0, 0}, {255, 0, 0, 0}},
      {{1, 0, 0}, {0, 1, 0}, {1, 0}, {0, 0, 0, 0}, {255, 0, 0, 0}},
      {{0, 1, 0}, {0, 1, 0}, {0, 1}, {0, 0, 0, 0}, {255, 0, 0, 0}},
  };
  mesh.indices = {0, 1, 2};
  std::array<float, 16> identity{};
  identity[0] = identity[5] = identity[10] = identity[15] = 1.f;
  std::vector<std::array<float, 16>> bones = {identity};
  std::vector<gv::render::SceneVertex> verts;
  std::vector<std::uint32_t> indices;
  check(gv::render::cpuSkinAppend(
            mesh, bones, gv::render::characterModel({0, 0, 0}, 0.f),
            verts, indices),
        "cpuSkinAppend first copy");
  check(gv::render::cpuSkinAppend(
            mesh, bones, gv::render::characterModel({5, 0, -3}, 0.f),
            verts, indices),
        "cpuSkinAppend second copy");
  check(verts.size() == 6 && indices.size() == 6,
        "appended vertex/index counts");
  check(indices[3] == 3 && indices[4] == 4 && indices[5] == 5,
        "second copy indices offset by vertex base");
  check(near(verts[3].pos[0], 5.f) && near(verts[3].pos[2], -3.f),
        "second copy placed at its model position");
  check(near(verts[5].pos[1], gv::render::kCharacterHeightM),
        "appended copy keeps 1.7m character scale");
  // Bad bone count fails without touching the outputs.
  std::vector<std::array<float, 16>> noBones;
  check(!gv::render::cpuSkinAppend(
            mesh, noBones, gv::render::characterModel({0, 0, 0}, 0.f),
            verts, indices),
        "cpuSkinAppend rejects bad bones");
  check(verts.size() == 6 && indices.size() == 6,
        "failed append leaves outputs untouched");
}
}  // namespace

int main(int argc, char** argv) {
  testTextures();
  testSceneMesh();
  testSessionDrawListTexture();
  testCpuSkinAppend();
  for (int i = 1; i < argc; i++) testCharacter(argv[i]);
  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("scene_render_test: all ok (%d character files)\n", argc - 1);
  return 0;
}
