// VulkanRenderer implementation for builds with GV_ENABLE_VULKAN=OFF.
// Honest stub: reports Unavailable, presents nothing, and the Kotlin
// layer draws its CPU fallback frame. The real implementation is
// vulkan_renderer.cpp; CMake picks exactly one of the two.
#include "vulkan_renderer.hpp"

#include "input_state.hpp"

namespace gv::host {

struct VulkanRenderer::Impl {};

VulkanRenderer::VulkanRenderer() : impl_(new Impl()) {
  state_ = State::Unavailable;
  status_detail_ = "built with GV_ENABLE_VULKAN=OFF";
}
VulkanRenderer::~VulkanRenderer() { delete impl_; }

bool VulkanRenderer::attach(ANativeWindow*) {
  state_ = State::Unavailable;
  status_detail_ = "built with GV_ENABLE_VULKAN=OFF";
  return false;
}
void VulkanRenderer::detach() {}
void VulkanRenderer::resize(int, int) {}
int VulkanRenderer::drawFrame(float, InputState&) {
  return kDrawUnavailable;
}
int VulkanRenderer::drawSceneFrame(const SceneFrame&) {
  return kDrawUnavailable;
}
void VulkanRenderer::setSceneMesh(render::SceneMesh,
                                  std::vector<render::TextureImage>) {}
void VulkanRenderer::clearSceneMesh() { scene_mesh_set_ = false; }
void VulkanRenderer::setCharacter(render::CharacterMesh,
                                  render::TextureImage, bool) {}
float VulkanRenderer::aspectRatio() const { return 16.f / 9.f; }
bool VulkanRenderer::createSceneResources(std::string&) { return false; }
bool VulkanRenderer::uploadSceneMesh(std::string&) { return false; }
bool VulkanRenderer::uploadCharacter(std::string&) { return false; }
void VulkanRenderer::destroySceneGpuObjects() {}
bool VulkanRenderer::handleDeviceLost(const char*) { return false; }
bool VulkanRenderer::recoverDeviceLost() { return false; }
void VulkanRenderer::teardownDeviceObjects() {}
void VulkanRenderer::ensurePipelineCache() {}
void VulkanRenderer::savePipelineCache() {}
void VulkanRenderer::shutdown() {}
std::string VulkanRenderer::status() const {
  return "Vulkan unavailable: " + status_detail_;
}

}  // namespace gv::host
