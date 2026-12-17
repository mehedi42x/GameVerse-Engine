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
void VulkanRenderer::shutdown() {}
std::string VulkanRenderer::status() const {
  return "Vulkan unavailable: " + status_detail_;
}

}  // namespace gv::host
