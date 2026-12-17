#pragma once
// Vulkan surface path for desktop windows, without linking Vulkan or
// including vulkan.h: the renderer passes its VkInstance and
// vkGetInstanceProcAddr; we pick the right instance extensions and
// vkCreate*SurfaceKHR call for the window's native handle. Create-info
// structs mirror the Vulkan ABI (sType values are spec constants).
#include <cstdint>
#include <string>
#include <vector>

#include "gv/desktop/window.hpp"
#include "gv/runtime/core.hpp"

namespace gv::desktop {

// Instance extensions the renderer must enable for this window kind,
// always including VK_KHR_surface. Empty for NativeWindowKind::None.
std::vector<const char*> requiredVulkanInstanceExtensions(
    NativeWindowKind kind);

using VkGetInstanceProcAddrFn = void* (*)(void* instance, const char* name);

// Create a VkSurfaceKHR (returned as void*) for `handle` on `instance`.
// Fails closed with a reason: unknown kind, missing entry point, or a
// non-zero VkResult from the driver.
runtime::Result<void*> createVulkanSurface(void* instance,
                                           VkGetInstanceProcAddrFn getProc,
                                           NativeWindowHandle handle);

}  // namespace gv::desktop
