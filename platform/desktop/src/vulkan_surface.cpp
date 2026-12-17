#include "gv/desktop/vulkan_surface.hpp"

namespace gv::desktop {
namespace {
// VkStructureType values from the Vulkan specification.
constexpr std::uint32_t kSTypeXlibSurface = 1000004000;
constexpr std::uint32_t kSTypeXcbSurface = 1000005000;
constexpr std::uint32_t kSTypeWaylandSurface = 1000006000;
constexpr std::uint32_t kSTypeWin32Surface = 1000009000;
constexpr std::uint32_t kSTypeMetalSurface = 1000217000;

struct SurfaceCreateInfo {
  std::uint32_t sType;
  const void* pNext = nullptr;
  std::uint32_t flags = 0;
  void* a = nullptr;              // display / hinstance / layer
  std::uintptr_t b = 0;           // window / hwnd / surface
};
using CreateSurfaceFn = int (*)(void* instance, const SurfaceCreateInfo* info,
                                const void* allocator, void** surface);

runtime::Result<void*> create(void* instance, VkGetInstanceProcAddrFn getProc,
                              const char* fnName, SurfaceCreateInfo info) {
  if (!instance || !getProc)
    return runtime::Error::make(runtime::ErrorCode::InvalidArgument,
                                "null VkInstance or proc-addr loader");
  auto fn = reinterpret_cast<CreateSurfaceFn>(getProc(instance, fnName));
  if (!fn)
    return runtime::Error::make(
        runtime::ErrorCode::Unavailable,
        std::string(fnName) + " not present (extension not enabled?)");
  void* surface = nullptr;
  int result = fn(instance, &info, nullptr, &surface);
  if (result != 0 || !surface)
    return runtime::Error::make(runtime::ErrorCode::Unavailable,
                                std::string(fnName) + " failed, VkResult=" +
                                    std::to_string(result));
  return surface;
}
}  // namespace

std::vector<const char*> requiredVulkanInstanceExtensions(
    NativeWindowKind kind) {
  switch (kind) {
    case NativeWindowKind::X11:
      return {"VK_KHR_surface", "VK_KHR_xlib_surface"};
    case NativeWindowKind::Xcb:
      return {"VK_KHR_surface", "VK_KHR_xcb_surface"};
    case NativeWindowKind::Wayland:
      return {"VK_KHR_surface", "VK_KHR_wayland_surface"};
    case NativeWindowKind::Win32:
      return {"VK_KHR_surface", "VK_KHR_win32_surface"};
    case NativeWindowKind::Cocoa:
      return {"VK_KHR_surface", "VK_EXT_metal_surface"};
    case NativeWindowKind::None:
      return {};
  }
  return {};
}

runtime::Result<void*> createVulkanSurface(void* instance,
                                           VkGetInstanceProcAddrFn getProc,
                                           NativeWindowHandle handle) {
  SurfaceCreateInfo info{};
  switch (handle.kind) {
    case NativeWindowKind::X11:
      info = {kSTypeXlibSurface, nullptr, 0, handle.display, handle.window};
      return create(instance, getProc, "vkCreateXlibSurfaceKHR", info);
    case NativeWindowKind::Xcb:
      info = {kSTypeXcbSurface, nullptr, 0, handle.display, handle.window};
      return create(instance, getProc, "vkCreateXcbSurfaceKHR", info);
    case NativeWindowKind::Wayland:
      info = {kSTypeWaylandSurface, nullptr, 0, handle.display, handle.window};
      return create(instance, getProc, "vkCreateWaylandSurfaceKHR", info);
    case NativeWindowKind::Win32:
      info = {kSTypeWin32Surface, nullptr, 0, handle.display, handle.window};
      return create(instance, getProc, "vkCreateWin32SurfaceKHR", info);
    case NativeWindowKind::Cocoa:
      // VkMetalSurfaceCreateInfoEXT: {sType, pNext, flags, pLayer}.
      info = {kSTypeMetalSurface, nullptr, 0,
              reinterpret_cast<void*>(handle.window), 0};
      return create(instance, getProc, "vkCreateMetalSurfaceEXT", info);
    case NativeWindowKind::None:
      return runtime::Error::make(runtime::ErrorCode::Unavailable,
                                  "window has no native handle (headless?)");
  }
  return runtime::Error::make(runtime::ErrorCode::InvalidArgument,
                              "unknown native window kind");
}

}  // namespace gv::desktop
