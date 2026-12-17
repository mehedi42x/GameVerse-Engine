// Vulkan renderer implementation. See vulkan_renderer.hpp for scope
// and the honest-fallback contract. Vulkan 1.0 API only (minSdk 24),
// linked against the NDK libvulkan loader stub; on a device without a
// Vulkan driver vkCreateInstance / device enumeration fail and the
// renderer reports Unavailable instead of crashing.
#include "vulkan_renderer.hpp"

#include <android/log.h>
#include <android/native_window.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "host_math.hpp"
#include "input_state.hpp"
#include "shaders.hpp"

#define GV_LOGI(...) \
  __android_log_print(ANDROID_LOG_INFO, "gv_vulkan", __VA_ARGS__)
#define GV_LOGE(...) \
  __android_log_print(ANDROID_LOG_ERROR, "gv_vulkan", __VA_ARGS__)

namespace gv::host {
namespace {

constexpr int kFramesInFlight = 2;

struct Vertex {
  float position[3];
  float color[3];
};

// Triangle: GameVerse violet/teal/white. Quad: teal gradient. Colours
// match the Compose theme (Theme.kt) so the host looks like GameVerse.
constexpr Vertex kVertices[] = {
    // 3D triangle (indices 0..2, drawn non-indexed)
    {{0.0f, 0.85f, 0.0f}, {0.49f, 0.36f, 1.0f}},    // #7C5CFF
    {{-0.85f, -0.65f, 0.0f}, {0.0f, 0.76f, 0.66f}}, // #00C2A8
    {{0.85f, -0.65f, 0.0f}, {0.95f, 0.96f, 1.0f}},  // #F2F4FF
    // 2D quad (indices 3..6, drawn indexed)
    {{-0.55f, 0.32f, 0.0f}, {0.0f, 0.76f, 0.66f}},
    {{0.55f, 0.32f, 0.0f}, {0.49f, 0.36f, 1.0f}},
    {{0.55f, -0.32f, 0.0f}, {0.13f, 0.16f, 0.28f}},  // #202A47-ish
    {{-0.55f, -0.32f, 0.0f}, {0.09f, 0.11f, 0.20f}}, // #161D33-ish
};
constexpr std::uint16_t kQuadIndices[] = {3, 4, 5, 3, 5, 6};

struct PushConstants {
  Mat4 mvp;
  float tint[4];
};
static_assert(sizeof(PushConstants) == 80,
              "push constants must match shaders/mvp.vert layout");

const char* resultName(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
      return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED:
      return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_EXTENSION_NOT_PRESENT:
      return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
    case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
    default: return "VkResult(?)";
  }
}

bool hasExtension(const std::vector<VkExtensionProperties>& available,
                  const char* name) {
  for (const auto& ext : available)
    if (std::strcmp(ext.extensionName, name) == 0) return true;
  return false;
}

}  // namespace

struct VulkanRenderer::Impl {
  ANativeWindow* window = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue graphics_queue = VK_NULL_HANDLE;
  VkQueue present_queue = VK_NULL_HANDLE;
  std::uint32_t graphics_family = 0;
  std::uint32_t present_family = 0;
  std::string device_name;

  VkSurfaceKHR surface = VK_NULL_HANDLE;
  VkSwapchainKHR swapchain = VK_NULL_HANDLE;
  VkFormat swapchain_format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{0, 0};
  std::vector<VkImage> images;
  std::vector<VkImageView> image_views;
  VkImage depth_image = VK_NULL_HANDLE;
  VkDeviceMemory depth_memory = VK_NULL_HANDLE;
  VkImageView depth_view = VK_NULL_HANDLE;
  VkFormat depth_format = VK_FORMAT_UNDEFINED;
  std::vector<VkFramebuffer> framebuffers;

  VkRenderPass render_pass = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  std::array<VkCommandBuffer, kFramesInFlight> command_buffers{};
  std::array<VkSemaphore, kFramesInFlight> image_available{};
  // One per swapchain image, not per frame slot: a present may still
  // be waiting on the semaphore after the frame slot is reused.
  std::vector<VkSemaphore> render_finished;
  std::array<VkFence, kFramesInFlight> in_flight{};
  bool frame_sync_ready = false;
  std::size_t frame_index = 0;

  VkBuffer vertex_buffer = VK_NULL_HANDLE;
  VkDeviceMemory vertex_memory = VK_NULL_HANDLE;
  VkBuffer index_buffer = VK_NULL_HANDLE;
  VkDeviceMemory index_memory = VK_NULL_HANDLE;

  int requested_width = 0;
  int requested_height = 0;
  bool swapchain_dirty = false;
};

VulkanRenderer::VulkanRenderer() : impl_(new Impl()) {}
VulkanRenderer::~VulkanRenderer() {
  shutdown();
  delete impl_;
}

namespace {

// Creates a host-visible coherent buffer and uploads `data`. MVP
// simplification (7 vertices / 6 indices): a staging buffer + device-
// local copy is the right pattern once real scene geometry lands.
bool createHostBuffer(VkDevice device, VkPhysicalDevice physical,
                      VkBufferUsageFlags usage, const void* data,
                      VkDeviceSize size, VkBuffer& buffer,
                      VkDeviceMemory& memory, std::string& error) {
  VkBufferCreateInfo buffer_info{};
  buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_info.size = size;
  buffer_info.usage = usage;
  buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkResult r = vkCreateBuffer(device, &buffer_info, nullptr, &buffer);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreateBuffer: ") + resultName(r);
    return false;
  }
  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(device, buffer, &req);
  VkPhysicalDeviceMemoryProperties props{};
  vkGetPhysicalDeviceMemoryProperties(physical, &props);
  std::uint32_t type_index = UINT32_MAX;
  for (std::uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if ((req.memoryTypeBits & (1u << i)) &&
        (props.memoryTypes[i].propertyFlags & want) == want) {
      type_index = i;
      break;
    }
  }
  if (type_index == UINT32_MAX) {
    error = "no host-visible coherent memory type";
    vkDestroyBuffer(device, buffer, nullptr);
    buffer = VK_NULL_HANDLE;
    return false;
  }
  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = type_index;
  r = vkAllocateMemory(device, &alloc, nullptr, &memory);
  if (r != VK_SUCCESS) {
    error = std::string("vkAllocateMemory: ") + resultName(r);
    vkDestroyBuffer(device, buffer, nullptr);
    buffer = VK_NULL_HANDLE;
    return false;
  }
  vkBindBufferMemory(device, buffer, memory, 0);
  void* mapped = nullptr;
  r = vkMapMemory(device, memory, 0, size, 0, &mapped);
  if (r != VK_SUCCESS) {
    error = std::string("vkMapMemory: ") + resultName(r);
    return false;
  }
  std::memcpy(mapped, data, std::size_t(size));
  vkUnmapMemory(device, memory);
  return true;
}

}  // namespace

void VulkanRenderer::destroySwapchainObjects() {
  Impl& im = *impl_;
  if (im.device == VK_NULL_HANDLE) return;
  vkDeviceWaitIdle(im.device);
  for (VkFramebuffer fb : im.framebuffers)
    vkDestroyFramebuffer(im.device, fb, nullptr);
  im.framebuffers.clear();
  for (VkSemaphore sem : im.render_finished)
    vkDestroySemaphore(im.device, sem, nullptr);
  im.render_finished.clear();
  if (im.depth_view != VK_NULL_HANDLE)
    vkDestroyImageView(im.device, im.depth_view, nullptr);
  if (im.depth_image != VK_NULL_HANDLE)
    vkDestroyImage(im.device, im.depth_image, nullptr);
  if (im.depth_memory != VK_NULL_HANDLE)
    vkFreeMemory(im.device, im.depth_memory, nullptr);
  im.depth_view = VK_NULL_HANDLE;
  im.depth_image = VK_NULL_HANDLE;
  im.depth_memory = VK_NULL_HANDLE;
  for (VkImageView view : im.image_views)
    vkDestroyImageView(im.device, view, nullptr);
  im.image_views.clear();
  im.images.clear();
  if (im.swapchain != VK_NULL_HANDLE)
    vkDestroySwapchainKHR(im.device, im.swapchain, nullptr);
  im.swapchain = VK_NULL_HANDLE;
}

bool VulkanRenderer::attach(ANativeWindow* window) {
  if (window == nullptr) {
    state_ = State::Error;
    status_detail_ = "attach called with null window";
    return false;
  }
  detach();  // drop any previous surface/swapchain first
  Impl& im = *impl_;
  ANativeWindow_acquire(window);
  im.window = window;
  im.requested_width = ANativeWindow_getWidth(window);
  im.requested_height = ANativeWindow_getHeight(window);

  std::string error;
  auto fail = [&](State state, const std::string& reason) {
    state_ = state;
    status_detail_ = reason;
    GV_LOGE("attach failed: %s", reason.c_str());
    detach();
    return false;
  };

  // ---- instance + device (kept across attach/detach) ----------------
  if (im.physical == VK_NULL_HANDLE) {
    if (im.instance != VK_NULL_HANDLE) {
      // Earlier attempt created an instance but found no usable
      // device; start over rather than reusing half-initialised state.
      vkDestroyInstance(im.instance, nullptr);
      im.instance = VK_NULL_HANDLE;
    }
    std::uint32_t ext_count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateInstanceExtensionProperties(nullptr, &ext_count,
                                           exts.data());
    if (!hasExtension(exts, VK_KHR_SURFACE_EXTENSION_NAME) ||
        !hasExtension(exts, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME))
      return fail(State::Unavailable,
                  "Vulkan surface extensions not present on this device");
    const char* enabled[] = {VK_KHR_SURFACE_EXTENSION_NAME,
                             VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "GameVerse";
    app.applicationVersion = VK_MAKE_VERSION(0, 2, 0);
    app.pEngineName = "GameVerse Native Host";
    app.engineVersion = VK_MAKE_VERSION(0, 2, 0);
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    info.enabledExtensionCount = 2;
    info.ppEnabledExtensionNames = enabled;
    // Validation layers are intentionally not enabled: they are not
    // shipped in release builds and enabling a missing layer fails
    // instance creation. Enable via a debug build when needed.
    VkResult r = vkCreateInstance(&info, nullptr, &im.instance);
    if (r != VK_SUCCESS)
      return fail(State::Unavailable,
                  std::string("vkCreateInstance: ") + resultName(r) +
                      " (no Vulkan driver?)");

    std::uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(im.instance, &device_count, nullptr);
    if (device_count == 0)
      return fail(State::Unavailable, "no Vulkan physical devices");
    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(im.instance, &device_count, devices.data());

    // Pick the first device with a graphics queue and the swapchain
    // extension; present support is verified once the surface exists,
    // and re-checked per queue family below. Prefer discrete GPUs.
    VkPhysicalDevice best = VK_NULL_HANDLE;
    int best_score = -1;
    std::uint32_t best_graphics = 0;
    for (VkPhysicalDevice candidate : devices) {
      std::uint32_t q_count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &q_count,
                                               nullptr);
      std::vector<VkQueueFamilyProperties> families(q_count);
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &q_count,
                                               families.data());
      int graphics = -1;
      for (std::uint32_t i = 0; i < q_count; ++i)
        if (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
          graphics = int(i);
          break;
        }
      if (graphics < 0) continue;
      std::uint32_t dev_ext_count = 0;
      vkEnumerateDeviceExtensionProperties(candidate, nullptr,
                                           &dev_ext_count, nullptr);
      std::vector<VkExtensionProperties> dev_exts(dev_ext_count);
      vkEnumerateDeviceExtensionProperties(candidate, nullptr,
                                           &dev_ext_count, dev_exts.data());
      if (!hasExtension(dev_exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME))
        continue;
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(candidate, &props);
      int score =
          props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2
          : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
              ? 1
              : 0;
      if (score > best_score) {
        best = candidate;
        best_score = score;
        best_graphics = std::uint32_t(graphics);
        im.device_name = props.deviceName;
      }
    }
    if (best == VK_NULL_HANDLE)
      return fail(State::Unavailable,
                  "no Vulkan device with graphics queue + swapchain");
    im.physical = best;
    im.graphics_family = best_graphics;
    im.present_family = best_graphics;  // refined after surface creation
  }

  // ---- surface -------------------------------------------------------
  if (im.surface == VK_NULL_HANDLE) {
    VkAndroidSurfaceCreateInfoKHR surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
    surface_info.window = im.window;
    VkResult r = vkCreateAndroidSurfaceKHR(im.instance, &surface_info,
                                           nullptr, &im.surface);
    if (r != VK_SUCCESS)
      return fail(State::Error,
                  std::string("vkCreateAndroidSurfaceKHR: ") +
                      resultName(r));
  }

  // ---- logical device (needs present-family knowledge) ---------------
  if (im.device == VK_NULL_HANDLE) {
    std::uint32_t q_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(im.physical, &q_count,
                                             nullptr);
    int present = -1;
    for (std::uint32_t i = 0; i < q_count; ++i) {
      VkBool32 supported = VK_FALSE;
      vkGetPhysicalDeviceSurfaceSupportKHR(im.physical, i, im.surface,
                                           &supported);
      if (supported == VK_TRUE) {
        present = int(i);
        if (i == im.graphics_family) break;  // prefer unified queue
      }
    }
    if (present < 0)
      return fail(State::Unavailable,
                  "no queue family can present to the Android surface");
    im.present_family = std::uint32_t(present);

    const float priority = 1.0f;
    std::array<VkDeviceQueueCreateInfo, 2> queue_infos{};
    std::uint32_t queue_info_count = 0;
    auto add_queue = [&](std::uint32_t family) {
      VkDeviceQueueCreateInfo& qi = queue_infos[queue_info_count++];
      qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      qi.queueFamilyIndex = family;
      qi.queueCount = 1;
      qi.pQueuePriorities = &priority;
    };
    add_queue(im.graphics_family);
    if (im.present_family != im.graphics_family)
      add_queue(im.present_family);

    const char* device_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = queue_info_count;
    device_info.pQueueCreateInfos = queue_infos.data();
    device_info.enabledExtensionCount = 1;
    device_info.ppEnabledExtensionNames = device_exts;
    VkResult r =
        vkCreateDevice(im.physical, &device_info, nullptr, &im.device);
    if (r != VK_SUCCESS)
      return fail(State::Error,
                  std::string("vkCreateDevice: ") + resultName(r));
    vkGetDeviceQueue(im.device, im.graphics_family, 0, &im.graphics_queue);
    vkGetDeviceQueue(im.device, im.present_family, 0, &im.present_queue);
  }

  if (im.depth_format == VK_FORMAT_UNDEFINED) {
    // Depth format: first supported of the usual candidates.
    for (VkFormat candidate :
         {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT,
          VK_FORMAT_D16_UNORM}) {
      VkFormatProperties props{};
      vkGetPhysicalDeviceFormatProperties(im.physical, candidate, &props);
      if (props.optimalTilingFeatures &
          VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
        im.depth_format = candidate;
        break;
      }
    }
    if (im.depth_format == VK_FORMAT_UNDEFINED)
      return fail(State::Unavailable, "no depth attachment format");
  }

  // ---- swapchain + dependents ----------------------------------------
  // (Re)created here and whenever drawFrame sees resize/out-of-date.
  // Implemented as a lambda capturing this/im/error so drawFrame can
  // reuse it through recreateSwapchain() below via a member flag --
  // see the note there. For attach, run it once directly.
  if (!createSwapchain(error)) return fail(State::Error, error);
  if (!createPipeline(error)) return fail(State::Error, error);
  if (!createBuffers(error)) return fail(State::Error, error);
  if (!createFrameSync(error)) return fail(State::Error, error);

  state_ = State::Ready;
  status_detail_.clear();
  GV_LOGI("Vulkan ready: %s %ux%u", im.device_name.c_str(),
          im.extent.width, im.extent.height);
  return true;
}

void VulkanRenderer::detach() {
  Impl& im = *impl_;
  if (im.device != VK_NULL_HANDLE) {
    destroySwapchainObjects();
    if (im.surface != VK_NULL_HANDLE) {
      vkDestroySurfaceKHR(im.instance, im.surface, nullptr);
      im.surface = VK_NULL_HANDLE;
    }
  } else if (im.surface != VK_NULL_HANDLE && im.instance != VK_NULL_HANDLE) {
    vkDestroySurfaceKHR(im.instance, im.surface, nullptr);
    im.surface = VK_NULL_HANDLE;
  }
  if (im.window != nullptr) {
    ANativeWindow_release(im.window);
    im.window = nullptr;
  }
  if (state_ == State::Ready) state_ = State::Uninitialized;
}

void VulkanRenderer::resize(int width, int height) {
  Impl& im = *impl_;
  if (width > 0 && height > 0 &&
      (width != im.requested_width || height != im.requested_height)) {
    im.requested_width = width;
    im.requested_height = height;
    im.swapchain_dirty = true;
  }
}

void VulkanRenderer::shutdown() {
  Impl& im = *impl_;
  detach();
  if (im.device != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(im.device);
    for (int i = 0; i < kFramesInFlight; ++i) {
      if (im.image_available[i] != VK_NULL_HANDLE)
        vkDestroySemaphore(im.device, im.image_available[i], nullptr);
      if (im.in_flight[i] != VK_NULL_HANDLE)
        vkDestroyFence(im.device, im.in_flight[i], nullptr);
      im.image_available[i] = VK_NULL_HANDLE;
      im.in_flight[i] = VK_NULL_HANDLE;
    }
    if (im.command_pool != VK_NULL_HANDLE)
      vkDestroyCommandPool(im.device, im.command_pool, nullptr);
    if (im.pipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(im.device, im.pipeline, nullptr);
    if (im.pipeline_layout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(im.device, im.pipeline_layout, nullptr);
    if (im.render_pass != VK_NULL_HANDLE)
      vkDestroyRenderPass(im.device, im.render_pass, nullptr);
    if (im.vertex_buffer != VK_NULL_HANDLE)
      vkDestroyBuffer(im.device, im.vertex_buffer, nullptr);
    if (im.vertex_memory != VK_NULL_HANDLE)
      vkFreeMemory(im.device, im.vertex_memory, nullptr);
    if (im.index_buffer != VK_NULL_HANDLE)
      vkDestroyBuffer(im.device, im.index_buffer, nullptr);
    if (im.index_memory != VK_NULL_HANDLE)
      vkFreeMemory(im.device, im.index_memory, nullptr);
    im.command_pool = VK_NULL_HANDLE;
    im.frame_sync_ready = false;
    im.pipeline = VK_NULL_HANDLE;
    im.pipeline_layout = VK_NULL_HANDLE;
    im.render_pass = VK_NULL_HANDLE;
    im.vertex_buffer = VK_NULL_HANDLE;
    im.vertex_memory = VK_NULL_HANDLE;
    im.index_buffer = VK_NULL_HANDLE;
    im.index_memory = VK_NULL_HANDLE;
    vkDestroyDevice(im.device, nullptr);
    im.device = VK_NULL_HANDLE;
    im.graphics_queue = VK_NULL_HANDLE;
    im.present_queue = VK_NULL_HANDLE;
  }
  if (im.instance != VK_NULL_HANDLE) {
    vkDestroyInstance(im.instance, nullptr);
    im.instance = VK_NULL_HANDLE;
    im.physical = VK_NULL_HANDLE;
  }
  state_ = State::Uninitialized;
  status_detail_.clear();
}

std::string VulkanRenderer::status() const {
  const Impl& im = *impl_;
  switch (state_) {
    case State::Ready:
      return "Vulkan ready: " + im.device_name + " " +
             std::to_string(im.extent.width) + "x" +
             std::to_string(im.extent.height) + ", frames " +
             std::to_string(presented_frames_);
    case State::Unavailable:
      return "Vulkan unavailable: " + status_detail_;
    case State::Error:
      return "Vulkan error: " + status_detail_;
    case State::Uninitialized:
    default:
      return status_detail_.empty() ? "Vulkan not initialised (no surface)"
                                    : status_detail_;
  }
}

bool VulkanRenderer::createSwapchain(std::string& error) {
  Impl& im = *impl_;
  VkSurfaceCapabilitiesKHR caps{};
  VkResult r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(im.physical,
                                                         im.surface, &caps);
  if (r != VK_SUCCESS) {
    error = std::string("surface capabilities: ") + resultName(r);
    return false;
  }
  std::uint32_t format_count = 0;
  vkGetPhysicalDeviceSurfaceFormatsKHR(im.physical, im.surface,
                                       &format_count, nullptr);
  if (format_count == 0) {
    error = "surface reports no formats";
    return false;
  }
  std::vector<VkSurfaceFormatKHR> formats(format_count);
  vkGetPhysicalDeviceSurfaceFormatsKHR(im.physical, im.surface,
                                       &format_count, formats.data());
  VkSurfaceFormatKHR chosen = formats[0];
  for (const auto& f : formats) {
    if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
        f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
      chosen = f;
      break;
    }
    if (f.format == VK_FORMAT_R8G8B8A8_SRGB &&
        f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
      chosen = f;
  }
  if (chosen.format == VK_FORMAT_UNDEFINED)  // any format is acceptable
    chosen.format = VK_FORMAT_B8G8R8A8_UNORM;

  std::uint32_t mode_count = 0;
  vkGetPhysicalDeviceSurfacePresentModesKHR(im.physical, im.surface,
                                            &mode_count, nullptr);
  std::vector<VkPresentModeKHR> modes(mode_count);
  vkGetPhysicalDeviceSurfacePresentModesKHR(im.physical, im.surface,
                                            &mode_count, modes.data());
  VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;  // guaranteed
  for (VkPresentModeKHR mode : modes)
    if (mode == VK_PRESENT_MODE_MAILBOX_KHR)
      present_mode = VK_PRESENT_MODE_MAILBOX_KHR;

  VkExtent2D extent = caps.currentExtent;
  if (extent.width == UINT32_MAX) {  // surface size decided by us
    auto clamp_dim = [](int v, std::uint32_t lo, std::uint32_t hi) {
      std::uint32_t u = v > 0 ? std::uint32_t(v) : lo;
      return std::max(lo, std::min(hi, u));
    };
    extent.width = clamp_dim(im.requested_width, caps.minImageExtent.width,
                             caps.maxImageExtent.width);
    extent.height = clamp_dim(im.requested_height,
                              caps.minImageExtent.height,
                              caps.maxImageExtent.height);
  }
  if (extent.width == 0 || extent.height == 0) {
    error = "surface extent is zero (window not laid out yet)";
    return false;
  }

  // Render pass depends on the colour format. If it changed (rare),
  // the pipeline built on the old pass must go too; drawFrame/attach
  // recreate it because pipeline is null afterwards.
  if (im.render_pass != VK_NULL_HANDLE &&
      im.swapchain_format != chosen.format) {
    vkDeviceWaitIdle(im.device);
    if (im.pipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(im.device, im.pipeline, nullptr);
    if (im.pipeline_layout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(im.device, im.pipeline_layout, nullptr);
    vkDestroyRenderPass(im.device, im.render_pass, nullptr);
    im.pipeline = VK_NULL_HANDLE;
    im.pipeline_layout = VK_NULL_HANDLE;
    im.render_pass = VK_NULL_HANDLE;
  }
  if (im.render_pass == VK_NULL_HANDLE) {
    VkAttachmentDescription attachments[2]{};
    attachments[0].format = chosen.format;
    attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    attachments[1].format = im.depth_format;
    attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[1].finalLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{0,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;
    subpass.pDepthStencilAttachment = &depth_ref;
    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo pass_info{};
    pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    pass_info.attachmentCount = 2;
    pass_info.pAttachments = attachments;
    pass_info.subpassCount = 1;
    pass_info.pSubpasses = &subpass;
    pass_info.dependencyCount = 1;
    pass_info.pDependencies = &dependency;
    r = vkCreateRenderPass(im.device, &pass_info, nullptr, &im.render_pass);
    if (r != VK_SUCCESS) {
      error = std::string("vkCreateRenderPass: ") + resultName(r);
      return false;
    }
  }

  destroySwapchainObjects();

  std::uint32_t image_count = caps.minImageCount + 1;
  if (caps.maxImageCount > 0)
    image_count = std::min(image_count, caps.maxImageCount);
  VkSwapchainCreateInfoKHR swap_info{};
  swap_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
  swap_info.surface = im.surface;
  swap_info.minImageCount = image_count;
  swap_info.imageFormat = chosen.format;
  swap_info.imageColorSpace = chosen.colorSpace;
  swap_info.imageExtent = extent;
  swap_info.imageArrayLayers = 1;
  swap_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  std::uint32_t families[] = {im.graphics_family, im.present_family};
  if (im.graphics_family != im.present_family) {
    swap_info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
    swap_info.queueFamilyIndexCount = 2;
    swap_info.pQueueFamilyIndices = families;
  } else {
    swap_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }
  swap_info.preTransform = caps.currentTransform;
  swap_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  swap_info.presentMode = present_mode;
  swap_info.clipped = VK_TRUE;
  swap_info.oldSwapchain = VK_NULL_HANDLE;  // old one destroyed above
  r = vkCreateSwapchainKHR(im.device, &swap_info, nullptr, &im.swapchain);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreateSwapchainKHR: ") + resultName(r);
    return false;
  }
  im.swapchain_format = chosen.format;
  im.extent = extent;

  std::uint32_t actual_count = 0;
  vkGetSwapchainImagesKHR(im.device, im.swapchain, &actual_count, nullptr);
  im.images.resize(actual_count);
  vkGetSwapchainImagesKHR(im.device, im.swapchain, &actual_count,
                          im.images.data());
  im.image_views.resize(actual_count);
  for (std::uint32_t i = 0; i < actual_count; ++i) {
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = im.images[i];
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = chosen.format;
    view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_info.subresourceRange.levelCount = 1;
    view_info.subresourceRange.layerCount = 1;
    r = vkCreateImageView(im.device, &view_info, nullptr,
                          &im.image_views[i]);
    if (r != VK_SUCCESS) {
      error = std::string("vkCreateImageView: ") + resultName(r);
      destroySwapchainObjects();
      return false;
    }
  }

  // Depth image (device-local).
  VkImageCreateInfo depth_info{};
  depth_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  depth_info.imageType = VK_IMAGE_TYPE_2D;
  depth_info.extent = {extent.width, extent.height, 1};
  depth_info.mipLevels = 1;
  depth_info.arrayLayers = 1;
  depth_info.format = im.depth_format;
  depth_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  depth_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  depth_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  depth_info.samples = VK_SAMPLE_COUNT_1_BIT;
  depth_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  r = vkCreateImage(im.device, &depth_info, nullptr, &im.depth_image);
  if (r != VK_SUCCESS) {
    error = std::string("depth vkCreateImage: ") + resultName(r);
    destroySwapchainObjects();
    return false;
  }
  VkMemoryRequirements depth_req{};
  vkGetImageMemoryRequirements(im.device, im.depth_image, &depth_req);
  VkPhysicalDeviceMemoryProperties mem_props{};
  vkGetPhysicalDeviceMemoryProperties(im.physical, &mem_props);
  std::uint32_t depth_type = UINT32_MAX;
  for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
    if ((depth_req.memoryTypeBits & (1u << i)) &&
        (mem_props.memoryTypes[i].propertyFlags &
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
      depth_type = i;
      break;
    }
  }
  if (depth_type == UINT32_MAX) {
    error = "no device-local memory for depth buffer";
    destroySwapchainObjects();
    return false;
  }
  VkMemoryAllocateInfo depth_alloc{};
  depth_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  depth_alloc.allocationSize = depth_req.size;
  depth_alloc.memoryTypeIndex = depth_type;
  r = vkAllocateMemory(im.device, &depth_alloc, nullptr, &im.depth_memory);
  if (r != VK_SUCCESS) {
    error = std::string("depth vkAllocateMemory: ") + resultName(r);
    destroySwapchainObjects();
    return false;
  }
  vkBindImageMemory(im.device, im.depth_image, im.depth_memory, 0);
  VkImageViewCreateInfo depth_view_info{};
  depth_view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  depth_view_info.image = im.depth_image;
  depth_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  depth_view_info.format = im.depth_format;
  depth_view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
  depth_view_info.subresourceRange.levelCount = 1;
  depth_view_info.subresourceRange.layerCount = 1;
  r = vkCreateImageView(im.device, &depth_view_info, nullptr,
                        &im.depth_view);
  if (r != VK_SUCCESS) {
    error = std::string("depth vkCreateImageView: ") + resultName(r);
    destroySwapchainObjects();
    return false;
  }

  im.render_finished.resize(actual_count);
  for (std::uint32_t i = 0; i < actual_count; ++i) {
    VkSemaphoreCreateInfo sem_info{};
    sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    r = vkCreateSemaphore(im.device, &sem_info, nullptr,
                          &im.render_finished[i]);
    if (r != VK_SUCCESS) {
      error = std::string("vkCreateSemaphore: ") + resultName(r);
      destroySwapchainObjects();
      return false;
    }
  }
  im.framebuffers.resize(actual_count);
  for (std::uint32_t i = 0; i < actual_count; ++i) {
    VkImageView attachments[] = {im.image_views[i], im.depth_view};
    VkFramebufferCreateInfo fb_info{};
    fb_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fb_info.renderPass = im.render_pass;
    fb_info.attachmentCount = 2;
    fb_info.pAttachments = attachments;
    fb_info.width = extent.width;
    fb_info.height = extent.height;
    fb_info.layers = 1;
    r = vkCreateFramebuffer(im.device, &fb_info, nullptr,
                            &im.framebuffers[i]);
    if (r != VK_SUCCESS) {
      error = std::string("vkCreateFramebuffer: ") + resultName(r);
      destroySwapchainObjects();
      return false;
    }
  }
  im.swapchain_dirty = false;
  return true;
}

bool VulkanRenderer::createPipeline(std::string& error) {
  Impl& im = *impl_;
  if (im.pipeline != VK_NULL_HANDLE) return true;

  auto make_module = [&](const std::uint32_t* words, std::size_t bytes,
                         VkShaderModule& module) {
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = bytes;
    info.pCode = words;
    VkResult r = vkCreateShaderModule(im.device, &info, nullptr, &module);
    if (r != VK_SUCCESS)
      error = std::string("vkCreateShaderModule: ") + resultName(r);
    return r == VK_SUCCESS;
  };
  VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
  if (!make_module(kMvpVertexSpirv, sizeof(kMvpVertexSpirv), vert))
    return false;
  if (!make_module(kMvpFragmentSpirv, sizeof(kMvpFragmentSpirv), frag)) {
    vkDestroyShaderModule(im.device, vert, nullptr);
    return false;
  }

  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vert;
  stages[0].pName = "main";
  stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = frag;
  stages[1].pName = "main";

  VkVertexInputBindingDescription binding{};
  binding.binding = 0;
  binding.stride = sizeof(Vertex);
  binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
  VkVertexInputAttributeDescription attributes[2]{};
  attributes[0].location = 0;
  attributes[0].binding = 0;
  attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
  attributes[0].offset = 0;
  attributes[1].location = 1;
  attributes[1].binding = 0;
  attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
  attributes[1].offset = sizeof(float) * 3;
  VkPipelineVertexInputStateCreateInfo vertex_input{};
  vertex_input.sType =
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  vertex_input.vertexBindingDescriptionCount = 1;
  vertex_input.pVertexBindingDescriptions = &binding;
  vertex_input.vertexAttributeDescriptionCount = 2;
  vertex_input.pVertexAttributeDescriptions = attributes;

  VkPipelineInputAssemblyStateCreateInfo assembly{};
  assembly.sType =
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

  VkPipelineViewportStateCreateInfo viewport_state{};
  viewport_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  viewport_state.viewportCount = 1;
  viewport_state.scissorCount = 1;  // both dynamic, set per frame

  VkPipelineRasterizationStateCreateInfo raster{};
  raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_NONE;  // MVP shapes are double-sided
  raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  raster.lineWidth = 1.0f;

  VkPipelineMultisampleStateCreateInfo multisample{};
  multisample.sType =
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

  VkPipelineDepthStencilStateCreateInfo depth_state{};
  depth_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  depth_state.depthTestEnable = VK_TRUE;
  depth_state.depthWriteEnable = VK_TRUE;
  depth_state.depthCompareOp = VK_COMPARE_OP_LESS;

  VkPipelineColorBlendAttachmentState blend_attachment{};
  blend_attachment.colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blend{};
  blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  blend.attachmentCount = 1;
  blend.pAttachments = &blend_attachment;

  VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                     VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{};
  dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dynamic.dynamicStateCount = 2;
  dynamic.pDynamicStates = dynamic_states;

  VkPushConstantRange push_range{};
  push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
  push_range.offset = 0;
  push_range.size = sizeof(PushConstants);
  VkPipelineLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.pushConstantRangeCount = 1;
  layout_info.pPushConstantRanges = &push_range;
  VkResult r = VK_SUCCESS;
  if (im.pipeline_layout == VK_NULL_HANDLE)
    r = vkCreatePipelineLayout(im.device, &layout_info, nullptr,
                               &im.pipeline_layout);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreatePipelineLayout: ") + resultName(r);
    vkDestroyShaderModule(im.device, vert, nullptr);
    vkDestroyShaderModule(im.device, frag, nullptr);
    return false;
  }

  VkGraphicsPipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  pipeline_info.stageCount = 2;
  pipeline_info.pStages = stages;
  pipeline_info.pVertexInputState = &vertex_input;
  pipeline_info.pInputAssemblyState = &assembly;
  pipeline_info.pViewportState = &viewport_state;
  pipeline_info.pRasterizationState = &raster;
  pipeline_info.pMultisampleState = &multisample;
  pipeline_info.pDepthStencilState = &depth_state;
  pipeline_info.pColorBlendState = &blend;
  pipeline_info.pDynamicState = &dynamic;
  pipeline_info.layout = im.pipeline_layout;
  pipeline_info.renderPass = im.render_pass;
  pipeline_info.subpass = 0;
  r = vkCreateGraphicsPipelines(im.device, VK_NULL_HANDLE, 1,
                                &pipeline_info, nullptr, &im.pipeline);
  vkDestroyShaderModule(im.device, vert, nullptr);
  vkDestroyShaderModule(im.device, frag, nullptr);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreateGraphicsPipelines: ") + resultName(r);
    return false;
  }
  return true;
}

bool VulkanRenderer::createBuffers(std::string& error) {
  Impl& im = *impl_;
  if (im.vertex_buffer == VK_NULL_HANDLE &&
      !createHostBuffer(im.device, im.physical,
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kVertices,
                        sizeof(kVertices), im.vertex_buffer,
                        im.vertex_memory, error))
    return false;
  if (im.index_buffer == VK_NULL_HANDLE &&
      !createHostBuffer(im.device, im.physical,
                        VK_BUFFER_USAGE_INDEX_BUFFER_BIT, kQuadIndices,
                        sizeof(kQuadIndices), im.index_buffer,
                        im.index_memory, error))
    return false;
  return true;
}

bool VulkanRenderer::createFrameSync(std::string& error) {
  Impl& im = *impl_;
  if (im.frame_sync_ready) return true;
  if (im.command_pool != VK_NULL_HANDLE) {
    // Previous attempt failed part-way; start clean.
    vkDestroyCommandPool(im.device, im.command_pool, nullptr);
    im.command_pool = VK_NULL_HANDLE;
  }
  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_info.queueFamilyIndex = im.graphics_family;
  VkResult r =
      vkCreateCommandPool(im.device, &pool_info, nullptr, &im.command_pool);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreateCommandPool: ") + resultName(r);
    return false;
  }
  VkCommandBufferAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc.commandPool = im.command_pool;
  alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc.commandBufferCount = kFramesInFlight;
  r = vkAllocateCommandBuffers(im.device, &alloc, im.command_buffers.data());
  if (r != VK_SUCCESS) {
    error = std::string("vkAllocateCommandBuffers: ") + resultName(r);
    return false;
  }
  VkSemaphoreCreateInfo sem_info{};
  sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;  // first wait passes
  for (int i = 0; i < kFramesInFlight; ++i) {
    if (vkCreateSemaphore(im.device, &sem_info, nullptr,
                          &im.image_available[i]) != VK_SUCCESS ||
        vkCreateFence(im.device, &fence_info, nullptr, &im.in_flight[i]) !=
            VK_SUCCESS) {
      error = "frame sync object creation failed";
      return false;
    }
  }
  im.frame_sync_ready = true;
  return true;
}

int VulkanRenderer::drawFrame(float dt_seconds, InputState& input) {
  Impl& im = *impl_;
  if (state_ == State::Unavailable) return kDrawUnavailable;
  if (state_ == State::Error && im.swapchain_dirty &&
      im.device != VK_NULL_HANDLE && im.surface != VK_NULL_HANDLE) {
    // A resize after a transient failure (e.g. zero extent while the
    // window was minimised) gets one recreate attempt per frame.
    std::string error;
    if (createSwapchain(error) &&
        (im.pipeline != VK_NULL_HANDLE || createPipeline(error))) {
      state_ = State::Ready;
      status_detail_.clear();
    } else {
      status_detail_ = "swapchain recreate: " + error;
      return kDrawError;
    }
  }
  if (state_ != State::Ready || im.swapchain == VK_NULL_HANDLE)
    return state_ == State::Error ? kDrawError : kDrawNotReady;

  if (!std::isfinite(dt_seconds) || dt_seconds < 0.f) dt_seconds = 0.f;
  dt_seconds = std::min(dt_seconds, 0.1f);  // tab-switch / hitch clamp
  time_seconds_ += dt_seconds;

  // Input -> scene: drag orbits the triangle, stick/dpad move the quad.
  InputSnapshot snap = input.snapshot();
  yaw_ += snap.drag_dx * 4.0f;
  pitch_ = std::clamp(pitch_ + snap.drag_dy * 4.0f, -1.2f, 1.2f);
  float move_x = snap.axes[int(PadAxis::LeftX)] +
                 snap.axes[int(PadAxis::HatX)];
  float move_y = snap.axes[int(PadAxis::LeftY)] +
                 snap.axes[int(PadAxis::HatY)];
  if (snap.buttons & std::uint32_t(PadButton::DpadLeft)) move_x -= 1.f;
  if (snap.buttons & std::uint32_t(PadButton::DpadRight)) move_x += 1.f;
  if (snap.buttons & std::uint32_t(PadButton::DpadUp)) move_y -= 1.f;
  if (snap.buttons & std::uint32_t(PadButton::DpadDown)) move_y += 1.f;
  quad_x_ = std::clamp(quad_x_ + move_x * dt_seconds * 1.6f, -1.2f, 1.2f);
  quad_y_ = std::clamp(quad_y_ - move_y * dt_seconds * 1.6f, -0.6f, 0.6f);

  if (im.swapchain_dirty) {
    std::string error;
    if (!createSwapchain(error) ||
        (im.pipeline == VK_NULL_HANDLE && !createPipeline(error))) {
      state_ = State::Error;
      status_detail_ = "swapchain recreate: " + error;
      return kDrawError;
    }
  }

  const std::size_t frame = im.frame_index;
  vkWaitForFences(im.device, 1, &im.in_flight[frame], VK_TRUE, UINT64_MAX);

  std::uint32_t image_index = 0;
  VkResult r = vkAcquireNextImageKHR(im.device, im.swapchain, UINT64_MAX,
                                     im.image_available[frame],
                                     VK_NULL_HANDLE, &image_index);
  if (r == VK_ERROR_OUT_OF_DATE_KHR) {
    im.swapchain_dirty = true;
    return kDrawNotReady;  // recreated at the top of the next frame
  }
  if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
    state_ = State::Error;
    status_detail_ =
        std::string("vkAcquireNextImageKHR: ") + resultName(r);
    return kDrawError;
  }
  if (r == VK_SUBOPTIMAL_KHR) im.swapchain_dirty = true;

  vkResetFences(im.device, 1, &im.in_flight[frame]);
  VkCommandBuffer cmd = im.command_buffers[frame];
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(cmd, &begin);

  // Clear to the GameVerse background (#0B1020) so the host matches
  // the shell even before scene content loads.
  VkClearValue clears[2]{};
  clears[0].color = {{0.043f, 0.063f, 0.125f, 1.0f}};
  clears[1].depthStencil = {1.0f, 0};
  VkRenderPassBeginInfo pass_begin{};
  pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  pass_begin.renderPass = im.render_pass;
  pass_begin.framebuffer = im.framebuffers[image_index];
  pass_begin.renderArea.extent = im.extent;
  pass_begin.clearValueCount = 2;
  pass_begin.pClearValues = clears;
  vkCmdBeginRenderPass(cmd, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, im.pipeline);
  VkViewport viewport{0.f, 0.f, float(im.extent.width),
                      float(im.extent.height), 0.f, 1.f};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor{{0, 0}, im.extent};
  vkCmdSetScissor(cmd, 0, 1, &scissor);
  VkDeviceSize vertex_offset = 0;
  vkCmdBindVertexBuffers(cmd, 0, 1, &im.vertex_buffer, &vertex_offset);
  vkCmdBindIndexBuffer(cmd, im.index_buffer, 0, VK_INDEX_TYPE_UINT16);

  const float aspect = im.extent.height > 0
                           ? float(im.extent.width) / float(im.extent.height)
                           : 16.f / 9.f;
  // 3D triangle: perspective MVP, slow auto-rotation + drag orbit.
  PushConstants push{};
  push.mvp = multiply(
      perspective(1.0471976f, aspect, 0.1f, 100.f),
      multiply(translate(-0.75f, 0.15f, -3.2f),
               multiply(rotateX(pitch_ + 0.25f * std::sin(time_seconds_)),
                        rotateY(yaw_ + time_seconds_ * 0.7f))));
  push.tint[0] = push.tint[1] = push.tint[2] = push.tint[3] = 1.0f;
  vkCmdPushConstants(cmd, im.pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                     sizeof(PushConstants), &push);
  vkCmdDraw(cmd, 3, 1, 0, 0);

  // 2D quad: orthographic MVP (aspect-correct), gamepad-movable,
  // gentle pulse so a frozen frame is obvious during device testing.
  const float pulse = 1.0f + 0.05f * std::sin(time_seconds_ * 2.0f);
  push.mvp = multiply(
      ortho(-aspect, aspect, -1.f, 1.f, 0.1f, 10.f),
      multiply(translate(0.85f + quad_x_, -0.35f + quad_y_, -1.f),
               multiply(rotateZ(0.12f * std::sin(time_seconds_)),
                        scale(pulse, pulse, 1.f))));
  vkCmdPushConstants(cmd, im.pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                     sizeof(PushConstants), &push);
  vkCmdDrawIndexed(cmd, 6, 1, 0, 0, 0);

  vkCmdEndRenderPass(cmd);
  vkEndCommandBuffer(cmd);

  VkPipelineStageFlags wait_stage =
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.waitSemaphoreCount = 1;
  submit.pWaitSemaphores = &im.image_available[frame];
  submit.pWaitDstStageMask = &wait_stage;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  submit.signalSemaphoreCount = 1;
  submit.pSignalSemaphores = &im.render_finished[image_index];
  r = vkQueueSubmit(im.graphics_queue, 1, &submit, im.in_flight[frame]);
  if (r != VK_SUCCESS) {
    state_ = State::Error;
    status_detail_ = std::string("vkQueueSubmit: ") + resultName(r);
    return kDrawError;
  }

  VkPresentInfoKHR present{};
  present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  present.waitSemaphoreCount = 1;
  present.pWaitSemaphores = &im.render_finished[image_index];
  present.swapchainCount = 1;
  present.pSwapchains = &im.swapchain;
  present.pImageIndices = &image_index;
  r = vkQueuePresentKHR(im.present_queue, &present);
  if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
    im.swapchain_dirty = true;
  } else if (r != VK_SUCCESS) {
    state_ = State::Error;
    status_detail_ = std::string("vkQueuePresentKHR: ") + resultName(r);
    return kDrawError;
  }

  im.frame_index = (frame + 1) % kFramesInFlight;
  ++presented_frames_;
  return kDrawOk;
}

}  // namespace gv::host
