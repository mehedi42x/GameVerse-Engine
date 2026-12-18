// Vulkan renderer implementation. See vulkan_renderer.hpp for scope
// (textured scene + GPU/CPU-skinned character, MVP fallback scene)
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
#include <map>
#include <vector>

#include "crash_capture.hpp"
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

// Pre-flight device-limit guard for pipeline creation. Handing a
// driver a push-constant block / vertex layout / descriptor layout
// beyond its advertised limits is undefined behaviour -- on strict
// Mali drivers that has meant SIGSEGV inside
// vkCreateGraphicsPipelines instead of a VkResult error. Check the
// advertised limits first and fail cleanly (CPU fallback) instead.
bool pipelineLimitsOk(VkPhysicalDevice physical,
                      std::uint32_t push_bytes,
                      std::uint32_t attr_count, std::uint32_t stride,
                      bool descriptors, std::string& error) {
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(physical, &props);
  const VkPhysicalDeviceLimits& lim = props.limits;
  auto too_big = [&](const char* what, std::uint32_t want,
                     std::uint32_t have) {
    error = std::string(what) + " " + std::to_string(want) +
            " exceeds device limit " + std::to_string(have);
    return false;
  };
  if (push_bytes > lim.maxPushConstantsSize)
    return too_big("push constants", push_bytes,
                   lim.maxPushConstantsSize);
  if (attr_count > lim.maxVertexInputAttributes)
    return too_big("vertex attributes", attr_count,
                   lim.maxVertexInputAttributes);
  if (stride > lim.maxVertexInputBindingStride)
    return too_big("vertex stride", stride,
                   lim.maxVertexInputBindingStride);
  if (lim.maxVertexInputBindings < 1)
    return too_big("vertex bindings", 1, lim.maxVertexInputBindings);
  if (lim.maxViewports < 1)
    return too_big("viewports", 1, lim.maxViewports);
  if (descriptors) {
    if (lim.maxBoundDescriptorSets < 1)
      return too_big("bound descriptor sets", 1,
                     lim.maxBoundDescriptorSets);
    if (lim.maxPerStageDescriptorSampledImages < 1)
      return too_big("sampled images per stage", 1,
                     lim.maxPerStageDescriptorSampledImages);
    if (lim.maxPerStageDescriptorUniformBuffers < 1)
      return too_big("uniform buffers per stage", 1,
                     lim.maxPerStageDescriptorUniformBuffers);
    // Bones UBO is 64 x mat4 = 4096 bytes.
    if (4096u > lim.maxUniformBufferRange)
      return too_big("bones uniform buffer", 4096u,
                     lim.maxUniformBufferRange);
  }
  return true;
}

}  // namespace

struct SceneGpuState;  // defined with the scene path below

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

  // Scene path GPU objects (defined below; owned, freed in
  // destroySceneGpuObjects/shutdown).
  SceneGpuState* scene_gpu = nullptr;
  int scene_dirty_slots = 0;  // slots still holding the old mesh
  std::array<VkDescriptorSet, kFramesInFlight> skinned_sets{};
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
  crash::breadcrumb("renderer attach");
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

  crash::breadcrumb("renderer attach: instance/device");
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
        if (families[i].queueCount > 0 &&
            (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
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

  crash::breadcrumb("renderer attach: surface");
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

  crash::breadcrumb("renderer attach: logical device");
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
  crash::breadcrumb("renderer attach: swapchain");
  if (!createSwapchain(error)) return fail(State::Error, error);
  // NOTE: the MVP pipeline/buffers are deliberately NOT created here.
  // The game scene path never uses them, yet creating them in attach
  // meant a driver crash in vkCreateGraphicsPipelines (Mehedi, M12 /
  // Mali: SIGSEGV at "renderer attach: pipeline") killed the game
  // before the scene pipeline was even attempted. drawFrame()
  // creates them lazily, only for the no-package MVP path, and a
  // failure there falls back to the CPU frame instead of crashing.
  crash::breadcrumb("renderer attach: frame sync");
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

void VulkanRenderer::enterCpuFallback(const std::string& reason) {
  // Pipeline/resource creation failed in a way retrying will not fix
  // (driver rejected our shaders/layout). Release the swapchain and
  // surface so the Kotlin CPU fallback can lockCanvas() without
  // fighting the Vulkan consumer, and report Unavailable so the
  // frame loop draws that fallback instead of an error panel.
  GV_LOGE("entering CPU fallback: %s", reason.c_str());
  detach();
  state_ = State::Unavailable;
  status_detail_ = reason;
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
  destroySceneGpuObjects();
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
    case State::Ready: {
      std::string out = "Vulkan ready: " + im.device_name + " " +
                        std::to_string(im.extent.width) + "x" +
                        std::to_string(im.extent.height) + ", frames " +
                        std::to_string(presented_frames_);
      if (!last_scene_status_.empty()) out += " | " + last_scene_status_;
      return out;
    }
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
  if (mode_count == 0) {
    error = "surface reports no present modes";
    return false;
  }
  std::vector<VkPresentModeKHR> modes(mode_count);
  vkGetPhysicalDeviceSurfacePresentModesKHR(im.physical, im.surface,
                                            &mode_count, modes.data());
  VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;  // guaranteed
  for (VkPresentModeKHR mode : modes)
    if (mode == VK_PRESENT_MODE_MAILBOX_KHR)
      present_mode = VK_PRESENT_MODE_MAILBOX_KHR;

  VkExtent2D extent = caps.currentExtent;
  // Landscape gameplay: Android reports native portrait extent +
  // ROTATE_90 currentTransform. Using that without rotating the
  // projection renders the game portrait inside landscape. Prefer
  // IDENTITY preTransform with the landscape window size; the
  // compositor performs rotation.
  const bool identity_supported =
      (caps.supportedTransforms &
       VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) != 0;
  if (identity_supported && im.requested_width > im.requested_height) {
    extent.width = UINT32_MAX;
  }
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
    // Scene pipelines referenced the old render pass;
    // drawSceneFrame detects the format change and recreates them.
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
  if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
    error = "surface does not support color attachment usage";
    return false;
  }
  swap_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  std::uint32_t families[] = {im.graphics_family, im.present_family};
  if (im.graphics_family != im.present_family) {
    swap_info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
    swap_info.queueFamilyIndexCount = 2;
    swap_info.pQueueFamilyIndices = families;
  } else {
    swap_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }
  swap_info.preTransform = identity_supported
                               ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                               : caps.currentTransform;
  // compositeAlpha must be a bit the surface actually supports;
  // hardcoding OPAQUE is invalid on surfaces without it.
  swap_info.compositeAlpha =
      (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
          ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
      : (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR)
          ? VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
      : (caps.supportedCompositeAlpha &
         VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR)
          ? VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR
      : VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;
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
  depth_view_info.subresourceRange.aspectMask =
      VK_IMAGE_ASPECT_DEPTH_BIT |
      ((im.depth_format == VK_FORMAT_D24_UNORM_S8_UINT ||
        im.depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT)
           ? VK_IMAGE_ASPECT_STENCIL_BIT
           : 0);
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
  if (im.device == VK_NULL_HANDLE || im.render_pass == VK_NULL_HANDLE) {
    error = "pipeline needs device + render pass";
    return false;
  }
  if (!pipelineLimitsOk(im.physical, sizeof(PushConstants), 2,
                        sizeof(Vertex), false, error))
    return false;
  crash::breadcrumb("createPipeline: shader modules");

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

  // Viewport/scissor are dynamic (set per frame), but pViewports /
  // pScissors are still pointed at real values: the spec says they
  // are ignored when dynamic, yet some Mali drivers dereference
  // them during pipeline creation and SIGSEGV on nullptr.
  VkViewport pipeline_viewport{0.f, 0.f, float(im.extent.width ? im.extent.width : 1),
                               float(im.extent.height ? im.extent.height : 1), 0.f, 1.f};
  VkRect2D pipeline_scissor{{0, 0}, im.extent};
  VkPipelineViewportStateCreateInfo viewport_state{};
  viewport_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  viewport_state.viewportCount = 1;
  viewport_state.pViewports = &pipeline_viewport;
  viewport_state.scissorCount = 1;
  viewport_state.pScissors = &pipeline_scissor;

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
  crash::breadcrumb("createPipeline: layout");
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
  // CRITICAL: zero-init leaves basePipelineIndex = 0, but without
  // VK_PIPELINE_CREATE_DERIVATIVE_BIT the spec requires -1
  // (VUID-VkGraphicsPipelineCreateInfo-basePipelineIndex-00725).
  // Strict Mali drivers dereference base index 0 and SIGSEGV inside
  // vkCreateGraphicsPipelines (M12, scene pipeline crash).
  pipeline_info.basePipelineHandle = VK_NULL_HANDLE;
  pipeline_info.basePipelineIndex = -1;
  crash::breadcrumb("createPipeline: vkCreateGraphicsPipelines");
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
    if (createSwapchain(error)) {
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
    if (!createSwapchain(error)) {
      state_ = State::Error;
      status_detail_ = "swapchain recreate: " + error;
      return kDrawError;
    }
  }
  // MVP pipeline/buffers are created lazily here (see attach()):
  // only the no-package host path needs them. A creation failure is
  // a driver/shader rejection -- fall back to the CPU frame.
  if (im.pipeline == VK_NULL_HANDLE || im.vertex_buffer == VK_NULL_HANDLE ||
      im.index_buffer == VK_NULL_HANDLE) {
    std::string error;
    if (!createPipeline(error) || !createBuffers(error)) {
      enterCpuFallback("MVP pipeline: " + error);
      return kDrawUnavailable;
    }
  }

  const std::size_t frame = im.frame_index;
  if (vkWaitForFences(im.device, 1, &im.in_flight[frame], VK_TRUE,
                      1000000000ull) != VK_SUCCESS) {
    status_detail_ = "frame fence timeout (GPU hung?)";
    return kDrawError;
  }

  std::uint32_t image_index = 0;
  VkResult r = vkAcquireNextImageKHR(im.device, im.swapchain, 1000000000ull,
                                     im.image_available[frame],
                                     VK_NULL_HANDLE, &image_index);
  if (r == VK_TIMEOUT) return kDrawNotReady;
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


// ------------------------------------------------------------------
// Textured scene + skinned character path (gv/scene_render.hpp data).
// ------------------------------------------------------------------

namespace {

struct ScenePushConstants {
  render::Mat4 mvp;
  float fog_color[4];
  float cam_pos[4];
  float params[4];  // x=1/fogDist^2 y=cosYaw z=sinYaw w=charFog
};
static_assert(sizeof(ScenePushConstants) == 112,
              "scene push constants must match shaders/scene.vert");

std::uint32_t findMemoryType(VkPhysicalDevice physical,
                             std::uint32_t type_bits,
                             VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties props{};
  vkGetPhysicalDeviceMemoryProperties(physical, &props);
  for (std::uint32_t i = 0; i < props.memoryTypeCount; ++i)
    if ((type_bits & (1u << i)) &&
        (props.memoryTypes[i].propertyFlags & want) == want)
      return i;
  return UINT32_MAX;
}

}  // namespace

struct SceneGpuState {
  struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;       // scene layout
    VkDescriptorSet skinned_set = VK_NULL_HANDLE;  // atlas only
  };
  struct DynamicBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize capacity = 0;
    void* mapped = nullptr;
  };
  VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout skinned_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout scene_pipeline_layout = VK_NULL_HANDLE;
  VkPipelineLayout skinned_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline scene_pipeline = VK_NULL_HANDLE;
  VkPipeline skinned_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkSampler sampler = VK_NULL_HANDLE;
  std::map<std::string, Texture> textures;  // by declared texture key
  Texture atlas;
  bool atlas_uploaded = false;
  // Per frame-slot dynamic buffers: a slot's buffers are only
  // rewritten after that slot's fence has been waited on.
  std::array<DynamicBuffer, kFramesInFlight> scene_vertices;
  std::array<DynamicBuffer, kFramesInFlight> scene_indices;
  std::array<DynamicBuffer, kFramesInFlight> cpu_char_vertices;
  std::array<DynamicBuffer, kFramesInFlight> cpu_char_indices;
  std::array<DynamicBuffer, kFramesInFlight> remote_vertices;
  std::array<DynamicBuffer, kFramesInFlight> remote_indices;
  std::array<DynamicBuffer, kFramesInFlight> bones_ubo;
  DynamicBuffer char_vertices;  // static skinned mesh
  DynamicBuffer char_indices;
  bool char_uploaded = false;
  std::string error;
};

namespace {

bool ensureDynamicBuffer(VkDevice device, VkPhysicalDevice physical,
                         VkBufferUsageFlags usage, VkDeviceSize size,
                         SceneGpuState::DynamicBuffer& buf,
                         std::string& error) {
  if (size == 0) size = 16;
  if (buf.buffer != VK_NULL_HANDLE && buf.capacity >= size) return true;
  if (buf.mapped != nullptr) vkUnmapMemory(device, buf.memory);
  if (buf.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, buf.buffer, nullptr);
  if (buf.memory != VK_NULL_HANDLE) vkFreeMemory(device, buf.memory, nullptr);
  buf = {};
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = size;
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkResult r = vkCreateBuffer(device, &info, nullptr, &buf.buffer);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreateBuffer(scene): ") + resultName(r);
    return false;
  }
  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(device, buf.buffer, &req);
  std::uint32_t type = findMemoryType(
      physical, req.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if (type == UINT32_MAX) {
    error = "no host-visible memory for scene buffers";
    return false;
  }
  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = type;
  r = vkAllocateMemory(device, &alloc, nullptr, &buf.memory);
  if (r != VK_SUCCESS) {
    error = std::string("vkAllocateMemory(scene): ") + resultName(r);
    return false;
  }
  vkBindBufferMemory(device, buf.buffer, buf.memory, 0);
  // Map the whole allocation: a later ensure() with a larger size
  // that still fits buf.capacity reuses this mapping, so the mapped
  // range must cover the full buffer, not just the first request.
  r = vkMapMemory(device, buf.memory, 0, VK_WHOLE_SIZE, 0, &buf.mapped);
  if (r != VK_SUCCESS) {
    error = std::string("vkMapMemory(scene): ") + resultName(r);
    return false;
  }
  buf.capacity = size;
  return true;
}

void destroyDynamicBuffer(
    VkDevice device,
    SceneGpuState::DynamicBuffer& buf) {
  if (buf.mapped != nullptr) vkUnmapMemory(device, buf.memory);
  if (buf.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, buf.buffer, nullptr);
  if (buf.memory != VK_NULL_HANDLE) vkFreeMemory(device, buf.memory, nullptr);
  buf = {};
}

void destroyTexture(VkDevice device,
                    SceneGpuState::Texture& tex) {
  if (tex.view != VK_NULL_HANDLE) vkDestroyImageView(device, tex.view, nullptr);
  if (tex.image != VK_NULL_HANDLE) vkDestroyImage(device, tex.image, nullptr);
  if (tex.memory != VK_NULL_HANDLE) vkFreeMemory(device, tex.memory, nullptr);
  tex = {};
}

}  // namespace

void VulkanRenderer::setSceneMesh(
    render::SceneMesh mesh, std::vector<render::TextureImage> textures) {
  scene_mesh_ = std::move(mesh);
  scene_textures_ = std::move(textures);
  scene_mesh_set_ = true;
  scene_dirty_ = true;
  if (impl_ != nullptr) impl_->scene_dirty_slots = 0;
}
void VulkanRenderer::clearSceneMesh() {
  scene_mesh_set_ = false;
  scene_dirty_ = false;
  scene_mesh_ = render::SceneMesh{};
  scene_textures_.clear();
}
void VulkanRenderer::setCharacter(render::CharacterMesh mesh,
                                  render::TextureImage atlas,
                                  bool atlasIsReal) {
  character_mesh_ = std::move(mesh);
  character_atlas_ = std::move(atlas);
  atlas_is_real_ = atlasIsReal;
  character_set_ = character_mesh_.ok;
  character_dirty_ = character_set_;
}
float VulkanRenderer::aspectRatio() const {
  const Impl& im = *impl_;
  return im.extent.height > 0
             ? float(im.extent.width) / float(im.extent.height)
             : 16.f / 9.f;
}

void VulkanRenderer::destroySceneGpuObjects() {
  Impl& im = *impl_;
  if (im.device == VK_NULL_HANDLE || im.scene_gpu == nullptr) return;
  auto& sg = *im.scene_gpu;
  vkDeviceWaitIdle(im.device);
  for (auto& [key, tex] : sg.textures) destroyTexture(im.device, tex);
  sg.textures.clear();
  destroyTexture(im.device, sg.atlas);
  sg.atlas_uploaded = false;
  sg.char_uploaded = false;
  for (int i = 0; i < kFramesInFlight; ++i) {
    destroyDynamicBuffer(im.device, sg.scene_vertices[i]);
    destroyDynamicBuffer(im.device, sg.scene_indices[i]);
    destroyDynamicBuffer(im.device, sg.cpu_char_vertices[i]);
    destroyDynamicBuffer(im.device, sg.cpu_char_indices[i]);
    destroyDynamicBuffer(im.device, sg.remote_vertices[i]);
    destroyDynamicBuffer(im.device, sg.remote_indices[i]);
    destroyDynamicBuffer(im.device, sg.bones_ubo[i]);
  }
  destroyDynamicBuffer(im.device, sg.char_vertices);
  destroyDynamicBuffer(im.device, sg.char_indices);
  if (sg.scene_pipeline != VK_NULL_HANDLE)
    vkDestroyPipeline(im.device, sg.scene_pipeline, nullptr);
  if (sg.skinned_pipeline != VK_NULL_HANDLE)
    vkDestroyPipeline(im.device, sg.skinned_pipeline, nullptr);
  if (sg.scene_pipeline_layout != VK_NULL_HANDLE)
    vkDestroyPipelineLayout(im.device, sg.scene_pipeline_layout, nullptr);
  if (sg.skinned_pipeline_layout != VK_NULL_HANDLE)
    vkDestroyPipelineLayout(im.device, sg.skinned_pipeline_layout, nullptr);
  if (sg.descriptor_pool != VK_NULL_HANDLE)
    vkDestroyDescriptorPool(im.device, sg.descriptor_pool, nullptr);
  if (sg.scene_set_layout != VK_NULL_HANDLE)
    vkDestroyDescriptorSetLayout(im.device, sg.scene_set_layout, nullptr);
  if (sg.skinned_set_layout != VK_NULL_HANDLE)
    vkDestroyDescriptorSetLayout(im.device, sg.skinned_set_layout, nullptr);
  if (sg.sampler != VK_NULL_HANDLE)
    vkDestroySampler(im.device, sg.sampler, nullptr);
  delete im.scene_gpu;
  im.scene_gpu = nullptr;
  im.skinned_sets = {};
}

bool VulkanRenderer::createSceneResources(std::string& error) {
  Impl& im = *impl_;
  // Both pipelines must exist: returning early with only the scene
  // pipeline (skinned creation failed on a previous frame) made the
  // draw path bind VK_NULL_HANDLE as the skinned pipeline.
  if (im.scene_gpu != nullptr &&
      im.scene_gpu->scene_pipeline != VK_NULL_HANDLE &&
      im.scene_gpu->skinned_pipeline != VK_NULL_HANDLE)
    return true;
  if (im.device == VK_NULL_HANDLE || im.render_pass == VK_NULL_HANDLE) {
    error = "scene resources need device + render pass";
    return false;
  }
  if (!pipelineLimitsOk(im.physical, sizeof(ScenePushConstants), 5,
                        sizeof(render::SceneVertex), true, error))
    return false;
  if (im.scene_gpu == nullptr) im.scene_gpu = new SceneGpuState();
  auto& sg = *im.scene_gpu;
  auto fail = [&](const std::string& why) {
    error = why;
    sg.error = why;
    return false;
  };

  crash::breadcrumb("createSceneResources: sampler/descriptors");
  if (sg.sampler == VK_NULL_HANDLE) {
    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.maxLod = VK_LOD_CLAMP_NONE;
    sampler_info.maxAnisotropy = 1.0f;  // valid even if anisotropy off
    if (vkCreateSampler(im.device, &sampler_info, nullptr, &sg.sampler) !=
        VK_SUCCESS)
      return fail("vkCreateSampler failed");
  }
  if (sg.scene_set_layout == VK_NULL_HANDLE) {
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = 1;
    info.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(im.device, &info, nullptr,
                                    &sg.scene_set_layout) != VK_SUCCESS)
      return fail("scene descriptor set layout failed");
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0] = binding;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    info.bindingCount = 2;
    info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(im.device, &info, nullptr,
                                    &sg.skinned_set_layout) != VK_SUCCESS)
      return fail("skinned descriptor set layout failed");
    VkDescriptorPoolSize pool_sizes[2]{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pool_sizes[0].descriptorCount = 128;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    pool_sizes[1].descriptorCount = 16;
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 128;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(im.device, &pool_info, nullptr,
                               &sg.descriptor_pool) != VK_SUCCESS)
      return fail("vkCreateDescriptorPool failed");
  }
  auto make_layout = [&](VkDescriptorSetLayout set_layout,
                         VkPipelineLayout& out) {
    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    push.offset = 0;
    push.size = sizeof(ScenePushConstants);
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &set_layout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;
    return vkCreatePipelineLayout(im.device, &info, nullptr, &out) ==
           VK_SUCCESS;
  };
  crash::breadcrumb("createSceneResources: pipeline layouts");
  if (sg.scene_pipeline_layout == VK_NULL_HANDLE &&
      !make_layout(sg.scene_set_layout, sg.scene_pipeline_layout))
    return fail("scene pipeline layout failed");
  if (sg.skinned_pipeline_layout == VK_NULL_HANDLE &&
      !make_layout(sg.skinned_set_layout, sg.skinned_pipeline_layout))
    return fail("skinned pipeline layout failed");

  auto make_pipeline = [&](const std::uint32_t* vert_words,
                           std::size_t vert_bytes,
                           VkPipelineLayout layout, std::uint32_t stride,
                           const VkVertexInputAttributeDescription* attrs,
                           std::uint32_t attr_count, VkPipeline& out) {
    auto module = [&](const std::uint32_t* words, std::size_t bytes,
                      VkShaderModule& mod) {
      VkShaderModuleCreateInfo info{};
      info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      info.codeSize = bytes;
      info.pCode = words;
      return vkCreateShaderModule(im.device, &info, nullptr, &mod) ==
             VK_SUCCESS;
    };
    VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
    if (!module(vert_words, vert_bytes, vert) ||
        !module(kSceneFragmentSpirv, sizeof(kSceneFragmentSpirv), frag)) {
      if (vert != VK_NULL_HANDLE)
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
    binding.stride = stride;
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &binding;
    vertex_input.vertexAttributeDescriptionCount = attr_count;
    vertex_input.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    // Non-null viewport/scissor even though dynamic (see
    // createPipeline: some Mali drivers dereference them).
    VkViewport pipeline_viewport{0.f, 0.f, float(im.extent.width ? im.extent.width : 1),
                                 float(im.extent.height ? im.extent.height : 1), 0.f, 1.f};
    VkRect2D pipeline_scissor{{0, 0}, im.extent};
    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.pViewports = &pipeline_viewport;
    viewport_state.scissorCount = 1;
    viewport_state.pScissors = &pipeline_scissor;
    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    // Cull NONE until winding is device-verified; depth still resolves
    // occlusion correctly.
    raster.cullMode = VK_CULL_MODE_NONE;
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
    blend_attachment.blendEnable = VK_FALSE;
    blend_attachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    blend_attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    blend_attachment.colorBlendOp = VK_BLEND_OP_ADD;
    blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend_attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    blend_attachment.alphaBlendOp = VK_BLEND_OP_ADD;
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
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport_state;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth_state;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    info.renderPass = im.render_pass;
    info.subpass = 0;
    // See createPipeline: basePipelineIndex must be -1 when not a
    // derivative pipeline; zero-init 0 crashes strict Mali drivers.
    info.basePipelineHandle = VK_NULL_HANDLE;
    info.basePipelineIndex = -1;
    crash::breadcrumb("createSceneResources: vkCreateGraphicsPipelines");
    VkResult r = vkCreateGraphicsPipelines(im.device, VK_NULL_HANDLE, 1,
                                           &info, nullptr, &out);
    vkDestroyShaderModule(im.device, vert, nullptr);
    vkDestroyShaderModule(im.device, frag, nullptr);
    return r == VK_SUCCESS;
  };

  if (sg.scene_pipeline == VK_NULL_HANDLE) {
    crash::breadcrumb("createSceneResources: scene pipeline");
    VkVertexInputAttributeDescription attrs[4]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12};
    attrs[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, 24};
    attrs[3] = {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32};
    if (!make_pipeline(kSceneVertexSpirv, sizeof(kSceneVertexSpirv),
                       sg.scene_pipeline_layout,
                       sizeof(render::SceneVertex), attrs, 4,
                       sg.scene_pipeline))
      return fail("scene pipeline creation failed");
  }
  if (sg.skinned_pipeline == VK_NULL_HANDLE) {
    crash::breadcrumb("createSceneResources: skinned pipeline");
    VkVertexInputAttributeDescription attrs[5]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12};
    attrs[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT, 24};
    attrs[3] = {3, 0, VK_FORMAT_R8G8B8A8_UINT, 32};
    attrs[4] = {4, 0, VK_FORMAT_R8G8B8A8_UNORM, 36};
    if (!make_pipeline(kSkinnedVertexSpirv, sizeof(kSkinnedVertexSpirv),
                       sg.skinned_pipeline_layout,
                       sizeof(render::SkinnedVertex), attrs, 5,
                       sg.skinned_pipeline))
      return fail("skinned pipeline creation failed");
  }
  sg.error.clear();
  return true;
}

namespace {

// Upload one RGBA8 texture with a full mip chain (blit-generated).
// Falls back to UNORM / single mip when the device lacks sRGB or
// blit support for the format -- reported via `note`, never silent.
struct UploadContext {
  VkDevice device;
  VkPhysicalDevice physical;
  VkQueue queue;
  VkCommandPool pool;
};
bool uploadTexture(const UploadContext& im,
                   SceneGpuState& sg,
                   const render::TextureImage& img,
                   SceneGpuState::Texture& out,
                   std::string& error, std::string& note) {
  if (!img.ok()) {
    error = "texture image invalid: " + img.key;
    return false;
  }
  VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
  VkFormatProperties props{};
  vkGetPhysicalDeviceFormatProperties(im.physical, format, &props);
  VkFormatFeatureFlags want = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                              VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                              VK_FORMAT_FEATURE_BLIT_DST_BIT |
                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
  int mip_levels = img.mipLevels();
  if ((props.optimalTilingFeatures & want) != want) {
    format = VK_FORMAT_R8G8B8A8_UNORM;
    vkGetPhysicalDeviceFormatProperties(im.physical, format, &props);
    note = "sRGB texture format unsupported, using UNORM";
    if ((props.optimalTilingFeatures & want) != want) {
      mip_levels = 1;
      note = "texture blit unsupported, single mip level";
    }
  }
  // Staging buffer.
  SceneGpuState::DynamicBuffer staging;
  if (!ensureDynamicBuffer(im.device, im.physical,
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           img.rgba.size(), staging, error))
    return false;
  std::memcpy(staging.mapped, img.rgba.data(), img.rgba.size());

  VkImageCreateInfo image_info{};
  image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_info.imageType = VK_IMAGE_TYPE_2D;
  image_info.extent = {std::uint32_t(img.width), std::uint32_t(img.height),
                       1};
  image_info.mipLevels = std::uint32_t(mip_levels);
  image_info.arrayLayers = 1;
  image_info.format = format;
  image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  image_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT;
  image_info.samples = VK_SAMPLE_COUNT_1_BIT;
  image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkResult r = vkCreateImage(im.device, &image_info, nullptr, &out.image);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreateImage(texture): ") + resultName(r);
    destroyDynamicBuffer(im.device, staging);
    return false;
  }
  VkMemoryRequirements req{};
  vkGetImageMemoryRequirements(im.device, out.image, &req);
  std::uint32_t type = findMemoryType(im.physical, req.memoryTypeBits,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (type == UINT32_MAX)
    type = findMemoryType(im.physical, req.memoryTypeBits, 0);
  if (type == UINT32_MAX) {
    error = "no memory type for texture image";
    destroyTexture(im.device, out);
    destroyDynamicBuffer(im.device, staging);
    return false;
  }
  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = type;
  r = vkAllocateMemory(im.device, &alloc, nullptr, &out.memory);
  if (r != VK_SUCCESS) {
    error = std::string("vkAllocateMemory(texture): ") + resultName(r);
    destroyTexture(im.device, out);
    destroyDynamicBuffer(im.device, staging);
    return false;
  }
  vkBindImageMemory(im.device, out.image, out.memory, 0);

  VkCommandBufferAllocateInfo cmd_alloc{};
  cmd_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cmd_alloc.commandPool = im.pool;
  cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cmd_alloc.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  if (vkAllocateCommandBuffers(im.device, &cmd_alloc, &cmd) != VK_SUCCESS) {
    error = "texture upload command buffer failed";
    destroyTexture(im.device, out);
    destroyDynamicBuffer(im.device, staging);
    return false;
  }
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &begin);
  auto barrier = [&](std::uint32_t base_level, std::uint32_t levels,
                     VkImageLayout from, VkImageLayout to,
                     VkAccessFlags src_access, VkAccessFlags dst_access,
                     VkPipelineStageFlags src_stage,
                     VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = out.image;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.baseMipLevel = base_level;
    b.subresourceRange.levelCount = levels;
    b.subresourceRange.layerCount = 1;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
  };
  barrier(0, std::uint32_t(mip_levels), VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
          VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkBufferImageCopy copy{};
  copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  copy.imageSubresource.layerCount = 1;
  copy.imageExtent = {std::uint32_t(img.width), std::uint32_t(img.height),
                      1};
  vkCmdCopyBufferToImage(cmd, staging.buffer, out.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
  int mip_w = img.width, mip_h = img.height;
  for (int level = 1; level < mip_levels; ++level) {
    barrier(std::uint32_t(level - 1), 1,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit blit{};
    blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    blit.srcSubresource.mipLevel = std::uint32_t(level - 1);
    blit.srcSubresource.layerCount = 1;
    blit.srcOffsets[1] = {mip_w, mip_h, 1};
    blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    blit.dstSubresource.mipLevel = std::uint32_t(level);
    blit.dstSubresource.layerCount = 1;
    blit.dstOffsets[1] = {std::max(1, mip_w / 2), std::max(1, mip_h / 2),
                          1};
    vkCmdBlitImage(cmd, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                   &blit, VK_FILTER_LINEAR);
    barrier(std::uint32_t(level - 1), 1,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    mip_w = std::max(1, mip_w / 2);
    mip_h = std::max(1, mip_h / 2);
  }
  barrier(std::uint32_t(mip_levels - 1), 1,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  vkEndCommandBuffer(cmd);
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  r = vkQueueSubmit(im.queue, 1, &submit, VK_NULL_HANDLE);
  if (r == VK_SUCCESS) r = vkQueueWaitIdle(im.queue);
  vkFreeCommandBuffers(im.device, im.pool, 1, &cmd);
  destroyDynamicBuffer(im.device, staging);
  if (r != VK_SUCCESS) {
    error = std::string("texture upload submit: ") + resultName(r);
    destroyTexture(im.device, out);
    return false;
  }
  VkImageViewCreateInfo view_info{};
  view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view_info.image = out.image;
  view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view_info.format = format;
  view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  view_info.subresourceRange.levelCount = std::uint32_t(mip_levels);
  view_info.subresourceRange.layerCount = 1;
  r = vkCreateImageView(im.device, &view_info, nullptr, &out.view);
  if (r != VK_SUCCESS) {
    error = std::string("vkCreateImageView(texture): ") + resultName(r);
    destroyTexture(im.device, out);
    return false;
  }
  (void)sg;
  return true;
}

bool allocateTextureSet(const UploadContext& im,
                        SceneGpuState& sg,
                        VkDescriptorSetLayout layout,
                        SceneGpuState::Texture& tex,
                        VkDescriptorSet& set_out, std::string& error) {
  VkDescriptorSetAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  alloc.descriptorPool = sg.descriptor_pool;
  alloc.descriptorSetCount = 1;
  alloc.pSetLayouts = &layout;
  if (vkAllocateDescriptorSets(im.device, &alloc, &set_out) != VK_SUCCESS) {
    error = "descriptor set allocation failed (pool exhausted?)";
    return false;
  }
  VkDescriptorImageInfo image_info{};
  image_info.sampler = sg.sampler;
  image_info.imageView = tex.view;
  image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  VkWriteDescriptorSet write{};
  write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write.dstSet = set_out;
  write.dstBinding = 0;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  write.pImageInfo = &image_info;
  vkUpdateDescriptorSets(im.device, 1, &write, 0, nullptr);
  return true;
}

}  // namespace

bool VulkanRenderer::uploadSceneMesh(std::string& error) {
  Impl& im = *impl_;
  auto& sg = *im.scene_gpu;
  // Textures are cached by declared key across area-stream rebuilds;
  // only new keys upload.
  for (const auto& batch : scene_mesh_.batches) {
    if (sg.textures.count(batch.textureKey)) continue;
    render::TextureImage img;
    bool found = false;
    for (const auto& t : scene_textures_)
      if (t.key == batch.textureKey) { img = t; found = true; break; }
    if (!found) img = render::proceduralTexture(batch.textureKey);
    auto& tex = sg.textures[batch.textureKey];
    std::string note;
    if (!uploadTexture({im.device, im.physical, im.graphics_queue,
                       im.command_pool},
                      sg, img, tex, error, note)) {
      sg.textures.erase(batch.textureKey);
      return false;
    }
    if (!note.empty()) GV_LOGI("texture %s: %s", batch.textureKey.c_str(),
                               note.c_str());
    if (!allocateTextureSet({im.device, im.physical, im.graphics_queue,
                            im.command_pool},
                           sg, sg.scene_set_layout, tex, tex.set,
                            error))
      return false;
  }
  return true;
}

bool VulkanRenderer::uploadCharacter(std::string& error) {
  Impl& im = *impl_;
  auto& sg = *im.scene_gpu;
  if (sg.atlas.image != VK_NULL_HANDLE || sg.atlas_uploaded) {
    // Also covers a previous failed attempt that left handles behind;
    // overwriting them would leak and could alias a live descriptor.
    vkDeviceWaitIdle(im.device);
    destroyTexture(im.device, sg.atlas);
    sg.atlas_uploaded = false;
    sg.char_uploaded = false;
  }
  std::string note;
  if (!uploadTexture({im.device, im.physical, im.graphics_queue,
                     im.command_pool},
                    sg, character_atlas_, sg.atlas, error, note))
    return false;
  if (!note.empty()) GV_LOGI("character atlas: %s", note.c_str());
  if (!allocateTextureSet({im.device, im.physical, im.graphics_queue,
                          im.command_pool},
                         sg, sg.scene_set_layout, sg.atlas,
                          sg.atlas.set, error))
    return false;
  // Skinned descriptor sets are per frame slot (bones UBO is per
  // slot): binding 0 = atlas, binding 1 = that slot's bones UBO.
  for (int i = 0; i < kFramesInFlight; ++i) {
    if (!ensureDynamicBuffer(
            im.device, im.physical, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            sizeof(float) * render::kMaxGpuJoints * 16, sg.bones_ubo[i],
            error))
      return false;
    if (im.skinned_sets[i] == VK_NULL_HANDLE) {
      VkDescriptorSetAllocateInfo alloc{};
      alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      alloc.descriptorPool = sg.descriptor_pool;
      alloc.descriptorSetCount = 1;
      alloc.pSetLayouts = &sg.skinned_set_layout;
      if (vkAllocateDescriptorSets(im.device, &alloc,
                                   &im.skinned_sets[i]) != VK_SUCCESS) {
        error = "skinned descriptor set allocation failed";
        return false;
      }
    }
    VkDescriptorImageInfo image_info{};
    image_info.sampler = sg.sampler;
    image_info.imageView = sg.atlas.view;
    image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorBufferInfo buffer_info{};
    buffer_info.buffer = sg.bones_ubo[i].buffer;
    buffer_info.offset = 0;
    buffer_info.range =
        sizeof(float) * render::kMaxGpuJoints * 16;
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = im.skinned_sets[i];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &image_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = im.skinned_sets[i];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[1].pBufferInfo = &buffer_info;
    vkUpdateDescriptorSets(im.device, 2, writes, 0, nullptr);
  }
  if (!ensureDynamicBuffer(im.device, im.physical,
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                           character_mesh_.vertices.size() *
                               sizeof(render::SkinnedVertex),
                           sg.char_vertices, error) ||
      !ensureDynamicBuffer(im.device, im.physical,
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                           character_mesh_.indices.size() *
                               sizeof(std::uint32_t),
                           sg.char_indices, error))
    return false;
  std::memcpy(sg.char_vertices.mapped, character_mesh_.vertices.data(),
              character_mesh_.vertices.size() *
                  sizeof(render::SkinnedVertex));
  std::memcpy(sg.char_indices.mapped, character_mesh_.indices.data(),
              character_mesh_.indices.size() * sizeof(std::uint32_t));
  sg.atlas_uploaded = true;
  sg.char_uploaded = true;
  return true;
}

int VulkanRenderer::drawSceneFrame(const SceneFrame& frame) {
  Impl& im = *impl_;
  if (state_ == State::Unavailable) return kDrawUnavailable;
  if (!scene_mesh_set_) return kDrawNotReady;
  if (state_ != State::Ready || im.swapchain == VK_NULL_HANDLE)
    return state_ == State::Error ? kDrawError : kDrawNotReady;
  std::string error;
  if (im.swapchain_dirty) {
    VkFormat old_format = im.swapchain_format;
    if (!createSwapchain(error)) {
      state_ = State::Error;
      status_detail_ = "swapchain recreate: " + error;
      return kDrawError;
    }
    if (im.swapchain_format != old_format &&
        im.scene_gpu != nullptr) {
      // Attachment format changed: scene pipelines were built on the
      // old render pass and are no longer compatible.
      destroySceneGpuObjects();
      scene_dirty_ = true;
      character_dirty_ = character_set_;
    }
  }
  if (im.scene_gpu == nullptr ||
      im.scene_gpu->scene_pipeline == VK_NULL_HANDLE ||
      im.scene_gpu->skinned_pipeline == VK_NULL_HANDLE)
    crash::breadcrumb("drawSceneFrame: createSceneResources");
  if (!createSceneResources(error)) {
    // Sampler/descriptor/layout/pipeline creation was rejected by
    // the driver. Retrying every frame cannot fix that; release
    // the surface and let the CPU fallback frame explain instead
    // of an error panel over a Vulkan-owned surface.
    enterCpuFallback("scene resources: " + error);
    return kDrawUnavailable;
  }
  auto& sg = *im.scene_gpu;
  if (scene_dirty_) crash::breadcrumb("drawSceneFrame: uploadSceneMesh");
  if (scene_dirty_ && !uploadSceneMesh(error)) {
    status_detail_ = "scene upload: " + error;
    return kDrawError;
  }
  if (character_dirty_ && character_set_)
    crash::breadcrumb("drawSceneFrame: uploadCharacter");
  if (character_dirty_ && character_set_ && !uploadCharacter(error)) {
    status_detail_ = "character upload: " + error;
    return kDrawError;
  }
  character_dirty_ = false;

  const std::size_t slot = im.frame_index;
  if (vkWaitForFences(im.device, 1, &im.in_flight[slot], VK_TRUE,
                      1000000000ull) != VK_SUCCESS) {
    status_detail_ = "frame fence timeout (GPU hung?)";
    return kDrawError;
  }

  // Rewrite this slot's dynamic buffers (fence waited: GPU is done
  // with them). Scene mesh re-uploads only when it changed.
  if (scene_dirty_) {
    if (!ensureDynamicBuffer(im.device, im.physical,
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                             scene_mesh_.vertices.size() *
                                 sizeof(render::SceneVertex),
                             sg.scene_vertices[slot], error) ||
        !ensureDynamicBuffer(im.device, im.physical,
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                             scene_mesh_.indices.size() *
                                 sizeof(std::uint32_t),
                             sg.scene_indices[slot], error)) {
      status_detail_ = "scene buffer: " + error;
      return kDrawError;
    }
    if (!scene_mesh_.vertices.empty())
      std::memcpy(sg.scene_vertices[slot].mapped,
                  scene_mesh_.vertices.data(),
                  scene_mesh_.vertices.size() *
                      sizeof(render::SceneVertex));
    if (!scene_mesh_.indices.empty())
      std::memcpy(sg.scene_indices[slot].mapped,
                  scene_mesh_.indices.data(),
                  scene_mesh_.indices.size() * sizeof(std::uint32_t));
    // The other slot still holds the previous mesh; force its
    // rewrite next frame by keeping the dirty flag for one more
    // slot cycle via a countdown in Impl.
    if (im.scene_dirty_slots == 0) im.scene_dirty_slots = kFramesInFlight;
    if (--im.scene_dirty_slots == 0) scene_dirty_ = false;
  }
  bool draw_character = frame.hasCharacter && character_set_ &&
                        sg.char_uploaded;
  bool gpu_skin = draw_character && frame.gpuSkinning &&
                  frame.bones != nullptr;
  if (gpu_skin) {
    if (!ensureDynamicBuffer(im.device, im.physical,
                             VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                             sizeof(float) * render::kMaxGpuJoints * 16,
                             sg.bones_ubo[slot], error)) {
      status_detail_ = "bones ubo: " + error;
      return kDrawError;
    }
    std::memcpy(sg.bones_ubo[slot].mapped, frame.bones->data(),
                sizeof(float) * render::kMaxGpuJoints * 16);
  }
  bool cpu_skin = draw_character && !gpu_skin &&
                  sg.atlas.set != VK_NULL_HANDLE &&
                  frame.cpuCharVertices != nullptr &&
                  frame.cpuCharIndices != nullptr &&
                  !frame.cpuCharIndices->empty();
  if (cpu_skin) {
    if (!ensureDynamicBuffer(im.device, im.physical,
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                             frame.cpuCharVertices->size() *
                                 sizeof(render::SceneVertex),
                             sg.cpu_char_vertices[slot], error) ||
        !ensureDynamicBuffer(im.device, im.physical,
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                             frame.cpuCharIndices->size() *
                                 sizeof(std::uint32_t),
                             sg.cpu_char_indices[slot], error)) {
      status_detail_ = "cpu character buffer: " + error;
      return kDrawError;
    }
    std::memcpy(sg.cpu_char_vertices[slot].mapped,
                frame.cpuCharVertices->data(),
                frame.cpuCharVertices->size() *
                    sizeof(render::SceneVertex));
    std::memcpy(sg.cpu_char_indices[slot].mapped,
                frame.cpuCharIndices->data(),
                frame.cpuCharIndices->size() * sizeof(std::uint32_t));
  }
  bool draw_remotes = character_set_ && sg.char_uploaded &&
                      sg.atlas.set != VK_NULL_HANDLE &&
                      frame.remoteVertices != nullptr &&
                      frame.remoteIndices != nullptr &&
                      !frame.remoteIndices->empty();
  if (draw_remotes) {
    if (!ensureDynamicBuffer(im.device, im.physical,
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                             frame.remoteVertices->size() *
                                 sizeof(render::SceneVertex),
                             sg.remote_vertices[slot], error) ||
        !ensureDynamicBuffer(im.device, im.physical,
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                             frame.remoteIndices->size() *
                                 sizeof(std::uint32_t),
                             sg.remote_indices[slot], error)) {
      status_detail_ = "remote character buffer: " + error;
      return kDrawError;
    }
    std::memcpy(sg.remote_vertices[slot].mapped,
                frame.remoteVertices->data(),
                frame.remoteVertices->size() *
                    sizeof(render::SceneVertex));
    std::memcpy(sg.remote_indices[slot].mapped,
                frame.remoteIndices->data(),
                frame.remoteIndices->size() * sizeof(std::uint32_t));
  }

  std::uint32_t image_index = 0;
  VkResult r = vkAcquireNextImageKHR(im.device, im.swapchain, 1000000000ull,
                                     im.image_available[slot],
                                     VK_NULL_HANDLE, &image_index);
  if (r == VK_TIMEOUT) return kDrawNotReady;
  if (r == VK_ERROR_OUT_OF_DATE_KHR) {
    im.swapchain_dirty = true;
    return kDrawNotReady;
  }
  if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
    state_ = State::Error;
    status_detail_ =
        std::string("vkAcquireNextImageKHR: ") + resultName(r);
    return kDrawError;
  }
  if (r == VK_SUBOPTIMAL_KHR) im.swapchain_dirty = true;

  vkResetFences(im.device, 1, &im.in_flight[slot]);
  VkCommandBuffer cmd = im.command_buffers[slot];
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(cmd, &begin);
  VkClearValue clears[2]{};
  clears[0].color = {{frame.skyColor[0], frame.skyColor[1],
                      frame.skyColor[2], frame.skyColor[3]}};
  clears[1].depthStencil = {1.0f, 0};
  VkRenderPassBeginInfo pass_begin{};
  pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  pass_begin.renderPass = im.render_pass;
  pass_begin.framebuffer = im.framebuffers[image_index];
  pass_begin.renderArea.extent = im.extent;
  pass_begin.clearValueCount = 2;
  pass_begin.pClearValues = clears;
  vkCmdBeginRenderPass(cmd, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
  VkViewport viewport{0.f, 0.f, float(im.extent.width),
                      float(im.extent.height), 0.f, 1.f};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor{{0, 0}, im.extent};
  vkCmdSetScissor(cmd, 0, 1, &scissor);

  ScenePushConstants push{};
  push.mvp = frame.viewProj;
  std::memcpy(push.fog_color, frame.skyColor, sizeof(push.fog_color));
  push.cam_pos[0] = frame.camPos[0];
  push.cam_pos[1] = frame.camPos[1];
  push.cam_pos[2] = frame.camPos[2];
  push.cam_pos[3] = 1.f;
  push.params[0] = frame.fogDistance > 0
                       ? 1.f / (frame.fogDistance * frame.fogDistance)
                       : 0.f;
  push.params[1] = 1.f;
  push.params[2] = 0.f;
  push.params[3] = 0.f;

  std::size_t triangles = 0;
  if (!scene_mesh_.indices.empty() &&
      sg.scene_vertices[slot].buffer != VK_NULL_HANDLE) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      sg.scene_pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &sg.scene_vertices[slot].buffer,
                           &offset);
    vkCmdBindIndexBuffer(cmd, sg.scene_indices[slot].buffer, 0,
                         VK_INDEX_TYPE_UINT32);
    vkCmdPushConstants(cmd, sg.scene_pipeline_layout,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
    // Frustum-cull spatial cells: identical visible geometry,
    // off-screen cells are not vertex-processed at all. (Before:
    // the whole loaded area -- 100k+ tris on FarmVerse -- was
    // drawn every frame regardless of camera direction.)
    const render::Frustum frustum =
        render::frustumFromViewProj(frame.viewProj);
    const std::string* boundTex = nullptr;
    auto drawBatch = [&](const render::SceneBatch& batch) {
      auto it = sg.textures.find(batch.textureKey);
      if (it == sg.textures.end() || it->second.set == VK_NULL_HANDLE)
        return;
      if (boundTex == nullptr || *boundTex != batch.textureKey) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                sg.scene_pipeline_layout, 0, 1,
                                &it->second.set, 0, nullptr);
        boundTex = &batch.textureKey;
      }
      vkCmdDrawIndexed(cmd, batch.indexCount, 1, batch.firstIndex, 0, 0);
      triangles += batch.indexCount / 3;
    };
    if (!scene_mesh_.cells.empty()) {
      for (const auto& cell : scene_mesh_.cells) {
        if (!render::cellVisible(frustum, cell)) continue;
        for (const auto& batch : cell.batches) drawBatch(batch);
      }
    } else {
      for (const auto& batch : scene_mesh_.batches) drawBatch(batch);
    }
  }
  if (gpu_skin) {
    VkDescriptorSet set = im.skinned_sets[slot];
    if (set != VK_NULL_HANDLE) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        sg.skinned_pipeline);
      VkDeviceSize offset = 0;
      vkCmdBindVertexBuffers(cmd, 0, 1, &sg.char_vertices.buffer,
                             &offset);
      vkCmdBindIndexBuffer(cmd, sg.char_indices.buffer, 0,
                           VK_INDEX_TYPE_UINT32);
      ScenePushConstants char_push = push;
      char_push.mvp = frame.charMvp;
      char_push.params[0] = 0.f;
      char_push.params[1] = std::cos(frame.charYaw);
      char_push.params[2] = std::sin(frame.charYaw);
      char_push.params[3] = std::clamp(frame.charFog, 0.f, 1.f);
      vkCmdPushConstants(cmd, sg.skinned_pipeline_layout,
                         VK_SHADER_STAGE_VERTEX_BIT, 0,
                         sizeof(char_push), &char_push);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              sg.skinned_pipeline_layout, 0, 1, &set, 0,
                              nullptr);
      vkCmdDrawIndexed(
          cmd, std::uint32_t(character_mesh_.indices.size()), 1, 0, 0, 0);
      triangles += character_mesh_.indices.size() / 3;
    } else {
      gpu_skin = false;
    }
  } else if (cpu_skin) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      sg.scene_pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &sg.cpu_char_vertices[slot].buffer,
                           &offset);
    vkCmdBindIndexBuffer(cmd, sg.cpu_char_indices[slot].buffer, 0,
                         VK_INDEX_TYPE_UINT32);
    ScenePushConstants char_push = push;
    // CPU vertices are world-space: view-projection only. Fog uses
    // the per-vertex distance like the scene (params[0] kept).
    vkCmdPushConstants(cmd, sg.scene_pipeline_layout,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(char_push),
                       &char_push);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            sg.scene_pipeline_layout, 0, 1, &sg.atlas.set,
                            0, nullptr);
    vkCmdDrawIndexed(cmd, std::uint32_t(frame.cpuCharIndices->size()), 1,
                     0, 0, 0);
    triangles += frame.cpuCharIndices->size() / 3;
  }
  int remotes_drawn = 0;
  if (draw_remotes) {
    // Remote vertices are world-space like the CPU local character:
    // scene pipeline + character atlas, view-projection push only.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      sg.scene_pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &sg.remote_vertices[slot].buffer,
                           &offset);
    vkCmdBindIndexBuffer(cmd, sg.remote_indices[slot].buffer, 0,
                         VK_INDEX_TYPE_UINT32);
    vkCmdPushConstants(cmd, sg.scene_pipeline_layout,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            sg.scene_pipeline_layout, 0, 1, &sg.atlas.set,
                            0, nullptr);
    vkCmdDrawIndexed(cmd, std::uint32_t(frame.remoteIndices->size()), 1,
                     0, 0, 0);
    triangles += frame.remoteIndices->size() / 3;
    remotes_drawn = frame.remoteCount;
  }
  vkCmdEndRenderPass(cmd);
  vkEndCommandBuffer(cmd);

  VkPipelineStageFlags wait_stage =
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.waitSemaphoreCount = 1;
  submit.pWaitSemaphores = &im.image_available[slot];
  submit.pWaitDstStageMask = &wait_stage;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  submit.signalSemaphoreCount = 1;
  submit.pSignalSemaphores = &im.render_finished[image_index];
  r = vkQueueSubmit(im.graphics_queue, 1, &submit, im.in_flight[slot]);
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
  im.frame_index = (slot + 1) % kFramesInFlight;
  if (presented_frames_ == 0)
    crash::breadcrumb("drawSceneFrame: first frame presented");
  ++presented_frames_;
  char buf[320];
  std::snprintf(buf, sizeof(buf),
                "scene: %zu boxes, %zu texture batches, %zu tris, "
                "character %s%s, remotes %d",
                scene_mesh_.boxes, scene_mesh_.batches.size(), triangles,
                gpu_skin ? "GPU-skinned"
                         : cpu_skin ? "CPU-skinned" : "not drawn",
                draw_character && !atlas_is_real_
                    ? " (fallback atlas)"
                    : "",
                remotes_drawn);
  last_scene_status_ = buf;
  return kDrawOk;
}


}  // namespace gv::host
