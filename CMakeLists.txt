cmake_minimum_required(VERSION 3.20)
project(GameVerseEngine VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- Modular switches: build only what a host needs -------------------------
option(GV_ENGINE_CORE      "Core engine (ECS, scene, systems, isolation)" ON)
option(GV_ENGINE_RUNTIME   "Runtime modules (package/physics/audio/animation/input/memory/asset/sandbox/multiplayer)" ON)
option(GV_ENGINE_SDK       "Developer SDK headers + validation" ON)
option(GV_ENGINE_SANDBOX   "Sandbox + WASM validation/interpreter headers" ON)
option(GV_ENGINE_VISUAL    "Visual scripting IR headers" ON)
option(GV_ENGINE_VULKAN    "Vulkan renderer (Android/NDK; host builds use stub)" OFF)
option(GV_ENGINE_ANDROID   "Android platform layer (JNI + AAudio), needs NDK" OFF)
if(ANDROID)
  set(GV_DESKTOP_DEFAULT OFF)
else()
  set(GV_DESKTOP_DEFAULT ON)
endif()
option(GV_ENGINE_DESKTOP   "Desktop platform layer (window/input/audio/Vulkan surface)" ${GV_DESKTOP_DEFAULT})
option(GV_DESKTOP_X11      "Desktop X11 window backend (Linux, auto-off if X11 missing)" ON)
option(GV_DESKTOP_ALSA     "Desktop ALSA audio backend via dlopen (Linux)" ON)
option(GV_DESKTOP_EXAMPLE  "Build desktop host example executable" ON)
option(GV_ENGINE_TESTS     "Build tests" ON)
option(GV_ENGINE_EXAMPLES  "Build examples" ON)
option(GV_SANITIZERS       "ASan+UBSan (dev/test)" OFF)
option(GV_FUZZ             "LibFuzzer targets (clang)" OFF)
option(GV_GLES3            "OpenGL ES 3.0 backend (needs GLES3 headers/lib)" OFF)

if(GV_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -g)
  add_link_options(-fsanitize=address,undefined)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -fstack-protector-strong
                      -Wformat -Wformat-security)
  add_compile_definitions(_FORTIFY_SOURCE=2)
endif()

if(GV_ENGINE_CORE)
  add_library(gv_engine engine/src/engine.cpp)
  add_library(gv::engine ALIAS gv_engine)
  target_include_directories(gv_engine PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engine/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/sdk/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/sandbox/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/visual/include>
    $<INSTALL_INTERFACE:include>)
  target_compile_features(gv_engine PUBLIC cxx_std_20)
  set_target_properties(gv_engine PROPERTIES
      GV_MODULE_NAME "engine-core" GV_MODULE_VERSION "${PROJECT_VERSION}"
      EXPORT_NAME "engine")
  if(GV_GLES3)
    target_compile_definitions(gv_engine PUBLIC GV_HAS_GLES3)
    target_link_libraries(gv_engine PUBLIC GLESv2)
  endif()
endif()

if(GV_ENGINE_RUNTIME)
  add_subdirectory(runtime)  # gv::runtime
endif()

if(GV_ENGINE_ANDROID)
  if(NOT ANDROID)
    message(FATAL_ERROR "GV_ENGINE_ANDROID requires the Android NDK toolchain")
  endif()
  set(GV_ANDROID_SOURCES
      platform/android/cpp/jni_bridge.cpp
      platform/android/cpp/aaudio_backend.cpp
      runtime/src/kernel.cpp
      runtime/src/save.cpp
      runtime/src/core.cpp)
  if(GV_ENGINE_VULKAN)
    list(APPEND GV_ANDROID_SOURCES renderer/vulkan/vulkan_renderer.cpp)
  else()
    list(APPEND GV_ANDROID_SOURCES renderer/vulkan/vulkan_renderer_stub.cpp)
  endif()
  add_library(gv_runtime_android SHARED ${GV_ANDROID_SOURCES})
  set_target_properties(gv_runtime_android PROPERTIES OUTPUT_NAME gv_runtime)
  target_include_directories(gv_runtime_android PRIVATE
      platform/android/cpp renderer/vulkan engine/include runtime/include)
  find_library(log-lib log)
  find_library(android-lib android)
  target_link_libraries(gv_runtime_android ${log-lib} ${android-lib} dl)
  if(GV_ENGINE_VULKAN)
    find_library(vulkan-lib vulkan)
    target_link_libraries(gv_runtime_android ${vulkan-lib})
    target_compile_definitions(gv_runtime_android PRIVATE GV_HAS_VULKAN=1)
  else()
    target_compile_definitions(gv_runtime_android PRIVATE GV_HAS_VULKAN=0)
  endif()
endif()

if(GV_ENGINE_DESKTOP)
  if(ANDROID)
    message(FATAL_ERROR "GV_ENGINE_DESKTOP is for desktop hosts; use GV_ENGINE_ANDROID on Android")
  endif()
  add_library(gv_platform_desktop
      platform/desktop/src/window_desktop.cpp
      platform/desktop/src/vulkan_surface.cpp
      platform/desktop/src/audio_desktop.cpp
      platform/desktop/src/host.cpp)
  add_library(gv::platform::desktop ALIAS gv_platform_desktop)
  target_include_directories(gv_platform_desktop PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/platform/desktop/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engine/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime/include>
    $<INSTALL_INTERFACE:include>)
  target_compile_features(gv_platform_desktop PUBLIC cxx_std_20)
  set_target_properties(gv_platform_desktop PROPERTIES
      GV_MODULE_NAME "platform-desktop" GV_MODULE_VERSION "${PROJECT_VERSION}"
      EXPORT_NAME "platform::desktop")
  if(GV_ENGINE_RUNTIME)
    target_link_libraries(gv_platform_desktop PUBLIC
        gv_runtime_input gv_runtime_audio)
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(gv_platform_desktop PUBLIC dl pthread)
    if(GV_DESKTOP_ALSA)
      target_compile_definitions(gv_platform_desktop PRIVATE GV_DESKTOP_ALSA=1)
    endif()
    if(GV_DESKTOP_X11)
      find_package(X11)
      if(X11_FOUND)
        target_compile_definitions(gv_platform_desktop PRIVATE GV_DESKTOP_X11=1)
        target_link_libraries(gv_platform_desktop PUBLIC X11::X11)
      else()
        message(WARNING "X11 not found: desktop window backend disabled (headless null window still works)")
      endif()
    endif()
  endif()
  if(GV_DESKTOP_EXAMPLE AND GV_ENGINE_EXAMPLES)
    add_executable(gv_desktop_host platform/desktop/examples/desktop_host.cpp)
    target_link_libraries(gv_desktop_host gv_platform_desktop)
  endif()
endif()

if(GV_ENGINE_EXAMPLES AND GV_ENGINE_CORE)
  add_library(gv_sdk_host examples/host_stub.cpp)
  target_include_directories(gv_sdk_host PUBLIC sdk/include)
endif()

if(GV_ENGINE_TESTS AND GV_ENGINE_CORE)
  enable_testing()
  foreach(t engine_test phase456_test security_phase567_test gpu_wasm_test
            gltf_audio_test wasm_skinning_test gvpkg_test session_test
            scene_render_test)
    add_executable(gv_${t} tests/${t}.cpp)
    target_link_libraries(gv_${t} gv_engine)
    add_test(NAME gv_${t} COMMAND gv_${t})
  endforeach()
  # Platform-free Vulkan host headers (math/input/audio-ring/SPIR-V) test.
  add_executable(gv_vulkan_host_test renderer/vulkan/tests/host_test.cpp)
  target_include_directories(gv_vulkan_host_test PRIVATE
      renderer/vulkan platform/android/cpp)
  add_test(NAME gv_vulkan_host_test COMMAND gv_vulkan_host_test)
  if(GV_ENGINE_DESKTOP)
    add_executable(gv_desktop_test platform/desktop/tests/desktop_test.cpp)
    target_link_libraries(gv_desktop_test gv_platform_desktop)
    add_test(NAME gv_desktop_test COMMAND gv_desktop_test)
  endif()
endif()

if(GV_FUZZ AND GV_ENGINE_CORE)
  foreach(fuzz_target scene sandbox)
    add_executable(gv_fuzz_${fuzz_target} fuzz/fuzz_${fuzz_target}.cpp)
    target_link_libraries(gv_fuzz_${fuzz_target} gv_engine)
    target_compile_options(gv_fuzz_${fuzz_target} PRIVATE -fsanitize=fuzzer,address,undefined)
    target_link_options(gv_fuzz_${fuzz_target} PRIVATE -fsanitize=fuzzer,address,undefined)
  endforeach()
endif()

# ---- Install / package config (find_package(GameVerseEngine)) ----------------
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(GV_INSTALL_TARGETS "")
if(GV_ENGINE_CORE)
  list(APPEND GV_INSTALL_TARGETS gv_engine)
endif()
if(GV_ENGINE_DESKTOP)
  list(APPEND GV_INSTALL_TARGETS gv_platform_desktop)
endif()
if(GV_ENGINE_RUNTIME)
  # Only install runtime targets that were actually defined. This keeps
  # configure/install working if a runtime module (e.g. kernel/save) is
  # absent or disabled, instead of failing with "install TARGETS given
  # target gv_runtime_kernel which does not exist".
  foreach(_gv_rt gv_runtime gv_runtime_core gv_runtime_memory
                 gv_runtime_sandbox gv_runtime_package gv_runtime_physics
                 gv_runtime_audio gv_runtime_animation gv_runtime_input
                 gv_runtime_asset gv_runtime_multiplayer gv_runtime_kernel
                 gv_runtime_save gv_runtime_facade)
    if(TARGET ${_gv_rt})
      list(APPEND GV_INSTALL_TARGETS ${_gv_rt})
    endif()
  endforeach()
endif()
if(GV_INSTALL_TARGETS)
  install(TARGETS ${GV_INSTALL_TARGETS} EXPORT GameVerseEngineTargets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY engine/include/ sdk/include/ sandbox/include/ visual/include/
          runtime/include/ platform/desktop/include/
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT GameVerseEngineTargets
          NAMESPACE gv::
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/GameVerseEngine)
  configure_package_config_file(cmake/GameVerseEngineConfig.cmake.in
      ${CMAKE_CURRENT_BINARY_DIR}/GameVerseEngineConfig.cmake
      INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/GameVerseEngine)
  write_basic_package_version_file(
      ${CMAKE_CURRENT_BINARY_DIR}/GameVerseEngineConfigVersion.cmake
      VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/GameVerseEngineConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/GameVerseEngineConfigVersion.cmake
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/GameVerseEngine)
endif()
