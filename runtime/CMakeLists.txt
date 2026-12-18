# Runtime modules — each is an independent CMake target with its own
# semantic version (see ../modules.json, the module manifest, and
# ../docs/VERSIONING.md). Bump a module's version here AND in
# modules.json together; scripts/check_modules.py enforces the match.
# Tag convention: runtime-<module>/v<version>  (e.g. runtime-physics/v0.2.0)

function(gv_runtime_module name version)
  cmake_parse_arguments(M "" "" "SOURCES;DEPS" ${ARGN})
  if(M_SOURCES)
    add_library(gv_runtime_${name} ${M_SOURCES})
  else()
    add_library(gv_runtime_${name} INTERFACE)  # header-only module
  endif()
  add_library(gv::runtime::${name} ALIAS gv_runtime_${name})
  set_target_properties(gv_runtime_${name} PROPERTIES
      GV_MODULE_NAME "runtime-${name}" GV_MODULE_VERSION "${version}"
      EXPORT_NAME "runtime::${name}")
  if(M_SOURCES)
    target_include_directories(gv_runtime_${name} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    target_compile_features(gv_runtime_${name} PUBLIC cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(gv_runtime_${name} PRIVATE -Wall -Wextra -Wpedantic)
    elseif(MSVC)
      target_compile_options(gv_runtime_${name} PRIVATE /W4)
    endif()
    if(M_DEPS)
      target_link_libraries(gv_runtime_${name} PUBLIC ${M_DEPS})
    endif()
  else()
    target_include_directories(gv_runtime_${name} INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    target_compile_features(gv_runtime_${name} INTERFACE cxx_std_20)
    if(M_DEPS)
      target_link_libraries(gv_runtime_${name} INTERFACE ${M_DEPS})
    endif()
  endif()
endfunction()

gv_runtime_module(core        0.1.0 SOURCES src/core.cpp)
gv_runtime_module(memory      0.1.0 DEPS gv_runtime_core)
gv_runtime_module(sandbox     0.1.0 DEPS gv_runtime_core)
gv_runtime_module(package     0.1.0 SOURCES src/package.cpp     DEPS gv_runtime_core)
gv_runtime_module(physics     0.1.0 SOURCES src/physics.cpp     DEPS gv_runtime_core)
gv_runtime_module(audio       0.1.0 SOURCES src/audio.cpp       DEPS gv_runtime_core)
gv_runtime_module(animation   0.1.0 SOURCES src/animation.cpp   DEPS gv_runtime_core)
gv_runtime_module(input       0.1.0 SOURCES src/input.cpp       DEPS gv_runtime_core)
gv_runtime_module(asset       0.1.0 SOURCES src/asset_manager.cpp
                                    DEPS gv_runtime_core gv_runtime_package)
gv_runtime_module(multiplayer 0.1.0 SOURCES src/multiplayer.cpp DEPS gv_runtime_core)
gv_runtime_module(kernel      0.1.0 SOURCES src/kernel.cpp      DEPS gv_runtime_core)
gv_runtime_module(save        0.1.0 SOURCES src/save.cpp        DEPS gv_runtime_core gv_runtime_kernel)
gv_runtime_module(facade      0.1.0 SOURCES src/runtime.cpp
                                    DEPS gv_runtime_core gv_runtime_memory
                                         gv_runtime_sandbox gv_runtime_package
                                         gv_runtime_physics gv_runtime_audio
                                         gv_runtime_animation gv_runtime_input
                                         gv_runtime_asset gv_runtime_multiplayer
                                         gv_runtime_kernel gv_runtime_save)

# Umbrella target for hosts that want everything (back-compat name).
add_library(gv_runtime INTERFACE)
add_library(gv::runtime ALIAS gv_runtime)
target_link_libraries(gv_runtime INTERFACE gv_runtime_facade)
set_target_properties(gv_runtime PROPERTIES
    GV_MODULE_NAME "runtime" GV_MODULE_VERSION "0.1.0" EXPORT_NAME "runtime")

option(GV_RUNTIME_TESTS "Build gv_runtime tests" ON)
if(GV_RUNTIME_TESTS)
  enable_testing()
  add_executable(gv_runtime_tests tests/runtime_test.cpp)
  target_link_libraries(gv_runtime_tests PRIVATE gv_runtime)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(gv_runtime_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME gv_runtime_tests COMMAND gv_runtime_tests)
  add_executable(gv_kernel_save_tests tests/kernel_save_test.cpp)
  target_link_libraries(gv_kernel_save_tests PRIVATE gv_runtime)
  add_test(NAME gv_kernel_save_tests COMMAND gv_kernel_save_tests)
endif()
