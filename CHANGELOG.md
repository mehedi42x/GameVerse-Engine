# Changelog

Per-module entries; tag `<module>/v<version>` (see docs/VERSIONING.md).

## Unreleased
- Production-readiness audit (local): gvpkg reader rejects a claimed
  reserved signature section/unknown sections (fail closed, synced
  with SDK/Android copies). Win32/Cocoa window backends remain honest
  Unavailable stubs (X11 real; Vulkan surface path exists for
  Win32/Metal) — implementing them needs Windows/macOS build+device
  verification, not done here.
- README cutover status corrected (split repos are source).
- renderer-vulkan — textured scene path (descriptor sets, sRGB
  texture upload + mip chains, batched merged-box mesh) and
  GPU-skinned (bone UBO, 64 joints) / CPU-skinned protected
  Boy/Girl character rendering; scene/skinned SPIR-V shaders.
  Headless-verified only; device test pending. See
  docs/NATIVE_RENDER_KERNEL.md.
- runtime-kernel/v0.1.0, runtime-save/v0.1.0 — declared
  scene.runtime execution (variables/formulas/zones/events/input
  actions/quests/instructions) and declared-field CRC-checked
  save/restore. Session + .gvchar headers synced from Gameverse.
- platform-desktop/v0.1.0 — Desktop host alongside Android: window
  abstraction (real X11 backend, headless null window, honest
  Win32/Cocoa Unavailable stubs), keyboard/mouse -> runtime input,
  ALSA audio backend via dlopen with Null fallback, Vulkan surface
  extensions/creation path, `DesktopHost` frame loop, example
  executable, CMake options (`GV_ENGINE_DESKTOP`/`GV_DESKTOP_X11`/
  `GV_DESKTOP_ALSA`/`GV_DESKTOP_EXAMPLE`), CI matrix
  (Ubuntu+Xvfb / Windows / macOS).

## v0.1.0 — 2026-12-17 (initial extraction)
- engine-core/v0.1.0 — ECS, scene, systems, isolation, glTF, GPU
  skinning, `.gvpkg` reader, cloud download policy, `gv/version.hpp`.
- runtime-*/v0.1.0 — core, memory, sandbox, package, physics, audio,
  animation, input, asset, multiplayer, facade; each an independent
  CMake target (`gv::runtime::<module>`) with its own version.
- sdk/v0.1.0, sandbox/v0.1.0, visual-ir/v0.1.0 — developer API,
  capability sandbox/WASM, visual-scripting IR headers.
- renderer-vulkan/v0.1.0 — Vulkan 1.0 renderer + SPIR-V + CPU fallback.
- platform-android/v0.1.0 — Kotlin/JNI bridge (`com.gameverse.engine`),
  AAudio backend, touch/gamepad input.
- Extracted from the GameVerse app repo; no game concepts included.
  Desktop: 9/9 ctest pass; install + external `find_package` consumer
  linking only `gv::runtime::physics` + `gv::engine` verified.
