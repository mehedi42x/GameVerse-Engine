# Changelog

Per-module entries; tag `<module>/v<version>` (see docs/VERSIONING.md).

## Unreleased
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
