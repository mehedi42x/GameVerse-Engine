# GameVerse Engine

Universal, modular, native C++20 game runtime host. The engine knows
**nothing about any game**: no genre, no rules, no content. A game is a
package (`.gvpkg`) carrying its own declarations, formulas, assets and
logic; the engine only loads, sandboxes, renders, simulates and executes
what the package declares — like an operating system runs installed apps.

Any genre is a package, not an engine change: open-world, survival,
fighting, shooting, racing, farming, parkour, RPG, puzzle…


> **Source of truth (cutover done):** the split `GameVerse-*` repos are
> the source for their areas; deploy sources were repointed to them
> (verified 2026-12-17). The main `Gameverse` repo holds only
> docs/games/packages/scripts (pre-split tree at tag `monorepo-final`)
> and is not the live runtime or shipping source. Local edits in this
> checkout are not uploaded or deployed until the owner approves a
> publish; production deployment always needs that explicit approval.

## Modules (build only what you need)

| Module | Path | CMake switch | What it does |
|---|---|---|---|
| Core | `engine/` | `GV_ENGINE_CORE` | ECS, math, scene loading, systems, quality/culling, isolation, glTF, GPU skinning, `.gvpkg` reader, cloud download policy |
| Runtime | `runtime/` | `GV_ENGINE_RUNTIME` | Package/module loader, physics, audio mixer, animation, input actions, memory arena, asset manager (budget/LRU), sandbox limits, multiplayer client state |
| SDK | `sdk/` | `GV_ENGINE_SDK` | Developer-facing API + validation (`gv/sdk.hpp`) |
| Sandbox | `sandbox/` | `GV_ENGINE_SANDBOX` | Capability sandbox, WASM validation + bounded interpreter |
| Visual IR | `visual/` | `GV_ENGINE_VISUAL` | Visual-scripting intermediate representation |
| Vulkan renderer | `renderer/vulkan/` | `GV_ENGINE_VULKAN` | Vulkan 1.0 2D/3D renderer, SPIR-V shaders, honest CPU fallback |
| Android platform | `platform/android/` | `GV_ENGINE_ANDROID` | Kotlin/JNI bridge (`com.gameverse.engine`), AAudio backend, touch/gamepad input |
| Desktop platform | `platform/desktop/` | `GV_ENGINE_DESKTOP` | Window (X11; Win32/Cocoa stubs, headless null), keyboard/mouse input, ALSA audio, Vulkan surface path |

## Build (desktop / CI)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Desktop host example: `./build/gv_desktop_host` (real window) or
`--headless --frames=60` (CI/tools). Desktop options:
`GV_DESKTOP_X11`, `GV_DESKTOP_ALSA`, `GV_DESKTOP_EXAMPLE`.

## Build (Android, NDK)

```sh
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DGV_ENGINE_ANDROID=ON -DGV_ENGINE_VULKAN=ON -DGV_ENGINE_TESTS=OFF
cmake --build build-android -j   # produces libgv_runtime.so
```

Kotlin integration lives in `platform/android/kotlin/com/gameverse/engine/`
(`NativeRuntime`, `GvPkg`, `GameActivity`, `GameSurfaceView`); copy or
depend on it from the host app and ship `libgv_runtime.so` in `jniLibs`.

## Use from another project

```cmake
find_package(GameVerseEngine 0.1 REQUIRED)
target_link_libraries(my_host gv::engine gv::runtime)
```

or as a submodule: `add_subdirectory(GameVerse-Engine)`.

## Versioning

SemVer (`gv/version.hpp`, currently **0.1.0**). Breaking module-API
change = major, new module/capability = minor, fix = patch. Game
packages declare a minimum engine version; hosts refuse packages that
need a newer engine. See `docs/VERSIONING.md` and `CHANGELOG.md`.

## Docs

- `docs/ARCHITECTURE.md` — module map, data flow, trust boundaries
- `docs/MODULE_API.md` — public API surface per module
- `docs/PACKAGE_FORMAT.md` — `.gvpkg` binary package
- `docs/VERSIONING.md` — SemVer + compatibility rules
- `docs/CONSUMING_FROM_GAMEVERSE.md` — how the GameVerse app consumes
  this repo (submodule / package dependency plan)

## Status / honest limits

Extracted from the GameVerse app repo (2026-12-17); cutover is done
and this split repo is the engine source (see banner above). Desktop tests pass
(see CHANGELOG). Vulkan/AAudio paths are compile-verified in CI and
need on-device verification per release. Sandbox execution is bounded
bytecode/WASM validation, not arbitrary native code — by design.
