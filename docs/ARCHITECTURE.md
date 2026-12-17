# Architecture

The engine is a **host**, like an operating system. It contains no game
concepts: no genre, rules, content, characters or currencies. A game is
a package (`.gvpkg`) declaring its own entities, formulas, assets and
logic; the engine loads, sandboxes, renders, simulates and executes it.

```
Host app (Kotlin UI / any shell)
  └─ platform/android  JNI bridge, AAudio, touch/gamepad input
       └─ renderer/vulkan   Vulkan 1.0 2D/3D, CPU fallback
       └─ runtime/*         package, physics, audio, animation, input,
                            memory, asset, sandbox limits, multiplayer
       └─ engine/           ECS, scene, systems, isolation, glTF
            ├─ sdk/         developer API + validation
            ├─ sandbox/     capability sandbox, WASM validation/interpreter
            └─ visual/      visual-scripting IR
Game package (.gvpkg) — all game rules/formulas/assets live here
```

Trust boundary: package code never runs as native code. Logic runs in
the bounded sandbox (fuel/memory/depth/host-call budgets, deny-by-
default imports); assets are bounds-checked; package paths are
validated against traversal; hashes fail closed.

## Platforms: Android + Desktop

Two host platforms, same engine/runtime/packages:

```
Android host                     Desktop host (Linux/Windows/macOS)
  platform/android                 platform/desktop  (gv::platform::desktop)
    Kotlin/JNI, AAudio,              window (X11 real; Win32/Cocoa stubs
    touch/gamepad                    returning Unavailable; headless null)
  renderer/vulkan                  input: keyboard/mouse -> runtime input
    ANativeWindow surface            audio: ALSA via dlopen (Linux),
                                     honest Null fallback, no fake sound
                                   Vulkan surface: required extensions +
                                     vkCreate*SurfaceKHR via proc loader
        \                               /
         renderer/vulkan + runtime/* + engine/  (shared, no game concepts)
```

Desktop CMake: `GV_ENGINE_DESKTOP` (default ON off-Android),
`GV_DESKTOP_X11`, `GV_DESKTOP_ALSA`, `GV_DESKTOP_EXAMPLE`
(`gv_desktop_host`, `--headless --frames=N`). A game package runs
unchanged on both platforms; only the host shell differs.
