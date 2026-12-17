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
