# Module API (public surface)

Link only what you need; every module is versioned separately
(`modules.json`, `docs/VERSIONING.md`).

| Target | Headers | Surface |
|---|---|---|
| `gv::engine` | `gv/engine.hpp`, `gv/ecs.hpp`, `gv/math.hpp`, `gv/scene_loader.hpp`, `gv/systems.hpp`, `gv/renderer.hpp`, `gv/gpu_renderer.hpp`, `gv/physics.hpp`, `gv/audio.hpp`, `gv/gltf_loader.hpp`, `gv/gpu_skinning.hpp`, `gv/gvpkg.hpp`, `gv/cloud_download.hpp`, `gv/quality.hpp`, `gv/bounds.hpp`, `gv/isolation.hpp`, `gv/version.hpp` | Core engine, scene/entity systems, package reader, cloud policy |
| `gv::runtime::core` | `gv/runtime/core.hpp` | Result/Status, math types, hashing, RNG, fixed-step clock, handles |
| `gv::runtime::memory` | `gv/runtime/memory_arena.hpp` | Fixed-capacity arena, checkpoint/rollback |
| `gv::runtime::sandbox` | `gv/runtime/sandbox_limits.hpp` | Budgets + deny-by-default import validation |
| `gv::runtime::package` | `gv/runtime/package.hpp` | GVPK/GVMD binary package + module loader |
| `gv::runtime::physics` | `gv/runtime/physics.hpp` | Bodies, sensors, raycast, contacts |
| `gv::runtime::audio` | `gv/runtime/audio.hpp` | Backend interface, buses, voices, mixer |
| `gv::runtime::animation` | `gv/runtime/animation.hpp` | Tracks, clips, crossfade, skeleton |
| `gv::runtime::input` | `gv/runtime/input.hpp` | Actions/axes, edges, replay events |
| `gv::runtime::asset` | `gv/runtime/asset_manager.hpp` | Budget/LRU asset cache, async pump |
| `gv::runtime::multiplayer` | `gv/runtime/multiplayer.hpp` | Session, ack/RTT, snapshot interpolation |
| `gv::runtime::facade` / `gv::runtime` | `gv/runtime/runtime.hpp` | Fixed-step runtime facade over all modules |
| SDK headers | `gv/sdk.hpp`, `gv/sdk_validation.hpp` | Developer API + validation |
| Sandbox headers | `gv/sandbox.hpp`, `gv/wasm_runtime.hpp`, `gv/wasm_interpreter.hpp` | Capability sandbox, WASM gate/interpreter |
| Visual IR | `gv/visual_ir.hpp` | Visual-scripting IR |
| Android | `platform/android/kotlin/com/gameverse/engine/` | `NativeRuntime`, `GvPkg`, `GameActivity`, `GameSurfaceView` (JNI `libgv_runtime.so`) |
