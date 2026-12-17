# Runtime modules

Generic C++20 runtime modules in namespace `gv::runtime`, library target
`gv_runtime` (alias `gv::runtime`). **No game/application concepts** — no
specific titles, characters, currencies, or gameplay rules; callers map
their own concepts onto these primitives. Existing `engine/`, `sdk/`,
`sandbox/`, and `visual/` code is untouched and independent.

Build/test (from repo root):

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build -R gv_runtime_tests --output-on-failure
```

## Modules

| Header | Contents |
|---|---|
| `gv/runtime/core.hpp` | `Result<T>`/`Status`/`Error`, `Vec3`/`Quat`/`Transform`, FNV-1a + CRC32, deterministic `Rng` (SplitMix64), `FixedStepClock`, generational `Handle` + `SlotMap` |
| `gv/runtime/memory_arena.hpp` | Fixed-capacity bump `Arena` (alignment, checkpoint/rollback, peak stats, RAII `ArenaScope`); never grows, overflow returns `nullptr` |
| `gv/runtime/package.hpp` | `GVPK` package + `GVMD` module binary formats (below), deterministic writer, bounds-checked loader, path validation |
| `gv/runtime/physics.hpp` | `PhysicsWorld`: dynamic/static box+sphere bodies, gravity, restitution/friction, sensors, layer/mask, sweep broadphase, raycast, overlap query, contacts, `supported` flag |
| `gv/runtime/audio.hpp` | `IAudioBackend` interface + recording `NullAudioBackend`, `AudioEngine` (buffers, capped voice pool with priority stealing, 8 buses, fades, spatial attenuation/pan), PCM16 stereo mixer kernel |
| `gv/runtime/animation.hpp` | Scalar/Vec3/Quat keyframe tracks, `Clip` (per-target tracks + markers), `AnimationPlayer` (loop/ping-pong/once, crossfade, marker events), pose blending, `Skeleton` world transforms |
| `gv/runtime/input.hpp` | Opaque controls (key/mouse/gamepad/touch), per-frame pressed/released edges, axis deadzone+smoothing, pointer deltas, named action bindings, binary event serialize/deserialize for replay |
| `gv/runtime/asset_manager.hpp` | Named byte assets, generational handles, refcounts (+ RAII `AssetRef`), byte budget with LRU eviction of unreferenced assets, sync `acquire` / queued `request`+`pump` loading via `IAssetSource`, stats |
| `gv/runtime/sandbox_limits.hpp` | `SandboxLimits` with hard ceilings, per-call `SandboxBudget` (fuel, memory, depth guard, host calls, output, deadline), deny-by-default import validation |
| `gv/runtime/multiplayer.hpp` | Client state only: session machine, peers+timeouts, sequence/ack-bitfield tracking, RTT/jitter, reconnect backoff, bounded outbound queue, entity snapshot interpolation/extrapolation, `GVMP` packet envelope, loopback transport |
| `gv/runtime/runtime.hpp` | `Runtime` facade owning all subsystems, stepped on the fixed-step clock (sandbox reset → physics → animation → multiplayer → audio → asset pump) |

## Binary formats (all little-endian, version 1)

**Package `GVPK`** — header 32B: magic, version u16, headerSize u16,
flags u32 (must be 0), entryCount u32, directoryOffset u64, totalSize u64.
Directory records: nameLen u16, kind u16 (`Module`/`Asset`/`Manifest`/`Data`),
offset u64, size u64, crc32 u32, reserved u32×2, then name bytes. Blobs are
8-byte aligned, must not overlap header/directory/each other; names are
relative `/`-paths (no `..`, absolute, backslash, or control characters);
CRC verified on load by default; entry/package/count caps enforced.
`PackageWriter` output is deterministic (entries sorted by name).

**Module `GVMD`** (a package entry of kind `Module`) — header 44B: magic,
version u16, headerSize u16, abiVersion u32, flags u32 (0), importCount u32,
exportCount u32, memoryBytes u32, stackBytes u32, stringsOffset u32,
codeOffset u32, codeSize u32. Then import/export name tables
(`{len u16, bytes}`, symbol charset `[A-Za-z0-9_.$]`, no duplicates), then
opaque code bytes. `parseModule` validates against `SandboxLimits` and an
optional import allowlist. **The loader never executes code** — execution
belongs to a sandboxed interpreter host; there is deliberately no native
code loading path.

**Packet `GVMP`** — header 28B: magic, version u8, type u8, headerSize u16,
sequence u32, ack u32, ackBits u32, payloadLen u32, crc32 u32 (CRC over the
header with the CRC field zeroed, then payload), then payload (≤64KiB).

**Input events** — u32 count, then per event `{kind u8, reserved u8[3],
code u32, valueBits u32, timestampMs u64}`.

## Honest scope

- Audio: interface + null backend + mixer math only; no device output
  (platform backend pending). Multiplayer: client state + loopback only;
  no sockets/transport implementation. Physics: boxes/spheres, no joints
  or continuous collision (fast bodies can tunnel — substep if needed).
- Sandbox budget *accounts* for a module call; it does not execute modules.
- Tests (`tests/runtime_test.cpp`, ctest `gv_runtime_tests`) use always-on
  checks (not `assert`), including corrupt/truncated package, module, and
  packet inputs.
