# Native textured render + runtime kernel/save (2026-12-17)

Implemented locally in `Gameverse` and mirrored in `GameVerse-Engine`.
**Not built into an APK, not published, not device-tested.** Headless
proof only (below); a phone build must verify Vulkan presentation,
texture orientation, character facing/scale and FPS before any
gameplay claim.

## What was there before (audit)

- Vulkan renderer: instance/device/swapchain/depth/render-pass +
  push-constant MVP pipeline drawing a rotating triangle + quad.
  No descriptors, textures, scene geometry or character.
- `gv/session.hpp`: package scene load, protected Boy/Girl movement/
  pose/camera, declared HUD/input/multiplayer, area-streamed draw
  list (boxes **without** texture names), proximity-voice policy.
- `gv/gvchar.hpp`: `.gvchar` parse, pose sampling/blending, CPU-skin
  bounds. No mesh extraction, no drawing.
- Runtime (`gv/runtime/*`): core/physics/animation/audio/input/
  asset/multiplayer/sandbox/package. **No kernel** executing the
  declared `scene.runtime` (variables/formulas/zones/events/input
  actions/quests) and **no save** system; HUD `vars.*` resolved to 0.

## What landed

### Textured scene render path
- `native/engine/include/gv/scene_render.hpp` (Engine:
  `engine/include/gv/scene_render.hpp`): merged box mesh from the
  session draw list, batched by declared texture, UV tiled 1/metre,
  procedural tileable textures for declared names
  (grass/wood/stone/metal/brick/lava/checker/none; unknown → visible
  neutral checker), box-filter mip chains, Vulkan view-projection
  from the orbit camera (far plane covers the streaming radius).
- Session draw list now carries declared texture names; pose
  prev/blend state exposed for crossfading; `teleport()` for kernel
  effects; `player.health` etc. resolve from kernel vars.
- Vulkan (`vulkan_renderer.{hpp,cpp}`, both repos): descriptor
  layouts/pool, sampler, sRGB texture upload with staging + blit mip
  generation (UNORM/single-mip fallback reported in log), scene +
  skinned pipelines, per-frame-slot dynamic buffers (rewritten only
  after that slot's fence), sky clear colour + declared fog, one
  directional light. MVP scene remains for the no-package host test.
- Shaders: `shaders/scene.vert`, `shaders/skinned.vert`,
  `shaders/scene.frag` (GLSL reference) + hand-assembled SPIR-V 1.0
  via `tools/build_shaders.py` (no glslang on the build VM; same
  approach as the MVP shaders). Push constants 112 B
  `{mat4 mvp; vec4 fogColor; vec4 camPos; vec4 params}`; texture
  set0/binding0; bones UBO set0/binding1 `mat4[64]`.

### Boy/Girl CPU/GPU skinned render abstraction
- `GvChar::sectionBytes()` + `nrm`/`uv` sections now required.
- `extractCharacterMesh()` → GPU-ready skinned vertices
  (pos/normal/uv/joints u8x4/weights u8x4, 40 B), index validation.
- GPU path: `packBones()` (64-joint UBO, identity-padded; shipped
  rigs are 52 joints) + vertex-shader 4-influence blend.
- CPU path: `cpuSkin()` identical blend into textured scene
  vertices, drawn through the scene pipeline. Chosen automatically
  when the GPU path is unavailable (`chooseSkinningPath`).
- Atlas: shell decodes `boy/girl-rigged.webp` → RGBA8 →
  `NativeRuntime.loadCharacterTexture`. Until then a neutral
  fallback atlas is used and status says so.
- Character model: feet at session position, facing yaw, 1.7 m
  height (`.gvchar` space is height ~1.0).

### Runtime kernel + save
- `runtime/include/gv/runtime/json.hpp`: bounded JSON parser
  (size/depth/node/string caps, fail-closed).
- `runtime/{include/gv/runtime,kernel.hpp,src/kernel.cpp}`:
  executes declared `scene.runtime` — variables (min/max/save),
  formulas (expression evaluator: arithmetic/comparison/logic/
  ternary, `vars.*`, `player.health/stamina/items/currencies`,
  `quest(id).*`, `entity(id).distance`, min/max/clamp/floor/ceil/
  abs/sqrt/pow; div-by-zero and unknowns → 0, cycle-guarded),
  player stats/regen/inventory (slot capacity)/currencies, zones
  (box/sphere enter/exit, whileInside at 1 Hz), events
  (start/second/custom/playerDeath, once/when), input actions
  (session trigger ids + declared `when` + instruction list),
  quests (autoStart/stages/rewards/repeatable), instructions
  (set/add/multiply/clamp/give/take/heal/damage/message with
  `{vars.x}` interpolation/sound/vfx/animation/dialogue/spawn/
  teleport/setComponent/emit/if/wait/questAdvance/questComplete/
  score/save/win/lose). Unknown ops dropped + counted. Effects the
  kernel cannot perform are queued for the host, never faked.
  Op/tick, wait, effect and declaration counts are bounded.
- `runtime/{include/gv/runtime/save.hpp,src/save.cpp}`:
  `GVSAVE1` + length + CRC32 + JSON payload containing only
  declared save fields / `save:true` variables / player /
  inventory / currencies / quest state. Restore validates
  magic/length/CRC/version and clamps through declared bounds;
  tampered saves are rejected leaving initial state.
- JNI host: kernel loads at launch, local save
  (`<package>.gvsave`) restored/written on save op/autosave/exit,
  kernel ticks with session fired actions, effects applied
  (message/teleport/save/win/lose; sound/vfx/dialogue/spawn have no
  presentation layer yet and are not faked), HUD vars from kernel,
  scene mesh rebuilt on >16 m movement or 2 s age, status lines
  report kernel/save/scene/skinning path actually presented.

## Headless proof (this VM)

- Gameverse native: `ctest` 15/15 pass, incl. new
  `gv_scene_render_tests` (real boy/girl `.gvchar`: 52 joints, all
  7 poses GPU-pack + CPU-skin, height sane) and
  `gv_kernel_save_tests` (all 5 `games/runtime-fixtures/*.scene.json`
  load/tick/save/restore; tamper rejection).
- GameVerse-Engine: `ctest` 13/13 pass (same new tests; session +
  gvchar + scene_loader/physics/bounds synced from Gameverse —
  Engine was an older fork).
- ASan+UBSan build: scene_render/kernel_save/session tests pass
  with real assets/fixtures.
- `vulkan_renderer.cpp` + `jni_bridge.cpp` compile clean
  (`-Wall -Wextra`) against real Khronos Vulkan headers with
  Android/JNI stubs (both repos). Kotlin was **not** compiled
  (no JDK/Android SDK on this VM).
- Host SPIR-V structure tests pass (entry points, descriptor
  binding decorations).

## Honest limits / device checklist

- No APK build, no publish/upload (per owner stop order).
- Vulkan presentation, SPIR-V acceptance by Mali/Adreno drivers,
  texture/UV orientation, character facing, atlas orientation,
  winding (cull mode is NONE until verified), FPS on Samsung M12:
  all unverified until a device build.
- Scene geometry is boxes only (scene format v4); package-supplied
  texture images are not in the format yet — declared names map to
  procedural textures. Arbitrary developer meshes remain future work.
- Save is local file only; cloud save sync is not wired in the
  native host yet. Sound/vfx/dialogue/spawn kernel effects have no
  presentation layer yet. Entity distances are host-supplied and
  currently unset (range checks fail closed).
- Kernel `whileInside` runs at 1 Hz (declared amounts treated as
  per-second); if Studio semantics differ, adjust in one place.
