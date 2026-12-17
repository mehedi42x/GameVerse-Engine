# Versioning — every module separate

Each module has its **own semantic version** and its **own git tag**, so
one module can update without forcing the others.

- Manifest: `modules.json` (name, version, CMake target, path, deps).
- CMake: each runtime module is an independent target
  (`gv::runtime::physics`, `gv::runtime::audio`, …) carrying
  `GV_MODULE_NAME` / `GV_MODULE_VERSION` properties. Hosts link only
  the modules they need; `gv::runtime` is the everything umbrella.
- Tag convention: `<module>/v<version>`
  - `engine-core/v0.1.0`, `runtime-physics/v0.2.0`,
    `renderer-vulkan/v0.1.1`, `platform-android/v0.3.0`, …
  - Whole-engine release tag: `v<engineVersion>` (e.g. `v0.1.0`).
- SemVer per module: breaking API change = major, new capability =
  minor, fix = patch. A module may only depend on modules listed in
  `modules.json`; dependency cycles are forbidden.
- Bump procedure: change version in `modules.json` **and** the module's
  CMake declaration together, add a `CHANGELOG.md` entry under that
  module, run `python3 scripts/check_modules.py`, tag
  `<module>/v<new-version>` after merge.
- Game packages declare the minimum engine version they need; a host
  refuses a package needing a newer engine (fail closed, clear error).
