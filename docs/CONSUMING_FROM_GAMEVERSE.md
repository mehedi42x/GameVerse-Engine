# Consuming from the GameVerse app

Goal: the app contains no engine copy; it depends on this repo, so
engine updates land here once and the app picks a version.

## Option A — git submodule (recommended first)
```sh
# in mehedi42x/Gameverse
git submodule add https://github.com/mehedi42x/GameVerse-Engine.git engine
git -C engine checkout v0.1.0        # pin an engine release tag
```
Android Gradle/CMake: `add_subdirectory(engine)` with
`GV_ENGINE_ANDROID=ON GV_ENGINE_VULKAN=ON`, link `gv_runtime_android`
(output `libgv_runtime.so`), add
`engine/platform/android/kotlin` to the Kotlin source set.
Update = bump the submodule pointer to a newer tag + rebuild APK.
Rollback = check out the previous tag. The app's own UI/backend/
account code stays in the app repo, untouched.

## Option B — installed package
```sh
cmake -S GameVerse-Engine -B build -DCMAKE_INSTALL_PREFIX=/opt/gv-engine
cmake --build build && cmake --install build
```
Host CMake: `find_package(GameVerseEngine 0.1 REQUIRED)`, link
`gv::engine` and/or individual `gv::runtime::<module>` targets.

## Rules
- App never edits engine code in place; fixes go to this repo, get a
  module version bump + tag, then the app bumps its pin.
- Engine never learns app/game concepts; new capability = new module
  or minor version here, game rules stay in game packages.
