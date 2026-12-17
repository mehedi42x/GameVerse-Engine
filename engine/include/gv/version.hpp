#pragma once
// GameVerse Engine version. SemVer: breaking module-API change = major,
// new module/capability = minor, fix = patch. Game packages declare the
// minimum engine version they need; hosts refuse newer-than-host packages.
#define GV_ENGINE_VERSION_MAJOR 0
#define GV_ENGINE_VERSION_MINOR 1
#define GV_ENGINE_VERSION_PATCH 0
#define GV_ENGINE_VERSION "0.1.0"
namespace gv {
inline constexpr int kEngineVersionMajor = GV_ENGINE_VERSION_MAJOR;
inline constexpr int kEngineVersionMinor = GV_ENGINE_VERSION_MINOR;
inline constexpr int kEngineVersionPatch = GV_ENGINE_VERSION_PATCH;
}  // namespace gv
