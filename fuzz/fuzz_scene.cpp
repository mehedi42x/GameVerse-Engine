// LibFuzzer target: scene/package parser must never crash on malformed input.
#include "gv/scene_loader.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size > 1'000'000) return 0;
  std::string js(reinterpret_cast<const char*>(data), size);
  auto sc = gv::SceneLoader::load(js);
  if (sc.ok) (void)gv::SceneLoader::solids(sc);
  return 0;
}
