// LibFuzzer target: sandbox descriptor validation + guest-string reads
// must never crash or accept on malformed/hostile input.
#include "gv/sandbox.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size > 65536) return 0;
  std::string s(reinterpret_cast<const char*>(data), size);
  gv::sandbox::ModuleDescriptor m;
  m.format = "wasm";
  m.abi_version = gv::sdk::kAbiVersion;
  m.sdk_version = 1;
  m.declared_capabilities =
      size >= 4 ? static_cast<std::uint32_t>(data[0]) |
                      (static_cast<std::uint32_t>(data[1]) << 8) |
                      (static_cast<std::uint32_t>(data[2]) << 16) |
                      (static_cast<std::uint32_t>(data[3]) << 24)
                : 0;
  m.memory_bytes = 1 << 20;
  m.stack_bytes = 32 << 10;
  m.module_bytes = 1000;
  // Split input into import module/name and an export name.
  std::size_t mid = s.size() / 2;
  m.imports = {{s.substr(0, mid), s.substr(mid)}};
  m.exports = {s, "gv_on_start"};
  (void)gv::sandbox::validateModule(m);
  (void)gv::sdk::validText(s);
  (void)gv::sdk::validId(s);
  std::vector<std::uint8_t> mem(data, data + size);
  std::string out;
  std::uint32_t offset = size >= 4 ? m.declared_capabilities : 0;
  (void)gv::sandbox::readGuestString(mem.data(), mem.size(), offset, 512, out);
  return 0;
}
