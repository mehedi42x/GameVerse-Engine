#pragma once
// Declared-field save system for the runtime kernel.
//
// Format: "GVSAVE1\0" + u32 payloadLen + u32 crc32(payload) +
// payload JSON. The payload contains ONLY what the game declared:
// variables with save:true, the save.fields paths (vars.*,
// player.health/stamina, player.inventory, player.currencies,
// quest.state), plus kernel metadata (save version, elapsed).
// Nothing else about the player/session is persisted, and restore
// clamps every value through the kernel's declared bounds -- a
// tampered save cannot exceed declared min/max, invent variables,
// or resurrect undeclared quests. Corrupt/truncated/wrong-version
// saves fail closed with a reason; the kernel keeps its declared
// initial state.
//
// Storage is the host's job (file / cloud): this layer converts
// kernel <-> bytes only, so it is fully testable headlessly. The
// Android host writes bytes beside the downloaded package and
// requests cloud sync through the existing backend save endpoint
// when available (never silently: status reports which happened).
#include <cstdint>
#include <string>
#include <vector>

#include "gv/runtime/kernel.hpp"

namespace gv::runtime {

inline constexpr std::size_t kMaxSaveBytes = 1u << 20;

struct SaveResult {
  bool ok = false;
  std::string error;
  std::vector<std::uint8_t> bytes;  // serialize only
  int restoredFields = 0;           // restore only
};

// Serialize the kernel's declared save state.
SaveResult serializeSave(const Kernel& kernel);
// Restore into a kernel that already loaded the same declaration.
// expectedVersion must match the payload's declared save version
// (pass kernel.saveVersion()).
SaveResult restoreSave(Kernel& kernel,
                       const std::vector<std::uint8_t>& bytes);

}  // namespace gv::runtime
