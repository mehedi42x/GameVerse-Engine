#include "gv/runtime/core.hpp"

// Anchor translation unit for the header-defined core primitives; also
// exposes the runtime version as a linkable symbol for ABI checks.
namespace gv::runtime {
extern "C" const char* gvRuntimeVersionString() { return "0.1.0"; }
}  // namespace gv::runtime
