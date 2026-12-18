#pragma once
// Sandbox limits + per-call budget accounting for untrusted modules.
// This module only *accounts*; it never executes module code. Hard ceilings
// clamp any caller-supplied limits so a buggy/hostile caller cannot widen
// the sandbox. The first violation latches until the next beginCall().
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "gv/runtime/core.hpp"

namespace gv::runtime {

struct SandboxLimits {
  std::uint64_t fuel = 200'000;              // abstract steps per call
  std::uint64_t memoryBytes = 4ull << 20;    // linear memory cap
  std::uint64_t stackBytes = 64ull << 10;
  std::uint32_t maxImports = 64;
  std::uint32_t maxExports = 64;
  std::uint64_t maxModuleBytes = 2ull << 20;
  std::uint32_t callDepth = 32;
  std::uint32_t hostCalls = 10'000;          // per call
  std::uint64_t outputBytes = 256ull << 10;  // per call
  std::uint64_t wallTimeMs = 100;            // per call deadline budget
};

inline SandboxLimits sandboxHardCeilings() {
  SandboxLimits c;
  c.fuel = 10'000'000;
  c.memoryBytes = 16ull << 20;
  c.stackBytes = 256ull << 10;
  c.maxImports = 128;
  c.maxExports = 128;
  c.maxModuleBytes = 8ull << 20;
  c.callDepth = 64;
  c.hostCalls = 100'000;
  c.outputBytes = 1ull << 20;
  c.wallTimeMs = 1'000;
  return c;
}

inline SandboxLimits clampSandboxLimits(SandboxLimits lim) {
  const SandboxLimits c = sandboxHardCeilings();
  auto cap = [](auto v, auto hi) { return v > hi ? hi : v; };
  lim.fuel = cap(lim.fuel, c.fuel);
  lim.memoryBytes = cap(lim.memoryBytes, c.memoryBytes);
  lim.stackBytes = cap(lim.stackBytes, c.stackBytes);
  lim.maxImports = cap(lim.maxImports, c.maxImports);
  lim.maxExports = cap(lim.maxExports, c.maxExports);
  lim.maxModuleBytes = cap(lim.maxModuleBytes, c.maxModuleBytes);
  lim.callDepth = cap(lim.callDepth, c.callDepth);
  lim.hostCalls = cap(lim.hostCalls, c.hostCalls);
  lim.outputBytes = cap(lim.outputBytes, c.outputBytes);
  lim.wallTimeMs = cap(lim.wallTimeMs, c.wallTimeMs);
  return lim;
}

enum class SandboxViolation {
  None = 0,
  FuelExhausted,
  MemoryExceeded,
  CallDepthExceeded,
  HostCallLimit,
  OutputLimit,
  DeadlineExceeded,
};

class SandboxBudget {
 public:
  explicit SandboxBudget(const SandboxLimits& limits = {})
      : limits_(clampSandboxLimits(limits)) {}

  const SandboxLimits& limits() const { return limits_; }
  SandboxViolation violation() const { return violation_; }
  bool violated() const { return violation_ != SandboxViolation::None; }

  // Start accounting for one module call. nowMs is a caller-supplied
  // monotonic clock (injectable for tests; the budget never reads a clock).
  void beginCall(std::uint64_t nowMs) {
    fuelUsed_ = 0;
    hostCalls_ = 0;
    outputUsed_ = 0;
    depth_ = 0;
    deadlineMs_ = nowMs + limits_.wallTimeMs;
    violation_ = SandboxViolation::None;
  }

  bool consumeFuel(std::uint64_t steps) {
    if (violated()) return false;
    if (steps > limits_.fuel - fuelUsed_) return trip(SandboxViolation::FuelExhausted);
    fuelUsed_ += steps;
    return true;
  }
  std::uint64_t fuelRemaining() const { return limits_.fuel - fuelUsed_; }

  bool allocateMemory(std::uint64_t bytes) {
    if (violated()) return false;
    if (bytes > limits_.memoryBytes - memoryUsed_)
      return trip(SandboxViolation::MemoryExceeded);
    memoryUsed_ += bytes;
    if (memoryUsed_ > memoryPeak_) memoryPeak_ = memoryUsed_;
    return true;
  }
  void releaseMemory(std::uint64_t bytes) {
    memoryUsed_ = bytes > memoryUsed_ ? 0 : memoryUsed_ - bytes;
  }
  std::uint64_t memoryUsed() const { return memoryUsed_; }
  std::uint64_t memoryPeak() const { return memoryPeak_; }

  bool hostCall() {
    if (violated()) return false;
    if (hostCalls_ >= limits_.hostCalls)
      return trip(SandboxViolation::HostCallLimit);
    ++hostCalls_;
    return true;
  }
  bool writeOutput(std::uint64_t bytes) {
    if (violated()) return false;
    if (bytes > limits_.outputBytes - outputUsed_)
      return trip(SandboxViolation::OutputLimit);
    outputUsed_ += bytes;
    return true;
  }
  bool checkDeadline(std::uint64_t nowMs) {
    if (violated()) return false;
    if (nowMs > deadlineMs_) return trip(SandboxViolation::DeadlineExceeded);
    return true;
  }

  // RAII call-depth guard: enter() fails (and latches) past the depth cap.
  class DepthGuard {
   public:
    explicit DepthGuard(SandboxBudget& budget) : budget_(budget) {
      ok_ = budget_.enterDepth();
    }
    ~DepthGuard() {
      if (ok_) budget_.leaveDepth();
    }
    DepthGuard(const DepthGuard&) = delete;
    DepthGuard& operator=(const DepthGuard&) = delete;
    bool ok() const { return ok_; }

   private:
    SandboxBudget& budget_;
    bool ok_ = false;
  };
  std::uint32_t depth() const { return depth_; }

 private:
  bool trip(SandboxViolation v) {
    if (violation_ == SandboxViolation::None) violation_ = v;
    return false;
  }
  bool enterDepth() {
    if (violated()) return false;
    if (depth_ >= limits_.callDepth)
      return trip(SandboxViolation::CallDepthExceeded);
    ++depth_;
    return true;
  }
  void leaveDepth() {
    if (depth_ > 0) --depth_;
  }

  SandboxLimits limits_;
  SandboxViolation violation_ = SandboxViolation::None;
  std::uint64_t fuelUsed_ = 0, memoryUsed_ = 0, memoryPeak_ = 0;
  std::uint64_t outputUsed_ = 0, deadlineMs_ = 0;
  std::uint32_t hostCalls_ = 0, depth_ = 0;
};

// Deny-by-default import check: every import must be in the host allowlist
// (exact match). Names are not echoed into the error (log-injection safe).
inline Status validateImports(const std::vector<std::string>& imports,
                              const std::unordered_set<std::string>& allowed,
                              const SandboxLimits& limits) {
  if (imports.size() > clampSandboxLimits(limits).maxImports)
    return fail(ErrorCode::BudgetExceeded, "too many imports");
  std::unordered_set<std::string> seen;
  for (const auto& name : imports) {
    if (name.empty() || name.size() > 128)
      return fail(ErrorCode::InvalidArgument, "invalid import name");
    if (!seen.insert(name).second)
      return fail(ErrorCode::AlreadyExists, "duplicate import");
    if (!allowed.contains(name))
      return fail(ErrorCode::PermissionDenied, "import not allowlisted");
  }
  return {};
}

}  // namespace gv::runtime
