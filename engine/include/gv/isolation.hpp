#pragma once
// Crash-isolation helpers (Security Phase 5).
// Honest scope: untrusted developer code NEVER runs as native code in this
// process (it runs in the WASM/bytecode sandbox), so there is no native
// crash to catch from it. What these helpers isolate is the host side:
// an exception escaping a host callback, visual-IR host hook, or engine
// subsystem must become a safe script/module failure, never propagate
// across the sandbox boundary or take down the game loop. A module that
// faults repeatedly is quarantined (circuit breaker) until the host --
// and only the host -- resets it.
#include <cstdint>
#include <utility>

namespace gv::isolation {

enum class CallStatus { Ok, Fault, Quarantined };

// Run trusted host code; any exception becomes `false`, never propagates.
template <typename F>
bool safeCall(F&& fn) noexcept {
  try {
    fn();
    return true;
  } catch (...) {
    return false;
  }
}

// Circuit breaker: trips after `threshold` consecutive faults. Success
// clears the consecutive count but never un-trips; only reset() (host
// action, e.g. player re-enters the game / module reloaded) does.
class FaultLatch {
 public:
  explicit FaultLatch(std::uint32_t threshold = 3)
      : threshold_(threshold == 0 ? 1 : threshold) {}
  bool tripped() const { return tripped_; }
  std::uint32_t consecutiveFaults() const { return faults_; }
  std::uint64_t totalFaults() const { return total_; }
  // Returns true if this fault tripped (or had already tripped) the latch.
  bool recordFault() {
    ++faults_;
    ++total_;
    if (faults_ >= threshold_) tripped_ = true;
    return tripped_;
  }
  void recordSuccess() { faults_ = 0; }
  void reset() {
    tripped_ = false;
    faults_ = 0;
  }

 private:
  std::uint32_t threshold_, faults_ = 0;
  std::uint64_t total_ = 0;
  bool tripped_ = false;
};

// Invoke `fn` under a latch: quarantined modules are not called at all.
template <typename F>
CallStatus invokeIsolated(FaultLatch& latch, F&& fn) noexcept {
  if (latch.tripped()) return CallStatus::Quarantined;
  if (!safeCall(std::forward<F>(fn))) {
    latch.recordFault();
    return CallStatus::Fault;
  }
  latch.recordSuccess();
  return CallStatus::Ok;
}

}  // namespace gv::isolation
