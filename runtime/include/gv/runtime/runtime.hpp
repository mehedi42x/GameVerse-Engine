#pragma once
// Runtime facade: owns the generic subsystems and advances them on a
// fixed-step clock. Order per fixed step: sandbox budget reset, physics,
// animation, multiplayer, audio. Input edges are per rendered frame
// (beginFrame/endFrame are the caller's, around event delivery).
#include <cstdint>
#include <functional>

#include "gv/runtime/animation.hpp"
#include "gv/runtime/asset_manager.hpp"
#include "gv/runtime/audio.hpp"
#include "gv/runtime/core.hpp"
#include "gv/runtime/input.hpp"
#include "gv/runtime/kernel.hpp"
#include "gv/runtime/save.hpp"
#include "gv/runtime/memory_arena.hpp"
#include "gv/runtime/multiplayer.hpp"
#include "gv/runtime/physics.hpp"
#include "gv/runtime/sandbox_limits.hpp"

namespace gv::runtime {

struct RuntimeConfig {
  double fixedStepSeconds = 1.0 / 60.0;
  int maxStepsPerFrame = 5;
  std::size_t arenaBytes = 4ull << 20;
  std::size_t assetBudgetBytes = 64ull << 20;
  std::size_t maxVoices = 32;
  Vec3 gravity{0, -9.81f, 0};
  SandboxLimits sandbox{};
};

class Runtime {
 public:
  explicit Runtime(RuntimeConfig config = {}, IAudioBackend* audioBackend = nullptr)
      : config_(config),
        clock_(config.fixedStepSeconds, config.maxStepsPerFrame),
        arena_(config.arenaBytes),
        physics_(config.gravity),
        audio_(audioBackend ? *audioBackend : nullAudio_, config.maxVoices),
        assets_(config.assetBudgetBytes),
        sandbox_(config.sandbox) {}
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  // Advance by one rendered frame; onStep (if given) runs before each
  // fixed simulation step with the step index. Returns steps executed.
  int stepFrame(double frameDtSeconds,
                const std::function<void(std::uint64_t)>& onStep = {});

  FixedStepClock& clock() { return clock_; }
  Arena& arena() { return arena_; }
  InputState& input() { return input_; }
  InputMap& inputMap() { return inputMap_; }
  PhysicsWorld& physics() { return physics_; }
  AnimationPlayer& animation() { return animation_; }
  AudioEngine& audio() { return audio_; }
  AssetManager& assets() { return assets_; }
  MultiplayerClient& multiplayer() { return multiplayer_; }
  SandboxBudget& sandbox() { return sandbox_; }
  Kernel& kernel() { return kernel_; }
  NullAudioBackend& nullAudioBackend() { return nullAudio_; }
  std::uint64_t simTimeMs() const {
    return static_cast<std::uint64_t>(clock_.simulatedSeconds() * 1000.0);
  }

 private:
  RuntimeConfig config_;
  FixedStepClock clock_;
  Arena arena_;
  InputState input_;
  InputMap inputMap_;
  PhysicsWorld physics_;
  AnimationPlayer animation_;
  NullAudioBackend nullAudio_;  // must precede audio_ (referenced by it)
  AudioEngine audio_;
  AssetManager assets_;
  MultiplayerClient multiplayer_;
  SandboxBudget sandbox_;
  Kernel kernel_;
};

}  // namespace gv::runtime
