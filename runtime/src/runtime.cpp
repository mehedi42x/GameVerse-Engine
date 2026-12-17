#include "gv/runtime/runtime.hpp"

namespace gv::runtime {

int Runtime::stepFrame(double frameDtSeconds,
                       const std::function<void(std::uint64_t)>& onStep) {
  int steps = clock_.advance(frameDtSeconds);
  float dt = static_cast<float>(clock_.stepSeconds());
  for (int i = 0; i < steps; ++i) {
    if (onStep) onStep(clock_.totalSteps() - steps + i);
    sandbox_.beginCall(simTimeMs());
    physics_.step(dt);
    animation_.update(dt);
    multiplayer_.update(simTimeMs());
    audio_.update(dt);
    assets_.pump(4);
  }
  return steps;
}

}  // namespace gv::runtime
