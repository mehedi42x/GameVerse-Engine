#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "gv/bounds.hpp"
namespace gv {
using Entity = std::uint32_t;
inline constexpr Entity kInvalidEntity = 0;
// Bounded registry: creation past the cap (or id exhaustion) returns
// kInvalidEntity instead of growing without limit or wrapping ids onto
// live entities (id reuse would let a script address another object).
class Registry {
  Entity next_ = 1;
  std::size_t cap_;
  std::vector<Entity> alive_;

 public:
  explicit Registry(std::size_t cap = bounds::kMaxEntities) : cap_(cap) {}
  Entity create() {
    if (next_ == kInvalidEntity || alive_.size() >= cap_)
      return kInvalidEntity;
    Entity e = next_;
    next_ = (next_ == UINT32_MAX) ? kInvalidEntity : next_ + 1;
    alive_.push_back(e);
    return e;
  }
  bool destroy(Entity e) {
    for (auto it = alive_.begin(); it != alive_.end(); ++it)
      if (*it == e) { alive_.erase(it); return true; }
    return false;
  }
  bool alive(Entity e) const {
    if (e == kInvalidEntity) return false;
    for (auto a : alive_) if (a == e) return true;
    return false;
  }
  std::size_t count() const { return alive_.size(); }
  std::size_t capacity() const { return cap_; }
};
}  // namespace gv
