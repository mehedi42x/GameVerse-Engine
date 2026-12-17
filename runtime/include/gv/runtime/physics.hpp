#pragma once
// Generic rigid-body physics: dynamic/static AABB and sphere bodies,
// gravity, impulse collision response with restitution/friction, sensors,
// layer/mask filtering, raycast and overlap queries. Deterministic for a
// fixed step (bodies processed in id order). No joints/continuous collision
// -- fast bodies can tunnel; substep via the fixed-step clock if needed.
#include <cstdint>
#include <optional>
#include <vector>

#include "gv/runtime/core.hpp"

namespace gv::runtime {

using BodyId = std::uint32_t;
inline constexpr BodyId kInvalidBody = 0xFFFFFFFFu;

enum class ShapeKind { Box, Sphere };

struct BodyDef {
  ShapeKind shape = ShapeKind::Box;
  Vec3 position{};
  Vec3 velocity{};
  Vec3 halfExtents{0.5f, 0.5f, 0.5f};  // Box
  float radius = 0.5f;                 // Sphere
  float mass = 1.f;                    // <=0 or isStatic => immovable
  bool isStatic = false;
  bool isSensor = false;  // reports contacts, never resolves
  float restitution = 0.f;  // [0,1]
  float friction = 0.5f;    // [0,1] tangential damping on contact
  float gravityScale = 1.f;
  std::uint32_t layer = 1;
  std::uint32_t mask = 0xFFFFFFFFu;
  std::uint64_t userData = 0;
};

struct BodyState {
  BodyId id = kInvalidBody;
  ShapeKind shape = ShapeKind::Box;
  Vec3 position{}, velocity{}, halfExtents{};
  float radius = 0;
  bool isStatic = false, isSensor = false;
  bool supported = false;  // a contact normal pointed mostly up last step
  std::uint64_t userData = 0;
};

struct Contact {
  BodyId a = kInvalidBody, b = kInvalidBody;
  Vec3 normal{};  // from a towards b
  float penetration = 0;
  Vec3 point{};
  bool sensor = false;
};

struct RayHit {
  BodyId body = kInvalidBody;
  float distance = 0;
  Vec3 point{}, normal{};
};

struct Aabb {
  Vec3 min{}, max{};
  bool overlaps(const Aabb& o) const {
    return min.x < o.max.x && max.x > o.min.x && min.y < o.max.y &&
           max.y > o.min.y && min.z < o.max.z && max.z > o.min.z;
  }
  bool contains(Vec3 p) const {
    return p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y &&
           p.z >= min.z && p.z <= max.z;
  }
};

class PhysicsWorld {
 public:
  explicit PhysicsWorld(Vec3 gravity = {0, -9.81f, 0},
                        std::size_t maxBodies = 4096)
      : gravity_(gravity.sanitized(1000.f)), maxBodies_(maxBodies) {}

  Result<BodyId> addBody(const BodyDef& def);
  bool removeBody(BodyId id);
  std::optional<BodyState> body(BodyId id) const;
  bool setVelocity(BodyId id, Vec3 velocity);
  bool setPosition(BodyId id, Vec3 position);
  bool applyImpulse(BodyId id, Vec3 impulse);
  std::size_t bodyCount() const { return bodies_.size(); }
  void setGravity(Vec3 g) { gravity_ = g.sanitized(1000.f); }
  Vec3 gravity() const { return gravity_; }

  // One integration+collision step. dt is sanitized/clamped to (0, 0.1].
  void step(float dt);
  const std::vector<Contact>& contacts() const { return contacts_; }

  std::optional<RayHit> raycast(Vec3 origin, Vec3 direction, float maxDistance,
                                std::uint32_t mask = 0xFFFFFFFFu) const;
  std::vector<BodyId> queryOverlap(const Aabb& region,
                                   std::uint32_t mask = 0xFFFFFFFFu) const;
  Aabb boundsOf(BodyId id) const;

 private:
  struct Body {
    BodyDef def;
    float invMass = 0;
    bool supported = false;
  };
  static Aabb bounds(const Body& b);
  Vec3 gravity_;
  std::size_t maxBodies_;
  std::vector<std::pair<BodyId, Body>> bodies_;  // kept sorted by id
  BodyId nextId_ = 1;
  std::vector<Contact> contacts_;
};

}  // namespace gv::runtime
