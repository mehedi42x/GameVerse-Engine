#include "gv/runtime/physics.hpp"

#include <algorithm>
#include <cmath>

namespace gv::runtime {
namespace {
constexpr float kMaxCoord = 1e6f;
constexpr float kMaxSpeed = 1000.f;
float axisOf(Vec3 v, int axis) { return axis == 0 ? v.x : axis == 1 ? v.y : v.z; }
void setAxis(Vec3& v, int axis, float value) {
  if (axis == 0) v.x = value;
  else if (axis == 1) v.y = value;
  else v.z = value;
}
}  // namespace

Aabb PhysicsWorld::bounds(const Body& b) {
  Vec3 half = b.def.shape == ShapeKind::Sphere
                  ? Vec3{b.def.radius, b.def.radius, b.def.radius}
                  : b.def.halfExtents;
  return {b.def.position - half, b.def.position + half};
}
Aabb PhysicsWorld::boundsOf(BodyId id) const {
  for (const auto& [bid, body] : bodies_)
    if (bid == id) return bounds(body);
  return {};
}

Result<BodyId> PhysicsWorld::addBody(const BodyDef& raw) {
  if (bodies_.size() >= maxBodies_)
    return failAs<BodyId>(ErrorCode::CapacityExceeded, "too many bodies");
  BodyDef def = raw;
  def.position = def.position.sanitized(kMaxCoord);
  def.velocity = def.velocity.sanitized(kMaxSpeed);
  def.halfExtents = def.halfExtents.sanitized(1000.f, {0.5f, 0.5f, 0.5f});
  def.halfExtents.x = std::max(def.halfExtents.x, 0.001f);
  def.halfExtents.y = std::max(def.halfExtents.y, 0.001f);
  def.halfExtents.z = std::max(def.halfExtents.z, 0.001f);
  def.radius = clampFinite(def.radius, 0.001f, 1000.f, 0.5f);
  def.restitution = clampFinite(def.restitution, 0.f, 1.f, 0.f);
  def.friction = clampFinite(def.friction, 0.f, 1.f, 0.5f);
  def.gravityScale = clampFinite(def.gravityScale, -10.f, 10.f, 1.f);
  Body body;
  body.def = def;
  body.invMass = (def.isStatic || !isFinite(def.mass) || def.mass <= 0.f)
                     ? 0.f
                     : 1.f / def.mass;
  BodyId id = nextId_++;
  bodies_.push_back({id, body});  // ids increase: vector stays sorted
  return id;
}

bool PhysicsWorld::removeBody(BodyId id) {
  auto it = std::find_if(bodies_.begin(), bodies_.end(),
                         [&](const auto& p) { return p.first == id; });
  if (it == bodies_.end()) return false;
  bodies_.erase(it);
  return true;
}

std::optional<BodyState> PhysicsWorld::body(BodyId id) const {
  for (const auto& [bid, b] : bodies_) {
    if (bid != id) continue;
    return BodyState{bid, b.def.shape, b.def.position, b.def.velocity,
                     b.def.halfExtents, b.def.radius, b.invMass == 0.f,
                     b.def.isSensor, b.supported, b.def.userData};
  }
  return std::nullopt;
}

bool PhysicsWorld::setVelocity(BodyId id, Vec3 v) {
  for (auto& [bid, b] : bodies_)
    if (bid == id) { b.def.velocity = v.sanitized(kMaxSpeed); return true; }
  return false;
}
bool PhysicsWorld::setPosition(BodyId id, Vec3 p) {
  for (auto& [bid, b] : bodies_)
    if (bid == id) { b.def.position = p.sanitized(kMaxCoord); return true; }
  return false;
}
bool PhysicsWorld::applyImpulse(BodyId id, Vec3 impulse) {
  for (auto& [bid, b] : bodies_) {
    if (bid != id) continue;
    if (b.invMass == 0.f) return false;
    b.def.velocity = (b.def.velocity + impulse.sanitized(1e6f) * b.invMass)
                         .sanitized(kMaxSpeed);
    return true;
  }
  return false;
}

void PhysicsWorld::step(float rawDt) {
  float dt = clampFinite(rawDt, 0.f, 0.1f, 0.f);
  contacts_.clear();
  if (dt <= 0.f) return;
  for (auto& [id, b] : bodies_) {
    (void)id;
    b.supported = false;
    if (b.invMass == 0.f) continue;
    b.def.velocity += gravity_ * (b.def.gravityScale * dt);
    b.def.velocity = b.def.velocity.sanitized(kMaxSpeed);
    b.def.position =
        (b.def.position + b.def.velocity * dt).sanitized(kMaxCoord);
  }
  // Broadphase: sweep on X (sorted by min.x), prune pairs that cannot meet.
  std::vector<std::size_t> order(bodies_.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t c) {
    return bounds(bodies_[a].second).min.x < bounds(bodies_[c].second).min.x;
  });
  for (std::size_t oi = 0; oi < order.size(); ++oi) {
    for (std::size_t oj = oi + 1; oj < order.size(); ++oj) {
      Body& a = bodies_[order[oi]].second;
      Body& b = bodies_[order[oj]].second;
      if (bounds(b).min.x > bounds(a).max.x) break;  // sweep prune
      if ((a.def.layer & b.def.mask) == 0 || (b.def.layer & a.def.mask) == 0)
        continue;
      if (a.invMass == 0.f && b.invMass == 0.f && !a.def.isSensor &&
          !b.def.isSensor)
        continue;
      // Narrowphase via closest-point penetration for the shape pair.
      Vec3 normal;
      float penetration = 0;
      Vec3 point;
      bool hit = false;
      if (a.def.shape == ShapeKind::Sphere &&
          b.def.shape == ShapeKind::Sphere) {
        Vec3 d = b.def.position - a.def.position;
        float dist = d.length();
        float r = a.def.radius + b.def.radius;
        if (dist < r) {
          hit = true;
          normal = dist > 1e-6f ? d / dist : Vec3{0, 1, 0};
          penetration = r - dist;
          point = a.def.position + normal * a.def.radius;
        }
      } else if (a.def.shape == ShapeKind::Box &&
                 b.def.shape == ShapeKind::Box) {
        Vec3 d = b.def.position - a.def.position;
        Vec3 overlap{a.def.halfExtents.x + b.def.halfExtents.x - std::abs(d.x),
                     a.def.halfExtents.y + b.def.halfExtents.y - std::abs(d.y),
                     a.def.halfExtents.z + b.def.halfExtents.z - std::abs(d.z)};
        if (overlap.x > 0 && overlap.y > 0 && overlap.z > 0) {
          hit = true;
          int axis = overlap.x < overlap.y
                         ? (overlap.x < overlap.z ? 0 : 2)
                         : (overlap.y < overlap.z ? 1 : 2);
          penetration = axisOf(overlap, axis);
          setAxis(normal, axis, axisOf(d, axis) >= 0 ? 1.f : -1.f);
          point = (a.def.position + b.def.position) * 0.5f;
        }
      } else {
        // Sphere vs box (normalize so `s` is the sphere, flip normal after).
        Body& s = a.def.shape == ShapeKind::Sphere ? a : b;
        Body& x = a.def.shape == ShapeKind::Sphere ? b : a;
        Vec3 lo = x.def.position - x.def.halfExtents;
        Vec3 hi = x.def.position + x.def.halfExtents;
        Vec3 closest{std::clamp(s.def.position.x, lo.x, hi.x),
                     std::clamp(s.def.position.y, lo.y, hi.y),
                     std::clamp(s.def.position.z, lo.z, hi.z)};
        Vec3 d = s.def.position - closest;
        float dist = d.length();
        if (dist < s.def.radius) {
          hit = true;
          Vec3 nFromBox = dist > 1e-6f ? d / dist : Vec3{0, 1, 0};
          penetration = s.def.radius - dist;
          point = closest;
          // normal must point a -> b
          normal = (&s == &b) ? nFromBox : nFromBox * -1.f;
        }
      }
      if (!hit) continue;
      bool sensor = a.def.isSensor || b.def.isSensor;
      contacts_.push_back({bodies_[order[oi]].first, bodies_[order[oj]].first,
                           normal, penetration, point, sensor});
      if (normal.y < -0.7f) a.supported = true;  // b is below a
      if (normal.y > 0.7f) b.supported = true;   // a is below b
      if (sensor) continue;
      float invSum = a.invMass + b.invMass;
      if (invSum <= 0.f) continue;
      // Positional correction split by inverse mass.
      Vec3 correction = normal * (penetration / invSum);
      a.def.position -= correction * a.invMass;
      b.def.position += correction * b.invMass;
      // Normal impulse with restitution; friction damps tangential motion.
      Vec3 relVel = b.def.velocity - a.def.velocity;
      float vn = relVel.dot(normal);
      if (vn < 0.f) {
        float restitution =
            std::max(a.def.restitution, b.def.restitution);
        if (vn > -0.5f) restitution = 0.f;  // resting contact: no bounce
        float j = -(1.f + restitution) * vn / invSum;
        a.def.velocity -= normal * (j * a.invMass);
        b.def.velocity += normal * (j * b.invMass);
        Vec3 tangent = relVel - normal * vn;
        float friction = std::sqrt(a.def.friction * b.def.friction);
        Vec3 frictionImpulse = tangent * (-friction / invSum);
        a.def.velocity -= frictionImpulse * a.invMass;
        b.def.velocity += frictionImpulse * b.invMass;
      }
      a.def.velocity = a.def.velocity.sanitized(kMaxSpeed);
      b.def.velocity = b.def.velocity.sanitized(kMaxSpeed);
    }
  }
}

std::optional<RayHit> PhysicsWorld::raycast(Vec3 origin, Vec3 direction,
                                            float maxDistance,
                                            std::uint32_t mask) const {
  Vec3 dir = direction.normalized();
  if (dir.lengthSquared() == 0.f || !origin.isFinite() ||
      !isFinite(maxDistance) || maxDistance <= 0.f)
    return std::nullopt;
  std::optional<RayHit> best;
  for (const auto& [id, b] : bodies_) {
    if ((b.def.layer & mask) == 0 || b.def.isSensor) continue;
    float t = -1;
    Vec3 normal;
    if (b.def.shape == ShapeKind::Sphere) {
      Vec3 oc = origin - b.def.position;
      float half = oc.dot(dir);
      float c = oc.lengthSquared() - b.def.radius * b.def.radius;
      float disc = half * half - c;
      if (disc < 0.f) continue;
      t = -half - std::sqrt(disc);
      if (t < 0.f) t = -half + std::sqrt(disc);
      if (t < 0.f) continue;
      normal = (origin + dir * t - b.def.position).normalized();
    } else {
      Aabb box = bounds(b);
      float tMin = 0.f, tMax = maxDistance;
      int hitAxis = -1;
      float hitSign = 0;
      bool ok = true;
      for (int axis = 0; axis < 3 && ok; ++axis) {
        float o = axisOf(origin, axis), d = axisOf(dir, axis);
        float lo = axisOf(box.min, axis), hi = axisOf(box.max, axis);
        if (std::abs(d) < 1e-8f) {
          if (o < lo || o > hi) ok = false;
          continue;
        }
        float inv = 1.f / d;
        float t0 = (lo - o) * inv, t1 = (hi - o) * inv;
        float sign = -1.f;
        if (t0 > t1) { std::swap(t0, t1); sign = 1.f; }
        if (t0 > tMin) { tMin = t0; hitAxis = axis; hitSign = sign; }
        tMax = std::min(tMax, t1);
        if (tMin > tMax) ok = false;
      }
      if (!ok) continue;
      t = tMin;
      if (hitAxis >= 0) setAxis(normal, hitAxis, hitSign);
    }
    if (t < 0.f || t > maxDistance) continue;
    if (!best || t < best->distance)
      best = RayHit{id, t, origin + dir * t, normal};
  }
  return best;
}

std::vector<BodyId> PhysicsWorld::queryOverlap(const Aabb& region,
                                               std::uint32_t mask) const {
  std::vector<BodyId> out;
  for (const auto& [id, b] : bodies_)
    if ((b.def.layer & mask) != 0 && bounds(b).overlaps(region))
      out.push_back(id);
  return out;
}

}  // namespace gv::runtime
