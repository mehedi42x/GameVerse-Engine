#include "gv/runtime/multiplayer.hpp"

#include <algorithm>
#include <cstring>

namespace gv::runtime {
namespace {
void putU16(std::vector<std::byte>& out, std::uint16_t v) {
  out.push_back(static_cast<std::byte>(v & 0xFF));
  out.push_back(static_cast<std::byte>((v >> 8) & 0xFF));
}
void putU32(std::vector<std::byte>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void putU64(std::vector<std::byte>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
std::uint16_t getU16(std::span<const std::byte> b, std::size_t at) {
  return static_cast<std::uint16_t>(std::to_integer<unsigned>(b[at]) |
                                    (std::to_integer<unsigned>(b[at + 1]) << 8));
}
std::uint32_t getU32(std::span<const std::byte> b, std::size_t at) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i)
    v |= static_cast<std::uint32_t>(std::to_integer<unsigned>(b[at + i]))
         << (8 * i);
  return v;
}
std::uint64_t getU64(std::span<const std::byte> b, std::size_t at) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= static_cast<std::uint64_t>(std::to_integer<unsigned>(b[at + i]))
         << (8 * i);
  return v;
}
constexpr std::size_t kPacketHeader = 28;
}  // namespace

Result<std::vector<std::byte>> encodePacket(
    const PacketHeader& header, std::span<const std::byte> payload) {
  if (payload.size() > 64 * 1024)
    return failAs<std::vector<std::byte>>(ErrorCode::CapacityExceeded,
                                          "payload too large");
  std::vector<std::byte> out;
  out.insert(out.end(), {std::byte{'G'}, std::byte{'V'}, std::byte{'M'},
                         std::byte{'P'}});
  out.push_back(std::byte{1});  // version
  out.push_back(static_cast<std::byte>(header.type));
  putU16(out, static_cast<std::uint16_t>(kPacketHeader));
  putU32(out, header.sequence);
  putU32(out, header.ack);
  putU32(out, header.ackBits);
  putU32(out, static_cast<std::uint32_t>(payload.size()));
  putU32(out, 0);  // crc placeholder
  out.insert(out.end(), payload.begin(), payload.end());
  std::uint32_t crc = crc32(out);
  for (int i = 0; i < 4; ++i)
    out[24 + i] = static_cast<std::byte>((crc >> (8 * i)) & 0xFF);
  return out;
}

Result<DecodedPacket> decodePacket(std::span<const std::byte> b,
                                   std::size_t maxPayload) {
  auto bad = [](const char* m) {
    return failAs<DecodedPacket>(ErrorCode::CorruptData, m);
  };
  if (b.size() < kPacketHeader) return bad("packet truncated");
  if (std::memcmp(b.data(), "GVMP", 4) != 0) return bad("bad packet magic");
  if (std::to_integer<unsigned>(b[4]) != 1)
    return failAs<DecodedPacket>(ErrorCode::UnsupportedVersion,
                                 "unsupported packet version");
  if (getU16(b, 6) != kPacketHeader) return bad("bad header size");
  std::uint32_t payloadLen = getU32(b, 20);
  if (payloadLen > maxPayload)
    return failAs<DecodedPacket>(ErrorCode::CapacityExceeded,
                                 "payload too large");
  if (b.size() != kPacketHeader + payloadLen) return bad("packet size mismatch");
  std::uint32_t storedCrc = getU32(b, 24);
  std::vector<std::byte> check(b.begin(), b.end());
  for (int i = 0; i < 4; ++i) check[24 + i] = std::byte{0};
  if (crc32(check) != storedCrc) return bad("packet CRC mismatch");
  DecodedPacket out;
  out.header.type =
      static_cast<PacketType>(std::to_integer<unsigned>(b[5]));
  out.header.sequence = getU32(b, 8);
  out.header.ack = getU32(b, 12);
  out.header.ackBits = getU32(b, 16);
  out.payload = b.subspan(kPacketHeader, payloadLen);
  return out;
}

bool SequenceTracker::recordReceived(std::uint32_t sequence) {
  if (!receivedAny_) {
    receivedAny_ = true;
    receivedLatest_ = sequence;
    receivedBits_ = 0;
    return true;
  }
  std::int32_t diff = sequenceDiff(sequence, receivedLatest_);
  if (diff == 0) return false;  // duplicate of latest
  if (diff > 0) {
    if (diff >= 32) {
      receivedBits_ = 0;
    } else {
      receivedBits_ = (receivedBits_ << diff) | (1u << (diff - 1));
    }
    receivedLatest_ = sequence;
    return true;
  }
  std::int32_t back = -diff;
  if (back > 32) return false;  // too old
  std::uint32_t bit = 1u << (back - 1);
  if (receivedBits_ & bit) return false;  // duplicate
  receivedBits_ |= bit;
  return true;
}

void SequenceTracker::onRemoteAck(std::uint32_t ack, std::uint32_t ackBits) {
  if (remoteAckAny_ && sequenceDiff(ack, remoteAck_) < 0) return;
  remoteAckAny_ = true;
  remoteAck_ = ack;
  remoteAckBits_ = ackBits;
}

bool SequenceTracker::wasAcked(std::uint32_t sequence) const {
  if (!remoteAckAny_) return false;
  std::int32_t diff = sequenceDiff(remoteAck_, sequence);
  if (diff == 0) return true;
  if (diff < 0 || diff > 32) return false;
  return (remoteAckBits_ >> (diff - 1)) & 1u;
}

Status LoopbackTransport::send(std::span<const std::byte> packet) {
  if (!peer_) return fail(ErrorCode::Unavailable, "loopback not linked");
  if (peer_->inbox_.size() >= 4096)
    return fail(ErrorCode::CapacityExceeded, "loopback inbox full");
  peer_->inbox_.emplace_back(packet.begin(), packet.end());
  return {};
}
std::optional<std::vector<std::byte>> LoopbackTransport::poll() {
  if (inbox_.empty()) return std::nullopt;
  auto out = std::move(inbox_.front());
  inbox_.pop_front();
  return out;
}

Status MultiplayerClient::sendNow(PacketType type,
                                  std::span<const std::byte> payload) {
  if (!transport_) return fail(ErrorCode::Unavailable, "no transport");
  PacketHeader header{type, sequences_.nextOutgoing(), sequences_.ack(),
                      sequences_.ackBits()};
  auto packet = encodePacket(header, payload);
  if (!packet) return Status(packet.error());
  return transport_->send(packet.value());
}

Status MultiplayerClient::connect(ITransport* transport, std::uint64_t nowMs) {
  if (state_ == SessionState::Connected ||
      state_ == SessionState::Connecting)
    return fail(ErrorCode::InvalidState, "already connecting/connected");
  transport_ = transport;
  state_ = SessionState::Connecting;
  connectStartedMs_ = nowMs;
  reconnectAttempts_ = 0;
  if (transport_) return sendNow(PacketType::Hello, {});
  return {};
}

void MultiplayerClient::disconnect(std::uint64_t nowMs) {
  if (transport_ && state_ == SessionState::Connected)
    sendNow(PacketType::Disconnect, {});
  (void)nowMs;
  state_ = SessionState::Closed;
  peers_.clear();
  outbound_.clear();
}

bool MultiplayerClient::addPeer(PeerId id, std::uint64_t nowMs) {
  if (id == kInvalidPeer) return false;
  auto it = peers_.find(id);
  if (it != peers_.end()) {
    it->second.lastSeenMs = nowMs;
    return true;
  }
  if (peers_.size() >= config_.maxPeers) return false;
  peers_[id] = PeerInfo{id, nowMs, nowMs};
  return true;
}
bool MultiplayerClient::removePeer(PeerId id) { return peers_.erase(id) > 0; }
void MultiplayerClient::touchPeer(PeerId id, std::uint64_t nowMs) {
  auto it = peers_.find(id);
  if (it != peers_.end()) it->second.lastSeenMs = nowMs;
}

void MultiplayerClient::notePingSent(std::uint64_t nowMs) {
  pingSentMs_ = nowMs;
  pingOutstanding_ = true;
  if (transport_) {
    std::vector<std::byte> payload;
    putU64(payload, nowMs);
    sendNow(PacketType::Ping, payload);
  }
}

bool MultiplayerClient::onPacket(std::span<const std::byte> packet,
                                 std::uint64_t nowMs) {
  auto decoded = decodePacket(packet);
  if (!decoded) return false;
  const PacketHeader& h = decoded.value().header;
  if (!sequences_.recordReceived(h.sequence)) return false;
  sequences_.onRemoteAck(h.ack, h.ackBits);
  lastPacketMs_ = nowMs;
  auto payload = decoded.value().payload;
  switch (h.type) {
    case PacketType::Welcome:
      if (payload.size() >= 4) {
        localPeer_ = getU32(payload, 0);
        state_ = SessionState::Connected;
        reconnectAttempts_ = 0;
      }
      break;
    case PacketType::Ping:
      if (transport_) sendNow(PacketType::Pong, payload);
      break;
    case PacketType::Pong:
      if (pingOutstanding_ && payload.size() >= 8) {
        std::uint64_t sent = getU64(payload, 0);
        if (nowMs >= sent) {
          double sample = static_cast<double>(nowMs - sent);
          if (!hasRtt_) {
            rttMs_ = sample;
            jitterMs_ = 0;
            hasRtt_ = true;
          } else {
            double delta = std::abs(sample - rttMs_);
            jitterMs_ += (delta - jitterMs_) / 16.0;
            rttMs_ += (sample - rttMs_) / 8.0;
          }
        }
        pingOutstanding_ = false;
      }
      break;
    case PacketType::Disconnect:
      state_ = SessionState::Disconnected;
      peers_.clear();
      break;
    default:
      break;
  }
  return true;
}

std::uint64_t MultiplayerClient::reconnectDelayMs(std::uint32_t attempt,
                                                  std::uint64_t seed) {
  std::uint64_t base = 250ull << std::min(attempt, 5u);  // 250ms..8s
  if (base > 8000) base = 8000;
  Rng rng(seed + attempt * 0x9E3779B97F4A7C15ull);
  std::uint64_t jitter = rng.nextU64() % (base / 4 + 1);
  return base + jitter;
}

void MultiplayerClient::scheduleReconnect(std::uint64_t nowMs) {
  if (reconnectAttempts_ >= config_.maxReconnectAttempts) {
    state_ = SessionState::Closed;
    return;
  }
  state_ = SessionState::Reconnecting;
  nextReconnectMs_ = nowMs + reconnectDelayMs(reconnectAttempts_);
  reconnectAttempts_++;
}

void MultiplayerClient::update(std::uint64_t nowMs) {
  // Drain transport.
  if (transport_) {
    while (auto packet = transport_->poll()) onPacket(*packet, nowMs);
  }
  if (state_ == SessionState::Connecting &&
      nowMs - connectStartedMs_ > config_.connectTimeoutMs)
    scheduleReconnect(nowMs);
  if (state_ == SessionState::Reconnecting && nowMs >= nextReconnectMs_) {
    state_ = SessionState::Connecting;
    connectStartedMs_ = nowMs;
    if (transport_) sendNow(PacketType::Hello, {});
  }
  // Prune stale peers (never the local peer).
  for (auto it = peers_.begin(); it != peers_.end();) {
    if (it->first != localPeer_ &&
        nowMs - it->second.lastSeenMs > config_.peerTimeoutMs)
      it = peers_.erase(it);
    else
      ++it;
  }
  if (transport_ && state_ == SessionState::Connected)
    flush(*transport_, nowMs);
}

Status MultiplayerClient::enqueue(OutboundMessage message) {
  if (message.payload.size() > 64 * 1024)
    return fail(ErrorCode::CapacityExceeded, "payload too large");
  if (outbound_.size() >= config_.maxOutbound) {
    if (message.reliable)
      return fail(ErrorCode::CapacityExceeded, "outbound queue full");
    // Drop the oldest among the lowest-priority unreliable messages.
    auto it = outbound_.end();
    for (auto i = outbound_.begin(); i != outbound_.end(); ++i)
      if (!i->reliable && (it == outbound_.end() || i->priority < it->priority))
        it = i;
    if (it == outbound_.end())
      return fail(ErrorCode::CapacityExceeded, "outbound queue full");
    outbound_.erase(it);
  }
  // Higher priority first, stable within a priority.
  auto pos = std::find_if(outbound_.begin(), outbound_.end(),
                          [&](const OutboundMessage& m) {
                            return m.priority < message.priority;
                          });
  outbound_.insert(pos, std::move(message));
  return {};
}

std::size_t MultiplayerClient::flush(ITransport& transport,
                                     std::uint64_t nowMs) {
  (void)nowMs;
  ITransport* previous = transport_;
  transport_ = &transport;
  std::size_t sent = 0;
  while (!outbound_.empty()) {
    const OutboundMessage& m = outbound_.front();
    if (!sendNow(m.type, m.payload)) break;
    outbound_.pop_front();
    ++sent;
  }
  transport_ = previous;
  return sent;
}

void MultiplayerClient::pushEntityState(EntityState state) {
  state.position = state.position.sanitized(1e6f);
  state.velocity = state.velocity.sanitized(1000.f);
  state.rotation = state.rotation.normalized();
  auto& deque = snapshots_[state.id];
  if (!deque.empty() && state.timestampMs <= deque.back().timestampMs) {
    // Out-of-order/duplicate snapshot: insert sorted, drop exact dup times.
    for (const auto& s : deque)
      if (s.timestampMs == state.timestampMs) return;
    auto pos = std::find_if(deque.begin(), deque.end(), [&](const EntityState& s) {
      return s.timestampMs > state.timestampMs;
    });
    deque.insert(pos, state);
  } else {
    deque.push_back(state);
  }
  while (deque.size() > config_.maxSnapshotsPerEntity) deque.pop_front();
}

std::optional<EntityState> MultiplayerClient::sampleEntity(
    EntityId id, std::uint64_t renderTimeMs,
    std::uint64_t maxExtrapolateMs) const {
  auto it = snapshots_.find(id);
  if (it == snapshots_.end() || it->second.empty()) return std::nullopt;
  const auto& deque = it->second;
  if (renderTimeMs <= deque.front().timestampMs) return deque.front();
  if (renderTimeMs >= deque.back().timestampMs) {
    EntityState out = deque.back();
    std::uint64_t ahead = std::min(renderTimeMs - out.timestampMs,
                                   maxExtrapolateMs);
    out.position += out.velocity * (static_cast<float>(ahead) / 1000.f);
    out.timestampMs += ahead;
    return out;
  }
  for (std::size_t i = 1; i < deque.size(); ++i) {
    if (renderTimeMs <= deque[i].timestampMs) {
      const EntityState& a = deque[i - 1];
      const EntityState& b = deque[i];
      float t = static_cast<float>(renderTimeMs - a.timestampMs) /
                static_cast<float>(b.timestampMs - a.timestampMs);
      EntityState out;
      out.id = id;
      out.position = Vec3::lerp(a.position, b.position, t);
      out.velocity = Vec3::lerp(a.velocity, b.velocity, t);
      out.rotation = Quat::slerp(a.rotation, b.rotation, t);
      out.timestampMs = renderTimeMs;
      return out;
    }
  }
  return deque.back();
}

}  // namespace gv::runtime
