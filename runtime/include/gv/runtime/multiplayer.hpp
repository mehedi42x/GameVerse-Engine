#pragma once
// Multiplayer *client state* (no sockets here): session state machine,
// peer table with timeouts, sequence/ack tracking, RTT estimation,
// reconnect backoff, a bounded outbound queue, entity snapshot
// interpolation, and a validated binary packet envelope. Transport is an
// interface; a loopback pair ships for tests/tools.
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <span>
#include <vector>

#include "gv/runtime/core.hpp"

namespace gv::runtime {

using PeerId = std::uint32_t;
using EntityId = std::uint32_t;
inline constexpr PeerId kInvalidPeer = 0;

enum class PacketType : std::uint8_t {
  Hello = 1,
  Welcome = 2,
  Snapshot = 3,
  Input = 4,
  Ping = 5,
  Pong = 6,
  Disconnect = 7,
  Custom = 128,
};

struct PacketHeader {
  PacketType type = PacketType::Custom;
  std::uint32_t sequence = 0;
  std::uint32_t ack = 0;      // latest sequence received from the peer
  std::uint32_t ackBits = 0;  // bit i: ack-1-i also received
};
struct DecodedPacket {
  PacketHeader header;
  std::span<const std::byte> payload;  // view into the decoded buffer
};
// Envelope: 28B header {magic "GVMP", version u8, type u8, headerSize u16,
// sequence u32, ack u32, ackBits u32, payloadLen u32, crc32 u32} + payload.
// CRC covers the header (crc field zeroed) followed by the payload.
Result<std::vector<std::byte>> encodePacket(const PacketHeader& header,
                                            std::span<const std::byte> payload);
Result<DecodedPacket> decodePacket(std::span<const std::byte> bytes,
                                   std::size_t maxPayload = 64 * 1024);

// Tracks one direction pair: outgoing sequence numbers, received window
// (for ack/ackBits), and which of our packets the peer has acknowledged.
class SequenceTracker {
 public:
  std::uint32_t nextOutgoing() { return ++outgoing_; }
  std::uint32_t lastOutgoing() const { return outgoing_; }
  // Returns false for duplicates / packets older than the 32-wide window.
  bool recordReceived(std::uint32_t sequence);
  std::uint32_t ack() const { return receivedLatest_; }
  std::uint32_t ackBits() const { return receivedBits_; }
  void onRemoteAck(std::uint32_t ack, std::uint32_t ackBits);
  bool wasAcked(std::uint32_t sequence) const;
  // Signed distance a-b in sequence space (wrap-safe).
  static std::int32_t sequenceDiff(std::uint32_t a, std::uint32_t b) {
    return static_cast<std::int32_t>(a - b);
  }

 private:
  std::uint32_t outgoing_ = 0;
  std::uint32_t receivedLatest_ = 0, receivedBits_ = 0;
  bool receivedAny_ = false;
  std::uint32_t remoteAck_ = 0, remoteAckBits_ = 0;
  bool remoteAckAny_ = false;
};

class ITransport {
 public:
  virtual ~ITransport() = default;
  virtual Status send(std::span<const std::byte> packet) = 0;
  virtual std::optional<std::vector<std::byte>> poll() = 0;
};

// In-memory endpoint pair: what A sends, B polls (and vice versa).
class LoopbackTransport : public ITransport {
 public:
  static void link(LoopbackTransport& a, LoopbackTransport& b) {
    a.peer_ = &b;
    b.peer_ = &a;
  }
  Status send(std::span<const std::byte> packet) override;
  std::optional<std::vector<std::byte>> poll() override;
  std::size_t queued() const { return inbox_.size(); }

 private:
  LoopbackTransport* peer_ = nullptr;
  std::deque<std::vector<std::byte>> inbox_;
};

enum class SessionState { Disconnected, Connecting, Connected, Reconnecting, Closed };

struct PeerInfo {
  PeerId id = kInvalidPeer;
  std::uint64_t lastSeenMs = 0;
  std::uint64_t joinedMs = 0;
};

struct EntityState {
  EntityId id = 0;
  Vec3 position{}, velocity{};
  Quat rotation{};
  std::uint64_t timestampMs = 0;
};

struct OutboundMessage {
  PacketType type = PacketType::Custom;
  std::vector<std::byte> payload;
  bool reliable = false;
  int priority = 0;
};

class MultiplayerClient {
 public:
  struct Config {
    std::size_t maxPeers = 64;
    std::size_t maxOutbound = 256;
    std::size_t maxSnapshotsPerEntity = 32;
    std::uint64_t peerTimeoutMs = 10'000;
    std::uint64_t connectTimeoutMs = 5'000;
    std::uint32_t maxReconnectAttempts = 5;
  };
  MultiplayerClient() = default;
  explicit MultiplayerClient(const Config& config) : config_(config) {}

  SessionState state() const { return state_; }
  PeerId localPeer() const { return localPeer_; }
  const std::map<PeerId, PeerInfo>& peers() const { return peers_; }
  SequenceTracker& sequences() { return sequences_; }

  // Sends Hello (via transport if given) and enters Connecting. A Welcome
  // packet (payload: u32 localPeerId) completes the session.
  Status connect(ITransport* transport, std::uint64_t nowMs);
  void disconnect(std::uint64_t nowMs);
  // Feed one received packet; returns false if it was rejected/duplicate.
  bool onPacket(std::span<const std::byte> packet, std::uint64_t nowMs);
  // Timeouts, reconnect scheduling, peer pruning, outbound flush.
  void update(std::uint64_t nowMs);

  bool addPeer(PeerId id, std::uint64_t nowMs);
  bool removePeer(PeerId id);
  void touchPeer(PeerId id, std::uint64_t nowMs);

  // RTT: call when sending Ping / receiving its Pong echo (payload u64 ms).
  void notePingSent(std::uint64_t nowMs);
  double rttMs() const { return rttMs_; }
  double jitterMs() const { return jitterMs_; }
  bool hasRtt() const { return hasRtt_; }

  // Bounded queue: unreliable overflow drops the oldest lowest-priority unreliable message;
  // reliable overflow is an error (never silently dropped).
  Status enqueue(OutboundMessage message);
  std::size_t outboundQueued() const { return outbound_.size(); }
  std::size_t flush(ITransport& transport, std::uint64_t nowMs);

  void pushEntityState(EntityState state);
  // Interpolates between bracketing snapshots; extrapolates at most
  // maxExtrapolateMs past the newest using its velocity.
  std::optional<EntityState> sampleEntity(EntityId id,
                                          std::uint64_t renderTimeMs,
                                          std::uint64_t maxExtrapolateMs = 100) const;
  void forgetEntity(EntityId id) { snapshots_.erase(id); }

  std::uint32_t reconnectAttempts() const { return reconnectAttempts_; }
  std::uint64_t nextReconnectMs() const { return nextReconnectMs_; }
  // Deterministic capped exponential backoff with seeded jitter.
  static std::uint64_t reconnectDelayMs(std::uint32_t attempt,
                                        std::uint64_t seed = 1);

 private:
  Status sendNow(PacketType type, std::span<const std::byte> payload);
  void scheduleReconnect(std::uint64_t nowMs);

  Config config_;
  SessionState state_ = SessionState::Disconnected;
  PeerId localPeer_ = kInvalidPeer;
  std::map<PeerId, PeerInfo> peers_;
  SequenceTracker sequences_;
  ITransport* transport_ = nullptr;
  std::uint64_t connectStartedMs_ = 0, lastPacketMs_ = 0;
  std::uint32_t reconnectAttempts_ = 0;
  std::uint64_t nextReconnectMs_ = 0;
  std::deque<OutboundMessage> outbound_;
  std::map<EntityId, std::deque<EntityState>> snapshots_;
  std::uint64_t pingSentMs_ = 0;
  bool pingOutstanding_ = false, hasRtt_ = false;
  double rttMs_ = 0, jitterMs_ = 0;
};

}  // namespace gv::runtime
