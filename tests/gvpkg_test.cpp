// Native .gvpkg v2 reader + cloud download policy tests.
// With an argument, also parses/verifies a real converted package:
//   gv_gvpkg_tests /tmp/gvpkg/farmverse-2.9.3.gvpkg
// (produced by scripts/convert-gvpkg.mjs) — this is the cross-language
// layout proof between the TypeScript converter and the C++ reader.
#include <cassert>
#include <cstdio>
#include <cstdlib>
// Always-on check: assert() is compiled out under NDEBUG (Release), which
// would silently drop side effects inside assert(...) and skip the test.
// GV_CHECK always evaluates its condition exactly once and aborts on failure.
#define GV_CHECK(cond)                                                     \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, \
                   #cond);                                                 \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>

#include "gv/cloud_download.hpp"

// --- Test-only SHA-256 (production hash is platform-supplied, IHash) ---
namespace {
struct Sha256 {
  std::uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  std::array<std::uint8_t, 32> digest(std::span<const std::uint8_t> msg) {
    static constexpr std::uint32_t k[64] = {
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
      0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
      0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
      0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
      0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    std::vector<std::uint8_t> m(msg.begin(), msg.end());
    const std::uint64_t bits = static_cast<std::uint64_t>(m.size()) * 8;
    m.push_back(0x80);
    while (m.size() % 64 != 56) m.push_back(0);
    for (int i = 7; i >= 0; --i) m.push_back(static_cast<std::uint8_t>(bits >> (i * 8)));
    for (std::size_t off = 0; off < m.size(); off += 64) {
      std::uint32_t w[64];
      for (int i = 0; i < 16; ++i)
        w[i] = (std::uint32_t(m[off+i*4]) << 24) | (std::uint32_t(m[off+i*4+1]) << 16) |
               (std::uint32_t(m[off+i*4+2]) << 8) | m[off+i*4+3];
      for (int i = 16; i < 64; ++i) {
        const std::uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
        const std::uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
      }
      std::uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
      for (int i = 0; i < 64; ++i) {
        const std::uint32_t s1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
        const std::uint32_t ch = (e & f) ^ (~e & g);
        const std::uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        const std::uint32_t s0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
        const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t t2 = s0 + maj;
        hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
      }
      h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    std::array<std::uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 4; ++j) out[i*4+j] = static_cast<std::uint8_t>(h[i] >> (24 - j*8));
    return out;
  }
};
struct TestHash : gv::cloud::IHash {
  std::array<std::uint8_t, 32> sha256(std::span<const std::uint8_t> b) override {
    return Sha256{}.digest(b);
  }
  std::string sha256Hex(std::span<const std::uint8_t> b) override {
    return gv::cloud::toHex(sha256(b));
  }
};
std::vector<std::uint8_t> bytesOf(const std::string& s) { return {s.begin(), s.end()}; }

// Build a synthetic v2 container exactly as the TS converter does.
std::vector<std::uint8_t> buildContainer(TestHash& hash) {
  const std::string scene = "{\"format\":\"3d\",\"objects\":[]}";
  const std::string manifest =
      "{\"entryScene\":\"scene.json\",\"formatVersion\":2,\"gameId\":\"demo\","
      "\"maxPlayers\":20,\"version\":\"1.0.0\"}";
  const std::string declarations = "{\"capabilities\":[\"physics\"]}";
  const std::string index =
      "{\"assets\":[{\"kind\":\"scene\",\"mime\":\"application/json\",\"offset\":0,"
      "\"path\":\"scene.json\",\"sha256\":\"" + hash.sha256Hex(bytesOf(scene)) +
      "\",\"size\":" + std::to_string(scene.size()) + "}]}";
  const std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> sections = {
      {1, bytesOf(manifest)}, {2, bytesOf(declarations)},
      {3, bytesOf(index)}, {4, bytesOf(scene)}};
  auto align8 = [](std::size_t n) { return (n + 7) / 8 * 8; };
  std::size_t cursor = gv::gvpkg::kHeaderSize + sections.size() * gv::gvpkg::kSectionEntrySize;
  std::vector<std::size_t> offsets;
  for (const auto& s : sections) { cursor = align8(cursor); offsets.push_back(cursor); cursor += s.second.size(); }
  const std::size_t trailer = align8(cursor);
  std::vector<std::uint8_t> out(trailer + gv::gvpkg::kTrailerSize, 0);
  std::memcpy(out.data(), gv::gvpkg::kMagic, 8);
  auto put16 = [&](std::size_t at, std::uint16_t v) { out[at] = v & 0xff; out[at+1] = v >> 8; };
  auto put32 = [&](std::size_t at, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out[at+i] = static_cast<std::uint8_t>(v >> (i*8)); };
  auto put64 = [&](std::size_t at, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out[at+i] = static_cast<std::uint8_t>(v >> (i*8)); };
  put16(8, 2); put16(10, 64); put32(12, 2); put32(16, 4);
  put64(24, out.size()); put64(32, 64); put64(40, trailer);
  for (std::size_t i = 0; i < sections.size(); ++i) {
    const std::size_t at = 64 + i * gv::gvpkg::kSectionEntrySize;
    put32(at, sections[i].first);
    put64(at + 8, offsets[i]);
    put64(at + 16, sections[i].second.size());
    const auto digest = hash.sha256(sections[i].second);
    std::memcpy(out.data() + at + 24, digest.data(), 32);
    std::memcpy(out.data() + offsets[i], sections[i].second.data(), sections[i].second.size());
  }
  const auto trailerHash = hash.sha256(std::span<const std::uint8_t>(out).first(trailer));
  std::memcpy(out.data() + trailer, trailerHash.data(), 32);
  std::memcpy(out.data() + trailer + 32, gv::gvpkg::kTrailerMagic, 8);
  return out;
}

struct FakeTransport : gv::cloud::ITransport {
  std::vector<std::uint8_t> body;
  int forceStatus = 0;            // 0 = behave (206 when rangeFrom > 0)
  std::uint64_t forceRangeStart = UINT64_MAX;
  bool get(const std::string&, std::uint64_t rangeFrom,
           const std::function<bool(std::span<const std::uint8_t>)>& sink,
           const std::atomic<bool>&, Response& out) override {
    out.status = forceStatus ? forceStatus : (rangeFrom > 0 ? 206 : 200);
    out.rangeStart = forceRangeStart != UINT64_MAX ? forceRangeStart : rangeFrom;
    const std::size_t from = out.status == 206 ? static_cast<std::size_t>(rangeFrom) : 0;
    if (from > body.size()) return false;
    return sink(std::span<const std::uint8_t>(body).subspan(from));
  }
};
struct FakeStore : gv::cloud::IPackageStore {
  std::map<std::string, std::vector<std::uint8_t>> partials;
  std::optional<gv::cloud::InstalledPackage> cur;
  std::optional<gv::cloud::InstalledPackage> current(const std::string&) override { return cur; }
  std::uint64_t partialSize(const std::string& g, const std::string& v) override {
    return partials[g + "@" + v].size();
  }
  bool appendPartial(const std::string& g, const std::string& v,
                     std::span<const std::uint8_t> chunk, bool truncate) override {
    auto& p = partials[g + "@" + v];
    if (truncate) p.clear();
    p.insert(p.end(), chunk.begin(), chunk.end());
    return true;
  }
  std::vector<std::uint8_t> readPartial(const std::string& g, const std::string& v) override {
    return partials[g + "@" + v];
  }
  void discardPartial(const std::string& g, const std::string& v) override {
    partials.erase(g + "@" + v);
  }
  bool installVerified(const gv::cloud::InstalledPackage& pkg) override { cur = pkg; return true; }
  bool rollback(const std::string&) override { return false; }
};
}  // namespace

int main(int argc, char** argv) {
  TestHash hash;
  // SHA-256 known vector, so the test hash itself is trustworthy.
  GV_CHECK(hash.sha256Hex(bytesOf("abc")) ==
         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  const auto container = buildContainer(hash);
  const auto pkg = gv::gvpkg::parse(container);
  GV_CHECK(pkg.ok);
  GV_CHECK(pkg.assets.size() == 1 && pkg.assets[0].path == "scene.json");
  GV_CHECK(pkg.manifestJson().find("\"gameId\":\"demo\"") != std::string_view::npos);
  std::string error;
  GV_CHECK(gv::cloud::verifyNativePackage(container, hash, error));

  auto tampered = container;
  tampered[tampered.size() - gv::gvpkg::kTrailerSize - 1] ^= 0xff;
  GV_CHECK(!gv::cloud::verifyNativePackage(tampered, hash, error));
  GV_CHECK(!gv::gvpkg::parse(std::span<const std::uint8_t>(container).first(80)).ok);
  GV_CHECK(!gv::gvpkg::isNativePackage(bytesOf("{\"format\":1}")));

  // Cloud policy: install, up-to-date, resume, wrong-offset, no-hash.
  gv::cloud::RemoteManifest manifest;
  manifest.gameId = "demo";
  manifest.packageVersion = "1.0.0";
  manifest.entryScene = "scene.json";
  manifest.packageSize = container.size();
  manifest.contentHashHex = hash.sha256Hex(container);
  manifest.downloadUrl = "/api/games/demo/package/download";
  manifest.formatVersion = 2;
  const std::atomic<bool> noCancel{false};
  {
    FakeTransport transport; transport.body = container;
    FakeStore store;
    gv::cloud::CloudPackageClient client(transport, store, hash, {gv::cloud::SignaturePolicy::Optional, {}, nullptr});
    const auto r = client.ensureInstalled(manifest, nullptr, noCancel);
    GV_CHECK(r.ok && r.state == gv::cloud::DownloadState::Installed);
    const auto again = client.ensureInstalled(manifest, nullptr, noCancel);
    GV_CHECK(again.ok && again.state == gv::cloud::DownloadState::UpToDate);
  }
  {
    // Resume from a partial: transport must be asked from the exact size.
    FakeTransport transport; transport.body = container;
    FakeStore store;
    store.partials["demo@1.0.0"].assign(container.begin(), container.begin() + 100);
    gv::cloud::CloudPackageClient client(transport, store, hash, {gv::cloud::SignaturePolicy::Optional, {}, nullptr});
    GV_CHECK(client.ensureInstalled(manifest, nullptr, noCancel).ok);
  }
  {
    FakeTransport transport; transport.body = container;
    transport.forceRangeStart = 0;  // lies about resume offset
    FakeStore store;
    store.partials["demo@1.0.0"].assign(container.begin(), container.begin() + 100);
    gv::cloud::CloudPackageClient client(transport, store, hash, {gv::cloud::SignaturePolicy::Optional, {}, nullptr});
    const auto r = client.ensureInstalled(manifest, nullptr, noCancel);
    GV_CHECK(!r.ok && store.partials.count("demo@1.0.0") == 0);
  }
  {
    auto noHash = manifest; noHash.contentHashHex.clear();
    FakeTransport transport; transport.body = container;
    FakeStore store;
    gv::cloud::CloudPackageClient client(transport, store, hash, {gv::cloud::SignaturePolicy::Optional, {}, nullptr});
    GV_CHECK(!client.ensureInstalled(noHash, nullptr, noCancel).ok);
    auto badHash = manifest; badHash.contentHashHex = std::string(64, '0');
    GV_CHECK(!client.ensureInstalled(badHash, nullptr, noCancel).ok);
    GV_CHECK(!store.cur.has_value());
  }

  {
    struct FakeVerifier : gv::cloud::ISignatureVerifier {
      bool verifyEd25519(const std::string&, const std::string& hashHex,
                         const std::string& sigHex) override {
        return sigHex == std::string(128, 'a') && hashHex.size() == 64;
      }
    } verifier;
    const std::string key(64, 'b');
    auto signedManifest = manifest;
    signedManifest.signatureEd25519Hex = std::string(128, 'a');
    signedManifest.signaturePublicKeyHex = key;
    std::string sigError;
    // Required + pinned + valid verifier passes; unsigned/unpinned/tampered fail.
    GV_CHECK(gv::cloud::verifyManifestSignature(
        signedManifest, {gv::cloud::SignaturePolicy::Required, {key}, &verifier}, sigError));
    GV_CHECK(!gv::cloud::verifyManifestSignature(
        manifest, {gv::cloud::SignaturePolicy::Required, {key}, &verifier}, sigError));
    GV_CHECK(!gv::cloud::verifyManifestSignature(
        signedManifest, {gv::cloud::SignaturePolicy::Required, {}, &verifier}, sigError));
    auto tamperedSig = signedManifest;
    tamperedSig.signatureEd25519Hex = std::string(128, 'c');
    GV_CHECK(!gv::cloud::verifyManifestSignature(
        tamperedSig, {gv::cloud::SignaturePolicy::Required, {key}, &verifier}, sigError));
    FakeTransport transport; transport.body = container;
    FakeStore store;
    gv::cloud::CloudPackageClient client(
        transport, store, hash,
        {gv::cloud::SignaturePolicy::Required, {key}, &verifier});
    GV_CHECK(client.ensureInstalled(signedManifest, nullptr, noCancel).ok);
    FakeTransport transport2; transport2.body = container;
    FakeStore store2;
    gv::cloud::CloudPackageClient unsignedClient(
        transport2, store2, hash,
        {gv::cloud::SignaturePolicy::Required, {key}, &verifier});
    GV_CHECK(!unsignedClient.ensureInstalled(manifest, nullptr, noCancel).ok);
    GV_CHECK(!store2.cur.has_value());
  }

  if (argc > 1) {
    std::ifstream in(argv[1], std::ios::binary);
    GV_CHECK(in.good());
    const std::vector<std::uint8_t> real((std::istreambuf_iterator<char>(in)),
                                         std::istreambuf_iterator<char>());
    const auto parsed = gv::gvpkg::parse(real);
    GV_CHECK(parsed.ok);
    GV_CHECK(gv::cloud::verifyNativePackage(real, hash, error));
    bool hasScene = false;
    for (const auto& a : parsed.assets) hasScene = hasScene || a.path == "scene.json";
    GV_CHECK(hasScene);
    std::cout << "real package ok: " << argv[1] << " bytes=" << real.size()
              << " assets=" << parsed.assets.size()
              << " manifest=" << parsed.manifestJson().substr(0, 120) << "...\n";
  }
  std::cout << "gvpkg tests passed\n";
  return 0;
}
