#pragma once
// Cloud package download client — platform-neutral C++ interface + policy.
//
// The existing single backend already serves everything this needs
// (GET /api/games/:id/package/manifest, POST .../download-session,
// GET .../package/download with HTTP Range + x-content-sha256 /
// x-package-version headers, POST .../install-record). Nothing here
// changes the backend or portal: format negotiation is additive — the
// client declares the package formats it can read, the server keeps
// serving v1 scene JSON until it publishes v2 .gvpkg for that game
// (docs/NATIVE_PACKAGE_MIGRATION.md, step 3).
//
// Split of responsibility:
//   Kotlin (apps/android-kotlin/.../CloudPackageClient.kt) owns sockets,
//   files, Keystore tokens and UI progress; it implements ITransport /
//   IPackageStore over JNI or mirrors this policy in Kotlin.
//   This header owns the decisions that must not drift between clients:
//   resume only on an exact Range match, fail closed without a hash,
//   verify whole-file + trailer + section + asset hashes before install,
//   install atomically beside the previous version, keep one rollback.
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gv/gvpkg.hpp"

namespace gv::cloud {

struct RemoteManifest {
  std::string gameId;
  std::string packageVersion;
  std::string entryScene;
  std::uint64_t packageSize = 0;
  std::string contentHashHex;  // SHA-256 of the exact package bytes
  std::string signatureHex;    // legacy HMAC over contentHash, may be empty
  std::string signatureEd25519Hex;  // 64-byte Ed25519 signature over lowercase contentHash hex, hex encoded
  std::string signaturePublicKeyHex;  // server-advertised key; trusted only if pinned below
  std::string downloadUrl;     // relative to API base, or absolute https
  int formatVersion = 1;       // 1 = legacy scene JSON, 2 = native .gvpkg
};

struct InstalledPackage {
  std::string gameId;
  std::string version;
  std::string contentHashHex;
  int formatVersion = 1;
  std::string path;  // package.json (v1) or package.gvpkg (v2), per version dir
};

enum class DownloadState {
  Idle, CheckingManifest, Downloading, Verifying, Installing,
  Installed, UpToDate, Cancelled, Failed,
};

struct Progress {
  std::string gameId;
  std::uint64_t bytesDownloaded = 0;
  std::uint64_t totalBytes = 0;
  DownloadState state = DownloadState::Idle;
};

struct Result {
  bool ok = false;
  DownloadState state = DownloadState::Failed;
  std::string error;
  std::optional<InstalledPackage> installed;
};

enum class SignaturePolicy { Required, Optional };

// Ed25519 verification supplied by the platform (no crypto dependency in
// the engine). Implementations must verify the signature over the exact
// lowercase hex content-hash string, matching backend package-verify.ts.
struct ISignatureVerifier {
  virtual ~ISignatureVerifier() = default;
  virtual bool verifyEd25519(const std::string& publicKeyHex,
                             const std::string& contentHashHex,
                             const std::string& signatureHex) = 0;
};

struct SignatureTrust {
  SignaturePolicy policy = SignaturePolicy::Required;
  // Pinned raw Ed25519 public keys (64 hex chars). Empty in Required mode
  // fails closed; a server-advertised key is never trusted by itself.
  std::vector<std::string> pinnedPublicKeysHex;
  ISignatureVerifier* verifier = nullptr;
};

inline bool isHex(const std::string& s, std::size_t chars) {
  if (s.size() != chars) return false;
  for (char c : s) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                    (c >= 'A' && c <= 'F');
    if (!ok) return false;
  }
  return true;
}

inline std::string lowerHex(std::string s) {
  for (char& c : s) if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
  return s;
}

// Fail-closed authenticity gate. Optional mode still rejects malformed or
// unpinned signatures when one is presented; it only tolerates absence.
inline bool verifyManifestSignature(const RemoteManifest& manifest,
                                    const SignatureTrust& trust,
                                    std::string& error) {
  const bool present = !manifest.signatureEd25519Hex.empty() ||
                       !manifest.signaturePublicKeyHex.empty();
  if (!present) {
    if (trust.policy == SignaturePolicy::Required) {
      error = "package signature required but manifest is unsigned";
      return false;
    }
    return true;
  }
  if (!isHex(manifest.signatureEd25519Hex, 128) ||
      !isHex(manifest.signaturePublicKeyHex, 64)) {
    error = "package Ed25519 signature malformed";
    return false;
  }
  const std::string advertised = lowerHex(manifest.signaturePublicKeyHex);
  bool pinned = false;
  for (const auto& key : trust.pinnedPublicKeysHex) {
    if (isHex(key, 64) && lowerHex(key) == advertised) pinned = true;
  }
  if (!pinned) {
    error = "package signing key is not pinned";
    return false;
  }
  if (!trust.verifier) {
    error = "package signature verifier unavailable";
    return false;
  }
  if (!trust.verifier->verifyEd25519(advertised, lowerHex(manifest.contentHashHex),
                                     lowerHex(manifest.signatureEd25519Hex))) {
    error = "package Ed25519 signature invalid";
    return false;
  }
  return true;
}

// SHA-256 supplied by the platform (no crypto dependency in the engine).
struct IHash {
  virtual ~IHash() = default;
  virtual std::array<std::uint8_t, 32> sha256(std::span<const std::uint8_t>) = 0;
  virtual std::string sha256Hex(std::span<const std::uint8_t>) = 0;
};

// HTTP transport. Implementations must: HTTPS only, never forward the
// session token to a non-API host, honour `cancel`, and report the exact
// Content-Range start so resume can be validated by the policy below.
struct ITransport {
  struct Response {
    int status = 0;                    // 200 full body, 206 range slice
    std::uint64_t rangeStart = 0;      // parsed Content-Range start (206)
    std::uint64_t contentLength = 0;
    std::string contentSha256Header;   // x-content-sha256, may be empty
    std::string packageVersionHeader;  // x-package-version, may be empty
  };
  virtual ~ITransport() = default;
  // Stream the body to `sink`; return false on transport error/cancel.
  // `out.status`/`out.rangeStart` must be set before the first sink call.
  virtual bool get(const std::string& url, std::uint64_t rangeFrom,
                   const std::function<bool(std::span<const std::uint8_t>)>& sink,
                   const std::atomic<bool>& cancel, Response& out) = 0;
};

// On-device package store: versioned directories + atomic current pointer,
// e.g. games/<id>/versions/<version>/package.gvpkg and current.json.
// A failed/corrupt install must never destroy the playable previous one.
struct IPackageStore {
  virtual ~IPackageStore() = default;
  virtual std::optional<InstalledPackage> current(const std::string& gameId) = 0;
  virtual std::uint64_t partialSize(const std::string& gameId,
                                    const std::string& version) = 0;
  virtual bool appendPartial(const std::string& gameId, const std::string& version,
                             std::span<const std::uint8_t> chunk, bool truncate) = 0;
  virtual std::vector<std::uint8_t> readPartial(const std::string& gameId,
                                                const std::string& version) = 0;
  virtual void discardPartial(const std::string& gameId, const std::string& version) = 0;
  // Atomically promote a verified partial to installed + current pointer,
  // retaining the previous version for rollback().
  virtual bool installVerified(const InstalledPackage& pkg) = 0;
  virtual bool rollback(const std::string& gameId) = 0;
};

inline bool isHex64(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                    (c >= 'A' && c <= 'F');
    if (!ok) return false;
  }
  return true;
}

inline std::string toHex(std::span<const std::uint8_t> bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (std::uint8_t b : bytes) { out += kHex[b >> 4]; out += kHex[b & 0xf]; }
  return out;
}

// Full v2 verification: trailer, every section, every asset. The
// whole-file hash is checked separately against the server manifest.
inline bool verifyNativePackage(std::span<const std::uint8_t> bytes, IHash& hash,
                                std::string& error) {
  const gvpkg::Package pkg = gvpkg::parse(bytes);
  if (!pkg.ok) { error = pkg.error; return false; }
  const std::size_t trailerOffset = bytes.size() - gvpkg::kTrailerSize;
  if (toHex(pkg.trailerSha256) != hash.sha256Hex(bytes.first(trailerOffset))) {
    error = "trailer hash mismatch";
    return false;
  }
  for (const auto& s : pkg.sections) {
    if (toHex(s.sha256) != hash.sha256Hex(s.payload)) {
      error = "section hash mismatch";
      return false;
    }
  }
  for (const auto& a : pkg.assets) {
    if (hash.sha256Hex(pkg.assetBytes(a)) != a.sha256Hex) {
      error = "asset hash mismatch: " + a.path;
      return false;
    }
  }
  return true;
}

class CloudPackageClient {
 public:
  CloudPackageClient(ITransport& transport, IPackageStore& store, IHash& hash,
                     SignatureTrust trust = {})
      : transport_(transport), store_(store), hash_(hash), trust_(std::move(trust)) {}

  // Formats this client can install, best first. Sent as negotiation
  // metadata; a server that only has v1 keeps serving v1.
  static std::vector<int> acceptedFormatVersions() { return {2, 1}; }

  Result ensureInstalled(const RemoteManifest& manifest,
                         const std::function<void(const Progress&)>& onProgress,
                         const std::atomic<bool>& cancel) {
    auto fail = [](std::string why) {
      return Result{false, DownloadState::Failed, std::move(why), std::nullopt};
    };
    if (manifest.formatVersion != 1 && manifest.formatVersion != 2) {
      return fail("unsupported package formatVersion");
    }
    // Fail closed: no verifiable hash, no install. Ever.
    if (!isHex64(manifest.contentHashHex)) {
      return fail("manifest has no verifiable content hash");
    }
    {
      std::string sigError;
      if (!verifyManifestSignature(manifest, trust_, sigError)) return fail(sigError);
    }
    if (auto cur = store_.current(manifest.gameId);
        cur && cur->version == manifest.packageVersion &&
        cur->contentHashHex == manifest.contentHashHex) {
      return Result{true, DownloadState::UpToDate, "", cur};
    }

    std::uint64_t have = store_.partialSize(manifest.gameId, manifest.packageVersion);
    if (manifest.packageSize > 0 && have > manifest.packageSize) {
      store_.discardPartial(manifest.gameId, manifest.packageVersion);
      have = 0;
    }
    bool firstChunk = true;
    std::uint64_t downloaded = have;
    ITransport::Response response;
    const bool transported = transport_.get(
        manifest.downloadUrl, have,
        [&](std::span<const std::uint8_t> chunk) {
          if (cancel.load()) return false;
          // A 200 answer to a Range request restarts from zero; the
          // partial must be truncated, not appended to.
          const bool truncate = firstChunk && response.status == 200;
          firstChunk = false;
          if (!store_.appendPartial(manifest.gameId, manifest.packageVersion,
                                    chunk, truncate)) {
            return false;
          }
          downloaded = (truncate ? 0 : downloaded) + chunk.size();
          if (onProgress) {
            onProgress(Progress{manifest.gameId, downloaded, manifest.packageSize,
                                DownloadState::Downloading});
          }
          return true;
        },
        cancel, response);
    if (cancel.load()) {
      return Result{false, DownloadState::Cancelled, "cancelled", std::nullopt};
    }
    if (!transported) return fail("download transport failed");
    if (have > 0 && response.status == 206 && response.rangeStart != have) {
      store_.discardPartial(manifest.gameId, manifest.packageVersion);
      return fail("server resumed at the wrong offset; partial discarded");
    }
    if (response.status != 200 && response.status != 206) {
      return fail("download HTTP " + std::to_string(response.status));
    }
    if (!response.packageVersionHeader.empty() &&
        response.packageVersionHeader != manifest.packageVersion) {
      return fail("package version header mismatch");
    }

    const std::vector<std::uint8_t> bytes =
        store_.readPartial(manifest.gameId, manifest.packageVersion);
    if (manifest.packageSize > 0 && bytes.size() != manifest.packageSize) {
      if (bytes.size() > manifest.packageSize) {
        store_.discardPartial(manifest.gameId, manifest.packageVersion);
      }  // short partial is kept for Range resume
      return fail("package size mismatch");
    }
    if (onProgress) {
      onProgress(Progress{manifest.gameId, bytes.size(), manifest.packageSize,
                          DownloadState::Verifying});
    }
    if (hash_.sha256Hex(bytes) != manifest.contentHashHex) {
      store_.discardPartial(manifest.gameId, manifest.packageVersion);
      return fail("content hash mismatch; download discarded");
    }
    if (manifest.formatVersion == 2) {
      std::string error;
      if (!verifyNativePackage(bytes, hash_, error)) {
        store_.discardPartial(manifest.gameId, manifest.packageVersion);
        return fail("native package verification failed: " + error);
      }
    } else if (gvpkg::isNativePackage(bytes)) {
      return fail("server declared v1 but sent a native v2 container");
    }

    InstalledPackage pkg{manifest.gameId, manifest.packageVersion,
                         manifest.contentHashHex, manifest.formatVersion, ""};
    if (!store_.installVerified(pkg)) return fail("atomic install failed");
    if (onProgress) {
      onProgress(Progress{manifest.gameId, bytes.size(), manifest.packageSize,
                          DownloadState::Installed});
    }
    return Result{true, DownloadState::Installed, "",
                  store_.current(manifest.gameId)};
  }

 private:
  ITransport& transport_;
  IPackageStore& store_;
  IHash& hash_;
  SignatureTrust trust_;
};

}  // namespace gv::cloud
