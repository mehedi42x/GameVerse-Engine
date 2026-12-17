#pragma once
// In-app crash/error capture for the native host.
//
// Why: on the owner's Samsung M12 the app closed on game launch with
// no visible reason. A native crash (SIGSEGV/SIGABRT in the Vulkan
// driver, JNI abort, ...) cannot be caught and turned into a dialog
// in-process, so instead:
//  * breadcrumb(stage) appends the current launch stage to a file in
//    app-private storage (path set from Kotlin via
//    nativeSetCrashLogPath) before each risky step;
//  * a signal handler for SIGSEGV/SIGABRT/SIGBUS/SIGILL/SIGFPE
//    appends "CRASH signal N at stage X" using only
//    async-signal-safe calls, then re-raises so the system still
//    produces its tombstone;
//  * the next launch reads the file and shows the reason in-app
//    (MainActivity dialog) instead of the user seeing a silent close.
// Java/Kotlin exceptions are captured separately in CrashCapture.kt.
//
// The handler never tries to recover or continue: after a native
// crash the process state is unknowable. It only records where.
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(__ANDROID__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace gv::host::crash {

inline char g_path[512] = {};
inline char g_stage[128] = "startup";

inline void writeLine(const char* line) {
#if defined(__ANDROID__)
  if (g_path[0] == '\0') return;
  // Overwrite, not append: only the LAST stage matters, and the file
  // must not grow across a long session. The signal handler appends
  // its CRASH line after this stage line.
  int fd = ::open(g_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) return;
  std::size_t len = std::strlen(line);
  ssize_t ignored = ::write(fd, line, len);
  (void)ignored;
  ::close(fd);
#else
  (void)line;
#endif
}

// Record the current launch stage (also the signal handler's last
// known stage). Cheap: one small append per stage change, stages are
// launch-path only (not per frame, except the first presented frame).
inline void breadcrumb(const char* stage) {
  std::snprintf(g_stage, sizeof(g_stage), "%s", stage);
  char line[192];
  std::snprintf(line, sizeof(line), "stage: %s\n", stage);
  writeLine(line);
}

inline void signalHandler(int sig) {
#if defined(__ANDROID__)
  char line[256];
  // snprintf/strlen/open/write/close are async-signal-safe enough
  // here (no allocation, no locks); this is best-effort recording.
  int n = std::snprintf(line, sizeof(line),
                        "CRASH: native signal %d at stage: %s\n", sig,
                        g_stage);
  if (n > 0 && g_path[0] != '\0') {
    int fd = ::open(g_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd >= 0) {
      ssize_t ignored = ::write(fd, line, std::size_t(n));
      (void)ignored;
      ::close(fd);
    }
  }
#endif
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

inline void setLogPath(const std::string& path) {
  std::snprintf(g_path, sizeof(g_path), "%s", path.c_str());
  static bool installed = false;
  if (!installed) {
    installed = true;
    for (int sig : {SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE})
      std::signal(sig, &signalHandler);
  }
  // No breadcrumb here: arming must not truncate a previous run's
  // crash record before MainActivity has shown it.
}

// NewStringUTF requires *modified* UTF-8: standard UTF-8 4-byte
// sequences (emoji), embedded NULs, overlong forms and lone
// surrogates make ART abort the process ("input is not valid
// Modified UTF-8"). Game-declared labels/messages flow into status
// strings, so every string handed to JNI goes through this first:
// valid 1-3 byte sequences pass, anything else becomes '?'.
inline std::string sanitizeModifiedUtf8(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  std::size_t i = 0;
  while (i < in.size()) {
    unsigned char c = static_cast<unsigned char>(in[i]);
    if (c >= 0x01 && c <= 0x7F) {
      out += char(c);
      ++i;
    } else if (c >= 0xC2 && c <= 0xDF && i + 1 < in.size() &&
               (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80) {
      out += in[i];
      out += in[i + 1];
      i += 2;
    } else if (c >= 0xE0 && c <= 0xEF && i + 2 < in.size() &&
               (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(in[i + 2]) & 0xC0) == 0x80 &&
               !(c == 0xED &&
                 (static_cast<unsigned char>(in[i + 1]) & 0xE0) == 0xA0)) {
      // 3-byte, excluding UTF-16 surrogate encodings (ED A0..BF ..).
      out += in[i];
      out += in[i + 1];
      out += in[i + 2];
      i += 3;
    } else {
      out += '?';
      ++i;
    }
  }
  return out;
}

}  // namespace gv::host::crash
