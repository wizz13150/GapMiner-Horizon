#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

// Opt-in, startup-only observational trace. Never synchronizes the device or
// changes arithmetic. The process-wide cap also bounds repeated bad rebinds.
class AstraStartupTrace {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start_ = Clock::now();
  Clock::time_point last_ = start_;
  std::string path_;
  const char* scope_;
  int device_;
public:
  AstraStartupTrace(const char* scope, int device) : scope_(scope), device_(device) {
    const char* directory = std::getenv("GAPMINER_ASTRA_STARTUP_TRACE_DIR");
    if (directory && *directory) {
#if defined(_WIN32)
      const int pid = _getpid();
#else
      const int pid = getpid();
#endif
      path_ = std::string(directory) + "/startup-" + std::to_string(pid) +
              "-" + std::to_string(device_) + ".jsonl";
    }
    mark("begin");
  }
  ~AstraStartupTrace() { mark("end"); }
  void mark(const char* phase) noexcept {
    if (path_.empty()) return;
    static std::atomic<unsigned> lines{0};
    if (lines.fetch_add(1, std::memory_order_relaxed) >= 512u) return;
    const auto now = Clock::now();
    const auto utc = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const double elapsed = std::chrono::duration<double>(now - start_).count();
    const double delta = std::chrono::duration<double>(now - last_).count();
    last_ = now;
    FILE* out = std::fopen(path_.c_str(), "ab");
    if (!out) return;
    std::fprintf(out, "{\"utc_ms\":%lld,\"scope\":\"%s\",\"device\":%d,\"phase\":\"%s\",\"elapsed_s\":%.6f,\"delta_s\":%.6f}\n",
                 static_cast<long long>(utc), scope_, device_, phase, elapsed, delta);
    std::fclose(out);
  }
};
