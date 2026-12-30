#include "../src/InteractiveConsolePanel.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>

class NullBuffer : public std::streambuf {
 public:
  int overflow(int character) { return character; }
};

int main() {
  const std::string path = "console-panel-stress.jsonl";
  std::remove(path.c_str());
  std::atomic<bool> running(true);
  std::atomic<unsigned long long> rate(1u);
  std::thread writer([&]() {
    unsigned sequence = 0u;
    while (running.load(std::memory_order_relaxed)) {
      const std::string record =
          "{\"event\":\"gpu_host_validated\",\"result_id\":\"id-" +
          std::to_string(sequence % 32u) +
          "\",\"timestamp_utc\":\"2026-08-03T14:00:00Z\","
          "\"shift\":512,\"gap_length\":1234,\"merit\":" +
          std::to_string(22u + sequence % 20u) +
          ",\"gap_start_hex\":\"deadbeef\","
          "\"gap_end_hex\":\"feedface\"}\n";
      FILE *output = std::fopen(path.c_str(), "ab");
      if (output != NULL) {
        (void)std::fwrite(record.data(), 1u, record.size(), output);
        std::fclose(output);
      }
      rate.fetch_add(1u, std::memory_order_relaxed);
      gapminer::console::record_share_history(
          sequence % 3u == 0u
              ? gapminer::console::ShareOutcome::kAccepted
              : gapminer::console::ShareOutcome::kSubmitted,
          22.0 + static_cast<double>(sequence % 20u));
      ++sequence;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  });

  gapminer::console::InteractivePanel panel;
  NullBuffer sink;
  std::streambuf *original = std::cout.rdbuf(&sink);
  for (unsigned iteration = 0u; iteration < 10000u; ++iteration) {
    assert(panel.process_key('I'));
    assert(panel.page() == gapminer::console::PanelPage::kMain);
    const int choice = '1' + static_cast<int>(iteration % 6u);
    assert(panel.process_key(choice));

    const unsigned long long snapshot_rate =
        rate.load(std::memory_order_relaxed);
    gapminer::console::PanelLiveView live;
    live.pool_mode = true;
    live.mode = "GPU-CRT";
    live.shift = "512";
    live.target = "21.000";
    live.search_merit = "40";
    live.elapsed = "00:10:00";
    live.prp_rate = std::to_string(snapshot_rate);
    live.interval_rate = std::to_string(snapshot_rate / 2u);
    live.legacy_pps = std::to_string(snapshot_rate * 10u);
    live.pipeline = "concurrent snapshot";
    live.quality = "immutable view";
    live.pool_endpoint = "pool.example:1234";
    live.pool_connected = true;
    live.pool_authorized = true;
    live.pool_job_age_seconds = iteration % 60u;
    live.pool_share_target = "18.000";
    live.pool_pending_shares = iteration % 4u;
    live.submission.submitted = iteration;
    live.submission.accepted = iteration / 2u;
    live.submission.rejected = iteration / 20u;
    live.submission.stale = iteration / 10u;
    live.submission.network_blocks = iteration / 1000u;
    live.share_history = gapminer::console::share_history_snapshot();
    live.errors = 0u;
    panel.render(live, path);

    assert(panel.process_key(iteration % 2u == 0u ? 'I' : 27));
    assert(!panel.active());
  }
  std::cout.rdbuf(original);
  running.store(false, std::memory_order_relaxed);
  writer.join();
  std::remove(path.c_str());
  return 0;
}
