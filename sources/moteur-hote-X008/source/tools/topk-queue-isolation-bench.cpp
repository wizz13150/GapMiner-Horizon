// SPDX-License-Identifier: GPL-3.0-or-later
// Read-only companion microbenchmark: models the current ChineseSieve Top-K
// critical section (RB-tree admission, eviction, bitmap vector copy and free).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace {

struct Candidate {
  std::uint64_t priority;
  std::uint64_t id;
  std::vector<std::uint64_t> bitmap;
};

struct Better {
  bool operator()(const Candidate* left, const Candidate* right) const {
    if (left->priority != right->priority)
      return left->priority > right->priority;
    return left->id < right->id;
  }
};

struct ThreadStats {
  std::uint64_t attempts = 0;
  std::uint64_t admitted = 0;
  std::uint64_t wait_ns = 0;
  std::uint64_t hold_ns = 0;
};

using Clock = std::chrono::steady_clock;

struct TopK {
  explicit TopK(std::size_t limit) : limit(limit) {}
  ~TopK() {
    for (std::set<Candidate*, Better>::iterator it = values.begin();
         it != values.end(); ++it)
      delete *it;
  }

  std::mutex mutex;
  std::set<Candidate*, Better> values;
  const std::size_t limit;
};

void prefill(TopK* queue) {
  for (std::size_t i = 0; i < queue->limit; ++i) {
    Candidate* candidate = new Candidate();
    candidate->priority = i;
    candidate->id = i;
    queue->values.insert(candidate);
  }
}

double elapsed_seconds(const Clock::time_point& begin) {
  return std::chrono::duration<double>(Clock::now() - begin).count();
}

void run_case(const char* label, std::size_t words, unsigned producers,
              unsigned operations, std::size_t limit) {
  TopK queue(limit);
  prefill(&queue);
  std::vector<std::uint64_t> source(words, UINT64_C(0x9e3779b185ebca87));
  std::atomic<std::uint64_t> ticket(limit + 1u);
  std::vector<ThreadStats> stats(producers);
  std::vector<std::thread> workers;
  const Clock::time_point begin = Clock::now();

  for (unsigned producer = 0; producer < producers; ++producer) {
    workers.push_back(std::thread([&, producer]() {
      ThreadStats& local = stats[producer];
      for (unsigned op = 0; op < operations; ++op) {
        Candidate* candidate = new Candidate();
        candidate->priority = ticket.fetch_add(1u, std::memory_order_relaxed);
        candidate->id = candidate->priority;
        const Clock::time_point before_lock = Clock::now();
        queue.mutex.lock();
        const Clock::time_point locked = Clock::now();
        ++local.attempts;
        std::set<Candidate*, Better>::iterator worst = queue.values.end();
        --worst;
        if (Better()(candidate, *worst)) {
          Candidate* evicted = *worst;
          queue.values.erase(worst);
          if (words != 0u)
            candidate->bitmap.assign(source.begin(), source.end());
          queue.values.insert(candidate);
          delete evicted;
          ++local.admitted;
          candidate = NULL;
        }
        const Clock::time_point released = Clock::now();
        queue.mutex.unlock();
        local.wait_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                locked - before_lock).count());
        local.hold_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                released - locked).count());
        delete candidate;
      }
    }));
  }
  for (std::size_t i = 0; i < workers.size(); ++i)
    workers[i].join();

  ThreadStats total;
  for (std::size_t i = 0; i < stats.size(); ++i) {
    total.attempts += stats[i].attempts;
    total.admitted += stats[i].admitted;
    total.wait_ns += stats[i].wait_ns;
    total.hold_ns += stats[i].hold_ns;
  }
  const double seconds = elapsed_seconds(begin);
  const double attempts = static_cast<double>(total.attempts);
  std::cout << std::fixed << std::setprecision(1)
            << "case=" << label
            << " words=" << words
            << " producers=" << producers
            << " attempts=" << total.attempts
            << " admitted=" << total.admitted
            << " attempts_s=" << attempts / seconds
            << " wall_ns_attempt=" << seconds * 1e9 / attempts
            << " mutex_wait_ns_attempt=" << total.wait_ns / attempts
            << " mutex_hold_ns_attempt=" << total.hold_ns / attempts
            << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  const unsigned operations = argc > 1
      ? static_cast<unsigned>(std::strtoul(argv[1], NULL, 10)) : 100000u;
  const std::size_t limit = argc > 2
      ? static_cast<std::size_t>(std::strtoull(argv[2], NULL, 10)) : 10000u;
  if (operations == 0u || limit == 0u) {
    std::cerr << "usage: topk-queue-isolation-bench [operations limit]\n";
    return 2;
  }
  // Packed rows for current CRT files: ceil(5843/64), ceil(11319/64),
  // ceil(18863/64), with the current r3 producer/consumer thread splits.
  run_case("shift129_metadata", 0u, 4u, operations, limit);
  run_case("shift129_bitmap", 92u, 4u, operations, limit);
  run_case("shift512_metadata", 0u, 3u, operations, limit);
  run_case("shift512_bitmap", 177u, 3u, operations, limit);
  run_case("shift1024_metadata", 0u, 2u, operations, limit);
  run_case("shift1024_bitmap", 295u, 2u, operations, limit);
  return 0;
}
