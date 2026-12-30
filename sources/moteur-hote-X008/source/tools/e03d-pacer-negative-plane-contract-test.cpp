// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only contract for the default-off PACER negative-plane producer.

#include "../src/gpu/cuda/PacerNegativePlaneCache.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using gapminer_cuda_detail::PacerNegativePlaneAction;
using gapminer_cuda_detail::PacerNegativePlaneCache;
using gapminer_cuda_detail::PacerNegativePlaneKey;
using gapminer_cuda_detail::PacerNegativePlanePlan;

constexpr std::uint32_t kRanks = 761u;
constexpr std::uint32_t kWords = (kRanks + 31u) / 32u;
constexpr std::uint32_t kEventsPerProducer = 113u;

struct Event {
  std::uint32_t row;
  std::uint32_t rank;
  bool negative;
};

std::vector<std::uint32_t> direct_oracle(
    const std::vector<Event>& events,
    std::uint32_t row_begin,
    std::uint32_t row_count) {
  std::vector<std::uint32_t> bitmap(
      static_cast<std::size_t>(row_count) * kWords, 0u);
  for (const Event& event : events) {
    if (!event.negative || event.row < row_begin ||
        event.row >= row_begin + row_count)
      continue;
    const std::uint32_t row = event.row - row_begin;
    bitmap[static_cast<std::size_t>(row) * kWords + (event.rank >> 5u)] |=
        UINT32_C(1) << (event.rank & 31u);
  }
  return bitmap;
}

PacerNegativePlaneKey make_key(std::uint32_t consumer_rows,
                               std::uint32_t producer_rows,
                               std::uint64_t generation = 1u,
                               std::uint64_t hazard_space = 8192u) {
  PacerNegativePlaneKey key;
  key.binding_epoch = 7u;
  key.generation = generation;
  key.hazard_space = hazard_space;
  key.consumer_rows = consumer_rows;
  key.producer_rows = producer_rows;
  key.window_size = 11318u;
  key.bitmap_words = kWords;
  key.rank_count = kRanks;
  key.first_record = 262144u;
  key.record_count = 1024u;
  key.base_mod8 = 3u;
  key.step_mod8 = 1u;
  return key;
}

void require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void run_case(std::uint32_t consumer_rows,
              std::uint32_t producer_rows,
              std::uint64_t hazard_space) {
  require(producer_rows % consumer_rows == 0u,
          "test geometry is not slice divisible");
  PacerNegativePlaneCache cache;
  require(cache.configure(consumer_rows, producer_rows),
          "dynamic geometry was rejected");
  const PacerNegativePlaneKey key =
      make_key(consumer_rows, producer_rows, 1u, hazard_space);

  std::vector<Event> events;
  events.reserve(kEventsPerProducer * cache.slice_count());
  for (std::uint32_t row = 0u; row < producer_rows; ++row) {
    if ((row % 37u) == 0u)
      events.push_back(Event{row, (row * 13u) % kRanks, true});
    if ((row % 53u) == 0u)
      events.push_back(Event{row, (row * 17u + 3u) % kRanks, false});
    if ((row % 71u) == 0u)
      events.push_back(Event{row, (row * 19u + 5u) % kRanks, true});
  }
  const std::vector<std::uint32_t> direct =
      direct_oracle(events, 0u, producer_rows);
  const auto produce = cache.plan(true, false, 0u, key);
  require(produce.action == PacerNegativePlaneAction::kProduce,
          "producer was not selected");
  require(produce.marking_rows == producer_rows,
          "producer geometry drift");
  const std::vector<std::uint32_t> producer =
      direct_oracle(events, 0u, producer_rows);
  require(cache.commit_producer(0u, key), "producer commit failed");

  std::vector<std::uint32_t> served;
  served.reserve(direct.size());
  for (std::uint32_t slice = 0u; slice < cache.slice_count(); ++slice) {
    const std::uint64_t origin =
        static_cast<std::uint64_t>(slice) * consumer_rows;
    const auto plan = slice == 0u
        ? PacerNegativePlanePlan{
              PacerNegativePlaneAction::kServe, 0u, consumer_rows}
        : cache.plan(true, false, origin, key);
    if (slice != 0u) {
      require(plan.action == PacerNegativePlaneAction::kServe,
              "consumer was not served from producer plane");
      require(plan.slice == slice, "slice sequence drift");
    }
    const auto expected = direct_oracle(
        events, static_cast<std::uint32_t>(origin), consumer_rows);
    const auto actual = std::vector<std::uint32_t>(
        producer.begin() + static_cast<std::ptrdiff_t>(
            slice * consumer_rows * kWords),
        producer.begin() + static_cast<std::ptrdiff_t>(
            (slice + 1u) * consumer_rows * kWords));
    require(actual == expected, "slice differential mismatch");
    served.insert(served.end(), actual.begin(), actual.end());
  }
  require(served == direct, "producer/consumer differential mismatch");
  require(!cache.valid(), "final slice left a live cache");

  const auto stale_producer = cache.plan(true, false, 0u, key);
  require(stale_producer.action == PacerNegativePlaneAction::kProduce,
          "cache did not restart after final slice");
  require(cache.commit_producer(0u, key), "stale producer commit failed");
  const auto stale = cache.plan(true, false, consumer_rows * 3u, key);
  require(stale.action == PacerNegativePlaneAction::kLegacy,
          "origin discontinuity was served");
  require(!cache.valid() && !cache.producer_pending(),
          "stale origin did not invalidate cache");

  const auto cancelled = cache.plan(true, true, 0u, key);
  require(cancelled.action == PacerNegativePlaneAction::kLegacy,
          "cancelled transaction was not fail-open");
  const auto rebinding = cache.plan(
      true, false, 0u,
      make_key(consumer_rows, producer_rows, 2u, hazard_space));
  require(rebinding.action == PacerNegativePlaneAction::kProduce,
          "generation change did not create a fresh producer");
  require(cache.commit_producer(
              0u, make_key(consumer_rows, producer_rows, 2u, hazard_space)),
          "generation producer commit failed");
  auto bound_key = make_key(
      consumer_rows, producer_rows, 2u, hazard_space);
  bound_key.binding_epoch = 8u;
  const auto binding_stale = cache.plan(
      true, false, consumer_rows, bound_key);
  require(binding_stale.action == PacerNegativePlaneAction::kLegacy,
          "binding change was served");
  require(!cache.valid(), "binding change did not invalidate cache");
  cache.invalidate();
  const auto hazard_fallback = cache.plan(
      true, false, hazard_space,
      make_key(consumer_rows, producer_rows, 3u, hazard_space));
  require(hazard_fallback.action == PacerNegativePlaneAction::kLegacy,
          "insufficient hazard space did not fall open");
}

}  // namespace

int main() {
  try {
    run_case(PacerNegativePlaneCache::kConsumerRows,
             PacerNegativePlaneCache::kProducerRows,
             8192u);
    /* Authenticated live V21 shape: every RTX3090 job carries 2954/2955
     * rows.  Use a two-slice producer so the test exercises the dynamic
     * extent instead of accidentally accepting the retired 512-row gate. */
    constexpr std::uint32_t kLiveConsumerRows = 2955u;
    constexpr std::uint32_t kLiveProducerRows = 5910u;
    run_case(kLiveConsumerRows, kLiveProducerRows, 11820u);
    const std::uint64_t live_cells =
        static_cast<std::uint64_t>(kLiveConsumerRows) * kWords;
    std::cout << "status=PASS direct_cells=";
    std::cout << live_cells
              << " legacy_producer_rows="
              << PacerNegativePlaneCache::kProducerRows
              << " legacy_consumer_rows="
              << PacerNegativePlaneCache::kConsumerRows
              << " live_producer_rows=" << kLiveProducerRows
              << " live_consumer_rows=" << kLiveConsumerRows
              << " live_slices=2 differential=1 conservation=1 stale=1 "
                 "fallback=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "status=FAIL " << error.what() << '\n';
    return 1;
  }
}
