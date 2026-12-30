#include "../src/gpu/cuda/PacerRowFinalizeContract.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr std::uint32_t kActive = 0u;
constexpr std::uint32_t kEmpty = 1u;
constexpr std::uint32_t kNonempty = 2u;

gapminer_cuda_detail::PacerRowFinalization independent_oracle(
    bool generation_matches,
    std::uint32_t remaining,
    std::uint32_t disposition,
    std::uint32_t positives,
    std::uint32_t ranks,
    bool complete_domain) {
  bool invalid = !generation_matches || remaining > ranks;
  bool empty = false;
  switch (disposition) {
    case kEmpty:
      invalid = invalid || !complete_domain || remaining != 0u ||
                positives != 0u;
      empty = !invalid;
      break;
    case kNonempty:
      invalid = invalid || positives == 0u;
      break;
    default:
      invalid = true;
      break;
  }
  return {empty, invalid};
}

}  // namespace

int main() {
  constexpr std::array<std::uint32_t, 5> ranks = {1u, 31u, 32u, 33u, 761u};
  constexpr std::array<std::uint32_t, 4> dispositions = {
      kActive, kEmpty, kNonempty, 3u};
  std::uint64_t cases = 0u;
  for (const std::uint32_t rank_count : ranks) {
    const std::array<std::uint32_t, 4> remaining = {
        0u, 1u, rank_count, rank_count + 1u};
    const std::array<std::uint32_t, 4> positives = {
        0u, 1u, 2u, rank_count};
    for (const bool generation_matches : {false, true}) {
      for (const bool complete_domain : {false, true}) {
        for (const std::uint32_t disposition : dispositions) {
          for (const std::uint32_t left : remaining) {
            for (const std::uint32_t positive_count : positives) {
              const auto actual =
                  gapminer_cuda_detail::evaluate_pacer_row_finalization(
                      generation_matches,
                      left,
                      disposition,
                      kEmpty,
                      kNonempty,
                      positive_count,
                      rank_count,
                      complete_domain);
              const auto expected = independent_oracle(
                  generation_matches,
                  left,
                  disposition,
                  positive_count,
                  rank_count,
                  complete_domain);
              if (actual.empty != expected.empty ||
                  actual.invalid != expected.invalid ||
                  (actual.invalid && actual.empty)) {
                std::cerr << "status=FAIL contract_case=" << cases << '\n';
                return 1;
              }
              ++cases;
            }
          }
        }
      }
    }
  }

  constexpr std::array<std::uint32_t, 10> row_counts = {
      1u, 31u, 32u, 33u, 127u, 128u, 129u, 511u, 512u, 513u};
  std::uint64_t packed_batches = 0u;
  for (const std::uint32_t row_count : row_counts) {
    const std::uint32_t word_count = (row_count + 31u) / 32u;
    std::vector<std::uint32_t> actual_words(word_count, 0u);
    std::vector<std::uint32_t> expected_words(word_count, 0u);
    for (std::uint32_t row = 0u; row < row_count; ++row) {
      const bool generation_matches = row % 17u != 0u;
      const std::uint32_t disposition =
          row % 11u == 0u ? kActive :
          row % 5u == 0u ? kEmpty : kNonempty;
      const std::uint32_t positives =
          disposition == kNonempty ? 1u + (row % 3u) : 0u;
      const std::uint32_t remaining =
          disposition == kEmpty ? 0u : row % 762u;
      const auto actual =
          gapminer_cuda_detail::evaluate_pacer_row_finalization(
              generation_matches,
              remaining,
              disposition,
              kEmpty,
              kNonempty,
              positives,
              761u,
              true);
      const auto expected = independent_oracle(
          generation_matches,
          remaining,
          disposition,
          positives,
          761u,
          true);
      if (actual.empty)
        actual_words[row >> 5u] |= UINT32_C(1) << (row & 31u);
      if (expected.empty)
        expected_words[row >> 5u] |= UINT32_C(1) << (row & 31u);
    }
    if (actual_words != expected_words) {
      std::cerr << "status=FAIL packed_rows=" << row_count << '\n';
      return 1;
    }
    ++packed_batches;
  }

  std::cout << "status=PASS cases=" << cases
            << " packed_batches=" << packed_batches << '\n';
  return 0;
}
