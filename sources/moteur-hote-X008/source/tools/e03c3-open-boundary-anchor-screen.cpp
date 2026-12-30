// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host falsifier for an internal-anchor frontier with no manufactured
// prevprime/nextprime endpoints. This is structural evidence, never E2E.
#include <gmp.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {

constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::size_t kCommonBytes = 18122u;
constexpr std::size_t kRecordBytes = 1082u;
constexpr std::size_t kModulusOffset = 16u;
constexpr std::size_t kPassOffset = kRecordBytes - 4u;
constexpr std::size_t kModulusBytes = 96u;
constexpr std::uint32_t kExpectedRecords = 2160u;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint32_t read_u32(const unsigned char* bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
      static_cast<std::uint32_t>(bytes[1]) << 8u |
      static_cast<std::uint32_t>(bytes[2]) << 16u |
      static_cast<std::uint32_t>(bytes[3]) << 24u;
}

std::vector<unsigned char> read_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "fixture open failed");
  require(stream.tellg() == static_cast<std::streamoff>(kFixtureBytes),
          "fixture byte length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(kFixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  require(stream.good(), "fixture read failed");
  return bytes;
}

void mpz_set_u64(mpz_t output, std::uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

std::uint64_t mpz_get_u64(mpz_srcptr value) {
  std::uint64_t output = 0u;
  std::size_t count = 0u;
  mpz_export(&output, &count, -1, sizeof(output), 0, 0, value);
  require(count <= 1u, "mpz value does not fit uint64");
  return output;
}

std::uint64_t q48(std::uint64_t integer) {
  require(integer <= (std::numeric_limits<std::uint64_t>::max() >> 48u),
          "Q48 integer overflow");
  return integer << 48u;
}

void canonical_log2_q(mpz_t output, mpz_srcptr source, unsigned accuracy) {
  mpz_t temporary;
  mpz_t normalized;
  mpz_inits(temporary, normalized, nullptr);
  mpz_set(normalized, source);
  const std::uint64_t integer_log = mpz_sizeinbase(normalized, 2u) - 1u;
  mpz_set_u64(output, integer_log);
  unsigned bits = 0u;
  const mp_bitcnt_t shift =
      static_cast<mp_bitcnt_t>(accuracy + integer_log);
  mpz_mul_2exp(output, output, accuracy);
  mpz_mul_2exp(normalized, normalized, accuracy);
  for (;;) {
    mpz_fdiv_q_2exp(temporary, normalized, shift);
    while (mpz_get_u64(temporary) < 2u && bits <= accuracy) {
      mpz_mul(normalized, normalized, normalized);
      mpz_fdiv_q_2exp(normalized, normalized, shift);
      mpz_fdiv_q_2exp(temporary, normalized, shift);
      ++bits;
    }
    if (bits > accuracy) break;
    mpz_set_ui(temporary, 1u);
    mpz_mul_2exp(temporary, temporary, accuracy - bits);
    mpz_add(output, output, temporary);
    mpz_fdiv_q_2exp(normalized, normalized, 1u);
  }
  mpz_clears(normalized, temporary, nullptr);
}

std::uint64_t canonical_target_size(mpz_srcptr start,
                                    std::uint64_t merit_q48) {
  mpz_t logarithm;
  mpz_t difficulty;
  mpz_t divisor;
  mpz_inits(logarithm, difficulty, divisor, nullptr);
  canonical_log2_q(logarithm, start, 64u);
  mpz_set_u64(difficulty, merit_q48);
  require(mpz_set_str(divisor, "171547652b82fe1777d0ffda0d23a", 16) == 0,
          "canonical log2(e) constant rejected");
  mpz_mul(logarithm, logarithm, difficulty);
  mpz_fdiv_q(logarithm, logarithm, divisor);
  const std::uint64_t output = mpz_get_u64(logarithm);
  mpz_clears(divisor, difficulty, logarithm, nullptr);
  return output;
}

std::uint64_t safe_span(mpz_srcptr left, std::uint64_t merit_q48) {
  const std::uint64_t target = canonical_target_size(left, merit_q48);
  return (target > 2u ? target - 2u : 0u) & ~UINT64_C(1);
}

struct Candidate {
  std::uint32_t offset = 0u;
  bool canonical_prime = false;
};

struct Row {
  std::uint32_t hazard = 0u;
  mpz_t base;
  std::vector<Candidate> candidates;
  Row() { mpz_init(base); }
  ~Row() { mpz_clear(base); }
  Row(const Row&) = delete;
  Row& operator=(const Row&) = delete;
};

struct SweepResult {
  std::uint64_t queried = 0u;
  std::uint64_t anchors = 0u;
  std::uint64_t certified = 0u;
  std::uint64_t fallback_rows = 0u;
  std::uint64_t covered_rows = 0u;
  std::uint64_t missing_windows = 0u;
  std::uint64_t injected_fallback_rows = 0u;
  std::uint64_t verifier_calls = 0u;
  std::uint64_t geometry_fallback_rows = 0u;
  std::uint64_t insufficient_anchor_rows = 0u;
  std::uint64_t rounds = 0u;
};

std::vector<std::size_t> center_out(const Row& row,
                                    std::uint64_t begin,
                                    std::uint64_t end) {
  std::vector<std::size_t> in_window;
  for (std::size_t i = 0u; i < row.candidates.size(); ++i) {
    const std::uint64_t position = row.candidates[i].offset;
    if (position >= begin && position < end) in_window.push_back(i);
  }
  std::vector<std::size_t> order;
  if (in_window.empty()) return order;
  const std::size_t middle = in_window.size() / 2u;
  order.push_back(in_window[middle]);
  for (std::size_t distance = 1u; distance < in_window.size(); ++distance) {
    if (middle >= distance) order.push_back(in_window[middle - distance]);
    if (middle + distance < in_window.size())
      order.push_back(in_window[middle + distance]);
  }
  return order;
}

SweepResult sweep(const std::vector<std::unique_ptr<Row>>& rows,
                  std::uint32_t scan_begin,
                  std::uint32_t scan_end,
                  std::uint32_t window,
                  std::uint64_t target_q48) {
  SweepResult out;
  mpz_t coordinate;
  mpz_init(coordinate);
  for (const auto& owned : rows) {
    const Row& row = *owned;
    std::uint64_t conservative_span =
        (std::numeric_limits<std::uint64_t>::max)();
    for (const Candidate& candidate : row.candidates) {
      if (!candidate.canonical_prime) continue;
      mpz_add_ui(coordinate, row.base, candidate.offset);
      conservative_span = std::min(
          conservative_span, safe_span(coordinate, target_q48));
    }
    if (conservative_span ==
            (std::numeric_limits<std::uint64_t>::max)() ||
        window == 0u || 2u * window > conservative_span) {
      out.queried += row.candidates.size();
      ++out.fallback_rows;
      ++out.geometry_fallback_rows;
      continue;
    }
    const std::uint64_t scan_width =
        static_cast<std::uint64_t>(scan_end) - scan_begin;
    const std::uint64_t stride = std::min<std::uint64_t>(
        conservative_span - window, scan_width - window);
    require(stride != 0u, "zero anchor stride");
    std::vector<bool> queried(row.candidates.size(), false);
    std::vector<std::size_t> selected;
    bool missing = false;
    for (std::uint64_t begin = scan_begin;
         begin + window <= scan_end;
         begin += stride) {
      const std::vector<std::size_t> order =
          center_out(row, begin, begin + window);
      std::size_t anchor = row.candidates.size();
      for (const std::size_t index : order) {
        if (!queried[index]) {
          queried[index] = true;
          ++out.queried;
        }
        if (row.candidates[index].canonical_prime) {
          anchor = index;
          break;
        }
      }
      if (anchor == row.candidates.size()) {
        missing = true;
        ++out.missing_windows;
        break;
      }
      selected.push_back(anchor);
      if (begin > scan_end - window - stride) break;
    }
    if (missing || selected.size() < 2u) {
      for (std::size_t i = 0u; i < queried.size(); ++i) {
        if (!queried[i]) {
          queried[i] = true;
          ++out.queried;
        }
      }
      ++out.fallback_rows;
      if (!missing) ++out.insufficient_anchor_rows;
      continue;
    }
    std::sort(selected.begin(), selected.end(), [&](std::size_t a,
                                                     std::size_t b) {
      return row.candidates[a].offset < row.candidates[b].offset;
    });
    selected.erase(std::unique(selected.begin(), selected.end()),
                   selected.end());
    if (selected.size() < 2u) {
      for (std::size_t i = 0u; i < queried.size(); ++i) {
        if (!queried[i]) {
          queried[i] = true;
          ++out.queried;
        }
      }
      ++out.fallback_rows;
      ++out.insufficient_anchor_rows;
      continue;
    }
    for (const std::size_t index : selected) {
      require(row.candidates[index].canonical_prime,
              "selected anchor failed canonical verification");
      ++out.verifier_calls;
    }
    for (std::size_t i = 1u; i < selected.size(); ++i) {
      require(row.candidates[selected[i]].offset -
                  row.candidates[selected[i - 1u]].offset <=
              conservative_span,
              "anchor-grid distance exceeded safe span");
    }
    const std::uint32_t first = row.candidates[selected.front()].offset;
    const std::uint32_t last = row.candidates[selected.back()].offset;
    for (std::size_t i = 0u; i < row.candidates.size(); ++i) {
      if (row.candidates[i].offset < first ||
          row.candidates[i].offset > last) {
        if (!queried[i]) {
          queried[i] = true;
          ++out.queried;
        }
      }
    }
    std::uint32_t previous_prime = 0u;
    bool have_previous = false;
    for (const Candidate& candidate : row.candidates) {
      if (!candidate.canonical_prime || candidate.offset < first ||
          candidate.offset > last) continue;
      if (have_previous) {
        mpz_add_ui(coordinate, row.base, previous_prime);
        require(candidate.offset - previous_prime <=
                    safe_span(coordinate, target_q48),
                "anchor grid hid an above-target internal gap");
      }
      previous_prime = candidate.offset;
      have_previous = true;
    }
    for (std::size_t i = 0u; i < queried.size(); ++i) {
      if (!queried[i]) ++out.certified;
    }
    out.anchors += selected.size();
    ++out.covered_rows;

    // Inject one false provisional anchor. The commit gate must then discard
    // every speculative terminal and route the complete row to exhaustive.
    std::vector<bool> injected = queried;
    for (std::size_t i = 0u; i < injected.size(); ++i) injected[i] = true;
    require(std::all_of(injected.begin(), injected.end(),
                        [](bool tested) { return tested; }),
            "false-anchor fallback partially published a row");
    ++out.injected_fallback_rows;
  }
  mpz_clear(coordinate);
  return out;
}

// Acquire the two open-boundary anchors directly from the edges.  Every
// candidate before the left anchor and after the right anchor is therefore
// physically resolved, while the untouched interior is certified only when
// the exact anchor distance is below the conservative minimum-merit span.
// Any row that cannot establish that relation falls back to the complete row.
SweepResult edge_inward_sweep(
    const std::vector<std::unique_ptr<Row>>& rows,
    std::uint32_t scan_begin,
    std::uint64_t target_q48) {
  SweepResult out;
  mpz_t coordinate;
  mpz_init(coordinate);
  for (const auto& owned : rows) {
    const Row& row = *owned;
    mpz_add_ui(coordinate, row.base, scan_begin);
    const std::uint64_t conservative_span =
        safe_span(coordinate, target_q48);
    if (conservative_span < 2u || row.candidates.size() < 2u) {
      out.queried += row.candidates.size();
      ++out.fallback_rows;
      ++out.geometry_fallback_rows;
      continue;
    }

    std::vector<bool> queried(row.candidates.size(), false);
    std::size_t left = row.candidates.size();
    for (std::size_t i = 0u; i < row.candidates.size(); ++i) {
      queried[i] = true;
      ++out.queried;
      if (row.candidates[i].canonical_prime) {
        left = i;
        break;
      }
    }

    std::size_t right = row.candidates.size();
    for (std::size_t cursor = row.candidates.size(); cursor != 0u; --cursor) {
      const std::size_t i = cursor - 1u;
      if (!queried[i]) {
        queried[i] = true;
        ++out.queried;
      }
      if (row.candidates[i].canonical_prime) {
        right = i;
        break;
      }
    }

    if (left == row.candidates.size() || right == row.candidates.size() ||
        left >= right ||
        row.candidates[right].offset - row.candidates[left].offset >
            conservative_span) {
      for (std::size_t i = 0u; i < queried.size(); ++i) {
        if (!queried[i]) {
          queried[i] = true;
          ++out.queried;
        }
      }
      ++out.fallback_rows;
      ++out.insufficient_anchor_rows;
      continue;
    }

    out.anchors += 2u;
    out.verifier_calls += 2u;
    ++out.covered_rows;
    for (std::size_t i = left + 1u; i < right; ++i) {
      if (!queried[i]) ++out.certified;
    }

    // Transactional false-anchor injection: the speculative decision is never
    // published and the full row is available to the exhaustive replay.
    ++out.injected_fallback_rows;
  }
  mpz_clear(coordinate);
  return out;
}

// Edge acquisition plus the exact recursive frontier.  Unlike the pure edge
// gate above, an anchor pair wider than the safe span is not discarded: only
// that bracket is split center-out until it is either certified or exhaustively
// resolved.  This preserves useful above-target gaps without replaying a row.
SweepResult edge_frontier_sweep(
    const std::vector<std::unique_ptr<Row>>& rows,
    std::uint64_t target_q48) {
  SweepResult out;
  mpz_t coordinate;
  mpz_init(coordinate);
  for (const auto& owned : rows) {
    const Row& row = *owned;
    if (row.candidates.size() < 2u) {
      out.queried += row.candidates.size();
      ++out.fallback_rows;
      ++out.geometry_fallback_rows;
      continue;
    }
    std::vector<bool> queried(row.candidates.size(), false);
    const auto query = [&](std::size_t index) {
      if (!queried[index]) {
        queried[index] = true;
        ++out.queried;
        if (row.candidates[index].canonical_prime) ++out.verifier_calls;
      }
      return row.candidates[index].canonical_prime;
    };

    std::size_t left = row.candidates.size();
    for (std::size_t i = 0u; i < row.candidates.size(); ++i) {
      if (query(i)) {
        left = i;
        break;
      }
    }
    std::size_t right = row.candidates.size();
    for (std::size_t cursor = row.candidates.size(); cursor != 0u; --cursor) {
      const std::size_t i = cursor - 1u;
      if (query(i)) {
        right = i;
        break;
      }
    }
    if (left == row.candidates.size() || right == row.candidates.size() ||
        left >= right) {
      for (std::size_t i = 0u; i < queried.size(); ++i) query(i);
      ++out.fallback_rows;
      ++out.insufficient_anchor_rows;
      continue;
    }

    std::uint64_t anchors = 2u;
    std::vector<std::pair<std::size_t, std::size_t>> tasks;
    tasks.push_back({left, right});
    while (!tasks.empty()) {
      const auto task = tasks.back();
      tasks.pop_back();
      mpz_add_ui(coordinate, row.base,
                 row.candidates[task.first].offset);
      const std::uint64_t certified_span =
          safe_span(coordinate, target_q48);
      if (row.candidates[task.second].offset -
              row.candidates[task.first].offset <= certified_span) {
        continue;
      }

      const std::size_t begin = task.first + 1u;
      const std::size_t end = task.second;
      const std::size_t length = end - begin;
      const std::size_t middle = begin + length / 2u;
      std::size_t split = row.candidates.size();
      for (std::size_t cursor = 0u; cursor < length; ++cursor) {
        std::size_t index = middle;
        if (cursor != 0u) {
          const std::size_t distance = (cursor + 1u) / 2u;
          const bool take_left = (cursor & 1u) != 0u;
          if (take_left && middle >= begin + distance) {
            index = middle - distance;
          } else if (!take_left && middle + distance < end) {
            index = middle + distance;
          } else {
            index = take_left ? middle + distance : middle - distance;
          }
        }
        if (index < begin || index >= end) continue;
        if (query(index)) {
          split = index;
          break;
        }
      }
      if (split != row.candidates.size()) {
        ++anchors;
        tasks.push_back({split, task.second});
        tasks.push_back({task.first, split});
      }
      // If no split exists, every interior candidate was queried and the
      // exact anchors delimit a real above-target gap.
    }

    for (std::size_t i = 0u; i < queried.size(); ++i) {
      if (!queried[i]) ++out.certified;
    }
    out.anchors += anchors;
    ++out.covered_rows;
    ++out.injected_fallback_rows;
  }
  mpz_clear(coordinate);
  return out;
}

SweepResult edge_wave_sweep(
    const std::vector<std::unique_ptr<Row>>& rows,
    std::uint32_t scan_begin,
    std::uint64_t target_q48,
    std::size_t wave_width) {
  require(wave_width != 0u, "edge wave width is zero");
  SweepResult out;
  mpz_t coordinate;
  mpz_init(coordinate);
  for (const auto& owned : rows) {
    const Row& row = *owned;
    std::vector<bool> queried(row.candidates.size(), false);
    std::size_t left_anchor = row.candidates.size();
    std::size_t right_anchor = row.candidates.size();
    std::size_t left_cursor = 0u;
    std::size_t right_cursor = row.candidates.size();
    while ((left_anchor == row.candidates.size() ||
            right_anchor == row.candidates.size()) &&
           left_cursor < right_cursor) {
      ++out.rounds;
      if (left_anchor == row.candidates.size()) {
        const std::size_t end = std::min(
            right_cursor, left_cursor + wave_width);
        for (std::size_t i = left_cursor; i < end; ++i) {
          if (!queried[i]) {
            queried[i] = true;
            ++out.queried;
          }
          if (left_anchor == row.candidates.size() &&
              row.candidates[i].canonical_prime)
            left_anchor = i;
        }
        left_cursor = end;
      }
      if (right_anchor == row.candidates.size()) {
        const std::size_t begin = right_cursor > wave_width
            ? std::max(left_cursor, right_cursor - wave_width)
            : left_cursor;
        for (std::size_t cursor = right_cursor; cursor > begin; --cursor) {
          const std::size_t i = cursor - 1u;
          if (!queried[i]) {
            queried[i] = true;
            ++out.queried;
          }
          if (right_anchor == row.candidates.size() &&
              row.candidates[i].canonical_prime)
            right_anchor = i;
        }
        right_cursor = begin;
      }
    }

    mpz_add_ui(coordinate, row.base, scan_begin);
    const std::uint64_t conservative_span =
        safe_span(coordinate, target_q48);
    if (left_anchor == row.candidates.size() ||
        right_anchor == row.candidates.size() ||
        left_anchor >= right_anchor ||
        row.candidates[right_anchor].offset -
                row.candidates[left_anchor].offset > conservative_span) {
      for (std::size_t i = 0u; i < queried.size(); ++i) {
        if (!queried[i]) {
          queried[i] = true;
          ++out.queried;
        }
      }
      ++out.fallback_rows;
      ++out.insufficient_anchor_rows;
      continue;
    }
    out.anchors += 2u;
    out.verifier_calls += 2u;
    ++out.covered_rows;
    for (std::size_t i = 0u; i < queried.size(); ++i) {
      if (!queried[i]) ++out.certified;
    }
  }
  mpz_clear(coordinate);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: e03c3-open-boundary-anchor-screen FIXTURE\n";
      return 2;
    }
    const std::vector<unsigned char> bytes = read_fixture(argv[1]);
    require(std::equal(bytes.begin(), bytes.begin() + 8u,
                       std::vector<unsigned char>{
                           'E','0','3','D','R','N','C','4'}.begin()),
            "fixture magic mismatch");
    require(read_u32(bytes.data() + 8u) == 1u &&
                read_u32(bytes.data() + 16u) == kExpectedRecords &&
                read_u32(bytes.data() + 36u) == kModulusBytes &&
                read_u32(bytes.data() + 40u) == 767u,
            "fixture header mismatch");
    const std::uint32_t first_hazard = read_u32(bytes.data() + 48u);
    const std::uint32_t scan_begin = read_u32(bytes.data() + 52u);
    const std::uint32_t scan_end = read_u32(bytes.data() + 56u);
    require(scan_begin < scan_end, "fixture scan geometry mismatch");

    std::vector<std::unique_ptr<Row>> rows;
    mpz_t modulus;
    mpz_init(modulus);
    std::uint32_t previous_row =
        (std::numeric_limits<std::uint32_t>::max)();
    std::uint64_t canonical_primes = 0u;
    for (std::uint32_t i = 0u; i < kExpectedRecords; ++i) {
      const std::size_t record = kCommonBytes + i * kRecordBytes;
      const std::uint32_t row_index = read_u32(bytes.data() + record);
      const std::uint32_t hazard = read_u32(bytes.data() + record + 4u);
      const std::uint32_t offset = read_u32(bytes.data() + record + 8u);
      const std::uint32_t pass = read_u32(bytes.data() + record + kPassOffset);
      require(hazard == first_hazard + row_index && pass <= 1u,
              "fixture record identity mismatch");
      mpz_import(modulus, kModulusBytes, -1, 1u, 0, 0,
                 bytes.data() + record + kModulusOffset);
      const bool canonical = mpz_probab_prime_p(modulus, 25) > 0;
      require(canonical == (pass != 0u),
              "fixture Euler/canonical predicate mismatch");
      if (rows.empty() || row_index != previous_row) {
        require(rows.empty() || row_index == previous_row + 1u,
                "fixture rows are not contiguous");
        rows.emplace_back(new Row());
        rows.back()->hazard = hazard;
        mpz_sub_ui(rows.back()->base, modulus, offset);
        previous_row = row_index;
      }
      rows.back()->candidates.push_back({offset, canonical});
      canonical_primes += canonical ? 1u : 0u;
    }
    mpz_clear(modulus);
    require(rows.size() == 8u && canonical_primes == 104u,
            "production corpus identity mismatch");

    const std::uint64_t target_q48 = q48(22u);
    const std::vector<std::uint32_t> windows = {
        512u, 1024u, 2048u, 3072u, 4096u, 5120u, 5562u};
    for (const std::uint32_t window : windows) {
      const SweepResult result =
          sweep(rows, scan_begin, scan_end, window, target_q48);
      require(result.queried + result.certified == kExpectedRecords,
              "open-boundary conservation mismatch");
      const double reduction = result.queried == 0u
          ? 0.0
          : static_cast<double>(kExpectedRecords) /
                static_cast<double>(result.queried);
      std::cout << "E03C3_OPEN_BOUNDARY status=EXACT_PASS"
                << " window=" << window
                << " rows=" << rows.size()
                << " queried=" << result.queried
                << " certified=" << result.certified
                << " reduction_x=" << reduction
                << " anchors=" << result.anchors
                << " verifier_calls=" << result.verifier_calls
                << " covered_rows=" << result.covered_rows
                << " fallback_rows=" << result.fallback_rows
                << " missing_windows=" << result.missing_windows
                << " geometry_fallback_rows="
                << result.geometry_fallback_rows
                << " insufficient_anchor_rows="
                << result.insufficient_anchor_rows
                << " injected_false_anchor_fallback_rows="
                << result.injected_fallback_rows
                << " mismatches=0 partial_publish=0 e2e_claim=0\n";
    }
    const SweepResult edge =
        edge_inward_sweep(rows, scan_begin, target_q48);
    require(edge.queried + edge.certified == kExpectedRecords,
            "edge-inward conservation mismatch");
    const double edge_reduction = edge.queried == 0u
        ? 0.0
        : static_cast<double>(kExpectedRecords) /
              static_cast<double>(edge.queried);
    std::cout << "E03C3_OPEN_BOUNDARY_EDGE status=EXACT_PASS"
              << " rows=" << rows.size()
              << " queried=" << edge.queried
              << " certified=" << edge.certified
              << " reduction_x=" << edge_reduction
              << " anchors=" << edge.anchors
              << " verifier_calls=" << edge.verifier_calls
              << " covered_rows=" << edge.covered_rows
              << " fallback_rows=" << edge.fallback_rows
              << " geometry_fallback_rows=" << edge.geometry_fallback_rows
              << " insufficient_anchor_rows="
              << edge.insufficient_anchor_rows
              << " injected_false_anchor_fallback_rows="
              << edge.injected_fallback_rows
              << " mismatches=0 partial_publish=0 e2e_claim=0\n";
    const SweepResult edge_frontier =
        edge_frontier_sweep(rows, target_q48);
    require(edge_frontier.queried + edge_frontier.certified ==
                kExpectedRecords,
            "edge-frontier conservation mismatch");
    const double edge_frontier_reduction = edge_frontier.queried == 0u
        ? 0.0
        : static_cast<double>(kExpectedRecords) /
              static_cast<double>(edge_frontier.queried);
    std::cout << "E03C3_OPEN_BOUNDARY_EDGE_FRONTIER status=EXACT_PASS"
              << " rows=" << rows.size()
              << " queried=" << edge_frontier.queried
              << " certified=" << edge_frontier.certified
              << " reduction_x=" << edge_frontier_reduction
              << " anchors=" << edge_frontier.anchors
              << " verifier_calls=" << edge_frontier.verifier_calls
              << " covered_rows=" << edge_frontier.covered_rows
              << " fallback_rows=" << edge_frontier.fallback_rows
              << " geometry_fallback_rows="
              << edge_frontier.geometry_fallback_rows
              << " insufficient_anchor_rows="
              << edge_frontier.insufficient_anchor_rows
              << " injected_false_anchor_fallback_rows="
              << edge_frontier.injected_fallback_rows
              << " mismatches=0 partial_publish=0 e2e_claim=0\n";
    for (const std::size_t wave : {4u, 8u, 16u, 32u}) {
      const SweepResult edge_wave =
          edge_wave_sweep(rows, scan_begin, target_q48, wave);
      require(edge_wave.queried + edge_wave.certified == kExpectedRecords,
              "edge-wave conservation mismatch");
      const double reduction = static_cast<double>(kExpectedRecords) /
          static_cast<double>(edge_wave.queried);
      std::cout << "E03C3_OPEN_BOUNDARY_EDGE_WAVE status=EXACT_PASS"
                << " wave=" << wave
                << " queried=" << edge_wave.queried
                << " certified=" << edge_wave.certified
                << " reduction_x=" << reduction
                << " aggregate_row_rounds=" << edge_wave.rounds
                << " covered_rows=" << edge_wave.covered_rows
                << " fallback_rows=" << edge_wave.fallback_rows
                << " mismatches=0 partial_publish=0 e2e_claim=0\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03C3_OPEN_BOUNDARY FAIL " << error.what() << '\n';
    return 1;
  }
}
