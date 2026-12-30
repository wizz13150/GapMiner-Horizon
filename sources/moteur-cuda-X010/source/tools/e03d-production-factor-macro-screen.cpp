// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host falsifier for sharing the production combined-sieve state across
// a macro batch of independent S512 hazards.  This tool performs no PRP work.
#define main e03d_production_factor_event_screen_embedded_main
#include "e03d-production-factor-event-screen.cpp"
#undef main

#include <array>
#include <numeric>
#include <sstream>

namespace {

constexpr std::uint32_t kDefaultMacroRows = 4096u;
constexpr std::uint32_t kDefaultSegmentRows = 512u;

struct ProjectionStats {
  std::uint64_t factor_events = 0u;
  std::uint64_t duplicate_events = 0u;
  std::uint64_t prime_visits = 0u;
};

struct ArmResult {
  std::vector<std::uint32_t> witnesses;
  ProjectionStats stats;
  double seconds = 0.0;
};

std::uint32_t modulo_search_euclid_host(std::uint32_t p,
                                        std::uint32_t a,
                                        std::uint32_t l,
                                        std::uint32_t r) {
  std::uint32_t stack_p[64];
  std::uint32_t stack_a[64];
  std::uint32_t stack_l[64];
  std::uint32_t depth = 0u;
  std::uint64_t result = 0u;
  if (a == 0u || l == 0u || l > r || r >= p)
    throw std::runtime_error("invalid Euclid search domain");
  for (;;) {
    const std::uint32_t delta = r - l;
    if (a > (p >> 1u)) {
      l += delta;
      a = p - a;
      l = p - l;
    }
    const std::uint32_t l_div = (l - 1u) / a;
    const std::uint32_t l_mod = l - l_div * a;
    const std::uint32_t r_mod = l_mod + delta;
    if (r_mod >= a) {
      result = static_cast<std::uint64_t>(l_div) + 1u;
      break;
    }
    if (depth >= 64u)
      throw std::runtime_error("Euclid search stack overflow");
    stack_p[depth] = p;
    stack_a[depth] = a;
    stack_l[depth] = l;
    ++depth;
    const std::uint32_t new_a = a - (p % a);
    p = a;
    a = new_a;
    l = l_mod;
    r = r_mod;
  }
  while (depth != 0u) {
    --depth;
    result =
        (result * stack_p[depth] + stack_l[depth] - 1u) /
            stack_a[depth] +
        1u;
  }
  if (result > UINT32_MAX)
    throw std::runtime_error("Euclid search result overflow");
  return static_cast<std::uint32_t>(result);
}

std::uint32_t parse_u32(const char* text, const char* name,
                        std::uint32_t minimum, std::uint32_t maximum) {
  if (text == NULL || *text == '\0')
    throw std::invalid_argument(std::string("missing ") + name);
  errno = 0;
  char* end = NULL;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value < minimum ||
      value > maximum)
    throw std::invalid_argument(std::string("invalid ") + name);
  return static_cast<std::uint32_t>(value);
}

void store_witness(std::vector<std::uint32_t>* witnesses,
                   std::size_t cell, std::uint32_t prime,
                   ProjectionStats* stats) {
  ++stats->factor_events;
  std::uint32_t& witness = (*witnesses)[cell];
  if (witness == 0u) {
    witness = prime;
  } else {
    if (witness > prime)
      throw std::runtime_error("non-canonical factor witness order");
    ++stats->duplicate_events;
  }
}

void project_combined_range(
    std::uint32_t origin, std::uint32_t row_count,
    const std::vector<std::uint32_t>& primes,
    const std::vector<std::uint32_t>& base_residues,
    const std::vector<std::uint32_t>& step_residues,
    const std::vector<int>& rank_by_offset, std::size_t ranks_per_row,
    std::vector<std::uint32_t>* witnesses, ProjectionStats* stats) {
  const std::uint32_t limit = kScanEnd - 1u;
  const std::uint32_t first_combined = static_cast<std::uint32_t>(
      std::lower_bound(primes.begin() + kCrtPrimeCount, primes.end(),
                       kScanEnd + 1u) -
      primes.begin());

  for (std::uint32_t prime_index = kCrtPrimeCount;
       prime_index < first_combined; ++prime_index) {
    ++stats->prime_visits;
    const std::uint32_t prime = primes[prime_index];
    const std::uint32_t step = step_residues[prime_index];
    std::uint32_t residue = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(base_residues[prime_index]) +
         static_cast<std::uint64_t>(origin % prime) * step) %
        prime);
    for (std::uint32_t local = 0u; local < row_count; ++local) {
      std::uint32_t offset = residue == 0u ? 0u : prime - residue;
      while (offset < kScanEnd) {
        if (offset >= kScanBegin) {
          const int rank = rank_by_offset[offset];
          if (rank >= 0) {
            const std::size_t cell =
                static_cast<std::size_t>(origin + local) * ranks_per_row +
                static_cast<std::size_t>(rank);
            store_witness(witnesses, cell, prime, stats);
          }
        }
        if (prime > limit - offset)
          break;
        offset += prime;
      }
      residue = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(residue) + step) % prime);
    }
  }

  for (std::uint32_t prime_index = first_combined;
       prime_index < primes.size(); ++prime_index) {
    ++stats->prime_visits;
    const std::uint32_t prime = primes[prime_index];
    const std::uint32_t step = step_residues[prime_index];
    const std::uint32_t batch_base = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(base_residues[prime_index]) +
         static_cast<std::uint64_t>(origin % prime) * step) %
        prime);
    std::uint32_t modulo = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(batch_base) + limit) % prime);
    const std::uint32_t initial_modulo = modulo;
    std::uint32_t local = 0u;
    while (local < row_count) {
      if (modulo <= limit) {
        const std::uint32_t offset = limit - modulo;
        if (offset >= kScanBegin) {
          const int rank = rank_by_offset[offset];
          if (rank >= 0) {
            const std::size_t cell =
                static_cast<std::size_t>(origin + local) * ranks_per_row +
                static_cast<std::size_t>(rank);
            store_witness(witnesses, cell, prime, stats);
          }
        }
        ++local;
        if (local >= row_count)
          break;
        modulo += step;
        if (modulo >= prime)
          modulo -= prime;
        continue;
      }

      const std::uint32_t low = prime - modulo;
      const std::uint32_t high = low + limit;
      const std::uint32_t jump =
          modulo_search_euclid_host(prime, step, low, high);
      if (jump == 0u)
        throw std::runtime_error("combined Euclid made no progress");
      if (jump >= row_count - local)
        break;
      local += jump;
      modulo = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(step) * local + initial_modulo) %
          prime);
    }
  }
}

ArmResult run_macro_arm(
    bool segmented, std::uint32_t macro_rows, std::uint32_t segment_rows,
    const std::vector<std::uint32_t>& primes,
    const std::vector<std::uint32_t>& base_residues,
    const std::vector<std::uint32_t>& step_residues,
    const std::vector<int>& rank_by_offset, std::size_t ranks_per_row) {
  const auto begin = std::chrono::steady_clock::now();
  ArmResult result;
  result.witnesses.assign(
      static_cast<std::size_t>(macro_rows) * ranks_per_row, 0u);
  if (segmented) {
    for (std::uint32_t origin = 0u; origin < macro_rows;
         origin += segment_rows) {
      const std::uint32_t count =
          std::min(segment_rows, macro_rows - origin);
      project_combined_range(origin, count, primes, base_residues,
                             step_residues, rank_by_offset, ranks_per_row,
                             &result.witnesses, &result.stats);
    }
  } else {
    project_combined_range(0u, macro_rows, primes, base_residues,
                           step_residues, rank_by_offset, ranks_per_row,
                           &result.witnesses, &result.stats);
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  return result;
}

std::uint64_t fnv64_prefix(const std::vector<std::uint32_t>& values,
                           std::size_t count) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t i = 0; i < count; ++i) {
    std::uint32_t value = values[i];
    for (unsigned byte = 0u; byte < 4u; ++byte) {
      hash ^= static_cast<unsigned char>(value & 0xffu);
      hash *= UINT64_C(1099511628211);
      value >>= 8u;
    }
  }
  return hash;
}

void verify_sample_rows(
    const std::vector<std::uint32_t>& witnesses,
    const std::vector<std::uint32_t>& ranks,
    const std::vector<std::uint32_t>& primes,
    const std::vector<std::uint32_t>& base_residues,
    const std::vector<std::uint32_t>& step_residues,
    const std::vector<int>& rank_by_offset,
    std::uint32_t macro_rows, std::uint32_t segment_rows) {
  std::vector<std::uint32_t> samples;
  for (std::uint32_t row = 0u; row < std::min(8u, macro_rows); ++row)
    samples.push_back(row);
  for (std::uint32_t boundary = segment_rows; boundary < macro_rows;
       boundary += segment_rows) {
    samples.push_back(boundary - 1u);
    samples.push_back(boundary);
  }
  for (std::uint32_t row = macro_rows > 8u ? macro_rows - 8u : 0u;
       row < macro_rows; ++row)
    samples.push_back(row);
  std::sort(samples.begin(), samples.end());
  samples.erase(std::unique(samples.begin(), samples.end()), samples.end());

  for (const std::uint32_t row : samples) {
    std::vector<std::uint32_t> expected(ranks.size(), 0u);
    for (std::uint32_t prime_index = kCrtPrimeCount;
         prime_index < primes.size(); ++prime_index) {
      const std::uint32_t prime = primes[prime_index];
      const std::uint32_t residue = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(base_residues[prime_index]) +
           static_cast<std::uint64_t>(row % prime) *
               step_residues[prime_index]) %
          prime);
      std::uint32_t offset = residue == 0u ? 0u : prime - residue;
      while (offset < kScanEnd) {
        if (offset >= kScanBegin) {
          const int rank = rank_by_offset[offset];
          if (rank >= 0 && expected[static_cast<std::size_t>(rank)] == 0u)
            expected[static_cast<std::size_t>(rank)] = prime;
        }
        if (prime > (kScanEnd - 1u) - offset)
          break;
        offset += prime;
      }
    }
    for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
      const std::uint32_t witness = witnesses[
          static_cast<std::size_t>(row) * ranks.size() + rank];
      if (witness != expected[rank])
        throw std::runtime_error("independent sampled witness mismatch");
      if (witness != 0u) {
        const auto found = std::lower_bound(primes.begin(), primes.end(), witness);
        if (found == primes.end() || *found != witness)
          throw std::runtime_error("witness outside prime universe");
        const std::uint32_t prime_index =
            static_cast<std::uint32_t>(found - primes.begin());
        const std::uint32_t prime = primes[prime_index];
        const std::uint32_t residue_check = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(base_residues[prime_index]) +
             static_cast<std::uint64_t>(row % prime) *
                 step_residues[prime_index] +
             ranks[rank]) %
            prime);
        if (residue_check != 0u)
          throw std::runtime_error("stored witness does not divide coordinate");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* input_text = argument(argc, argv, "--input");
  if (input_text == NULL) {
    std::cerr << "usage: e03d-production-factor-macro-screen --input CRT "
                 "[--prime-count N] [--macro-rows N] [--segment-rows N]\n";
    return 2;
  }

  try {
    const char* macro_text = argument(argc, argv, "--macro-rows");
    const char* segment_text = argument(argc, argv, "--segment-rows");
    const char* prime_text = argument(argc, argv, "--prime-count");
    const std::uint32_t prime_count =
        prime_text == NULL
            ? kPrimeCount
            : parse_u32(prime_text, "--prime-count",
                        kCrtPrimeCount + 1u, 16000000u);
    const std::uint32_t macro_rows =
        macro_text == NULL
            ? kDefaultMacroRows
            : parse_u32(macro_text, "--macro-rows", 8u, 65535u);
    const std::uint32_t segment_rows =
        segment_text == NULL
            ? kDefaultSegmentRows
            : parse_u32(segment_text, "--segment-rows", 8u, macro_rows);
    if (macro_rows % segment_rows != 0u)
      throw std::invalid_argument("macro rows must be divisible by segment rows");

    const auto total_begin = std::chrono::steady_clock::now();
    ChineseSet crt(input_text);
    const std::vector<std::uint32_t> primes =
        generate_first_primes(prime_count);
    const std::vector<std::uint32_t> ranks =
        authenticated_sparse_ranks(crt, primes);
    std::vector<int> rank_by_offset(kScanEnd, -1);
    for (std::size_t rank = 0; rank < ranks.size(); ++rank)
      rank_by_offset[ranks[rank]] = static_cast<int>(rank);

    mpz_t primorial;
    mpz_t canonical_row;
    mpz_inits(primorial, canonical_row, NULL);
    set_decimal(primorial, kPrimorial, "primorial");
    set_decimal(canonical_row, kCanonicalRow, "canonical row");
    std::vector<std::uint32_t> base_residues(prime_count, 0u);
    std::vector<std::uint32_t> step_residues(prime_count, 0u);
    for (std::uint32_t i = 0u; i < prime_count; ++i) {
      base_residues[i] =
          static_cast<std::uint32_t>(mpz_fdiv_ui(canonical_row, primes[i]));
      step_residues[i] =
          static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, primes[i]));
    }
    mpz_clears(canonical_row, primorial, NULL);

    const auto setup_end = std::chrono::steady_clock::now();
    ArmResult macro_a = run_macro_arm(
        false, macro_rows, segment_rows, primes, base_residues,
        step_residues, rank_by_offset, ranks.size());
    ArmResult segmented_b = run_macro_arm(
        true, macro_rows, segment_rows, primes, base_residues,
        step_residues, rank_by_offset, ranks.size());
    ArmResult segmented_b2 = run_macro_arm(
        true, macro_rows, segment_rows, primes, base_residues,
        step_residues, rank_by_offset, ranks.size());
    ArmResult macro_a2 = run_macro_arm(
        false, macro_rows, segment_rows, primes, base_residues,
        step_residues, rank_by_offset, ranks.size());

    if (macro_a.witnesses != segmented_b.witnesses ||
        macro_a.witnesses != segmented_b2.witnesses ||
        macro_a.witnesses != macro_a2.witnesses)
      throw std::runtime_error("macro/segmented witness parity mismatch");
    if (macro_a.stats.factor_events != segmented_b.stats.factor_events ||
        macro_a.stats.duplicate_events != segmented_b.stats.duplicate_events)
      throw std::runtime_error("macro/segmented event conservation mismatch");

    verify_sample_rows(macro_a.witnesses, ranks, primes, base_residues,
                       step_residues, rank_by_offset, macro_rows,
                       segment_rows);

    std::uint64_t covered = 0u;
    for (const std::uint32_t witness : macro_a.witnesses)
      covered += witness != 0u ? 1u : 0u;
    const std::uint64_t cells = macro_a.witnesses.size();
    const std::uint64_t unresolved = cells - covered;
    const double macro_seconds = (macro_a.seconds + macro_a2.seconds) / 2.0;
    const double segmented_seconds =
        (segmented_b.seconds + segmented_b2.seconds) / 2.0;
    const double speedup = segmented_seconds / macro_seconds;
    const bool causal_pass = speedup >= 1.5;
    const double setup_seconds = std::chrono::duration<double>(
        setup_end - total_begin).count();
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_begin).count();

    std::ostringstream prefix_stream;
    const std::array<std::uint32_t, 4> prefixes = {
        std::min(segment_rows, macro_rows),
        std::min(segment_rows * 2u, macro_rows),
        std::min(segment_rows * 4u, macro_rows), macro_rows};
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
      if (i != 0u)
        prefix_stream << ',';
      const std::size_t prefix_cells =
          static_cast<std::size_t>(prefixes[i]) * ranks.size();
      prefix_stream << prefixes[i] << ':'
                    << fnv64_prefix(macro_a.witnesses, prefix_cells);
    }

    std::cout << std::fixed << std::setprecision(12)
              << "status="
              << (causal_pass ? "EXACT_PASS_CAUSAL_PASS"
                              : "EXACT_PASS_CAUSAL_NO_SIGNAL")
              << " first_hazard=" << kFirstHazard
              << " prime_count=" << prime_count
              << " last_prime=" << primes.back()
              << " macro_rows=" << macro_rows
              << " segment_rows=" << segment_rows
              << " segments=" << macro_rows / segment_rows
              << " ranks_per_row=" << ranks.size()
              << " cells=" << cells
              << " covered=" << covered
              << " unresolved=" << unresolved
              << " factor_events=" << macro_a.stats.factor_events
              << " duplicate_events=" << macro_a.stats.duplicate_events
              << " macro_prime_visits=" << macro_a.stats.prime_visits
              << " segmented_prime_visits=" << segmented_b.stats.prime_visits
              << " macro_seconds=" << macro_seconds
              << " segmented_seconds=" << segmented_seconds
              << " speedup=" << speedup
              << " setup_seconds=" << setup_seconds
              << " total_seconds=" << total_seconds
              << " prefix_fnv64=" << prefix_stream.str()
              << " exact_vectors_equal=1 sampled_scalar_equal=1"
              << " prp_calls=0 dropped=0 replaced=0\n";
    return causal_pass ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "E03d production factor macro screen failed: "
              << error.what() << '\n';
    return 1;
  }
}
