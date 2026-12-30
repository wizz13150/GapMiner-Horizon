// SPDX-License-Identifier: GPL-3.0-or-later
// Exact incremental gate at the production PACER prefix boundary.
#define E03D_PACER_SPARSE_TAIL_CALENDAR_NO_MAIN 1
#include "e03d-pacer-sparse-tail-calendar.cu"
#undef E03D_PACER_SPARSE_TAIL_CALENDAR_NO_MAIN

namespace {

std::uint64_t popcount_words(const std::vector<std::uint32_t>& words) {
  std::uint64_t count = 0u;
  for (std::uint32_t word : words) {
    while (word != 0u) {
      word &= word - 1u;
      ++count;
    }
  }
  return count;
}

std::vector<std::uint32_t> make_prefix_bitmap(
    const std::vector<std::uint32_t>& primes,
    const std::vector<std::uint32_t>& rank_by_relative_offset,
    mpz_srcptr row0, mpz_srcptr step, std::uint32_t prefix_end) {
  std::vector<std::uint32_t> bitmap(
      static_cast<std::size_t>(sparse_calendar::kRows) *
          sparse_calendar::kBitmapWords,
      0u);
  for (std::uint32_t index = kCrtPrimes; index < prefix_end; ++index) {
    const std::uint32_t prime = primes[index];
    const std::uint32_t row_step = static_cast<std::uint32_t>(
        mpz_fdiv_ui(step, prime));
    std::uint32_t residue = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, prime));
    for (std::uint32_t row = 0u; row < sparse_calendar::kRows; ++row) {
      const std::uint32_t offset = residue == 0u ? 0u : prime - residue;
      if (offset >= kScanBegin && offset < kScanEnd) {
        const std::uint32_t rank =
            rank_by_relative_offset[offset - kScanBegin];
        if (rank != UINT32_MAX) {
          bitmap[static_cast<std::size_t>(row) *
                     sparse_calendar::kBitmapWords +
                 (rank >> 5u)] |= 1u << (rank & 31u);
        }
      }
      residue += row_step;
      if (residue >= prime)
        residue -= prime;
    }
  }
  return bitmap;
}

}  // namespace

int main() {
  constexpr std::uint32_t kProductionPrefixEnd = 262144u;
  try {
    const std::vector<std::uint32_t> primes = first_primes(kPrimeCount);
    std::vector<std::uint32_t> offsets;
    const std::vector<std::uint32_t> rank_map =
        sparse_calendar::make_rank_map(primes, &offsets);
    mpz_t primorial;
    mpz_t row0;
    mpz_inits(primorial, row0, NULL);
    set10(primorial, kPrimorial);
    set10(row0, kCanonicalRow);
    mpz_submul_ui(row0, primorial, kCanonicalHazard);
    const std::uint32_t base_mod8 = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, 8u));
    const std::uint32_t step_mod8 = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial, 8u));
    const std::vector<sparse_calendar::CalendarPrime> records =
        sparse_calendar::make_calendar(
            primes, row0, primorial, primes[kProductionPrefixEnd]);
    const sparse_calendar::HostProjection sparse =
        sparse_calendar::project_sparse(
            records, rank_map, base_mod8, step_mod8);
    const sparse_calendar::HostProjection dense =
        sparse_calendar::project_dense_control(
            records, rank_map, base_mod8, step_mod8);
    if (sparse.bitmap != dense.bitmap ||
        std::memcmp(&sparse.counters.factor_events,
                    &dense.counters.factor_events,
                    5u * sizeof(std::uint64_t)) != 0) {
      throw std::runtime_error("incremental sparse/dense mismatch");
    }
    const sparse_calendar::GmpGate gmp = sparse_calendar::verify_gmp(
        sparse, offsets, row0, primorial, primes[kProductionPrefixEnd]);
    const std::vector<std::uint32_t> prefix = make_prefix_bitmap(
        primes, rank_map, row0, primorial, kProductionPrefixEnd);
    std::vector<std::uint32_t> incremental(sparse.bitmap.size(), 0u);
    std::vector<std::uint32_t> overlap(sparse.bitmap.size(), 0u);
    for (std::size_t index = 0u; index < sparse.bitmap.size(); ++index) {
      incremental[index] = sparse.bitmap[index] & ~prefix[index];
      overlap[index] = sparse.bitmap[index] & prefix[index];
    }
    mpz_clears(row0, primorial, NULL);
    if (gmp.invalid_witnesses != 0u || gmp.false_negatives != 0u)
      throw std::runtime_error("incremental GMP gate failed");
    std::cout
        << "E03D_PACER_TAIL_INCREMENTAL status=EXACT_PASS"
        << " prefix_end_index=" << kProductionPrefixEnd
        << " first_tail_prime=" << primes[kProductionPrefixEnd]
        << " records=" << records.size()
        << " factor_events=" << sparse.counters.factor_events
        << " tail_negative_cells=" << sparse.counters.negative_cells
        << " prefix_composite_cells=" << popcount_words(prefix)
        << " overlap_cells=" << popcount_words(overlap)
        << " incremental_negative_cells=" << popcount_words(incremental)
        << " incremental_fnv64=" << sparse_calendar::fnv_bitmap(incremental)
        << " false_negatives=" << gmp.false_negatives
        << " invalid_witnesses=" << gmp.invalid_witnesses
        << " sparse_seconds=" << sparse.seconds
        << " dense_seconds=" << dense.seconds
        << " gmp_seconds=" << gmp.seconds
        << " miner_e2e_claim=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_PACER_TAIL_INCREMENTAL FAIL " << error.what() << '\n';
    return 1;
  }
}
