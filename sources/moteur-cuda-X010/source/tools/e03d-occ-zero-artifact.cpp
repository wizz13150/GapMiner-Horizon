// SPDX-License-Identifier: GPL-3.0-or-later
// Build an exact, row-invariant OCC-zero tail-prime elision artifact.
#define main e03d_factor_event_embedded_main
#include "e03d-production-factor-event-screen.cpp"
#undef main

#include <array>
#include <atomic>
#include <thread>

namespace {

constexpr std::uint32_t kOccTailFirst = 1000000u;
constexpr std::uint32_t kOccPrimeCount = 16000000u;
constexpr std::uint32_t kOccScanEnd = 11319u;
constexpr std::uint32_t kOccRankCount = 761u;
constexpr std::size_t kOccRankWords =
    (kOccRankCount + 63u) / 64u;

std::uint32_t occ_pow_mod(std::uint32_t base,
                          std::uint32_t exponent,
                          std::uint32_t modulus) {
  std::uint64_t result = 1u;
  std::uint64_t value = base % modulus;
  while (exponent != 0u) {
    if ((exponent & 1u) != 0u)
      result = result * value % modulus;
    value = value * value % modulus;
    exponent >>= 1u;
  }
  return static_cast<std::uint32_t>(result);
}

void write_u32(std::ofstream& output, std::uint32_t value) {
  const unsigned char bytes[4] = {
      static_cast<unsigned char>(value),
      static_cast<unsigned char>(value >> 8u),
      static_cast<unsigned char>(value >> 16u),
      static_cast<unsigned char>(value >> 24u)};
  output.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

void fnv_u32(std::uint64_t* hash, std::uint32_t value) {
  for (std::uint32_t shift = 0u; shift < 32u; shift += 8u) {
    *hash ^= static_cast<unsigned char>(value >> shift);
    *hash *= UINT64_C(1099511628211);
  }
}

std::uint64_t cache_prime_checksum(
    const std::vector<std::uint32_t>& primes) {
  std::uint64_t checksum = UINT64_C(1469598103934665603);
  for (const std::uint32_t prime : primes)
    fnv_u32(&checksum, prime);
  return checksum;
}

std::vector<std::uint32_t> authenticated_occ_runtime_ranks(
    const ChineseSet& crt, const std::vector<std::uint32_t>& primes) {
  if (crt.n_primes != kCrtPrimeCount || crt.size != kOccScanEnd ||
      crt.n_candidates != kOccRankCount)
    throw std::runtime_error("OCC-zero production CRT geometry mismatch");
  for (std::uint32_t i = 0u; i < kCrtPrimeCount; ++i) {
    if (primes[i] != static_cast<std::uint32_t>(first_primes[i]))
      throw std::runtime_error("OCC-zero prime prefix mismatch");
  }

  std::vector<std::uint32_t> base_residues(kCrtPrimeCount, 0u);
  for (std::uint32_t i = 0u; i < kCrtPrimeCount; ++i) {
    base_residues[i] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(crt.mpz_offset, primes[i]));
  }
  std::vector<std::uint32_t> ranks;
  ranks.reserve(kOccRankCount);
  for (std::uint32_t offset = kScanBegin; offset < kOccScanEnd; ++offset) {
    bool admissible = true;
    for (std::uint32_t i = 0u; i < kCrtPrimeCount; ++i) {
      const std::uint32_t p = primes[i];
      if ((base_residues[i] + offset % p) % p == 0u) {
        admissible = false;
        break;
      }
    }
    if (admissible)
      ranks.push_back(offset);
  }
  if (ranks.size() != kOccRankCount ||
      ranks.size() != static_cast<std::size_t>(crt.n_candidates))
    throw std::runtime_error("OCC-zero runtime sparse-rank identity mismatch");
  return ranks;
}

std::uint32_t parse_threads(const char* text) {
  if (text == NULL)
    return std::max<std::uint32_t>(1u, std::thread::hardware_concurrency());
  char* end = NULL;
  errno = 0;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value < 1u ||
      value > 128u)
    throw std::invalid_argument("invalid --threads");
  return static_cast<std::uint32_t>(value);
}

std::uint32_t parse_drop_index_min(const char* text) {
  if (text == NULL)
    return kOccTailFirst;
  char* end = NULL;
  errno = 0;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' ||
      value < kOccTailFirst || value >= kOccPrimeCount)
    throw std::invalid_argument("invalid --drop-index-min");
  return static_cast<std::uint32_t>(value);
}

}  // namespace

int main(int argc, char** argv) {
  const char* input_text = argument(argc, argv, "--input");
  const char* output_text = argument(argc, argv, "--output");
  const char* prime_cache_text =
      argument(argc, argv, "--prime-cache-output");
  const char* full_prime_cache_text =
      argument(argc, argv, "--full-prime-cache-output");
  if (input_text == NULL || output_text == NULL) {
    std::cerr << "usage: e03d-occ-zero-artifact --input CRT --output BIN "
                 "[--prime-cache-output PACKED_GAPPRM1] "
                 "[--full-prime-cache-output FULL_GAPPRM1] [--threads N]\n";
    return 2;
  }
  try {
    const auto started = std::chrono::steady_clock::now();
    ChineseSet crt(input_text);
    const std::vector<std::uint32_t> primes =
        generate_first_primes(kOccPrimeCount);
    const std::vector<std::uint32_t> ranks =
        authenticated_occ_runtime_ranks(crt, primes);
    const std::uint32_t drop_index_min = parse_drop_index_min(
        argument(argc, argv, "--drop-index-min"));

    using RankMask = std::array<std::uint64_t, kOccRankWords>;
    std::array<RankMask, kCrtPrimeCount> congruent_masks{};
    for (std::uint32_t i = 1u; i < kCrtPrimeCount; ++i) {
      const std::uint32_t ell = primes[i];
      const std::uint32_t base_mod = static_cast<std::uint32_t>(
          mpz_fdiv_ui(crt.mpz_offset, ell));
      for (std::uint32_t rank = 0u; rank < ranks.size(); ++rank) {
        if ((base_mod + ranks[rank] + ell - 1u) % ell == 0u) {
          congruent_masks[i][rank >> 6u] |=
              UINT64_C(1) << (rank & 63u);
        }
      }
    }

    const std::uint32_t tail_count = kOccPrimeCount - kOccTailFirst;
    std::vector<std::uint32_t> dropped_divisor(tail_count, 0u);
    const std::uint32_t thread_count = parse_threads(
        argument(argc, argv, "--threads"));
    std::atomic<std::uint64_t> pow_checks{0u};
    std::atomic<std::uint64_t> dropped{0u};
    std::vector<std::thread> workers;
    workers.reserve(thread_count);
    for (std::uint32_t worker = 0u; worker < thread_count; ++worker) {
      const std::uint32_t begin = static_cast<std::uint32_t>(
          static_cast<std::uint64_t>(tail_count) * worker / thread_count);
      const std::uint32_t end = static_cast<std::uint32_t>(
          static_cast<std::uint64_t>(tail_count) * (worker + 1u) /
          thread_count);
      workers.emplace_back([&, begin, end]() {
        std::uint64_t local_pow_checks = 0u;
        std::uint64_t local_dropped = 0u;
        for (std::uint32_t local = begin; local < end; ++local) {
          const std::uint32_t p = primes[kOccTailFirst + local];
          const std::uint32_t pm1 = p - 1u;
          RankMask possible{};
          possible.fill(UINT64_MAX);
          std::uint32_t certified_divisor = 1u;
          if ((kOccRankCount & 63u) != 0u) {
            possible.back() =
                (UINT64_C(1) << (kOccRankCount & 63u)) - 1u;
          }
          bool zero = false;
          for (std::uint32_t i = 1u; i < kCrtPrimeCount; ++i) {
            const std::uint32_t ell = primes[i];
            if (pm1 % ell != 0u)
              continue;
            ++local_pow_checks;
            if (occ_pow_mod(2u, pm1 / ell, p) == 1u)
              continue;
            const std::uint64_t next_divisor =
                static_cast<std::uint64_t>(certified_divisor) * ell;
            if (next_divisor > pm1 || pm1 % next_divisor != 0u)
              throw std::runtime_error("invalid certified order divisor");
            certified_divisor = static_cast<std::uint32_t>(next_divisor);
            bool any = false;
            for (std::size_t word = 0u; word < kOccRankWords; ++word) {
              possible[word] &= congruent_masks[i][word];
              any = any || possible[word] != 0u;
            }
            if (!any) {
              zero = true;
              break;
            }
          }
          if (zero) {
            dropped_divisor[local] = certified_divisor;
            ++local_dropped;
          }
        }
        pow_checks.fetch_add(local_pow_checks, std::memory_order_relaxed);
        dropped.fetch_add(local_dropped, std::memory_order_relaxed);
      });
    }
    for (std::thread& worker : workers)
      worker.join();

    const std::uint32_t certified_dropped_count =
        static_cast<std::uint32_t>(dropped.load());
    std::uint32_t dropped_count = 0u;
    for (std::uint32_t local = 0u; local < tail_count; ++local) {
      if (kOccTailFirst + local >= drop_index_min &&
          dropped_divisor[local] != 0u)
        ++dropped_count;
    }
    const std::uint32_t tail_kept_count = tail_count - dropped_count;
    const std::uint32_t marking_kept_count =
        kOccPrimeCount - kCrtPrimeCount - dropped_count;
    if (file_exists(output_text))
      throw std::runtime_error("artifact output already exists");
    const std::string temporary = std::string(output_text) + ".tmp";
    if (file_exists(temporary))
      throw std::runtime_error("artifact temporary output already exists");
    std::uint64_t payload_fnv = UINT64_C(14695981039346656037);
    {
      std::ofstream output(temporary.c_str(),
                           std::ios::out | std::ios::binary | std::ios::trunc);
      if (!output)
        throw std::runtime_error("cannot create OCC-zero artifact");
      const char magic[8] = {'E','0','3','D','O','Z','0','2'};
      output.write(magic, sizeof(magic));
      write_u32(output, 2u);
      write_u32(output, kOccPrimeCount);
      write_u32(output, kOccTailFirst);
      write_u32(output, kCrtPrimeCount);
      write_u32(output, kOccRankCount);
      write_u32(output, kOccScanEnd);
      write_u32(output, dropped_count);
      write_u32(output, marking_kept_count);
      write_u32(output, primes.back());
      for (std::uint32_t local = 0u; local < tail_count; ++local) {
        const std::uint32_t index = kOccTailFirst + local;
        if (index >= drop_index_min && dropped_divisor[local] != 0u) {
          write_u32(output, index);
          write_u32(output, dropped_divisor[local]);
          fnv_u32(&payload_fnv, index);
          fnv_u32(&payload_fnv, dropped_divisor[local]);
        }
      }
      output.flush();
      if (!output)
        throw std::runtime_error("cannot write OCC-zero artifact");
    }
    if (std::rename(temporary.c_str(), output_text) != 0) {
      std::remove(temporary.c_str());
      throw std::runtime_error("cannot publish OCC-zero artifact");
    }

    if (full_prime_cache_text != NULL) {
      if (file_exists(full_prime_cache_text))
        throw std::runtime_error("full prime-cache output already exists");
      const std::string full_cache_temporary =
          std::string(full_prime_cache_text) + ".tmp";
      if (file_exists(full_cache_temporary))
        throw std::runtime_error(
            "full prime-cache temporary output already exists");
      std::ofstream full_cache(
          full_cache_temporary.c_str(),
          std::ios::out | std::ios::binary | std::ios::trunc);
      if (!full_cache)
        throw std::runtime_error("cannot create full prime cache");
      const char cache_magic[8] = {'G','A','P','P','R','M','1','\0'};
      const std::uint32_t cache_version = 1u;
      const std::uint32_t full_prime_count =
          static_cast<std::uint32_t>(primes.size());
      const std::uint64_t full_cache_checksum =
          cache_prime_checksum(primes);
      full_cache.write(cache_magic, sizeof(cache_magic));
      full_cache.write(reinterpret_cast<const char*>(&cache_version),
                       sizeof(cache_version));
      full_cache.write(reinterpret_cast<const char*>(&full_prime_count),
                       sizeof(full_prime_count));
      full_cache.write(reinterpret_cast<const char*>(&full_cache_checksum),
                       sizeof(full_cache_checksum));
      full_cache.write(reinterpret_cast<const char*>(primes.data()),
                       static_cast<std::streamsize>(
                           primes.size() * sizeof(std::uint32_t)));
      full_cache.flush();
      if (!full_cache)
        throw std::runtime_error("cannot write full prime cache");
      full_cache.close();
      if (std::rename(full_cache_temporary.c_str(),
                      full_prime_cache_text) != 0) {
        std::remove(full_cache_temporary.c_str());
        throw std::runtime_error("cannot publish full prime cache");
      }
    }

    std::uint32_t packed_prime_count = 0u;
    if (prime_cache_text != NULL) {
      if (file_exists(prime_cache_text))
        throw std::runtime_error("prime-cache output already exists");
      const std::string cache_temporary =
          std::string(prime_cache_text) + ".tmp";
      if (file_exists(cache_temporary))
        throw std::runtime_error("prime-cache temporary output already exists");
      std::vector<std::uint32_t> packed_primes;
      packed_primes.reserve(kOccPrimeCount - dropped_count);
      for (std::uint32_t index = 0u; index < kOccPrimeCount; ++index) {
        if (index < kOccTailFirst ||
            index < drop_index_min ||
            dropped_divisor[index - kOccTailFirst] == 0u) {
          packed_primes.push_back(primes[index]);
        }
      }
      packed_prime_count = static_cast<std::uint32_t>(packed_primes.size());
      if (packed_prime_count != kOccPrimeCount - dropped_count)
        throw std::runtime_error("packed prime count mismatch");
      std::ofstream cache(cache_temporary.c_str(),
                          std::ios::out | std::ios::binary | std::ios::trunc);
      if (!cache)
        throw std::runtime_error("cannot create packed prime cache");
      const char cache_magic[8] = {'G','A','P','P','R','M','1','\0'};
      const std::uint32_t cache_version = 1u;
      const std::uint64_t cache_checksum =
          cache_prime_checksum(packed_primes);
      cache.write(cache_magic, sizeof(cache_magic));
      cache.write(reinterpret_cast<const char*>(&cache_version),
                  sizeof(cache_version));
      cache.write(reinterpret_cast<const char*>(&packed_prime_count),
                  sizeof(packed_prime_count));
      cache.write(reinterpret_cast<const char*>(&cache_checksum),
                  sizeof(cache_checksum));
      cache.write(reinterpret_cast<const char*>(packed_primes.data()),
                  static_cast<std::streamsize>(
                      packed_primes.size() * sizeof(std::uint32_t)));
      cache.flush();
      if (!cache)
        throw std::runtime_error("cannot write packed prime cache");
      cache.close();
      if (std::rename(cache_temporary.c_str(), prime_cache_text) != 0) {
        std::remove(cache_temporary.c_str());
        throw std::runtime_error("cannot publish packed prime cache");
      }
    }

    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    std::cout << std::fixed << std::setprecision(9)
              << "status=OCC_ZERO_ARTIFACT_PASS"
              << " prime_count=" << kOccPrimeCount
              << " tail_first=" << kOccTailFirst
              << " last_prime=" << primes.back()
              << " ranks=" << ranks.size()
              << " scan_end=" << kOccScanEnd
              << " drop_index_min=" << drop_index_min
              << " threads=" << thread_count
              << " pow_checks=" << pow_checks.load()
              << " certified_tail_dropped=" << certified_dropped_count
              << " tail_kept=" << tail_kept_count
              << " tail_dropped=" << dropped_count
              << " marking_kept=" << marking_kept_count
              << " packed_prime_count=" << packed_prime_count
              << " payload_fnv=" << payload_fnv
              << " drop_fraction="
              << static_cast<double>(dropped_count) / tail_count
              << " seconds=" << seconds << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "OCC-zero artifact failed: " << error.what() << '\n';
    return 1;
  }
}
