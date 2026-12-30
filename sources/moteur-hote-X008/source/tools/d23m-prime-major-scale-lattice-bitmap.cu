#include <cuda_runtime.h>
#include <gmp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// D23M is an isolated falsifier for the prime-major scale-lattice bitmap
// hypothesis.  It deliberately has no Horizon/plugin ABI and does not claim
// an E2E mining result.  The production pipeline remains untouched until this
// gate has demonstrated byte-identical exact bitmaps against independent
// controls.

namespace {

constexpr uint32_t kHashWords = 8;
constexpr uint32_t kMaximumBaseWords = 40;
constexpr uint32_t kPatternCount = 7;
constexpr uint32_t kShiftCount = 3;
constexpr uint32_t kLaneCount = kPatternCount * kShiftCount;
constexpr uint32_t kCommonPrimorialPrimeCount = 74;
constexpr uint64_t kFNVOffset = 1469598103934665603ULL;
constexpr uint64_t kFNVPrime = 1099511628211ULL;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t error__ = (call);                                    \
        if (error__ != cudaSuccess) {                                          \
            std::ostringstream message__;                                      \
            message__ << #call << " failed: " << cudaGetErrorString(error__)   \
                      << " (" << static_cast<int>(error__) << ")";            \
            throw std::runtime_error(message__.str());                         \
        }                                                                       \
    } while (false)

struct Pattern {
    std::string source;
    uint32_t n_primes = 0;
    uint64_t span = 0;
    uint64_t n_candidates = 0;
    mpz_t offset;

    Pattern() { mpz_init(offset); }
    Pattern(const Pattern&) = delete;
    Pattern& operator=(const Pattern&) = delete;
    Pattern(Pattern&& other) noexcept
        : source(std::move(other.source)),
          n_primes(other.n_primes),
          span(other.span),
          n_candidates(other.n_candidates) {
        mpz_init(offset);
        mpz_set(offset, other.offset);
        mpz_set_ui(other.offset, 0);
    }
    Pattern& operator=(Pattern&& other) noexcept {
        if (this != &other) {
            source = std::move(other.source);
            n_primes = other.n_primes;
            span = other.span;
            n_candidates = other.n_candidates;
            mpz_set(offset, other.offset);
            mpz_set_ui(other.offset, 0);
        }
        return *this;
    }
    ~Pattern() { mpz_clear(offset); }
};

struct Lane {
    uint32_t pattern = 0;
    uint32_t shift = 0;
    uint64_t span = 0;
    uint32_t bitmap_words = 0;
};

struct WorkCase {
    uint32_t work_index = 0;
    uint64_t origin = 0;
};

struct HostCase {
    WorkCase identity;
    std::array<uint32_t, kHashWords> hash_words{};
    std::vector<uint32_t> base_words;
    std::vector<uint32_t> prefix_bitmap;
};

struct PassResult {
    double setup_seconds = 0.0;
    double mark_seconds = 0.0;
    double combined_seconds = 0.0;
    std::vector<uint32_t> bitmap;
    std::vector<uint32_t> base_residues;
    uint64_t cross_lane_error = 0;
};

struct DeviceRunSummary {
    std::string name;
    int device = -1;
    double lattice_setup_median = 0.0;
    double control_setup_median = 0.0;
    double lattice_mark_median = 0.0;
    double control_mark_median = 0.0;
    double lattice_combined_median = 0.0;
    double control_combined_median = 0.0;
    uint64_t bitmap_mismatches = 0;
    uint64_t residue_mismatches = 0;
    uint64_t survivor_mismatches = 0;
    uint64_t digest_mismatches = 0;
    uint64_t host_oracle_bitmap_mismatches = 0;
    uint64_t cross_lane_writes = 0;
    uint64_t replay_mismatches = 0;
};

static void require_true(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

static std::string resolve_pattern_path(const std::string& root,
                                        const std::string& name) {
    const std::vector<std::string> candidates = {
        root + "/" + name,
        root + "\\" + name,
        name,
        "../" + name,
        "..\\" + name,
    };
    for (const std::string& candidate : candidates) {
        std::ifstream input(candidate);
        if (input.good()) {
            return candidate;
        }
    }
    std::ostringstream message;
    message << "CRT pattern is not readable: " << root << "/" << name;
    throw std::runtime_error(message.str());
}

static Pattern read_pattern(const std::string& path) {
    std::ifstream input(path);
    require_true(input.good(), "cannot open CRT pattern: " + path);

    Pattern pattern;
    pattern.source = path;
    std::string line;
    while (std::getline(input, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key = trim(line.substr(0, colon));
        const std::string value = trim(line.substr(colon + 1));
        if (key == "n_primes") {
            pattern.n_primes = static_cast<uint32_t>(std::stoul(value));
        } else if (key == "size") {
            pattern.span = std::stoull(value);
        } else if (key == "n_candidates") {
            pattern.n_candidates = std::stoull(value);
        } else if (key == "offset") {
            require_true(mpz_set_str(pattern.offset, value.c_str(), 10) == 0,
                         "invalid CRT offset in " + path);
        }
    }
    require_true(pattern.n_primes != 0, "CRT pattern has no n_primes: " + path);
    require_true(pattern.span != 0, "CRT pattern has no size: " + path);
    require_true(pattern.n_candidates != 0,
                 "CRT pattern has no n_candidates: " + path);
    require_true(mpz_sgn(pattern.offset) >= 0,
                 "CRT pattern offset is negative: " + path);
    return pattern;
}

static std::vector<uint32_t> first_primes(uint32_t count) {
    require_true(count >= 2, "prime count must be at least two");
    // Rosser/Schoenfeld gives a safe starting bound for the requested range;
    // the doubling loop keeps this helper exact for smaller or larger bounded
    // falsifier runs without relying on a pre-generated prime table.
    uint64_t upper = count < 6
                         ? 15ULL
                         : static_cast<uint64_t>(
                               count * (std::log(static_cast<double>(count)) +
                                        std::log(std::log(static_cast<double>(count)))) +
                               128.0);
    for (;;) {
        require_true(upper <= 100000000ULL,
                     "prime generator exceeded safety bound");
        std::vector<bool> sieve(static_cast<size_t>(upper + 1), true);
        sieve[0] = sieve[1] = false;
        for (uint64_t p = 2; p * p <= upper; ++p) {
            if (sieve[static_cast<size_t>(p)]) {
                for (uint64_t multiple = p * p; multiple <= upper;
                     multiple += p) {
                    sieve[static_cast<size_t>(multiple)] = false;
                }
            }
        }
        std::vector<uint32_t> primes;
        primes.reserve(count);
        for (uint64_t value = 2; value <= upper && primes.size() < count;
             ++value) {
            if (sieve[static_cast<size_t>(value)]) {
                primes.push_back(static_cast<uint32_t>(value));
            }
        }
        if (primes.size() == count) {
            return primes;
        }
        upper *= 2ULL;
    }
}

static uint32_t pow_mod(uint32_t base, uint32_t exponent, uint32_t modulus) {
    uint64_t result = 1 % modulus;
    uint64_t value = base % modulus;
    while (exponent != 0) {
        if ((exponent & 1U) != 0) {
            result = (result * value) % modulus;
        }
        value = (value * value) % modulus;
        exponent >>= 1U;
    }
    return static_cast<uint32_t>(result);
}

static std::array<uint32_t, kHashWords> make_work_hash(uint32_t work_index) {
    auto splitmix64 = [](uint64_t value) {
        value += 0x9E3779B97F4A7C15ULL;
        value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
        return value ^ (value >> 31U);
    };
    std::array<uint32_t, kHashWords> words{};
    uint64_t seed = 0xD23D23D23D23D23DULL ^
                    (static_cast<uint64_t>(work_index) * 0xA0761D6478BD642FULL);
    for (uint32_t i = 0; i < kHashWords; ++i) {
        const uint64_t value = splitmix64(seed + i * 0xE7037ED1A0B428DBULL);
        words[i] = static_cast<uint32_t>(value ^ (value >> 32U));
    }
    words[kHashWords - 1] |= 0x80000000U;
    return words;
}

static void export_words(const mpz_t value, uint32_t* output, uint32_t count) {
    std::fill(output, output + count, 0U);
    size_t exported = 0;
    mpz_export(output, &exported, -1, sizeof(uint32_t), 0, 0, value);
    require_true(exported <= count, "base exceeds the fixed CUDA word budget");
}

static uint64_t digest_words(const uint32_t* words, size_t count) {
    uint64_t digest = kFNVOffset;
    for (size_t i = 0; i < count; ++i) {
        uint32_t word = words[i];
        for (uint32_t byte = 0; byte < sizeof(uint32_t); ++byte) {
            digest ^= static_cast<uint8_t>(word & 0xFFU);
            digest *= kFNVPrime;
            word >>= 8U;
        }
    }
    return digest;
}

static uint32_t popcount32(uint32_t value) {
    uint32_t count = 0;
    while (value != 0) {
        value &= value - 1U;
        ++count;
    }
    return count;
}

static std::vector<Lane> make_lanes(const std::vector<Pattern>& patterns,
                                    const std::array<uint32_t, kShiftCount>& shifts) {
    std::vector<Lane> lanes;
    lanes.reserve(kLaneCount);
    for (uint32_t pattern = 0; pattern < patterns.size(); ++pattern) {
        for (uint32_t shift : shifts) {
            Lane lane;
            lane.pattern = pattern;
            lane.shift = shift;
            lane.span = patterns[pattern].span;
            lane.bitmap_words = static_cast<uint32_t>((lane.span + 31U) / 32U);
            lanes.push_back(lane);
        }
    }
    require_true(lanes.size() == kLaneCount, "unexpected lane count");
    return lanes;
}

static void make_base_without_origin(const mpz_t hash,
                                     uint32_t shift,
                                     const mpz_t primorial,
                                     const mpz_t offset,
                                     mpz_t base) {
    // Match the authenticated D23L lane identity exactly: the work hash is
    // scaled and the pattern offset is added directly.  The primorial is a
    // traversal step for the hazard-origin rows, not an extra quotient here.
    (void)primorial;
    mpz_mul_2exp(base, hash, shift);
    mpz_add(base, base, offset);
}

static std::vector<uint32_t> make_prefix_bitmap(
    const std::vector<Lane>& lanes,
    const std::vector<Pattern>& patterns,
    const std::vector<uint32_t>& primes,
    uint32_t prefix_prime_count,
    const mpz_t primorial,
    const mpz_t hash,
    uint64_t origin,
    uint32_t lane_stride_words,
    std::vector<std::array<uint32_t, kMaximumBaseWords>>& bases_out) {
    const size_t bitmap_size = static_cast<size_t>(lanes.size()) * lane_stride_words;
    std::vector<uint32_t> bitmap(bitmap_size, 0U);
    bases_out.clear();
    bases_out.resize(lanes.size());

    for (size_t lane_index = 0; lane_index < lanes.size(); ++lane_index) {
        const Lane& lane = lanes[lane_index];
        const Pattern& pattern = patterns[lane.pattern];
        mpz_t base;
        mpz_t row_base;
        mpz_init(base);
        mpz_init(row_base);
        make_base_without_origin(hash, lane.shift, primorial, pattern.offset, base);
        mpz_mul_ui(row_base, primorial, origin);
        mpz_add(row_base, row_base, base);
        export_words(base, bases_out[lane_index].data(), kMaximumBaseWords);

        std::vector<uint32_t> residues(prefix_prime_count, 0U);
        for (uint32_t prime_index = 0; prime_index < prefix_prime_count; ++prime_index) {
            residues[prime_index] =
                static_cast<uint32_t>(mpz_fdiv_ui(row_base, primes[prime_index]));
        }

        uint32_t* lane_bitmap = bitmap.data() + lane_index * lane_stride_words;
        for (uint32_t prime_index = 0; prime_index < prefix_prime_count; ++prime_index) {
            const uint32_t prime = primes[prime_index];
            const uint32_t residue = residues[prime_index];
            const uint64_t first = residue == 0 ? 0 : prime - residue;
            for (uint64_t position = first; position < lane.span; position += prime) {
                lane_bitmap[position >> 5U] |= 1U << (position & 31U);
            }
        }
        mpz_clear(row_base);
        mpz_clear(base);
    }
    return bitmap;
}

static HostCase make_host_case(const WorkCase& identity,
                               const std::vector<Lane>& lanes,
                               const std::vector<Pattern>& patterns,
                               const std::vector<uint32_t>& primes,
                               uint32_t prefix_prime_count,
                               const mpz_t primorial,
                               uint32_t lane_stride_words) {
    HostCase result;
    result.identity = identity;
    result.hash_words = make_work_hash(identity.work_index);
    mpz_t hash;
    mpz_init(hash);
    mpz_import(hash, kHashWords, -1, sizeof(uint32_t), 0, 0, result.hash_words.data());
    std::vector<std::array<uint32_t, kMaximumBaseWords>> base_arrays;
    result.prefix_bitmap = make_prefix_bitmap(lanes, patterns, primes,
                                               prefix_prime_count, primorial,
                                               hash, identity.origin,
                                               lane_stride_words, base_arrays);
    result.base_words.resize(static_cast<size_t>(lanes.size()) * kMaximumBaseWords);
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        std::copy(base_arrays[lane].begin(), base_arrays[lane].end(),
                  result.base_words.begin() + lane * kMaximumBaseWords);
    }
    mpz_clear(hash);
    return result;
}

static std::vector<uint32_t> make_powers(const std::vector<Lane>& lanes,
                                         const std::vector<uint32_t>& primes) {
    std::vector<uint32_t> result(static_cast<size_t>(lanes.size()) * primes.size());
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        for (size_t prime_index = 0; prime_index < primes.size(); ++prime_index) {
            result[lane * primes.size() + prime_index] =
                pow_mod(2U, lanes[lane].shift, primes[prime_index]);
        }
    }
    return result;
}

static std::vector<uint32_t> make_offsets(const std::vector<Lane>& lanes,
                                          const std::vector<Pattern>& patterns,
                                          const std::vector<uint32_t>& primes) {
    std::vector<uint32_t> result(static_cast<size_t>(lanes.size()) * primes.size());
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        for (size_t prime_index = 0; prime_index < primes.size(); ++prime_index) {
            result[lane * primes.size() + prime_index] = static_cast<uint32_t>(
                mpz_fdiv_ui(patterns[lanes[lane].pattern].offset,
                            primes[prime_index]));
        }
    }
    return result;
}

static std::vector<uint32_t> make_step_residues(const mpz_t primorial,
                                                const std::vector<uint32_t>& primes) {
    std::vector<uint32_t> result(primes.size());
    for (size_t prime_index = 0; prime_index < primes.size(); ++prime_index) {
        result[prime_index] =
            static_cast<uint32_t>(mpz_fdiv_ui(primorial, primes[prime_index]));
    }
    return result;
}

// Independent full host oracle for the tail marking contract.  The GPU
// control and lattice paths intentionally share the same marking kernel, so
// comparing only those paths would prove residue equivalence but could miss a
// common marking bug.  This oracle reduces the 256-bit work once per prime
// with GMP, applies each lane transform with ordinary host arithmetic, and
// marks its own bitmap.
static std::vector<uint32_t> make_full_host_reference_bitmap(
    const HostCase& host_case,
    const std::vector<Lane>& lanes,
    const std::vector<uint32_t>& primes,
    uint32_t prefix_prime_count,
    const std::vector<uint32_t>& powers,
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& step_residues,
    uint32_t lane_stride_words) {
    std::vector<uint32_t> bitmap = host_case.prefix_bitmap;
    mpz_t hash;
    mpz_init(hash);
    mpz_import(hash, kHashWords, -1, sizeof(uint32_t), 0, 0,
               host_case.hash_words.data());

    const size_t prime_count = primes.size();
    for (size_t prime_index = prefix_prime_count;
         prime_index < prime_count; ++prime_index) {
        const uint32_t prime = primes[prime_index];
        const uint32_t hash_residue =
            static_cast<uint32_t>(mpz_fdiv_ui(hash, prime));
        const uint32_t origin_residue = static_cast<uint32_t>(
            (host_case.identity.origin % prime) *
            static_cast<uint64_t>(step_residues[prime_index]) % prime);
        for (size_t lane_index = 0; lane_index < lanes.size(); ++lane_index) {
            const size_t slot = lane_index * prime_count + prime_index;
            uint32_t residue = static_cast<uint32_t>(
                (static_cast<uint64_t>(hash_residue) * powers[slot] +
                 offsets[slot]) % prime);
            residue += origin_residue;
            if (residue >= prime) {
                residue -= prime;
            }
            uint64_t position = residue == 0U ? 0U : prime - residue;
            uint32_t* lane_bitmap =
                bitmap.data() + lane_index * lane_stride_words;
            for (; position < lanes[lane_index].span; position += prime) {
                lane_bitmap[position >> 5U] |= 1U << (position & 31U);
            }
        }
    }
    mpz_clear(hash);
    return bitmap;
}

__device__ __forceinline__ uint32_t reciprocal_reduce(uint32_t prime,
                                                       uint64_t reciprocal,
                                                       uint32_t high,
                                                       uint32_t low) {
    const uint64_t numerator = (static_cast<uint64_t>(high) << 32U) | low;
    const uint64_t quotient = __umul64hi(numerator, reciprocal);
    uint64_t remainder = numerator - quotient * prime;
    if (remainder >= prime) {
        remainder -= prime;
    }
    if (remainder >= prime) {
        remainder -= prime;
    }
    return static_cast<uint32_t>(remainder);
}

__global__ void independent_base_residues(
    const uint32_t* primes,
    const uint64_t* reciprocals,
    uint32_t prime_count,
    const uint32_t* bases,
    const uint32_t* word_counts,
    uint32_t lane_count,
    uint32_t* output) {
    const uint32_t lane = blockIdx.y;
    const uint32_t prime_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lane_count || prime_index >= prime_count) {
        return;
    }
    const uint32_t prime = primes[prime_index];
    const uint64_t reciprocal = reciprocals[prime_index];
    uint32_t residue = 0;
    const uint32_t* words = bases + lane * kMaximumBaseWords;
    const uint32_t count = word_counts[lane];
    for (uint32_t word = count; word > 0; --word) {
        residue = reciprocal_reduce(prime, reciprocal, residue, words[word - 1]);
    }
    output[lane * prime_count + prime_index] = residue;
}

__global__ void lattice_base_residues(
    const uint32_t* primes,
    uint32_t prime_count,
    const uint32_t* hash_words,
    const uint32_t* powers,
    const uint32_t* offsets,
    uint32_t lane_count,
    uint32_t* output) {
    const uint32_t prime_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (prime_index >= prime_count) {
        return;
    }
    const uint32_t prime = primes[prime_index];
    uint32_t hash_residue = 0;
    for (uint32_t word = kHashWords; word > 0; --word) {
        hash_residue =
            (static_cast<uint64_t>(hash_residue) * (0x100000000ULL % prime) +
             hash_words[word - 1]) % prime;
    }
    for (uint32_t lane = 0; lane < lane_count; ++lane) {
        const uint32_t slot = lane * prime_count + prime_index;
        const uint32_t scaled =
            static_cast<uint32_t>((static_cast<uint64_t>(hash_residue) *
                                   powers[slot]) % prime);
        uint32_t residue = scaled + offsets[slot];
        if (residue >= prime) {
            residue -= prime;
        }
        output[slot] = residue;
    }
}

__global__ void mark_tail_composites(
    const uint32_t* primes,
    const uint32_t* base_residues,
    const uint32_t* step_residues,
    uint32_t prime_count,
    uint32_t first_tail_prime,
    const uint64_t* spans,
    uint32_t lane_count,
    uint32_t lane_stride_words,
    uint64_t origin,
    uint32_t* bitmap,
    uint32_t* cross_lane_error) {
    const uint32_t lane = blockIdx.y;
    const uint32_t prime_index =
        first_tail_prime + blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lane_count || prime_index >= prime_count) {
        return;
    }
    const uint32_t prime = primes[prime_index];
    const uint32_t base = base_residues[lane * prime_count + prime_index];
    const uint32_t step = step_residues[prime_index];
    const uint32_t origin_mod = static_cast<uint32_t>(origin % prime);
    uint32_t residue = static_cast<uint32_t>(
        (static_cast<uint64_t>(base) +
         static_cast<uint64_t>(origin_mod) * step) % prime);
    const uint64_t first = residue == 0 ? 0 : prime - residue;
    const uint64_t span = spans[lane];
    for (uint64_t position = first; position < span; position += prime) {
        const uint64_t word = static_cast<uint64_t>(lane) * lane_stride_words +
                              (position >> 5U);
        const uint64_t lane_end =
            static_cast<uint64_t>(lane + 1U) * lane_stride_words;
        if (word >= lane_end || (position >> 5U) >= (span + 31U) / 32U) {
            atomicAdd(cross_lane_error, 1U);
            continue;
        }
        // Multiple prime lanes can mark the same bitmap word concurrently;
        // atomicOr is required for deterministic byte-identical output.
        atomicOr(&bitmap[word], 1U << (position & 31U));
    }
}

static double median4(std::array<double, 4> values) {
    std::sort(values.begin(), values.end());
    return (values[1] + values[2]) * 0.5;
}

static PassResult run_pass(bool lattice,
                           const HostCase& host_case,
                           const std::vector<Lane>& lanes,
                           const std::vector<uint32_t>& primes,
                           const std::vector<uint32_t>& powers,
                           const std::vector<uint32_t>& offsets,
                           const std::vector<uint32_t>& step_residues,
                           const std::vector<uint64_t>& spans,
                           uint32_t lane_stride_words,
                           uint32_t prefix_prime_count,
                           uint32_t* d_hash_words,
                           uint32_t* d_bases,
                           uint32_t* d_primes,
                           uint32_t* d_powers,
                           uint32_t* d_offsets,
                           uint32_t* d_step_residues,
                           uint32_t* d_base_residues,
                           uint32_t* d_bitmap,
                           uint64_t* d_spans,
                           uint32_t* d_word_counts,
                           uint64_t* d_reciprocals,
                           uint32_t* d_cross_lane_error) {
    // The host vectors own and document the device payloads used by this
    // pass.  Their device mirrors are consumed below; keep the host owners in
    // the signature so their lifetime is explicit without tripping /WX.
    (void)powers;
    (void)offsets;
    (void)step_residues;
    (void)spans;
    const uint32_t prime_count = static_cast<uint32_t>(primes.size());
    const uint32_t threads = 256;
    const dim3 setup_grid((prime_count + threads - 1U) / threads,
                          lattice ? 1U : static_cast<uint32_t>(lanes.size()), 1U);
    const dim3 mark_grid(
        (prime_count - prefix_prime_count + threads - 1U) / threads,
        static_cast<uint32_t>(lanes.size()), 1U);

    CUDA_CHECK(cudaMemcpy(d_hash_words, host_case.hash_words.data(),
                          sizeof(uint32_t) * kHashWords, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bases, host_case.base_words.data(),
                          sizeof(uint32_t) * host_case.base_words.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_cross_lane_error, 0, sizeof(uint32_t)));

    cudaEvent_t combined_start = nullptr;
    cudaEvent_t setup_start = nullptr;
    cudaEvent_t setup_stop = nullptr;
    cudaEvent_t mark_start = nullptr;
    cudaEvent_t mark_stop = nullptr;
    cudaEvent_t combined_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&combined_start));
    CUDA_CHECK(cudaEventCreate(&setup_start));
    CUDA_CHECK(cudaEventCreate(&setup_stop));
    CUDA_CHECK(cudaEventCreate(&mark_start));
    CUDA_CHECK(cudaEventCreate(&mark_stop));
    CUDA_CHECK(cudaEventCreate(&combined_stop));

    CUDA_CHECK(cudaEventRecord(combined_start));
    CUDA_CHECK(cudaEventRecord(setup_start));
    if (lattice) {
        lattice_base_residues<<<setup_grid, threads>>>(
            d_primes, prime_count, d_hash_words, d_powers, d_offsets,
            static_cast<uint32_t>(lanes.size()), d_base_residues);
    } else {
        independent_base_residues<<<setup_grid, threads>>>(
            d_primes, d_reciprocals, prime_count, d_bases, d_word_counts,
            static_cast<uint32_t>(lanes.size()), d_base_residues);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(setup_stop));

    CUDA_CHECK(cudaEventRecord(mark_start));
    CUDA_CHECK(cudaMemcpyAsync(d_bitmap, host_case.prefix_bitmap.data(),
                               sizeof(uint32_t) * host_case.prefix_bitmap.size(),
                               cudaMemcpyHostToDevice));
    mark_tail_composites<<<mark_grid, threads>>>(
        d_primes, d_base_residues, d_step_residues, prime_count,
        prefix_prime_count, d_spans, static_cast<uint32_t>(lanes.size()),
        lane_stride_words, host_case.identity.origin, d_bitmap,
        d_cross_lane_error);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(mark_stop));
    CUDA_CHECK(cudaEventRecord(combined_stop));
    CUDA_CHECK(cudaEventSynchronize(combined_stop));

    float setup_ms = 0.0F;
    float mark_ms = 0.0F;
    float combined_ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&setup_ms, setup_start, setup_stop));
    CUDA_CHECK(cudaEventElapsedTime(&mark_ms, mark_start, mark_stop));
    CUDA_CHECK(cudaEventElapsedTime(&combined_ms, combined_start, combined_stop));

    PassResult result;
    result.setup_seconds = setup_ms / 1000.0;
    result.mark_seconds = mark_ms / 1000.0;
    result.combined_seconds = combined_ms / 1000.0;
    result.bitmap.resize(static_cast<size_t>(lanes.size()) * lane_stride_words);
    CUDA_CHECK(cudaMemcpy(result.bitmap.data(), d_bitmap,
                          sizeof(uint32_t) * result.bitmap.size(),
                          cudaMemcpyDeviceToHost));
    result.base_residues.resize(static_cast<size_t>(lanes.size()) * prime_count);
    CUDA_CHECK(cudaMemcpy(result.base_residues.data(), d_base_residues,
                          sizeof(uint32_t) * result.base_residues.size(),
                          cudaMemcpyDeviceToHost));
    uint32_t cross_lane_error = 0;
    CUDA_CHECK(cudaMemcpy(&cross_lane_error, d_cross_lane_error,
                          sizeof(cross_lane_error), cudaMemcpyDeviceToHost));
    result.cross_lane_error = cross_lane_error;

    CUDA_CHECK(cudaEventDestroy(combined_stop));
    CUDA_CHECK(cudaEventDestroy(mark_stop));
    CUDA_CHECK(cudaEventDestroy(mark_start));
    CUDA_CHECK(cudaEventDestroy(setup_stop));
    CUDA_CHECK(cudaEventDestroy(setup_start));
    CUDA_CHECK(cudaEventDestroy(combined_start));
    return result;
}

static std::vector<uint64_t> survivor_counts(const std::vector<uint32_t>& bitmap,
                                             const std::vector<Lane>& lanes,
                                             uint32_t lane_stride_words) {
    std::vector<uint64_t> result;
    result.reserve(lanes.size());
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        uint64_t marked = 0;
        const uint32_t* words = bitmap.data() + lane * lane_stride_words;
        for (uint32_t word_index = 0; word_index < lanes[lane].bitmap_words;
             ++word_index) {
            uint32_t value = words[word_index];
            if (word_index + 1U == lanes[lane].bitmap_words &&
                (lanes[lane].span & 31U) != 0) {
                value &= (1U << (lanes[lane].span & 31U)) - 1U;
            }
            marked += popcount32(value);
        }
        result.push_back(lanes[lane].span - marked);
    }
    return result;
}

static std::vector<uint64_t> lane_digests(const std::vector<uint32_t>& bitmap,
                                          const std::vector<Lane>& lanes,
                                          uint32_t lane_stride_words) {
    std::vector<uint64_t> result;
    result.reserve(lanes.size());
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        result.push_back(digest_words(bitmap.data() + lane * lane_stride_words,
                                      lanes[lane].bitmap_words));
    }
    return result;
}

static uint64_t count_guard_words(const std::vector<uint32_t>& bitmap,
                                  const std::vector<Lane>& lanes,
                                  uint32_t lane_stride_words) {
    uint64_t errors = 0;
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        const uint32_t* words = bitmap.data() + lane * lane_stride_words;
        for (uint32_t word = lanes[lane].bitmap_words; word < lane_stride_words;
             ++word) {
            if (words[word] != 0) {
                ++errors;
            }
        }
    }
    return errors;
}

static std::string format_double(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(9) << value;
    return out.str();
}

static DeviceRunSummary run_device(
    int device,
    const std::vector<Lane>& lanes,
    const std::vector<Pattern>& patterns,
    const std::vector<uint32_t>& primes,
    uint32_t prefix_prime_count,
    const std::vector<uint32_t>& powers,
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& step_residues,
    const mpz_t primorial,
    const std::array<WorkCase, 4>& cases) {
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    uint32_t lane_stride_words = 0;
    for (const Lane& lane : lanes) {
        lane_stride_words = std::max(lane_stride_words, lane.bitmap_words);
    }
    std::vector<uint64_t> spans;
    spans.reserve(lanes.size());
    std::vector<uint32_t> word_counts(lanes.size(), kMaximumBaseWords);
    for (const Lane& lane : lanes) {
        spans.push_back(lane.span);
    }

    const size_t prime_bytes = sizeof(uint32_t) * primes.size();
    const size_t lane_prime_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * primes.size();
    const size_t base_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * kMaximumBaseWords;
    const size_t bitmap_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * lane_stride_words;

    uint32_t* d_hash_words = nullptr;
    uint32_t* d_bases = nullptr;
    uint32_t* d_primes = nullptr;
    uint32_t* d_powers = nullptr;
    uint32_t* d_offsets = nullptr;
    uint32_t* d_step_residues = nullptr;
    uint32_t* d_base_residues = nullptr;
    uint32_t* d_bitmap = nullptr;
    uint64_t* d_spans = nullptr;
    uint32_t* d_word_counts = nullptr;
    uint64_t* d_reciprocals = nullptr;
    uint32_t* d_cross_lane_error = nullptr;
    auto free_buffers = [&]() {
        if (d_cross_lane_error) cudaFree(d_cross_lane_error);
        if (d_reciprocals) cudaFree(d_reciprocals);
        if (d_word_counts) cudaFree(d_word_counts);
        if (d_spans) cudaFree(d_spans);
        if (d_bitmap) cudaFree(d_bitmap);
        if (d_base_residues) cudaFree(d_base_residues);
        if (d_step_residues) cudaFree(d_step_residues);
        if (d_offsets) cudaFree(d_offsets);
        if (d_powers) cudaFree(d_powers);
        if (d_primes) cudaFree(d_primes);
        if (d_bases) cudaFree(d_bases);
        if (d_hash_words) cudaFree(d_hash_words);
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_hash_words, sizeof(uint32_t) * kHashWords));
        CUDA_CHECK(cudaMalloc(&d_bases, base_bytes));
        CUDA_CHECK(cudaMalloc(&d_primes, prime_bytes));
        CUDA_CHECK(cudaMalloc(&d_powers, lane_prime_bytes));
        CUDA_CHECK(cudaMalloc(&d_offsets, lane_prime_bytes));
        CUDA_CHECK(cudaMalloc(&d_step_residues, prime_bytes));
        CUDA_CHECK(cudaMalloc(&d_base_residues, lane_prime_bytes));
        CUDA_CHECK(cudaMalloc(&d_bitmap, bitmap_bytes));
        CUDA_CHECK(cudaMalloc(&d_spans, sizeof(uint64_t) * spans.size()));
        CUDA_CHECK(cudaMalloc(&d_word_counts,
                              sizeof(uint32_t) * word_counts.size()));
        CUDA_CHECK(cudaMalloc(&d_reciprocals,
                              sizeof(uint64_t) * primes.size()));
        CUDA_CHECK(cudaMalloc(&d_cross_lane_error, sizeof(uint32_t)));

        std::vector<uint64_t> reciprocals(primes.size());
        for (size_t i = 0; i < primes.size(); ++i) {
            reciprocals[i] = std::numeric_limits<uint64_t>::max() / primes[i];
        }
        CUDA_CHECK(cudaMemcpy(d_primes, primes.data(), prime_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_powers, powers.data(), lane_prime_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offsets, offsets.data(), lane_prime_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_step_residues, step_residues.data(), prime_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_spans, spans.data(),
                              sizeof(uint64_t) * spans.size(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_word_counts, word_counts.data(),
                              sizeof(uint32_t) * word_counts.size(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reciprocals, reciprocals.data(),
                              sizeof(uint64_t) * reciprocals.size(),
                              cudaMemcpyHostToDevice));

        DeviceRunSummary summary;
        summary.name = properties.name;
        summary.device = device;
        std::array<double, 4> lattice_setup{};
        std::array<double, 4> control_setup{};
        std::array<double, 4> lattice_mark{};
        std::array<double, 4> control_mark{};
        std::array<double, 4> lattice_combined{};
        std::array<double, 4> control_combined{};
        std::vector<std::vector<uint32_t>> saved_lattice(4);
        std::vector<std::vector<uint64_t>> saved_counts(4);
        std::vector<std::vector<uint64_t>> saved_digests(4);

        for (size_t case_index = 0; case_index < cases.size(); ++case_index) {
            const HostCase host_case = make_host_case(
                cases[case_index], lanes, patterns, primes, prefix_prime_count,
                primorial, lane_stride_words);
            const std::vector<uint32_t> host_reference =
                make_full_host_reference_bitmap(
                    host_case, lanes, primes, prefix_prime_count, powers,
                    offsets, step_residues, lane_stride_words);
            const PassResult control = run_pass(
                false, host_case, lanes, primes, powers, offsets,
                step_residues, spans, lane_stride_words, prefix_prime_count,
                d_hash_words, d_bases, d_primes, d_powers, d_offsets,
                d_step_residues, d_base_residues, d_bitmap, d_spans,
                d_word_counts, d_reciprocals, d_cross_lane_error);
            const PassResult lattice = run_pass(
                true, host_case, lanes, primes, powers, offsets,
                step_residues, spans, lane_stride_words, prefix_prime_count,
                d_hash_words, d_bases, d_primes, d_powers, d_offsets,
                d_step_residues, d_base_residues, d_bitmap, d_spans,
                d_word_counts, d_reciprocals, d_cross_lane_error);
            control_setup[case_index] = control.setup_seconds;
            lattice_setup[case_index] = lattice.setup_seconds;
            control_mark[case_index] = control.mark_seconds;
            lattice_mark[case_index] = lattice.mark_seconds;
            control_combined[case_index] = control.combined_seconds;
            lattice_combined[case_index] = lattice.combined_seconds;
            saved_lattice[case_index] = lattice.bitmap;

            const std::vector<uint64_t> control_counts =
                survivor_counts(control.bitmap, lanes, lane_stride_words);
            const std::vector<uint64_t> lattice_counts =
                survivor_counts(lattice.bitmap, lanes, lane_stride_words);
            const std::vector<uint64_t> control_digests =
                lane_digests(control.bitmap, lanes, lane_stride_words);
            const std::vector<uint64_t> lattice_digests =
                lane_digests(lattice.bitmap, lanes, lane_stride_words);
            saved_counts[case_index] = lattice_counts;
            saved_digests[case_index] = lattice_digests;
            if (control.bitmap != lattice.bitmap) {
                ++summary.bitmap_mismatches;
            }
            if (lattice.bitmap != host_reference) {
                ++summary.host_oracle_bitmap_mismatches;
            }
            if (control.base_residues != lattice.base_residues) {
                ++summary.residue_mismatches;
            }
            if (control_counts != lattice_counts) {
                ++summary.survivor_mismatches;
            }
            if (control_digests != lattice_digests) {
                ++summary.digest_mismatches;
            }
            summary.cross_lane_writes += control.cross_lane_error +
                                         lattice.cross_lane_error;
            summary.cross_lane_writes += count_guard_words(
                control.bitmap, lanes, lane_stride_words);
            summary.cross_lane_writes += count_guard_words(
                lattice.bitmap, lanes, lane_stride_words);
        }

        // Replay the same four lattice inputs in the same order.  This is a
        // separate pass rather than a second hash, so it detects stale bitmap
        // state, write races, and non-deterministic reduction behavior.
        for (size_t case_index = 0; case_index < cases.size(); ++case_index) {
            const HostCase host_case = make_host_case(
                cases[case_index], lanes, patterns, primes, prefix_prime_count,
                primorial, lane_stride_words);
            const PassResult replay = run_pass(
                true, host_case, lanes, primes, powers, offsets,
                step_residues, spans, lane_stride_words, prefix_prime_count,
                d_hash_words, d_bases, d_primes, d_powers, d_offsets,
                d_step_residues, d_base_residues, d_bitmap, d_spans,
                d_word_counts, d_reciprocals, d_cross_lane_error);
            if (replay.bitmap != saved_lattice[case_index] ||
                survivor_counts(replay.bitmap, lanes, lane_stride_words) !=
                    saved_counts[case_index] ||
                lane_digests(replay.bitmap, lanes, lane_stride_words) !=
                    saved_digests[case_index]) {
                ++summary.replay_mismatches;
            }
            summary.cross_lane_writes += replay.cross_lane_error;
            summary.cross_lane_writes += count_guard_words(
                replay.bitmap, lanes, lane_stride_words);
        }

        summary.lattice_setup_median = median4(lattice_setup);
        summary.control_setup_median = median4(control_setup);
        summary.lattice_mark_median = median4(lattice_mark);
        summary.control_mark_median = median4(control_mark);
        summary.lattice_combined_median = median4(lattice_combined);
        summary.control_combined_median = median4(control_combined);

        std::cout << "D23M_DEVICE name=" << summary.name
                  << " index=" << summary.device
                  << " lanes=" << lanes.size()
                  << " primes=" << primes.size()
                  << " lattice_setup_median_s="
                  << format_double(summary.lattice_setup_median)
                  << " control_setup_median_s="
                  << format_double(summary.control_setup_median)
                  << " lattice_mark_median_s="
                  << format_double(summary.lattice_mark_median)
                  << " control_mark_median_s="
                  << format_double(summary.control_mark_median)
                  << " lattice_combined_median_s="
                  << format_double(summary.lattice_combined_median)
                  << " control_combined_median_s="
                  << format_double(summary.control_combined_median) << '\n';

        for (size_t case_index = 0; case_index < cases.size(); ++case_index) {
            for (size_t lane = 0; lane < lanes.size(); ++lane) {
                std::cout << "D23M_LANE device=" << summary.device
                          << " work=" << cases[case_index].work_index
                          << " origin=" << cases[case_index].origin
                          << " lane=" << lane
                          << " pattern=" << lanes[lane].pattern
                          << " shift=" << lanes[lane].shift
                          << " span=" << lanes[lane].span
                          << " survivors=" << saved_counts[case_index][lane]
                          << " digest=" << saved_digests[case_index][lane]
                          << '\n';
            }
        }
        std::cout << "D23M_GATE device=" << summary.device
                  << " bitmap_mismatches=" << summary.bitmap_mismatches
                  << " residue_mismatches=" << summary.residue_mismatches
                  << " survivor_mismatches=" << summary.survivor_mismatches
                  << " digest_mismatches=" << summary.digest_mismatches
                  << " host_oracle_bitmap_mismatches="
                  << summary.host_oracle_bitmap_mismatches
                  << " cross_lane_writes=" << summary.cross_lane_writes
                  << " replay_mismatches=" << summary.replay_mismatches
                  << '\n';
        free_buffers();
        return summary;
    } catch (...) {
        free_buffers();
        throw;
    }
}

static void print_usage() {
    std::cout << "Usage: d23m-prime-major-scale-lattice-bitmap.exe "
                 "[--crt-root PATH] [--primes COUNT]\n"
                 "Default COUNT is 1000000. This is a bounded exact component "
                 "falsifier, not an E2E miner.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string crt_root = "crt";
        uint32_t prime_count = 1000000U;
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--help" || argument == "-h") {
                print_usage();
                return 0;
            }
            if (argument == "--crt-root" && index + 1 < argc) {
                crt_root = argv[++index];
                continue;
            }
            if (argument == "--primes" && index + 1 < argc) {
                prime_count = static_cast<uint32_t>(std::stoul(argv[++index]));
                continue;
            }
            throw std::runtime_error("unknown or incomplete argument: " + argument);
        }
        require_true(prime_count > kCommonPrimorialPrimeCount,
                     "--primes must exceed the authenticated 74-prime prefix");
        require_true(prime_count <= 5000000U,
                     "--primes exceeds the bounded falsifier safety limit");

        const std::array<const char*, kPatternCount> pattern_names = {
            "crt-22m-512s-761-verified.txt",
            "crt-22m-512s-anchor-first-813-20260824.txt",
            "crt-22m-512s.txt",
            "crt-25m-512s-wizz.txt",
            "crt-30m-512s-anchor-first-1230-20260824.txt",
            "crt-30m-512s.txt",
            "crt-40m-512s-experimental.txt",
        };
        std::vector<Pattern> patterns;
        patterns.reserve(kPatternCount);
        for (const char* name : pattern_names) {
            patterns.push_back(read_pattern(resolve_pattern_path(crt_root, name)));
        }
        for (const Pattern& pattern : patterns) {
            require_true(pattern.n_primes == kCommonPrimorialPrimeCount,
                         "D23M requires all authenticated patterns to use "
                         "the common 74-prime primorial");
            require_true(mpz_even_p(pattern.offset) != 0,
                         "D23M rejects an odd CRT offset");
        }

        mpz_t primorial;
        mpz_init_set_ui(primorial, 1U);
        const std::vector<uint32_t> primes = first_primes(prime_count);
        for (uint32_t index = 0; index < kCommonPrimorialPrimeCount; ++index) {
            mpz_mul_ui(primorial, primorial, primes[index]);
        }
        for (const Pattern& pattern : patterns) {
            require_true(mpz_cmp(pattern.offset, primorial) < 0,
                         "CRT offset is outside its authenticated primorial");
        }

        const std::array<uint32_t, kShiftCount> shifts = {512U, 768U, 1024U};
        const std::vector<Lane> lanes = make_lanes(patterns, shifts);
        uint32_t lane_stride_words = 0;
        for (const Lane& lane : lanes) {
            lane_stride_words = std::max(lane_stride_words, lane.bitmap_words);
        }
        const std::vector<uint32_t> powers = make_powers(lanes, primes);
        const std::vector<uint32_t> offsets = make_offsets(lanes, patterns, primes);
        const std::vector<uint32_t> step_residues = make_step_residues(primorial, primes);
        for (uint32_t index = 0; index < kCommonPrimorialPrimeCount; ++index) {
            require_true(step_residues[index] == 0,
                         "authenticated primorial does not vanish on its prefix");
        }

        const std::array<WorkCase, 4> cases = {
            WorkCase{0U, 0ULL},
            WorkCase{0U, 17ULL},
            WorkCase{1U, 0ULL},
            WorkCase{1U, 17ULL},
        };

        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));
        require_true(device_count > 0, "D23M requires a CUDA device");

        std::cout << "D23M_BEGIN status=DEFAULT_OFF_STANDALONE"
                  << " patterns=" << patterns.size()
                  << " shifts=512,768,1024"
                  << " lanes=" << lanes.size()
                  << " work_identities=2"
                  << " hazard_origins=0,17"
                  << " prefix_primes=" << kCommonPrimorialPrimeCount
                  << " tail_primes=" << (prime_count - kCommonPrimorialPrimeCount)
                  << " bitmap_stride_words=" << lane_stride_words
                  << " e2e_claim=0\n";

        std::vector<DeviceRunSummary> summaries;
        summaries.reserve(device_count);
        for (int device = 0; device < device_count; ++device) {
            summaries.push_back(run_device(
                device, lanes, patterns, primes, kCommonPrimorialPrimeCount,
                powers, offsets, step_residues, primorial, cases));
        }
        bool exact_pass = true;
        for (const DeviceRunSummary& summary : summaries) {
            exact_pass = exact_pass && summary.bitmap_mismatches == 0 &&
                         summary.residue_mismatches == 0 &&
                         summary.survivor_mismatches == 0 &&
                         summary.digest_mismatches == 0 &&
                         summary.host_oracle_bitmap_mismatches == 0 &&
                         summary.cross_lane_writes == 0 &&
                         summary.replay_mismatches == 0;
        }
        std::cout << "D23M_END status="
                  << (exact_pass ? "PASS_EXACT_COMPONENT" : "FAIL_EXACT_COMPONENT")
                  << " promotion=0 e2e_claim=0\n";
        mpz_clear(primorial);
        return exact_pass ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "D23M_ERROR " << error.what() << '\n';
        return 3;
    }
}
