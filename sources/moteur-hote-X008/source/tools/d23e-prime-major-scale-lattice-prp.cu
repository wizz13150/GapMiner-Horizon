// D18e / D23E standalone lane-local PRP/replay falsifier.
//
// This translation unit deliberately includes the production base-2 CGBN
// evaluator as source, but does not link the Horizon/plugin ABI or mutate a
// production file.  D23M is included only as the already-gated exact bitmap
// producer.  D23N's ordered survivor contract is materialized into a new
// device-resident lane queue before PRP; a host bitmap scan is only an
// independent queue oracle.  D23N has its own queue/control/oracle gate and
// remains untouched.
//
// e2e_claim is always zero.  This is a closed CUDA component falsifier:
// three finite multi-shift PRP/replay payloads versus independent mono-lane
// controls.  This is not a strong-simultaneous multiscale claim.
#define GAPMINER_CUDA_PIPELINE_NO_MAIN 1
#include "../src/gpu/cuda/CudaCrtPipeline.cu"
#undef GAPMINER_CUDA_PIPELINE_NO_MAIN

// The production translation unit owns a different CUDA_CHECK macro and a
// global kHashWords array.  Keep D23M's exact producer isolated in a named
// namespace so both implementations can coexist in this one standalone TU.
#ifdef CUDA_CHECK
#undef CUDA_CHECK
#endif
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
namespace d18e_d23m_input {
#define main d18e_d23m_disabled_main
#include "d23m-prime-major-scale-lattice-bitmap.cu"
#undef main
}  // namespace d18e_d23m_input

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace d18e {

constexpr uint32_t kPatternCount = d18e_d23m_input::kPatternCount;
constexpr uint32_t kShiftCount = d18e_d23m_input::kShiftCount;
constexpr uint32_t kLaneCount = d18e_d23m_input::kLaneCount;
constexpr uint32_t kCommonPrimorialPrimeCount =
    d18e_d23m_input::kCommonPrimorialPrimeCount;
constexpr uint32_t kMaximumBaseWords =
    d18e_d23m_input::kMaximumBaseWords;
constexpr uint32_t kThreadsPerInstance = 8u;
constexpr uint32_t kBlockThreads = 128u;
constexpr uint32_t kWindowBitsS512 = 5u;
constexpr uint32_t kWindowBitsWide = 6u;
constexpr uint32_t kGuardWords = 8u;
constexpr uint64_t kFNVOffset = 1469598103934665603ULL;
constexpr uint64_t kFNVPrime = 1099511628211ULL;

struct D18eTiming {
    double setup_seconds = 0.0;
    double prp_seconds = 0.0;
    double total_seconds = 0.0;
};

struct D18eGpuResult {
    D18eTiming timing;
    std::vector<uint8_t> results;
    std::vector<uint32_t> actual;
    std::vector<uint32_t> positive;
    uint32_t cross_lane = 0u;
    uint32_t cgbn_error = 0u;
};

struct D18eLanePayload {
    uint32_t global_lane = 0u;
    uint32_t pattern = 0u;
    uint32_t shift = 0u;
    uint64_t survivor_count = 0u;
    std::vector<uint32_t> positions;
    std::vector<CandidateDescriptor> descriptors;
};

struct D18eShiftPayload {
    uint32_t shift = 0u;
    std::vector<D18eLanePayload> lanes;
    std::vector<uint32_t> lane_ids;
    std::vector<CandidateDescriptor> descriptors;
    std::vector<uint32_t> base_words;
};

struct D18eSourceBuffers {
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
};

struct D18eQueuePayload {
    double queue_seconds = 0.0;
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> counts;
    std::vector<std::vector<uint32_t>> lane_records;
    uint32_t cross_lane = 0u;
};

static void d18e_require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}

static std::string d18e_format_double(double value) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(9) << value;
    return output.str();
}

static void d18e_cuda_check(cudaError_t error,
                            const char* expression) {
    if (error != cudaSuccess) {
        std::ostringstream message;
        message << expression << " failed: " << cudaGetErrorString(error)
                << " (" << static_cast<int>(error) << ')';
        throw std::runtime_error(message.str());
    }
}

#define D18E_CUDA_CHECK(call) \
    d18e_cuda_check((call), #call)

static uint64_t d18e_digest_bytes(uint64_t digest,
                                  const void* data,
                                  size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t index = 0; index < size; ++index) {
        digest ^= bytes[index];
        digest *= kFNVPrime;
    }
    return digest;
}

static uint64_t d18e_digest_lane(const D18eLanePayload& lane,
                                 const std::vector<uint8_t>& results) {
    d18e_require(lane.positions.size() == results.size(),
                 "lane digest input/result size mismatch");
    uint64_t digest = kFNVOffset;
    for (size_t index = 0; index < lane.positions.size(); ++index) {
        const uint32_t position = lane.positions[index];
        const uint32_t ordinal = static_cast<uint32_t>(index);
        digest = d18e_digest_bytes(digest, &lane.global_lane,
                                   sizeof(lane.global_lane));
        digest = d18e_digest_bytes(digest, &ordinal, sizeof(ordinal));
        digest = d18e_digest_bytes(digest, &position, sizeof(position));
        digest = d18e_digest_bytes(digest, &results[index],
                                   sizeof(results[index]));
    }
    return digest;
}

// Independent finite oracle for the exact production predicate.  It is
// intentionally written directly with GMP rather than calling any helper
// from CudaCrtPipeline, so a shared/mono agreement cannot hide a common
// evaluator error.  This is base-2 Euler/Jacobi PRP, not a primality claim.
static bool d18e_gmp_base_two_prp(mpz_srcptr candidate) {
    if (candidate == nullptr || mpz_cmp_ui(candidate, 2u) < 0)
        return false;
    if (mpz_cmp_ui(candidate, 2u) == 0)
        return true;
    if (mpz_even_p(candidate) != 0)
        return false;
    mpz_t exponent;
    mpz_t residue;
    mpz_t expected;
    mpz_inits(exponent, residue, expected, nullptr);
    mpz_sub_ui(exponent, candidate, 1u);
    mpz_fdiv_q_2exp(exponent, exponent, 1u);
    mpz_set_ui(residue, 2u);
    mpz_powm(residue, residue, exponent, candidate);
    const unsigned long modulo_eight = mpz_fdiv_ui(candidate, 8u);
    const bool probable =
        (modulo_eight == 1u || modulo_eight == 7u)
            ? mpz_cmp_ui(residue, 1u) == 0
            : (mpz_sub_ui(expected, candidate, 1u),
               mpz_cmp(residue, expected) == 0);
    mpz_clears(exponent, residue, expected, nullptr);
    return probable;
}

static std::vector<uint8_t> d18e_gmp_oracle_lane(
    const D18eShiftPayload& payload,
    uint32_t lane_index,
    const mpz_t primorial) {
    d18e_require(lane_index < payload.lanes.size(),
                 "GMP oracle lane index is outside payload");
    const D18eLanePayload& lane = payload.lanes[lane_index];
    const size_t base_offset =
        static_cast<size_t>(lane_index) * kMaximumBaseWords;
    mpz_t base;
    mpz_t delta;
    mpz_t candidate;
    mpz_inits(base, delta, candidate, nullptr);
    mpz_import(base, kMaximumBaseWords, -1, sizeof(uint32_t), 0, 0,
               payload.base_words.data() + base_offset);
    std::vector<uint8_t> expected;
    expected.reserve(lane.descriptors.size());
    for (const CandidateDescriptor& descriptor : lane.descriptors) {
        mpz_mul_ui(delta, primorial, descriptor.reserved);
        mpz_add_ui(candidate, base, descriptor.offset);
        mpz_add(candidate, candidate, delta);
        expected.push_back(d18e_gmp_base_two_prp(candidate) ? 1u : 0u);
    }
    mpz_clears(base, delta, candidate, nullptr);
    return expected;
}

template <uint32_t Bits>
static cgbn_mem_t<Bits> d18e_mem_from_words(
    const uint32_t* words,
    size_t word_count) {
    cgbn_mem_t<Bits> value{};
    const size_t capacity = sizeof(value._limbs) / sizeof(value._limbs[0]);
    const size_t copied = std::min(capacity, word_count);
    std::copy_n(words, copied, value._limbs);
    return value;
}

template <uint32_t Bits>
static cgbn_mem_t<Bits> d18e_mem_from_mpz(const mpz_t value) {
    cgbn_mem_t<Bits> result{};
    size_t exported = 0u;
    mpz_export(result._limbs, &exported, -1, sizeof(uint32_t), 0, 0, value);
    const size_t capacity = sizeof(result._limbs) / sizeof(result._limbs[0]);
    d18e_require(exported <= capacity,
                 "CGBN host export exceeds selected precision tier");
    return result;
}

static void d18e_free_source(D18eSourceBuffers& buffers) {
    if (buffers.d_cross_lane_error != nullptr)
        cudaFree(buffers.d_cross_lane_error);
    if (buffers.d_reciprocals != nullptr)
        cudaFree(buffers.d_reciprocals);
    if (buffers.d_word_counts != nullptr)
        cudaFree(buffers.d_word_counts);
    if (buffers.d_spans != nullptr)
        cudaFree(buffers.d_spans);
    if (buffers.d_bitmap != nullptr)
        cudaFree(buffers.d_bitmap);
    if (buffers.d_base_residues != nullptr)
        cudaFree(buffers.d_base_residues);
    if (buffers.d_step_residues != nullptr)
        cudaFree(buffers.d_step_residues);
    if (buffers.d_offsets != nullptr)
        cudaFree(buffers.d_offsets);
    if (buffers.d_powers != nullptr)
        cudaFree(buffers.d_powers);
    if (buffers.d_primes != nullptr)
        cudaFree(buffers.d_primes);
    if (buffers.d_bases != nullptr)
        cudaFree(buffers.d_bases);
    if (buffers.d_hash_words != nullptr)
        cudaFree(buffers.d_hash_words);
    buffers = {};
}

static void d18e_allocate_source(
    D18eSourceBuffers& buffers,
    const std::vector<d18e_d23m_input::Lane>& lanes,
    const std::vector<uint32_t>& primes,
    const std::vector<uint32_t>& powers,
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& step_residues,
    const std::vector<uint64_t>& spans,
    uint32_t lane_stride_words) {
    const size_t prime_bytes = sizeof(uint32_t) * primes.size();
    const size_t lane_prime_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * primes.size();
    const size_t base_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) *
        kMaximumBaseWords;
    const size_t bitmap_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) *
        lane_stride_words;
    const std::vector<uint32_t> word_counts(
        lanes.size(), kMaximumBaseWords);
    std::vector<uint64_t> reciprocals(primes.size());
    for (size_t index = 0; index < primes.size(); ++index)
        reciprocals[index] = std::numeric_limits<uint64_t>::max() /
                             primes[index];

    try {
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_hash_words,
                                   sizeof(uint32_t) *
                                       d18e_d23m_input::kHashWords));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_bases, base_bytes));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_primes, prime_bytes));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_powers, lane_prime_bytes));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_offsets, lane_prime_bytes));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_step_residues, prime_bytes));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_base_residues,
                                   lane_prime_bytes));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_bitmap, bitmap_bytes));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_spans,
                                   sizeof(uint64_t) * spans.size()));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_word_counts,
                                   sizeof(uint32_t) * word_counts.size()));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_reciprocals,
                                   sizeof(uint64_t) * reciprocals.size()));
        D18E_CUDA_CHECK(cudaMalloc(&buffers.d_cross_lane_error,
                                   sizeof(uint32_t)));

        D18E_CUDA_CHECK(cudaMemcpy(buffers.d_primes, primes.data(),
                                   prime_bytes, cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(buffers.d_powers, powers.data(),
                                   lane_prime_bytes,
                                   cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(buffers.d_offsets, offsets.data(),
                                   lane_prime_bytes,
                                   cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(buffers.d_step_residues,
                                   step_residues.data(), prime_bytes,
                                   cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(buffers.d_spans, spans.data(),
                                   sizeof(uint64_t) * spans.size(),
                                   cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(buffers.d_word_counts, word_counts.data(),
                                   sizeof(uint32_t) * word_counts.size(),
                                   cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(buffers.d_reciprocals, reciprocals.data(),
                                   sizeof(uint64_t) * reciprocals.size(),
                                   cudaMemcpyHostToDevice));
    } catch (...) {
        d18e_free_source(buffers);
        throw;
    }
}

static std::vector<uint32_t> d18e_bitmap_survivors(
    const std::vector<uint32_t>& bitmap,
    const d18e_d23m_input::Lane& lane,
    uint32_t lane_stride_words,
    uint32_t lane_index) {
    const uint32_t* words = bitmap.data() +
                            static_cast<size_t>(lane_index) *
                                lane_stride_words;
    std::vector<uint32_t> positions;
    positions.reserve(static_cast<size_t>(lane.span));
    for (uint64_t position = 0; position < lane.span; ++position) {
        if ((words[position >> 5u] & (1u << (position & 31u))) == 0u)
            positions.push_back(static_cast<uint32_t>(position));
    }
    return positions;
}

// D23N's queue payload is a device-resident ordered survivor stream.  This
// standalone copy keeps the same lane-local contract, but uses a disjoint
// symbol and storage so D23N itself remains sealed.  The host bitmap scan
// below is an independent oracle only; PRP input is always copied back from
// this device queue.
__global__ void d18e_compact_bitmap_queue(
    const uint32_t* bitmap,
    const uint64_t* spans,
    uint32_t lane_count,
    uint32_t lane_stride_words,
    const uint32_t* queue_offsets,
    uint32_t queue_capacity,
    uint32_t* queue_counts,
    uint32_t* queue,
    uint32_t* cross_lane) {
    const uint32_t lane = blockIdx.x;
    if (lane >= lane_count || threadIdx.x != 0u)
        return;
    const uint32_t base = queue_offsets[lane];
    const uint64_t span = spans[lane];
    const uint32_t* lane_bitmap = bitmap +
        static_cast<size_t>(lane) * lane_stride_words;
    uint32_t written = 0u;
    for (uint64_t position = 0u; position < span; ++position) {
        const uint32_t word = lane_bitmap[position >> 5u];
        if ((word & (1u << (position & 31u))) == 0u) {
            const uint64_t slot = static_cast<uint64_t>(base) + written;
            if (slot >= queue_capacity || slot < base ||
                position >= 0xFFFFFFFFULL) {
                atomicAdd(cross_lane, 1u);
                queue_counts[lane] = 0u;
                return;
            }
            queue[slot] = static_cast<uint32_t>(position);
            ++written;
        }
    }
    queue_counts[lane] = written;
}

static D18eQueuePayload d18e_materialize_queue(
    const D18eSourceBuffers& source_buffers,
    const std::vector<d18e_d23m_input::Lane>& lanes,
    const std::vector<uint64_t>& spans,
    uint32_t lane_stride_words) {
    D18eQueuePayload result;
    const uint32_t lane_count = static_cast<uint32_t>(lanes.size());
    uint64_t capacity64 = 0u;
    result.offsets.resize(lane_count, 0u);
    for (uint32_t lane = 0u; lane < lane_count; ++lane) {
        d18e_require(capacity64 <= std::numeric_limits<uint32_t>::max(),
                     "D23N queue offset exceeds uint32 capacity");
        result.offsets[lane] = static_cast<uint32_t>(capacity64);
        capacity64 += spans[lane];
    }
    d18e_require(capacity64 > 0u &&
                     capacity64 <= std::numeric_limits<uint32_t>::max(),
                 "D23N queue capacity is outside bounded storage");
    const uint32_t queue_capacity = static_cast<uint32_t>(capacity64);
    uint64_t* d_spans = nullptr;
    uint32_t* d_offsets = nullptr;
    uint32_t* d_counts = nullptr;
    uint32_t* d_queue = nullptr;
    uint32_t* d_cross_lane = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    std::vector<uint32_t> host_queue(queue_capacity, 0u);
    result.counts.resize(lane_count, 0u);
    try {
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_spans),
                                   sizeof(uint64_t) * lane_count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_offsets),
                                   sizeof(uint32_t) * lane_count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_counts),
                                   sizeof(uint32_t) * lane_count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_queue),
                                   sizeof(uint32_t) * queue_capacity));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cross_lane),
                                   sizeof(uint32_t)));
        D18E_CUDA_CHECK(cudaMemcpy(d_spans, spans.data(),
                                   sizeof(uint64_t) * lane_count,
                                   cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(d_offsets, result.offsets.data(),
                                   sizeof(uint32_t) * lane_count,
                                   cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemset(d_counts, 0,
                                   sizeof(uint32_t) * lane_count));
        D18E_CUDA_CHECK(cudaMemset(d_queue, 0,
                                   sizeof(uint32_t) * queue_capacity));
        D18E_CUDA_CHECK(cudaMemset(d_cross_lane, 0, sizeof(uint32_t)));
        D18E_CUDA_CHECK(cudaEventCreate(&start));
        D18E_CUDA_CHECK(cudaEventCreate(&stop));
        D18E_CUDA_CHECK(cudaEventRecord(start));
        d18e_compact_bitmap_queue<<<lane_count, 1u>>>(
            source_buffers.d_bitmap, d_spans, lane_count,
            lane_stride_words, d_offsets, queue_capacity, d_counts, d_queue,
            d_cross_lane);
        D18E_CUDA_CHECK(cudaGetLastError());
        D18E_CUDA_CHECK(cudaMemcpyAsync(
            result.counts.data(), d_counts,
            sizeof(uint32_t) * lane_count, cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaMemcpyAsync(
            host_queue.data(), d_queue,
            sizeof(uint32_t) * queue_capacity, cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaMemcpyAsync(
            &result.cross_lane, d_cross_lane, sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaEventRecord(stop));
        D18E_CUDA_CHECK(cudaEventSynchronize(stop));
        float milliseconds = 0.0F;
        D18E_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        result.queue_seconds = milliseconds / 1000.0;
    } catch (...) {
        if (stop != nullptr) cudaEventDestroy(stop);
        if (start != nullptr) cudaEventDestroy(start);
        if (d_cross_lane != nullptr) cudaFree(d_cross_lane);
        if (d_queue != nullptr) cudaFree(d_queue);
        if (d_counts != nullptr) cudaFree(d_counts);
        if (d_offsets != nullptr) cudaFree(d_offsets);
        if (d_spans != nullptr) cudaFree(d_spans);
        throw;
    }
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
    cudaFree(d_cross_lane);
    cudaFree(d_queue);
    cudaFree(d_counts);
    cudaFree(d_offsets);
    cudaFree(d_spans);
    result.lane_records.resize(lane_count);
    for (uint32_t lane = 0u; lane < lane_count; ++lane) {
        const uint32_t base = result.offsets[lane];
        const uint32_t count = result.counts[lane];
        d18e_require(base <= queue_capacity &&
                         count <= queue_capacity - base,
                     "D23N queue returned an out-of-bounds lane slice");
        result.lane_records[lane].assign(
            host_queue.begin() + base,
            host_queue.begin() + base + count);
    }
    return result;
}

static void d18e_validate_positions(const D18eLanePayload& lane) {
    d18e_require(lane.survivor_count == lane.positions.size(),
                 "D23N survivor count disagrees with lane payload");
    for (size_t index = 0; index < lane.positions.size(); ++index) {
        d18e_require(index == 0u || lane.positions[index - 1u] <
                                      lane.positions[index],
                     "D23N lane payload is not strictly ordered/unique");
        d18e_require(lane.positions[index] <
                         std::numeric_limits<uint32_t>::max(),
                     "D23N lane position exceeds CandidateDescriptor offset");
    }
}

static D18eShiftPayload d18e_make_shift_payload(
    uint32_t shift_index,
    const std::vector<d18e_d23m_input::Lane>& lanes,
    const d18e_d23m_input::HostCase& host_case,
    const D18eQueuePayload& queue,
    uint64_t origin) {
    D18eShiftPayload payload;
    payload.shift = shift_index == 0u ? 512u :
                    shift_index == 1u ? 768u : 1024u;
    payload.lanes.reserve(kPatternCount);
    for (uint32_t pattern = 0u; pattern < kPatternCount; ++pattern) {
        const uint32_t global_lane = pattern * kShiftCount + shift_index;
        const auto& source_lane = lanes[global_lane];
        D18eLanePayload lane;
        lane.global_lane = global_lane;
        lane.pattern = source_lane.pattern;
        lane.shift = source_lane.shift;
        d18e_require(global_lane < queue.lane_records.size(),
                     "D23N queue is missing a lane payload");
        lane.positions = queue.lane_records[global_lane];
        lane.survivor_count = lane.positions.size();
        lane.descriptors.reserve(lane.positions.size());
        for (uint32_t position : lane.positions) {
            CandidateDescriptor descriptor{};
            // hazard is provenance only for this evaluator; the arithmetic
            // row is encoded by reserved exactly as production does.
            descriptor.hazard = origin;
            descriptor.offset = position;
            descriptor.reserved = static_cast<uint32_t>(origin);
            lane.descriptors.push_back(descriptor);
        }
        d18e_validate_positions(lane);
        payload.lanes.push_back(std::move(lane));
        const size_t source_offset =
            static_cast<size_t>(global_lane) * kMaximumBaseWords;
        payload.base_words.insert(
            payload.base_words.end(),
            host_case.base_words.begin() + source_offset,
            host_case.base_words.begin() + source_offset +
                kMaximumBaseWords);
    }
    for (const D18eLanePayload& lane : payload.lanes) {
        payload.lane_ids.insert(payload.lane_ids.end(),
                                lane.positions.size(),
                                static_cast<uint32_t>(
                                    &lane - payload.lanes.data()));
        payload.descriptors.insert(payload.descriptors.end(),
                                   lane.descriptors.begin(),
                                   lane.descriptors.end());
    }
    d18e_require(payload.lane_ids.size() == payload.descriptors.size(),
                 "lane-id and descriptor payload lengths differ");
    return payload;
}

template <uint32_t Bits,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits>
__global__ void d18e_shared_prp_kernel(
    cgbn_error_report_t* report,
    cgbn_mem_t<Bits>* candidate_bases,
    cgbn_mem_t<Bits>* candidate_steps,
    const CandidateDescriptor* descriptors,
    const uint32_t* lane_ids,
    uint8_t* results,
    uint32_t count,
    uint32_t lane_count,
    uint32_t* actual_per_lane,
    uint32_t* positive_per_lane,
    uint32_t* cross_lane) {
    const uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t instance = global_thread / ThreadsPerInstance;
    if (instance >= count)
        return;

    const uint32_t lane = lane_ids[instance];
    const bool leader = (global_thread % ThreadsPerInstance) == 0u;
    if (lane >= lane_count) {
        if (leader) {
            results[instance] = 0u;
            atomicAdd(cross_lane, 1u);
        }
        return;
    }

    const CandidateDescriptor descriptor = descriptors[instance];
    const bool probable = evaluate_base_two_windowed<
        Bits,
        ThreadsPerInstance,
        WindowBits,
        true,
        true>(
        report,
        candidate_bases + lane,
        candidate_steps + lane,
        descriptor,
        instance);
    if (leader) {
        results[instance] = probable ? 1u : 0u;
        atomicAdd(actual_per_lane + lane, 1u);
        if (probable)
            atomicAdd(positive_per_lane + lane, 1u);
    }
}

template <uint32_t Bits, uint32_t ThreadsPerInstance, uint32_t WindowBits>
static D18eGpuResult d18e_run_prp(
    const D18eShiftPayload& payload,
    const std::vector<cgbn_mem_t<Bits>>& host_bases,
    const cgbn_mem_t<Bits>& host_step,
    int device) {
    D18eGpuResult result;
    const uint32_t lane_count =
        static_cast<uint32_t>(payload.lanes.size());
    const uint32_t count =
        static_cast<uint32_t>(payload.descriptors.size());
    d18e_require(lane_count == 1u || lane_count == kPatternCount,
                 "PRP payload must be one lane or all seven shift lanes");
    d18e_require(host_bases.size() == lane_count,
                 "base payload lane count mismatch");
    d18e_require(payload.lane_ids.size() == count,
                 "lane-id payload count mismatch");
    if (count == 0u) {
        result.results.clear();
        result.actual.assign(lane_count, 0u);
        result.positive.assign(lane_count, 0u);
        return result;
    }
    D18E_CUDA_CHECK(cudaSetDevice(device));

    cgbn_mem_t<Bits>* d_bases = nullptr;
    cgbn_mem_t<Bits>* d_steps = nullptr;
    CandidateDescriptor* d_descriptors = nullptr;
    uint32_t* d_lane_ids = nullptr;
    uint8_t* d_results_raw = nullptr;
    uint32_t* d_actual = nullptr;
    uint32_t* d_positive = nullptr;
    uint32_t* d_cross_lane = nullptr;
    cgbn_error_report_t* d_report = nullptr;
    cudaEvent_t setup_start = nullptr;
    cudaEvent_t setup_stop = nullptr;
    cudaEvent_t prp_start = nullptr;
    cudaEvent_t prp_stop = nullptr;
    cudaEvent_t total_start = nullptr;
    cudaEvent_t total_stop = nullptr;
    const size_t guard_bytes = kGuardWords * sizeof(uint8_t);
    const size_t result_bytes =
        static_cast<size_t>(count) + 2u * guard_bytes;
    std::vector<uint8_t> host_results(result_bytes, 0u);
    std::vector<uint32_t> host_actual(lane_count, 0u);
    std::vector<uint32_t> host_positive(lane_count, 0u);
    cgbn_error_report_t host_report = make_reset_cgbn_report();

    auto cleanup = [&]() {
        if (total_stop != nullptr) cudaEventDestroy(total_stop);
        if (total_start != nullptr) cudaEventDestroy(total_start);
        if (prp_stop != nullptr) cudaEventDestroy(prp_stop);
        if (prp_start != nullptr) cudaEventDestroy(prp_start);
        if (setup_stop != nullptr) cudaEventDestroy(setup_stop);
        if (setup_start != nullptr) cudaEventDestroy(setup_start);
        if (d_report != nullptr) cudaFree(d_report);
        if (d_cross_lane != nullptr) cudaFree(d_cross_lane);
        if (d_positive != nullptr) cudaFree(d_positive);
        if (d_actual != nullptr) cudaFree(d_actual);
        if (d_results_raw != nullptr) cudaFree(d_results_raw);
        if (d_lane_ids != nullptr) cudaFree(d_lane_ids);
        if (d_descriptors != nullptr) cudaFree(d_descriptors);
        if (d_steps != nullptr) cudaFree(d_steps);
        if (d_bases != nullptr) cudaFree(d_bases);
    };

    try {
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bases),
                                   sizeof(cgbn_mem_t<Bits>) * lane_count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_steps),
                                   sizeof(cgbn_mem_t<Bits>) * lane_count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_descriptors),
                                   sizeof(CandidateDescriptor) * count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_lane_ids),
                                   sizeof(uint32_t) * count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_results_raw),
                                   result_bytes));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_actual),
                                   sizeof(uint32_t) * lane_count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_positive),
                                   sizeof(uint32_t) * lane_count));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cross_lane),
                                   sizeof(uint32_t)));
        D18E_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_report),
                                   sizeof(cgbn_error_report_t)));
        D18E_CUDA_CHECK(cudaEventCreate(&setup_start));
        D18E_CUDA_CHECK(cudaEventCreate(&setup_stop));
        D18E_CUDA_CHECK(cudaEventCreate(&prp_start));
        D18E_CUDA_CHECK(cudaEventCreate(&prp_stop));
        D18E_CUDA_CHECK(cudaEventCreate(&total_start));
        D18E_CUDA_CHECK(cudaEventCreate(&total_stop));

        std::vector<cgbn_mem_t<Bits>> host_steps(lane_count, host_step);
        D18E_CUDA_CHECK(cudaEventRecord(total_start));
        D18E_CUDA_CHECK(cudaEventRecord(setup_start));
        D18E_CUDA_CHECK(cudaMemcpy(
            d_bases, host_bases.data(),
            sizeof(cgbn_mem_t<Bits>) * lane_count,
            cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(
            d_steps, host_steps.data(),
            sizeof(cgbn_mem_t<Bits>) * lane_count,
            cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(
            d_descriptors, payload.descriptors.data(),
            sizeof(CandidateDescriptor) * count,
            cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemcpy(
            d_lane_ids, payload.lane_ids.data(),
            sizeof(uint32_t) * count,
            cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaMemset(d_results_raw, 0xA5, result_bytes));
        D18E_CUDA_CHECK(cudaMemset(d_actual, 0, sizeof(uint32_t) * lane_count));
        D18E_CUDA_CHECK(cudaMemset(d_positive, 0,
                                   sizeof(uint32_t) * lane_count));
        D18E_CUDA_CHECK(cudaMemset(d_cross_lane, 0, sizeof(uint32_t)));
        D18E_CUDA_CHECK(cudaMemcpy(
            d_report, &host_report, sizeof(cgbn_error_report_t),
            cudaMemcpyHostToDevice));
        D18E_CUDA_CHECK(cudaEventRecord(setup_stop));

        const uint32_t instances_per_block =
            kBlockThreads / ThreadsPerInstance;
        const uint32_t blocks =
            (count + instances_per_block - 1u) / instances_per_block;
        D18E_CUDA_CHECK(cudaEventRecord(prp_start));
        d18e_shared_prp_kernel<Bits, ThreadsPerInstance, WindowBits>
            <<<blocks, kBlockThreads>>>(
                d_report,
                d_bases,
                d_steps,
                d_descriptors,
                d_lane_ids,
                d_results_raw + kGuardWords,
                count,
                lane_count,
                d_actual,
                d_positive,
                d_cross_lane);
        D18E_CUDA_CHECK(cudaGetLastError());
        D18E_CUDA_CHECK(cudaEventRecord(prp_stop));

        D18E_CUDA_CHECK(cudaMemcpyAsync(
            host_results.data(), d_results_raw, result_bytes,
            cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaMemcpyAsync(
            host_actual.data(), d_actual,
            sizeof(uint32_t) * lane_count,
            cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaMemcpyAsync(
            host_positive.data(), d_positive,
            sizeof(uint32_t) * lane_count,
            cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaMemcpyAsync(
            &result.cross_lane, d_cross_lane, sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaMemcpyAsync(
            &host_report, d_report, sizeof(cgbn_error_report_t),
            cudaMemcpyDeviceToHost));
        D18E_CUDA_CHECK(cudaEventRecord(total_stop));
        D18E_CUDA_CHECK(cudaEventSynchronize(total_stop));

        float setup_ms = 0.0F;
        float prp_ms = 0.0F;
        float total_ms = 0.0F;
        D18E_CUDA_CHECK(cudaEventElapsedTime(
            &setup_ms, setup_start, setup_stop));
        D18E_CUDA_CHECK(cudaEventElapsedTime(&prp_ms, prp_start, prp_stop));
        D18E_CUDA_CHECK(cudaEventElapsedTime(
            &total_ms, total_start, total_stop));
        result.timing.setup_seconds = setup_ms / 1000.0;
        result.timing.prp_seconds = prp_ms / 1000.0;
        result.timing.total_seconds = total_ms / 1000.0;
        result.results.assign(host_results.begin() + kGuardWords,
                              host_results.begin() + kGuardWords + count);
        result.actual = std::move(host_actual);
        result.positive = std::move(host_positive);
        result.cgbn_error = static_cast<uint32_t>(host_report._error);
        for (uint32_t index = 0u; index < kGuardWords; ++index) {
            if (host_results[index] != 0xA5u ||
                host_results[kGuardWords + count + index] != 0xA5u) {
                ++result.cross_lane;
            }
        }
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    return result;
}

template <uint32_t Bits, uint32_t ThreadsPerInstance, uint32_t WindowBits>
static D18eGpuResult d18e_run_mono_lane(
    const D18eShiftPayload& shared_payload,
    uint32_t lane_index,
    const std::vector<cgbn_mem_t<Bits>>& shared_bases,
    const cgbn_mem_t<Bits>& step,
    int device) {
    d18e_require(lane_index < shared_payload.lanes.size(),
                 "mono control lane index is outside the shared payload");
    D18eShiftPayload mono;
    mono.shift = shared_payload.shift;
    mono.lanes.push_back(shared_payload.lanes[lane_index]);
    mono.descriptors = mono.lanes[0].descriptors;
    mono.lane_ids.assign(mono.descriptors.size(), 0u);
    std::vector<cgbn_mem_t<Bits>> mono_bases;
    mono_bases.push_back(shared_bases[lane_index]);
    return d18e_run_prp<Bits, ThreadsPerInstance, WindowBits>(
        mono, mono_bases, step, device);
}

template <uint32_t Bits>
static std::vector<cgbn_mem_t<Bits>> d18e_make_bases(
    const D18eShiftPayload& payload) {
    d18e_require(payload.base_words.size() ==
                     payload.lanes.size() * kMaximumBaseWords,
                 "shift base payload has an unexpected width");
    std::vector<cgbn_mem_t<Bits>> result;
    result.reserve(payload.lanes.size());
    for (size_t lane = 0; lane < payload.lanes.size(); ++lane) {
        result.push_back(d18e_mem_from_words<Bits>(
            payload.base_words.data() + lane * kMaximumBaseWords,
            kMaximumBaseWords));
    }
    return result;
}

template <uint32_t Bits>
static cgbn_mem_t<Bits> d18e_make_step(const mpz_t primorial) {
    return d18e_mem_from_mpz<Bits>(primorial);
}

static uint64_t d18e_sum_actual(const D18eGpuResult& result) {
    uint64_t value = 0u;
    for (uint32_t count : result.actual)
        value += count;
    return value;
}

static uint64_t d18e_sum_positive(const D18eGpuResult& result) {
    uint64_t value = 0u;
    for (uint32_t count : result.positive)
        value += count;
    return value;
}

static bool d18e_results_equal(const D18eGpuResult& left,
                               const D18eGpuResult& right) {
    return left.results == right.results &&
           left.actual == right.actual &&
           left.positive == right.positive &&
           left.cross_lane == right.cross_lane &&
           left.cgbn_error == right.cgbn_error;
}

static std::vector<uint8_t> d18e_slice_results(
    const D18eGpuResult& result,
    const D18eShiftPayload& payload,
    uint32_t lane_index) {
    size_t begin = 0u;
    for (uint32_t index = 0u; index < lane_index; ++index)
        begin += payload.lanes[index].descriptors.size();
    const size_t count = payload.lanes[lane_index].descriptors.size();
    d18e_require(begin + count <= result.results.size(),
                 "shared PRP result is shorter than its lane slices");
    return std::vector<uint8_t>(result.results.begin() + begin,
                                result.results.begin() + begin + count);
}

template <uint32_t Bits, uint32_t WindowBits>
static void d18e_run_shift_gate(
    const D18eShiftPayload& payload,
    const mpz_t primorial,
    int device,
    uint64_t& count_mismatches,
    uint64_t& order_mismatches,
    uint64_t& digest_mismatches,
    uint64_t& duplicate_errors,
    uint64_t& cross_lane_errors,
    uint64_t& starvation_errors,
    uint64_t& replay_mismatches,
    uint64_t& cgbn_errors,
    uint64_t& oracle_mismatches,
    double& setup_seconds,
    double& prp_seconds,
    double& total_seconds,
    uint64_t& physical_prp_count,
    uint64_t& probable_count) {
    const auto closed_gate_start = std::chrono::steady_clock::now();
    // FastBaseTwo is exact only for a full-width modulus.  The D23M fixture
    // forces the work hash top bit, but assert the real candidate property so
    // a future corpus change cannot silently reuse the shortcut.
    for (uint32_t lane_index = 0u;
         lane_index < payload.lanes.size(); ++lane_index) {
        const D18eLanePayload& lane = payload.lanes[lane_index];
        const size_t base_offset =
            static_cast<size_t>(lane_index) * kMaximumBaseWords;
        mpz_t base;
        mpz_t delta;
        mpz_t candidate;
        mpz_inits(base, delta, candidate, nullptr);
        mpz_import(base, kMaximumBaseWords, -1, sizeof(uint32_t), 0, 0,
                   payload.base_words.data() + base_offset);
        for (const CandidateDescriptor& descriptor : lane.descriptors) {
            mpz_mul_ui(delta, primorial, descriptor.reserved);
            mpz_add_ui(candidate, base, descriptor.offset);
            mpz_add(candidate, candidate, delta);
            d18e_require(mpz_sizeinbase(candidate, 2) == Bits,
                         "FastBaseTwo candidate is not full-width");
        }
        mpz_clears(base, delta, candidate, nullptr);
    }
    const std::vector<cgbn_mem_t<Bits>> bases = d18e_make_bases<Bits>(payload);
    const cgbn_mem_t<Bits> step = d18e_make_step<Bits>(primorial);
    const D18eGpuResult shared =
        d18e_run_prp<Bits, kThreadsPerInstance, WindowBits>(
            payload, bases, step, device);
    const D18eGpuResult replay =
        d18e_run_prp<Bits, kThreadsPerInstance, WindowBits>(
            payload, bases, step, device);
    if (!d18e_results_equal(shared, replay))
        ++replay_mismatches;
    setup_seconds += shared.timing.setup_seconds;
    prp_seconds += shared.timing.prp_seconds;
    total_seconds += shared.timing.total_seconds;
    physical_prp_count += d18e_sum_actual(shared);
    probable_count += d18e_sum_positive(shared);
    cross_lane_errors += shared.cross_lane + replay.cross_lane;
    cgbn_errors += shared.cgbn_error + replay.cgbn_error;

    uint64_t shared_expected_total = 0u;
    uint64_t shared_actual_total = 0u;
    if (shared.actual.size() != payload.lanes.size() ||
        shared.positive.size() != payload.lanes.size() ||
        shared.results.size() != payload.descriptors.size()) {
        ++starvation_errors;
    } else {
        for (uint32_t lane_index = 0u;
             lane_index < payload.lanes.size(); ++lane_index) {
            const D18eLanePayload& lane = payload.lanes[lane_index];
            const std::vector<uint8_t> lane_results =
                d18e_slice_results(shared, payload, lane_index);
            const uint32_t expected_count =
                static_cast<uint32_t>(lane.descriptors.size());
            const uint32_t expected_positive = static_cast<uint32_t>(
                std::count(lane_results.begin(), lane_results.end(), 1u));
            const bool binary_results = std::all_of(
                lane_results.begin(), lane_results.end(),
                [](uint8_t value) { return value <= 1u; });
            shared_expected_total += expected_count;
            shared_actual_total += shared.actual[lane_index];
            if (shared.actual[lane_index] != expected_count ||
                shared.positive[lane_index] != expected_positive ||
                !binary_results) {
                ++starvation_errors;
            }
        }
        if (shared_actual_total != shared_expected_total)
            ++starvation_errors;
    }

    double mono_setup_seconds = 0.0;
    double mono_prp_seconds = 0.0;
    double mono_total_seconds = 0.0;
    double gmp_oracle_seconds = 0.0;

    for (uint32_t lane_index = 0u;
         lane_index < payload.lanes.size(); ++lane_index) {
        const D18eLanePayload& lane = payload.lanes[lane_index];
        std::vector<uint8_t> shared_lane =
            d18e_slice_results(shared, payload, lane_index);
        const auto oracle_start = std::chrono::steady_clock::now();
        const std::vector<uint8_t> oracle =
            d18e_gmp_oracle_lane(payload, lane_index, primorial);
        const auto oracle_stop = std::chrono::steady_clock::now();
        gmp_oracle_seconds +=
            std::chrono::duration<double>(oracle_stop - oracle_start).count();
        const D18eGpuResult mono =
            d18e_run_mono_lane<Bits, kThreadsPerInstance, WindowBits>(
                payload, lane_index, bases, step, device);
        mono_setup_seconds += mono.timing.setup_seconds;
        mono_prp_seconds += mono.timing.prp_seconds;
        mono_total_seconds += mono.timing.total_seconds;
        cross_lane_errors += mono.cross_lane;
        cgbn_errors += mono.cgbn_error;
        if (shared_lane != mono.results)
            ++order_mismatches;
        if (shared_lane != oracle || mono.results != oracle)
            ++oracle_mismatches;
        const uint32_t expected_mono_positive = static_cast<uint32_t>(
            std::count(mono.results.begin(), mono.results.end(), 1u));
        if (mono.actual.size() != 1u || mono.positive.size() != 1u ||
            mono.actual[0] != lane.descriptors.size() ||
            mono.positive[0] != expected_mono_positive) {
            ++count_mismatches;
        }
        if (d18e_digest_lane(lane, shared_lane) !=
            d18e_digest_lane(lane, mono.results)) {
            ++digest_mismatches;
        }
        for (size_t index = 1u; index < lane.positions.size(); ++index) {
            if (lane.positions[index - 1u] >= lane.positions[index])
                ++duplicate_errors;
        }
        const double physical_pps =
            mono.timing.prp_seconds == 0.0
                ? 0.0
                : static_cast<double>(mono.actual.empty()
                                          ? 0u
                                          : mono.actual[0]) /
                      mono.timing.prp_seconds;
        std::cout << "D18E_LANE device=" << device
                  << " shift=" << payload.shift
                  << " pattern=" << lane.pattern
                  << " global_lane=" << lane.global_lane
                  << " survivors=" << lane.positions.size()
                  << " physical_prp="
                  << (mono.actual.empty() ? 0u : mono.actual[0])
                  << " probable="
                  << (mono.positive.empty() ? 0u : mono.positive[0])
                  << " prp_per_survivor="
                  << (lane.positions.empty()
                          ? 0.0
                          : static_cast<double>(mono.actual[0]) /
                                lane.positions.size())
                  << " prp_per_second=" << physical_pps
                  << " setup_s="
                  << d18e_format_double(mono.timing.setup_seconds)
                  << " prp_s="
                  << d18e_format_double(mono.timing.prp_seconds)
                  << " total_s="
                  << d18e_format_double(mono.timing.total_seconds)
                  << " digest=" << d18e_digest_lane(lane, mono.results)
                   << " e2e_claim=0\n";
    }
    const auto closed_gate_stop = std::chrono::steady_clock::now();
    std::cout << "D18E_SHIFT_GATE device=" << device
              << " shift=" << payload.shift
              << " shared_primary_setup_s="
              << d18e_format_double(shared.timing.setup_seconds)
              << " shared_primary_prp_s="
              << d18e_format_double(shared.timing.prp_seconds)
              << " shared_primary_total_s="
              << d18e_format_double(shared.timing.total_seconds)
              << " shared_primary_physical_prp=" << d18e_sum_actual(shared)
              << " replay_setup_s="
              << d18e_format_double(replay.timing.setup_seconds)
              << " replay_prp_s="
              << d18e_format_double(replay.timing.prp_seconds)
              << " replay_total_s="
              << d18e_format_double(replay.timing.total_seconds)
              << " mono_control_setup_s="
              << d18e_format_double(mono_setup_seconds)
              << " mono_control_prp_s="
              << d18e_format_double(mono_prp_seconds)
              << " mono_control_total_s="
              << d18e_format_double(mono_total_seconds)
              << " gmp_oracle_wall_s="
              << d18e_format_double(gmp_oracle_seconds)
              << " closed_gate_wall_s="
              << d18e_format_double(std::chrono::duration<double>(
                     closed_gate_stop - closed_gate_start).count())
              << " strong_multiscale_claim=0 e2e_claim=0\n";
}

struct D18eDeviceSummary {
    uint64_t source_errors = 0u;
    uint64_t count_mismatches = 0u;
    uint64_t order_mismatches = 0u;
    uint64_t digest_mismatches = 0u;
    uint64_t duplicate_errors = 0u;
    uint64_t cross_lane_errors = 0u;
    uint64_t starvation_errors = 0u;
    uint64_t replay_mismatches = 0u;
    uint64_t cgbn_errors = 0u;
    uint64_t oracle_mismatches = 0u;
    uint64_t physical_prp_count = 0u;
    uint64_t probable_count = 0u;
    double setup_seconds = 0.0;
    double prp_seconds = 0.0;
    double total_seconds = 0.0;
};

static uint32_t d18e_parse_u32(const std::string& value,
                               const char* name) {
    size_t consumed = 0u;
    const unsigned long parsed = std::stoul(value, &consumed, 10);
    d18e_require(consumed == value.size() &&
                     parsed <= std::numeric_limits<uint32_t>::max(),
                 std::string("invalid ") + name);
    return static_cast<uint32_t>(parsed);
}

static int d18e_run(int argc, char** argv) {
    std::string crt_root = "crt";
    uint32_t prime_count = 1000000u;
    int requested_device = -1;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--help" || argument == "-h") {
            std::cout
                << "Usage: d23e-prime-major-scale-lattice-prp.exe "
                   "[--crt-root PATH] [--primes COUNT] [--device INDEX]\n"
                << "Runs exact D23N survivor payloads through the production "
                   "base-2 CGBN PRP and mono-lane controls. e2e_claim=0.\n";
            return 0;
        }
        if (argument == "--crt-root" && index + 1 < argc) {
            crt_root = argv[++index];
            continue;
        }
        if (argument == "--primes" && index + 1 < argc) {
            prime_count = d18e_parse_u32(argv[++index], "--primes");
            continue;
        }
        if (argument == "--device" && index + 1 < argc) {
            requested_device = static_cast<int>(d18e_parse_u32(
                argv[++index], "--device"));
            continue;
        }
        throw std::runtime_error("unknown or incomplete argument: " +
                                 argument);
    }
    d18e_require(prime_count > kCommonPrimorialPrimeCount,
                 "--primes must exceed the authenticated 74-prime prefix");

    const std::array<const char*, kPatternCount> pattern_names = {
        "crt-22m-512s-761-verified.txt",
        "crt-22m-512s-anchor-first-813-20260824.txt",
        "crt-22m-512s.txt",
        "crt-25m-512s-wizz.txt",
        "crt-30m-512s-anchor-first-1230-20260824.txt",
        "crt-30m-512s.txt",
        "crt-40m-512s-experimental.txt",
    };
    std::vector<d18e_d23m_input::Pattern> patterns;
    patterns.reserve(kPatternCount);
    for (const char* name : pattern_names) {
        patterns.push_back(d18e_d23m_input::read_pattern(
            d18e_d23m_input::resolve_pattern_path(crt_root, name)));
    }
    for (const auto& pattern : patterns) {
        d18e_require(
            pattern.n_primes == kCommonPrimorialPrimeCount,
            "D18E requires D23N's common authenticated 74-prime prefix");
        d18e_require(mpz_even_p(pattern.offset) != 0,
                     "D18E rejects an odd authenticated CRT offset");
    }

    mpz_t primorial;
    mpz_init_set_ui(primorial, 1u);
    const std::vector<uint32_t> primes =
        d18e_d23m_input::first_primes(prime_count);
    for (uint32_t index = 0u;
         index < kCommonPrimorialPrimeCount;
         ++index) {
        mpz_mul_ui(primorial, primorial, primes[index]);
    }
    for (const auto& pattern : patterns) {
        d18e_require(mpz_cmp(pattern.offset, primorial) < 0,
                     "CRT offset is outside its authenticated primorial");
    }

    const std::array<uint32_t, kShiftCount> shifts = {512u, 768u, 1024u};
    const std::vector<d18e_d23m_input::Lane> lanes =
        d18e_d23m_input::make_lanes(patterns, shifts);
    uint32_t lane_stride_words = 0u;
    std::vector<uint64_t> spans;
    spans.reserve(lanes.size());
    for (const auto& lane : lanes) {
        lane_stride_words = std::max(lane_stride_words, lane.bitmap_words);
        spans.push_back(lane.span);
    }
    const std::vector<uint32_t> powers =
        d18e_d23m_input::make_powers(lanes, primes);
    const std::vector<uint32_t> offsets =
        d18e_d23m_input::make_offsets(lanes, patterns, primes);
    const std::vector<uint32_t> step_residues =
        d18e_d23m_input::make_step_residues(primorial, primes);
    for (uint32_t index = 0u;
         index < kCommonPrimorialPrimeCount;
         ++index) {
        d18e_require(step_residues[index] == 0u,
                     "authenticated primorial step does not vanish on prefix");
    }
    const std::array<d18e_d23m_input::WorkCase, 4> cases = {
        d18e_d23m_input::WorkCase{0u, 0ULL},
        d18e_d23m_input::WorkCase{0u, 17ULL},
        d18e_d23m_input::WorkCase{1u, 0ULL},
        d18e_d23m_input::WorkCase{1u, 17ULL},
    };

    int device_count = 0;
    D18E_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    d18e_require(device_count > 0, "D18E requires a CUDA device");
    if (requested_device >= 0)
        d18e_require(requested_device < device_count,
                     "requested CUDA device is outside device count");
    std::cout << "D18E_BEGIN status=DEFAULT_OFF_STANDALONE"
              << " source=D23M_BITMAP_DERIVED_RECOMPACTED_QUEUE"
              << " patterns=" << patterns.size()
              << " shifts=512,768,1024 lanes=" << lanes.size()
              << " works=2 origins=0,17"
              << " primes=" << primes.size()
              << " prp_shapes=768/8/5,1024/8/6,1280/8/6"
              << " strong_multiscale_claim=0 e2e_claim=0\n";

    uint64_t device_gate_failures = 0u;
    for (int device = 0; device < device_count; ++device) {
        if (requested_device >= 0 && device != requested_device)
            continue;
        D18eSourceBuffers source_buffers;
        D18eDeviceSummary summary;
        try {
            // Source, queue and PRP buffers must share one CUDA context.  The
            // PRP gate selects `device` internally, so pin the source
            // allocation first as well; otherwise a requested non-default GPU
            // allocates the persistent bitmap buffers on device 0 and the
            // second work case reuses them after the context has switched.
            D18E_CUDA_CHECK(cudaSetDevice(device));
            d18e_allocate_source(source_buffers, lanes, primes, powers,
                                  offsets, step_residues, spans,
                                  lane_stride_words);
            for (size_t case_index = 0u;
                 case_index < cases.size();
                 ++case_index) {
                const d18e_d23m_input::HostCase host_case =
                    d18e_d23m_input::make_host_case(
                        cases[case_index], lanes, patterns, primes,
                        kCommonPrimorialPrimeCount, primorial,
                        lane_stride_words);
                const d18e_d23m_input::PassResult source =
                    d18e_d23m_input::run_pass(
                        true, host_case, lanes, primes, powers, offsets,
                        step_residues, spans, lane_stride_words,
                        kCommonPrimorialPrimeCount,
                        source_buffers.d_hash_words,
                        source_buffers.d_bases,
                        source_buffers.d_primes,
                        source_buffers.d_powers,
                        source_buffers.d_offsets,
                        source_buffers.d_step_residues,
                        source_buffers.d_base_residues,
                        source_buffers.d_bitmap,
                        source_buffers.d_spans,
                        source_buffers.d_word_counts,
                        source_buffers.d_reciprocals,
                        source_buffers.d_cross_lane_error);
                summary.source_errors += source.cross_lane_error;
                d18e_require(source.bitmap.size() ==
                                  static_cast<size_t>(kLaneCount) *
                                      lane_stride_words,
                              "D23N bitmap payload has unexpected size");
                const D18eQueuePayload queue = d18e_materialize_queue(
                    source_buffers, lanes, spans, lane_stride_words);
                summary.cross_lane_errors += queue.cross_lane;
                // This host scan is an independent queue oracle, never the
                // PRP input.  The latter is always the device queue result.
                for (uint32_t lane_index = 0u;
                     lane_index < kLaneCount;
                     ++lane_index) {
                    const std::vector<uint32_t> host_records =
                        d18e_bitmap_survivors(
                            source.bitmap, lanes[lane_index],
                            lane_stride_words, lane_index);
                    if (queue.lane_records[lane_index] != host_records) {
                        ++summary.order_mismatches;
                        ++summary.count_mismatches;
                    }
                }

                double case_setup = source.setup_seconds;
                double case_prp = 0.0;
                double case_total = source.combined_seconds +
                                    queue.queue_seconds;
                const uint64_t case_prp_before = summary.physical_prp_count;
                const uint64_t case_probable_before = summary.probable_count;
                const uint64_t case_failures_before =
                    summary.count_mismatches + summary.order_mismatches +
                    summary.digest_mismatches + summary.duplicate_errors +
                    summary.cross_lane_errors + summary.replay_mismatches +
                    summary.cgbn_errors + summary.oracle_mismatches;

                const D18eShiftPayload shift512 =
                    d18e_make_shift_payload(0u, lanes, host_case,
                                            queue,
                                            cases[case_index].origin);
                const D18eShiftPayload shift768 =
                    d18e_make_shift_payload(1u, lanes, host_case,
                                            queue,
                                            cases[case_index].origin);
                const D18eShiftPayload shift1024 =
                    d18e_make_shift_payload(2u, lanes, host_case,
                                            queue,
                                            cases[case_index].origin);
                d18e_run_shift_gate<768u, kWindowBitsS512>(
                    shift512, primorial, device,
                    summary.count_mismatches, summary.order_mismatches,
                    summary.digest_mismatches, summary.duplicate_errors,
                    summary.cross_lane_errors, summary.starvation_errors,
                    summary.replay_mismatches, summary.cgbn_errors,
                    summary.oracle_mismatches,
                    case_setup, case_prp, case_total,
                    summary.physical_prp_count, summary.probable_count);
                d18e_run_shift_gate<1024u, kWindowBitsWide>(
                    shift768, primorial, device,
                    summary.count_mismatches, summary.order_mismatches,
                    summary.digest_mismatches, summary.duplicate_errors,
                    summary.cross_lane_errors, summary.starvation_errors,
                    summary.replay_mismatches, summary.cgbn_errors,
                    summary.oracle_mismatches,
                    case_setup, case_prp, case_total,
                    summary.physical_prp_count, summary.probable_count);
                d18e_run_shift_gate<1280u, kWindowBitsWide>(
                    shift1024, primorial, device,
                    summary.count_mismatches, summary.order_mismatches,
                    summary.digest_mismatches, summary.duplicate_errors,
                    summary.cross_lane_errors, summary.starvation_errors,
                    summary.replay_mismatches, summary.cgbn_errors,
                    summary.oracle_mismatches,
                    case_setup, case_prp, case_total,
                    summary.physical_prp_count, summary.probable_count);
                summary.setup_seconds += case_setup;
                summary.prp_seconds += case_prp;
                summary.total_seconds += case_total;
                const uint64_t case_failures_after =
                    summary.count_mismatches + summary.order_mismatches +
                    summary.digest_mismatches + summary.duplicate_errors +
                    summary.cross_lane_errors + summary.replay_mismatches +
                    summary.cgbn_errors + summary.oracle_mismatches;
                std::cout << "D18E_CASE device=" << device
                          << " case=" << case_index
                          << " work=" << cases[case_index].work_index
                          << " origin=" << cases[case_index].origin
                          << " source_setup_s="
                          << d18e_format_double(source.setup_seconds)
                          << " source_mark_s="
                          << d18e_format_double(source.mark_seconds)
                          << " queue_s="
                          << d18e_format_double(queue.queue_seconds)
                          << " prp_setup_s="
                          << d18e_format_double(case_setup -
                                                source.setup_seconds)
                          << " prp_s="
                          << d18e_format_double(case_prp)
                          << " total_s="
                          << d18e_format_double(case_total)
                          << " physical_prp="
                          << (summary.physical_prp_count - case_prp_before)
                          << " probable="
                          << (summary.probable_count - case_probable_before)
                          << " new_failures="
                          << (case_failures_after - case_failures_before)
                          << " e2e_claim=0\n";
            }
            const bool exact_pass =
                summary.source_errors == 0u &&
                summary.count_mismatches == 0u &&
                summary.order_mismatches == 0u &&
                summary.digest_mismatches == 0u &&
                summary.duplicate_errors == 0u &&
                summary.cross_lane_errors == 0u &&
                summary.starvation_errors == 0u &&
                summary.replay_mismatches == 0u &&
                summary.cgbn_errors == 0u &&
                summary.oracle_mismatches == 0u;
            std::cout << "D18E_DEVICE device=" << device
                      << " physical_prp=" << summary.physical_prp_count
                      << " probable=" << summary.probable_count
                      << " setup_s="
                      << d18e_format_double(summary.setup_seconds)
                      << " prp_s=" << d18e_format_double(summary.prp_seconds)
                      << " total_s="
                      << d18e_format_double(summary.total_seconds)
                      << " e2e_claim=0\n";
            std::cout << "D18E_GATE device=" << device
                      << " source_errors=" << summary.source_errors
                      << " count_mismatches=" << summary.count_mismatches
                      << " order_mismatches=" << summary.order_mismatches
                      << " digest_mismatches=" << summary.digest_mismatches
                      << " duplicate_errors=" << summary.duplicate_errors
                      << " cross_lane_errors=" << summary.cross_lane_errors
                      << " starvation_errors=" << summary.starvation_errors
                      << " replay_mismatches=" << summary.replay_mismatches
                      << " cgbn_errors=" << summary.cgbn_errors
                      << " oracle_mismatches=" << summary.oracle_mismatches
                      << " status="
                      << (exact_pass ? "PASS_EXACT_COMPONENT"
                                     : "FAIL_EXACT_COMPONENT")
                      << " promotion=0 e2e_claim=0\n";
            if (!exact_pass)
                ++device_gate_failures;
        } catch (...) {
            d18e_free_source(source_buffers);
            mpz_clear(primorial);
            throw;
        }
        d18e_free_source(source_buffers);
    }
    mpz_clear(primorial);
    std::cout << "D18E_END status="
              << (device_gate_failures == 0u ? "PASS_EXACT_COMPONENT"
                                              : "FAIL_EXACT_COMPONENT")
              << " promotion=0 e2e_claim=0\n";
    return device_gate_failures == 0u ? 0 : 2;
}

}  // namespace d18e

int main(int argc, char** argv) {
    try {
        return d18e::d18e_run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "D18E_ERROR " << error.what() << '\n';
        return 3;
    }
}
