#include "MinimumMeritBatchedFrontier.h"
#include "MinimumMeritDeviceFrontier.cuh"

#include <cuda_runtime.h>
#include <gmp.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm = gapminer::minimum_merit;
namespace df = gapminer::minimum_merit::device_frontier;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void cuda_require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

std::uint64_t q48(std::uint64_t integer, std::uint64_t fraction = 0u) {
  require(integer <= (std::numeric_limits<std::uint64_t>::max() >> 48u),
          "Q48 integer overflow");
  require(fraction < (UINT64_C(1) << 48u), "Q48 fraction overflow");
  return (integer << 48u) | fraction;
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

std::uint64_t canonical_target_size(
    mpz_srcptr start,
    std::uint64_t difficulty_q48) {
  mpz_t logarithm;
  mpz_t difficulty;
  mpz_t divisor;
  mpz_inits(logarithm, difficulty, divisor, nullptr);
  canonical_log2_q(logarithm, start, 64u);
  mpz_set_u64(difficulty, difficulty_q48);
  require(mpz_set_str(divisor, "171547652b82fe1777d0ffda0d23a", 16) == 0,
          "canonical log2(e) constant rejected");
  mpz_mul(logarithm, logarithm, difficulty);
  mpz_fdiv_q(logarithm, logarithm, divisor);
  const std::uint64_t output = mpz_get_u64(logarithm);
  mpz_clears(divisor, difficulty, logarithm, nullptr);
  return output;
}

std::uint64_t safe_span(mpz_srcptr left, std::uint64_t target_q48) {
  const std::uint64_t target = canonical_target_size(left, target_q48);
  const std::uint64_t raw = target > 2u ? target - 2u : 0u;
  return raw & ~UINT64_C(1);
}

struct ExactRange {
  mm::BatchedFrontierRange input;
  std::uint64_t target_q48 = 0u;
  std::vector<std::uint8_t> truth;
  mpz_t left;

  ExactRange() { mpz_init(left); }
  ~ExactRange() { mpz_clear(left); }
  ExactRange(const ExactRange&) = delete;
  ExactRange& operator=(const ExactRange&) = delete;
};

void seed_value(mpz_t value, unsigned bits, std::uint64_t state) {
  mpz_set_ui(value, 0u);
  mpz_setbit(value, bits - 1u);
  mpz_setbit(value, 0u);
  for (unsigned i = 0u; i != 10u; ++i) {
    state = state * UINT64_C(6364136223846793005) +
            UINT64_C(1442695040888963407);
    mpz_setbit(value, 1u + static_cast<unsigned>(
        state % static_cast<std::uint64_t>(bits - 1u)));
  }
}

std::unique_ptr<ExactRange> make_exact_range(
    std::uint64_t identity,
    unsigned bits,
    std::uint64_t target_q48,
    std::uint64_t state) {
  std::unique_ptr<ExactRange> range(new ExactRange());
  range->input.identity = identity;
  range->input.left_anchor = 0u;
  range->input.left_proof = mm::EndpointProof::exact_prime;
  range->input.right_proof = mm::EndpointProof::exact_prime;
  range->target_q48 = target_q48;

  mpz_t seed;
  mpz_t right_seed;
  mpz_t right;
  mpz_t value;
  mpz_t delta;
  mpz_inits(seed, right_seed, right, value, delta, nullptr);
  seed_value(seed, bits, state);
  mpz_nextprime(range->left, seed);
  const std::uint64_t target_size =
      canonical_target_size(range->left, target_q48);
  const std::uint64_t requested_width =
      std::max<std::uint64_t>(4096u, target_size * 2u + 128u);
  mpz_add_ui(right_seed, range->left,
             static_cast<unsigned long>(requested_width));
  mpz_nextprime(right, right_seed);
  mpz_sub(delta, right, range->left);
  require(mpz_fits_ulong_p(delta) != 0,
          "range width does not fit production offset");
  range->input.right_anchor =
      static_cast<std::uint64_t>(mpz_get_ui(delta));
  require((range->input.right_anchor & 1u) == 0u,
          "odd prime anchors must have an even delta");

  static const std::array<unsigned, 25> small_primes = {
      3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u,
      37u, 41u, 43u, 47u, 53u, 59u, 61u, 67u, 71u, 73u,
      79u, 83u, 89u, 97u, 101u};
  for (std::uint64_t position = 2u;
       position < range->input.right_anchor; position += 2u) {
    std::uint64_t factor = 0u;
    for (const unsigned prime : small_primes) {
      const std::uint64_t residue =
          (static_cast<std::uint64_t>(mpz_fdiv_ui(range->left, prime)) +
           position % prime) % prime;
      if (residue == 0u) {
        factor = prime;
        break;
      }
    }
    range->input.candidates.push_back({position, factor});
    if (factor != 0u) {
      range->truth.push_back(0u);
    } else {
      mpz_add_ui(value, range->left,
                 static_cast<unsigned long>(position));
      range->truth.push_back(mpz_probab_prime_p(value, 25) > 0 ? 1u : 0u);
    }
  }
  mpz_clears(delta, value, right, right_seed, seed, nullptr);
  return range;
}

template <class T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count_ != 0u)
      cuda_require(cudaMalloc(reinterpret_cast<void**>(&pointer_),
                              count_ * sizeof(T)),
                   "cudaMalloc");
  }
  ~DeviceBuffer() {
    if (pointer_ != nullptr) cudaFree(pointer_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return pointer_; }
  std::size_t size() const { return count_; }

  void upload(const std::vector<T>& input) {
    require(input.size() == count_, "device upload size mismatch");
    if (count_ != 0u)
      cuda_require(cudaMemcpy(pointer_, input.data(), count_ * sizeof(T),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy host-to-device");
  }

  std::vector<T> download() const {
    std::vector<T> output(count_);
    if (count_ != 0u)
      cuda_require(cudaMemcpy(output.data(), pointer_, count_ * sizeof(T),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy device-to-host");
    return output;
  }

 private:
  T* pointer_ = nullptr;
  std::size_t count_ = 0u;
};

std::uint8_t expected_state(mm::FrontierTerminalKind kind) {
  switch (kind) {
    case mm::FrontierTerminalKind::factor_composite:
      return df::factor_composite;
    case mm::FrontierTerminalKind::oracle_composite:
      return df::oracle_composite;
    case mm::FrontierTerminalKind::oracle_prime:
      return df::oracle_prime;
    case mm::FrontierTerminalKind::certified_below_target:
      return df::certified_below_target;
    case mm::FrontierTerminalKind::routed_to_exhaustive:
      return df::routed_to_exhaustive;
  }
  throw std::logic_error("unknown host terminal state");
}

std::uint64_t mix(std::uint64_t hash, std::uint64_t value) {
  for (unsigned byte = 0u; byte != 8u; ++byte) {
    hash ^= static_cast<std::uint8_t>(value >> (byte * 8u));
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

void append_u64(std::vector<std::uint8_t>* bytes, std::uint64_t value) {
  for (unsigned byte = 0u; byte != 8u; ++byte)
    bytes->push_back(static_cast<std::uint8_t>(value >> (byte * 8u)));
}

void append_u32(std::vector<std::uint8_t>* bytes, std::uint32_t value) {
  for (unsigned byte = 0u; byte != 4u; ++byte)
    bytes->push_back(static_cast<std::uint8_t>(value >> (byte * 8u)));
}

void write_bytes(const char* path, const std::vector<std::uint8_t>& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  require(stream.good(), "could not create canonical fixture");
  stream.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  require(stream.good(), "could not write canonical fixture");
}

struct ReplayOutput {
  df::DeviceStats stats{};
  std::uint64_t terminal_digest = 0u;
};

}  // namespace

int main() {
  try {
    constexpr std::uint64_t kGeneration = UINT64_C(0xE03C200000000001);
    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count > 0, "no CUDA device available");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties");

    const std::array<unsigned, 9> bit_widths = {
        270u, 320u, 384u, 512u, 768u, 1024u, 1280u, 512u, 768u};
    const std::array<std::uint64_t, 9> targets = {
        q48(22u), q48(30u), q48(22u), q48(30u), q48(22u),
        q48(30u), q48(22u), q48(0u, UINT64_C(1) << 47u),
        q48(0u, UINT64_C(1) << 47u)};

    std::vector<std::unique_ptr<ExactRange>> exact;
    std::vector<mm::BatchedFrontierRange> inputs;
    for (std::size_t i = 0u; i < bit_widths.size(); ++i) {
      exact.push_back(make_exact_range(
          1000u + i, bit_widths[i], targets[i],
          UINT64_C(0x9E3779B97F4A7C15) * (i + 1u)));
      inputs.push_back(exact.back()->input);
    }

    mm::BatchedFrontierRange fallback;
    fallback.identity = 2000u;
    fallback.left_anchor = 0u;
    fallback.right_anchor = 10u;
    fallback.left_proof = mm::EndpointProof::unknown_or_probable;
    fallback.right_proof = mm::EndpointProof::exact_prime;
    fallback.candidates = {{2u, 0u}, {4u, 0u}, {6u, 0u}, {8u, 0u}};
    inputs.push_back(fallback);

    mpz_t coordinate;
    mpz_init(coordinate);
    const auto host_safe_span = [&](std::size_t range_index,
                                    std::uint64_t left) {
      if (range_index >= exact.size())
        return mm::CertifiedCoordinateSpan{false, 0u};
      mpz_add_ui(coordinate, exact[range_index]->left,
                 static_cast<unsigned long>(left));
      return mm::CertifiedCoordinateSpan{
          true, safe_span(coordinate, exact[range_index]->target_q48)};
    };
    const auto factor_validator = [&](std::size_t range_index,
                                      std::size_t,
                                      std::uint64_t position,
                                      std::uint64_t factor) {
      if (range_index >= exact.size()) return false;
      return (static_cast<std::uint64_t>(mpz_fdiv_ui(
                  exact[range_index]->left,
                  static_cast<unsigned long>(factor))) +
              position % factor) % factor == 0u;
    };
    const auto host_oracle = [&](const std::vector<mm::BatchedFrontierQuery>&
                                     queries) {
      std::vector<std::uint8_t> answers;
      answers.reserve(queries.size());
      for (const auto& query : queries) {
        require(query.range_index < exact.size(),
                "fallback range reached host oracle");
        require(query.candidate_index <
                    exact[query.range_index]->truth.size(),
                "host oracle index overflow");
        answers.push_back(
            exact[query.range_index]->truth[query.candidate_index]);
      }
      return answers;
    };
    const mm::BatchedFrontierResult control =
        mm::certificate_first_batched_frontier(
            inputs, 4096u, 8u, host_safe_span, factor_validator, host_oracle);

    std::vector<df::DeviceRange> device_ranges;
    std::vector<std::uint64_t> positions;
    std::vector<std::uint8_t> factor_certificates;
    std::vector<std::uint8_t> oracle_truth;
    std::vector<std::uint64_t> safe_spans;
    std::uint32_t task_cursor = 0u;
    std::uint32_t gap_cursor = 0u;

    for (std::size_t r = 0u; r < inputs.size(); ++r) {
      const auto& input = inputs[r];
      df::DeviceRange range{};
      range.identity = input.identity;
      range.left_anchor = input.left_anchor;
      range.right_anchor = input.right_anchor;
      range.candidate_begin = static_cast<std::uint32_t>(positions.size());
      range.candidate_count =
          static_cast<std::uint32_t>(input.candidates.size());
      range.safe_span_begin = static_cast<std::uint32_t>(safe_spans.size());
      range.task_begin = task_cursor;
      range.task_capacity = range.candidate_count + 1u;
      range.gap_begin = gap_cursor;
      range.gap_capacity = range.candidate_count + 1u;
      range.generation = kGeneration;
      range.exact_endpoints =
          input.left_proof == mm::EndpointProof::exact_prime &&
                  input.right_proof == mm::EndpointProof::exact_prime
              ? 1u
              : 0u;
      task_cursor += range.task_capacity;
      gap_cursor += range.gap_capacity;

      if (r < exact.size()) {
        mpz_set(coordinate, exact[r]->left);
        safe_spans.push_back(safe_span(coordinate, exact[r]->target_q48));
      } else {
        safe_spans.push_back(0u);
      }
      for (std::size_t i = 0u; i < input.candidates.size(); ++i) {
        const auto& candidate = input.candidates[i];
        positions.push_back(candidate.position);
        factor_certificates.push_back(candidate.factor != 0u ? 1u : 0u);
        oracle_truth.push_back(
            r < exact.size() ? exact[r]->truth[i] : 0u);
        if (r < exact.size()) {
          mpz_add_ui(coordinate, exact[r]->left,
                     static_cast<unsigned long>(candidate.position));
          safe_spans.push_back(
              safe_span(coordinate, exact[r]->target_q48));
        } else {
          safe_spans.push_back(0u);
        }
      }
      device_ranges.push_back(range);
    }
    mpz_clear(coordinate);

    require(positions.size() == 86632u,
            "sealed corpus candidate count drifted");
    require(control.stats.generated_candidates == 86632u,
            "host generated count drifted");
    require(control.stats.completed_candidates == 86632u,
            "host conservation drifted");
    require(control.stats.oracle_tested == 1865u,
            "host oracle count drifted");

    DeviceBuffer<df::DeviceRange> d_ranges(device_ranges.size());
    DeviceBuffer<std::uint64_t> d_positions(positions.size());
    DeviceBuffer<std::uint8_t> d_factor(factor_certificates.size());
    DeviceBuffer<std::uint8_t> d_truth(oracle_truth.size());
    DeviceBuffer<std::uint64_t> d_safe_spans(safe_spans.size());
    DeviceBuffer<std::uint8_t> d_states(positions.size());
    DeviceBuffer<df::DeviceTask> d_tasks(task_cursor);
    DeviceBuffer<df::DeviceRangeState> d_range_states(device_ranges.size());
    DeviceBuffer<std::uint32_t> d_queries(4096u);
    DeviceBuffer<std::uint64_t> d_gap_left(gap_cursor);
    DeviceBuffer<std::uint64_t> d_gap_right(gap_cursor);
    DeviceBuffer<std::uint32_t> d_gap_counts(device_ranges.size());
    DeviceBuffer<df::DeviceStats> d_stats(1u);
    DeviceBuffer<std::uint32_t> d_error(1u);

    d_ranges.upload(device_ranges);
    d_positions.upload(positions);
    d_factor.upload(factor_certificates);
    d_truth.upload(oracle_truth);
    d_safe_spans.upload(safe_spans);

    const auto launch = [&](std::uint64_t expected_generation) {
      df::run_device_frontier<<<1u, 1u>>>(
          d_ranges.get(), static_cast<std::uint32_t>(device_ranges.size()),
          expected_generation, d_positions.get(), d_factor.get(),
          d_truth.get(), d_safe_spans.get(), d_states.get(), d_tasks.get(),
          d_range_states.get(), d_queries.get(), 4096u, d_gap_left.get(),
          d_gap_right.get(), d_gap_counts.get(), d_stats.get(), d_error.get());
      cuda_require(cudaGetLastError(), "run_device_frontier launch");
      cuda_require(cudaDeviceSynchronize(), "run_device_frontier sync");
    };

    std::uint64_t first_digest = 0u;
    df::DeviceStats final_stats{};
    std::vector<std::uint8_t> final_states;
    std::vector<std::uint64_t> final_gaps_left;
    std::vector<std::uint64_t> final_gaps_right;
    std::vector<std::uint32_t> final_gap_counts;
    for (unsigned replay = 0u; replay != 2u; ++replay) {
      launch(kGeneration);

      const std::uint32_t error = d_error.download()[0];
      require(error == df::success, "device frontier returned an error");
      const std::vector<std::uint8_t> states = d_states.download();
      const std::vector<std::uint64_t> gaps_left = d_gap_left.download();
      const std::vector<std::uint64_t> gaps_right = d_gap_right.download();
      const std::vector<std::uint32_t> gap_counts = d_gap_counts.download();
      final_stats = d_stats.download()[0];

      std::uint64_t digest = UINT64_C(1469598103934665603);
      for (std::size_t r = 0u; r < inputs.size(); ++r) {
        const auto& range = device_ranges[r];
        const auto& expected = control.ranges[r];
        require(gap_counts[r] == expected.gaps_to_examine.size(),
                "device gap count mismatch");
        for (std::size_t i = 0u; i < expected.gaps_to_examine.size(); ++i) {
          require(gaps_left[range.gap_begin + i] ==
                      expected.gaps_to_examine[i].left &&
                      gaps_right[range.gap_begin + i] ==
                      expected.gaps_to_examine[i].right,
                  "device ordered gap mismatch");
        }
        require(expected.ordered_terminals.size() == range.candidate_count,
                "host terminal ledger size mismatch");
        for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
          const std::uint32_t global = range.candidate_begin + i;
          const std::uint8_t wanted =
              expected_state(expected.ordered_terminals[i].kind);
          require(states[global] == wanted,
                  "device ordered terminal mismatch");
          digest = mix(digest, range.identity);
          digest = mix(digest, i);
          digest = mix(digest, positions[global]);
          digest = mix(digest, states[global]);
        }
      }

      require(final_stats.generated_candidates ==
                  control.stats.generated_candidates &&
                  final_stats.completed_candidates ==
                  control.stats.completed_candidates &&
                  final_stats.factor_certified ==
                  control.stats.factor_certified &&
                  final_stats.oracle_tested == control.stats.oracle_tested &&
                  final_stats.oracle_primes == control.stats.oracle_primes &&
                  final_stats.oracle_composites ==
                  control.stats.oracle_composites &&
                  final_stats.range_skipped == control.stats.range_skipped &&
                  final_stats.routed_to_exhaustive ==
                  control.stats.routed_to_exhaustive &&
                  final_stats.certified_brackets ==
                  control.stats.certified_brackets &&
                  final_stats.emitted_brackets ==
                  control.stats.emitted_brackets &&
                  final_stats.fallback_ranges ==
                  control.stats.fallback_ranges &&
                  final_stats.batch_launches == control.stats.batch_launches &&
                  final_stats.maximum_batch == control.stats.maximum_batch,
              "device statistics diverged from host control");
      if (replay == 0u)
        first_digest = digest;
      else
        require(digest == first_digest,
                "device terminal digest is nondeterministic");

      final_states = states;
      final_gaps_left = gaps_left;
      final_gaps_right = gaps_right;
      final_gap_counts = gap_counts;
    }

    // Ownership is checked before any terminal publication.
    std::vector<df::DeviceRange> stale_ranges = device_ranges;
    --stale_ranges.front().generation;
    d_ranges.upload(stale_ranges);
    cuda_require(cudaMemset(d_states.get(), 0xA5,
                            d_states.size() * sizeof(std::uint8_t)),
                 "cudaMemset stale terminal sentinel");
    cuda_require(cudaMemset(d_gap_left.get(), 0xA5,
                            d_gap_left.size() * sizeof(std::uint64_t)),
                 "cudaMemset stale left-gap sentinel");
    cuda_require(cudaMemset(d_gap_right.get(), 0xA5,
                            d_gap_right.size() * sizeof(std::uint64_t)),
                 "cudaMemset stale right-gap sentinel");
    cuda_require(cudaMemset(d_gap_counts.get(), 0xA5,
                            d_gap_counts.size() * sizeof(std::uint32_t)),
                 "cudaMemset stale gap-count sentinel");
    cuda_require(cudaMemset(d_stats.get(), 0xA5, sizeof(df::DeviceStats)),
                 "cudaMemset stale stats sentinel");
    launch(kGeneration);
    require(d_error.download()[0] == df::stale_generation,
            "stale generation was not rejected");
    const std::vector<std::uint8_t> stale_states = d_states.download();
    require(std::all_of(stale_states.begin(), stale_states.end(),
                        [](std::uint8_t value) { return value == 0xA5u; }),
            "stale generation partially published terminals");
    const std::vector<std::uint64_t> stale_gap_left = d_gap_left.download();
    const std::vector<std::uint64_t> stale_gap_right = d_gap_right.download();
    const std::vector<std::uint32_t> stale_gap_counts =
        d_gap_counts.download();
    const df::DeviceStats stale_stats = d_stats.download()[0];
    require(std::all_of(stale_gap_left.begin(), stale_gap_left.end(),
                        [](std::uint64_t value) {
                          return value == UINT64_C(0xA5A5A5A5A5A5A5A5);
                        }) &&
                std::all_of(stale_gap_right.begin(), stale_gap_right.end(),
                            [](std::uint64_t value) {
                              return value ==
                                  UINT64_C(0xA5A5A5A5A5A5A5A5);
                            }) &&
                std::all_of(stale_gap_counts.begin(), stale_gap_counts.end(),
                            [](std::uint32_t value) {
                              return value == UINT32_C(0xA5A5A5A5);
                            }) &&
                stale_stats.generated_candidates ==
                    UINT64_C(0xA5A5A5A5A5A5A5A5),
            "stale generation partially published gaps or statistics");
    d_ranges.upload(device_ranges);

    // Invalid factor evidence routes only its complete range to the untouched
    // exhaustive path; it is never accepted as a negative decision.
    std::vector<std::uint8_t> malformed_factors = factor_certificates;
    malformed_factors.front() = 2u;
    d_factor.upload(malformed_factors);
    launch(kGeneration);
    require(d_error.download()[0] == df::success,
            "malformed factor did not fail open per range");
    const std::vector<std::uint8_t> malformed_states = d_states.download();
    const std::vector<std::uint32_t> malformed_gap_counts =
        d_gap_counts.download();
    const df::DeviceStats malformed_stats = d_stats.download()[0];
    const auto& first_range = device_ranges.front();
    require(malformed_gap_counts.front() == 0u,
            "malformed factor range published gaps");
    for (std::uint32_t i = 0u; i < first_range.candidate_count; ++i) {
      require(malformed_states[first_range.candidate_begin + i] ==
                  df::routed_to_exhaustive,
              "malformed factor range was not fully routed to fallback");
    }
    require(malformed_stats.completed_candidates ==
                malformed_stats.generated_candidates &&
                malformed_stats.fallback_ranges == 2u,
            "malformed factor fallback conservation mismatch");
    d_factor.upload(factor_certificates);

    // An unavailable safe-span certificate follows the same complete-range
    // fallback before the state machine starts.
    std::vector<std::uint64_t> unavailable_spans = safe_spans;
    unavailable_spans[first_range.safe_span_begin] =
        df::unavailable_safe_span;
    d_safe_spans.upload(unavailable_spans);
    launch(kGeneration);
    require(d_error.download()[0] == df::success,
            "unavailable safe span did not fail open per range");
    const std::vector<std::uint8_t> unavailable_states = d_states.download();
    const std::vector<std::uint32_t> unavailable_gap_counts =
        d_gap_counts.download();
    const df::DeviceStats unavailable_stats = d_stats.download()[0];
    require(unavailable_gap_counts.front() == 0u,
            "unavailable certificate range published gaps");
    for (std::uint32_t i = 0u; i < first_range.candidate_count; ++i) {
      require(unavailable_states[first_range.candidate_begin + i] ==
                  df::routed_to_exhaustive,
              "unavailable certificate range was not fully routed to fallback");
    }
    require(unavailable_stats.completed_candidates ==
                unavailable_stats.generated_candidates &&
                unavailable_stats.fallback_ranges == 2u,
            "unavailable certificate fallback conservation mismatch");
    d_safe_spans.upload(safe_spans);

    std::vector<std::uint8_t> corpus_bytes = {
        'E', '0', '3', 'C', '2', 'C', '0', '1'};
    append_u64(&corpus_bytes, kGeneration);
    append_u32(&corpus_bytes,
               static_cast<std::uint32_t>(device_ranges.size()));
    append_u64(&corpus_bytes, positions.size());
    for (const auto& range : device_ranges) {
      append_u64(&corpus_bytes, range.identity);
      append_u64(&corpus_bytes, range.left_anchor);
      append_u64(&corpus_bytes, range.right_anchor);
      append_u32(&corpus_bytes, range.candidate_count);
      corpus_bytes.push_back(range.exact_endpoints);
      append_u64(&corpus_bytes, safe_spans[range.safe_span_begin]);
      for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
        const std::uint32_t global = range.candidate_begin + i;
        append_u64(&corpus_bytes, positions[global]);
        corpus_bytes.push_back(factor_certificates[global]);
        corpus_bytes.push_back(oracle_truth[global]);
        append_u64(&corpus_bytes,
                   safe_spans[range.safe_span_begin + i + 1u]);
      }
    }
    write_bytes("e03c2-canonical-corpus.bin", corpus_bytes);

    std::vector<std::uint8_t> ledger_bytes = {
        'E', '0', '3', 'C', '2', 'L', '0', '1'};
    append_u64(&ledger_bytes, kGeneration);
    append_u32(&ledger_bytes,
               static_cast<std::uint32_t>(device_ranges.size()));
    append_u64(&ledger_bytes, final_states.size());
    for (std::size_t r = 0u; r < device_ranges.size(); ++r) {
      const auto& range = device_ranges[r];
      append_u64(&ledger_bytes, range.identity);
      append_u32(&ledger_bytes, range.candidate_count);
      for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
        const std::uint32_t global = range.candidate_begin + i;
        append_u32(&ledger_bytes, i);
        append_u64(&ledger_bytes, positions[global]);
        ledger_bytes.push_back(final_states[global]);
      }
      append_u32(&ledger_bytes, final_gap_counts[r]);
      for (std::uint32_t i = 0u; i < final_gap_counts[r]; ++i) {
        append_u64(&ledger_bytes, final_gaps_left[range.gap_begin + i]);
        append_u64(&ledger_bytes, final_gaps_right[range.gap_begin + i]);
      }
    }
    write_bytes("e03c2-canonical-terminal-ledger.bin", ledger_bytes);

    const std::uint64_t avoided =
        final_stats.generated_candidates - final_stats.oracle_tested -
        final_stats.routed_to_exhaustive;
    std::cout << "E03C2_DEVICE_FRONTIER status=PASS"
              << " gpu=\"" << properties.name << "\""
              << " ranges=" << device_ranges.size()
              << " generated=" << final_stats.generated_candidates
              << " completed=" << final_stats.completed_candidates
              << " oracle_tested=" << final_stats.oracle_tested
              << " avoided=" << avoided
              << " maximum_batch=" << final_stats.maximum_batch
              << " launches=" << final_stats.batch_launches
              << " fallback_ranges=" << final_stats.fallback_ranges
              << " terminal_fingerprint_fnv64=" << first_digest
              << " replays=2"
              << " mismatches=0 drops=0 duplicates=0"
              << " stale_rejected=1 malformed_factor_fallback=1"
              << " unavailable_certificate_fallback=1"
              << " factor_witnesses_host_validated=1"
              << " corpus_bytes=" << corpus_bytes.size()
              << " ledger_bytes=" << ledger_bytes.size() << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "E03C2_DEVICE_FRONTIER status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
