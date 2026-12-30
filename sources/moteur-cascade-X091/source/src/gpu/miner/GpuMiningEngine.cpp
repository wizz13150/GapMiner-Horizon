#include "GpuMiningEngine.h"

#include "GpuWorkAllocator.h"
#include "CertifiedEndpointPairContract.h"

#include "../GapcoinConsensusPrpValidator.h"
#include "../ExactHostPrpBatchValidator.h"
#include "../GapcoinGpuWorkFactory.h"
#include "../GapcoinTrunkPowValidGate.h"
#include "../GpuHitDispatcher.h"
#include "../GpuPipelineBridge.h"
#include "../plugin/v2/GpuExecutorLoader.h"
#include "../plugin/v2/GpuExecutorSession.h"
#include "../plugin/v2/GpuJobBuilder.h"

#include "../../PoWCore/src/PoWUtils.h"

#include <gmp.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace gapminer {
namespace gpu {
namespace miner {
namespace {

using plugin::v2::GpuExecutorCallStatus;
using plugin::v2::GpuExecutorLoader;
using plugin::v2::GpuExecutorSession;
using plugin::v2::GpuIndependentJobRequest;
using plugin::v2::GpuCrtJobRequest;
using plugin::v2::GpuCrtFrontierCandidateResult;
using plugin::v2::GpuCrtRowBatchResult;
using plugin::v2::GpuResultDisposition;
using plugin::v2::build_gpu_crt_job;
using plugin::v2::build_gpu_independent_job;

bool endpoint_first_host_trace_enabled() {
  const char *const value =
      std::getenv("GAPMINER_CRT_ENDPOINT_FIRST_TRACE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

void trace_endpoint_first_host(const char *stage) {
  if (endpoint_first_host_trace_enabled()) {
    std::cerr << "ENDPOINT_FIRST_HOST_TRACE stage=" << stage
              << std::endl;
  }
}

bool host_pinned_gmp630_runtime() {
#if __GNU_MP_VERSION == 6 && \
    __GNU_MP_VERSION_MINOR == 3 && \
    __GNU_MP_VERSION_PATCHLEVEL == 0 && \
    GMP_LIMB_BITS == 64 && \
    GMP_NAIL_BITS == 0
  return gmp_version != nullptr &&
         std::strcmp(gmp_version, "6.3.0") == 0;
#else
  return false;
#endif
}

template <typename T>
void append_scalar_le(std::vector<std::uint8_t> *bytes, T value) {
  for (std::size_t index = 0; index < sizeof(T); ++index) {
    bytes->push_back(static_cast<std::uint8_t>(
        (value >> (index * 8u)) & static_cast<T>(0xffu)));
  }
}

GpuTemplateFingerprint fingerprint_for(BlockHeader *header) {
  if (header == nullptr)
    throw std::invalid_argument("GPU template is null");
  GpuTemplateFingerprint fingerprint;
  fingerprint.identity_bytes.reserve(
      sizeof(header->version) +
      sizeof(header->hash_prev_block) +
      sizeof(header->hash_merkle_root) +
      sizeof(header->time) +
      sizeof(header->difficulty) +
      sizeof(header->target) +
      sizeof(header->shift));
  append_scalar_le(&fingerprint.identity_bytes, header->version);
  fingerprint.identity_bytes.insert(
      fingerprint.identity_bytes.end(),
      header->hash_prev_block,
      header->hash_prev_block + sizeof(header->hash_prev_block));
  fingerprint.identity_bytes.insert(
      fingerprint.identity_bytes.end(),
      header->hash_merkle_root,
      header->hash_merkle_root + sizeof(header->hash_merkle_root));
  append_scalar_le(&fingerprint.identity_bytes, header->time);
  append_scalar_le(&fingerprint.identity_bytes, header->difficulty);
  append_scalar_le(&fingerprint.identity_bytes, header->target);
  append_scalar_le(&fingerprint.identity_bytes, header->shift);
  fingerprint.exact_target = header->target;
  return fingerprint;
}

std::string uuid_string(const std::uint8_t uuid[16]) {
  bool any = false;
  std::ostringstream stream;
  stream << std::hex << std::setfill('0');
  for (std::size_t index = 0; index < 16u; ++index) {
    any = any || uuid[index] != 0u;
    stream << std::setw(2) << static_cast<unsigned>(uuid[index]);
  }
  if (!any)
    throw std::invalid_argument("GPU device returned an empty UUID");
  return stream.str();
}

std::string bounded_string(const char *text, std::size_t capacity) {
  const void *terminator = std::memchr(text, '\0', capacity);
  if (terminator == nullptr)
    throw std::invalid_argument(
        "GPU device returned an unterminated name");
  return std::string(text);
}

LittleEndianWords words_for_u64(std::uint64_t value) {
  LittleEndianWords words;
  words.push_back(static_cast<std::uint32_t>(value));
  const std::uint32_t high = static_cast<std::uint32_t>(value >> 32u);
  if (high != 0u)
    words.push_back(high);
  return words;
}

LittleEndianWords export_words(mpz_srcptr value) {
  if (mpz_sgn(value) < 0)
    throw std::invalid_argument("cannot export a negative GPU integer");
  LittleEndianWords words(
      GM_GPU_V2_MAX_CANDIDATE_WORDS, 0u);
  std::size_t written = 0u;
  mpz_export(words.data(), &written, -1, sizeof(std::uint32_t), 0, 0,
             value);
  if (written == 0u)
    written = 1u;
  if (written > words.size())
    throw std::overflow_error("GPU integer exceeds ABI-v2 capacity");
  words.resize(written);
  return words;
}

void import_words(mpz_t value, const LittleEndianWords &words) {
  mpz_import(value, words.size(), -1, sizeof(std::uint32_t), 0, 0,
             words.data());
}

void validate_crt_geometry(const GpuCrtGeometry &geometry,
                           std::uint16_t shift) {
  if (geometry.modulus.empty() || geometry.offset.empty() ||
      geometry.interval_size == 0u ||
      geometry.candidate_offsets.empty())
    throw std::invalid_argument("GPU-CRT geometry is incomplete");
  if (!std::is_sorted(geometry.candidate_offsets.begin(),
                      geometry.candidate_offsets.end()) ||
      std::adjacent_find(geometry.candidate_offsets.begin(),
                         geometry.candidate_offsets.end()) !=
          geometry.candidate_offsets.end())
    throw std::invalid_argument(
        "GPU-CRT candidate offsets must be sorted and unique");
  for (std::uint32_t offset : geometry.candidate_offsets) {
    if (offset >= geometry.interval_size)
      throw std::invalid_argument(
          "GPU-CRT candidate offset lies outside its interval");
  }

  mpz_t modulus;
  mpz_t offset;
  mpz_init(modulus);
  mpz_init(offset);
  import_words(modulus, geometry.modulus);
  import_words(offset, geometry.offset);
  const bool valid =
      mpz_sgn(modulus) > 0 && mpz_even_p(modulus) != 0 &&
      mpz_sgn(offset) >= 0 && mpz_even_p(offset) != 0 &&
      mpz_cmp(offset, modulus) < 0 &&
      mpz_sizeinbase(modulus, 2) < shift;
  mpz_clear(offset);
  mpz_clear(modulus);
  if (!valid)
    throw std::invalid_argument(
        "GPU-CRT primorial/offset geometry is incompatible with shift");
}

struct CrtCandidatePlan {
  std::uint32_t candidate_offset = 0u;
  LittleEndianWords adder;
  LittleEndianWords start;
  std::uint32_t scan_begin = 0u;
  std::uint32_t scan_end = 0u;
};

/*
 * Reusable exact geometry for one immutable GpuWork/CRT pair.
 *
 * The former helper rebuilt nine mpz values, divided the shifted hash by the
 * modulus and evaluated fixed-point log2 for every GPU-positive START.  With
 * two devices those thousands of short-lived GMP allocations also contended
 * on the process allocator.  A row batch changes only hazard_index and the
 * candidate offset: keep the expensive invariant basis and GMP limbs alive
 * for the complete authenticated batch.
 */
class CrtCandidatePlanBuilder {
 public:
  CrtCandidatePlanBuilder(
      const GpuWork &work,
      const GpuCrtGeometry &geometry)
      : target_(effective_search_target_q48(work)) {
    mpz_inits(hash_, shifted_, modulus_, offset_, row_base_, row_,
              hazard_, start_, adder_, window_end_, nullptr);
    mpz_import(hash_, work.header_hash_words_le.size(), -1,
               sizeof(std::uint32_t), 0, 0,
               work.header_hash_words_le.data());
    mpz_mul_2exp(shifted_, hash_, work.shift);
    import_words(modulus_, geometry.modulus);
    import_words(offset_, geometry.offset);

    /* Match the exact ABI-v2 base used by GpuJobBuilder, the result adapter,
     * and the CUDA verifier.  A different origin corrupts row identity. */
    mpz_fdiv_q(row_base_, shifted_, modulus_);
    mpz_add_ui(row_base_, row_base_, 1u);
    mpz_mul(row_base_, row_base_, modulus_);
    mpz_add(row_base_, row_base_, offset_);

    mpz_set_ui(window_end_, 1u);
    mpz_mul_2exp(window_end_, window_end_, work.shift);
    mpz_add(window_end_, window_end_, shifted_);

    /*
     * target_size() is monotone in START.  If its exact integer value agrees
     * immediately above the shifted hash and at the exclusive window end,
     * it is identical for every representable adder in between.  Current
     * Gapcoin work has an approximately 256-bit relative separation between
     * those bounds, so this normally replaces every per-candidate logarithm
     * by one cached integer.  An exotic geometry crossing a target-size step
     * fails safely to the canonical per-START calculation.
     */
    mpz_add_ui(start_, shifted_, 1u);
    const std::uint64_t lower_target_size =
        utils_.target_size(start_, target_);
    const std::uint64_t upper_target_size =
        utils_.target_size(window_end_, target_);
    target_size_is_constant_ =
        lower_target_size == upper_target_size;
    constant_target_size_ = lower_target_size;
  }

  ~CrtCandidatePlanBuilder() {
    mpz_clears(window_end_, adder_, start_, hazard_, row_, row_base_,
               offset_, modulus_, shifted_, hash_, nullptr);
  }

  CrtCandidatePlanBuilder(const CrtCandidatePlanBuilder &) = delete;
  CrtCandidatePlanBuilder &operator=(
      const CrtCandidatePlanBuilder &) = delete;

  bool build(std::uint64_t hazard_index,
             std::uint32_t candidate_offset,
             CrtCandidatePlan *plan) {
    if (plan == nullptr)
      throw std::invalid_argument("GPU-CRT candidate plan output is null");
    mpz_set(row_, row_base_);
    mpz_import(hazard_, 1u, -1, sizeof(hazard_index), 0, 0,
               &hazard_index);
    mpz_addmul(row_, modulus_, hazard_);
    mpz_add_ui(start_, row_, candidate_offset);
    mpz_sub(adder_, start_, shifted_);

    bool valid =
        mpz_sgn(adder_) >= 0 && mpz_cmp(start_, window_end_) < 0;
    std::uint64_t target_size = 0u;
    if (valid) {
      target_size = target_size_is_constant_
                        ? constant_target_size_
                        : utils_.target_size(start_, target_);
    /*
     * Prime gaps above 2 have even length.  The consensus difficulty adds a
     * deterministic fractional refinement spanning the interval between two
     * adjacent even gap lengths, so a raw target_size of 2k+1 can still be
     * met by a gap of length 2k.  PoWCore's historical sieve consequently
     * rounds this value down to an even minimum.  Scanning through the raw
     * odd value would classify the valid endpoint at distance 2k as an
     * interior blocker and silently lose that PoW.
     *
     * scan_end is half-open: an endpoint exactly minimum_gap away belongs to
     * the authoritative PoW gate, never to the blocker set.
     */
    const std::uint64_t minimum_gap =
        target_size & ~UINT64_C(1);
    const std::uint64_t begin =
        static_cast<std::uint64_t>(candidate_offset) + 1u;
    const std::uint64_t end =
        static_cast<std::uint64_t>(candidate_offset) + minimum_gap;
    valid = minimum_gap > 1u &&
            end <= (std::numeric_limits<std::uint32_t>::max)();
    if (valid) {
      mpz_add_ui(row_, start_, minimum_gap);
      valid = mpz_cmp(row_, window_end_) <= 0;
      if (valid) {
        plan->candidate_offset = candidate_offset;
        plan->adder = export_words(adder_);
        plan->start = export_words(start_);
        plan->scan_begin = static_cast<std::uint32_t>(begin);
        plan->scan_end = static_cast<std::uint32_t>(end);
      }
    }
  }
    return valid;
  }

  bool build_empty_row_candidate(
      std::uint64_t hazard_index,
      LittleEndianWords *adder) {
    if (adder == nullptr)
      throw std::invalid_argument(
          "GPU-CRT empty-row adder output is null");

    /* Reconstruct the exact even origin used by historical ChineseSieve. */
    mpz_set(row_, row_base_);
    mpz_import(hazard_, 1u, -1, sizeof(hazard_index), 0, 0,
               &hazard_index);
    mpz_addmul(row_, modulus_, hazard_);
    if (mpz_even_p(row_) == 0)
      throw std::logic_error(
          "GPU-CRT row origin is not even");

#if __GNU_MP_VERSION > 6 || \
    (__GNU_MP_VERSION == 6 && __GNU_MP_VERSION_MINOR >= 3)
    /*
     * GMP 6.3's strict predecessor operation is the exact endpoint operation
     * required by the consensus path.  Confirm with the same 25-round predicate used by the
     * wallet-facing path; if a future implementation returns a candidate
     * rejected by that predicate, continue strictly below it.
     */
    mpz_set(hazard_, row_);
    for (;;) {
      if (mpz_prevprime(start_, hazard_) == 0)
        return false;
      if (mpz_probab_prime_p(start_, 25) > 0)
        break;
      mpz_set(hazard_, start_);
    }
#else
#error "GPU-CRT empty-row reconstruction requires GMP 6.3 or newer"
#endif

    mpz_sub(adder_, start_, shifted_);
    if (mpz_sgn(adder_) < 0 || mpz_cmp(start_, window_end_) >= 0)
      return false;
    *adder = export_words(adder_);
    return !adder->empty();
  }

  bool build_certified_endpoint_candidate(
      std::uint64_t hazard_index,
      const CertifiedEndpointPairGeometry &geometry,
      LittleEndianWords *adder) {
    if (adder == nullptr)
      throw std::invalid_argument(
          "GPU-CRT certified endpoint adder output is null");
    mpz_set(row_, row_base_);
    mpz_import(hazard_, 1u, -1, sizeof(hazard_index), 0, 0,
               &hazard_index);
    mpz_addmul(row_, modulus_, hazard_);
    mpz_add_ui(start_, row_, geometry.left_offset);
    if (mpz_even_p(start_) != 0)
      throw std::logic_error(
          "GPU-CRT certified left endpoint is not odd");
    const std::uint64_t target_size = target_size_is_constant_
        ? constant_target_size_
        : utils_.target_size(start_, target_);
    if (!certified_endpoint_pair_target_eligible(
            geometry.gap, target_size)) {
      return false;
    }
    mpz_add_ui(row_, start_, geometry.gap);
    if (mpz_cmp(row_, window_end_) >= 0)
      return false;
    mpz_sub(adder_, start_, shifted_);
    if (mpz_sgn(adder_) < 0)
      return false;
    *adder = export_words(adder_);
    return !adder->empty();
  }

 private:
  PoWUtils utils_;
  std::uint64_t target_ = 0u;
  bool target_size_is_constant_ = false;
  std::uint64_t constant_target_size_ = 0u;
  mpz_t hash_;
  mpz_t shifted_;
  mpz_t modulus_;
  mpz_t offset_;
  mpz_t row_base_;
  mpz_t row_;
  mpz_t hazard_;
  mpz_t start_;
  mpz_t adder_;
  mpz_t window_end_;
};

bool build_crt_candidate_plan(
    const GpuWork &work,
    const GpuCrtGeometry &geometry,
    std::uint64_t hazard_index,
    std::uint32_t candidate_offset,
    CrtCandidatePlan *plan) {
  CrtCandidatePlanBuilder builder(work, geometry);
  return builder.build(hazard_index, candidate_offset, plan);
}

struct CrtRowPlan {
  std::uint64_t hazard_index = 0u;
  std::uint32_t candidate_offset = 0u;
};

struct CrtRowBatchPlan {
  CrtRowBatchPlan() = default;
  CrtRowBatchPlan(const CrtRowBatchPlan &) = delete;
  CrtRowBatchPlan &operator=(const CrtRowBatchPlan &) = delete;
  CrtRowBatchPlan(CrtRowBatchPlan &&) = default;
  CrtRowBatchPlan &operator=(CrtRowBatchPlan &&) = default;

  /*
   * This view always points at DeviceWorker::options_.crt_geometry.  A plan is
   * owned by one bounded executor lane and cannot outlive its DeviceWorker.
   * Template rotation changes work, never options.
   */
  const GpuCrtGeometry *geometry = nullptr;
  std::uint64_t first_hazard_index = 0u;
  std::uint32_t scan_begin = 0u;
  std::uint32_t scan_end = 0u;
  bool certified_endpoint_pairs = false;
  bool anchored_endpoint_fallback = false;
  bool single_anchor_dynamic_tail = false;
  bool rotating_anchor_dynamic_tail = false;
  CertifiedEndpointPairGeometry endpoint_geometry;
  std::vector<CrtRowPlan> rows;
};

constexpr std::uint32_t kQualifiedRotatingAnchorRanks = 761u;

std::uint64_t mix_rotating_anchor_block(std::uint64_t value) {
  value += UINT64_C(0x9e3779b97f4a7c15);
  value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31u);
}

std::uint32_t rotating_anchor_rank(std::uint64_t hazard_index) {
  const std::uint64_t block =
      hazard_index / kQualifiedRotatingAnchorRanks;
  const std::uint32_t slot = static_cast<std::uint32_t>(
      hazard_index % kQualifiedRotatingAnchorRanks);
  const std::uint64_t mixed = mix_rotating_anchor_block(block);
  /* 761 is prime: every multiplier in [1,760] is a permutation. */
  const std::uint32_t multiplier =
      1u + static_cast<std::uint32_t>(
               mixed % (kQualifiedRotatingAnchorRanks - 1u));
  const std::uint32_t translation = static_cast<std::uint32_t>(
      (mixed >> 32u) % kQualifiedRotatingAnchorRanks);
  return static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(multiplier) * slot + translation) %
      kQualifiedRotatingAnchorRanks);
}

void crt_common_scan_range(
    const GpuWork &work,
    const GpuCrtGeometry &geometry,
    std::uint32_t *scan_begin,
    std::uint32_t *scan_end) {
  if (scan_begin == nullptr || scan_end == nullptr ||
      geometry.candidate_offsets.empty()) {
    throw std::invalid_argument("GPU-CRT common scan output is invalid");
  }
  mpz_t hash;
  mpz_t row;
  mpz_t modulus;
  mpz_t offset;
  mpz_inits(hash, row, modulus, offset, nullptr);
  mpz_import(hash,
             work.header_hash_words_le.size(),
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             work.header_hash_words_le.data());
  mpz_mul_2exp(hash, hash, work.shift);
  import_words(modulus, geometry.modulus);
  import_words(offset, geometry.offset);
  mpz_fdiv_q(row, hash, modulus);
  mpz_add_ui(row, row, 1u);
  mpz_mul(row, row, modulus);
  mpz_add(row, row, offset);
  PoWUtils utils;
  const std::uint64_t target_size =
      utils.target_size(row, effective_search_target_q48(work));
  mpz_clears(offset, modulus, row, hash, nullptr);
  if (target_size >
      (std::numeric_limits<std::uint64_t>::max)() - 7u) {
    throw std::runtime_error(
        "GPU-CRT target size overflows historical eight-position bound");
  }
  const std::uint64_t bounded_target =
      ((target_size + 7u) / 8u) * 8u;
  const char *const lookahead_mode =
      std::getenv("GAPMINER_CRT_LOOKAHEAD");
  const bool lookahead = lookahead_mode != nullptr &&
      std::strcmp(lookahead_mode, "1") == 0;
  if (lookahead &&
      (bounded_target >
           (std::numeric_limits<std::uint64_t>::max)() / 2u ||
       bounded_target * 2u > geometry.interval_size)) {
    throw std::runtime_error(
        "GPU-CRT lookahead needs a full second target-width halo");
  }
  const std::uint64_t end = lookahead
      ? bounded_target * 2u
      : (std::min<std::uint64_t>)(
            bounded_target, geometry.interval_size);
  const std::uint64_t begin = 1u;
  if (end <= begin ||
      end > (std::numeric_limits<std::uint32_t>::max)() ||
      end - begin > GM_GPU_V2_MAX_CRT_SCAN_SPAN) {
    throw std::runtime_error(
        "GPU-CRT historical core exceeds the bounded executor geometry");
  }
  *scan_begin = static_cast<std::uint32_t>(begin);
  *scan_end = static_cast<std::uint32_t>(end);
}

std::uint32_t crt_common_rows_that_fit(
    const GpuWork &work,
    const GpuCrtGeometry &geometry,
    std::uint64_t first_hazard_index,
    std::uint32_t maximum_rows,
    std::uint32_t scan_end) {
  if (maximum_rows == 0u)
    return 0u;
  std::uint32_t overflow_bounded_rows = maximum_rows;
  const std::uint64_t hazards_after_first =
      (std::numeric_limits<std::uint64_t>::max)() -
      first_hazard_index;
  if (hazards_after_first <
      static_cast<std::uint64_t>(maximum_rows - 1u)) {
    /* The branch implies hazards_after_first < maximum_rows <= 256. */
    overflow_bounded_rows =
        static_cast<std::uint32_t>(hazards_after_first + 1u);
  }

  mpz_t hash;
  mpz_t shifted;
  mpz_t modulus;
  mpz_t offset;
  mpz_t row;
  mpz_t hazard;
  mpz_t limit;
  mpz_t remaining_rows;
  mpz_inits(hash, shifted, modulus, offset, row, hazard, limit,
            remaining_rows, nullptr);
  mpz_import(hash, work.header_hash_words_le.size(), -1,
             sizeof(std::uint32_t), 0, 0,
             work.header_hash_words_le.data());
  mpz_mul_2exp(shifted, hash, work.shift);
  import_words(modulus, geometry.modulus);
  import_words(offset, geometry.offset);
  mpz_fdiv_q(row, shifted, modulus);
  mpz_add_ui(row, row, 1u);
  mpz_mul(row, row, modulus);
  mpz_add(row, row, offset);
  mpz_import(hazard, 1u, -1, sizeof(first_hazard_index), 0, 0,
             &first_hazard_index);
  mpz_addmul(row, modulus, hazard);
  mpz_add_ui(row, row, scan_end);
  mpz_set_ui(limit, 1u);
  mpz_mul_2exp(limit, limit, work.shift);
  mpz_add(limit, limit, shifted);
  std::uint32_t rows = 0u;
  if (mpz_cmp(row, limit) <= 0) {
    /*
     * Every next CRT row adds exactly one modulus.  Derive the complete
     * bounded batch capacity with one GMP quotient instead of rebuilding
     * row geometry for each candidate offset (or even for each row).
     */
    mpz_sub(remaining_rows, limit, row);
    mpz_fdiv_q(remaining_rows, remaining_rows, modulus);
    mpz_add_ui(remaining_rows, remaining_rows, 1u);
    rows = overflow_bounded_rows;
    if (mpz_cmp_ui(remaining_rows, rows) < 0)
      rows = static_cast<std::uint32_t>(mpz_get_ui(remaining_rows));
  }
  mpz_clears(remaining_rows, limit, hazard, row, offset, modulus,
             shifted, hash, nullptr);
  return rows;
}

bool build_crt_row_batch_plan(
    const GpuWork &work,
    const GpuCrtGeometry &geometry,
    std::uint64_t first_hazard_index,
    std::uint32_t maximum_rows,
    bool certified_endpoint_pairs,
    bool anchored_endpoint_fallback,
    bool single_anchor_dynamic_tail,
    bool rotating_anchor_dynamic_tail,
    CrtRowBatchPlan *batch) {
  if (batch == nullptr || maximum_rows == 0u)
    throw std::invalid_argument("GPU-CRT row batch request is empty");
  batch->geometry = &geometry;
  batch->first_hazard_index = first_hazard_index;
  batch->certified_endpoint_pairs = false;
  batch->anchored_endpoint_fallback = false;
  batch->single_anchor_dynamic_tail = false;
  batch->rotating_anchor_dynamic_tail = false;
  batch->endpoint_geometry = CertifiedEndpointPairGeometry{};
  batch->rows.clear();
  if (certified_endpoint_pairs) {
    bool valid_geometry = false;
    if (single_anchor_dynamic_tail) {
      if (!anchored_endpoint_fallback ||
          geometry.candidate_offsets.empty()) {
        throw std::logic_error(
            "GPU-CRT single-anchor dynamic tail requires an anchored CRT "
            "survivor domain");
      }
      CrtCandidatePlanBuilder candidate_builder(work, geometry);
      CrtCandidatePlan dynamic_tail;
      const std::uint32_t left = geometry.candidate_offsets.front();
      const std::uint32_t selected = rotating_anchor_dynamic_tail
          ? geometry.candidate_offsets.back()
          : left;
      valid_geometry = candidate_builder.build(
          first_hazard_index, selected, &dynamic_tail);
      if (!valid_geometry) {
        /*
         * The final CRT row in this nonce may not have enough room for the
         * complete target tail.  This is ordinary domain exhaustion: return
         * an empty plan so the worker rotates the nonce instead of poisoning
         * the device with a geometry error.
         */
        return false;
      }
      if (valid_geometry) {
        if (dynamic_tail.candidate_offset != selected ||
            dynamic_tail.scan_begin != selected + 1u ||
            dynamic_tail.scan_end <= selected) {
          throw std::logic_error(
              "GPU-CRT dynamic tail lost its canonical START geometry");
        }
        batch->endpoint_geometry.left_offset = left;
        batch->endpoint_geometry.right_offset = dynamic_tail.scan_end;
        batch->endpoint_geometry.gap = dynamic_tail.scan_end - left;
        valid_geometry =
            batch->endpoint_geometry.gap > 2u &&
            (batch->endpoint_geometry.gap & 1u) == 0u;
      }
    } else {
      valid_geometry = anchored_endpoint_fallback
          ? anchored_endpoint_fallback_geometry(
                geometry.candidate_offsets,
                geometry.interval_size,
                &batch->endpoint_geometry)
          : certified_endpoint_pair_geometry(
                geometry.candidate_offsets,
                geometry.interval_size,
                &batch->endpoint_geometry);
    }
    if (!valid_geometry) {
      throw std::logic_error(
          anchored_endpoint_fallback
              ? "GPU-CRT anchored endpoint lane lost its exact fallback geometry"
              : "GPU-CRT certified endpoint lane lost its two-survivor certificate");
    }
    batch->scan_begin = batch->endpoint_geometry.left_offset;
    if (batch->endpoint_geometry.right_offset ==
        (std::numeric_limits<std::uint32_t>::max)()) {
      throw std::overflow_error(
          "GPU-CRT certified endpoint scan range overflow");
    }
    batch->scan_end = batch->endpoint_geometry.right_offset + 1u;
    batch->certified_endpoint_pairs = true;
    batch->anchored_endpoint_fallback = anchored_endpoint_fallback;
    batch->single_anchor_dynamic_tail = single_anchor_dynamic_tail;
    batch->rotating_anchor_dynamic_tail = rotating_anchor_dynamic_tail;
  } else {
    crt_common_scan_range(
        work, geometry, &batch->scan_begin, &batch->scan_end);
  }
  const std::uint32_t rows = crt_common_rows_that_fit(
      work,
      geometry,
      first_hazard_index,
      maximum_rows,
      batch->scan_end);
  std::uint32_t eligible_rows = rows;
  if (batch->certified_endpoint_pairs) {
    CrtCandidatePlanBuilder candidate_builder(work, geometry);
    while (eligible_rows != 0u) {
      LittleEndianWords ignored;
      const std::uint64_t hazard =
          first_hazard_index + eligible_rows - 1u;
      if (batch->rotating_anchor_dynamic_tail) {
        CrtCandidatePlan selected;
        const std::uint32_t rank = rotating_anchor_rank(hazard);
        if (candidate_builder.build(
                hazard, geometry.candidate_offsets[rank], &selected) &&
            selected.scan_end <= batch->endpoint_geometry.right_offset) {
          break;
        }
      } else if (candidate_builder.build_certified_endpoint_candidate(
                     hazard, batch->endpoint_geometry, &ignored)) {
        break;
      }
      --eligible_rows;
    }
  }
  batch->rows.reserve(eligible_rows);
  for (std::uint32_t local_row = 0u; local_row < eligible_rows; ++local_row) {
    CrtRowPlan row;
    row.hazard_index = first_hazard_index + local_row;
    row.candidate_offset = batch->rotating_anchor_dynamic_tail
        ? geometry.candidate_offsets[
              rotating_anchor_rank(row.hazard_index)]
        : batch->endpoint_geometry.left_offset;
    batch->rows.push_back(std::move(row));
  }
  return !batch->rows.empty();
}

bool hash_is_consensus_256_bit(BlockHeader *header) {
  mpz_t hash;
  mpz_init(hash);
  header->get_hash(hash);
  const bool valid = mpz_sizeinbase(hash, 2) == 256u;
  mpz_clear(hash);
  return valid;
}

std::uint64_t exact_window_stride(
    const GpuWork &work,
    const GpuMiningEngineOptions &options) {
  mpz_t start;
  mpz_init(start);
  mpz_import(start,
             work.header_hash_words_le.size(),
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             work.header_hash_words_le.data());
  mpz_mul_2exp(start, start, work.shift);
  PoWUtils utils;
  const std::uint64_t exact =
      utils.target_size(start, effective_search_target_q48(work));
  mpz_clear(start);
  if (exact == 0u)
    throw std::runtime_error(
        "PoWUtils::target_size returned zero for GPU work");
  if (options.target_size_safety_margin >
      (std::numeric_limits<std::uint64_t>::max)() - exact) {
    throw std::overflow_error(
        "GPU target-size safety margin overflow");
  }
  const std::uint64_t stride =
      exact + options.target_size_safety_margin;
  if (stride > options.maximum_window_stride) {
    throw std::runtime_error(
        "exact target_size plus safety margin exceeds the "
        "configured GPU window cap");
  }
  return stride;
}

std::uint32_t expanded_output_budget(
    std::uint32_t current,
    std::uint32_t maximum) {
  if (current >= maximum)
    return maximum;
  const std::uint32_t increment = (std::max)(1u, current);
  return increment > maximum - current
             ? maximum
             : current + increment;
}

/*
 * One row scan is deliberately shared by every selected START in that row.
 * Their tails overlap heavily, so the same authenticated base-2 survivor can
 * reach the exact GMP gate many times.  Cache the authoritative verdict only
 * for the lifetime of one row batch; no probabilistic decision is weakened or
 * promoted, and a new batch/template starts with an empty cache.
 */
class BatchCachingPrpValidator final : public GapcoinPrpValidator {
 public:
  explicit BatchCachingPrpValidator(
      const GapcoinPrpValidator &authoritative)
      : authoritative_(authoritative) {}

  bool passes_gapcoin_prp_gate(
      const LittleEndianWords &value) const override {
    if (!enabled_)
      return authoritative_.passes_gapcoin_prp_gate(value);
    const auto found = verdicts_.find(value);
    if (found != verdicts_.end())
      return found->second;
    const bool verdict =
        authoritative_.passes_gapcoin_prp_gate(value);
    verdicts_.emplace(value, verdict);
    return verdict;
  }

  void reset(bool enabled) {
    verdicts_.clear();
    enabled_ = enabled;
  }

  void preload(const LittleEndianWords &value, bool verdict) {
    if (!enabled_)
      throw std::logic_error("cannot preload a disabled PRP batch cache");
    const std::pair<std::map<LittleEndianWords, bool>::iterator, bool>
        inserted = verdicts_.insert(std::make_pair(value, verdict));
    if (!inserted.second && inserted.first->second != verdict) {
      throw std::logic_error(
          "conflicting exact verdicts in one GPU-CRT row batch");
    }
  }

 private:
  const GapcoinPrpValidator &authoritative_;
  bool enabled_ = false;
  mutable std::map<LittleEndianWords, bool> verdicts_;
};

struct SharedControl {
  mutable std::mutex mutex;
  std::condition_variable cv;
  std::mutex dispatch_mutex;
  bool stop_requested = false;
  bool running = false;
  std::uint64_t template_serial = 0;
  std::unique_ptr<BlockHeader> template_header;
  std::string last_error;
};

class DeviceWorker {
 public:
  DeviceWorker(
      GpuMinerDevice device,
      std::string allocation_key,
      const gm_gpu_api_v2 *api,
      bool synthetic_plugin,
      const GpuMiningEngineOptions &options,
      GpuWorkAllocator *allocator,
      GpuRuntimeMetrics *physical_metrics,
      SharedControl *control,
      const GapcoinPrpValidator *prp_gate,
      bool use_exact_host_prp_batch,
      std::size_t exact_host_prp_worker_threads,
      const TrunkPowValidGate *pow_gate,
      GpuHitDispatcher *dispatcher)
      : device_(std::move(device)),
        allocation_key_(std::move(allocation_key)),
        api_(api),
        synthetic_plugin_(synthetic_plugin),
        allow_synthetic_plugin_(options.allow_synthetic_test_plugin),
        options_(options),
        allocator_(allocator),
        physical_metrics_(physical_metrics),
        control_(control),
        prp_cache_(*prp_gate),
        backend_(prp_cache_,
                 *pow_gate,
                 options.crt_trust_authenticated_gpu_prp_filter),
        bridge_(&backend_),
        session_(api,
                 &bridge_,
                 synthetic_plugin,
                 options.allow_synthetic_test_plugin),
         dispatcher_(dispatcher) {
    state_.device = device_;
    state_.candidate_budget = options.initial_candidate_budget;
    if (use_exact_host_prp_batch &&
        options.mode == GpuMiningMode::kGpuCrt) {
      ExactHostPrpBatchValidator::Options batch_options;
      batch_options.worker_threads = exact_host_prp_worker_threads;
      const std::size_t candidates =
          options.crt_geometry.candidate_offsets.size();
      if (candidates != 0u &&
          options.crt_rows_per_batch >
              (std::numeric_limits<std::size_t>::max)() /
                  candidates / 2u) {
        throw std::overflow_error(
            "GPU-CRT exact host PRP batch bound overflow");
      }
      batch_options.maximum_values_per_batch =
          (std::max<std::size_t>)(
              65536u,
              static_cast<std::size_t>(options.crt_rows_per_batch) *
                  candidates * 2u);
      exact_prp_batch_.reset(
          new ExactHostPrpBatchValidator(batch_options));
    }
  }

  bool open(std::uint64_t plugin_capabilities,
            std::string *error) {
    trace_endpoint_first_host("device_open_begin");
    std::uint64_t required =
        GM_GPU_CAP_EXECUTOR |
        GM_GPU_CAP_CANCELLATION |
        GM_GPU_CAP_COUNTERS;
    if ((plugin_capabilities & GM_GPU_CAP_SYNTHETIC_TEST) != 0u)
      required |= GM_GPU_CAP_SYNTHETIC_TEST;
    if (options_.mode == GpuMiningMode::kGpuCrt)
      required |= GM_GPU_CAP_GPU_CRT;
    if (options_.scientific_search_target_q48 != 0u)
      required |= GM_GPU_CAP_SEARCH_TARGET_Q48;
    const bool crt_row_batches_available =
        options_.mode == GpuMiningMode::kGpuCrt &&
        (plugin_capabilities &
         GM_GPU_CAP_GPU_CRT_ROW_BATCH) != 0u &&
        (device_.capabilities &
         GM_GPU_CAP_GPU_CRT_ROW_BATCH) != 0u;
    if (crt_row_batches_available)
      required |= GM_GPU_CAP_GPU_CRT_ROW_BATCH;
    const char *const enable_certified_endpoint_pairs =
        std::getenv("GAPMINER_GPU_CRT_CERTIFIED_ENDPOINT_PAIRS");
    const bool crt_certified_endpoint_pairs_requested =
        enable_certified_endpoint_pairs != nullptr &&
        std::strcmp(enable_certified_endpoint_pairs, "1") == 0;
    const char *const enable_anchored_endpoint_fallback =
        std::getenv("GAPMINER_GPU_CRT_ANCHORED_ENDPOINT_FALLBACK");
    const bool crt_anchored_endpoint_fallback_requested =
        enable_anchored_endpoint_fallback != nullptr &&
        std::strcmp(enable_anchored_endpoint_fallback, "1") == 0;
    const char *const enable_single_anchor_dynamic_tail =
        std::getenv("GAPMINER_CRT_SINGLE_ANCHOR_DYNAMIC_TAIL");
    const bool crt_single_anchor_dynamic_tail_requested =
        enable_single_anchor_dynamic_tail != nullptr &&
        std::strcmp(enable_single_anchor_dynamic_tail, "1") == 0;
    const char *const enable_rotating_anchor_dynamic_tail =
        std::getenv("GAPMINER_CRT_ROTATING_ANCHOR_DYNAMIC_TAIL");
    const bool crt_rotating_anchor_dynamic_tail_requested =
        enable_rotating_anchor_dynamic_tail != nullptr &&
        std::strcmp(enable_rotating_anchor_dynamic_tail, "1") == 0;
    if (crt_single_anchor_dynamic_tail_requested &&
        !crt_anchored_endpoint_fallback_requested) {
      if (error != nullptr) {
        *error = "single-anchor dynamic tail requires anchored endpoint "
                 "fallback semantics";
      }
      return false;
    }
    if (crt_rotating_anchor_dynamic_tail_requested &&
        (!crt_single_anchor_dynamic_tail_requested ||
         options_.crt_geometry.candidate_offsets.size() !=
             kQualifiedRotatingAnchorRanks)) {
      if (error != nullptr) {
        *error = "rotating dynamic tail requires the qualified 761-rank "
                 "single-anchor domain";
      }
      return false;
    }
    const char *const enable_sparse_rank_queue =
        std::getenv("GAPMINER_CRT_SPARSE_RANK_QUEUE");
    const bool crt_sparse_rank_queue_requested =
        enable_sparse_rank_queue != nullptr &&
        std::strcmp(enable_sparse_rank_queue, "1") == 0;
    CertifiedEndpointPairGeometry certified_endpoint_geometry;
    const bool crt_endpoint_certificate_present =
        crt_single_anchor_dynamic_tail_requested
            ? !options_.crt_geometry.candidate_offsets.empty() &&
                  (options_.crt_geometry.candidate_offsets.front() & 1u) != 0u
            : crt_anchored_endpoint_fallback_requested
                ? anchored_endpoint_fallback_geometry(
                      options_.crt_geometry.candidate_offsets,
                      options_.crt_geometry.interval_size,
                      &certified_endpoint_geometry)
                : certified_endpoint_pair_geometry(
                      options_.crt_geometry.candidate_offsets,
                      options_.crt_geometry.interval_size,
                      &certified_endpoint_geometry);
    /*
     * An opt-in without a complete two-survivor certificate remains on the
     * historical exhaustive row path.  In particular, the current
     * 761-survivor ChineseSet can never enter the endpoint lane merely because
     * the environment switch was set.
     */
    const bool crt_certified_endpoint_pairs_available =
        crt_row_batches_available &&
        crt_certified_endpoint_pairs_requested &&
        (!crt_anchored_endpoint_fallback_requested ||
         crt_sparse_rank_queue_requested) &&
        crt_endpoint_certificate_present &&
        (plugin_capabilities &
         GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u &&
        (device_.capabilities &
         GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u;
    /*
     * Endpoint modes are explicit experimental contracts, not best-effort
     * tuning hints.  Falling back here previously made a rotating-anchor
     * canary indistinguishable from the legacy exhaustive lane.  Fail closed
     * so an E2E run can never claim to measure a mode that was not selected.
     */
    if (crt_certified_endpoint_pairs_requested &&
        !crt_certified_endpoint_pairs_available) {
      if (error != nullptr) {
        *error = "certified endpoint mode requested but unavailable: "
                 "row_batch/certificate/plugin/device contract incomplete";
      }
      return false;
    }
    if (crt_certified_endpoint_pairs_available)
      required |= GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS;
    const char *const enable_frontier_candidates =
        std::getenv("GAPMINER_GPU_CRT_FRONTIER_CANDIDATES");
    const bool crt_frontier_candidates_requested =
        enable_frontier_candidates != nullptr &&
        std::strcmp(enable_frontier_candidates, "1") == 0;
    const bool crt_frontier_candidates_available =
        crt_row_batches_available &&
        !crt_certified_endpoint_pairs_available &&
        crt_frontier_candidates_requested &&
        (plugin_capabilities &
         GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS) != 0u &&
        (device_.capabilities &
         GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS) != 0u;
    if (crt_frontier_candidates_requested &&
        !crt_frontier_candidates_available) {
      if (error != nullptr) {
        *error = "CRT frontier-candidate mode requested but unavailable: "
                 "row-batch/plugin/device contract incomplete or "
                 "incompatible with certified endpoint mode";
      }
      return false;
    }
    if (crt_frontier_candidates_available) {
      required |= GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS;
    }
    /*
     * Qualification hook: keep the descriptor/reference wire path reachable
     * with the same host binary while the compact row-decision path is being
     * differentially validated.  Production remains automatic by default.
     */
    const char *const disable_empty_row_decisions =
        std::getenv("GAPMINER_GPU_CRT_DISABLE_EMPTY_ROW_DECISIONS");
    const bool allow_empty_row_decisions =
        disable_empty_row_decisions == nullptr ||
        std::strcmp(disable_empty_row_decisions, "1") != 0;
    const bool crt_empty_row_decisions_available =
        crt_row_batches_available &&
        !crt_certified_endpoint_pairs_available &&
        !crt_frontier_candidates_available &&
        allow_empty_row_decisions &&
        (plugin_capabilities &
         GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS) != 0u &&
        (device_.capabilities &
         GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS) != 0u;
    if (crt_empty_row_decisions_available)
      required |= GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS;
    const bool crt_gmp630_prp_available =
        options_.mode == GpuMiningMode::kGpuCrt &&
        !crt_certified_endpoint_pairs_available &&
        !crt_frontier_candidates_available &&
        !crt_empty_row_decisions_available &&
        !options_.crt_trust_authenticated_gpu_prp_filter &&
        host_pinned_gmp630_runtime() &&
        (plugin_capabilities &
         GM_GPU_CAP_GPU_CRT_GMP630_PRP) != 0u &&
        (device_.capabilities &
         GM_GPU_CAP_GPU_CRT_GMP630_PRP) != 0u;
    if (crt_gmp630_prp_available)
      required |= GM_GPU_CAP_GPU_CRT_GMP630_PRP;
    const bool crt_compact_observations_available =
        crt_row_batches_available &&
        !crt_certified_endpoint_pairs_available &&
        !crt_frontier_candidates_available &&
        !crt_empty_row_decisions_available &&
        !crt_gmp630_prp_available &&
        (plugin_capabilities &
         GM_GPU_CAP_GPU_CRT_COMPACT_OBSERVATIONS) != 0u &&
        (device_.capabilities &
         GM_GPU_CAP_GPU_CRT_COMPACT_OBSERVATIONS) != 0u;
    if (crt_compact_observations_available) {
      required |= GM_GPU_CAP_GPU_CRT_COMPACT_OBSERVATIONS;
    }
    if (!session_.open(device_.device_index,
                       options_.mode,
                       required,
                       error)) {
      return false;
    }
    trace_endpoint_first_host("primary_session_opened");
    use_crt_row_batches_ = crt_row_batches_available;
    use_crt_certified_endpoint_pairs_ =
        crt_certified_endpoint_pairs_available;
    use_crt_anchored_endpoint_fallback_ =
        crt_certified_endpoint_pairs_available &&
        crt_anchored_endpoint_fallback_requested;
    use_crt_single_anchor_dynamic_tail_ =
        crt_certified_endpoint_pairs_available &&
        crt_single_anchor_dynamic_tail_requested;
    use_crt_rotating_anchor_dynamic_tail_ =
        use_crt_single_anchor_dynamic_tail_ &&
        crt_rotating_anchor_dynamic_tail_requested;
    if (crt_certified_endpoint_pairs_requested) {
      std::cerr
          << "ENDPOINT_FIRST_HOST_MODE row_batches="
          << (use_crt_row_batches_ ? 1 : 0)
          << " certified_endpoint_pairs="
          << (use_crt_certified_endpoint_pairs_ ? 1 : 0)
          << " anchored_endpoint_fallback="
          << (use_crt_anchored_endpoint_fallback_ ? 1 : 0)
          << " single_anchor_dynamic_tail="
          << (use_crt_single_anchor_dynamic_tail_ ? 1 : 0)
          << " rotating_anchor_dynamic_tail="
          << (use_crt_rotating_anchor_dynamic_tail_ ? 1 : 0)
          << std::endl;
      std::fprintf(stderr,
                   "ENDPOINT_FIRST_HOST_BATCH crt_rows_per_batch=%u\n",
                   static_cast<unsigned>(options_.crt_rows_per_batch));
      std::fflush(stderr);
    }
    use_crt_frontier_candidates_ =
        crt_frontier_candidates_available;
    use_crt_empty_row_decisions_ =
        crt_empty_row_decisions_available;
    use_crt_gmp630_prp_ = crt_gmp630_prp_available;
    use_crt_compact_observations_ =
        crt_compact_observations_available;
    if (use_crt_row_batches_) {
      crt_lanes_.push_back(std::unique_ptr<CrtExecutorLane>(
          new CrtExecutorLane(0u, &session_)));
      for (std::uint32_t lane_index = 1u;
           lane_index < options_.crt_inflight_contexts;
           ++lane_index) {
        std::unique_ptr<GpuExecutorSession> extra_session(
            new GpuExecutorSession(
                api_,
                &bridge_,
                synthetic_plugin_,
                allow_synthetic_plugin_));
        if (!extra_session->open(
                device_.device_index,
                GpuMiningMode::kGpuCrt,
                required | GM_GPU_CAP_GPU_CRT_ROW_BATCH,
                error)) {
          return false;
        }
        GpuExecutorSession *const session_pointer = extra_session.get();
        crt_extra_sessions_.push_back(std::move(extra_session));
        crt_lanes_.push_back(std::unique_ptr<CrtExecutorLane>(
            new CrtExecutorLane(lane_index, session_pointer)));
      }
      std::lock_guard<std::mutex> lock(state_mutex_);
      state_.crt_pipeline_capacity =
          static_cast<std::uint32_t>(crt_lanes_.size());
    }
    observe_metrics();
    trace_endpoint_first_host("device_open_end");
    return true;
  }

  void start() {
    trace_endpoint_first_host("device_start");
    start_crt_lane_threads();
    thread_ = std::thread(&DeviceWorker::run, this);
  }

  void notify_stop() {
    control_->cv.notify_all();
  }

  void join() {
    if (thread_.joinable())
      thread_.join();
    stop_crt_lane_threads();
  }

  bool close(std::string *error) {
    if (error == nullptr)
      return false;
    error->clear();
    bool closed = true;
    for (std::size_t index = crt_extra_sessions_.size();
         index != 0u;
         --index) {
      std::string lane_error;
      if (!crt_extra_sessions_[index - 1u]->close(&lane_error)) {
        closed = false;
        if (error->empty())
          *error = lane_error;
      }
    }
    std::string primary_error;
    if (!session_.close(&primary_error)) {
      closed = false;
      if (error->empty())
        *error = primary_error;
    }
    return closed;
  }

  GpuMinerDeviceState state() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    GpuMinerDeviceState snapshot = state_;
    account_crt_scheduler_time_locked(
        std::chrono::steady_clock::now(), &snapshot);
    return snapshot;
  }

 private:
  enum class CrtRowBatchRunDisposition {
    kCompleted,
    kStoppedOrStale,
    kSplitRequired
  };

  struct CrtCompletedSlice {
    CrtRowBatchPlan plan;
    GpuCrtRowBatchResult result;
    std::uint32_t candidate_budget = 0u;
  };

  struct CrtLaneTask {
    std::uint64_t sequence = 0u;
    GpuWork work;
    std::uint64_t template_serial = 0u;
    CrtRowBatchPlan plan;
  };

  struct CrtLaneCompletion {
    std::uint64_t sequence = 0u;
    bool stopped_or_stale = false;
    std::string error;
    std::vector<CrtCompletedSlice> slices;
    gm_gpu_counters_v2 counters = {};
    bool has_counters = false;
  };

  struct CrtExecutorLane {
    CrtExecutorLane(std::size_t lane_index,
                    GpuExecutorSession *lane_session)
        : index(lane_index), session(lane_session) {}

    std::size_t index;
    GpuExecutorSession *session;
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false;
    bool task_ready = false;
    bool executing = false;
    bool completion_ready = false;
    CrtLaneTask task;
    CrtLaneCompletion completion;
    std::thread thread;
  };

  bool stop_requested() const {
    std::lock_guard<std::mutex> lock(control_->mutex);
    return control_->stop_requested;
  }

  bool serial_changed(std::uint64_t serial) const {
    std::lock_guard<std::mutex> lock(control_->mutex);
    return control_->stop_requested ||
           control_->template_serial != serial;
  }

  std::unique_ptr<BlockHeader> wait_for_template(
      std::uint64_t *serial) {
    std::unique_lock<std::mutex> lock(control_->mutex);
    control_->cv.wait(lock, [&]() {
      return control_->stop_requested ||
             (control_->template_header.get() != nullptr &&
              control_->template_serial != *serial);
    });
    if (control_->stop_requested)
      return std::unique_ptr<BlockHeader>();
    *serial = control_->template_serial;
    return std::unique_ptr<BlockHeader>(
        control_->template_header->clone());
  }

  void wait_poll_interval() {
    std::unique_lock<std::mutex> lock(control_->mutex);
    control_->cv.wait_for(
        lock,
        options_.idle_poll_interval,
        [&]() { return control_->stop_requested; });
  }

  static std::uint64_t elapsed_nanoseconds(
      std::chrono::steady_clock::time_point begin,
      std::chrono::steady_clock::time_point end) {
    if (end <= begin)
      return 0u;
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            end - begin).count());
  }

  void account_crt_scheduler_time_locked(
      std::chrono::steady_clock::time_point now,
      GpuMinerDeviceState *destination) const {
    if (!crt_pipeline_active_ || destination == nullptr)
      return;
    const std::uint64_t elapsed =
        elapsed_nanoseconds(crt_metric_last_transition_, now);
    if (crt_active_executors_ != 0u) {
      destination->crt_executor_busy_nanoseconds += elapsed;
    } else if (state_.crt_host_backlog_batches != 0u) {
      destination->crt_executor_idle_host_backpressure_nanoseconds +=
          elapsed;
    } else {
      destination->crt_executor_idle_submission_gap_nanoseconds +=
          elapsed;
    }
  }

  void transition_crt_scheduler_locked(
      std::chrono::steady_clock::time_point now) {
    account_crt_scheduler_time_locked(now, &state_);
    crt_metric_last_transition_ = now;
  }

  void begin_crt_pipeline_metrics() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const std::chrono::steady_clock::time_point now =
        std::chrono::steady_clock::now();
    crt_pipeline_active_ = true;
    crt_active_executors_ = 0u;
    crt_metric_last_transition_ = now;
    state_.crt_executor_queue_depth = 0u;
    state_.crt_host_backlog_batches = 0u;
  }

  void end_crt_pipeline_metrics() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const std::chrono::steady_clock::time_point now =
        std::chrono::steady_clock::now();
    transition_crt_scheduler_locked(now);
    crt_pipeline_active_ = false;
    crt_metric_last_transition_ = now;
  }

  void crt_task_assigned() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    transition_crt_scheduler_locked(std::chrono::steady_clock::now());
    ++state_.crt_executor_queue_depth;
    state_.crt_executor_queue_depth_peak = (std::max)(
        state_.crt_executor_queue_depth_peak,
        state_.crt_executor_queue_depth);
  }

  void crt_task_started() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    transition_crt_scheduler_locked(std::chrono::steady_clock::now());
    ++crt_active_executors_;
  }

  void crt_task_finished() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    transition_crt_scheduler_locked(std::chrono::steady_clock::now());
    if (crt_active_executors_ != 0u)
      --crt_active_executors_;
    if (state_.crt_executor_queue_depth != 0u)
      --state_.crt_executor_queue_depth;
    ++state_.crt_host_backlog_batches;
    state_.crt_host_backlog_batches_peak = (std::max)(
        state_.crt_host_backlog_batches_peak,
        state_.crt_host_backlog_batches);
  }

  void crt_host_completion_consumed() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    transition_crt_scheduler_locked(std::chrono::steady_clock::now());
    if (state_.crt_host_backlog_batches != 0u)
      --state_.crt_host_backlog_batches;
  }

  void record_cancellation_drain_timeout() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    ++state_.cancellation_drain_timeouts;
  }

  void record_error(const std::string &error) {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      ++state_.worker_errors;
    }
    std::lock_guard<std::mutex> lock(control_->mutex);
    if (control_->last_error.empty())
      control_->last_error = error;
  }

  static std::uint64_t sum_counter(std::uint64_t left,
                                   std::uint64_t right) {
    if (right > (std::numeric_limits<std::uint64_t>::max)() - left)
      throw std::overflow_error("GPU lane counter aggregation overflow");
    return left + right;
  }

  static void add_lane_counters(
      gm_gpu_counters_v2 *aggregate,
      const gm_gpu_counters_v2 &lane) {
    aggregate->active_generation = (std::max)(
        aggregate->active_generation, lane.active_generation);
#define GM_ADD_LANE_COUNTER(field) \
    aggregate->field = sum_counter(aggregate->field, lane.field)
    GM_ADD_LANE_COUNTER(jobs_submitted);
    GM_ADD_LANE_COUNTER(jobs_cancelled);
    GM_ADD_LANE_COUNTER(crt_hazards_dispatched);
    GM_ADD_LANE_COUNTER(crt_ranges_completed);
    GM_ADD_LANE_COUNTER(sieve_positions_tested);
    GM_ADD_LANE_COUNTER(fermat_base2_tests);
    GM_ADD_LANE_COUNTER(fermat_base2_positive);
    GM_ADD_LANE_COUNTER(candidate_records_emitted);
    GM_ADD_LANE_COUNTER(blocker_records_emitted);
    GM_ADD_LANE_COUNTER(stale_results_observed);
    GM_ADD_LANE_COUNTER(stale_jobs_rejected);
    GM_ADD_LANE_COUNTER(output_full_events);
    GM_ADD_LANE_COUNTER(result_chunks_emitted);
    GM_ADD_LANE_COUNTER(terminal_results_emitted);
    GM_ADD_LANE_COUNTER(backend_errors);
#undef GM_ADD_LANE_COUNTER
  }

  void observe_metrics() {
    gm_gpu_counters_v2 counters = {};
    counters.struct_size = sizeof(counters);
    counters.abi_version = GM_GPU_ABI_V2;
    std::string error;
    if (use_crt_row_batches_) {
      for (std::size_t index = 0u; index < crt_lanes_.size(); ++index) {
        gm_gpu_counters_v2 lane = {};
        if (!crt_lanes_[index]->session->get_counters(&lane, &error)) {
          if (!error.empty())
            record_error(error);
          return;
        }
        add_lane_counters(&counters, lane);
      }
    } else if (!session_.get_counters(&counters, &error)) {
      if (!error.empty())
        record_error(error);
      return;
    }
    try {
      physical_metrics_->observe(
          allocation_key_,
          device_.cuda_ordinal,
          counters,
          GpuRuntimeMetrics::Clock::now());
    } catch (const std::exception &exception) {
      record_error(exception.what());
    }
  }

  void add_host_gate_delta() {
    const GpuPhysicalCounters current = backend_.counters();
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      state_.crt_cpu_start_prp_tests =
          current.cpu_start_prp_tests;
      state_.crt_cpu_blocker_prp_tests =
          current.cpu_blocker_prp_tests;
      state_.crt_gpu_filter_starts =
          current.gpu_filter_accepted_starts;
      state_.crt_gpu_filter_blockers =
          current.gpu_filter_accepted_blockers;
      state_.crt_gpu_validated_starts =
          current.gpu_validated_starts;
      state_.crt_gpu_validated_blockers =
          current.gpu_validated_blockers;
    }
    if (current.pow_valid_calls < previous_backend_counters_.pow_valid_calls ||
        current.pow_valid_accepts <
            previous_backend_counters_.pow_valid_accepts) {
      previous_backend_counters_ = current;
      return;
    }
    GpuHostGateDelta delta;
    delta.host_pow_evaluation_attempts =
        current.pow_valid_calls -
        previous_backend_counters_.pow_valid_calls;
    delta.target_eligible_pow_pre_stale =
        current.pow_valid_accepts -
        previous_backend_counters_.pow_valid_accepts;
    physical_metrics_->add_host_gate_delta(delta);
    previous_backend_counters_ = current;
  }

  bool cancel_active(std::uint64_t generation) {
    if (generation == 0u)
      return true;
    if (exact_prp_batch_)
      exact_prp_batch_->cancel_generation(generation);
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      ++state_.cancellations_requested;
    }
    const std::uint64_t cancellation_id = ++last_cancellation_id_;
    if (use_crt_row_batches_) {
      bridge_.cancel_generation(generation);
      const std::chrono::steady_clock::time_point deadline =
          std::chrono::steady_clock::now() +
          options_.cancellation_drain_timeout;
      std::string last_cancel_error;
      std::vector<bool> cancellation_accepted(
          crt_lanes_.size(), false);
      bool deadline_recorded = false;
      bool completion_failed = false;
      for (;;) {
        bool any_pending = false;
        bool idle_state_inconsistent = false;
        for (std::size_t index = 0u;
             index < crt_lanes_.size();
             ++index) {
          CrtExecutorLane *const lane = crt_lanes_[index].get();
          bool executing = false;
          {
            std::lock_guard<std::mutex> lock(lane->mutex);
            executing = lane->executing;
          }
          if (executing && !cancellation_accepted[index]) {
            gm_gpu_context_state_v2 lane_state;
            std::string lane_error;
            const bool state_available =
                lane->session->get_state(&lane_state, &lane_error);
            const bool published_generation =
                state_available &&
                lane_state.active_generation == generation &&
                (lane_state.outstanding_jobs != 0u ||
                 lane_state.result_ready != 0u);
            if (!state_available && !lane_error.empty())
              last_cancel_error = lane_error;
            lane_error.clear();
            if (published_generation &&
                lane->session->cancel_generation(
                    generation, cancellation_id, &lane_error)) {
              cancellation_accepted[index] = true;
            } else if (published_generation && !lane_error.empty()) {
              /*
               * A lane can cross published -> terminal between the state
               * snapshot and cancellation.  Treat E_NO_RESULT as a transient
               * race; the lane completion remains the drain authority.
               */
              last_cancel_error = lane_error;
            }
          }

          CrtLaneCompletion completion;
          if (take_crt_lane_completion(lane, &completion)) {
            crt_host_completion_consumed();
            if (!completion.error.empty()) {
              record_error(completion.error);
              completion_failed = true;
            }
          }
          if (crt_lane_pending(lane))
            any_pending = true;
        }
        if (!any_pending) {
          bool all_idle = true;
          bool state_query_failed = false;
          for (std::size_t index = 0u;
               index < crt_lanes_.size();
               ++index) {
            gm_gpu_context_state_v2 context_state;
            std::string state_error;
            if (!crt_lanes_[index]->session->get_state(
                    &context_state, &state_error)) {
              state_query_failed = true;
              all_idle = false;
              if (!state_error.empty())
                last_cancel_error = state_error;
            } else if (context_state.is_idle == 0u ||
                context_state.outstanding_jobs != 0u) {
              all_idle = false;
            }
          }
          if (all_idle)
            return !completion_failed;
          if (state_query_failed) {
            record_error(
                last_cancel_error.empty()
                    ? "GPU-CRT lane state failed after terminal drain"
                    : last_cancel_error);
            return false;
          }
          idle_state_inconsistent = true;
        }
        if (!deadline_recorded &&
            std::chrono::steady_clock::now() >= deadline) {
          record_cancellation_drain_timeout();
          deadline_recorded = true;
        }
        if (deadline_recorded && idle_state_inconsistent) {
          record_error(
              "GPU-CRT context remained non-idle after lane drain");
          return false;
        }
        std::unique_lock<std::mutex> lock(crt_completion_mutex_);
        crt_completion_cv_.wait_for(lock, options_.idle_poll_interval);
      }
    }

    std::string error;
    if (!session_.cancel_generation(
            generation, cancellation_id, &error)) {
      record_error(error.empty()
                       ? "GPU generation cancellation failed"
                       : error);
    }
    bridge_.cancel_generation(generation);

    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() +
        options_.cancellation_drain_timeout;
    bool deadline_recorded = false;
    for (;;) {
      gm_gpu_context_state_v2 context_state;
      error.clear();
      if (session_.get_state(&context_state, &error) &&
          context_state.is_idle != 0u &&
          context_state.outstanding_jobs == 0u) {
        return true;
      }
      GpuResultDisposition disposition =
          GpuResultDisposition::kBackendError;
      const GpuExecutorCallStatus status =
          session_.poll_once_status(&disposition, &error);
      if (status == GpuExecutorCallStatus::kOk &&
          (disposition == GpuResultDisposition::kCancelled ||
           disposition == GpuResultDisposition::kStale)) {
        if (disposition == GpuResultDisposition::kStale) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++state_.stale_results_discarded;
        }
        return true;
      }
      if (status == GpuExecutorCallStatus::kCancelled ||
          status == GpuExecutorCallStatus::kStaleGeneration)
        return true;
      if (status == GpuExecutorCallStatus::kError &&
          !error.empty()) {
        record_error(error);
        return false;
      }
      if (!deadline_recorded &&
          std::chrono::steady_clock::now() >= deadline) {
        record_cancellation_drain_timeout();
        deadline_recorded = true;
      }
      /* stop_requested must not turn cancellation drain into a CPU spin. */
      std::unique_lock<std::mutex> lock(crt_completion_mutex_);
      crt_completion_cv_.wait_for(lock, options_.idle_poll_interval);
    }
  }

  bool choose_consensus_hash(
      BlockHeader *header,
      GpuWorkAllocation *allocation,
      GpuWork *work) {
    while (allocation->allocated()) {
      header->nonce = allocation->nonce;
      if (hash_is_consensus_256_bit(header)) {
        *work = make_gpu_work(
            header,
            allocation->generation,
            device_.device_index,
            options_.mode,
            options_.scientific_search_target_q48);
        return true;
      }
      *allocation =
          allocator_->rotate_nonce(allocation_key_);
    }
    record_error("GPU nonce space exhausted before a 256-bit hash");
    return false;
  }

  bool dispatch_hits_if_current(
      const GpuWork &work,
      std::uint64_t template_serial) {
    std::vector<GpuHit> hits = bridge_.drain_hits();
    if (hits.empty())
      return true;
    std::lock_guard<std::mutex> dispatch_lock(
        control_->dispatch_mutex);
    if (serial_changed(template_serial)) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      state_.stale_results_discarded += hits.size();
      return false;
    }
    for (std::size_t index = 0; index < hits.size(); ++index) {
      const GpuHitDispatchResult dispatched =
          dispatcher_->dispatch(work, hits[index]);
      if (dispatched.status == GpuHitDispatchStatus::kDispatched) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        ++state_.hits_dispatched;
      } else if (
          dispatched.status ==
          GpuHitDispatchStatus::kStaleOrForeign) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        ++state_.stale_results_discarded;
      } else {
        record_error("GPU backend emitted a malformed hit");
      }
    }
    return true;
  }

  bool run_round(
      const GpuWork &work,
      std::uint64_t template_serial,
      std::uint64_t stride) {
    GpuRoundAllocation round =
        allocator_->next_round(allocation_key_);
    GpuIndependentJobRequest request;
    request.client_round_id = round.round_id;
    request.canonical_adder = LittleEndianWords(1u, 0u);
    request.window_stride = words_for_u64(stride);
    request.cancellable = true;

    std::uint32_t budget;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      budget = state_.candidate_budget;
    }
    std::uint32_t maximum_budget_output_full_retries = 0u;

    for (;;) {
      if (serial_changed(template_serial))
        return false;
      request.candidate_budget = budget;
      const gm_gpu_job_v2 job =
          build_gpu_independent_job(work, request);
      std::string error;
      const GpuExecutorCallStatus submit_status =
          session_.submit_job_status(job, &error);
      if (submit_status ==
          GpuExecutorCallStatus::kOutputFull) {
        /*
         * requested_candidate_budget is the maximum number of output
         * records the host accepts for this otherwise identical round.
         * OUTPUT_FULL therefore requires more capacity, never less.
         */
        const std::uint32_t next = expanded_output_budget(
            budget, options_.maximum_candidate_budget);
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++state_.output_full_retries;
          state_.candidate_budget = next;
        }
        if (next == budget) {
          /*
           * Exact retry still matters at the maximum: OUTPUT_FULL may be
           * transient or may describe the just-rejected attempt.  Bound the
           * unchanged retry so a broken plugin cannot create a hot loop.
           */
          if (++maximum_budget_output_full_retries > 1u) {
            record_error(
                "GPU OUTPUT_FULL persisted after an exact "
                "maximum-budget retry");
            return false;
          }
        } else {
          maximum_budget_output_full_retries = 0u;
        }
        budget = next;
        /*
         * ABI v2 forbids reusing a rejected client_round_id.  The CUDA
         * executor leaves the independent hazard origin uncommitted on
         * OUTPUT_FULL, so retry the same work/range with a fresh round id
         * and the larger output capacity.
         */
        round = allocator_->next_round(allocation_key_);
        request.client_round_id = round.round_id;
        continue;
      }
      if (submit_status == GpuExecutorCallStatus::kBusy) {
        wait_poll_interval();
        continue;
      }
      if (submit_status != GpuExecutorCallStatus::kOk) {
        if (submit_status ==
                GpuExecutorCallStatus::kStaleGeneration ||
            submit_status == GpuExecutorCallStatus::kCancelled) {
          return false;
        }
        record_error(error.empty()
                         ? "GPU job submission failed"
                         : error);
        return false;
      }
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        ++state_.jobs_submitted;
      }

      for (;;) {
        if (serial_changed(template_serial))
          return false;
        GpuResultDisposition disposition =
            GpuResultDisposition::kBackendError;
        error.clear();
        const GpuExecutorCallStatus poll_status =
            session_.poll_once_status(&disposition, &error);
        if (poll_status == GpuExecutorCallStatus::kNoResult ||
            poll_status == GpuExecutorCallStatus::kBusy) {
          wait_poll_interval();
          continue;
        }
        if (poll_status ==
            GpuExecutorCallStatus::kOutputFull) {
          const std::uint32_t next = expanded_output_budget(
              budget, options_.maximum_candidate_budget);
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            ++state_.output_full_retries;
            state_.candidate_budget = next;
          }
          if (next == budget) {
            if (++maximum_budget_output_full_retries > 1u) {
              record_error(
                  "GPU poll OUTPUT_FULL persisted after an exact "
                  "maximum-budget retry");
              return false;
            }
          } else {
            maximum_budget_output_full_retries = 0u;
          }
          budget = next;
          round = allocator_->next_round(allocation_key_);
          request.client_round_id = round.round_id;
          break;
        }
        if (poll_status != GpuExecutorCallStatus::kOk) {
          if (poll_status ==
                  GpuExecutorCallStatus::kStaleGeneration ||
              poll_status ==
                  GpuExecutorCallStatus::kCancelled) {
            return false;
          }
          record_error(error.empty()
                           ? "GPU result polling failed"
                           : error);
          return false;
        }

        if (disposition == GpuResultDisposition::kChunkBuffered)
          continue;
        if (disposition == GpuResultDisposition::kStale) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++state_.stale_results_discarded;
          return false;
        }
        if (disposition == GpuResultDisposition::kCancelled)
          return false;
        if (disposition == GpuResultDisposition::kBackendError) {
          record_error("GPU plugin reported a backend error");
          return false;
        }
        if (disposition == GpuResultDisposition::kRoundForwarded) {
          add_host_gate_delta();
          observe_metrics();
          if (!dispatch_hits_if_current(work, template_serial))
            return false;
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            ++state_.rounds_completed;
            state_.candidate_budget = budget;
          }
          return true;
        }
      }
      /*
       * Poll-side OUTPUT_FULL retries the same work/range with a new,
       * strictly increasing ABI round id.
       */
    }
  }

  bool run_crt_candidate(
      const GpuWork &work,
      std::uint64_t template_serial,
      std::uint64_t hazard_index,
      const CrtCandidatePlan &plan) {
    GpuPipelineStartContext start;
    start.generation = work.generation;
    start.device_index = work.device_index;
    start.hazard_index = hazard_index;
    start.nonce = work.nonce;
    start.adder = plan.adder;
    start.start = plan.start;
    if (!bridge_.begin_crt_hazard(
            start, plan.scan_begin, plan.scan_end)) {
      return true;
    }

    GpuCrtJobRequest request;
    request.round = bridge_.next_crt_round(
        hazard_index, plan.scan_end - plan.scan_begin);
    request.crt_modulus = options_.crt_geometry.modulus;
    request.crt_offset = options_.crt_geometry.offset;
    request.accept_gmp630_prp_blockers =
        use_crt_gmp630_prp_;
    request.cancellable = true;

    std::uint32_t budget;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      budget = state_.candidate_budget;
    }
    const std::uint32_t span =
        request.round.scan_end - request.round.scan_begin;
    budget = (std::min)(budget, span);
    std::uint32_t unchanged_output_full_retries = 0u;

    for (;;) {
      if (serial_changed(template_serial))
        return false;
      const GpuRoundAllocation round =
          allocator_->next_round(allocation_key_);
      request.client_round_id = round.round_id;
      request.candidate_budget = budget;
      const gm_gpu_job_v2 job =
          build_gpu_crt_job(work, request);
      std::string error;
      const GpuExecutorCallStatus submit_status =
          session_.submit_job_status(job, &error);
      if (submit_status == GpuExecutorCallStatus::kBusy) {
        wait_poll_interval();
        continue;
      }
      if (submit_status == GpuExecutorCallStatus::kOutputFull) {
        const std::uint32_t next =
            expanded_output_budget(budget, span);
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++state_.output_full_retries;
          state_.candidate_budget = next;
        }
        if (next == budget &&
            ++unchanged_output_full_retries > 1u) {
          record_error(
              "GPU-CRT OUTPUT_FULL persisted at the full scan span");
          return false;
        }
        budget = next;
        continue;
      }
      if (submit_status != GpuExecutorCallStatus::kOk) {
        if (submit_status == GpuExecutorCallStatus::kCancelled ||
            submit_status ==
                GpuExecutorCallStatus::kStaleGeneration)
          return false;
        record_error(error.empty()
                         ? "GPU-CRT job submission failed"
                         : error);
        return false;
      }
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        ++state_.jobs_submitted;
      }

      for (;;) {
        if (serial_changed(template_serial))
          return false;
        GpuResultDisposition disposition =
            GpuResultDisposition::kBackendError;
        error.clear();
        const GpuExecutorCallStatus poll_status =
            session_.poll_once_status(&disposition, &error);
        if (poll_status == GpuExecutorCallStatus::kNoResult ||
            poll_status == GpuExecutorCallStatus::kBusy) {
          wait_poll_interval();
          continue;
        }
        if (poll_status == GpuExecutorCallStatus::kOutputFull) {
          const std::uint32_t next =
              expanded_output_budget(budget, span);
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            ++state_.output_full_retries;
            state_.candidate_budget = next;
          }
          if (next == budget &&
              ++unchanged_output_full_retries > 1u) {
            record_error(
                "GPU-CRT poll OUTPUT_FULL persisted at the full "
                "scan span");
            return false;
          }
          budget = next;
          break;
        }
        if (poll_status != GpuExecutorCallStatus::kOk) {
          if (poll_status == GpuExecutorCallStatus::kCancelled ||
              poll_status ==
                  GpuExecutorCallStatus::kStaleGeneration)
            return false;
          record_error(error.empty()
                           ? "GPU-CRT result polling failed"
                           : error);
          return false;
        }
        if (disposition == GpuResultDisposition::kChunkBuffered)
          continue;
        if (disposition == GpuResultDisposition::kStale) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++state_.stale_results_discarded;
          return false;
        }
        if (disposition == GpuResultDisposition::kCancelled)
          return false;
        if (disposition == GpuResultDisposition::kBackendError) {
          record_error("GPU-CRT plugin reported a backend error");
          return false;
        }
        if (disposition == GpuResultDisposition::kRoundForwarded) {
          add_host_gate_delta();
          observe_metrics();
          if (!dispatch_hits_if_current(work, template_serial))
            return false;
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            ++state_.rounds_completed;
            state_.candidate_budget = budget;
          }
          return true;
        }
      }
      /* poll-side OUTPUT_FULL: retry identical CRT hazard with new id */
    }
  }

  bool forward_crt_row_batch_to_host_oracle(
      const GpuWork &work,
      std::uint64_t template_serial,
      const CrtRowBatchPlan &plan,
      const GpuCrtRowBatchResult &result,
      std::uint64_t *screened_offsets,
      std::uint64_t *materialized_plans) {
    if (screened_offsets == nullptr || materialized_plans == nullptr)
      throw std::invalid_argument("GPU-CRT lazy counters are null");
    *screened_offsets = 0u;
    *materialized_plans = 0u;
    if (plan.geometry == nullptr ||
        result.generation != work.generation ||
        result.device_index != work.device_index ||
        result.first_hazard_index != plan.first_hazard_index ||
        result.row_count != plan.rows.size() ||
        result.scan_begin != plan.scan_begin ||
        result.tested_end != plan.scan_end) {
      throw std::invalid_argument(
          "authenticated GPU-CRT row batch does not match its host plan");
    }
    if (serial_changed(template_serial))
      return false;
    prp_cache_.reset(true);
    CrtCandidatePlanBuilder candidate_plan_builder(
        work, *plan.geometry);

    const std::vector<std::uint32_t> &candidate_offsets =
        plan.geometry->candidate_offsets;
    const std::size_t no_observation =
        (std::numeric_limits<std::size_t>::max)();

    std::map<std::pair<std::uint64_t, std::uint32_t>,
             CrtCandidatePlan> prepared_candidates;

    /*
     * The legacy raw CUDA stream has already proved every reported value to
     * base 2.  Batch each selected START and its first in-window blocker.
     * The previous A/B established that every accepted START in this exact
     * geometry immediately queried one blocker, so this removes the observed
     * scalar tail without testing the remaining tail speculatively.  Exact
     * plans are retained for the authoritative pass below instead of being
     * reconstructed twice.
     */
    if (exact_prp_batch_) {
      std::vector<LittleEndianWords> exact_values;
      std::size_t validation_cursor = 0u;
      for (const CrtRowPlan &row : plan.rows) {
        if (serial_changed(template_serial))
          return false;
        const std::size_t row_begin = validation_cursor;
        std::uint32_t previous_offset = 0u;
        bool have_previous_offset = false;
        while (validation_cursor < result.blockers.size() &&
               result.blockers[validation_cursor].hazard_index ==
                   row.hazard_index) {
          const std::uint32_t blocker_offset =
              result.blockers[validation_cursor].blocker_offset;
          if (blocker_offset < plan.scan_begin ||
              blocker_offset >= plan.scan_end ||
              (have_previous_offset &&
               blocker_offset <= previous_offset)) {
            throw std::invalid_argument(
                "authenticated GPU-CRT row observations are not a strict "
                "in-range index");
          }
          previous_offset = blocker_offset;
          have_previous_offset = true;
          ++validation_cursor;
        }
        const std::size_t row_end = validation_cursor;
        std::size_t observation = row_begin;
        for (std::uint32_t candidate_offset : candidate_offsets) {
          while (observation < row_end &&
                 result.blockers[observation].blocker_offset <
                     candidate_offset) {
            ++observation;
          }
          if (observation < row_end &&
              result.blockers[observation].blocker_offset ==
                  candidate_offset) {
            CrtCandidatePlan candidate;
            if (!candidate_plan_builder.build(
                    row.hazard_index,
                    candidate_offset,
                    &candidate)) {
              throw std::logic_error(
                  "GPU-CRT common row admitted an invalid lazy candidate");
            }
            const GpuPipelinePrpBlockerContext &start_observation =
                result.blockers[observation];
            if (candidate.start != start_observation.blocker ||
                candidate.candidate_offset !=
                    start_observation.blocker_offset ||
                candidate.scan_begin != candidate.candidate_offset + 1u ||
                candidate.scan_begin <= plan.scan_begin ||
                candidate.scan_end > plan.scan_end ||
                candidate.scan_end <= candidate.scan_begin) {
              throw std::logic_error(
                  "GPU-CRT lazy candidate differs from authenticated row "
                  "geometry");
            }
            const std::pair<std::uint64_t, std::uint32_t> key(
                row.hazard_index, candidate_offset);
            if (!prepared_candidates.insert(
                    std::make_pair(key, candidate)).second) {
              throw std::logic_error(
                  "duplicate prepared GPU-CRT candidate identity");
            }
            if (!start_observation.gmp630_prp_validated)
              exact_values.push_back(start_observation.blocker);

            const std::size_t first_tail = observation + 1u;
            if (first_tail < row_end &&
                result.blockers[first_tail].blocker_offset <
                    candidate.scan_end &&
                !result.blockers[first_tail].gmp630_prp_validated) {
              exact_values.push_back(
                  result.blockers[first_tail].blocker);
            }
          }
        }
      }
      if (validation_cursor != result.blockers.size()) {
        throw std::invalid_argument(
            "authenticated GPU-CRT row batch contains a foreign trailing "
            "row");
      }
      const ExactHostPrpBatchValidator::BatchResult batch =
          exact_prp_batch_->validate(work.generation, exact_values);
      if (batch.status !=
              ExactHostPrpBatchValidator::Status::kComplete ||
          serial_changed(template_serial)) {
        return false;
      }
      if (batch.probable_prime_in_input_order.size() !=
          exact_values.size()) {
        throw std::logic_error(
            "exact host PRP batch returned an incomplete verdict set");
      }
      for (std::size_t index = 0u; index < exact_values.size(); ++index) {
        prp_cache_.preload(
            exact_values[index],
            batch.probable_prime_in_input_order[index] != 0u);
      }
    }

    std::vector<std::size_t> candidate_observations(
        candidate_offsets.size(), no_observation);
    std::size_t blocker_cursor = 0u;
    for (const CrtRowPlan &row : plan.rows) {
      if (serial_changed(template_serial))
        return false;
      const std::size_t row_begin = blocker_cursor;
      std::uint32_t previous_offset = 0u;
      bool have_previous_offset = false;
      while (blocker_cursor < result.blockers.size() &&
             result.blockers[blocker_cursor].hazard_index ==
                 row.hazard_index) {
        const std::uint32_t blocker_offset =
            result.blockers[blocker_cursor].blocker_offset;
        if (blocker_offset < plan.scan_begin ||
            blocker_offset >= plan.scan_end ||
            (have_previous_offset &&
             blocker_offset <= previous_offset)) {
          throw std::invalid_argument(
              "authenticated GPU-CRT row observations are not a strict "
              "in-range index");
        }
        previous_offset = blocker_offset;
        have_previous_offset = true;
        ++blocker_cursor;
      }
      const std::size_t row_end = blocker_cursor;
      std::fill(candidate_observations.begin(),
                candidate_observations.end(), no_observation);
      std::size_t observation = row_begin;
      for (std::size_t candidate_index = 0u;
           candidate_index < candidate_offsets.size();
           ++candidate_index) {
        const std::uint32_t candidate_offset =
            candidate_offsets[candidate_index];
        while (observation < row_end &&
               result.blockers[observation].blocker_offset <
                   candidate_offset) {
          ++observation;
        }
        if (observation < row_end &&
            result.blockers[observation].blocker_offset ==
                candidate_offset) {
          candidate_observations[candidate_index] = observation;
        }
      }

      const std::uint64_t offsets_in_row =
          static_cast<std::uint64_t>(candidate_offsets.size());
      if (offsets_in_row >
          (std::numeric_limits<std::uint64_t>::max)() -
              *screened_offsets) {
        throw std::overflow_error(
            "GPU-CRT screened-offset counter overflow");
      }
      *screened_offsets += offsets_in_row;
      for (std::size_t candidate_index = 0u;
           candidate_index < candidate_offsets.size();
           ++candidate_index) {
        /*
         * A prime START cannot be removed by the exact small-prime sieve and
         * must pass base-2 Fermat.  Absence is therefore a safe composite
         * rejection before the expensive host PRP gate.
         */
        const std::size_t start_observation_index =
            candidate_observations[candidate_index];
        if (start_observation_index == no_observation)
          continue;

        /*
         * Exact GMP state is constructed only now, after the GPU observation
         * index selected a START.  This is the production lazy boundary: the
         * other candidate offsets never allocate an adder/start plan.
         * The work and CRT geometry are immutable generation snapshots, so
         * exact construction must not hold SharedControl::mutex.  Holding
         * that process-wide lock here serialized every materialized START
         * across otherwise independent CUDA devices.  Row-boundary serial
         * checks above bound wasted stale work; dispatch_hits_if_current()
         * remains the publication/dispatch linearization authority and can
         * never submit a result from an obsolete template.
         */
        CrtCandidatePlan candidate;
        if (exact_prp_batch_) {
          const std::pair<std::uint64_t, std::uint32_t> key(
              row.hazard_index, candidate_offsets[candidate_index]);
          const auto prepared = prepared_candidates.find(key);
          if (prepared == prepared_candidates.end()) {
            throw std::logic_error(
                "prepared GPU-CRT candidate identity was lost");
          }
          candidate = prepared->second;
        } else {
          if (!candidate_plan_builder.build(
                  row.hazard_index,
                  candidate_offsets[candidate_index],
                  &candidate)) {
            throw std::logic_error(
                "GPU-CRT common row admitted an invalid lazy candidate");
          }
        }
        if (*materialized_plans ==
            (std::numeric_limits<std::uint64_t>::max)()) {
          throw std::overflow_error(
              "GPU-CRT materialized-plan counter overflow");
        }
        ++*materialized_plans;
        const GpuPipelinePrpBlockerContext &start_observation =
            result.blockers[start_observation_index];
        if (candidate.start != start_observation.blocker ||
            candidate.candidate_offset !=
                start_observation.blocker_offset ||
            candidate.scan_begin != candidate.candidate_offset + 1u ||
            candidate.scan_begin <= plan.scan_begin ||
            candidate.scan_end > plan.scan_end ||
            candidate.scan_end <= candidate.scan_begin) {
          throw std::logic_error(
              "GPU-CRT lazy candidate differs from authenticated row "
              "geometry");
        }

        GpuPipelineStartContext start;
        start.generation = work.generation;
        start.device_index = work.device_index;
        start.hazard_index = row.hazard_index;
        start.nonce = work.nonce;
        start.gmp630_prp_validated =
            start_observation.gmp630_prp_validated;
        start.adder = candidate.adder;
        start.start = candidate.start;
        if (!bridge_.begin_crt_hazard(
                start, candidate.scan_begin, candidate.scan_end)) {
          continue;
        }
        const GpuCrtRoundRequest round_request =
            bridge_.next_crt_round(
                row.hazard_index,
                candidate.scan_end - candidate.scan_begin);
        GpuPipelineRoundContext round;
        round.generation = round_request.generation;
        round.device_index = round_request.device_index;
        round.hazard_index = round_request.hazard_index;
        round.scan_begin = round_request.scan_begin;
        round.tested_end = round_request.scan_end;
        std::vector<GpuPipelinePrpBlockerContext> tail;
        const auto tail_begin =
            result.blockers.begin() + start_observation_index + 1u;
        const auto row_end_iterator =
            result.blockers.begin() + row_end;
        const auto tail_end = std::lower_bound(
            tail_begin,
            row_end_iterator,
            candidate.scan_end,
            [](const GpuPipelinePrpBlockerContext &blocker,
               std::uint32_t value) {
              return blocker.blocker_offset < value;
            });
        tail.assign(tail_begin, tail_end);
        const BackendDisposition disposition =
            bridge_.submit_crt_round(round, tail);
        if (disposition == BackendDisposition::kResumeGpu) {
          throw std::logic_error(
              "complete CRT row batch unexpectedly requested a GPU resume");
        }
      }
    }
    if (blocker_cursor != result.blockers.size()) {
      throw std::invalid_argument(
          "authenticated GPU-CRT row batch contains a foreign trailing row");
    }
    add_host_gate_delta();
    observe_metrics();
    return dispatch_hits_if_current(work, template_serial);
  }

  bool forward_historical_crt_row_batch_to_host_oracle(
      const GpuWork &work,
      std::uint64_t template_serial,
      const CrtRowBatchPlan &plan,
      const GpuCrtRowBatchResult &result,
      std::uint64_t *screened_offsets,
      std::uint64_t *materialized_plans,
      std::uint64_t *empty_rows_observed,
      std::uint64_t *empty_rows_forwarded) {
    if (screened_offsets == nullptr || materialized_plans == nullptr ||
        empty_rows_observed == nullptr || empty_rows_forwarded == nullptr) {
      throw std::invalid_argument(
          "GPU-CRT historical row counters are null");
    }
    *screened_offsets = 0u;
    *materialized_plans = 0u;
    *empty_rows_observed = 0u;
    *empty_rows_forwarded = 0u;
    if (plan.geometry == nullptr ||
        result.generation != work.generation ||
        result.device_index != work.device_index ||
        result.first_hazard_index != plan.first_hazard_index ||
        result.row_count != plan.rows.size() ||
        result.scan_begin != plan.scan_begin ||
        result.tested_end != plan.scan_end) {
      throw std::invalid_argument(
          "authenticated historical GPU-CRT row batch does not match its "
          "host plan");
    }
    if (serial_changed(template_serial))
      return false;

    CrtCandidatePlanBuilder candidate_builder(
        work, *plan.geometry);
    const bool decision_mode =
        result.empty_row_decisions_authenticated;
    const bool frontier_mode =
        result.frontier_candidates_authenticated;
    const bool endpoint_mode =
        result.certified_endpoint_pairs_authenticated;
    const std::size_t expected_decision_words =
        (result.row_count +
         GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
        GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    if ((decision_mode ? 1u : 0u) +
            (frontier_mode ? 1u : 0u) +
            (endpoint_mode ? 1u : 0u) >
        1u) {
      throw std::invalid_argument(
          "GPU-CRT row batch selected mutually exclusive result modes");
    }
    if (endpoint_mode) {
      if (!plan.certified_endpoint_pairs ||
          result.gmp630_prp_validated || !result.blockers.empty() ||
          !result.empty_row_words.empty() ||
          !result.frontier_candidates.empty() ||
          result.endpoint_pair_words.size() != expected_decision_words) {
        throw std::invalid_argument(
            "authenticated certified endpoint pairs have a foreign payload "
            "or host plan");
      }
    } else if (plan.certified_endpoint_pairs) {
      throw std::invalid_argument(
          "certified endpoint-pair host plan lost its authenticated marker");
    } else if (frontier_mode) {
      if (result.gmp630_prp_validated || !result.blockers.empty() ||
          !result.endpoint_pair_words.empty() ||
          result.empty_row_words.size() != expected_decision_words) {
        throw std::invalid_argument(
            "authenticated GPU-CRT frontier has a foreign payload");
      }
    } else if (decision_mode) {
      if (result.gmp630_prp_validated || !result.blockers.empty() ||
          !result.frontier_candidates.empty() ||
          !result.endpoint_pair_words.empty() ||
          result.empty_row_words.size() != expected_decision_words) {
        throw std::invalid_argument(
            "authenticated GPU-CRT row decisions have a foreign payload");
      }
    } else if (!result.empty_row_words.empty() ||
               !result.endpoint_pair_words.empty() ||
               !result.frontier_candidates.empty()) {
      throw std::invalid_argument(
          "GPU-CRT frontier payload lacks its authenticated result marker");
    }
    std::size_t blocker_cursor = 0u;
    std::size_t frontier_cursor = 0u;
    std::size_t local_row_index = 0u;
    if (endpoint_mode) {
      CertifiedEndpointPairGeometry authenticated_geometry;
      bool valid_geometry = false;
      if (plan.single_anchor_dynamic_tail) {
        valid_geometry = plan.anchored_endpoint_fallback &&
            !plan.geometry->candidate_offsets.empty() &&
            plan.endpoint_geometry.left_offset ==
                plan.geometry->candidate_offsets.front() &&
            plan.endpoint_geometry.right_offset >
                plan.endpoint_geometry.left_offset &&
            plan.endpoint_geometry.gap ==
                plan.endpoint_geometry.right_offset -
                    plan.endpoint_geometry.left_offset &&
            plan.endpoint_geometry.gap > 2u &&
            (plan.endpoint_geometry.gap & 1u) == 0u &&
            plan.scan_begin == plan.endpoint_geometry.left_offset &&
            plan.scan_end == plan.endpoint_geometry.right_offset + 1u;
        if (valid_geometry && plan.rotating_anchor_dynamic_tail) {
          CrtCandidatePlan maximum_tail;
          valid_geometry =
              plan.geometry->candidate_offsets.size() ==
                  kQualifiedRotatingAnchorRanks &&
              candidate_builder.build(
                  plan.first_hazard_index,
                  plan.geometry->candidate_offsets.back(),
                  &maximum_tail) &&
              maximum_tail.scan_end ==
                  plan.endpoint_geometry.right_offset;
        }
        authenticated_geometry = plan.endpoint_geometry;
      } else {
        valid_geometry = plan.anchored_endpoint_fallback
            ? anchored_endpoint_fallback_geometry(
                  plan.geometry->candidate_offsets,
                  plan.geometry->interval_size,
                  &authenticated_geometry)
            : certified_endpoint_pair_geometry(
                  plan.geometry->candidate_offsets,
                  plan.geometry->interval_size,
                  &authenticated_geometry);
      }
      if (!valid_geometry ||
          authenticated_geometry.left_offset !=
              plan.endpoint_geometry.left_offset ||
          authenticated_geometry.right_offset !=
              plan.endpoint_geometry.right_offset ||
          authenticated_geometry.gap != plan.endpoint_geometry.gap) {
        throw std::logic_error(
            "certified endpoint-pair geometry changed after planning");
      }
      for (const CrtRowPlan &row : plan.rows) {
        if (serial_changed(template_serial))
          return false;
        if (plan.rotating_anchor_dynamic_tail &&
            row.candidate_offset !=
                plan.geometry->candidate_offsets[
                    rotating_anchor_rank(row.hazard_index)]) {
          throw std::logic_error(
              "rotating CRT anchor changed after planning");
        }
        const std::uint64_t accounted_offsets =
            plan.rotating_anchor_dynamic_tail ? 1u : 2u;
        if (*screened_offsets >
            (std::numeric_limits<std::uint64_t>::max)() -
                accounted_offsets) {
          throw std::overflow_error(
              "GPU-CRT certified endpoint counter overflow");
        }
        *screened_offsets += accounted_offsets;
        const std::uint32_t word =
            result.endpoint_pair_words[
                local_row_index /
                GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD];
        const std::uint32_t bit = static_cast<std::uint32_t>(
            local_row_index %
            GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD);
        ++local_row_index;
        if ((word & (UINT32_C(1) << bit)) == 0u)
          continue;

        GpuPipelineCrtCandidateContext candidate;
        candidate.generation = work.generation;
        candidate.device_index = work.device_index;
        candidate.nonce = work.nonce;
        CrtCandidatePlan selected;
        const bool materialized = plan.rotating_anchor_dynamic_tail
            ? candidate_builder.build(
                  row.hazard_index, row.candidate_offset, &selected)
            : candidate_builder.build_certified_endpoint_candidate(
                  row.hazard_index,
                  plan.endpoint_geometry,
                  &candidate.adder);
        if (plan.rotating_anchor_dynamic_tail && materialized)
          candidate.adder = selected.adder;
        if (!materialized) {
          throw std::logic_error(
              "certified endpoint-pair target binding changed after "
              "planning");
        }
        if (*materialized_plans ==
            (std::numeric_limits<std::uint64_t>::max)()) {
          throw std::overflow_error(
              "GPU-CRT certified endpoint materialization counter overflow");
        }
        ++*materialized_plans;
        const BackendDisposition disposition =
            bridge_.submit_crt_candidate(candidate);
        if (disposition == BackendDisposition::kStaleResultDiscarded)
          return false;
      }
      add_host_gate_delta();
      observe_metrics();
      return dispatch_hits_if_current(work, template_serial);
    }
    if (frontier_mode) {
      std::uint64_t previous_hazard = 0u;
      std::uint32_t previous_offset = 0u;
      bool have_previous = false;
      for (const GpuCrtFrontierCandidateResult &frontier_candidate :
           result.frontier_candidates) {
        if (frontier_candidate.hazard_index < plan.first_hazard_index) {
          throw std::invalid_argument(
              "authenticated GPU-CRT frontier precedes its host plan");
        }
        const std::uint64_t local_row =
            frontier_candidate.hazard_index - plan.first_hazard_index;
        if (local_row >= plan.rows.size() ||
            plan.rows[static_cast<std::size_t>(local_row)].hazard_index !=
                frontier_candidate.hazard_index ||
            frontier_candidate.candidate.generation != work.generation ||
            frontier_candidate.candidate.device_index != work.device_index ||
            frontier_candidate.candidate.nonce != work.nonce ||
            frontier_candidate.candidate.adder.empty() ||
            frontier_candidate.candidate_offset < plan.scan_begin ||
            frontier_candidate.candidate_offset >= plan.scan_end ||
            (have_previous &&
             (frontier_candidate.hazard_index < previous_hazard ||
              (frontier_candidate.hazard_index == previous_hazard &&
               frontier_candidate.candidate_offset <= previous_offset)))) {
          throw std::invalid_argument(
              "authenticated GPU-CRT frontier failed atomic host preflight");
        }
        const std::uint32_t word =
            result.empty_row_words[
                static_cast<std::size_t>(local_row / 32u)];
        if ((word & (UINT32_C(1) << (local_row % 32u))) != 0u) {
          throw std::invalid_argument(
              "GPU-CRT frontier candidate contradicts its empty-row bitmap");
        }
        previous_hazard = frontier_candidate.hazard_index;
        previous_offset = frontier_candidate.candidate_offset;
        have_previous = true;
      }
    }
    for (const CrtRowPlan &row : plan.rows) {
      if (serial_changed(template_serial))
        return false;
      const std::size_t row_begin = blocker_cursor;
      bool row_empty = false;
      if (decision_mode || frontier_mode) {
        const std::uint32_t word =
            result.empty_row_words[
                local_row_index /
                GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD];
        const std::uint32_t bit =
            static_cast<std::uint32_t>(
                local_row_index %
                GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD);
        row_empty = (word & (UINT32_C(1) << bit)) != 0u;
      } else {
        if (blocker_cursor < result.blockers.size() &&
            result.blockers[blocker_cursor].hazard_index <
                row.hazard_index) {
          throw std::invalid_argument(
              "authenticated GPU-CRT observations regressed in row order");
        }
        std::uint32_t previous_offset = 0u;
        bool have_previous_offset = false;
        while (blocker_cursor < result.blockers.size() &&
               result.blockers[blocker_cursor].hazard_index ==
                   row.hazard_index) {
          const GpuPipelinePrpBlockerContext &observation =
              result.blockers[blocker_cursor];
          if (observation.generation != work.generation ||
              observation.device_index != work.device_index ||
              observation.nonce != work.nonce ||
              observation.blocker.empty() ||
              observation.blocker_offset < plan.scan_begin ||
              observation.blocker_offset >= plan.scan_end ||
              (have_previous_offset &&
               observation.blocker_offset <= previous_offset)) {
            throw std::invalid_argument(
                "authenticated GPU-CRT core observation has foreign or "
                "non-canonical identity");
          }
          previous_offset = observation.blocker_offset;
          have_previous_offset = true;
          ++blocker_cursor;
        }
        row_empty = blocker_cursor == row_begin;
      }

      const std::uint64_t offsets_in_row =
          static_cast<std::uint64_t>(
              plan.geometry->candidate_offsets.size());
      if (offsets_in_row >
          (std::numeric_limits<std::uint64_t>::max)() -
              *screened_offsets) {
        throw std::overflow_error(
            "GPU-CRT screened-offset counter overflow");
      }
      *screened_offsets += offsets_in_row;

      if (frontier_mode) {
        if (frontier_cursor < result.frontier_candidates.size() &&
            result.frontier_candidates[frontier_cursor].hazard_index <
                row.hazard_index) {
          throw std::invalid_argument(
              "authenticated GPU-CRT frontier regressed in row order");
        }
        const std::size_t row_frontier_begin = frontier_cursor;
        while (frontier_cursor < result.frontier_candidates.size() &&
               result.frontier_candidates[frontier_cursor].hazard_index ==
                   row.hazard_index) {
          const GpuCrtFrontierCandidateResult &frontier_candidate =
              result.frontier_candidates[frontier_cursor];
          if (frontier_candidate.candidate.generation != work.generation ||
              frontier_candidate.candidate.device_index != work.device_index ||
              frontier_candidate.candidate.nonce != work.nonce ||
              frontier_candidate.candidate.adder.empty() ||
              frontier_candidate.candidate_offset < plan.scan_begin ||
              frontier_candidate.candidate_offset >= plan.scan_end) {
            throw std::invalid_argument(
                "authenticated GPU-CRT frontier candidate has foreign "
                "identity or geometry");
          }
          ++frontier_cursor;
        }
        if (row_empty && frontier_cursor != row_frontier_begin) {
          throw std::invalid_argument(
              "GPU-CRT frontier candidate contradicts its empty-row bitmap");
        }
        for (std::size_t index = row_frontier_begin;
             index < frontier_cursor;
             ++index) {
          if (serial_changed(template_serial))
            return false;
          if (*materialized_plans ==
              (std::numeric_limits<std::uint64_t>::max)()) {
            throw std::overflow_error(
                "GPU-CRT frontier materialization counter overflow");
          }
          ++*materialized_plans;
          const BackendDisposition disposition =
              bridge_.submit_crt_candidate(
                  result.frontier_candidates[index].candidate);
          if (disposition ==
              BackendDisposition::kStaleResultDiscarded) {
            return false;
          }
        }
      }

      /*
       * Historical CRT semantics are one interval per row.  Candidate
       * offsets are possible interior blockers, never independent STARTs.
       * Any authenticated probable-prime observation in the bounded core
       * rejects this row; a row with none is the candidate-producing event.
       */
      ++local_row_index;
      if (!row_empty)
        continue;
      if (*empty_rows_observed ==
          (std::numeric_limits<std::uint64_t>::max)()) {
        throw std::overflow_error(
            "GPU-CRT empty-row counter overflow");
      }
      ++*empty_rows_observed;

      GpuPipelineCrtCandidateContext candidate;
      candidate.generation = work.generation;
      candidate.device_index = work.device_index;
      candidate.nonce = work.nonce;
      if (!candidate_builder.build_empty_row_candidate(
              row.hazard_index, &candidate.adder)) {
        continue;
      }
      if (*materialized_plans ==
              (std::numeric_limits<std::uint64_t>::max)() ||
          *empty_rows_forwarded ==
              (std::numeric_limits<std::uint64_t>::max)()) {
        throw std::overflow_error(
            "GPU-CRT empty-row forwarding counter overflow");
      }
      ++*materialized_plans;
      ++*empty_rows_forwarded;
      const BackendDisposition disposition =
          bridge_.submit_crt_candidate(candidate);
      if (disposition ==
          BackendDisposition::kStaleResultDiscarded) {
        return false;
      }
    }
    if (!decision_mode && blocker_cursor != result.blockers.size()) {
      throw std::invalid_argument(
          "authenticated GPU-CRT core batch contains a foreign trailing "
          "row");
    }
    if (frontier_cursor != result.frontier_candidates.size()) {
      throw std::invalid_argument(
          "authenticated GPU-CRT frontier contains a foreign trailing row");
    }
    add_host_gate_delta();
    observe_metrics();
    return dispatch_hits_if_current(work, template_serial);
  }

  CrtRowBatchRunDisposition execute_crt_row_batch_slice(
      GpuExecutorSession *lane_session,
      const GpuWork &work,
      std::uint64_t template_serial,
      const CrtRowBatchPlan &plan,
      GpuCrtRowBatchResult *completed_result,
      std::uint32_t *completed_budget) {
    if (lane_session == nullptr || completed_result == nullptr ||
        completed_budget == nullptr ||
        plan.geometry != &options_.crt_geometry)
      throw std::logic_error(
          "GPU-CRT row-batch geometry view escaped its DeviceWorker");
    trace_endpoint_first_host("row_slice_begin");
    GpuCrtJobRequest request;
    request.row_count = static_cast<std::uint32_t>(plan.rows.size());
    request.row_batch = true;
    request.round.generation = work.generation;
    request.round.device_index = work.device_index;
    request.round.hazard_index = plan.first_hazard_index;
    request.round.scan_begin = plan.scan_begin;
    request.round.scan_end = plan.scan_end;
    request.crt_modulus = options_.crt_geometry.modulus;
    request.crt_offset = options_.crt_geometry.offset;
    request.accept_gmp630_prp_blockers =
        use_crt_gmp630_prp_;
    request.accept_compact_crt_observations =
        use_crt_compact_observations_;
    request.accept_crt_empty_row_decisions =
        use_crt_empty_row_decisions_;
    request.accept_crt_frontier_candidates =
        use_crt_frontier_candidates_;
    request.accept_crt_certified_endpoint_pairs =
        use_crt_certified_endpoint_pairs_;
    request.cancellable = true;
    const std::uint64_t positions = plan.certified_endpoint_pairs
        ? static_cast<std::uint64_t>(plan.rows.size())
        : static_cast<std::uint64_t>(
              plan.scan_end - plan.scan_begin) *
              plan.rows.size();
    const std::uint32_t maximum_budget =
        static_cast<std::uint32_t>((std::min<std::uint64_t>)(
            positions, options_.maximum_candidate_budget));
    std::uint32_t budget = 0u;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      budget = (std::min)(state_.candidate_budget, maximum_budget);
    }
    budget = (std::max)(budget, 1u);
    for (;;) {
      if (serial_changed(template_serial))
        return CrtRowBatchRunDisposition::kStoppedOrStale;
      const GpuRoundAllocation round =
          allocator_->next_round(allocation_key_);
      request.client_round_id = round.round_id;
      request.candidate_budget = budget;
      const gm_gpu_job_v2 job =
          build_gpu_crt_job(work, request);
      trace_endpoint_first_host("submit_begin");
      std::string error;
      const GpuExecutorCallStatus submit_status =
          lane_session->submit_job_status(job, &error);
      trace_endpoint_first_host("submit_end");
      if (submit_status == GpuExecutorCallStatus::kBusy) {
        wait_poll_interval();
        continue;
      }
      if (submit_status == GpuExecutorCallStatus::kOutputFull) {
        const std::uint32_t next =
            expanded_output_budget(budget, maximum_budget);
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++state_.output_full_retries;
          state_.candidate_budget = (std::max)(
              state_.candidate_budget, next);
        }
        if (next == budget)
          return CrtRowBatchRunDisposition::kSplitRequired;
        budget = next;
        continue;
      }
      if (submit_status != GpuExecutorCallStatus::kOk) {
        if (submit_status == GpuExecutorCallStatus::kCancelled ||
            submit_status ==
                GpuExecutorCallStatus::kStaleGeneration)
          return CrtRowBatchRunDisposition::kStoppedOrStale;
        throw std::runtime_error(
            error.empty()
                ? "GPU-CRT row-batch submission failed"
                : error);
      }
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        ++state_.jobs_submitted;
      }

      bool retry = false;
      for (;;) {
        const bool stale_requested = serial_changed(template_serial);
        GpuResultDisposition disposition =
            GpuResultDisposition::kBackendError;
        error.clear();
        const GpuExecutorCallStatus poll_status =
            lane_session->poll_once_status(&disposition, &error);
        if (poll_status == GpuExecutorCallStatus::kNoResult ||
            poll_status == GpuExecutorCallStatus::kBusy) {
          wait_poll_interval();
          continue;
        }
        if (poll_status == GpuExecutorCallStatus::kOutputFull) {
          const std::uint32_t next =
              expanded_output_budget(budget, maximum_budget);
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            ++state_.output_full_retries;
            state_.candidate_budget = (std::max)(
                state_.candidate_budget, next);
          }
          if (stale_requested)
            return CrtRowBatchRunDisposition::kStoppedOrStale;
          if (next == budget)
            return CrtRowBatchRunDisposition::kSplitRequired;
          budget = next;
          retry = true;
          break;
        }
        if (poll_status != GpuExecutorCallStatus::kOk) {
          if (poll_status == GpuExecutorCallStatus::kCancelled ||
              poll_status ==
                  GpuExecutorCallStatus::kStaleGeneration)
            return CrtRowBatchRunDisposition::kStoppedOrStale;
          throw std::runtime_error(
              error.empty()
                  ? "GPU-CRT row-batch polling failed"
                  : error);
        }
        if (disposition == GpuResultDisposition::kChunkBuffered)
          continue;
        if (disposition == GpuResultDisposition::kStale) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++state_.stale_results_discarded;
          return CrtRowBatchRunDisposition::kStoppedOrStale;
        }
        if (disposition == GpuResultDisposition::kCancelled)
          return CrtRowBatchRunDisposition::kStoppedOrStale;
        if (disposition == GpuResultDisposition::kBackendError) {
          throw std::runtime_error("GPU-CRT row-batch backend error");
        }
        if (disposition !=
            GpuResultDisposition::kCrtRowBatchReady ||
            !lane_session->has_completed_crt_row_batch()) {
          throw std::runtime_error(
              "GPU-CRT row batch completed with the wrong disposition");
        }
        GpuCrtRowBatchResult result =
            lane_session->take_completed_crt_row_batch();
        if (stale_requested)
          return CrtRowBatchRunDisposition::kStoppedOrStale;
        *completed_result = std::move(result);
        *completed_budget = budget;
        return CrtRowBatchRunDisposition::kCompleted;
      }
      if (!retry)
        return CrtRowBatchRunDisposition::kStoppedOrStale;
    }
  }

  bool execute_crt_row_batch_task(
      GpuExecutorSession *lane_session,
      const GpuWork &work,
      std::uint64_t template_serial,
      const CrtRowBatchPlan &plan,
      CrtLaneCompletion *completion) {
    if (completion == nullptr)
      throw std::invalid_argument("GPU-CRT lane completion is null");
    if (plan.geometry != &options_.crt_geometry || plan.rows.empty()) {
      throw std::logic_error(
          "GPU-CRT row-batch split received an invalid host plan");
    }
    struct PendingSlice {
      std::size_t row_begin;
      std::size_t row_count;
    };
    std::vector<PendingSlice> pending;
    pending.push_back(PendingSlice{0u, plan.rows.size()});
    while (!pending.empty()) {
      const PendingSlice slice = pending.back();
      pending.pop_back();
      CrtRowBatchPlan child;
      child.geometry = plan.geometry;
      child.first_hazard_index =
          plan.rows[slice.row_begin].hazard_index;
      child.scan_begin = plan.scan_begin;
      child.scan_end = plan.scan_end;
      child.certified_endpoint_pairs = plan.certified_endpoint_pairs;
      child.anchored_endpoint_fallback = plan.anchored_endpoint_fallback;
      child.single_anchor_dynamic_tail =
          plan.single_anchor_dynamic_tail;
      child.rotating_anchor_dynamic_tail =
          plan.rotating_anchor_dynamic_tail;
      child.endpoint_geometry = plan.endpoint_geometry;
      child.rows.reserve(slice.row_count);
      for (std::size_t index = 0u; index < slice.row_count; ++index) {
        const CrtRowPlan &row = plan.rows[slice.row_begin + index];
        if (row.hazard_index != child.first_hazard_index + index) {
          throw std::logic_error(
              "GPU-CRT row-batch split found non-consecutive hazards");
        }
        child.rows.push_back(row);
      }

      GpuCrtRowBatchResult result;
      std::uint32_t completed_budget = 0u;
      const CrtRowBatchRunDisposition disposition =
          execute_crt_row_batch_slice(
              lane_session,
              work,
              template_serial,
              child,
              &result,
              &completed_budget);
      if (disposition == CrtRowBatchRunDisposition::kCompleted) {
        CrtCompletedSlice completed;
        completed.plan = std::move(child);
        completed.result = std::move(result);
        completed.candidate_budget = completed_budget;
        completion->slices.push_back(std::move(completed));
        continue;
      }
      if (disposition ==
          CrtRowBatchRunDisposition::kStoppedOrStale) {
        return false;
      }
      if (slice.row_count == 1u) {
        throw std::runtime_error(
            "GPU-CRT one-row output exceeds the bounded candidate "
            "budget; increase maximum_candidate_budget");
      }

      /*
       * Retry the exact same nonce, scan and hazard range as consecutive
       * bounded row sub-batches.  Push the upper half first because this is
       * a LIFO stack: host-oracle observations retain ascending row order.
       */
      const std::size_t lower_rows = slice.row_count / 2u;
      const std::size_t upper_rows = slice.row_count - lower_rows;
      pending.push_back(
          PendingSlice{slice.row_begin + lower_rows, upper_rows});
      pending.push_back(PendingSlice{slice.row_begin, lower_rows});
    }
    return true;
  }

  void crt_lane_loop(CrtExecutorLane *lane) {
    for (;;) {
      CrtLaneTask task;
      {
        std::unique_lock<std::mutex> lock(lane->mutex);
        lane->cv.wait(lock, [&]() {
          return lane->stop || lane->task_ready;
        });
        if (lane->stop && !lane->task_ready)
          break;
        task = std::move(lane->task);
        lane->task_ready = false;
        lane->executing = true;
      }
      crt_task_started();
      trace_endpoint_first_host("lane_task_begin");
      CrtLaneCompletion completion;
      completion.sequence = task.sequence;
      try {
        completion.stopped_or_stale =
            !execute_crt_row_batch_task(
                lane->session,
                task.work,
                task.template_serial,
                task.plan,
                &completion);
      } catch (const std::exception &exception) {
        completion.stopped_or_stale = true;
        completion.error = exception.what();
      }
      trace_endpoint_first_host("lane_task_end");
      std::string counter_error;
      if (lane->session->get_counters(
              &completion.counters, &counter_error)) {
        completion.has_counters = true;
      } else if (completion.error.empty()) {
        completion.error = counter_error.empty()
                               ? "GPU-CRT lane counters unavailable"
                               : counter_error;
      }
      {
        std::lock_guard<std::mutex> lock(lane->mutex);
        lane->executing = false;
        lane->completion = std::move(completion);
        lane->completion_ready = true;
      }
      crt_task_finished();
      crt_completion_cv_.notify_all();
    }
  }

  void start_crt_lane_threads() {
    for (std::size_t index = 0u; index < crt_lanes_.size(); ++index) {
      CrtExecutorLane *const lane = crt_lanes_[index].get();
      lane->thread = std::thread(&DeviceWorker::crt_lane_loop, this, lane);
    }
  }

  void stop_crt_lane_threads() {
    for (std::size_t index = 0u; index < crt_lanes_.size(); ++index) {
      {
        std::lock_guard<std::mutex> lock(crt_lanes_[index]->mutex);
        crt_lanes_[index]->stop = true;
      }
      crt_lanes_[index]->cv.notify_all();
    }
    for (std::size_t index = 0u; index < crt_lanes_.size(); ++index) {
      if (crt_lanes_[index]->thread.joinable())
        crt_lanes_[index]->thread.join();
    }
  }

  bool assign_crt_lane(CrtExecutorLane *lane,
                       CrtLaneTask task) {
    {
      std::lock_guard<std::mutex> lock(lane->mutex);
      if (lane->task_ready || lane->executing || lane->completion_ready)
        return false;
      lane->task = std::move(task);
      lane->task_ready = true;
    }
    crt_task_assigned();
    lane->cv.notify_one();
    return true;
  }

  bool take_crt_lane_completion(
      CrtExecutorLane *lane,
      CrtLaneCompletion *completion) {
    std::lock_guard<std::mutex> lock(lane->mutex);
    if (!lane->completion_ready)
      return false;
    *completion = std::move(lane->completion);
    lane->completion_ready = false;
    return true;
  }

  bool crt_lane_pending(CrtExecutorLane *lane) const {
    std::lock_guard<std::mutex> lock(lane->mutex);
    return lane->task_ready || lane->executing || lane->completion_ready;
  }

  std::size_t pending_crt_lane_count() const {
    std::size_t pending = 0u;
    for (std::size_t index = 0u; index < crt_lanes_.size(); ++index) {
      if (crt_lane_pending(crt_lanes_[index].get()))
        ++pending;
    }
    return pending;
  }

  bool commit_crt_completed_slice(
      const GpuWork &work,
      std::uint64_t template_serial,
      const CrtCompletedSlice &completed) {
    std::uint64_t screened_offsets = 0u;
    std::uint64_t materialized_plans = 0u;
    std::uint64_t empty_rows_observed = 0u;
    std::uint64_t empty_rows_forwarded = 0u;
    if (!forward_historical_crt_row_batch_to_host_oracle(
            work,
            template_serial,
            completed.plan,
            completed.result,
            &screened_offsets,
            &materialized_plans,
            &empty_rows_observed,
            &empty_rows_forwarded)) {
      return false;
    }
    std::lock_guard<std::mutex> control_lock(control_->mutex);
    if (control_->stop_requested ||
        control_->template_serial != template_serial) {
      return false;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    const std::uint64_t completed_rows =
        static_cast<std::uint64_t>(completed.plan.rows.size());
    if (completed_rows >
            (std::numeric_limits<std::uint64_t>::max)() -
                state_.rounds_completed ||
        screened_offsets >
            (std::numeric_limits<std::uint64_t>::max)() -
                state_.crt_candidate_offsets_screened ||
        materialized_plans >
            (std::numeric_limits<std::uint64_t>::max)() -
                state_.crt_candidate_plans_materialized ||
        empty_rows_observed >
            (std::numeric_limits<std::uint64_t>::max)() -
                state_.crt_empty_rows_observed ||
        empty_rows_forwarded >
            (std::numeric_limits<std::uint64_t>::max)() -
                state_.crt_empty_rows_forwarded_to_pow) {
      throw std::overflow_error(
          "GPU-CRT lazy planner telemetry overflow");
    }
    state_.rounds_completed += completed_rows;
    state_.crt_candidate_offsets_screened += screened_offsets;
    state_.crt_candidate_plans_materialized += materialized_plans;
    state_.crt_empty_rows_observed += empty_rows_observed;
    state_.crt_empty_rows_forwarded_to_pow += empty_rows_forwarded;
    if (use_crt_gmp630_prp_) {
      if (completed.result.gmp630_prp_validated) {
        ++state_.crt_gmp630_exact_stream_batches;
      } else {
        ++state_.crt_gmp630_raw_fallback_batches;
      }
    }
    state_.candidate_budget = (std::max)(
        state_.candidate_budget, completed.candidate_budget);
    return true;
  }

  void discard_crt_ready(
      std::map<std::uint64_t, CrtLaneCompletion> *ready) {
    while (!ready->empty()) {
      ready->erase(ready->begin());
      crt_host_completion_consumed();
    }
  }

  bool run_crt_row_pipeline(
      const GpuWork &work,
      std::uint64_t template_serial,
      bool *exhausted_nonce) {
    if (exhausted_nonce == nullptr || crt_lanes_.empty())
      throw std::logic_error("GPU-CRT executor lane group is unavailable");
    *exhausted_nonce = false;
    trace_endpoint_first_host("row_pipeline_begin");
    begin_crt_pipeline_metrics();
    std::uint64_t next_hazard = 0u;
    std::uint64_t next_sequence = 0u;
    std::uint64_t expected_sequence = 0u;
    bool no_more_plans = false;
    std::map<std::uint64_t, CrtLaneCompletion> ready;

    try {
      for (;;) {
        if (serial_changed(template_serial)) {
          discard_crt_ready(&ready);
          end_crt_pipeline_metrics();
          return false;
        }

        bool progressed = false;
        for (std::size_t index = 0u;
             index < crt_lanes_.size();
             ++index) {
          CrtLaneCompletion completion;
          if (!take_crt_lane_completion(
                  crt_lanes_[index].get(), &completion)) {
            continue;
          }
          progressed = true;
          const std::pair<
              std::map<std::uint64_t, CrtLaneCompletion>::iterator,
              bool> inserted = ready.emplace(
                  completion.sequence, std::move(completion));
          if (!inserted.second) {
            crt_host_completion_consumed();
            throw std::logic_error(
                "GPU-CRT lane delivered a duplicate batch sequence");
          }
          if (!inserted.first->second.error.empty())
            record_error(inserted.first->second.error);
          if (inserted.first->second.has_counters)
            observe_metrics();
        }

        std::size_t outstanding =
            pending_crt_lane_count() + ready.size();
        for (std::size_t index = 0u;
             index < crt_lanes_.size() && !no_more_plans &&
                 outstanding < crt_lanes_.size();
             ++index) {
          if (crt_lane_pending(crt_lanes_[index].get()))
            continue;
          CrtRowBatchPlan plan;
          trace_endpoint_first_host("row_plan_begin");
          if (!build_crt_row_batch_plan(
                  work,
                  options_.crt_geometry,
                  next_hazard,
                  options_.crt_rows_per_batch,
                  use_crt_certified_endpoint_pairs_,
                  use_crt_anchored_endpoint_fallback_,
                  use_crt_single_anchor_dynamic_tail_,
                  use_crt_rotating_anchor_dynamic_tail_,
                  &plan)) {
            no_more_plans = true;
            break;
          }
          trace_endpoint_first_host("row_plan_end");
          const std::uint64_t row_count = plan.rows.size();
          CrtLaneTask task;
          task.sequence = next_sequence++;
          task.work = work;
          task.template_serial = template_serial;
          task.plan = std::move(plan);
          if (!assign_crt_lane(
                  crt_lanes_[index].get(), std::move(task))) {
            throw std::logic_error(
                "GPU-CRT idle lane rejected a batch");
          }
          ++outstanding;
          progressed = true;
          if (next_hazard >
              (std::numeric_limits<std::uint64_t>::max)() - row_count) {
            no_more_plans = true;
          } else {
            next_hazard += row_count;
          }
        }

        std::map<std::uint64_t, CrtLaneCompletion>::iterator expected =
            ready.find(expected_sequence);
        if (expected != ready.end()) {
          CrtLaneCompletion completion = std::move(expected->second);
          ready.erase(expected);
          progressed = true;
          if (completion.stopped_or_stale || !completion.error.empty()) {
            crt_host_completion_consumed();
            discard_crt_ready(&ready);
            end_crt_pipeline_metrics();
            return false;
          }
          try {
            for (std::size_t slice = 0u;
                 slice < completion.slices.size();
                 ++slice) {
              if (!commit_crt_completed_slice(
                      work,
                      template_serial,
                      completion.slices[slice])) {
                crt_host_completion_consumed();
                discard_crt_ready(&ready);
                end_crt_pipeline_metrics();
                return false;
              }
            }
          } catch (...) {
            crt_host_completion_consumed();
            throw;
          }
          crt_host_completion_consumed();
          ++expected_sequence;
        }

        if (no_more_plans && pending_crt_lane_count() == 0u &&
            ready.empty()) {
          *exhausted_nonce = true;
          end_crt_pipeline_metrics();
          return true;
        }
        if (!progressed) {
          std::unique_lock<std::mutex> lock(crt_completion_mutex_);
          crt_completion_cv_.wait_for(
              lock, options_.idle_poll_interval);
        }
      }
    } catch (...) {
      discard_crt_ready(&ready);
      end_crt_pipeline_metrics();
      throw;
    }
  }

  void run() {
    std::uint64_t observed_serial = 0u;
    std::uint64_t active_generation = 0u;
    for (;;) {
      std::unique_ptr<BlockHeader> header =
          wait_for_template(&observed_serial);
      if (!header)
        break;
      trace_endpoint_first_host("template_received");

      if (active_generation != 0u) {
        if (!cancel_active(active_generation)) {
          active_generation = 0u;
          break;
        }
        active_generation = 0u;
      }

      GpuWorkAllocation allocation =
          allocator_->acquire_current_work(allocation_key_);
      GpuWork work;
      bool rotate_exhausted_crt_nonce = false;
      try {
        if (!choose_consensus_hash(
                header.get(), &allocation, &work)) {
          continue;
        }
        trace_endpoint_first_host("work_built");
        const std::uint64_t stride =
            options_.mode == GpuMiningMode::kGpu
                ? exact_window_stride(work, options_)
                : 0u;
        prp_cache_.reset(false);
        session_.activate_work(work);
        trace_endpoint_first_host("work_activated");
        for (std::size_t lane = 0u;
             lane < crt_extra_sessions_.size();
             ++lane) {
          crt_extra_sessions_[lane]->activate_work(work, false);
        }
        if (exact_prp_batch_)
          exact_prp_batch_->begin_generation(work.generation);
        active_generation = work.generation;
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          state_.active_generation = work.generation;
          state_.active_nonce = work.nonce;
        }

        if (options_.mode == GpuMiningMode::kGpu) {
          while (!serial_changed(observed_serial)) {
            if (!run_round(work, observed_serial, stride))
              break;
          }
        } else if (use_crt_row_batches_) {
          trace_endpoint_first_host("row_pipeline_dispatch");
          bool exhausted_nonce = false;
          const bool pipeline_completed = run_crt_row_pipeline(
              work, observed_serial, &exhausted_nonce);
          rotate_exhausted_crt_nonce =
              pipeline_completed && exhausted_nonce &&
              !serial_changed(observed_serial);
        } else {
          bool exhausted_nonce = false;
          for (std::uint64_t hazard = 0u;
               !serial_changed(observed_serial) &&
               !exhausted_nonce;
               ++hazard) {
            for (std::uint32_t candidate :
                 options_.crt_geometry.candidate_offsets) {
              CrtCandidatePlan plan;
              if (!build_crt_candidate_plan(
                      work, options_.crt_geometry, hazard,
                      candidate, &plan)) {
                exhausted_nonce = true;
                break;
              }
              if (!run_crt_candidate(
                      work, observed_serial, hazard, plan)) {
                exhausted_nonce = true;
                break;
              }
            }
            if (hazard ==
                (std::numeric_limits<std::uint64_t>::max)())
              exhausted_nonce = true;
          }
          rotate_exhausted_crt_nonce =
              exhausted_nonce &&
              !serial_changed(observed_serial);
        }
      } catch (const std::exception &exception) {
        record_error(exception.what());
      }

      if (active_generation != 0u) {
        if (!cancel_active(active_generation)) {
          active_generation = 0u;
          break;
        }
        active_generation = 0u;
      }
      if (rotate_exhausted_crt_nonce) {
        const GpuWorkAllocation rotated =
            allocator_->rotate_nonce(allocation_key_);
        if (rotated.allocated()) {
          /*
           * Re-enter wait_for_template immediately with the unchanged
           * authoritative template; acquire_current_work() will return the
           * newly rotated nonce/generation.
           */
          observed_serial = 0u;
        }
      }
      if (stop_requested())
        break;
    }
    if (active_generation != 0u)
      cancel_active(active_generation);
    observe_metrics();
  }

  GpuMinerDevice device_;
  const std::string allocation_key_;
  const gm_gpu_api_v2 *api_;
  const bool synthetic_plugin_;
  const bool allow_synthetic_plugin_;
  const GpuMiningEngineOptions options_;
  GpuWorkAllocator *allocator_;
  GpuRuntimeMetrics *physical_metrics_;
  SharedControl *control_;
  BatchCachingPrpValidator prp_cache_;
  std::unique_ptr<ExactHostPrpBatchValidator> exact_prp_batch_;
  GpuBackendCoordinator backend_;
  GpuPipelineBridge bridge_;
  GpuExecutorSession session_;
  std::vector<std::unique_ptr<GpuExecutorSession>>
      crt_extra_sessions_;
  std::vector<std::unique_ptr<CrtExecutorLane>> crt_lanes_;
  GpuHitDispatcher *dispatcher_;
  bool use_crt_row_batches_ = false;
  bool use_crt_certified_endpoint_pairs_ = false;
  bool use_crt_anchored_endpoint_fallback_ = false;
  bool use_crt_single_anchor_dynamic_tail_ = false;
  bool use_crt_rotating_anchor_dynamic_tail_ = false;
  bool use_crt_frontier_candidates_ = false;
  bool use_crt_empty_row_decisions_ = false;
  bool use_crt_gmp630_prp_ = false;
  bool use_crt_compact_observations_ = false;
  mutable std::mutex state_mutex_;
  GpuMinerDeviceState state_;
  bool crt_pipeline_active_ = false;
  std::uint32_t crt_active_executors_ = 0u;
  std::chrono::steady_clock::time_point
      crt_metric_last_transition_;
  std::mutex crt_completion_mutex_;
  std::condition_variable crt_completion_cv_;
  GpuPhysicalCounters previous_backend_counters_;
  std::uint64_t last_cancellation_id_ = 0u;
  std::thread thread_;
};

}  // namespace

class GpuMiningEngine::Impl {
 public:
  Impl(PoWProcessor *processor,
       const GapcoinPrpValidator *prp_gate,
       const TrunkPowValidGate *pow_gate)
      : processor_(processor),
        supplied_prp_gate_(prp_gate),
        supplied_pow_gate_(pow_gate) {
    if (processor_ == nullptr)
      throw std::invalid_argument(
          "GPU miner engine requires a PoWProcessor");
  }

  ~Impl() {
    stop();
  }

  bool start(const GpuMiningEngineOptions &options,
             std::string *error) {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (error == nullptr)
      return false;
    error->clear();
    if (running_unlocked()) {
      *error = "GPU miner engine is already running";
      return false;
    }
    if (options.plugin_path.empty() ||
        options.minimum_candidate_budget == 0u ||
        options.initial_candidate_budget <
            options.minimum_candidate_budget ||
        options.initial_candidate_budget >
            options.maximum_candidate_budget ||
        options.maximum_window_stride == 0u ||
        options.maximum_window_stride >
            (UINT32_C(1) << 20u) ||
        options.crt_rows_per_batch == 0u ||
        options.crt_rows_per_batch >
            GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH ||
        options.crt_inflight_contexts == 0u ||
        options.crt_inflight_contexts > 4u ||
        options.crt_nonce_lanes == 0u ||
        options.crt_nonce_lanes > 32u ||
        static_cast<std::uint64_t>(options.crt_inflight_contexts) *
                options.crt_nonce_lanes >
            32u ||
        options.idle_poll_interval.count() <= 0 ||
        options.cancellation_drain_timeout.count() <= 0) {
      *error = "invalid GPU miner engine options";
      return false;
    }
    if (options.mode == GpuMiningMode::kGpuCrt) {
      try {
        /*
         * Header templates may change target but not the configured shift;
         * the production Miner additionally constructs this geometry from
         * the exact ChineseSet selected by MiningConfig.
         */
        if (options.crt_geometry.modulus.empty())
          throw std::invalid_argument("GPU-CRT geometry is missing");
      } catch (const std::exception &exception) {
        *error = exception.what();
        return false;
      }
    }

    std::uint64_t required =
        GM_GPU_CAP_DISCOVERY |
        GM_GPU_CAP_EXECUTOR |
        GM_GPU_CAP_CANCELLATION |
        GM_GPU_CAP_COUNTERS;
    if (options.mode == GpuMiningMode::kGpuCrt)
      required |= GM_GPU_CAP_GPU_CRT;
    if (options.scientific_search_target_q48 != 0u)
      required |= GM_GPU_CAP_SEARCH_TARGET_Q48;
    if (!loader_.load(options.plugin_path,
                      required,
                      options.allow_synthetic_test_plugin,
                      error)) {
      return false;
    }

    try {
      const gm_gpu_api_v2 *api = loader_.api();
      const std::vector<GpuMinerDevice> discovered =
          discover_devices(api, options.cuda_ordinals);
      if (discovered.empty())
        throw std::runtime_error(
            "no selected GPU executor devices were found");

      const std::size_t host_prp_threads_per_device =
          options.crt_host_prp_threads_per_device;
      const bool use_exact_host_prp_batch =
          options.mode == GpuMiningMode::kGpuCrt &&
          supplied_prp_gate_ == nullptr &&
          host_prp_threads_per_device != 0u;
      if (options.crt_trust_authenticated_gpu_prp_filter &&
          host_prp_threads_per_device != 0u) {
        throw std::invalid_argument(
            "GPU-CRT filter trust and exact host PRP batching are mutually "
            "exclusive");
      }
      if (host_prp_threads_per_device >
          ExactHostPrpBatchValidator::maximum_worker_threads()) {
        throw std::invalid_argument(
            "GPU-CRT host PRP threads per device exceed the safe host cap");
      }
      if (use_exact_host_prp_batch) {
        const std::size_t global_host_prp_threads =
            host_prp_threads_per_device * discovered.size();
        if (global_host_prp_threads >
            ExactHostPrpBatchValidator::automatic_worker_threads()) {
          throw std::invalid_argument(
              "GPU-CRT host PRP workers exceed the bounded global CPU "
              "budget; reduce threads per device");
        }
      }

      const std::uint32_t nonce_lanes =
          options.mode == GpuMiningMode::kGpuCrt
              ? options.crt_nonce_lanes : 1u;
      std::vector<std::string> keys;
      keys.reserve(discovered.size() * nonce_lanes);
      for (std::size_t index = 0;
           index < discovered.size();
           ++index) {
        if (options.mode == GpuMiningMode::kGpuCrt &&
            (discovered[index].capabilities &
             GM_GPU_CAP_GPU_CRT) == 0u) {
          throw std::runtime_error(
              "selected GPU device lacks GPU-CRT capability");
        }
        for (std::uint32_t lane = 0u; lane < nonce_lanes; ++lane) {
          keys.push_back(
              discovered[index].device_uuid + "#nonce-" +
              std::to_string(lane));
        }
      }
      allocator_.reset(new GpuWorkAllocator(keys));
      dispatcher_.reset(new GpuHitDispatcher(processor_));
      const GapcoinPrpValidator *prp =
          supplied_prp_gate_ != nullptr
              ? supplied_prp_gate_ : &consensus_prp_gate_;
      const TrunkPowValidGate *pow =
          supplied_pow_gate_ != nullptr
              ? supplied_pow_gate_ : &consensus_pow_gate_;

      options_ = options;
      devices_ = discovered;
      {
        std::lock_guard<std::mutex> lock(control_.mutex);
        control_.stop_requested = false;
        control_.running = false;
        control_.template_serial = 0u;
        control_.template_header.reset();
        control_.last_error.clear();
      }
      workers_.reserve(devices_.size() * nonce_lanes);
      const bool synthetic =
          (loader_.plugin_info()->capabilities &
           GM_GPU_CAP_SYNTHETIC_TEST) != 0u;
      for (std::size_t index = 0;
           index < devices_.size();
           ++index) {
        for (std::uint32_t lane = 0u; lane < nonce_lanes; ++lane) {
          const std::string allocation_key =
              devices_[index].device_uuid + "#nonce-" +
              std::to_string(lane);
          std::unique_ptr<DeviceWorker> worker(
              new DeviceWorker(
                  devices_[index],
                  allocation_key,
                  api,
                  synthetic,
                  options_,
                  allocator_.get(),
                  &physical_metrics_,
                  &control_,
                  prp,
                  use_exact_host_prp_batch,
                  host_prp_threads_per_device,
                  pow,
                  dispatcher_.get()));
          if (!worker->open(
                  loader_.plugin_info()->capabilities,
                  error)) {
            throw std::runtime_error(
                error->empty()
                    ? "could not open an GPU device session"
                    : *error);
          }
          trace_endpoint_first_host("lane_assigned");
          workers_.push_back(std::move(worker));
        }
      }
      {
        std::lock_guard<std::mutex> lock(control_.mutex);
        control_.running = true;
      }
      for (std::size_t index = 0;
           index < workers_.size();
           ++index) {
        workers_[index]->start();
      }
      return true;
    } catch (const std::exception &exception) {
      *error = exception.what();
      /*
       * Thread construction can fail after earlier workers started.  In that
       * case use the full stop/cancel/join/close/unload order; closing the
       * already-running sessions from this thread would violate the ABI.
       */
      if (running_unlocked())
        stop_unlocked();
      else
        cleanup_unstarted();
      return false;
    }
  }

  bool publish_template(BlockHeader *header,
                        std::string *error) {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (error == nullptr)
      return false;
    error->clear();
    if (!running_unlocked()) {
      *error = "GPU miner engine is not running";
      return false;
    }
    try {
      if (options_.mode == GpuMiningMode::kGpuCrt)
        validate_crt_geometry(options_.crt_geometry, header->shift);
      const GpuTemplateFingerprint fingerprint =
          fingerprint_for(header);
      std::unique_ptr<BlockHeader> clone(header->clone());
      /*
       * This mutex is the publication/dispatch linearization point.  Once a
       * changed template is visible (and publish_template returns), no hit
       * from the preceding serial can still enter PoWProcessor::process().
       */
      std::lock_guard<std::mutex> dispatch_lock(
          control_.dispatch_mutex);
      const bool changed =
          allocator_->activate_template(fingerprint);
      if (!changed)
        return false;
      {
        std::lock_guard<std::mutex> lock(control_.mutex);
        control_.template_header = std::move(clone);
        if (control_.template_serial ==
            (std::numeric_limits<std::uint64_t>::max)()) {
          throw std::overflow_error(
              "GPU template serial space is exhausted");
        }
        ++control_.template_serial;
      }
      control_.cv.notify_all();
      return true;
    } catch (const std::exception &exception) {
      *error = exception.what();
      return false;
    }
  }

  void stop() {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    stop_unlocked();
  }

  bool running() const {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    return running_unlocked();
  }

  GpuMiningEngineSnapshot snapshot() const {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    GpuMiningEngineSnapshot result;
    {
      std::lock_guard<std::mutex> lock(control_.mutex);
      result.running = control_.running;
      result.template_serial = control_.template_serial;
      result.last_error = control_.last_error;
    }
    result.devices.reserve(workers_.size());
    for (std::size_t index = 0;
         index < workers_.size();
         ++index) {
      result.devices.push_back(workers_[index]->state());
    }
    result.physical_metrics = physical_metrics_.snapshot();
    return result;
  }

  std::vector<GpuMinerDevice> devices() const {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    return devices_;
  }

 private:
  bool running_unlocked() const {
    std::lock_guard<std::mutex> lock(control_.mutex);
    return control_.running;
  }

  bool close_worker_contexts(std::string *failure) {
    bool all_closed = true;
    if (failure != nullptr)
      failure->clear();
    for (std::size_t index = 0;
         index < workers_.size();
         ++index) {
      bool closed = false;
      std::string error;
      /*
       * cudaSetDevice can fail transiently during teardown.  Retry a small,
       * bounded number of times while the module and session object remain
       * unquestionably alive.
       */
      for (std::uint32_t attempt = 0u;
           attempt < 3u && !closed;
           ++attempt) {
        error.clear();
        closed = workers_[index]->close(&error);
      }
      if (!closed) {
        all_closed = false;
        if (failure != nullptr) {
          if (!failure->empty())
            failure->append("; ");
          failure->append(
              error.empty()
                  ? "GPU context destruction failed"
                  : error);
        }
      }
    }
    return all_closed;
  }

  void stop_unlocked() {
    {
      std::lock_guard<std::mutex> lock(control_.mutex);
      if (!control_.running && workers_.empty()) {
        loader_.unload();
        return;
      }
      control_.stop_requested = true;
      control_.running = false;
    }
    control_.cv.notify_all();
    for (std::size_t index = 0;
         index < workers_.size();
         ++index) {
      workers_[index]->notify_stop();
    }
    for (std::size_t index = 0;
         index < workers_.size();
         ++index) {
      workers_[index]->join();
    }
    /*
     * All executor calls have stopped before sessions are closed.  The
     * loader remains mapped until every destroy_context call succeeds.
     */
    std::string close_failure;
    const bool all_contexts_closed =
        close_worker_contexts(&close_failure);
    if (!all_contexts_closed) {
      std::lock_guard<std::mutex> lock(control_.mutex);
      if (control_.last_error.empty())
        control_.last_error = close_failure;
    }
    /*
     * Session destructors make one final close attempt while the API table
     * and module are still valid.
     */
    workers_.clear();
    dispatcher_.reset();
    allocator_.reset();
    devices_.clear();
    if (all_contexts_closed) {
      loader_.unload();
    } else {
      /*
       * We no longer own a callable context handle, so deliberately retain
       * the DLL mapping until process exit instead of risking FreeLibrary
       * while plugin state may still reference its code.
       */
      loader_.abandon_without_unload();
    }
  }

  static std::vector<GpuMinerDevice> discover_devices(
      const gm_gpu_api_v2 *api,
      const std::vector<std::uint32_t> &selected_ordinals) {
    if (api == nullptr || api->enumerate_devices == nullptr)
      throw std::invalid_argument(
          "GPU discovery API is unavailable");
    std::set<std::uint32_t> requested(
        selected_ordinals.begin(), selected_ordinals.end());
    if (requested.size() != selected_ordinals.size())
      throw std::invalid_argument(
          "GPU CUDA ordinal selection contains duplicates");

    std::vector<GpuMinerDevice> result;
    std::set<std::uint32_t> found_ordinals;
    std::set<std::string> uuids;
    for (std::uint32_t enumeration_index = 0u;
         enumeration_index < 256u;
         ++enumeration_index) {
      gm_gpu_device_info_v2 info;
      std::memset(&info, 0, sizeof(info));
      info.struct_size = sizeof(info);
      info.abi_version = GM_GPU_ABI_V2;
      const int32_t status =
          api->enumerate_devices(enumeration_index, &info);
      /*
       * NO_RESULT is the canonical end-of-enumeration response.  Accept
       * INVALID_ARGUMENT as well for older/synthetic ABI-v2 plugins that
       * historically used it as their terminator.
       */
      if (status == GM_GPU_E_NO_RESULT ||
          status == GM_GPU_E_INVALID_ARGUMENT)
        break;
      if (status != GM_GPU_OK)
        throw std::runtime_error(
            "GPU device enumeration failed");
      if (info.struct_size < sizeof(info) ||
          info.abi_version != GM_GPU_ABI_V2 ||
          (info.capabilities & GM_GPU_CAP_EXECUTOR) == 0u ||
          (info.capabilities & ~api->capabilities) != 0u) {
        throw std::runtime_error(
            "GPU device information is incompatible");
      }
      if (!requested.empty() &&
          requested.find(info.cuda_ordinal) == requested.end()) {
        continue;
      }
      GpuMinerDevice device;
      device.device_index = info.device_index;
      device.cuda_ordinal = info.cuda_ordinal;
      device.capabilities = info.capabilities;
      device.device_uuid = uuid_string(info.device_uuid);
      device.device_name =
          bounded_string(info.device_name, sizeof(info.device_name));
      if (!uuids.insert(device.device_uuid).second)
        throw std::runtime_error(
            "GPU executor reported a duplicate device UUID");
      found_ordinals.insert(device.cuda_ordinal);
      result.push_back(std::move(device));
    }
    if (!requested.empty() &&
        found_ordinals != requested) {
      throw std::runtime_error(
          "one or more selected CUDA ordinals were not found");
    }
    std::sort(
        result.begin(),
        result.end(),
        [](const GpuMinerDevice &left,
           const GpuMinerDevice &right) {
          return left.cuda_ordinal < right.cuda_ordinal;
        });
    return result;
  }

  void cleanup_unstarted() {
    std::string close_failure;
    const bool all_contexts_closed =
        close_worker_contexts(&close_failure);
    workers_.clear();
    dispatcher_.reset();
    allocator_.reset();
    devices_.clear();
    {
      std::lock_guard<std::mutex> lock(control_.mutex);
      control_.running = false;
      control_.stop_requested = false;
      if (!all_contexts_closed &&
          control_.last_error.empty()) {
        control_.last_error = close_failure;
      }
    }
    if (all_contexts_closed)
      loader_.unload();
    else
      loader_.abandon_without_unload();
  }

  mutable std::mutex lifecycle_mutex_;
  PoWProcessor *processor_;
  const GapcoinPrpValidator *supplied_prp_gate_;
  const TrunkPowValidGate *supplied_pow_gate_;
  GapcoinConsensusPrpValidator consensus_prp_gate_;
  GapcoinTrunkPowValidGate consensus_pow_gate_;
  GpuExecutorLoader loader_;
  GpuMiningEngineOptions options_;
  std::vector<GpuMinerDevice> devices_;
  std::unique_ptr<GpuWorkAllocator> allocator_;
  GpuRuntimeMetrics physical_metrics_;
  std::unique_ptr<GpuHitDispatcher> dispatcher_;
  SharedControl control_;
  std::vector<std::unique_ptr<DeviceWorker>> workers_;
};

GpuMiningEngine::GpuMiningEngine(
    PoWProcessor *processor,
    const GapcoinPrpValidator *prp_gate,
    const TrunkPowValidGate *pow_valid_gate)
    : impl_(new Impl(processor, prp_gate, pow_valid_gate)) {}

GpuMiningEngine::~GpuMiningEngine() = default;

bool GpuMiningEngine::start(
    const GpuMiningEngineOptions &options,
    std::string *error) {
  return impl_->start(options, error);
}

bool GpuMiningEngine::publish_template(
    BlockHeader *header,
    std::string *error) {
  return impl_->publish_template(header, error);
}

void GpuMiningEngine::stop() {
  impl_->stop();
}

bool GpuMiningEngine::running() const {
  return impl_->running();
}

std::vector<GpuMinerDevice>
GpuMiningEngine::devices() const {
  return impl_->devices();
}

GpuMiningEngineSnapshot
GpuMiningEngine::snapshot() const {
  return impl_->snapshot();
}

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer
