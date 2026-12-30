#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include "CgbnPrecisionTiers.h"
#include "BitmapFrontierActiveTail.cuh"
#include "PacerRowFinalizeContract.h"
#include "PacerNegativePlaneCache.h"
#include "SparseCrtMacroSieveCache.h"
#include "SparseTailFactorCalendar.cuh"
#include "AstraGeccEuler768.cuh"
#include "AstraCrosscoinX006.cuh"
#include "AstraG1Control.h"
#include "AstraG2Control.h"
#include "MithrilQualifiedActivation.h"
#include "AstraReturnBasis.h"
#include "AstraStartupTrace.h"
#include "AstraPrimeTable.h"
#include "AstraStartupReference.cuh"
#include <atomic>

#if defined(GAPMINER_CUDA_PLUGIN_BUILD)
#include "../ExactHostPrpBatchValidator.h"
#endif

#ifndef GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE
#define GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE 0
#endif

#if GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE
#include "MrBlackwellCiosAtom.cuh"
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <climits>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gmp.h>
#include <cgbn/cgbn.h>

#ifndef GAPMINER_CUDA_WIZZ_S512_ONLY
#define GAPMINER_CUDA_WIZZ_S512_ONLY 0
#endif
#ifndef GAPMINER_CUDA_WIZZ_S1024_ONLY
#define GAPMINER_CUDA_WIZZ_S1024_ONLY 0
#endif
#if GAPMINER_CUDA_WIZZ_S512_ONLY && GAPMINER_CUDA_WIZZ_S1024_ONLY
#error "Only one WIZZ single-shift CUDA specialization may be enabled"
#endif

#include "StripedMontgomerySquareS2.cuh"

/*
 * Laboratory-only causal ceiling.  A build that defines this to 1 omits the
 * synchronous canonical authentication of speculative edge anchors.  It is
 * intentionally compile-time (not a production environment switch), and may
 * only be exercised behind an independent exhaustive-GMP differential replay.
 * Production builds leave it at zero and retain the complete repair path.
 */
#ifndef GAPMINER_E03C5_UNSAFE_SPECULATIVE_CEILING
#define GAPMINER_E03C5_UNSAFE_SPECULATIVE_CEILING 0
#endif

namespace {

constexpr uint32_t kBlockThreads = 128u;
#if GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
constexpr uint32_t kWizzQualifiedShift =
    GAPMINER_CUDA_WIZZ_S1024_ONLY ? 1024u : 512u;
constexpr uint32_t kWizzQualifiedBits =
    GAPMINER_CUDA_WIZZ_S1024_ONLY ? 1280u : 768u;
#endif
constexpr uint32_t kLegacyWindowSize = 4872u;
constexpr uint32_t kMaximumWindowSize = 1u << 20u;
constexpr uint32_t kCrtPrimeCount = 14u;
constexpr uint32_t kDefaultAutotuneMaximumSievePrimes = 20000000u;
constexpr uint32_t kMaximumSievePrimes = 50000000u;
constexpr uint32_t kVerificationTrialDivisionPrimes = 4096u;
constexpr uint32_t kGmp630PrimePrefixCount = 41538u;
constexpr uint64_t kMeritFixedPointScale = 1ull << 48u;
constexpr uint64_t kOccZeroS512Tail16mPayloadFnv[] = {
    UINT64_C(16837917647254112761),
    UINT64_C(2248130136457936231),
    UINT64_C(12290270860571969298),
    UINT64_C(13684945634330555746)};
constexpr uint32_t kOccZeroPrimeCount = 16000000u;
constexpr uint32_t kOccZeroTailFirst = 1000000u;
constexpr uint32_t kOccZeroCrtPrimeCount = 74u;
constexpr uint32_t kOccZeroRankCount = 761u;
constexpr uint32_t kOccZeroScanEnd = 11319u;
constexpr uint32_t kOccZeroWindowSize = kOccZeroScanEnd - 1u;
constexpr uint32_t kOccZeroLastPrime = 295075147u;

__device__ __forceinline__ uint32_t rotating_anchor_rank_device(
    uint64_t hazard_index) {
  const uint64_t block = hazard_index / kOccZeroRankCount;
  const uint32_t slot =
      static_cast<uint32_t>(hazard_index % kOccZeroRankCount);
  uint64_t mixed = block + UINT64_C(0x9e3779b97f4a7c15);
  mixed = (mixed ^ (mixed >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
  mixed = (mixed ^ (mixed >> 27u)) * UINT64_C(0x94d049bb133111eb);
  mixed ^= mixed >> 31u;
  const uint32_t multiplier =
      1u + static_cast<uint32_t>(mixed % (kOccZeroRankCount - 1u));
  const uint32_t translation = static_cast<uint32_t>(
      (mixed >> 32u) % kOccZeroRankCount);
  return static_cast<uint32_t>(
      (static_cast<uint64_t>(multiplier) * slot + translation) %
      kOccZeroRankCount);
}
constexpr char kCrtOffsetText[] = "9009257614514959";
constexpr uint32_t kHashWords[8] = {
    0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u,
    0xa4093822u, 0x299f31d0u, 0x082efa98u, 0x9e3779b9u};

bool occ_zero_payload_is_allowlisted(uint64_t payload_fnv) {
  for (const uint64_t expected : kOccZeroS512Tail16mPayloadFnv) {
    if (payload_fnv == expected)
      return true;
  }
  return false;
}

struct CgbnParameters {
  static constexpr uint32_t TPB = kBlockThreads;
  static constexpr uint32_t MAX_ROTATION = 4u;
  static constexpr uint32_t SHM_LIMIT = 0u;
  static constexpr bool CONSTANT_TIME = false;
};

struct ScopedMpz {
  ScopedMpz() { mpz_init(value); }
  ~ScopedMpz() { mpz_clear(value); }
  ScopedMpz(const ScopedMpz &) = delete;
  ScopedMpz &operator=(const ScopedMpz &) = delete;
  mpz_t value;
};

bool gmp_base_two_euler_jacobi(mpz_srcptr candidate,
                               mpz_ptr exponent,
                               mpz_ptr residue,
                               mpz_ptr expected) {
  if (candidate == nullptr || mpz_cmp_ui(candidate, 2u) < 0)
    return false;
  if (mpz_cmp_ui(candidate, 2u) == 0)
    return true;
  if (mpz_even_p(candidate) != 0)
    return false;
  mpz_sub_ui(exponent, candidate, 1u);
  mpz_fdiv_q_2exp(exponent, exponent, 1u);
  mpz_set_ui(residue, 2u);
  mpz_powm(residue, residue, exponent, candidate);
  const unsigned long modulo_eight = mpz_fdiv_ui(candidate, 8u);
  if (modulo_eight == 1u || modulo_eight == 7u)
    return mpz_cmp_ui(residue, 1u) == 0;
  mpz_sub_ui(expected, candidate, 1u);
  return mpz_cmp(residue, expected) == 0;
}

struct CandidateDescriptor {
  uint64_t hazard;
  uint32_t offset;
  uint32_t reserved;
};

#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
/*
 * Compile-time-isolated receipts for the speculative-retirement falsifier.
 * These types and every branch that consumes them are absent from the DLL and
 * the standalone production benchmark unless the dedicated harness includes
 * this translation unit with the macro above.
 */
struct HarnessDescriptorIdentity {
  CandidateDescriptor descriptor{};
  uint32_t canonical_rank = 0u;
  uint32_t ordinal = 0u;
};

struct HarnessRowPartition {
  uint32_t raw_count = 0u;
  uint32_t sieve_rejected_count = 0u;
  uint32_t survivor_count = 0u;
};

struct HarnessSieveCapture {
  uint64_t origin = 0u;
  uint32_t raw_count = 0u;
  uint32_t d2h_copy_count = 0u;
  uint32_t explicit_sync_count = 0u;
  double upstream_d2h_wall_seconds = 0.0;
  double internal_d2h_wall_seconds = 0.0;
  double capture_d2h_wall_seconds = 0.0;
  double capture_total_wall_seconds = 0.0;
  std::vector<uint32_t> canonical_offsets;
  std::vector<uint8_t> dispositions_by_row_rank;
  std::vector<HarnessRowPartition> rows;
  std::vector<HarnessDescriptorIdentity> survivors;
};

struct HarnessBatchReceipt {
  std::vector<uint8_t> results;
  uint32_t positive_count = 0u;
  uint32_t h2d_copy_count = 0u;
  uint32_t d2h_copy_count = 0u;
  uint32_t explicit_sync_count = 0u;
  double setup_wall_seconds = 0.0;
  double h2d_wall_seconds = 0.0;
  double kernel_gpu_seconds = 0.0;
  double d2h_wall_seconds = 0.0;
  double total_wall_seconds = 0.0;
};
#endif

constexpr uint32_t kInvalidCandidateLocalRow = UINT32_MAX;
constexpr uint32_t kInvalidSparseCrtRank = UINT32_MAX;
constexpr uint32_t kPacerOffsetBinWidth = 128u;
constexpr uint32_t kPacerOffsetBinCount = 89u;
constexpr uint8_t kPacerOffsetBinPriority[kPacerOffsetBinCount] = {
    1, 56, 27, 0, 39, 21, 25, 23, 33, 60, 7, 15, 72, 8, 37,
    71, 64, 87, 75, 12, 88, 6, 68, 55, 35, 81, 28, 79, 58, 63,
    52, 20, 19, 32, 13, 85, 48, 70, 66, 2, 53, 36, 65, 3, 67,
    29, 74, 22, 9, 45, 40, 42, 43, 44, 30, 61, 5, 62, 86, 84,
    77, 31, 4, 10, 38, 80, 73, 14, 26, 50, 76, 24, 18, 78, 11,
    41, 49, 54, 59, 34, 57, 47, 17, 82, 69, 51, 46, 83, 16};

enum : uint32_t {
  kSparseCrtRowActive = 0u,
  kSparseCrtRowEmpty = 1u,
  kSparseCrtRowNonempty = 2u,
  kSparseCrtRowSkipped = 3u
};

/*
 * A bounded rank-major work queue.  The queue itself is implicit: ticket t
 * names (rank=t/row_count,row=t%row_count).  Keeping the header on-device and
 * tagging both it and every row prevents a rebound generation from consuming
 * state left by an older launch.  It also avoids materializing or scanning a
 * dense descriptor array.
 */
struct SparseCrtQueueState {
  uint64_t generation;
  unsigned long long next_ticket;
  unsigned long long ticket_count;
};

struct PacerFinalizeSummary {
  uint32_t reconstructed_positive_count;
  uint32_t terminal_nonempty_rows;
  uint32_t actual_test_count;
  uint32_t physical_positive_count;
  uint32_t stale_generation_count;
  uint32_t integrity_error_count;
};

/*
 * Internal prepared-input contract for the pinned GMP-6.3.0 endpoint
 * predicate.  Preparation remains a host responsibility: in particular,
 * perfect-square detection, Selfridge D selection and GMP's default-state
 * extra MR base generation must never be approximated by this CUDA path.
 *
 * `mr_odd` and `lucas_odd` are respectively the odd parts of n-1 and n+1.
 * The pointed-to mpz values only need to remain alive for the duration of
 * classify_gmp630_prp(), which copies them before launching CUDA work.
 */
enum class Gmp630PreparedPrecheck : uint32_t {
  Ready = 0u,
  Composite = 1u,
  Unknown = 2u
};

enum class Gmp630PrpVerdict : uint8_t {
  Unknown = 0u,
  Composite = 1u,
  Gmp630Probable = 2u,
  ArithmeticError = 3u
};

struct Gmp630PreparedPrpInput {
  mpz_srcptr n = nullptr;
  mpz_srcptr mr_odd = nullptr;
  mpz_srcptr lucas_odd = nullptr;
  mpz_srcptr extra_mr_base = nullptr;
  int64_t selfridge_d = 0;
  int64_t selfridge_q = 0;
  uint32_t mr_v2 = 0u;
  uint32_t lucas_v2 = 0u;
  Gmp630PreparedPrecheck precheck =
      Gmp630PreparedPrecheck::Unknown;
  uint32_t source_index = 0u;
};

struct Gmp630PrpClassification {
  uint32_t source_index = 0u;
  Gmp630PrpVerdict verdict = Gmp630PrpVerdict::Unknown;
};

#if defined(GAPMINER_CUDA_PLUGIN_BUILD)
class SharedExactHostMicrobatch {
 public:
  static SharedExactHostMicrobatch &instance() {
    static SharedExactHostMicrobatch coordinator;
    return coordinator;
  }

  std::vector<Gmp630PrpClassification> classify(
      const std::vector<gapminer::gpu::LittleEndianWords> &values) {
    Request request;
    request.values = &values;
    std::unique_lock<std::mutex> lock(mutex_);
    pending_.push_back(&request);
    condition_.notify_all();
    while (!request.completed) {
      if (!leader_active_) {
        leader_active_ = true;
        const auto deadline =
            std::chrono::steady_clock::now() +
            std::chrono::microseconds(500);
        for (;;) {
          std::size_t candidate_count = 0u;
          for (const Request *pending : pending_)
            candidate_count += pending->values->size();
          if (candidate_count >= 128u ||
              std::chrono::steady_clock::now() >= deadline)
            break;
          condition_.wait_until(lock, deadline);
        }

        std::vector<Request *> batch;
        batch.swap(pending_);
        lock.unlock();
        std::exception_ptr failure;
        std::vector<std::vector<Gmp630PrpClassification>> split;
        try {
          std::size_t total = 0u;
          for (const Request *entry : batch)
            total += entry->values->size();
          std::vector<gapminer::gpu::LittleEndianWords> combined;
          combined.reserve(total);
          for (const Request *entry : batch) {
            combined.insert(
                combined.end(),
                entry->values->begin(),
                entry->values->end());
          }
          const auto result = validator_.validate(UINT64_C(1), combined);
          if (result.status !=
                  gapminer::gpu::ExactHostPrpBatchValidator::Status::
                      kComplete ||
              result.probable_prime_in_input_order.size() != combined.size()) {
            throw std::runtime_error(
                "shared exact host microbatch did not complete");
          }
          split.reserve(batch.size());
          std::size_t cursor = 0u;
          for (const Request *entry : batch) {
            std::vector<Gmp630PrpClassification> classifications(
                entry->values->size());
            for (std::size_t index = 0u;
                 index < classifications.size();
                 ++index) {
              classifications[index].source_index =
                  static_cast<uint32_t>(index);
              classifications[index].verdict =
                  result.probable_prime_in_input_order[cursor++] != 0u
                      ? Gmp630PrpVerdict::Gmp630Probable
                      : Gmp630PrpVerdict::Composite;
            }
            split.push_back(std::move(classifications));
          }
        } catch (...) {
          failure = std::current_exception();
        }
        lock.lock();
        for (std::size_t index = 0u; index < batch.size(); ++index) {
          if (failure != nullptr) {
            batch[index]->failure = failure;
          } else {
            batch[index]->result = std::move(split[index]);
          }
          batch[index]->completed = true;
        }
        leader_active_ = false;
        condition_.notify_all();
      } else {
        condition_.wait(lock);
      }
    }
    if (request.failure != nullptr)
      std::rethrow_exception(request.failure);
    return std::move(request.result);
  }

 private:
  struct Request {
    const std::vector<gapminer::gpu::LittleEndianWords> *values = nullptr;
    std::vector<Gmp630PrpClassification> result;
    std::exception_ptr failure;
    bool completed = false;
  };

  SharedExactHostMicrobatch()
      : validator_([]() {
          gapminer::gpu::ExactHostPrpBatchValidator::Options options;
          options.worker_threads =
              gapminer::gpu::ExactHostPrpBatchValidator::
                  maximum_worker_threads();
          options.maximum_values_per_batch = 65536u;
          return options;
        }()) {
    validator_.begin_generation(UINT64_C(1));
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  std::vector<Request *> pending_;
  bool leader_active_ = false;
  gapminer::gpu::ExactHostPrpBatchValidator validator_;
};
#endif

struct Gmp630OwnedPreparedPrp {
  ScopedMpz n;
  ScopedMpz mr_odd;
  ScopedMpz lucas_odd;
  ScopedMpz extra_mr_base;
  ScopedMpz temporary;
  ScopedMpz random_range;
};

struct ScopedGmpRandState {
  ScopedGmpRandState() { gmp_randinit_default(value); }
  ~ScopedGmpRandState() { gmp_randclear(value); }
  ScopedGmpRandState(const ScopedGmpRandState &) = delete;
  ScopedGmpRandState &operator=(const ScopedGmpRandState &) = delete;
  gmp_randstate_t value;
};

/*
 * Prepare exactly the public-arithmetic shape used by GMP 6.3.0's
 * mpz_millerrabin(n, 25): square gate, first Selfridge D in GMP order, and
 * the extra MR base produced by a fresh default random state.  Keeping this
 * routine beside the CUDA contract prevents production callers from
 * inventing a merely shape-compatible D/Q/base tuple.
 */
void prepare_gmp630_prp(
    mpz_srcptr candidate,
    uint32_t source_index,
    Gmp630OwnedPreparedPrp *owned,
    Gmp630PreparedPrpInput *prepared) {
  prepared->source_index = source_index;
  prepared->precheck = Gmp630PreparedPrecheck::Unknown;
  if (candidate == nullptr || owned == nullptr ||
      mpz_cmp_ui(candidate, 3u) <= 0 ||
      mpz_even_p(candidate) != 0) {
    return;
  }

  mpz_set(owned->n.value, candidate);
  mpz_sub_ui(owned->temporary.value, candidate, 1u);
  const mp_bitcnt_t mr_v2 =
      mpz_scan1(owned->temporary.value, 0u);
  mpz_fdiv_q_2exp(
      owned->mr_odd.value, owned->temporary.value, mr_v2);
  mpz_add_ui(owned->temporary.value, candidate, 1u);
  const mp_bitcnt_t lucas_v2 =
      mpz_scan1(owned->temporary.value, 0u);
  mpz_fdiv_q_2exp(
      owned->lucas_odd.value,
      owned->temporary.value,
      lucas_v2);
  if (mr_v2 > UINT32_MAX || lucas_v2 > UINT32_MAX)
    return;

  prepared->n = owned->n.value;
  prepared->mr_odd = owned->mr_odd.value;
  prepared->lucas_odd = owned->lucas_odd.value;
  prepared->mr_v2 = static_cast<uint32_t>(mr_v2);
  prepared->lucas_v2 = static_cast<uint32_t>(lucas_v2);

  if (mpz_perfect_square_p(candidate) != 0) {
    prepared->precheck = Gmp630PreparedPrecheck::Composite;
    return;
  }

  /*
   * GMP 6.3.0 creates a fresh, deliberately unseeded default state for this
   * one additional MR pass.  Reproducing that sequence is part of the pinned
   * predicate, not a source of mining entropy.
   */
  mpz_fdiv_q_2exp(owned->random_range.value, candidate, 1u);
  mpz_sub_ui(
      owned->random_range.value, owned->random_range.value, 2u);
  {
    ScopedGmpRandState random;
    mpz_urandomm(
        owned->extra_mr_base.value,
        random.value,
        owned->random_range.value);
  }
  mpz_add_ui(
      owned->extra_mr_base.value,
      owned->extra_mr_base.value,
      3u);
  prepared->extra_mr_base = owned->extra_mr_base.value;

  static const long initial_d[] =
      {5l, -7l, -11l, 13l, -15l, 17l};
  long selected_d = 0l;
  for (const long value : initial_d) {
    const int jacobi = mpz_si_kronecker(value, candidate);
    if (jacobi == -1) {
      selected_d = value;
      break;
    }
    if (jacobi == 0) {
      prepared->precheck = Gmp630PreparedPrecheck::Composite;
      return;
    }
  }
  unsigned long magnitude = 19ul;
  unsigned long increment = 4ul;
  while (selected_d == 0l) {
    /*
     * The CUDA small-value path is presently limited to 32-bit magnitudes.
     * Fail open to canonical GMP instead of truncating an otherwise valid D.
     */
    if (magnitude >
        std::min<unsigned long>(
            static_cast<unsigned long>(LONG_MAX),
            static_cast<unsigned long>(UINT32_MAX))) {
      return;
    }
    /* GMP encodes the Selfridge sign in bit 1 of the odd magnitude. */
    const long value =
        (magnitude & 2ul) != 0u
            ? -static_cast<long>(magnitude)
            : static_cast<long>(magnitude);
    const int jacobi = mpz_si_kronecker(value, candidate);
    if (jacobi == -1) {
      selected_d = value;
      break;
    }
    if (jacobi == 0) {
      prepared->precheck = Gmp630PreparedPrecheck::Composite;
      return;
    }
    magnitude += increment;
    increment = 6ul - increment;
  }

  const int64_t d = static_cast<int64_t>(selected_d);
  const int64_t q = (1 - d) / 4;
  const uint64_t abs_q =
      q < 0 ? static_cast<uint64_t>(-q)
            : static_cast<uint64_t>(q);
  if (abs_q > UINT32_MAX)
    return;
  prepared->selfridge_d = d;
  prepared->selfridge_q = q;
  prepared->precheck = Gmp630PreparedPrecheck::Ready;
}

/*
 * Internal-only GPU-to-host compaction records.  They never cross the public
 * executor ABI: the host still emits only fully reconstructed and GMP-gated
 * gm_gpu_candidate_record_v2 observations.
 *
 * A selected run is a maximal contiguous range of selected hazards.  Empty
 * selected hazards deliberately stay inside the run; an unselected hazard is
 * a hard boundary because a base-2-positive blocker was not evaluated there.
 */
struct GapSelectedRun {
  uint32_t first_hazard;
  uint32_t end_hazard;
};

enum GapSparseFlags : uint32_t {
  kGapSparseOpenTail = 1u
};

struct GapSparseDescriptor {
  CandidateDescriptor candidate;
  uint32_t run_id;
  uint32_t flags;
};


/*
 * CGBN's stock report helper uses cudaMallocManaged() and dereferences that
 * allocation directly on the CPU.  On WDDM, a later host read after a CGBN
 * kernel can fault while UVM migrates the page (0xc0000006/C0000022).  The
 * report is device state, so keep it in ordinary device memory and cross the
 * boundary only through explicit, checked cudaMemcpy operations.
 */
std::mutex cgbn_report_allocation_mutex;

std::string cuda_error_description(cudaError_t status) {
  const char *message = cudaGetErrorString(status);
  if (message != nullptr && message[0] != '\0')
    return message;
  return "code " + std::to_string(static_cast<int>(status)) +
         " (message unavailable)";
}

void reset_cgbn_report_checked(cgbn_error_report_t *report);

void allocate_cgbn_report_checked(cgbn_error_report_t **report) {
  if (report == nullptr)
    throw std::invalid_argument("CGBN report output is null");
  std::lock_guard<std::mutex> lock(cgbn_report_allocation_mutex);
  void *storage = nullptr;
  const cudaError_t status = cudaMalloc(
      &storage, sizeof(cgbn_error_report_t));
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("CUDA error: ") +
        cuda_error_description(status) +
        " while allocating the device CGBN report");
  }
  if (storage == nullptr)
    throw std::runtime_error(
        "cudaMalloc returned a null CGBN report");
  *report = static_cast<cgbn_error_report_t *>(storage);
  try {
    reset_cgbn_report_checked(*report);
  } catch (...) {
    cudaFree(*report);
    *report = nullptr;
    throw;
  }
}

cgbn_error_report_t make_reset_cgbn_report() {
  cgbn_error_report_t snapshot{};
  snapshot._error = cgbn_no_error;
  snapshot._instance = UINT32_MAX;
  snapshot._threadIdx.x = UINT32_MAX;
  snapshot._threadIdx.y = UINT32_MAX;
  snapshot._threadIdx.z = UINT32_MAX;
  snapshot._blockIdx.x = UINT32_MAX;
  snapshot._blockIdx.y = UINT32_MAX;
  snapshot._blockIdx.z = UINT32_MAX;
  return snapshot;
}

void reset_cgbn_report_checked(cgbn_error_report_t *report) {
  if (report == nullptr)
    throw std::invalid_argument("CGBN report reset received null storage");
  const cgbn_error_report_t snapshot = make_reset_cgbn_report();
  const cudaError_t status = cudaMemcpy(
      report,
      &snapshot,
      sizeof(snapshot),
      cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("CUDA error: ") +
        cuda_error_description(status) +
        " while resetting the device CGBN report");
  }
}

cgbn_error_report_t read_cgbn_report_checked(
    const cgbn_error_report_t *report) {
  if (report == nullptr)
    throw std::invalid_argument("CGBN report read received null storage");
  cgbn_error_report_t snapshot{};
  const cudaError_t status = cudaMemcpy(
      &snapshot,
      report,
      sizeof(snapshot),
      cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("CUDA error: ") +
        cuda_error_description(status) +
        " while reading the device CGBN report");
  }
  return snapshot;
}

struct Options {
  std::string mode;
  std::string fermat_core = "auto";
  std::string sieve_core = "auto";
  std::string residue_core = "reciprocal";
  std::string crt_pattern = "fixed";
  std::string crt_file;
  std::string prime_cache;
  std::string hash_hex;
  uint32_t fermat_window_bits = 0u;
  uint32_t cgbn_tpi = 0u;
  int device = 0;
  uint32_t shift = 64u;
  uint32_t sieve_primes = kDefaultAutotuneMaximumSievePrimes;
  bool sieve_primes_explicit = false;
  uint32_t hazards = 512u;
  bool hazards_explicit = false;
  uint32_t crt_tail_round = 0u;
  uint32_t window_size = 0u;
  double target_merit = 20.0;
  double select_percent = 100.0;
  std::string selection_policy = "ranked";
  double warmup_seconds = 2.0;
  double measure_seconds = 10.0;
  uint32_t repeats = 1u;
  uint32_t verify = 256u;
  uint64_t exact_target_override = 0u;
  std::string json_path;

  /*
   * Executor-only input.  The production ABI has already authenticated the
   * CRT lattice, row and scan range before they reach this imported research
   * pipeline.  Keeping the values as LE32 words avoids a second, divergent
   * CRT-file/parser path inside the DLL.
   *
   * This mode is deliberately a bounded consecutive-row range evaluator:
   * base is the first integer of row zero, step advances one CRT row, and the
   * active hazard count selects how many rows execute.  It never selects a
   * START or runs progressive CRT.
   */
  bool external_crt_range = false;
  bool external_crt_minimal_witness_decisions = false;
  /*
   * Default-off executor bridge: interpret every external CRT row as an
   * independent integer interval for the exact gap-start compactor.  CRT
   * rows are distinct residue classes, so adjacent row ordinals must never
   * be joined as consecutive integer windows.
   */
  bool external_crt_independent_gap_rows = false;
  /*
   * Exact two-survivor lane.  The imported base is the certified left
   * endpoint; the only other admissible value is window_size-1.  This flag is
   * part of the cached pipeline shape so the endpoint scratch/result storage
   * can never be reinterpreted as a historical CRT frontier.
   */
  bool external_crt_certified_endpoint_pairs = false;
  /*
   * Exact dynamic certificate: test the fixed left anchor first, then scan
   * every CRT survivor in the open interval before the right endpoint may be
   * published.  This changes scheduling only; it never weakens the gap
   * predicate.  It requires the reconstructed sparse CRT rank domain.
   */
  bool external_crt_anchored_endpoint_fallback = false;
  bool force_generic_base_two = false;
  std::vector<uint32_t> external_base_words_le;
  std::vector<uint32_t> external_step_words_le;
  /* Number of complete consecutive rows addressable from external_base. */
  uint64_t external_hazard_space = 0u;
};

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    const cudaError_t error__ = (call);                                      \
    if (error__ != cudaSuccess) {                                            \
      throw std::runtime_error(std::string("CUDA error: ") +                 \
                               cuda_error_description(error__) + " at " +     \
                               __FILE__ + ":" + std::to_string(__LINE__));    \
    }                                                                        \
  } while (false)

__global__ void initialize_bitmaps(const uint32_t *template_words,
                                   uint32_t *bitmaps,
                                   uint32_t hazard_count,
                                   uint32_t bitmap_words) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = hazard_count * bitmap_words;
  if (index >= total)
    return;
  bitmaps[index] = template_words[index % bitmap_words];
}

__global__ void prepare_batch_base(const uint32_t *base,
                                   const uint32_t *base_step,
                                   uint32_t *batch_base,
                                   uint32_t word_count,
                                   uint64_t hazard_origin) {
  if (blockIdx.x != 0u || threadIdx.x != 0u)
    return;

  for (uint32_t index = 0u; index < word_count; ++index)
    batch_base[index] = base[index];

  const uint32_t hazard_low =
      static_cast<uint32_t>(hazard_origin);
  const uint32_t hazard_high =
      static_cast<uint32_t>(hazard_origin >> 32u);
  uint64_t carry = 0u;
  for (uint32_t index = 0u; index < word_count; ++index) {
    const uint64_t product =
        static_cast<uint64_t>(base_step[index]) *
            hazard_low +
        carry;
    const uint64_t sum =
        static_cast<uint64_t>(batch_base[index]) +
        static_cast<uint32_t>(product);
    batch_base[index] = static_cast<uint32_t>(sum);
    carry = (product >> 32u) + (sum >> 32u);
  }
  carry = 0u;
  for (uint32_t index = 0u;
       index + 1u < word_count;
       ++index) {
    const uint64_t product =
        static_cast<uint64_t>(base_step[index]) *
            hazard_high +
        carry;
    const uint32_t destination = index + 1u;
    const uint64_t sum =
        static_cast<uint64_t>(batch_base[destination]) +
        static_cast<uint32_t>(product);
    batch_base[destination] = static_cast<uint32_t>(sum);
    carry = (product >> 32u) + (sum >> 32u);
  }
}

__device__ __forceinline__ uint32_t reduce_u64_by_u32_reciprocal(
    uint64_t value,
    uint32_t modulus,
    uint64_t reciprocal) {
  // reciprocal=floor((2^64-1)/modulus).  The high half of value*reciprocal
  // underestimates floor(value/modulus) by at most one, so one conditional
  // subtraction produces the exact remainder.  This replaces a variable
  // 64-bit division in every Horner limb with one MUL.HI plus MAD/add work.
  const uint64_t quotient = __umul64hi(value, reciprocal);
  uint64_t remainder =
      value - quotient * static_cast<uint64_t>(modulus);
  if (remainder >= modulus)
    remainder -= modulus;
  return static_cast<uint32_t>(remainder);
}

__global__ void prepare_static_residues_division(
    const uint32_t *primes,
    uint32_t prime_count,
    const uint32_t *base_words,
    const uint32_t *step_words,
    uint32_t word_count,
    uint32_t *base_residues,
    uint32_t *step_residues) {
  const uint32_t index =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= prime_count)
    return;
  const uint32_t prime = primes[index];
  uint32_t remainder = 0u;
  uint32_t step_remainder = 0u;
  for (uint32_t word = word_count; word != 0u; --word) {
    remainder = static_cast<uint32_t>(
        ((static_cast<uint64_t>(remainder) << 32u) |
         base_words[word - 1u]) %
        prime);
    step_remainder = static_cast<uint32_t>(
        ((static_cast<uint64_t>(step_remainder) << 32u) |
         step_words[word - 1u]) %
        prime);
  }
  base_residues[index] = remainder;
  step_residues[index] = step_remainder;
}

__global__ void prepare_static_residues_reciprocal(
    const uint32_t *primes,
    uint32_t prime_count,
    const uint32_t *base_words,
    const uint32_t *step_words,
    uint32_t word_count,
    uint32_t *base_residues,
    uint32_t *step_residues) {
  const uint32_t index =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= prime_count)
    return;
  const uint32_t prime = primes[index];
  // Pay for one division per prime/work instead of two divisions per
  // big-integer limb.  For 1280-bit base and step values this changes
  // 80 variable divisions into one division and 80 exact reciprocal reduces.
  const uint64_t reciprocal =
      0xffffffffffffffffull / static_cast<uint64_t>(prime);
  uint32_t remainder = 0u;
  uint32_t step_remainder = 0u;
  for (uint32_t word = word_count;
       word != 0u;
       --word) {
    const uint64_t base_accumulator =
        (static_cast<uint64_t>(remainder) << 32u) |
        base_words[word - 1u];
    remainder = reduce_u64_by_u32_reciprocal(
        base_accumulator, prime, reciprocal);
    const uint64_t step_accumulator =
        (static_cast<uint64_t>(step_remainder) << 32u) |
        step_words[word - 1u];
    step_remainder = reduce_u64_by_u32_reciprocal(
        step_accumulator, prime, reciprocal);
  }
  base_residues[index] = remainder;
  step_residues[index] = step_remainder;
}

__global__ void prepare_base_residues_reciprocal(
    const uint32_t *primes,
    uint32_t prime_count,
    const uint32_t *base_words,
    uint32_t word_count,
    uint32_t *base_residues) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= prime_count)
    return;
  const uint32_t prime = primes[index];
  const uint64_t reciprocal =
      0xffffffffffffffffull / static_cast<uint64_t>(prime);
  uint32_t remainder = 0u;
  for (uint32_t word = word_count; word != 0u; --word) {
    const uint64_t accumulator =
        (static_cast<uint64_t>(remainder) << 32u) |
        base_words[word - 1u];
    remainder = reduce_u64_by_u32_reciprocal(
        accumulator, prime, reciprocal);
  }
  base_residues[index] = remainder;
}

__global__ void advance_base_residues_by_step_quotient(
    const uint32_t *primes,
    uint32_t prime_count,
    const uint32_t *quotient_words,
    uint32_t quotient_word_count,
    uint32_t quotient_is_negative,
    const uint32_t *step_residues,
    uint32_t *base_residues) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= prime_count)
    return;
  const uint32_t prime = primes[index];
  const uint64_t reciprocal =
      0xffffffffffffffffull / static_cast<uint64_t>(prime);
  uint32_t quotient_remainder = 0u;
  for (uint32_t word = quotient_word_count; word != 0u; --word) {
    const uint64_t accumulator =
        (static_cast<uint64_t>(quotient_remainder) << 32u) |
        quotient_words[word - 1u];
    quotient_remainder = reduce_u64_by_u32_reciprocal(
        accumulator, prime, reciprocal);
  }
  const uint32_t delta = static_cast<uint32_t>(
      (static_cast<uint64_t>(quotient_remainder) *
       step_residues[index]) % prime);
  uint64_t updated = base_residues[index];
  updated += quotient_is_negative != 0u
                 ? static_cast<uint64_t>(prime) - delta
                 : delta;
  if (updated >= prime)
    updated -= prime;
  base_residues[index] = static_cast<uint32_t>(updated);
}

__global__ void prepare_batch_residues(
    const uint32_t *primes,
    const uint32_t *base_residues,
    const uint32_t *step_residues,
    uint64_t hazard_origin,
    uint32_t prime_count,
    uint32_t *batch_base_residues) {
  const uint32_t index =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= prime_count)
    return;
  const uint32_t prime = primes[index];
  const uint32_t origin_mod =
      static_cast<uint32_t>(hazard_origin % prime);
  batch_base_residues[index] = static_cast<uint32_t>(
      (static_cast<uint64_t>(base_residues[index]) +
       static_cast<uint64_t>(origin_mod) *
           step_residues[index]) %
      prime);
}

__global__ void mark_composites(const uint32_t *primes,
                                const uint32_t *base_residues,
                                const uint32_t *step_residues,
                                uint32_t first_prime,
                                uint32_t prime_count,
                                uint64_t hazard_origin,
                                uint32_t hazard_count,
                                uint32_t *bitmaps,
                                uint32_t window_size,
                                uint32_t bitmap_words) {
  const uint32_t prime_index =
      first_prime + blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t local_hazard = blockIdx.y;
  if (prime_index >= prime_count || local_hazard >= hazard_count)
    return;

  const uint32_t prime = primes[prime_index];
  const uint64_t hazard = hazard_origin + local_hazard;
  const uint32_t hazard_mod = static_cast<uint32_t>(hazard % prime);
  const uint32_t residue = static_cast<uint32_t>(
      (static_cast<uint64_t>(base_residues[prime_index]) +
       static_cast<uint64_t>(hazard_mod) *
           step_residues[prime_index]) %
      prime);
  uint32_t offset = residue == 0u ? 0u : prime - residue;
  uint32_t *bitmap = bitmaps + local_hazard * bitmap_words;
  for (; offset < window_size; offset += prime)
    atomicOr(bitmap + (offset >> 5u), 1u << (offset & 31u));
}

__device__ __forceinline__ uint32_t
modulo_search_euclid_u32(uint32_t p,
                         uint32_t a,
                         uint32_t l,
                         uint32_t r) {
  uint32_t stack_p[64];
  uint32_t stack_a[64];
  uint32_t stack_l[64];
  uint32_t depth = 0u;
  uint64_t result = 0u;

  while (true) {
    const uint32_t delta = r - l;
    if (a > (p >> 1u)) {
      l += delta;
      a = p - a;
      l = p - l;
    }

    const uint32_t l_div = (l - 1u) / a;
    const uint32_t l_mod = l - l_div * a;
    const uint32_t r_mod = l_mod + delta;
    if (r_mod >= a) {
      result = static_cast<uint64_t>(l_div) + 1u;
      break;
    }

    stack_p[depth] = p;
    stack_a[depth] = a;
    stack_l[depth] = l;
    ++depth;
    const uint32_t new_a = a - (p % a);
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
  return static_cast<uint32_t>(result);
}

__global__ void mark_composites_combined_euclid(
    const uint32_t *primes,
    const uint32_t *batch_base_residues,
    const uint32_t *step_residues,
    uint32_t first_prime,
    uint32_t prime_count,
    uint32_t hazard_count,
    uint32_t *bitmaps,
    uint32_t window_size,
    uint32_t bitmap_words) {
  const uint32_t prime_index =
      first_prime + blockIdx.x * blockDim.x + threadIdx.x;
  if (prime_index >= prime_count)
    return;

  const uint32_t prime = primes[prime_index];
  const uint32_t step = step_residues[prime_index];
  if (step == 0u) {
    // A CRT modulus can contain this prime. Its residue is identical in
    // every row; the Euclidean first-hit solver requires a nonzero step.
    const uint32_t residue = batch_base_residues[prime_index];
    const uint32_t first = residue == 0u ? 0u : prime - residue;
    for (uint32_t hazard = 0u; hazard < hazard_count; ++hazard) {
      for (uint32_t offset = first; offset < window_size; offset += prime) {
        atomicOr(bitmaps + static_cast<size_t>(hazard) * bitmap_words +
                     (offset >> 5u),
                 1u << (offset & 31u));
      }
    }
    return;
  }
  const uint32_t limit = window_size - 1u;
  uint32_t modulo = static_cast<uint32_t>(
      (static_cast<uint64_t>(
           batch_base_residues[prime_index]) +
       limit) %
      prime);
  const uint32_t initial_modulo = modulo;
  uint32_t hazard = 0u;

  while (hazard < hazard_count) {
    if (modulo <= limit) {
      const uint32_t offset = limit - modulo;
      atomicOr(bitmaps +
                   static_cast<size_t>(hazard) * bitmap_words +
                   (offset >> 5u),
               1u << (offset & 31u));
      ++hazard;
      if (hazard >= hazard_count)
        return;
      modulo += step;
      if (modulo >= prime)
        modulo -= prime;
      continue;
    }

    const uint32_t low = prime - modulo;
    const uint32_t high = low + limit;
    hazard += modulo_search_euclid_u32(
        prime, step, low, high);
    if (hazard >= hazard_count)
      return;
    modulo = static_cast<uint32_t>(
        (static_cast<uint64_t>(step) * hazard +
         initial_modulo) %
        prime);
  }
}

__global__ void count_candidates(const uint32_t *bitmaps,
                                 uint32_t hazard_count,
                                 uint32_t window_size,
                                 uint32_t bitmap_words,
                                 uint32_t *candidate_counts) {
  const uint32_t local_hazard = blockIdx.x;
  if (local_hazard >= hazard_count)
    return;
  const uint32_t *bitmap = bitmaps + local_hazard * bitmap_words;
  const uint32_t scan_words =
      (window_size + 31u) / 32u;
  uint32_t local_count = 0u;
  for (uint32_t word_index = threadIdx.x;
       word_index < scan_words;
       word_index += blockDim.x) {
    uint32_t valid_mask = 0xffffffffu;
    if (word_index + 1u == scan_words &&
        (window_size & 31u) != 0u) {
      valid_mask = (1u << (window_size & 31u)) - 1u;
    }
    local_count +=
        __popc((~bitmap[word_index]) & valid_mask);
  }

  __shared__ uint32_t reduction[256];
  reduction[threadIdx.x] = local_count;
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2u;
       stride != 0u;
       stride >>= 1u) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] +=
          reduction[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0u)
    candidate_counts[local_hazard] = reduction[0];
}

__global__ void compact_candidates_indexed(
    const uint32_t *bitmaps,
    uint64_t hazard_origin,
    uint32_t hazard_count,
    CandidateDescriptor *descriptors,
    const uint32_t *candidate_offsets,
    const uint32_t *selected_candidate_counts,
    uint32_t *candidate_cursors,
    uint32_t window_size,
    uint32_t bitmap_words) {
  const uint32_t local_hazard = blockIdx.x;
  if (local_hazard >= hazard_count)
    return;
  if (selected_candidate_counts[local_hazard] == 0u)
    return;
  const uint32_t *bitmap =
      bitmaps + local_hazard * bitmap_words;
  const uint32_t output_base =
      candidate_offsets[local_hazard];
  /*
   * Sieve survivors are sparse, but the previous implementation performed
   * one contended global atomicAdd per survivor.  Each block owns exactly
   * one hazard row, so reserve a contiguous output slice once per active
   * warp and assign its live lanes ranks within that slice.  The row-local
   * cursor still reaches exactly selected_candidate_counts[local_hazard];
   * only the unspecified intra-row descriptor order changes (the old
   * atomic implementation was likewise scheduling-dependent).
   *
   * Use the current active mask rather than 0xffffffff: on the final loop
   * iteration a non-multiple window can leave only a prefix of one warp
   * active.  Calling ballot_sync with a full mask there would be undefined.
   */
  for (uint32_t offset = threadIdx.x;
       offset < window_size;
       offset += blockDim.x) {
    const unsigned int active_mask = __activemask();
    const bool survives =
        (bitmap[offset >> 5u] & (1u << (offset & 31u))) == 0u;
    const unsigned int survivor_mask =
        __ballot_sync(active_mask, survives);
    if (survivor_mask == 0u)
      continue;

    const int leader_lane = __ffs(active_mask) - 1;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    uint32_t warp_output_base = 0u;
    if (lane == leader_lane) {
      warp_output_base = atomicAdd(
          candidate_cursors + local_hazard,
          __popc(survivor_mask));
    }
    warp_output_base = __shfl_sync(
        active_mask, warp_output_base, leader_lane);
    if (!survives)
      continue;

    const unsigned int lower_lane_mask =
        lane == 0 ? 0u : (1u << lane) - 1u;
    const uint32_t local_output =
        warp_output_base +
        static_cast<uint32_t>(
            __popc(survivor_mask & lower_lane_mask));
    const uint32_t output = output_base + local_output;
    descriptors[output].hazard = hazard_origin + local_hazard;
    descriptors[output].offset = offset;
    descriptors[output].reserved = local_hazard;
  }
}

/*
 * The production CRT row path returns only base-2-positive observations.
 * Count and compact the marked prime bitmap on-device so the host never has
 * to copy or scan the complete row bitmaps.
 */
__global__ void count_marked_candidates(
    const uint32_t *bitmaps,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t *candidate_counts) {
  const uint32_t local_hazard = blockIdx.x;
  if (local_hazard >= hazard_count)
    return;
  const uint32_t *bitmap =
      bitmaps + static_cast<size_t>(local_hazard) * bitmap_words;
  const uint32_t scan_words = (window_size + 31u) / 32u;
  uint32_t local_count = 0u;
  for (uint32_t word_index = threadIdx.x;
       word_index < scan_words;
       word_index += blockDim.x) {
    uint32_t valid_mask = 0xffffffffu;
    if (word_index + 1u == scan_words &&
        (window_size & 31u) != 0u) {
      valid_mask = (1u << (window_size & 31u)) - 1u;
    }
    local_count += __popc(bitmap[word_index] & valid_mask);
  }
  __shared__ uint32_t reduction[256];
  reduction[threadIdx.x] = local_count;
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2u;
       stride != 0u;
       stride >>= 1u) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0u)
    candidate_counts[local_hazard] = reduction[0];
}

/*
 * Build one bounded, row-local PRP wave without returning row state to the
 * host.  Every live row contributes at most wave_width consecutive sieve
 * survivors.  Inactive/exhausted slots carry an explicit sentinel and are
 * rejected before a CGBN context is constructed.
 */
__global__ void prepare_crt_candidate_wave(
    const CandidateDescriptor *all_descriptors,
    const uint32_t *candidate_offsets,
    const uint32_t *candidate_counts,
    const uint32_t *row_cursors,
    const uint8_t *active_rows,
    uint32_t row_count,
    uint32_t wave_width,
    CandidateDescriptor *wave_descriptors,
    uint8_t *wave_results,
    uint32_t *actual_test_count) {
  const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t wave_slots = row_count * wave_width;
  if (slot >= wave_slots)
    return;
  const uint32_t row = slot / wave_width;
  const uint32_t lane = slot - row * wave_width;
  const uint32_t cursor = row_cursors[row];
  const uint32_t count = candidate_counts[row];
  const uint32_t remaining = cursor < count ? count - cursor : 0u;
  const uint32_t live = active_rows[row] != 0u
                            ? min(wave_width, remaining)
                            : 0u;
  wave_results[slot] = 0u;
  if (lane < live) {
    wave_descriptors[slot] =
        all_descriptors[candidate_offsets[row] + cursor + lane];
  } else {
    wave_descriptors[slot].hazard = 0u;
    wave_descriptors[slot].offset = 0u;
    wave_descriptors[slot].reserved = kInvalidCandidateLocalRow;
  }
  if (lane == 0u && live != 0u)
    atomicAdd(actual_test_count, live);
}

/*
 * Advance a row only after its complete bounded wave has finished.  A single
 * base-2-positive observation is terminal NONEMPTY; a row is terminal EMPTY
 * only after every sieve survivor has actually been tested.
 */
__global__ void finalize_crt_candidate_wave(
    const uint8_t *wave_results,
    const uint32_t *candidate_counts,
    uint32_t row_count,
    uint32_t wave_width,
    uint32_t *row_cursors,
    uint8_t *active_rows) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= row_count || active_rows[row] == 0u)
    return;
  const uint32_t cursor = row_cursors[row];
  const uint32_t count = candidate_counts[row];
  const uint32_t remaining = cursor < count ? count - cursor : 0u;
  const uint32_t live = min(wave_width, remaining);
  bool positive = false;
  const uint32_t wave_base = row * wave_width;
  for (uint32_t lane = 0u; lane < live; ++lane)
    positive = positive || wave_results[wave_base + lane] != 0u;
  if (positive || live == remaining) {
    active_rows[row] = 0u;
  } else {
    row_cursors[row] = cursor + live;
  }
}

__global__ void compact_dense_sparse_active_rows(
    const uint8_t *active_rows,
    uint32_t row_count,
    uint32_t *active_row_ids,
    uint32_t *active_row_count) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= row_count || active_rows[row] == 0u)
    return;
  const uint32_t output = atomicAdd(active_row_count, 1u);
  active_row_ids[output] = row;
}

__global__ void prepare_dense_sparse_active_wave(
    const CandidateDescriptor *all_descriptors,
    const uint32_t *candidate_offsets,
    const uint32_t *candidate_counts,
    const uint32_t *row_cursors,
    const uint32_t *active_row_ids,
    uint32_t active_row_count,
    uint32_t wave_width,
    CandidateDescriptor *wave_descriptors,
    uint8_t *wave_results,
    uint32_t *actual_test_count) {
  const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t wave_slots = active_row_count * wave_width;
  if (slot >= wave_slots)
    return;
  const uint32_t active_index = slot / wave_width;
  const uint32_t lane = slot - active_index * wave_width;
  const uint32_t row = active_row_ids[active_index];
  const uint32_t cursor = row_cursors[row];
  const uint32_t count = candidate_counts[row];
  const uint32_t remaining = cursor < count ? count - cursor : 0u;
  const uint32_t live = min(wave_width, remaining);
  wave_results[slot] = 0u;
  if (lane < live) {
    wave_descriptors[slot] =
        all_descriptors[candidate_offsets[row] + cursor + lane];
  } else {
    wave_descriptors[slot].hazard = 0u;
    wave_descriptors[slot].offset = 0u;
    wave_descriptors[slot].reserved = kInvalidCandidateLocalRow;
  }
  if (lane == 0u && live != 0u)
    atomicAdd(actual_test_count, live);
}

__global__ void finalize_dense_sparse_active_wave(
    const uint8_t *wave_results,
    const uint32_t *candidate_counts,
    const uint32_t *active_row_ids,
    uint32_t active_row_count,
    uint32_t wave_width,
    uint32_t *row_cursors,
    uint8_t *active_rows,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t *integrity_error_count,
    uint32_t *next_active_row_ids,
    uint32_t *next_active_row_count,
    uint32_t next_active_row_capacity) {
  const uint32_t active_index =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (active_index >= active_row_count)
    return;
  const uint32_t row = active_row_ids[active_index];
  if (active_rows[row] == 0u) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  const uint32_t count = candidate_counts[row];
  const uint32_t cursor = row_cursors[row];
  if (cursor > count) {
    atomicAdd(integrity_error_count, 1u);
    active_rows[row] = 0u;
    return;
  }
  const uint32_t remaining = count - cursor;
  const uint32_t live = min(wave_width, remaining);
  bool positive = false;
  const uint32_t wave_base = active_index * wave_width;
  for (uint32_t lane = 0u; lane < live; ++lane)
    positive = positive || wave_results[wave_base + lane] != 0u;
  const uint32_t next_cursor = cursor + live;
  row_cursors[row] = next_cursor;
  row_remaining[row] = count - next_cursor;
  if (positive) {
    if (atomicAdd(row_dispositions + row, 0u) !=
        kSparseCrtRowNonempty) {
      atomicAdd(integrity_error_count, 1u);
    }
    active_rows[row] = 0u;
  } else if (next_cursor == count) {
    atomicCAS(row_dispositions + row,
              kSparseCrtRowActive,
              kSparseCrtRowEmpty);
    active_rows[row] = 0u;
  } else if (next_active_row_ids != nullptr &&
             next_active_row_count != nullptr) {
    const uint32_t output = atomicAdd(next_active_row_count, 1u);
    if (output >= next_active_row_capacity) {
      atomicAdd(integrity_error_count, 1u);
      active_rows[row] = 0u;
    } else {
      next_active_row_ids[output] = row;
    }
  }
}

/*
 * Quotient-domain sieve for authenticated CRT row ranges.  Offsets already
 * excluded by a prime divisor of the row step do not exist in this domain.
 * Later primes mark only an admissible rank, so each row stores roughly
 * admissible_count/32 words instead of window_size/32 words.
 */
__global__ void mark_sparse_crt_composites(
    const uint32_t *primes,
    const uint32_t *base_residues,
    const uint32_t *step_residues,
    uint32_t first_prime,
    uint32_t prime_count,
    uint64_t hazard_origin,
    uint32_t row_count,
    const uint32_t *rank_by_offset,
    uint32_t window_size,
    uint32_t admissible_rank_count,
    uint32_t sparse_bitmap_words,
    uint32_t *sparse_composite_bitmaps) {
  const uint32_t prime_index =
      first_prime + blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t row = blockIdx.y;
  if (prime_index >= prime_count || row >= row_count)
    return;

  /* Every value in the row has the same residue for a divisor of P. */
  if (step_residues[prime_index] == 0u)
    return;
  const uint32_t prime = primes[prime_index];
  const uint64_t hazard = hazard_origin + row;
  const uint32_t hazard_mod = static_cast<uint32_t>(hazard % prime);
  const uint32_t residue = static_cast<uint32_t>(
      (static_cast<uint64_t>(base_residues[prime_index]) +
       static_cast<uint64_t>(hazard_mod) *
           step_residues[prime_index]) %
      prime);
  uint32_t offset = residue == 0u ? 0u : prime - residue;
  uint32_t *const row_bitmap =
      sparse_composite_bitmaps +
      static_cast<size_t>(row) * sparse_bitmap_words;
  for (; offset < window_size; offset += prime) {
    const uint32_t rank = rank_by_offset[offset];
    if (rank != kInvalidSparseCrtRank && rank < admissible_rank_count) {
      atomicOr(row_bitmap + (rank >> 5u),
               1u << (rank & 31u));
    }
  }
}

__global__ void mark_sparse_crt_composites_combined_euclid(
    const uint32_t *primes,
    const uint32_t *batch_base_residues,
    const uint32_t *step_residues,
    uint32_t first_prime,
    uint32_t prime_count,
    uint32_t row_count,
    const uint32_t *rank_by_offset,
    uint32_t window_size,
    uint32_t admissible_rank_count,
    uint32_t sparse_bitmap_words,
    uint32_t *sparse_composite_bitmaps) {
  const uint32_t prime_index =
      first_prime + blockIdx.x * blockDim.x + threadIdx.x;
  if (prime_index >= prime_count) {
    return;
  }

  const uint32_t prime = primes[prime_index];
  const uint32_t step = step_residues[prime_index];
  if (step == 0u) {
    const uint32_t residue = batch_base_residues[prime_index];
    const uint32_t first = residue == 0u ? 0u : prime - residue;
    for (uint32_t row = 0u; row < row_count; ++row) {
      for (uint32_t offset = first; offset < window_size; offset += prime) {
        const uint32_t rank = rank_by_offset[offset];
        if (rank != kInvalidSparseCrtRank && rank < admissible_rank_count) {
          atomicOr(sparse_composite_bitmaps +
                       static_cast<size_t>(row) * sparse_bitmap_words +
                       (rank >> 5u),
                   1u << (rank & 31u));
        }
      }
    }
    return;
  }
  const uint32_t limit = window_size - 1u;
  uint32_t modulo = static_cast<uint32_t>(
      (static_cast<uint64_t>(batch_base_residues[prime_index]) +
       limit) %
      prime);
  const uint32_t initial_modulo = modulo;
  uint32_t row = 0u;
  while (row < row_count) {
    if (modulo <= limit) {
      const uint32_t offset = limit - modulo;
      const uint32_t rank = rank_by_offset[offset];
      if (rank != kInvalidSparseCrtRank && rank < admissible_rank_count) {
        atomicOr(
            sparse_composite_bitmaps +
                static_cast<size_t>(row) * sparse_bitmap_words +
                (rank >> 5u),
            1u << (rank & 31u));
      }
      ++row;
      if (row >= row_count)
        return;
      modulo += step;
      if (modulo >= prime)
        modulo -= prime;
      continue;
    }

    const uint32_t low = prime - modulo;
    const uint32_t high = low + limit;
    row += modulo_search_euclid_u32(prime, step, low, high);
    if (row >= row_count)
      return;
    modulo = static_cast<uint32_t>(
        (static_cast<uint64_t>(step) * row + initial_modulo) % prime);
  }
}

#include "MithrilSelectedSieve.cuh"
#include "MithrilInformedAdmission.cuh"

__global__ void or_sparse_crt_bitmaps(
    uint32_t *destination,
    const uint32_t *source,
    uint32_t word_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < word_count)
    destination[index] |= source[index];
}

__global__ void astra_prepare_return_basis(const uint32_t* primes,
    const uint32_t* steps,uint32_t first,uint32_t end,uint32_t width,
    AstraReturnBasis* basis,uint32_t* errors) {
  const uint32_t i=first+blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=end) return;
  basis[i]=astra_return_basis(primes[i],steps[i],width);
  if(primes[i]>width && steps[i]!=0u && basis[i].step!=steps[i])
    atomicAdd(errors,1u);
}

// The expensive first-hit search is isolated from the return loop: the
// latter needs no Euclidean stack, modular division or bigint operations.
__global__ void astra_prepare_return_hits(const uint32_t* primes,
    const uint32_t* residues,const uint32_t* steps,const AstraReturnBasis* basis,
    uint32_t first,uint32_t end,uint32_t width,uint32_t rows,uint2* hits,
    uint32_t* errors) {
  const uint32_t i=first+blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=end)return;
  hits[i]=make_uint2(UINT32_MAX,0u);
  const uint32_t p=primes[i],s=steps[i],limit=width-1u;
  if(s==0u){atomicAdd(errors,1u);return;}
  if(basis[i].step!=s || p<=width){atomicAdd(errors,1u);return;}
  uint32_t r=uint32_t((uint64_t(residues[i])+limit)%p),row=0u;
  if(r>limit){
    row=modulo_search_euclid_u32(p,s,p-r,p-r+limit);
    r=uint32_t((uint64_t(s)*row+r)%p);
  }
  if(r>=width){atomicAdd(errors,1u);return;}
  hits[i]=make_uint2(row,r);
}

__global__ void astra_mark_return_hits(const uint32_t* steps,
    const AstraReturnBasis* basis,uint2* hits,uint32_t first,uint32_t end,
    uint32_t rows,const uint32_t* ranks,uint32_t width,uint32_t rank_count,
    uint32_t words,uint32_t* bitmap,uint32_t* errors) {
  const uint32_t i=first+blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=end)return;
  const uint2 h=hits[i];
  if(h.x==UINT32_MAX){atomicAdd(errors,1u);return;}
  if(h.x>=rows){hits[i].x=h.x-rows;return;}
  const AstraReturnBasis b=basis[i];
  if(b.step!=steps[i] || b.step==0u){atomicAdd(errors,1u);return;}
  uint64_t row=h.x;uint32_t residue=h.y;
  while(row<rows){
    if(residue>=width){atomicAdd(errors,1u);return;}
    const uint32_t rank=ranks[width-1u-residue];
    if(rank!=kInvalidSparseCrtRank && rank<rank_count)
      atomicOr(bitmap+size_t(row)*words+(rank>>5u),1u<<(rank&31u));
    row+=astra_return_next(b,width,residue);
  }
  // Carry the exact first event beyond this batch. It is relative to the
  // next contiguous origin, including when this batch contained no event.
  if(row-rows>UINT32_MAX){atomicAdd(errors,1u);return;}
  hits[i]=make_uint2(uint32_t(row-rows),residue);
}

/*
 * One warp encodes 32 terminal CRT row decisions. A bit is set only after
 * the complete authenticated prime bitmap for that row has been scanned and
 * found empty. Clear is deliberately the fail-closed NONEMPTY state.
 */
__global__ void pack_empty_crt_row_decisions(
    const uint32_t *prime_bitmaps,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t *empty_row_words,
    uint32_t *counted_positives) {
  const uint32_t lane = threadIdx.x;
  const uint32_t row = blockIdx.x * 32u + lane;
  bool empty = row < row_count;
  uint32_t row_positives = 0u;
  if (empty) {
    const uint32_t *const row_bitmap =
        prime_bitmaps + static_cast<size_t>(row) * bitmap_words;
    for (uint32_t word = 0u; word < bitmap_words; ++word) {
      uint32_t valid_mask = 0xffffffffu;
      if (word + 1u == bitmap_words && (window_size & 31u) != 0u)
        valid_mask = (1u << (window_size & 31u)) - 1u;
      const uint32_t value = row_bitmap[word] & valid_mask;
      row_positives += static_cast<uint32_t>(__popc(value));
      if (value != 0u) {
        empty = false;
      }
    }
    if (row_positives != 0u)
      atomicAdd(counted_positives, row_positives);
  }
  const uint32_t decisions = __ballot_sync(0xffffffffu, empty);
  if (lane == 0u)
    empty_row_words[blockIdx.x] = decisions;
}

/*
 * Diagnostic-only Stage-B oracle.  It derives the amount of work required
 * by a row-local "stop after the first authenticated positive" schedule
 * directly from the two exact device bitmaps.  No descriptor ordering is
 * assumed: rank is the ordinal of the first positive among sieve survivors
 * in increasing offset order.  The caller enables this kernel explicitly and
 * verifies the aggregate counts against the production counters.
 */
__global__ void profile_crt_row_decision_work(
    const uint32_t *survivor_bitmaps,
    const uint32_t *positive_bitmaps,
    const uint8_t *selected_hazard_mask,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t *survivor_counts,
    uint32_t *first_positive_ranks,
    uint32_t *positive_counts,
    uint32_t *membership_errors) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= row_count)
    return;
  if (selected_hazard_mask != nullptr &&
      selected_hazard_mask[row] == 0u) {
    survivor_counts[row] = 0u;
    first_positive_ranks[row] = 0u;
    positive_counts[row] = 0u;
    membership_errors[row] = 0u;
    return;
  }

  const uint32_t *const survivor_row =
      survivor_bitmaps + static_cast<size_t>(row) * bitmap_words;
  const uint32_t *const positive_row =
      positive_bitmaps + static_cast<size_t>(row) * bitmap_words;
  const uint32_t scan_words = (window_size + 31u) / 32u;
  uint32_t survivors = 0u;
  uint32_t positives = 0u;
  uint32_t first_rank = 0u;
  uint32_t membership_error = 0u;
  for (uint32_t word_index = 0u;
       word_index < scan_words;
       ++word_index) {
    uint32_t valid_mask = 0xffffffffu;
    if (word_index + 1u == scan_words &&
        (window_size & 31u) != 0u) {
      valid_mask = (1u << (window_size & 31u)) - 1u;
    }
    /* The sieve bitmap marks composites with one; survivors are its inverse. */
    const uint32_t survivor_word =
        (~survivor_row[word_index]) & valid_mask;
    const uint32_t positive_word = positive_row[word_index] & valid_mask;
    membership_error |= positive_word & ~survivor_word;
    if (first_rank == 0u && positive_word != 0u) {
      const uint32_t first_bit =
          static_cast<uint32_t>(__ffs(static_cast<int>(positive_word)) - 1);
      const uint32_t through_first =
          first_bit == 31u
              ? 0xffffffffu
              : (1u << (first_bit + 1u)) - 1u;
      first_rank =
          survivors +
          static_cast<uint32_t>(__popc(survivor_word & through_first));
    }
    survivors += static_cast<uint32_t>(__popc(survivor_word));
    positives += static_cast<uint32_t>(__popc(positive_word));
  }
  survivor_counts[row] = survivors;
  first_positive_ranks[row] = first_rank;
  positive_counts[row] = positives;
  membership_errors[row] = membership_error != 0u ? 1u : 0u;
}

__global__ void initialize_sparse_crt_row_states(
    const uint32_t *sparse_composite_bitmaps,
    uint32_t row_count,
    uint32_t admissible_rank_count,
    uint32_t sparse_bitmap_words,
    uint64_t generation,
    uint64_t *row_generations,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t sampled_stride = 0u) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= row_count)
    return;
  if (sampled_stride && row % sampled_stride != generation % sampled_stride) {
    row_generations[row] = generation;
    row_remaining[row] = 0u;
    row_dispositions[row] = kSparseCrtRowSkipped;
    return;
  }
  const uint32_t *const bitmap =
      sparse_composite_bitmaps +
      static_cast<size_t>(row) * sparse_bitmap_words;
  uint32_t remaining = 0u;
  for (uint32_t word = 0u; word < sparse_bitmap_words; ++word) {
    uint32_t valid_mask = 0xffffffffu;
    if (word + 1u == sparse_bitmap_words &&
        (admissible_rank_count & 31u) != 0u) {
      valid_mask =
          (1u << (admissible_rank_count & 31u)) - 1u;
    }
    remaining += static_cast<uint32_t>(
        __popc((~bitmap[word]) & valid_mask));
  }
  row_generations[row] = generation;
  row_remaining[row] = remaining;
  row_dispositions[row] = remaining == 0u
                              ? kSparseCrtRowEmpty
                              : kSparseCrtRowActive;
}

__global__ void initialize_sparse_crt_queue(
    SparseCrtQueueState *queue,
    uint64_t generation,
    unsigned long long ticket_count) {
  if (blockIdx.x == 0u && threadIdx.x == 0u) {
    queue->generation = generation;
    queue->next_ticket = 0u;
    queue->ticket_count = ticket_count;
  }
}

/*
 * Materialize only the post-sieve sparse survivors into one dense descriptor
 * batch.  This deliberately separates cheap bitmap scheduling from the CGBN
 * service kernel: every PRP group receives contiguous useful work and no
 * longer pays a 64-bit ticket atomic, divide/remainder and composite skip.
 */
__global__ void compact_sparse_crt_survivors_indexed(
    const uint32_t *sparse_composite_bitmaps,
    const uint32_t *admissible_offsets,
    uint32_t admissible_rank_count,
    uint32_t sparse_bitmap_words,
    uint64_t hazard_origin,
    uint32_t row_count,
    const uint32_t *candidate_offsets,
    const uint32_t *candidate_counts,
    uint32_t *candidate_cursors,
    CandidateDescriptor *descriptors) {
  const uint32_t row = blockIdx.x;
  if (row >= row_count || candidate_counts[row] == 0u)
    return;
  const uint32_t *const bitmap =
      sparse_composite_bitmaps +
      static_cast<size_t>(row) * sparse_bitmap_words;
  const uint32_t output_base = candidate_offsets[row];
  for (uint32_t rank = threadIdx.x;
       rank < admissible_rank_count;
       rank += blockDim.x) {
    const unsigned int active_mask = __activemask();
    const bool survives =
        (bitmap[rank >> 5u] & (1u << (rank & 31u))) == 0u;
    const unsigned int survivor_mask =
        __ballot_sync(active_mask, survives);
    if (survivor_mask == 0u)
      continue;
    const int leader_lane = __ffs(active_mask) - 1;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    uint32_t warp_output_base = 0u;
    if (lane == leader_lane) {
      warp_output_base = atomicAdd(
          candidate_cursors + row,
          static_cast<uint32_t>(__popc(survivor_mask)));
    }
    warp_output_base = __shfl_sync(
        active_mask, warp_output_base, leader_lane);
    if (!survives)
      continue;
    const unsigned int lower_lane_mask =
        lane == 0 ? 0u : (1u << lane) - 1u;
    const uint32_t local_output =
        warp_output_base + static_cast<uint32_t>(
            __popc(survivor_mask & lower_lane_mask));
    CandidateDescriptor &descriptor =
        descriptors[output_base + local_output];
    descriptor.hazard = hazard_origin + row;
    descriptor.offset = admissible_offsets[rank];
    descriptor.reserved = row;
  }
}

// X034 opt-in only. Validate the device prefix before descriptor writes, then
// use the same warp-aggregated compaction as the original indexed kernel.
// A rejected row has count zero BEFORE consumers can run in this stream. The
// existing final integrity read rejects the whole batch; no bad row is emitted.
__global__ void compact_mithril_survivors_guarded(
    const uint32_t* sparse_composite_bitmaps,
    const uint32_t* admissible_offsets,
    uint32_t admissible_rank_count,
    uint32_t sparse_bitmap_words,
    uint64_t hazard_origin,
    uint32_t row_count,
    uint32_t phase,
    uint32_t stride,
    uint32_t descriptor_bound,
    const uint32_t* candidate_offsets,
    uint32_t* candidate_counts,
    uint32_t* candidate_cursors,
    CandidateDescriptor* descriptors,
    uint32_t* integrity_errors,
    const uint32_t* admission_mask = nullptr) {
  const uint32_t row = blockIdx.x;
  if (row >= row_count) return;
  __shared__ uint32_t output_base;
  __shared__ uint32_t expected_count;
  __shared__ uint32_t valid_selected;
  if (threadIdx.x == 0u) {
    const uint32_t count = candidate_counts[row];
    const uint32_t begin = candidate_offsets[row];
    const uint32_t end = candidate_offsets[row + 1u];
    const bool selected = admission_mask?admission_mask[row]!=0u:
        stride != 0u && phase < stride && row % stride == phase;
    const bool valid = stride != 0u && phase < stride &&
        (row != 0u || begin == 0u) && count <= admissible_rank_count &&
        begin <= descriptor_bound && end <= descriptor_bound &&
        end >= begin && end - begin == count && (selected || count == 0u);
    output_base = begin;
    expected_count = count;
    valid_selected = valid && selected;
    candidate_cursors[row] = 0u;
    if (!valid) {
      candidate_counts[row] = 0u;
      atomicAdd(integrity_errors, 1u);
    }
  }
  __syncthreads();
  if (!valid_selected) return;
  const uint32_t* const bitmap = sparse_composite_bitmaps +
      static_cast<size_t>(row) * sparse_bitmap_words;
  for (uint32_t rank = threadIdx.x; rank < admissible_rank_count;
       rank += blockDim.x) {
    const unsigned int active_mask = __activemask();
    const bool survives = (bitmap[rank >> 5u] & (1u << (rank & 31u))) == 0u;
    const unsigned int survivor_mask = __ballot_sync(active_mask, survives);
    if (survivor_mask == 0u) continue;
    const int leader_lane = __ffs(active_mask) - 1;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    uint32_t warp_output_base = 0u;
    if (lane == leader_lane) {
      warp_output_base = atomicAdd(candidate_cursors + row,
          static_cast<uint32_t>(__popc(survivor_mask)));
    }
    warp_output_base = __shfl_sync(active_mask, warp_output_base, leader_lane);
    if (!survives) continue;
    const unsigned int lower_lane_mask = lane == 0 ? 0u : (1u << lane) - 1u;
    const uint32_t local_output = warp_output_base +
        static_cast<uint32_t>(__popc(survivor_mask & lower_lane_mask));
    // Subtraction is safe because begin <= descriptor_bound was checked.
    if (local_output >= expected_count ||
        local_output >= descriptor_bound - output_base) {
      atomicAdd(integrity_errors, 1u);
      continue;
    }
    CandidateDescriptor& descriptor = descriptors[output_base + local_output];
    descriptor.hazard = hazard_origin + row;
    descriptor.offset = admissible_offsets[rank];
    descriptor.reserved = row;
  }
  __syncthreads();
  if (threadIdx.x == 0u && candidate_cursors[row] != expected_count) {
    candidate_counts[row] = 0u;
    atomicAdd(integrity_errors, 1u);
  }
}

// X088 QA-only alternative to the warp-atomic compactor above. P73 has 768
// ranks / 24 words. A rank prefix determines each descriptor position, so
// repeated work presents the same first-four candidates to the PRP opening.
__global__ void compact_mithril_survivors_rank_ordered_qa(
    const uint32_t* composite_bitmaps,const uint32_t* admissible_offsets,
    uint32_t ranks,uint32_t words,uint64_t hazard_origin,uint32_t rows,
    uint32_t phase,uint32_t stride,uint32_t descriptor_bound,
    const uint32_t* candidate_offsets,uint32_t* candidate_counts,
    uint32_t* candidate_cursors,CandidateDescriptor* descriptors,
    uint32_t* integrity_errors,const uint32_t* admission_mask) {
  const uint32_t row=blockIdx.x;
  if(row>=rows)return;
  __shared__ uint32_t prefix[25];
  __shared__ uint32_t begin,count;
  __shared__ bool selected;
  if(threadIdx.x==0u){
    begin=candidate_offsets[row];count=candidate_counts[row];
    const uint32_t end=candidate_offsets[row+1u];
    selected=admission_mask && admission_mask[row]!=0u;
    const bool valid=ranks==768u && words==24u && stride==1u && phase==0u &&
        (row!=0u || begin==0u) && count<=ranks && begin<=descriptor_bound &&
        end>=begin && end<=descriptor_bound && end-begin==count &&
        (selected || count==0u);
    candidate_cursors[row]=0u;
    if(!valid){candidate_counts[row]=0u;selected=false;atomicAdd(integrity_errors,1u);}
    if(valid && selected){
      const uint32_t* bitmap=composite_bitmaps+static_cast<size_t>(row)*words;
      prefix[0]=0u;
      for(uint32_t w=0;w<24u;++w)prefix[w+1u]=prefix[w]+__popc(~bitmap[w]);
      if(prefix[24]!=count){candidate_counts[row]=0u;selected=false;atomicAdd(integrity_errors,1u);}
    }
  }
  __syncthreads();
  if(!selected)return;
  const uint32_t* bitmap=composite_bitmaps+static_cast<size_t>(row)*words;
  for(uint32_t rank=threadIdx.x;rank<768u;rank+=blockDim.x){
    const uint32_t w=rank>>5u,bit=rank&31u;
    if((bitmap[w]>>bit)&1u)continue;
    const uint32_t index=prefix[w]+__popc((~bitmap[w])&((1u<<bit)-1u));
    if(index>=count || index>=descriptor_bound-begin){
      atomicAdd(integrity_errors,1u);continue;
    }
    CandidateDescriptor& descriptor=descriptors[begin+index];
    descriptor.hazard=hazard_origin+row;
    descriptor.offset=admissible_offsets[rank];
    descriptor.reserved=row;
  }
  __syncthreads();
  if(threadIdx.x==0u)candidate_cursors[row]=count;
}

/*
 * The dense service queue consumes candidates in survivor-ordinal-major
 * order.  Adjacent CGBN groups therefore belong to different rows, so a
 * positive retires its row before later ordinals reach the queue instead of
 * speculatively evaluating one whole row at once.  Padding is explicit and
 * rejected before arithmetic.
 */
__global__ void compact_sparse_crt_survivors_round_robin(
    const uint32_t *sparse_composite_bitmaps,
    const uint32_t *admissible_offsets,
    uint32_t admissible_rank_count,
    uint32_t sparse_bitmap_words,
    uint64_t hazard_origin,
    uint32_t row_count,
    const uint32_t *candidate_counts,
    uint32_t *candidate_cursors,
    CandidateDescriptor *descriptors,
    uint32_t *integrity_error_count) {
  const uint32_t row = blockIdx.x;
  if (row >= row_count || candidate_counts[row] == 0u)
    return;
  const uint32_t *const bitmap =
      sparse_composite_bitmaps +
      static_cast<size_t>(row) * sparse_bitmap_words;
  for (uint32_t rank = threadIdx.x;
       rank < admissible_rank_count;
       rank += blockDim.x) {
    const unsigned int active_mask = __activemask();
    const bool survives =
        (bitmap[rank >> 5u] & (1u << (rank & 31u))) == 0u;
    const unsigned int survivor_mask =
        __ballot_sync(active_mask, survives);
    if (survivor_mask == 0u)
      continue;
    const int leader_lane = __ffs(active_mask) - 1;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    uint32_t warp_output_base = 0u;
    if (lane == leader_lane) {
      warp_output_base = atomicAdd(
          candidate_cursors + row,
          static_cast<uint32_t>(__popc(survivor_mask)));
    }
    warp_output_base = __shfl_sync(
        active_mask, warp_output_base, leader_lane);
    if (!survives)
      continue;
    const unsigned int lower_lane_mask =
        lane == 0 ? 0u : (1u << lane) - 1u;
    const uint32_t ordinal =
        warp_output_base + static_cast<uint32_t>(
            __popc(survivor_mask & lower_lane_mask));
    if (ordinal >= candidate_counts[row]) {
      atomicAdd(integrity_error_count, 1u);
      continue;
    }
    CandidateDescriptor &descriptor =
        descriptors[static_cast<size_t>(ordinal) * row_count + row];
    descriptor.hazard = hazard_origin + row;
    descriptor.offset = admissible_offsets[rank];
    descriptor.reserved = row;
  }
}

__global__ void validate_dense_sparse_crt_compaction(
    const uint32_t *candidate_counts,
    const uint32_t *candidate_cursors,
    uint32_t row_count,
    uint32_t *integrity_error_count) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < row_count &&
      candidate_counts[row] != candidate_cursors[row]) {
    atomicAdd(integrity_error_count, 1u);
  }
}

__global__ void scatter_dense_sparse_crt_results(
    const CandidateDescriptor *descriptors,
    const uint8_t *results,
    uint32_t candidate_count,
    const uint32_t *rank_by_offset,
    uint32_t admissible_rank_count,
    uint32_t sparse_bitmap_words,
    uint32_t row_count,
    uint32_t *sparse_positive_bitmaps,
    uint32_t *row_dispositions,
    uint32_t *integrity_error_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= candidate_count)
    return;
  const CandidateDescriptor descriptor = descriptors[index];
  if (descriptor.reserved == kInvalidCandidateLocalRow) {
    if (results[index] != 0u)
      atomicAdd(integrity_error_count, 1u);
    return;
  }
  if (descriptor.reserved >= row_count) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  const uint32_t rank = rank_by_offset[descriptor.offset];
  if (rank >= admissible_rank_count) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  if (results[index] == 0u)
    return;
  atomicOr(
      sparse_positive_bitmaps +
          static_cast<size_t>(descriptor.reserved) * sparse_bitmap_words +
          (rank >> 5u),
      1u << (rank & 31u));
  atomicCAS(row_dispositions + descriptor.reserved,
            kSparseCrtRowActive,
            kSparseCrtRowNonempty);
}

__global__ void finalize_dense_sparse_crt_wave_rows(
    const uint8_t *wave_results,
    const uint32_t *candidate_counts,
    uint32_t row_count,
    uint32_t wave_width,
    uint32_t *candidate_cursors,
    uint8_t *active_rows,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t *integrity_error_count) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= row_count || active_rows[row] == 0u)
    return;
  const uint32_t count = candidate_counts[row];
  const uint32_t cursor = candidate_cursors[row];
  if (cursor > count) {
    atomicAdd(integrity_error_count, 1u);
    active_rows[row] = 0u;
    return;
  }
  const uint32_t remaining = count - cursor;
  const uint32_t live = min(wave_width, remaining);
  bool positive = false;
  const uint32_t wave_base = row * wave_width;
  for (uint32_t lane = 0u; lane < live; ++lane)
    positive = positive || wave_results[wave_base + lane] != 0u;
  const uint32_t next_cursor = cursor + live;
  candidate_cursors[row] = next_cursor;
  row_remaining[row] = count - next_cursor;
  if (positive) {
    if (atomicAdd(row_dispositions + row, 0u) !=
        kSparseCrtRowNonempty) {
      atomicAdd(integrity_error_count, 1u);
    }
    active_rows[row] = 0u;
  } else if (next_cursor == count) {
    atomicCAS(row_dispositions + row,
              kSparseCrtRowActive,
              kSparseCrtRowEmpty);
    active_rows[row] = 0u;
  }
}

/*
 * Encode terminal decisions directly from the sparse row state.  The
 * positive total is independently reconstructed from the sparse bitmap and
 * must equal the physical PRP counter before the host may publish EMPTY.
 */
__global__ void pack_sparse_crt_row_decisions(
    const uint32_t *sparse_positive_bitmaps,
    uint32_t row_count,
    uint32_t sparse_bitmap_words,
    uint64_t generation,
    const uint64_t *row_generations,
    const uint32_t *row_dispositions,
    uint32_t *empty_row_words,
    uint32_t *counted_positives,
    uint32_t *invalid_rows) {
  const uint32_t lane = threadIdx.x;
  const uint32_t row = blockIdx.x * 32u + lane;
  bool empty = false;
  bool invalid = false;
  uint32_t row_positives = 0u;
  if (row < row_count) {
    const uint32_t disposition = row_dispositions[row];
    invalid = row_generations[row] != generation ||
              (disposition != kSparseCrtRowEmpty &&
               disposition != kSparseCrtRowNonempty &&
               disposition != kSparseCrtRowSkipped);
    empty = !invalid && disposition == kSparseCrtRowEmpty;
    const uint32_t *const bitmap =
        sparse_positive_bitmaps +
        static_cast<size_t>(row) * sparse_bitmap_words;
    for (uint32_t word = 0u; word < sparse_bitmap_words; ++word)
      row_positives += static_cast<uint32_t>(__popc(bitmap[word]));
    if ((empty && row_positives != 0u) ||
        (disposition == kSparseCrtRowSkipped && row_positives != 0u) ||
        (disposition == kSparseCrtRowNonempty && row_positives == 0u)) {
      invalid = true;
      empty = false;
    }
    if (row_positives != 0u)
      atomicAdd(counted_positives, row_positives);
    if (invalid)
      atomicAdd(invalid_rows, 1u);
  }
  const uint32_t decisions = __ballot_sync(0xffffffffu, empty);
  if (lane == 0u)
    empty_row_words[blockIdx.x] = decisions;
}

/*
 * PACER already owns the complete terminal row state.  Emit the ABI bitmap
 * from that state in-place instead of returning the positive bitmap and row
 * arrays to the CPU, reconstructing them there, copying them back, and then
 * launching pack_sparse_crt_row_decisions a second time.
 *
 * Clear remains the fail-closed encoding.  Any generation, terminal-state,
 * remaining-work, bitmap, or domain inconsistency increments the summary and
 * therefore reopens the untouched historical path on the host.
 */
__global__ void finalize_pacer_rows_to_abi(
    const uint32_t *sparse_positive_bitmaps,
    uint32_t row_count,
    uint32_t rank_count,
    uint32_t sparse_bitmap_words,
    uint64_t generation,
    const uint64_t *row_generations,
    const uint32_t *row_remaining,
    const uint32_t *row_dispositions,
    bool complete_domain,
    uint32_t *empty_row_words,
    PacerFinalizeSummary *summary) {
  const uint32_t lane = threadIdx.x;
  const uint32_t row = blockIdx.x * 32u + lane;
  bool empty = false;
  if (row < row_count) {
    const uint32_t *const bitmap =
        sparse_positive_bitmaps +
        static_cast<size_t>(row) * sparse_bitmap_words;
    uint32_t positives = 0u;
    bool invalid_high_bits = false;
    for (uint32_t word = 0u; word < sparse_bitmap_words; ++word) {
      uint32_t valid_mask = 0xffffffffu;
      if (word + 1u == sparse_bitmap_words && (rank_count & 31u) != 0u)
        valid_mask = (1u << (rank_count & 31u)) - 1u;
      invalid_high_bits =
          invalid_high_bits || (bitmap[word] & ~valid_mask) != 0u;
      positives += static_cast<uint32_t>(__popc(bitmap[word] & valid_mask));
    }
    const auto decision =
        gapminer_cuda_detail::evaluate_pacer_row_finalization(
            row_generations[row] == generation,
            row_remaining[row],
            row_dispositions[row],
            kSparseCrtRowEmpty,
            kSparseCrtRowNonempty,
            positives,
            rank_count,
            complete_domain);
    empty = decision.empty && !invalid_high_bits;
    if (positives != 0u)
      atomicAdd(&summary->reconstructed_positive_count, positives);
    if (!decision.invalid && !invalid_high_bits &&
        row_dispositions[row] == kSparseCrtRowNonempty) {
      atomicAdd(&summary->terminal_nonempty_rows, 1u);
    }
    if (decision.invalid || invalid_high_bits)
      atomicAdd(&summary->integrity_error_count, 1u);
  }
  const uint32_t decisions = __ballot_sync(0xffffffffu, empty);
  if (lane == 0u)
    empty_row_words[blockIdx.x] = decisions;
}

__global__ void snapshot_pacer_finalize_summary(
    const uint32_t *actual_test_count,
    const uint32_t *physical_positive_count,
    const uint32_t *stale_generation_count,
    const uint32_t *upstream_integrity_error_count,
    PacerFinalizeSummary *summary) {
  if (blockIdx.x != 0u || threadIdx.x != 0u)
    return;
  summary->actual_test_count = *actual_test_count;
  summary->physical_positive_count = *physical_positive_count;
  summary->stale_generation_count = *stale_generation_count;
  summary->integrity_error_count += *upstream_integrity_error_count;
}

__global__ void compact_marked_candidates_indexed(
    const uint32_t *bitmaps,
    uint64_t hazard_origin,
    uint32_t hazard_count,
    CandidateDescriptor *descriptors,
    const uint32_t *candidate_offsets,
    const uint32_t *candidate_counts,
    uint32_t *candidate_cursors,
    uint32_t window_size,
    uint32_t bitmap_words) {
  const uint32_t local_hazard = blockIdx.x;
  if (local_hazard >= hazard_count ||
      candidate_counts[local_hazard] == 0u)
    return;
  const uint32_t *bitmap =
      bitmaps + static_cast<size_t>(local_hazard) * bitmap_words;
  const uint32_t output_base = candidate_offsets[local_hazard];
  for (uint32_t offset = threadIdx.x;
       offset < window_size;
       offset += blockDim.x) {
    const unsigned int active_mask = __activemask();
    const bool marked =
        (bitmap[offset >> 5u] & (1u << (offset & 31u))) != 0u;
    const unsigned int marked_mask =
        __ballot_sync(active_mask, marked);
    if (marked_mask == 0u)
      continue;
    const int leader_lane = __ffs(active_mask) - 1;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    uint32_t warp_output_base = 0u;
    if (lane == leader_lane) {
      warp_output_base = atomicAdd(
          candidate_cursors + local_hazard,
          __popc(marked_mask));
    }
    warp_output_base = __shfl_sync(
        active_mask, warp_output_base, leader_lane);
    if (!marked)
      continue;
    const unsigned int lower_lane_mask =
        lane == 0 ? 0u : (1u << lane) - 1u;
    const uint32_t local_output =
        warp_output_base +
        static_cast<uint32_t>(
            __popc(marked_mask & lower_lane_mask));
    const uint32_t output = output_base + local_output;
    descriptors[output].hazard = hazard_origin + local_hazard;
    descriptors[output].offset = offset;
    descriptors[output].reserved = local_hazard;
  }
}

__device__ __forceinline__ uint32_t survivor_word_count(
    const uint32_t *bitmap,
    uint32_t word,
    uint32_t bitmap_words,
    uint32_t window_size) {
  uint32_t valid_mask = 0xffffffffu;
  if (word + 1u == bitmap_words &&
      (window_size & 31u) != 0u) {
    valid_mask = (1u << (window_size & 31u)) - 1u;
  }
  return __popc((~bitmap[word]) & valid_mask);
}

__global__ void score_hazard_windows(
    const uint32_t *bitmaps,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t minimum_gap,
    const uint32_t *candidate_counts,
    uint32_t *hazard_scores,
    uint32_t *hazard_ids) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count)
    return;
  const uint32_t *bitmap =
      bitmaps + static_cast<size_t>(hazard) * bitmap_words;
  const uint32_t span_words =
      (minimum_gap + 31u) / 32u;
  uint32_t rolling = 0u;
  for (uint32_t word = 0u;
       word < span_words;
       ++word) {
    rolling += survivor_word_count(
        bitmap, word, bitmap_words, window_size);
  }
  uint32_t minimum_survivors = rolling;
  for (uint32_t start = 1u;
       start + span_words <= bitmap_words;
       ++start) {
    rolling -= survivor_word_count(
        bitmap, start - 1u, bitmap_words, window_size);
    rolling += survivor_word_count(
        bitmap,
        start + span_words - 1u,
        bitmap_words,
        window_size);
    minimum_survivors =
        rolling < minimum_survivors
            ? rolling
            : minimum_survivors;
  }
  const uint32_t total =
      candidate_counts[hazard] > 0xffffu
          ? 0xffffu
          : candidate_counts[hazard];
  hazard_scores[hazard] =
      (minimum_survivors << 16u) | total;
  hazard_ids[hazard] = hazard;
}

__global__ void select_best_hazard_counts(
    const uint32_t *sorted_hazard_ids,
    const uint32_t *candidate_counts,
    uint32_t selected_hazards,
    uint32_t *selected_candidate_counts,
    uint8_t *selected_mask) {
  const uint32_t rank =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (rank >= selected_hazards)
    return;
  const uint32_t hazard = sorted_hazard_ids[rank];
  selected_candidate_counts[hazard] =
      candidate_counts[hazard];
  selected_mask[hazard] = 1u;
}

__global__ void select_uniform_hazard_counts(
    const uint32_t *candidate_counts,
    uint32_t hazard_count,
    uint32_t selected_hazards,
    uint32_t *selected_candidate_counts,
    uint8_t *selected_mask) {
  const uint32_t rank =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (rank >= selected_hazards)
    return;
  const uint32_t hazard = static_cast<uint32_t>(
      (static_cast<uint64_t>(rank) * hazard_count) /
      selected_hazards);
  selected_candidate_counts[hazard] =
      candidate_counts[hazard];
  selected_mask[hazard] = 1u;
}

__global__ void accumulate_interval_model(
    const uint32_t *candidate_counts,
    const uint8_t *selected_mask,
    uint32_t hazard_count,
    double log_one_minus_q,
    double missing_merit,
    double interval_merit,
    double *hazard_sum,
    double *equivalent_prime_sum) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  double valid_probability = 0.0;
  double equivalent_primes = 0.0;
  if (hazard < hazard_count &&
      selected_mask[hazard] != 0u) {
    const double log_empty =
        static_cast<double>(candidate_counts[hazard]) *
        log_one_minus_q;
    valid_probability =
        exp(log_empty - missing_merit);
    equivalent_primes =
        interval_merit *
        exp(log_empty + interval_merit);
  }

  __shared__ double hazard_reduction[256];
  __shared__ double equivalent_reduction[256];
  hazard_reduction[threadIdx.x] = valid_probability;
  equivalent_reduction[threadIdx.x] = equivalent_primes;
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2u;
       stride != 0u;
       stride >>= 1u) {
    if (threadIdx.x < stride) {
      hazard_reduction[threadIdx.x] +=
          hazard_reduction[threadIdx.x + stride];
      equivalent_reduction[threadIdx.x] +=
          equivalent_reduction[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0u) {
    atomicAdd(hazard_sum, hazard_reduction[0]);
    atomicAdd(
        equivalent_prime_sum,
        equivalent_reduction[0]);
  }
}

__global__ void gather_verification_samples(
    const CandidateDescriptor *descriptors,
    const uint8_t *results,
    uint32_t candidate_count,
    uint32_t sample_count,
    CandidateDescriptor *sample_descriptors,
    uint8_t *sample_results) {
  const uint32_t sample =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (sample >= sample_count)
    return;
  const uint32_t index = static_cast<uint32_t>(
      (static_cast<uint64_t>(sample) * candidate_count) /
      sample_count);
  sample_descriptors[sample] = descriptors[index];
  sample_results[sample] = results[index];
}

__global__ void scatter_probable_primes(
    const CandidateDescriptor *descriptors,
    const uint8_t *results,
    uint32_t candidate_count,
    uint32_t bitmap_words,
    uint32_t *prime_bitmaps) {
  const uint32_t index =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= candidate_count || results[index] == 0u)
    return;
  const CandidateDescriptor descriptor = descriptors[index];
  atomicOr(
      prime_bitmaps +
          static_cast<size_t>(descriptor.reserved) *
              bitmap_words +
          (descriptor.offset >> 5u),
      1u << (descriptor.offset & 31u));
}

/*
 * Row-wave retirement is speculative per row, so its repair must have the
 * same granularity.  These helpers keep the original exhaustive descriptor
 * ledger immutable and construct a fail-open replay view in scratch storage:
 * descriptors from certified rows become explicit sentinels, while every
 * descriptor from a tainted row survives unchanged.
 */
__global__ void mask_candidates_for_selected_rows(
    const CandidateDescriptor *input,
    uint32_t count,
    const uint8_t *selected_rows,
    uint32_t row_count,
    CandidateDescriptor *output,
    uint8_t *results) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  const CandidateDescriptor descriptor = input[index];
  results[index] = 0u;
  if (descriptor.reserved < row_count &&
      selected_rows[descriptor.reserved] != 0u) {
    output[index] = descriptor;
    return;
  }
  output[index].hazard = 0u;
  output[index].offset = 0u;
  output[index].reserved = kInvalidCandidateLocalRow;
}

__global__ void clear_selected_prime_rows(
    const uint8_t *selected_rows,
    uint32_t row_count,
    uint32_t bitmap_words,
    uint32_t *prime_bitmaps) {
  const uint32_t row = blockIdx.x;
  if (row >= row_count || selected_rows[row] == 0u)
    return;
  for (uint32_t word = threadIdx.x; word < bitmap_words;
       word += blockDim.x) {
    prime_bitmaps[static_cast<size_t>(row) * bitmap_words + word] = 0u;
  }
}

__global__ void count_prime_bitmap_bits(
    const uint32_t *prime_bitmaps,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t *positive_count) {
  const uint32_t row = blockIdx.x;
  if (row >= row_count)
    return;
  uint32_t local = 0u;
  for (uint32_t word = threadIdx.x; word < bitmap_words;
       word += blockDim.x) {
    uint32_t valid_mask = UINT32_MAX;
    if (word + 1u == bitmap_words && (window_size & 31u) != 0u)
      valid_mask = (UINT32_C(1) << (window_size & 31u)) - 1u;
    local += __popc(prime_bitmaps[
                        static_cast<size_t>(row) * bitmap_words + word] &
                    valid_mask);
  }
  __shared__ uint32_t reduction[128];
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2u; stride != 0u; stride >>= 1u) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0u)
    atomicAdd(positive_count, reduction[0]);
}

/* Build maximal contiguous selected-row runs.  This intentionally executes
 * in one thread: a batch has at most 512 hazards and this runs after the
 * costly Euler kernels.  Its result lets the sparse selector preserve the
 * exact discontinuity/fail-open semantics of the bitmap reference path. */
__global__ void build_selected_gap_runs(
    const uint8_t *selected_hazard_mask,
    uint32_t hazard_count,
    GapSelectedRun *runs,
    uint32_t *run_count) {
  if (blockIdx.x != 0u || threadIdx.x != 0u)
    return;
  uint32_t count = 0u;
  bool active = false;
  uint32_t begin = 0u;
  for (uint32_t hazard = 0u; hazard < hazard_count; ++hazard) {
    if (selected_hazard_mask[hazard] != 0u) {
      if (!active) {
        begin = hazard;
        active = true;
      }
    } else if (active) {
      runs[count++] = GapSelectedRun{begin, hazard};
      active = false;
    }
  }
  if (active)
    runs[count++] = GapSelectedRun{begin, hazard_count};
  *run_count = count;
}

/*
 * External CRT rows are independent lattices, not adjacent integer windows.
 * Preserve the existing sparse selector representation while making the
 * physical boundary explicit: every selected row is its own one-row run.
 */
__global__ void build_independent_gap_row_runs(
    const uint8_t *selected_hazard_mask,
    uint32_t hazard_count,
    GapSelectedRun *runs,
    uint32_t *run_count) {
  if (blockIdx.x != 0u || threadIdx.x != 0u)
    return;
  uint32_t count = 0u;
  for (uint32_t hazard = 0u; hazard < hazard_count; ++hazard) {
    if (selected_hazard_mask[hazard] != 0u)
      runs[count++] = GapSelectedRun{hazard, hazard + 1u};
  }
  *run_count = count;
}

__device__ bool next_gap_positive_at_or_after(
    const uint32_t *prime_bitmaps,
    uint32_t bitmap_words,
    uint32_t window_size,
    const GapSelectedRun &run,
    uint64_t position,
    uint64_t hazard_origin,
    CandidateDescriptor *out,
    uint64_t *out_position) {
  const uint64_t run_begin =
      static_cast<uint64_t>(run.first_hazard) * window_size;
  const uint64_t run_end =
      static_cast<uint64_t>(run.end_hazard) * window_size;
  if (position < run_begin)
    position = run_begin;
  if (position >= run_end)
    return false;
  uint32_t hazard =
      static_cast<uint32_t>(position / window_size);
  uint32_t offset =
      static_cast<uint32_t>(position % window_size);
  for (; hazard < run.end_hazard; ++hazard) {
    const uint32_t *row =
        prime_bitmaps + static_cast<size_t>(hazard) * bitmap_words;
    uint32_t word_index = offset >> 5u;
    uint32_t word =
        word_index < bitmap_words ? row[word_index] : 0u;
    if ((offset & 31u) != 0u)
      word &= 0xffffffffu << (offset & 31u);
    while (true) {
      if (word != 0u) {
        const uint32_t bit =
            static_cast<uint32_t>(__ffs(word) - 1);
        const uint32_t found_offset = word_index * 32u + bit;
        if (found_offset < window_size) {
          out->hazard = hazard_origin + hazard;
          out->offset = found_offset;
          out->reserved = hazard;
          *out_position =
              static_cast<uint64_t>(hazard) * window_size +
              found_offset;
          return true;
        }
      }
      ++word_index;
      if (word_index >= bitmap_words)
        break;
      word = row[word_index];
    }
    offset = 0u;
  }
  return false;
}

__device__ void append_gap_sparse_descriptor(
    GapSparseDescriptor *output,
    uint32_t capacity,
    uint32_t *count,
    uint32_t *overflow,
    const CandidateDescriptor &candidate,
    uint32_t run_id,
    uint32_t flags) {
  const uint32_t index = atomicAdd(count, 1u);
  if (index >= capacity) {
    atomicExch(overflow, 1u);
    return;
  }
  output[index].candidate = candidate;
  output[index].run_id = run_id;
  output[index].flags = flags;
}

/*
 * Select the same greedy right-edge blockers that the old host sweep chose,
 * but while the full base-2 bitmap is still resident on the device.  A start
 * with no base-2-positive successor closer than minimum_gap is deliberately
 * emitted as a provisional start; the last positive in every selected run is
 * therefore an explicit open tail.  Pseudoprime repair remains on the host.
 */
__global__ void select_greedy_gap_anchors(
    const uint32_t *prime_bitmaps,
    uint32_t bitmap_words,
    uint32_t window_size,
    uint32_t minimum_gap,
    uint64_t hazard_origin,
    const GapSelectedRun *runs,
    const uint32_t *run_count,
    GapSparseDescriptor *anchors,
    GapSparseDescriptor *provisionals,
    uint32_t capacity,
    uint32_t *anchor_count,
    uint32_t *provisional_count,
    uint32_t *overflow) {
  const uint32_t run_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (run_id >= *run_count || minimum_gap == 0u) {
    if (minimum_gap == 0u && run_id == 0u)
      atomicExch(overflow, 1u);
    return;
  }
  const GapSelectedRun run = runs[run_id];
  CandidateDescriptor start{};
  uint64_t start_position = 0u;
  const uint64_t run_begin =
      static_cast<uint64_t>(run.first_hazard) * window_size;
  if (!next_gap_positive_at_or_after(
          prime_bitmaps,
          bitmap_words,
          window_size,
          run,
          run_begin,
          hazard_origin,
          &start,
          &start_position)) {
    return;
  }
  for (;;) {
    CandidateDescriptor rightmost = start;
    uint64_t rightmost_position = start_position;
    CandidateDescriptor successor{};
    uint64_t successor_position = 0u;
    bool have_successor = next_gap_positive_at_or_after(
        prime_bitmaps,
        bitmap_words,
        window_size,
        run,
        start_position + 1u,
        hazard_origin,
        &successor,
        &successor_position);
    while (have_successor &&
           successor_position - start_position < minimum_gap) {
      rightmost = successor;
      rightmost_position = successor_position;
      have_successor = next_gap_positive_at_or_after(
          prime_bitmaps,
          bitmap_words,
          window_size,
          run,
          successor_position + 1u,
          hazard_origin,
          &successor,
          &successor_position);
    }
    if (rightmost_position != start_position) {
      append_gap_sparse_descriptor(
          anchors,
          capacity,
          anchor_count,
          overflow,
          rightmost,
          run_id,
          0u);
      start = rightmost;
      start_position = rightmost_position;
      continue;
    }
    append_gap_sparse_descriptor(
        provisionals,
        capacity,
        provisional_count,
        overflow,
        start,
        run_id,
        have_successor ? 0u : kGapSparseOpenTail);
    if (!have_successor)
      break;
    start = successor;
    start_position = successor_position;
  }
}

/*
 * Mark base-2-positive starts whose next base-2-positive observation in the
 * same row is at least minimum_gap positions away.  For independent external
 * CRT rows this same pass also marks the final observation fail-open.  Fusing
 * the tail here avoids both a second bitmap scan and the legacy
 * first/last-offset arrays, which are intentionally not populated for an
 * external CRT range.  In contiguous mode the final observation remains for
 * mark_contiguous_gap_boundaries(): it either joins the next selected row or
 * becomes a fail-open tail at a discontinuity.
 *
 * These marks are only a GPU provisional stream.  A Fermat pseudoprime can
 * split a real Gapcoin gap, so the executor host repairs this bitmap with the
 * exact GMP predicate before it emits any ABI candidate records.
 */
__global__ void mark_internal_gap_starts(
    const uint32_t *prime_bitmaps,
    const uint8_t *selected_hazard_mask,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t minimum_gap,
    bool mark_independent_open_tail,
    uint32_t *gap_start_bitmaps,
    uint32_t *open_tail_count) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count ||
      selected_hazard_mask[hazard] == 0u)
    return;
  const uint32_t *primes =
      prime_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  uint32_t *starts =
      gap_start_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  uint32_t previous = 0xffffffffu;
  for (uint32_t word_index = 0u;
       word_index < bitmap_words;
       ++word_index) {
    uint32_t word = primes[word_index];
    while (word != 0u) {
      const uint32_t bit =
          static_cast<uint32_t>(__ffs(word) - 1);
      const uint32_t offset = word_index * 32u + bit;
      if (offset >= window_size)
        break;
      if (previous != 0xffffffffu &&
          offset - previous >= minimum_gap) {
        starts[previous >> 5u] |=
            1u << (previous & 31u);
      }
      previous = offset;
      word &= word - 1u;
    }
  }
  if (mark_independent_open_tail && previous != 0xffffffffu) {
    starts[previous >> 5u] |= 1u << (previous & 31u);
    atomicAdd(open_tail_count, 1u);
  }
}

/*
 * Join consecutive selected independent windows in exact integer order.
 * Empty selected rows remain part of the run.  An unselected row ends the
 * run and marks its last observation fail-open; the final selected run is
 * also marked fail-open so a qualifying gap ending in the next batch cannot
 * be lost.
 */
__global__ void mark_contiguous_gap_boundaries(
    const uint32_t *first_prime_offsets,
    const uint32_t *last_prime_offsets,
    const uint8_t *selected_hazard_mask,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t minimum_gap,
    uint32_t bitmap_words,
    uint32_t *gap_start_bitmaps,
    uint32_t *open_tail_count,
    uint32_t *selection_discontinuity_count) {
  if (blockIdx.x != 0u || threadIdx.x != 0u)
    return;
  uint64_t previous_global = 0u;
  uint32_t previous_hazard = 0xffffffffu;
  uint32_t previous_offset = 0xffffffffu;
  bool have_previous = false;
  bool in_selected_run = false;
  for (uint32_t hazard = 0u;
       hazard < hazard_count;
       ++hazard) {
    if (selected_hazard_mask[hazard] == 0u) {
      if (in_selected_run) {
        atomicAdd(selection_discontinuity_count, 1u);
        if (have_previous) {
          uint32_t *starts =
              gap_start_bitmaps +
              static_cast<size_t>(previous_hazard) *
                  bitmap_words;
          atomicOr(
              starts + (previous_offset >> 5u),
              1u << (previous_offset & 31u));
          atomicAdd(open_tail_count, 1u);
        }
      }
      in_selected_run = false;
      have_previous = false;
      continue;
    }
    in_selected_run = true;
    const uint32_t first = first_prime_offsets[hazard];
    const uint32_t last = last_prime_offsets[hazard];
    if (first == 0xffffffffu)
      continue;
    const uint64_t base =
        static_cast<uint64_t>(hazard) * window_size;
    const uint64_t first_global = base + first;
    if (have_previous &&
        first_global - previous_global >= minimum_gap) {
      uint32_t *starts =
          gap_start_bitmaps +
          static_cast<size_t>(previous_hazard) *
              bitmap_words;
      atomicOr(
          starts + (previous_offset >> 5u),
          1u << (previous_offset & 31u));
    }
    previous_global = base + last;
    previous_hazard = hazard;
    previous_offset = last;
    have_previous = true;
  }
  if (in_selected_run && have_previous) {
    uint32_t *starts =
        gap_start_bitmaps +
        static_cast<size_t>(previous_hazard) *
            bitmap_words;
    atomicOr(
        starts + (previous_offset >> 5u),
        1u << (previous_offset & 31u));
    atomicAdd(open_tail_count, 1u);
  }
}

__global__ void count_marked_gap_starts(
    const uint32_t *gap_start_bitmaps,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t *gap_start_counts) {
  const uint32_t hazard = blockIdx.x;
  if (hazard >= hazard_count)
    return;
  const uint32_t *bitmap =
      gap_start_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  uint32_t local_count = 0u;
  for (uint32_t word_index = threadIdx.x;
       word_index < bitmap_words;
       word_index += blockDim.x) {
    uint32_t valid_mask = 0xffffffffu;
    if (word_index + 1u == bitmap_words &&
        (window_size & 31u) != 0u) {
      valid_mask =
          (1u << (window_size & 31u)) - 1u;
    }
    local_count += __popc(bitmap[word_index] & valid_mask);
  }
  __shared__ uint32_t reduction[256];
  reduction[threadIdx.x] = local_count;
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2u;
       stride != 0u;
       stride >>= 1u) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0u)
    gap_start_counts[hazard] = reduction[0];
}

/*
 * One serial scanner per row gives deterministic increasing offsets without
 * an atomic-order dependency.  The stream is tiny relative to the raw Fermat
 * positives, so determinism is worth more here than intra-row parallelism.
 */
__global__ void compact_marked_gap_starts(
    const uint32_t *gap_start_bitmaps,
    uint64_t hazard_origin,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    const uint32_t *gap_start_offsets,
    CandidateDescriptor *gap_start_descriptors) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count)
    return;
  const uint32_t *bitmap =
      gap_start_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  uint32_t output = gap_start_offsets[hazard];
  for (uint32_t word_index = 0u;
       word_index < bitmap_words;
       ++word_index) {
    uint32_t word = bitmap[word_index];
    while (word != 0u) {
      const uint32_t bit =
          static_cast<uint32_t>(__ffs(word) - 1);
      const uint32_t offset = word_index * 32u + bit;
      if (offset >= window_size)
        break;
      CandidateDescriptor &descriptor =
          gap_start_descriptors[output++];
      descriptor.hazard = hazard_origin + hazard;
      descriptor.offset = offset;
      descriptor.reserved = hazard;
      word &= word - 1u;
    }
  }
}

__global__ void analyze_internal_gaps(
    const uint32_t *prime_bitmaps,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t minimum_gap,
    uint32_t eligible_start_limit,
    bool certify_open_tail,
    uint32_t *first_prime_offsets,
    uint32_t *last_prime_offsets,
    uint32_t *qualified_gap_count,
    uint32_t *maximum_gap) {
  const uint32_t local_hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (local_hazard >= hazard_count)
    return;
  const uint32_t *bitmap =
      prime_bitmaps +
      static_cast<size_t>(local_hazard) * bitmap_words;
  uint32_t first = 0xffffffffu;
  uint32_t previous = 0xffffffffu;
  uint32_t local_qualified = 0u;
  uint32_t local_maximum = 0u;
  for (uint32_t word_index = 0u;
       word_index < bitmap_words;
       ++word_index) {
    uint32_t word = bitmap[word_index];
    while (word != 0u) {
      const uint32_t bit =
          static_cast<uint32_t>(__ffs(word) - 1);
      const uint32_t offset = word_index * 32u + bit;
      if (offset >= window_size)
        break;
      if (first == 0xffffffffu)
        first = offset;
      if (previous != 0xffffffffu) {
        const uint32_t gap = offset - previous;
        local_maximum =
            gap > local_maximum ? gap : local_maximum;
        if (previous < eligible_start_limit &&
            gap >= minimum_gap)
          ++local_qualified;
      }
      previous = offset;
      word &= word - 1u;
    }
  }
  if (certify_open_tail &&
      previous != 0xffffffffu &&
      previous < eligible_start_limit) {
    const uint32_t proven_empty_span =
        window_size - previous;
    if (proven_empty_span >= minimum_gap) {
      ++local_qualified;
      local_maximum =
          proven_empty_span > local_maximum
              ? proven_empty_span
              : local_maximum;
    }
  }
  first_prime_offsets[local_hazard] = first;
  last_prime_offsets[local_hazard] = previous;
  if (local_qualified != 0u)
    atomicAdd(qualified_gap_count, local_qualified);
  if (local_maximum != 0u)
    atomicMax(maximum_gap, local_maximum);
}

__global__ void analyze_contiguous_window_boundaries(
    const uint32_t *first_prime_offsets,
    const uint32_t *last_prime_offsets,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t minimum_gap,
    const uint8_t *selected_hazard_mask,
    uint32_t *qualified_gap_count,
    uint32_t *maximum_gap) {
  if (blockIdx.x != 0u || threadIdx.x != 0u)
    return;
  uint64_t previous = 0xffffffffffffffffull;
  uint32_t previous_hazard = 0xffffffffu;
  for (uint32_t hazard = 0u;
       hazard < hazard_count;
       ++hazard) {
    if (selected_hazard_mask[hazard] == 0u) {
      previous = 0xffffffffffffffffull;
      previous_hazard = 0xffffffffu;
      continue;
    }
    const uint32_t first = first_prime_offsets[hazard];
    const uint32_t last = last_prime_offsets[hazard];
    if (first == 0xffffffffu) {
      previous_hazard = hazard;
      continue;
    }
    const uint64_t base =
        static_cast<uint64_t>(hazard) * window_size;
    const uint64_t first_global = base + first;
    if (previous != 0xffffffffffffffffull &&
        previous_hazard + 1u == hazard) {
      const uint64_t gap = first_global - previous;
      if (gap >= minimum_gap)
        atomicAdd(qualified_gap_count, 1u);
      const uint32_t gap32 =
          gap > 0xffffffffull
              ? 0xffffffffu
              : static_cast<uint32_t>(gap);
      atomicMax(maximum_gap, gap32);
    }
    previous = base + last;
    previous_hazard = hazard;
  }
}

__global__ void count_progressive_crt_tests(
    const uint32_t *sieve_bitmaps,
    const uint32_t *prime_bitmaps,
    uint32_t hazard_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t crt_core_end,
    uint32_t minimum_gap,
    unsigned long long *required_tests) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count)
    return;
  const uint32_t *sieve =
      sieve_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  const uint32_t *probable =
      prime_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  uint32_t local_required = 0u;
  uint32_t last_core_prime = 0xffffffffu;
  for (uint32_t offset = 0u;
       offset < crt_core_end;
       ++offset) {
    if ((sieve[offset >> 5u] &
         (1u << (offset & 31u))) == 0u)
      ++local_required;
    if ((probable[offset >> 5u] &
         (1u << (offset & 31u))) != 0u)
      last_core_prime = offset;
  }
  if (last_core_prime != 0xffffffffu) {
    const uint64_t wanted_end =
        static_cast<uint64_t>(last_core_prime) +
        minimum_gap;
    const uint32_t search_end =
        wanted_end < window_size
            ? static_cast<uint32_t>(wanted_end)
            : window_size;
    for (uint32_t offset = crt_core_end;
         offset < search_end;
         ++offset) {
      if ((sieve[offset >> 5u] &
           (1u << (offset & 31u))) != 0u)
        continue;
      ++local_required;
      if ((probable[offset >> 5u] &
           (1u << (offset & 31u))) != 0u)
        break;
    }
  }
  atomicAdd(
      required_tests,
      static_cast<unsigned long long>(local_required));
}

__global__ void initialize_progressive_tail(
    const uint32_t *prime_bitmaps,
    uint32_t hazard_count,
    uint32_t bitmap_words,
    uint32_t crt_core_end,
    uint32_t window_size,
    uint32_t minimum_gap,
    uint32_t *tail_cursors,
    uint32_t *tail_search_ends,
    uint8_t *active_mask,
    uint32_t *active_count) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count)
    return;
  const uint32_t *probable =
      prime_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  uint32_t last = 0xffffffffu;
  for (uint32_t offset = crt_core_end;
       offset-- > 0u;) {
    if ((probable[offset >> 5u] &
         (1u << (offset & 31u))) != 0u) {
      last = offset;
      break;
    }
  }
  tail_cursors[hazard] = crt_core_end;
  const uint64_t wanted_end =
      last == 0xffffffffu
          ? crt_core_end
          : static_cast<uint64_t>(last) + minimum_gap;
  const uint32_t search_end =
      wanted_end < window_size
          ? static_cast<uint32_t>(wanted_end)
          : window_size;
  tail_search_ends[hazard] = search_end;
  const bool active =
      last != 0xffffffffu && crt_core_end < search_end;
  active_mask[hazard] = active ? 1u : 0u;
  if (active)
    atomicAdd(active_count, 1u);
}

__global__ void count_progressive_tail_round(
    const uint32_t *sieve_bitmaps,
    uint32_t hazard_count,
    uint32_t bitmap_words,
    uint32_t candidates_per_round,
    const uint8_t *active_mask,
    uint32_t *tail_cursors,
    const uint32_t *tail_search_ends,
    uint32_t *round_starts,
    uint32_t *candidate_counts) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count)
    return;
  const uint32_t begin = tail_cursors[hazard];
  round_starts[hazard] = begin;
  if (active_mask[hazard] == 0u) {
    candidate_counts[hazard] = 0u;
    return;
  }
  const uint32_t *sieve =
      sieve_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  const uint32_t end = tail_search_ends[hazard];
  uint32_t cursor = begin;
  uint32_t count = 0u;
  while (cursor < end && count < candidates_per_round) {
    if ((sieve[cursor >> 5u] &
         (1u << (cursor & 31u))) == 0u)
      ++count;
    ++cursor;
  }
  tail_cursors[hazard] = cursor;
  candidate_counts[hazard] = count;
}

__global__ void compact_progressive_tail_round(
    const uint32_t *sieve_bitmaps,
    uint64_t hazard_origin,
    uint32_t hazard_count,
    uint32_t bitmap_words,
    const uint32_t *round_starts,
    const uint32_t *tail_cursors,
    const uint32_t *candidate_offsets,
    CandidateDescriptor *descriptors) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count)
    return;
  const uint32_t *sieve =
      sieve_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  uint32_t output = candidate_offsets[hazard];
  for (uint32_t offset = round_starts[hazard];
       offset < tail_cursors[hazard];
       ++offset) {
    if ((sieve[offset >> 5u] &
         (1u << (offset & 31u))) != 0u)
      continue;
    descriptors[output].hazard =
        hazard_origin + hazard;
    descriptors[output].offset = offset;
    descriptors[output].reserved = hazard;
    ++output;
  }
}

__global__ void resolve_progressive_tail_round(
    const uint32_t *prime_bitmaps,
    uint32_t hazard_count,
    uint32_t bitmap_words,
    const uint32_t *round_starts,
    const uint32_t *tail_cursors,
    const uint32_t *tail_search_ends,
    uint8_t *active_mask,
    uint32_t *active_count) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count ||
      active_mask[hazard] == 0u)
    return;
  const uint32_t *probable =
      prime_bitmaps +
      static_cast<size_t>(hazard) * bitmap_words;
  bool found = false;
  for (uint32_t offset = round_starts[hazard];
       offset < tail_cursors[hazard] && !found;
       ++offset) {
    found =
        (probable[offset >> 5u] &
         (1u << (offset & 31u))) != 0u;
  }
  if (found ||
      tail_cursors[hazard] >= tail_search_ends[hazard]) {
    active_mask[hazard] = 0u;
    return;
  }
    atomicAdd(active_count, 1u);
}

__global__ void mark_progressive_tail_hits(
    const CandidateDescriptor *descriptors,
    const uint8_t *results,
    uint32_t candidate_count,
    uint8_t *active_mask) {
  const uint32_t index =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= candidate_count || results[index] == 0u)
    return;
  active_mask[descriptors[index].reserved] = 0u;
}

__global__ void finalize_progressive_tail_round(
    uint32_t hazard_count,
    const uint32_t *tail_cursors,
    const uint32_t *tail_search_ends,
    uint8_t *active_mask,
    uint32_t *active_count) {
  const uint32_t hazard =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (hazard >= hazard_count ||
      active_mask[hazard] == 0u)
    return;
  if (tail_cursors[hazard] >= tail_search_ends[hazard]) {
    active_mask[hazard] = 0u;
    return;
  }
  atomicAdd(active_count, 1u);
}

template <class Env, class Bn>
__device__ __forceinline__ void double_modulo(
    Env &cgbn_env,
    Bn &value,
    const Bn &modulus) {
  // Precondition: value < 2*modulus.  CGBN's integrated Montgomery multiply
  // satisfies that bound for the full-width moduli used by FastBaseTwo.
  // Canonicalize before using a plain modular addition.  Table-construction
  // callers are already canonical, so this comparison is normally free of a
  // subtraction there.
  if (cgbn_compare(cgbn_env, value, modulus) >= 0)
    cgbn_sub(cgbn_env, value, value, modulus);

  // value is canonical here.  If the fixed-width addition overflows,
  // subtracting modulus from the wrapped sum (with fixed-width wraparound)
  // yields 2*value-modulus.  Otherwise a subtraction is needed only when the
  // ordinary sum reaches modulus.
  const int32_t carry =
      cgbn_add(cgbn_env, value, value, value);
  if (carry != 0 ||
      cgbn_compare(cgbn_env, value, modulus) >= 0) {
    cgbn_sub(cgbn_env, value, value, modulus);
  }
}

/*
 * Exact x*2^k mod n for 0 <= k < 32 and a full-width 768-bit modulus.
 * The product has only one extra radix-2^32 limb, so Knuth's normalized
 * 25-by-24 division needs one quotient digit.  This replaces a generic
 * 768x768 Montgomery multiply by one ui32 multiply, one ui32 quotient
 * product and at most two corrections.
 */
template <class Env, class Bn>
__device__ __forceinline__ void multiply_power_of_two_window_modulo(
    Env &cgbn_env,
    Bn &value,
    const Bn &modulus,
    const uint32_t shift) {
  if (shift == 0u)
    return;

  Bn shifted;
  Bn product;
  const uint32_t high = cgbn_mul_ui32(
      cgbn_env, shifted, value, 1u << shift);
  if (high == 0u && cgbn_compare(cgbn_env, shifted, modulus) < 0) {
    cgbn_set(cgbn_env, value, shifted);
    return;
  }

  const uint32_t u23 = cgbn_extract_bits_ui32(
      cgbn_env, shifted, 23u * 32u, 32u);
  const uint32_t u22 = cgbn_extract_bits_ui32(
      cgbn_env, shifted, 22u * 32u, 32u);
  const uint32_t v23 = cgbn_extract_bits_ui32(
      cgbn_env, modulus, 23u * 32u, 32u);
  const uint32_t v22 = cgbn_extract_bits_ui32(
      cgbn_env, modulus, 22u * 32u, 32u);
  const uint64_t numerator =
      (static_cast<uint64_t>(high) << 32u) | u23;
  uint64_t quotient64 = numerator / v23;
  uint32_t quotient =
      quotient64 >= (1ull << 32u)
          ? 0xffffffffu
          : static_cast<uint32_t>(quotient64);
  uint64_t remainder =
      numerator - static_cast<uint64_t>(quotient) * v23;
#pragma unroll
  for (uint32_t adjustment = 0u; adjustment < 2u; ++adjustment) {
    if (remainder >= (1ull << 32u) ||
        static_cast<uint64_t>(quotient) * v22 <=
            (remainder << 32u) + u22) {
      break;
    }
    --quotient;
    remainder += v23;
  }

  const uint32_t product_high = cgbn_mul_ui32(
      cgbn_env, product, modulus, quotient);
  const int32_t borrow = cgbn_sub(
      cgbn_env, value, shifted, product);
  int64_t remainder_high =
      static_cast<int64_t>(high) -
      static_cast<int64_t>(product_high) + borrow;
  if (remainder_high < 0) {
    remainder_high += cgbn_add(
        cgbn_env, value, value, modulus);
  }
#pragma unroll
  for (uint32_t correction = 0u; correction < 2u; ++correction) {
    if (remainder_high == 0 &&
        cgbn_compare(cgbn_env, value, modulus) < 0) {
      break;
    }
    remainder_high += cgbn_sub(
        cgbn_env, value, value, modulus);
  }
}

template <class Env, class Bn>
__device__ __forceinline__ uint32_t
prepare_full_width_base_two_montgomery(
    Env &cgbn_env,
    Bn &base_two_montgomery,
    const Bn &modulus) {
  // For a full-width modulus n, R=2^BitCount satisfies R/2 <= n < R.
  // Montgomery one is R-n, therefore Montgomery two is 2*(R-n), followed
  // by at most one subtraction of n.  This avoids the general wide
  // division used by cgbn_bn2mont for the fixed Fermat base two.
  cgbn_negate(cgbn_env, base_two_montgomery, modulus);
  cgbn_add(cgbn_env,
           base_two_montgomery,
           base_two_montgomery,
           base_two_montgomery);
  if (cgbn_compare(
          cgbn_env, base_two_montgomery, modulus) >= 0) {
    cgbn_sub(cgbn_env,
             base_two_montgomery,
             base_two_montgomery,
             modulus);
  }
  return -cgbn_binary_inverse_ui32(
      cgbn_env, cgbn_get_ui32(cgbn_env, modulus));
}

/*
 * Fixed 768-bit/TPI-8 square for the dominant Gapcoin endpoint bucket.
 *
 * CGBN's public sqr_wide currently invokes its generic a*b implementation,
 * so it evaluates both halves of every off-diagonal product.  Eight lanes
 * instead form eight independent convolution diagonals at a time.  Only
 * i<=j products are evaluated; off-diagonal terms are accumulated twice.
 * A small base-2^32 carry pass then writes the exact 1536-bit square back in
 * CGBN's distributed low/high layout.  Montgomery reduction remains CGBN's
 * independently established exact reduction until the square itself passes
 * differential qualification.
 */
template <class Env, class Bn>
__device__ __forceinline__ void square_wide_symmetric_768_tpi8(
    Env &,
    typename Env::cgbn_wide_t &wide,
    const Bn &value) {
  constexpr uint32_t kThreadsPerInstance = 8u;
  constexpr uint32_t kLimbsPerThread = 3u;
  constexpr uint32_t kInputLimbs = 24u;
  constexpr uint32_t kOutputLimbs = 48u;

  static_assert(
      Env::BITS == 768u &&
          Env::TPI == kThreadsPerInstance &&
          Env::LIMBS == kLimbsPerThread,
      "symmetric 768-bit square requires CGBN TPI=8/LIMBS=3");
  const uint32_t local_limb0 = value._limbs[0];
  const uint32_t local_limb1 = value._limbs[1];
  const uint32_t local_limb2 = value._limbs[2];

  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t group_lane =
      warp_lane & (kThreadsPerInstance - 1u);
  const uint32_t first_group_lane =
      warp_lane - group_lane;
  const uint32_t group_mask =
      ((1u << kThreadsPerInstance) - 1u) << first_group_lane;

  // Every lane follows the same carry chain.  The only divergent work is the
  // independent diagonal accumulation before each eight-digit carry block.
  uint64_t carry = 0u;
#pragma unroll
  for (uint32_t batch = 0u;
       batch < kOutputLimbs / kThreadsPerInstance;
       ++batch) {
    const uint32_t coefficient =
        batch * kThreadsPerInstance + group_lane;
    uint32_t raw_low = 0u;
    uint32_t raw_middle = 0u;
    uint32_t raw_high = 0u;
    const uint32_t first_i =
        coefficient >= kInputLimbs
            ? coefficient - (kInputLimbs - 1u)
            : 0u;

    // A 24-limb square has at most twelve unique products per diagonal.
    // The fixed trip count keeps every lane participating in every shuffle.
#pragma unroll
    for (uint32_t pair = 0u; pair < 12u; ++pair) {
      const uint32_t i = first_i + pair;
      const uint32_t j = coefficient >= i
                             ? coefficient - i
                             : 0u;
      const bool active =
          coefficient < (2u * kInputLimbs - 1u) &&
          i < kInputLimbs &&
          j < kInputLimbs &&
          i <= j;
      const uint32_t safe_i = active ? i : 0u;
      const uint32_t safe_j = active ? j : 0u;
      const uint32_t left_source_lane =
          first_group_lane + safe_i / kLimbsPerThread;
      const uint32_t right_source_lane =
          first_group_lane + safe_j / kLimbsPerThread;
      const uint32_t left_limb0 = __shfl_sync(
          group_mask, local_limb0, left_source_lane);
      const uint32_t left_limb1 = __shfl_sync(
          group_mask, local_limb1, left_source_lane);
      const uint32_t left_limb2 = __shfl_sync(
          group_mask, local_limb2, left_source_lane);
      const uint32_t right_limb0 = __shfl_sync(
          group_mask, local_limb0, right_source_lane);
      const uint32_t right_limb1 = __shfl_sync(
          group_mask, local_limb1, right_source_lane);
      const uint32_t right_limb2 = __shfl_sync(
          group_mask, local_limb2, right_source_lane);
      const uint32_t left_remainder = safe_i % kLimbsPerThread;
      const uint32_t right_remainder = safe_j % kLimbsPerThread;
      const uint32_t left =
          left_remainder == 0u
              ? left_limb0
              : (left_remainder == 1u ? left_limb1 : left_limb2);
      const uint32_t right =
          right_remainder == 0u
              ? right_limb0
              : (right_remainder == 1u ? right_limb1 : right_limb2);
      const uint64_t product =
          static_cast<uint64_t>(left) * right;

#pragma unroll
      for (uint32_t repeat = 0u; repeat < 2u; ++repeat) {
        if (!active || (repeat != 0u && i == j))
          continue;
        uint64_t sum =
            static_cast<uint64_t>(raw_low) +
            static_cast<uint32_t>(product);
        raw_low = static_cast<uint32_t>(sum);
        sum = static_cast<uint64_t>(raw_middle) +
              static_cast<uint32_t>(product >> 32u) +
              (sum >> 32u);
        raw_middle = static_cast<uint32_t>(sum);
        raw_high += static_cast<uint32_t>(sum >> 32u);
      }
    }

#pragma unroll
    for (uint32_t slot = 0u;
         slot < kThreadsPerInstance;
         ++slot) {
      const uint32_t source_lane = first_group_lane + slot;
      const uint32_t coefficient_low = __shfl_sync(
          group_mask, raw_low, source_lane);
      const uint32_t coefficient_middle = __shfl_sync(
          group_mask, raw_middle, source_lane);
      const uint32_t coefficient_high = __shfl_sync(
          group_mask, raw_high, source_lane);
      uint64_t sum =
          static_cast<uint64_t>(coefficient_low) +
          static_cast<uint32_t>(carry);
      const uint32_t digit = static_cast<uint32_t>(sum);
      sum = static_cast<uint64_t>(coefficient_middle) +
            (carry >> 32u) +
            (sum >> 32u);
      carry = sum +
              (static_cast<uint64_t>(coefficient_high) << 32u);

      const uint32_t output_index =
          batch * kThreadsPerInstance + slot;
      if (output_index < kInputLimbs) {
        if (group_lane == output_index / kLimbsPerThread) {
          wide._low._limbs[output_index % kLimbsPerThread] = digit;
        }
      } else {
        const uint32_t high_index = output_index - kInputLimbs;
        if (group_lane == high_index / kLimbsPerThread) {
          wide._high._limbs[high_index % kLimbsPerThread] = digit;
        }
      }
    }
  }
}

/*
 * Four-lane counterpart for the dense winner.  The previous symmetric-square
 * experiment only instantiated TPI8; v21 changed the live arithmetic topology
 * to TPI4 and removed its 32-entry local table, so that old result does not
 * cover this mapping.
 */
#if defined(__CUDA_ARCH__)
template <class Env, class Bn>
__device__ __forceinline__ void square_reduce_symmetric_768_tpi4(
    Env &,
    Bn &value,
    const Bn &modulus,
    const uint32_t inverse) {
  constexpr uint32_t kThreadsPerInstance = 4u;
  constexpr uint32_t kLimbsPerThread = 6u;
  constexpr uint32_t kInputLimbs = 24u;
  constexpr uint32_t kOutputLimbs = 48u;

  static_assert(
      Env::BITS == 768u && Env::TPI == kThreadsPerInstance &&
          Env::LIMBS == kLimbsPerThread,
      "symmetric 768-bit square requires CGBN TPI=4/LIMBS=6");
  const uint32_t local_limb0 = value._limbs[0];
  const uint32_t local_limb1 = value._limbs[1];
  const uint32_t local_limb2 = value._limbs[2];
  const uint32_t local_limb3 = value._limbs[3];
  const uint32_t local_limb4 = value._limbs[4];
  const uint32_t local_limb5 = value._limbs[5];

  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t group_lane = warp_lane & 3u;
  const uint32_t first_group_lane = warp_lane - group_lane;
  const uint32_t group_mask = 0x0fu << first_group_lane;
  // One 24-limb cache per live four-lane CGBN instance.  The earlier
  // symmetric prototype reserved space for 256 threads even though every
  // production Fermat block has 128 threads, and it executed twelve masked
  // products for every output coefficient.  This version stores the operand
  // once and traverses only the non-empty triangular interval.  Across a
  // warp, the product loop therefore executes 84 rounds instead of 144.
  constexpr uint32_t kInstancesPerBlock =
      kBlockThreads / kThreadsPerInstance;
  __shared__ uint32_t cached_limbs[
      kInstancesPerBlock * kInputLimbs];
  uint32_t *const instance_limbs = cached_limbs +
      (threadIdx.x / kThreadsPerInstance) * kInputLimbs;
  instance_limbs[group_lane * kLimbsPerThread + 0u] = local_limb0;
  instance_limbs[group_lane * kLimbsPerThread + 1u] = local_limb1;
  instance_limbs[group_lane * kLimbsPerThread + 2u] = local_limb2;
  instance_limbs[group_lane * kLimbsPerThread + 3u] = local_limb3;
  instance_limbs[group_lane * kLimbsPerThread + 4u] = local_limb4;
  instance_limbs[group_lane * kLimbsPerThread + 5u] = local_limb5;
  __syncwarp(group_mask);
  uint32_t high[kLimbsPerThread];
  uint64_t carry = 0u;
#pragma nounroll
  for (uint32_t batch = 0u;
       batch < kOutputLimbs / kThreadsPerInstance;
       ++batch) {
    const uint32_t coefficient =
        batch * kThreadsPerInstance + group_lane;
    uint32_t raw_low = 0u;
    uint32_t raw_middle = 0u;
    uint32_t raw_high = 0u;
    const bool coefficient_live =
        coefficient < (2u * kInputLimbs - 1u);
    const uint32_t first_i =
        coefficient >= kInputLimbs
            ? coefficient - (kInputLimbs - 1u)
            : 0u;
    const uint32_t last_i = coefficient_live
                                ? min(coefficient / 2u,
                                      kInputLimbs - 1u)
                                : 0u;
    const uint32_t pair_count =
        coefficient_live && last_i >= first_i
            ? last_i - first_i + 1u
            : 0u;

#pragma nounroll
    for (uint32_t pair = 0u; pair < pair_count; ++pair) {
      const uint32_t i = first_i + pair;
      const uint32_t j = coefficient - i;
      const uint64_t product =
          static_cast<uint64_t>(instance_limbs[i]) *
          instance_limbs[j];
      const bool diagonal = i == j;
      const uint64_t scaled = diagonal ? product : product << 1u;
      const uint32_t scaled_top =
          diagonal ? 0u : static_cast<uint32_t>(product >> 63u);
      uint64_t sum =
          static_cast<uint64_t>(raw_low) +
          static_cast<uint32_t>(scaled);
      raw_low = static_cast<uint32_t>(sum);
      sum = static_cast<uint64_t>(raw_middle) +
            static_cast<uint32_t>(scaled >> 32u) +
            (sum >> 32u);
      raw_middle = static_cast<uint32_t>(sum);
      raw_high += scaled_top + static_cast<uint32_t>(sum >> 32u);
    }

#pragma unroll
    for (uint32_t slot = 0u; slot < kThreadsPerInstance; ++slot) {
      const uint32_t source_lane = first_group_lane + slot;
      const uint32_t coefficient_low = __shfl_sync(
          group_mask, raw_low, source_lane);
      const uint32_t coefficient_middle = __shfl_sync(
          group_mask, raw_middle, source_lane);
      const uint32_t coefficient_high = __shfl_sync(
          group_mask, raw_high, source_lane);
      uint64_t sum =
          static_cast<uint64_t>(coefficient_low) +
          static_cast<uint32_t>(carry);
      const uint32_t digit = static_cast<uint32_t>(sum);
      sum = static_cast<uint64_t>(coefficient_middle) +
            (carry >> 32u) + (sum >> 32u);
      carry = sum +
              (static_cast<uint64_t>(coefficient_high) << 32u);

      const uint32_t output_index =
          batch * kThreadsPerInstance + slot;
      if (output_index < kInputLimbs) {
        if (group_lane == output_index / kLimbsPerThread) {
          value._limbs[output_index % kLimbsPerThread] = digit;
        }
      } else {
        const uint32_t high_index = output_index - kInputLimbs;
        if (group_lane == high_index / kLimbsPerThread) {
          high[high_index % kLimbsPerThread] = digit;
        }
      }
    }
  }

  // In-place CIOS REDC.  CGBN's public cgbn_mont_reduce_wide first keeps the
  // 1536-bit square and then copies its low half into a second accumulator.
  // Reusing value as that accumulator removes six live 32-bit words per lane,
  // which is the register-pressure failure mode of the previous prototype.
  using core = cgbn::core_t<Env>;
  const uint32_t sync = core::sync_mask();
  const uint32_t group_thread = threadIdx.x & (kThreadsPerInstance - 1u);
  uint32_t reduction_carry = 0u;
  uint32_t t = 0u;
  uint32_t q = 0u;
  uint32_t top = 0u;
#pragma nounroll
  for (int32_t thread = 0;
       thread < static_cast<int32_t>(kThreadsPerInstance);
       ++thread) {
#pragma unroll
    for (int32_t word = 0;
         word < static_cast<int32_t>(kLimbsPerThread);
         ++word) {
      q = __shfl_sync(
              sync, value._limbs[0], 0, kThreadsPerInstance) *
          inverse;
      cgbn::chain_t<kLimbsPerThread + 1u> low_chain;
#pragma unroll
      for (int32_t index = 0;
           index < static_cast<int32_t>(kLimbsPerThread);
           ++index) {
        value._limbs[index] = low_chain.madlo(
            modulus._limbs[index], q, value._limbs[index]);
      }
      reduction_carry = low_chain.add(reduction_carry, 0u);

      top = __shfl_sync(
          sync, high[word], thread, kThreadsPerInstance);
      t = __shfl_sync(
          sync,
          value._limbs[0],
          threadIdx.x + 1u,
          kThreadsPerInstance);
      t = group_thread == kThreadsPerInstance - 1u ? top : t;

      cgbn::chain_t<kLimbsPerThread + 1u> high_chain;
#pragma unroll
      for (int32_t index = 0;
           index < static_cast<int32_t>(kLimbsPerThread) - 1;
           ++index) {
        value._limbs[index] = high_chain.madhi(
            modulus._limbs[index], q, value._limbs[index + 1]);
      }
      value._limbs[kLimbsPerThread - 1u] = high_chain.madhi(
          modulus._limbs[kLimbsPerThread - 1u],
          q,
          reduction_carry);
      reduction_carry = high_chain.add(0u, 0u);
      value._limbs[kLimbsPerThread - 1u] = cgbn::add_cc(
          value._limbs[kLimbsPerThread - 1u], t);
      reduction_carry = cgbn::addc(reduction_carry, 0u);
    }
  }

  reduction_carry =
      core::fast_propagate_add(reduction_carry, value._limbs);
  if (reduction_carry != 0u) {
    t = modulus._limbs[0] - (group_thread == 0u);
    cgbn::chain_t<kLimbsPerThread + 1u> subtract_chain;
    value._limbs[0] = subtract_chain.add(value._limbs[0], ~t);
#pragma unroll
    for (uint32_t index = 1u;
         index < kLimbsPerThread;
         ++index) {
      value._limbs[index] = subtract_chain.add(
          value._limbs[index], ~modulus._limbs[index]);
    }
    reduction_carry = subtract_chain.add(0u, 0u);
    core::fast_propagate_add(reduction_carry, value._limbs);
  }
  if (core::equals(value._limbs, modulus._limbs))
    cgbn::mpzero<kLimbsPerThread>(value._limbs);
}
#endif

template <bool SeparateReduction, class Env, class Bn>
__device__ __forceinline__ void montgomery_square(
    Env &cgbn_env,
    Bn &result,
    const Bn &modulus,
    const uint32_t inverse) {
  if constexpr (
      SeparateReduction && Env::BITS == 768u &&
      Env::TPI == 4u && Env::LIMBS == 6u) {
#if defined(__CUDA_ARCH__)
    // Diagnostic contract: CGBN's integrated Montgomery operators may retain
    // the equivalent representative r+n.  The striped square's one-correction
    // bound is proved for a canonical input, so close that boundary explicitly
    // until the exact producer of a noncanonical representative is localized.
    if (cgbn_compare(cgbn_env, result, modulus) >= 0)
      cgbn_sub(cgbn_env, result, result, modulus);
    square_reduce_striped_cios_768_tpi4(
        cgbn_env, result, modulus, inverse);
#endif
  } else if constexpr (
      SeparateReduction && Env::BITS == 768u &&
      Env::TPI == 8u && Env::LIMBS == 3u) {
    // Symmetry-aware square plus the independently qualified CGBN reduction.
    // This specialization is instantiated only by the 768-bit/TPI-8 sparse
    // queue; all other paths retain CGBN's canonical integrated mont_sqr.
    typename Env::cgbn_wide_t square;
    square_wide_symmetric_768_tpi8(
        cgbn_env, square, result);
    cgbn_mont_reduce_wide(
        cgbn_env, result, square, modulus, inverse);
  } else {
    cgbn_mont_sqr(
        cgbn_env, result, result, modulus, inverse);
  }
}

template <class Env, class Bn>
__device__ __forceinline__ bool passes_base_two_euler_jacobi(
    Env &cgbn_env,
    const Bn &residue,
    const Bn &modulus) {
  const uint32_t modulo_eight =
      cgbn_get_ui32(cgbn_env, modulus) & 7u;
  if (modulo_eight == 1u || modulo_eight == 7u)
    return cgbn_equals_ui32(cgbn_env, residue, 1u);
  Bn minus_one;
  cgbn_sub_ui32(cgbn_env, minus_one, modulus, 1u);
  return cgbn_equals(cgbn_env, residue, minus_one);
}

template <class Env, class Bn>
__device__ __forceinline__ void gmp630_canonicalize(
    Env &cgbn_env,
    Bn &value,
    const Bn &modulus) {
  if (cgbn_compare(cgbn_env, value, modulus) >= 0)
    cgbn_sub(cgbn_env, value, value, modulus);
}

template <class Env, class Bn>
__device__ __forceinline__ void gmp630_add_mod(
    Env &cgbn_env,
    Bn &output,
    const Bn &left,
    const Bn &right,
    const Bn &modulus) {
  const int32_t carry =
      cgbn_add(cgbn_env, output, left, right);
  if (carry != 0 ||
      cgbn_compare(cgbn_env, output, modulus) >= 0) {
    cgbn_sub(cgbn_env, output, output, modulus);
  }
}

template <class Env, class Bn>
__device__ __forceinline__ void gmp630_sub_mod(
    Env &cgbn_env,
    Bn &output,
    const Bn &left,
    const Bn &right,
    const Bn &modulus) {
  if (cgbn_compare(cgbn_env, left, right) >= 0) {
    cgbn_sub(cgbn_env, output, left, right);
    return;
  }
  Bn difference;
  cgbn_sub(cgbn_env, difference, right, left);
  cgbn_sub(cgbn_env, output, modulus, difference);
}

template <uint32_t BitCount, class Env, class Bn>
__device__ __forceinline__ void gmp630_div2_mod_odd(
    Env &cgbn_env,
    Bn &value,
    const Bn &modulus) {
  if ((cgbn_get_ui32(cgbn_env, value) & 1u) != 0u) {
    const int32_t carry =
        cgbn_add(cgbn_env, value, value, modulus);
    cgbn_shift_right(cgbn_env, value, value, 1u);
    if (carry != 0) {
      cgbn_insert_bits_ui32(
          cgbn_env,
          value,
          value,
          BitCount - 1u,
          1u,
          1u);
    }
  } else {
    cgbn_shift_right(cgbn_env, value, value, 1u);
  }
}

template <class Env, class Bn>
__device__ __forceinline__ bool gmp630_signed_small_mod(
    Env &cgbn_env,
    Bn &output,
    int64_t value,
    const Bn &modulus) {
  if (value == INT64_MIN)
    return false;
  const uint64_t magnitude =
      value < 0
          ? static_cast<uint64_t>(-value)
          : static_cast<uint64_t>(value);
  if (magnitude > UINT32_MAX)
    return false;
  cgbn_set_ui32(
      cgbn_env, output, static_cast<uint32_t>(magnitude));
  if (cgbn_compare(cgbn_env, output, modulus) >= 0)
    return false;
  if (value < 0 && magnitude != 0u)
    cgbn_sub(cgbn_env, output, modulus, output);
  return true;
}

template <class Env, class Bn>
__device__ __forceinline__ void gmp630_mont_square(
    Env &cgbn_env,
    Bn &value,
    const Bn &modulus,
    uint32_t inverse) {
  cgbn_mont_sqr(
      cgbn_env, value, value, modulus, inverse);
  gmp630_canonicalize(cgbn_env, value, modulus);
}

template <class Env, class Bn>
__device__ __forceinline__ void gmp630_mont_mul(
    Env &cgbn_env,
    Bn &output,
    const Bn &left,
    const Bn &right,
    const Bn &modulus,
    uint32_t inverse) {
  cgbn_mont_mul(
      cgbn_env, output, left, right, modulus, inverse);
  gmp630_canonicalize(cgbn_env, output, modulus);
}

template <uint32_t BitCount, class Env, class Bn>
__device__ __forceinline__ bool gmp630_modular_power_mont(
    Env &cgbn_env,
    Bn &output,
    const Bn &base_mont,
    const Bn &exponent,
    const Bn &modulus,
    const Bn &one_mont,
    uint32_t inverse) {
  const uint32_t leading_zeroes =
      cgbn_clz(cgbn_env, exponent);
  if (leading_zeroes == BitCount)
    return false;
  output = one_mont;
  for (int32_t bit =
           static_cast<int32_t>(
               BitCount - leading_zeroes - 1u);
       bit >= 0;
       --bit) {
    gmp630_mont_square(
        cgbn_env, output, modulus, inverse);
    if (cgbn_extract_bits_ui32(
            cgbn_env,
            exponent,
            static_cast<uint32_t>(bit),
            1u) != 0u) {
      Bn product;
      gmp630_mont_mul(
          cgbn_env,
          product,
          output,
          base_mont,
          modulus,
          inverse);
      output = product;
    }
  }
  return true;
}

template <uint32_t BitCount, class Env, class Bn>
__device__ __forceinline__ bool gmp630_strong_mr(
    Env &cgbn_env,
    const Bn &modulus,
    const Bn &odd_exponent,
    uint32_t v2,
    const Bn &base_mont,
    const Bn &one_mont,
    const Bn &minus_one_mont,
    uint32_t inverse) {
  Bn residue;
  if (!gmp630_modular_power_mont<BitCount>(
          cgbn_env,
          residue,
          base_mont,
          odd_exponent,
          modulus,
          one_mont,
          inverse)) {
    return false;
  }
  if (cgbn_equals(cgbn_env, residue, one_mont) ||
      cgbn_equals(cgbn_env, residue, minus_one_mont)) {
    return true;
  }
  for (uint32_t round = 1u; round < v2; ++round) {
    gmp630_mont_square(
        cgbn_env, residue, modulus, inverse);
    if (cgbn_equals(
            cgbn_env, residue, minus_one_mont)) {
      return true;
    }
  }
  return false;
}

template <uint32_t BitCount, class Env, class Bn>
__device__ __forceinline__ bool gmp630_strong_lucas(
    Env &cgbn_env,
    const Bn &modulus,
    const Bn &odd_exponent,
    uint32_t v2,
    const Bn &d_mont,
    const Bn &q_mont,
    const Bn &one_mont,
    const Bn &two_mont,
    uint32_t inverse) {
  const uint32_t leading_zeroes =
      cgbn_clz(cgbn_env, odd_exponent);
  if (leading_zeroes == BitCount)
    return false;

  Bn u;
  Bn v;
  Bn qk;
  cgbn_set_ui32(cgbn_env, u, 0u);
  v = two_mont;
  qk = one_mont;

  for (int32_t bit =
           static_cast<int32_t>(
               BitCount - leading_zeroes - 1u);
       bit >= 0;
       --bit) {
    Bn doubled_u;
    Bn doubled_v;
    Bn doubled_q;
    Bn twice_q;
    gmp630_mont_mul(
        cgbn_env,
        doubled_u,
        u,
        v,
        modulus,
        inverse);
    doubled_v = v;
    gmp630_mont_square(
        cgbn_env, doubled_v, modulus, inverse);
    gmp630_add_mod(
        cgbn_env, twice_q, qk, qk, modulus);
    {
      Bn reduced_v;
      gmp630_sub_mod(
          cgbn_env,
          reduced_v,
          doubled_v,
          twice_q,
          modulus);
      doubled_v = reduced_v;
    }
    doubled_q = qk;
    gmp630_mont_square(
        cgbn_env, doubled_q, modulus, inverse);
    u = doubled_u;
    v = doubled_v;
    qk = doubled_q;

    if (cgbn_extract_bits_ui32(
            cgbn_env,
            odd_exponent,
            static_cast<uint32_t>(bit),
            1u) != 0u) {
      Bn next_u;
      Bn next_v;
      Bn d_times_u;
      Bn next_q;
      gmp630_add_mod(
          cgbn_env, next_u, u, v, modulus);
      gmp630_div2_mod_odd<BitCount>(
          cgbn_env, next_u, modulus);
      gmp630_mont_mul(
          cgbn_env,
          d_times_u,
          d_mont,
          u,
          modulus,
          inverse);
      gmp630_add_mod(
          cgbn_env, next_v, d_times_u, v, modulus);
      gmp630_div2_mod_odd<BitCount>(
          cgbn_env, next_v, modulus);
      gmp630_mont_mul(
          cgbn_env,
          next_q,
          qk,
          q_mont,
          modulus,
          inverse);
      u = next_u;
      v = next_v;
      qk = next_q;
    }
  }

  if (cgbn_equals_ui32(cgbn_env, u, 0u) ||
      cgbn_equals_ui32(cgbn_env, v, 0u)) {
    return true;
  }
  for (uint32_t round = 1u; round < v2; ++round) {
    Bn squared_v = v;
    Bn twice_q;
    gmp630_mont_square(
        cgbn_env, squared_v, modulus, inverse);
    gmp630_add_mod(
        cgbn_env, twice_q, qk, qk, modulus);
    gmp630_sub_mod(
        cgbn_env, v, squared_v, twice_q, modulus);
    if (cgbn_equals_ui32(cgbn_env, v, 0u))
      return true;
    gmp630_mont_square(
        cgbn_env, qk, modulus, inverse);
  }
  return false;
}

template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          bool EnableReports>
__global__ void classify_gmp630_prepared_prp_kernel(
    cgbn_error_report_t *report,
    const cgbn_mem_t<BitCount> *input_n,
    const cgbn_mem_t<BitCount> *input_mr_odd,
    const cgbn_mem_t<BitCount> *input_lucas_odd,
    const cgbn_mem_t<BitCount> *input_extra_base,
    const int64_t *input_d,
    const int64_t *input_q,
    const uint32_t *input_mr_v2,
    const uint32_t *input_lucas_v2,
    const uint32_t *input_precheck,
    const uint32_t *input_source,
    uint8_t *output_verdict,
    uint32_t *output_source,
    uint32_t count) {
  using context =
      cgbn_context_t<ThreadsPerInstance, CgbnParameters>;
  using env = cgbn_env_t<context, BitCount>;
  using bn = typename env::cgbn_t;

  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instance =
      global_thread / ThreadsPerInstance;
  if (instance >= count)
    return;
  const bool leader =
      (global_thread % ThreadsPerInstance) == 0u;
  if (leader)
    output_source[instance] = input_source[instance];

  const uint32_t precheck = input_precheck[instance];
  if (precheck !=
      static_cast<uint32_t>(
          Gmp630PreparedPrecheck::Ready)) {
    if (leader) {
      output_verdict[instance] =
          precheck ==
                  static_cast<uint32_t>(
                      Gmp630PreparedPrecheck::Composite)
              ? static_cast<uint8_t>(
                    Gmp630PrpVerdict::Composite)
              : precheck ==
                        static_cast<uint32_t>(
                            Gmp630PreparedPrecheck::Unknown)
                    ? static_cast<uint8_t>(
                          Gmp630PrpVerdict::Unknown)
                    : static_cast<uint8_t>(
                          Gmp630PrpVerdict::ArithmeticError);
    }
    return;
  }

  constexpr cgbn_monitor_t monitor =
      EnableReports ? cgbn_report_monitor : cgbn_no_checks;
  context cgbn_context(monitor, report, instance);
  env cgbn_env(cgbn_context);
  bn modulus;
  bn mr_odd;
  bn lucas_odd;
  bn extra_base;
  // CGBN's load API is not const-correct even though it only reads memory.
  // Keep the kernel input contract const and narrow the cast to this boundary.
  cgbn_load(
      cgbn_env,
      modulus,
      const_cast<cgbn_mem_t<BitCount> *>(input_n + instance));
  cgbn_load(
      cgbn_env,
      mr_odd,
      const_cast<cgbn_mem_t<BitCount> *>(input_mr_odd + instance));
  cgbn_load(
      cgbn_env,
      lucas_odd,
      const_cast<cgbn_mem_t<BitCount> *>(
          input_lucas_odd + instance));
  cgbn_load(
      cgbn_env,
      extra_base,
      const_cast<cgbn_mem_t<BitCount> *>(
          input_extra_base + instance));

  const uint32_t mr_v2 = input_mr_v2[instance];
  const uint32_t lucas_v2 = input_lucas_v2[instance];
  const uint32_t modulus_bits =
      BitCount - cgbn_clz(cgbn_env, modulus);
  const bool shape_valid =
      modulus_bits >= 270u &&
      (cgbn_get_ui32(cgbn_env, modulus) & 1u) != 0u &&
      (cgbn_get_ui32(cgbn_env, mr_odd) & 1u) != 0u &&
      (cgbn_get_ui32(cgbn_env, lucas_odd) & 1u) != 0u &&
      mr_v2 != 0u && mr_v2 < BitCount &&
      lucas_v2 != 0u && lucas_v2 < BitCount;
  if (!shape_valid) {
    if (leader) {
      output_verdict[instance] =
          static_cast<uint8_t>(
              Gmp630PrpVerdict::ArithmeticError);
    }
    return;
  }

  bn normal_one;
  bn one_mont;
  bn two_mont;
  bn minus_one_mont;
  bn d_normal;
  bn q_normal;
  bn d_mont;
  bn q_mont;
  bn extra_mont;
  cgbn_set_ui32(cgbn_env, normal_one, 1u);
  const uint32_t inverse = cgbn_bn2mont(
      cgbn_env,
      one_mont,
      normal_one,
      modulus);
  gmp630_canonicalize(
      cgbn_env, one_mont, modulus);
  gmp630_add_mod(
      cgbn_env,
      two_mont,
      one_mont,
      one_mont,
      modulus);
  cgbn_sub(
      cgbn_env, minus_one_mont, modulus, one_mont);
  const bool signed_values_valid =
      gmp630_signed_small_mod(
          cgbn_env,
          d_normal,
          input_d[instance],
          modulus) &&
      gmp630_signed_small_mod(
          cgbn_env,
          q_normal,
          input_q[instance],
          modulus);
  if (!signed_values_valid) {
    if (leader) {
      output_verdict[instance] =
          static_cast<uint8_t>(
              Gmp630PrpVerdict::ArithmeticError);
    }
    return;
  }
  (void)cgbn_bn2mont(
      cgbn_env, d_mont, d_normal, modulus);
  (void)cgbn_bn2mont(
      cgbn_env, q_mont, q_normal, modulus);
  (void)cgbn_bn2mont(
      cgbn_env, extra_mont, extra_base, modulus);
  gmp630_canonicalize(cgbn_env, d_mont, modulus);
  gmp630_canonicalize(cgbn_env, q_mont, modulus);
  gmp630_canonicalize(cgbn_env, extra_mont, modulus);

  bool probable = gmp630_strong_mr<BitCount>(
      cgbn_env,
      modulus,
      mr_odd,
      mr_v2,
      two_mont,
      one_mont,
      minus_one_mont,
      inverse);
  if (probable) {
    probable = gmp630_strong_lucas<BitCount>(
        cgbn_env,
        modulus,
        lucas_odd,
        lucas_v2,
        d_mont,
        q_mont,
        one_mont,
        two_mont,
        inverse);
  }
  if (probable) {
    probable = gmp630_strong_mr<BitCount>(
        cgbn_env,
        modulus,
        mr_odd,
        mr_v2,
        extra_mont,
        one_mont,
        minus_one_mont,
        inverse);
  }
  if (leader) {
    output_verdict[instance] =
        static_cast<uint8_t>(
            probable
                ? Gmp630PrpVerdict::Gmp630Probable
                : Gmp630PrpVerdict::Composite);
  }
}

#if 0
/* Retired MR3 prototype: GMP630 batching below replaced this non-equivalent
 * prefilter before release.  Kept temporarily for review provenance only.
 *
 * Apply one independent strong Miller-Rabin round to CRT observations that
 * already passed the base-2 Euler/Jacobi kernel.  A base-3 failure is a
 * mathematical compositeness witness, so that descriptor need not cross
 * PCIe and need not be reconstructed as an mpz on the host.  Passing this
 * round is deliberately not called primality: survivors still go through
 * mpz_probab_prime_p(..., 25) in the host oracle.
 *
 * The output compaction is unordered because the executor performs its
 * existing coordinate sort after D2H.  On any reported CGBN arithmetic
 * failure the caller ignores this entire output and forwards the original
 * descriptor array (batch-wide fail-open).
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          bool FullWidthModulus,
          bool EnableReports>
__global__ void filter_crt_blockers_base3_mr_kernel(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor *descriptors,
    uint32_t count,
    CandidateDescriptor *survivors,
    uint32_t *survivor_count) {
  using context =
      cgbn_context_t<ThreadsPerInstance, CgbnParameters>;
  using env = cgbn_env_t<context, BitCount>;
  using bn = typename env::cgbn_t;

  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instance =
      global_thread / ThreadsPerInstance;
  if (instance >= count)
    return;

  constexpr cgbn_monitor_t monitor =
      EnableReports ? cgbn_report_monitor : cgbn_no_checks;
  context cgbn_context(monitor, report, instance);
  env cgbn_env(cgbn_context);
  bn modulus;
  bn step_value;
  bn delta;
  bn n_minus_one;
  bn odd_exponent;
  bn normal_one;
  bn normal_three;
  bn one_mont;
  bn three_mont;
  bn minus_one_mont;

  const CandidateDescriptor descriptor = descriptors[instance];
  cgbn_load(cgbn_env, modulus, candidate_base);
  cgbn_load(cgbn_env, step_value, candidate_step);
  cgbn_mul_ui32(
      cgbn_env, delta, step_value, descriptor.reserved);
  cgbn_add_ui32(
      cgbn_env, delta, delta, descriptor.offset);
  cgbn_add(cgbn_env, modulus, modulus, delta);

  /*
   * Invalid geometry cannot be used as a rejection signal.  It stays in the
   * stream so the host remains authoritative.
   */
  bool keep =
      (cgbn_get_ui32(cgbn_env, modulus) & 1u) == 0u ||
      cgbn_compare_ui32(cgbn_env, modulus, 3u) <= 0;
  if (!keep) {
    cgbn_sub_ui32(cgbn_env, n_minus_one, modulus, 1u);
    const uint32_t v2 = cgbn_ctz(cgbn_env, n_minus_one);
    if (v2 == 0u || v2 >= BitCount) {
      keep = true;
    } else {
      cgbn_shift_right(
          cgbn_env, odd_exponent, n_minus_one, v2);
      uint32_t inverse = 0u;
      if constexpr (FullWidthModulus) {
        /* R-n is Montgomery one when R/2 <= n < R. */
        inverse = -cgbn_binary_inverse_ui32(
            cgbn_env, cgbn_get_ui32(cgbn_env, modulus));
        cgbn_negate(cgbn_env, one_mont, modulus);
        gmp630_add_mod(
            cgbn_env,
            three_mont,
            one_mont,
            one_mont,
            modulus);
        gmp630_add_mod(
            cgbn_env,
            three_mont,
            three_mont,
            one_mont,
            modulus);
      } else {
        cgbn_set_ui32(cgbn_env, normal_one, 1u);
        inverse = cgbn_bn2mont(
            cgbn_env,
            one_mont,
            normal_one,
            modulus);
        cgbn_set_ui32(cgbn_env, normal_three, 3u);
        (void)cgbn_bn2mont(
            cgbn_env,
            three_mont,
            normal_three,
            modulus);
        gmp630_canonicalize(cgbn_env, one_mont, modulus);
        gmp630_canonicalize(cgbn_env, three_mont, modulus);
      }
      cgbn_sub(
          cgbn_env, minus_one_mont, modulus, one_mont);
      keep = gmp630_strong_mr<BitCount>(
          cgbn_env,
          modulus,
          odd_exponent,
          v2,
          three_mont,
          one_mont,
          minus_one_mont,
          inverse);
    }
  }

  if ((global_thread % ThreadsPerInstance) == 0u && keep) {
    const uint32_t output = atomicAdd(survivor_count, 1u);
    survivors[output] = descriptor;
  }
}
#endif

template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          bool FastBaseTwo,
          bool SeparateReduction,
          bool EnableReports>
__global__ void fermat_candidates(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor *descriptors,
    uint8_t *results,
    uint32_t count,
    uint32_t *positive_count) {
  using context =
      cgbn_context_t<ThreadsPerInstance, CgbnParameters>;
  using env = cgbn_env_t<context, BitCount>;
  using bn = typename env::cgbn_t;

  const uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instance =
      global_thread / ThreadsPerInstance;
  if (instance >= count)
    return;

  const CandidateDescriptor descriptor = descriptors[instance];
  if (descriptor.reserved == kInvalidCandidateLocalRow) {
    if ((global_thread % ThreadsPerInstance) == 0u)
      results[instance] = 0u;
    return;
  }

  constexpr cgbn_monitor_t monitor =
      EnableReports ? cgbn_report_monitor : cgbn_no_checks;
  context cgbn_context(monitor, report, instance);
  env cgbn_env(cgbn_context);
  bn modulus;
  bn exponent;
  bn step_value;
  bn delta;
  bn result;

  cgbn_load(cgbn_env, modulus, candidate_base);
  cgbn_load(cgbn_env, step_value, candidate_step);
  cgbn_mul_ui32(
      cgbn_env, delta, step_value, descriptor.reserved);
  cgbn_add_ui32(
      cgbn_env, delta, delta, descriptor.offset);
  cgbn_add(cgbn_env, modulus, modulus, delta);
  cgbn_sub_ui32(cgbn_env, exponent, modulus, 1u);
  cgbn_shift_right(cgbn_env, exponent, exponent, 1u);
  uint32_t inverse = 0u;
  if constexpr (FastBaseTwo) {
    inverse = -cgbn_binary_inverse_ui32(
        cgbn_env, cgbn_get_ui32(cgbn_env, modulus));
    // For the full-width kernels R/2 <= modulus < R, so R-modulus is
    // Montgomery one without a division.
    cgbn_negate(cgbn_env, result, modulus);
  } else {
    // A shorter modulus cannot use R-modulus as a canonical Montgomery one.
    // Pay for one general conversion per candidate, then retain the same
    // fixed-base-two modular-doubling exponentiation used by full-width work.
    cgbn_set_ui32(cgbn_env, result, 1u);
    inverse = cgbn_bn2mont(
        cgbn_env, result, result, modulus);
  }
  const int32_t leading_bit =
      static_cast<int32_t>(
          BitCount - cgbn_clz(cgbn_env, exponent) - 1u);
  for (int32_t bit = leading_bit; bit >= 0; --bit) {
    montgomery_square<SeparateReduction>(
        cgbn_env, result, modulus, inverse);
    if (cgbn_extract_bits_ui32(
            cgbn_env, exponent, static_cast<uint32_t>(bit), 1u) != 0u) {
      // The Fermat base is exactly two.  In Montgomery space, multiplying
      // xR by 2R is just canonical modular doubling of xR.  CGBN mont_sqr
      // returns a residue below 2*n when its input is canonical, so the
      // helper's one normalization subtraction is sufficient for both
      // full-width and shorter odd moduli.
      double_modulo(cgbn_env, result, modulus);
    }
  }
  cgbn_mont2bn(cgbn_env, result, result, modulus, inverse);
  const bool probable =
      passes_base_two_euler_jacobi(
          cgbn_env, result, modulus);
  if ((global_thread % ThreadsPerInstance) == 0u) {
    results[instance] = probable ? 1u : 0u;
    if (probable)
      atomicAdd(positive_count, 1u);
  }
}

template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports,
          bool SharedWindow = false,
          bool SeparateReduction = false,
          bool DirectExponentSource = false,
          bool SmallPowerWindow = false>
__device__ __forceinline__ bool evaluate_base_two_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor &descriptor,
    uint32_t report_instance,
    cgbn_mem_t<BitCount> *shared_window = nullptr) {
  using context =
      cgbn_context_t<ThreadsPerInstance, CgbnParameters>;
  using env = cgbn_env_t<context, BitCount>;
  using bn = typename env::cgbn_t;
  using bn_local = typename env::cgbn_local_t;

  constexpr cgbn_monitor_t monitor =
      EnableReports ? cgbn_report_monitor : cgbn_no_checks;
  context cgbn_context(monitor, report, report_instance);
  env cgbn_env(cgbn_context);
  bn modulus;
  bn exponent;
  bn step_value;
  bn delta;
  bn power;
  bn multiplier;
  bn_local local_window[
      SharedWindow ? 1u : (1u << WindowBits)];

  cgbn_load(cgbn_env, modulus, candidate_base);
  cgbn_load(cgbn_env, step_value, candidate_step);
  cgbn_mul_ui32(
      cgbn_env, delta, step_value, descriptor.reserved);
  cgbn_add_ui32(
      cgbn_env, delta, delta, descriptor.offset);
  cgbn_add(cgbn_env, modulus, modulus, delta);

  static_assert(
      !DirectExponentSource ||
          (BitCount == 768u && WindowBits == 5u && FastBaseTwo),
      "direct exponent source is qualified only for full-width S512 W5");
  static_assert(
      !SmallPowerWindow ||
          (BitCount == 768u && WindowBits == 5u && FastBaseTwo &&
           DirectExponentSource && !SharedWindow),
      "small-power W5 reduction requires direct full-width S512 input");

  // Fixed-window exponentiation in Montgomery space.  Window entry zero is
  // Montgomery one; remaining entries are consecutive powers of base two.
  // R-modulus represents one only for a full-width modulus (R/2 <= n < R).
  // Partial-width buckets must perform the real Montgomery conversion.
  uint32_t inverse = 0u;
  if constexpr (FastBaseTwo) {
    inverse = prepare_full_width_base_two_montgomery(
        cgbn_env, power, modulus);
    cgbn_negate(cgbn_env, multiplier, modulus);
  } else {
    cgbn_set_ui32(cgbn_env, multiplier, 1u);
    inverse = cgbn_bn2mont(
        cgbn_env, multiplier, multiplier, modulus);
    cgbn_set_ui32(cgbn_env, power, 2u);
    inverse = cgbn_bn2mont(
        cgbn_env, power, power, modulus);
  }
  if constexpr (!SmallPowerWindow) {
    if constexpr (SharedWindow) {
      cgbn_store(cgbn_env, shared_window, multiplier);
      cgbn_store(cgbn_env, shared_window + 1u, power);
    } else {
      cgbn_store(cgbn_env, local_window, multiplier);
      cgbn_store(cgbn_env, local_window + 1u, power);
    }
#pragma nounroll
    for (uint32_t table_index = 2u;
         table_index < (1u << WindowBits);
         ++table_index) {
      double_modulo(cgbn_env, power, modulus);
      if constexpr (SharedWindow) {
        cgbn_store(cgbn_env, shared_window + table_index, power);
      } else {
        cgbn_store(cgbn_env, local_window + table_index, power);
      }
    }
  }

  int32_t position = 0;
  uint32_t index = 0u;
  uint32_t direct_current_word = 0u;
  uint32_t direct_higher_word = 0u;
  uint32_t direct_cached_word = 0u;
  if constexpr (DirectExponentSource) {
    // For odd n, (n-1)/2 is exactly n>>1.  S512 moduli are full-width, so
    // the exponent has exactly 767 bits.  Cache each distributed 32-bit
    // modulus word once and form consecutive five-bit windows locally.  This
    // removes the second 768-bit bigint and changes 154 cooperative extracts
    // into 24 without changing a single exponent bit.
    constexpr uint32_t kWordCount = BitCount / 32u;
    position = static_cast<int32_t>(BitCount - 1u);
    const int32_t leading = position % WindowBits;
    position -= leading == 0
                    ? static_cast<int32_t>(WindowBits)
                    : leading;
    direct_cached_word = kWordCount - 1u;
    direct_current_word = cgbn_extract_bits_ui32(
        cgbn_env, modulus, direct_cached_word * 32u, 32u);
    const uint32_t source = static_cast<uint32_t>(position) + 1u;
    const uint32_t offset = source & 31u;
    index = ((direct_current_word >> offset) |
             (direct_higher_word << (32u - offset))) &
            ((1u << WindowBits) - 1u);
  } else {
    cgbn_sub_ui32(cgbn_env, exponent, modulus, 1u);
    cgbn_shift_right(cgbn_env, exponent, exponent, 1u);
    position = static_cast<int32_t>(
        BitCount - cgbn_clz(cgbn_env, exponent));
    const int32_t leading = position % WindowBits;
    position -= leading == 0
                    ? static_cast<int32_t>(WindowBits)
                    : leading;
    index = cgbn_extract_bits_ui32(
        cgbn_env,
        exponent,
        static_cast<uint32_t>(position),
        WindowBits);
  }
  if constexpr (SmallPowerWindow) {
    cgbn_set(cgbn_env, power, multiplier);
    multiply_power_of_two_window_modulo(
        cgbn_env,
        power,
        modulus,
        index);
  } else if constexpr (SharedWindow) {
    cgbn_load(cgbn_env, power, shared_window + index);
  } else {
    cgbn_load(cgbn_env, power, local_window + index);
  }
  while (position > 0) {
#pragma nounroll
    for (uint32_t square = 0u;
         square < WindowBits;
         ++square) {
      montgomery_square<SeparateReduction>(
          cgbn_env, power, modulus, inverse);
    }
    position -= static_cast<int32_t>(WindowBits);
    if constexpr (DirectExponentSource) {
      const uint32_t source = static_cast<uint32_t>(position) + 1u;
      const uint32_t word = source >> 5u;
      if (word != direct_cached_word) {
        direct_higher_word = direct_current_word;
        direct_current_word = cgbn_extract_bits_ui32(
            cgbn_env, modulus, word * 32u, 32u);
        direct_cached_word = word;
      }
      const uint32_t offset = source & 31u;
      const uint32_t raw =
          offset == 0u
              ? direct_current_word
              : (direct_current_word >> offset) |
                    (direct_higher_word << (32u - offset));
      index = raw & ((1u << WindowBits) - 1u);
    } else {
      index = cgbn_extract_bits_ui32(
          cgbn_env,
          exponent,
          static_cast<uint32_t>(position),
          WindowBits);
    }
    if constexpr (SmallPowerWindow) {
      multiply_power_of_two_window_modulo(
          cgbn_env,
          power,
          modulus,
          index);
    } else if constexpr (SharedWindow) {
      cgbn_load(cgbn_env, multiplier, shared_window + index);
      cgbn_mont_mul(cgbn_env,
                    power,
                    power,
                    multiplier,
                    modulus,
                    inverse);
    } else {
      cgbn_load(cgbn_env, multiplier, local_window + index);
      cgbn_mont_mul(cgbn_env,
                    power,
                    power,
                    multiplier,
                    modulus,
                    inverse);
    }
  }
  cgbn_mont2bn(
      cgbn_env, power, power, modulus, inverse);
  return passes_base_two_euler_jacobi(
      cgbn_env, power, modulus);
}

/*
 * Fixed-base-two binary exponentiation for the sparse CRT service.  Unlike a
 * generic binary ladder, every set exponent bit costs only one exact modular
 * doubling in Montgomery space; it never pays for a Montgomery multiply by
 * a table entry.  Keep this as an opt-in differential candidate until the
 * production replay proves both its decisions and its measured crossover.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          bool FastBaseTwo,
          bool EnableReports,
          bool SeparateReduction = false>
__device__ __forceinline__ bool evaluate_base_two_binary(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor &descriptor,
    uint32_t report_instance) {
  using context =
      cgbn_context_t<ThreadsPerInstance, CgbnParameters>;
  using env = cgbn_env_t<context, BitCount>;
  using bn = typename env::cgbn_t;

  constexpr cgbn_monitor_t monitor =
      EnableReports ? cgbn_report_monitor : cgbn_no_checks;
  context cgbn_context(monitor, report, report_instance);
  env cgbn_env(cgbn_context);
  bn modulus;
  bn exponent;
  bn step_value;
  bn delta;
  bn result;

  cgbn_load(cgbn_env, modulus, candidate_base);
  cgbn_load(cgbn_env, step_value, candidate_step);
  cgbn_mul_ui32(
      cgbn_env, delta, step_value, descriptor.reserved);
  cgbn_add_ui32(
      cgbn_env, delta, delta, descriptor.offset);
  cgbn_add(cgbn_env, modulus, modulus, delta);
  if constexpr (!(BitCount == 768u && ThreadsPerInstance == 8u &&
                  FastBaseTwo)) {
    cgbn_sub_ui32(cgbn_env, exponent, modulus, 1u);
    cgbn_shift_right(cgbn_env, exponent, exponent, 1u);
  }

  uint32_t inverse = 0u;
  if constexpr (FastBaseTwo) {
    inverse = -cgbn_binary_inverse_ui32(
        cgbn_env, cgbn_get_ui32(cgbn_env, modulus));
    cgbn_negate(cgbn_env, result, modulus);
  } else {
    cgbn_set_ui32(cgbn_env, result, 1u);
    inverse = cgbn_bn2mont(
        cgbn_env, result, result, modulus);
  }
  if constexpr (BitCount == 768u && ThreadsPerInstance == 8u &&
                FastBaseTwo) {
    /*
     * The qualified S512 modulus is odd and full width.  Consequently the
     * exponent (n-1)/2 is exactly modulus bits [767:1]; materializing a second
     * CGBN bigint and extracting one distributed bit for every square is pure
     * overhead.  Extract each 32-bit modulus limb once through CGBN's
     * instance-safe cooperative accessor, then consume its bits locally.  This
     * keeps the persistent sparse groups on CGBN's proven synchronization
     * contract instead of duplicating its shuffle/mask rules.  This is the
     * exact direct-limb operator previously measured Pareto-positive on
     * the authenticated S512 replay, now composed with the retained binary
     * exponent instead of being discarded at an arbitrary promotion cutoff.
     */
#pragma nounroll
    for (int32_t global_limb = 23; global_limb >= 0; --global_limb) {
      const uint32_t exponent_source_word = cgbn_extract_bits_ui32(
          cgbn_env,
          modulus,
          static_cast<uint32_t>(global_limb) * 32u,
          32u);
      const int32_t lowest_source_bit = global_limb == 0 ? 1 : 0;
#pragma nounroll
      for (int32_t source_bit = 31;
           source_bit >= lowest_source_bit;
           --source_bit) {
        montgomery_square<SeparateReduction>(
            cgbn_env, result, modulus, inverse);
        if (((exponent_source_word >> source_bit) & 1u) != 0u)
          double_modulo(cgbn_env, result, modulus);
      }
    }
  } else {
    const int32_t leading_bit = static_cast<int32_t>(
        BitCount - cgbn_clz(cgbn_env, exponent) - 1u);
    for (int32_t bit = leading_bit; bit >= 0; --bit) {
      montgomery_square<SeparateReduction>(
          cgbn_env, result, modulus, inverse);
      if (cgbn_extract_bits_ui32(
              cgbn_env,
              exponent,
              static_cast<uint32_t>(bit),
              1u) != 0u) {
        double_modulo(cgbn_env, result, modulus);
      }
    }
  }
  cgbn_mont2bn(
      cgbn_env, result, result, modulus, inverse);
  return passes_base_two_euler_jacobi(
      cgbn_env, result, modulus);
}

#if GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE
constexpr uint32_t kNativeCiosS512Bits = 768u;
constexpr uint32_t kNativeCiosS512Limbs = 24u;

template <uint32_t Limbs>
__device__ __forceinline__ void native_cios_montgomery_one(
    uint32_t *output, const uint32_t *modulus) {
  uint64_t carry = 1u;
#pragma unroll
  for (uint32_t limb = 0u; limb < Limbs; ++limb) {
    const uint64_t sum =
        static_cast<uint32_t>(~modulus[limb]) + carry;
    output[limb] = static_cast<uint32_t>(sum);
    carry = sum >> 32u;
  }
}

template <uint32_t Limbs>
__device__ __forceinline__ int native_cios_compare(
    const uint32_t *left, const uint32_t *right) {
#pragma unroll
  for (int32_t limb = static_cast<int32_t>(Limbs) - 1;
       limb >= 0; --limb) {
    if (left[limb] > right[limb])
      return 1;
    if (left[limb] < right[limb])
      return -1;
  }
  return 0;
}

template <uint32_t Limbs>
__device__ __forceinline__ void native_cios_double_modulo(
    uint32_t *value, const uint32_t *modulus) {
  uint64_t carry = 0u;
#pragma unroll
  for (uint32_t limb = 0u; limb < Limbs; ++limb) {
    const uint64_t doubled =
        (static_cast<uint64_t>(value[limb]) << 1u) | carry;
    value[limb] = static_cast<uint32_t>(doubled);
    carry = doubled >> 32u;
  }
  if (carry == 0u && native_cios_compare<Limbs>(value, modulus) < 0)
    return;

  uint64_t borrow = 0u;
#pragma unroll
  for (uint32_t limb = 0u; limb < Limbs; ++limb) {
    const uint64_t subtrahend =
        static_cast<uint64_t>(modulus[limb]) + borrow;
    const uint32_t original = value[limb];
    value[limb] = static_cast<uint32_t>(
        static_cast<uint64_t>(original) - subtrahend);
    borrow = static_cast<uint64_t>(original) < subtrahend ? 1u : 0u;
  }
}

template <uint32_t Limbs>
__device__ __forceinline__ bool native_cios_expected_euler_residue(
    const uint32_t *value, const uint32_t *modulus) {
  const uint32_t residue = modulus[0] & 7u;
  const bool positive = residue == 1u || residue == 7u;
  uint64_t one_carry = 1u;
  uint64_t minus_borrow = 0u;
#pragma unroll
  for (uint32_t limb = 0u; limb < Limbs; ++limb) {
    const uint64_t one_sum =
        static_cast<uint32_t>(~modulus[limb]) + one_carry;
    const uint32_t one = static_cast<uint32_t>(one_sum);
    one_carry = one_sum >> 32u;
    uint32_t expected = one;
    if (!positive) {
      const uint64_t subtrahend =
          static_cast<uint64_t>(one) + minus_borrow;
      expected = static_cast<uint32_t>(
          static_cast<uint64_t>(modulus[limb]) - subtrahend);
      minus_borrow =
          static_cast<uint64_t>(modulus[limb]) < subtrahend ? 1u : 0u;
    }
    if (value[limb] != expected)
      return false;
  }
  return true;
}

/*
 * Reconstruct the exact CGBN candidate base + step*row + offset without
 * creating a second ownership representation.  Overflow, even modulus, or a
 * non-S512 top limb leaves the row nonterminal so the existing host audit
 * fails closed instead of publishing a false EMPTY certificate.
 */
__device__ __forceinline__ bool native_cios_reconstruct_s512_modulus(
    uint32_t *modulus,
    const cgbn_mem_t<kNativeCiosS512Bits> *candidate_base,
    const cgbn_mem_t<kNativeCiosS512Bits> *candidate_step,
    uint32_t row,
    uint32_t offset) {
  uint64_t carry = 0u;
#pragma unroll
  for (uint32_t limb = 0u; limb < kNativeCiosS512Limbs; ++limb) {
    const uint64_t accumulated =
        static_cast<uint64_t>(candidate_step->_limbs[limb]) * row +
        candidate_base->_limbs[limb] + carry;
    modulus[limb] = static_cast<uint32_t>(accumulated);
    carry = accumulated >> 32u;
  }
  if (carry != 0u)
    return false;

  carry = offset;
#pragma unroll
  for (uint32_t limb = 0u;
       limb < kNativeCiosS512Limbs && carry != 0u; ++limb) {
    const uint64_t accumulated =
        static_cast<uint64_t>(modulus[limb]) + carry;
    modulus[limb] = static_cast<uint32_t>(accumulated);
    carry = accumulated >> 32u;
  }
  return carry == 0u &&
         (modulus[0] & 1u) != 0u &&
         (modulus[kNativeCiosS512Limbs - 1u] & 0x80000000u) != 0u;
}

__device__ __forceinline__ bool native_cios_euler_base_two_s512(
    const uint32_t *modulus) {
  const uint32_t inverse =
      gapminer_mr_blackwell_atom::inverse<kNativeCiosS512Limbs>(
          modulus[0]);
  uint32_t power[kNativeCiosS512Limbs];
  native_cios_montgomery_one<kNativeCiosS512Limbs>(power, modulus);

  // For odd n, bit k of (n-1)/2 is bit k+1 of n.  The S512 invariant makes
  // bit 766 the known leading exponent bit, so no exponent buffer is needed.
#pragma nounroll
  for (int32_t bit = static_cast<int32_t>(kNativeCiosS512Bits) - 2;
       bit >= 0; --bit) {
    gapminer_mr_blackwell_atom::mont_mul<kNativeCiosS512Limbs>(
        power, power, power, modulus, inverse);
    const uint32_t source_bit = static_cast<uint32_t>(bit) + 1u;
    if (((modulus[source_bit >> 5u] >> (source_bit & 31u)) & 1u) != 0u)
      native_cios_double_modulo<kNativeCiosS512Limbs>(power, modulus);
  }
  return native_cios_expected_euler_residue<kNativeCiosS512Limbs>(
      power, modulus);
}

/*
 * Native 768-bit S512 candidate backend: one CUDA thread owns one queue
 * ticket/candidate.  It deliberately reuses the incumbent generation,
 * disposition, positive bitmap and remaining-count state machine unchanged.
 */
__global__ void fermat_sparse_crt_rank_queue_native_cios_s512(
    cgbn_mem_t<kNativeCiosS512Bits> *candidate_base,
    cgbn_mem_t<kNativeCiosS512Bits> *candidate_step,
    const uint32_t *admissible_offsets,
    uint32_t admissible_rank_count,
    const uint32_t *sparse_composite_bitmaps,
    uint32_t sparse_bitmap_words,
    uint32_t row_count,
    uint64_t generation,
    SparseCrtQueueState *queue,
    const uint64_t *row_generations,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t *sparse_positive_bitmaps,
    uint32_t *actual_test_count,
    uint32_t *positive_count,
    uint32_t *stale_generation_count,
    uint32_t *integrity_error_count) {
  if (queue->generation != generation) {
    atomicAdd(stale_generation_count, 1u);
    return;
  }

  while (true) {
    const unsigned long long ticket =
        atomicAdd(&queue->next_ticket, 1ull);
    if (ticket >= queue->ticket_count)
      return;
    const uint32_t row = static_cast<uint32_t>(ticket % row_count);
    const uint32_t rank = static_cast<uint32_t>(ticket / row_count);
    if (rank >= admissible_rank_count)
      return;

    if (row_generations[row] != generation) {
      atomicAdd(stale_generation_count, 1u);
      continue;
    }
    if (atomicAdd(row_dispositions + row, 0u) != kSparseCrtRowActive)
      continue;
    const uint32_t composite =
        sparse_composite_bitmaps[
            static_cast<size_t>(row) * sparse_bitmap_words +
            (rank >> 5u)] &
        (1u << (rank & 31u));
    if (composite != 0u)
      continue;

    uint32_t modulus[kNativeCiosS512Limbs];
    if (!native_cios_reconstruct_s512_modulus(
            modulus,
            candidate_base,
            candidate_step,
            row,
            admissible_offsets[rank])) {
      atomicAdd(integrity_error_count, 1u);
      continue;
    }
    const bool probable = native_cios_euler_base_two_s512(modulus);
    atomicAdd(actual_test_count, 1u);
    if (probable) {
      atomicAdd(positive_count, 1u);
      atomicOr(
          sparse_positive_bitmaps +
              static_cast<size_t>(row) * sparse_bitmap_words +
              (rank >> 5u),
          1u << (rank & 31u));
      atomicCAS(row_dispositions + row,
                kSparseCrtRowActive,
                kSparseCrtRowNonempty);
    }
    const uint32_t previous = atomicSub(row_remaining + row, 1u);
    if (previous == 1u) {
      atomicCAS(row_dispositions + row,
                kSparseCrtRowActive,
                kSparseCrtRowEmpty);
    }
  }
}
#endif

/*
 * Persistent group-level sparse-rank service.  Every CGBN group pulls a
 * rank/row ticket from one global queue, so blocks are no longer tied to CRT
 * rows.  Rank-major tickets expose parallelism even when an upstream job has
 * only a few dozen rows.  Once a positive wins the row disposition CAS, later
 * tickets fail closed; already-running tests finish and remain included in
 * the physical counters and independent positive bitmap.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports,
           bool SharedWindow = false,
           bool SeparateReduction = false,
           bool BinaryExponent = false,
           bool AnchorMode = false,
           bool ExhaustiveReplay = false>
__global__ void fermat_sparse_crt_rank_queue_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const uint32_t *admissible_offsets,
    uint32_t admissible_rank_count,
    const uint32_t *sparse_composite_bitmaps,
    uint32_t sparse_bitmap_words,
    uint64_t hazard_origin,
    uint32_t row_count,
    uint64_t generation,
    SparseCrtQueueState *queue,
    const uint64_t *row_generations,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t *sparse_positive_bitmaps,
    uint32_t *actual_test_count,
    uint32_t *positive_count,
    uint32_t *stale_generation_count,
     uint32_t *tested_bitmaps = nullptr,
     uint32_t *anchors = nullptr,
     uint32_t band_begin = 0u,
     uint32_t band_end = 0u,
     const uint8_t *selected_rows = nullptr) {
  constexpr uint32_t kGroupsPerBlock =
      kBlockThreads / ThreadsPerInstance;
  constexpr uint32_t kWindowEntries = 1u << WindowBits;
  static_assert(kBlockThreads % ThreadsPerInstance == 0u,
                "CGBN groups must exactly partition the CUDA block");
  static_assert(ThreadsPerInstance <= 32u &&
                    (32u % ThreadsPerInstance) == 0u,
                "CGBN group must partition one warp");

  const uint32_t group_in_block =
      threadIdx.x / ThreadsPerInstance;
  const uint32_t group_lane = threadIdx.x % ThreadsPerInstance;
  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t first_group_lane =
      (warp_lane / ThreadsPerInstance) * ThreadsPerInstance;
  const uint32_t group_mask =
      ThreadsPerInstance == 32u
          ? 0xffffffffu
          : ((1u << ThreadsPerInstance) - 1u) << first_group_lane;
  const uint32_t report_instance =
      blockIdx.x * kGroupsPerBlock +
      group_in_block;
  extern __shared__ __align__(16) unsigned char
      sparse_shared_window_storage[];
  cgbn_mem_t<BitCount> *const shared_windows =
      reinterpret_cast<cgbn_mem_t<BitCount> *>(
          sparse_shared_window_storage);
  cgbn_mem_t<BitCount> *const group_shared_window =
      SharedWindow
          ? shared_windows + group_in_block * kWindowEntries
          : nullptr;

  if (queue->generation != generation) {
    if (group_lane == 0u)
      atomicAdd(stale_generation_count, 1u);
    return;
  }

  while (true) {
    unsigned long long ticket = 0u;
    if (group_lane == 0u)
      ticket = atomicAdd(&queue->next_ticket, 1ull);
    uint32_t ticket_low = static_cast<uint32_t>(ticket);
    uint32_t ticket_high = static_cast<uint32_t>(ticket >> 32u);
    ticket_low = __shfl_sync(group_mask, ticket_low, first_group_lane);
    ticket_high = __shfl_sync(group_mask, ticket_high, first_group_lane);
    ticket =
        (static_cast<unsigned long long>(ticket_high) << 32u) |
        static_cast<unsigned long long>(ticket_low);
    if (ticket >= queue->ticket_count)
      return;

    const uint32_t row = static_cast<uint32_t>(ticket % row_count);
    const uint32_t rank = static_cast<uint32_t>(ticket / row_count);
    if (rank >= admissible_rank_count)
      return;

    bool evaluate = false;
    if (group_lane == 0u) {
      if (row_generations[row] != generation) {
        atomicAdd(stale_generation_count, 1u);
       } else if ((!ExhaustiveReplay ||
                   (selected_rows != nullptr &&
                    selected_rows[row] != 0u)) &&
                  (ExhaustiveReplay || !AnchorMode ||
                   (admissible_offsets[rank] >= band_begin &&
                    admissible_offsets[rank] < band_end)) &&
                  (ExhaustiveReplay ||
                   atomicAdd(row_dispositions + row, 0u) ==
                       kSparseCrtRowActive)) {
         const uint32_t composite =
            sparse_composite_bitmaps[
                static_cast<size_t>(row) * sparse_bitmap_words +
                (rank >> 5u)] &
            (1u << (rank & 31u));
         evaluate = composite == 0u;
         if constexpr (ExhaustiveReplay) {
           const uint32_t already_tested =
               atomicOr(tested_bitmaps +
                   static_cast<size_t>(row) * sparse_bitmap_words +
                   (rank >> 5u), 0u) &
               (1u << (rank & 31u));
           evaluate = evaluate && already_tested == 0u;
         }
      }
    }
    evaluate = __shfl_sync(
                   group_mask,
                   evaluate ? 1u : 0u,
                   first_group_lane) != 0u;
    if (!evaluate)
      continue;

    CandidateDescriptor descriptor{};
    descriptor.hazard = hazard_origin + row;
    descriptor.offset = admissible_offsets[rank];
    descriptor.reserved = row;
    bool probable = false;
    if constexpr (BinaryExponent) {
      probable = evaluate_base_two_binary<
          BitCount,
          ThreadsPerInstance,
          FastBaseTwo,
          EnableReports,
          SeparateReduction>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              report_instance);
    } else {
      probable = evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          EnableReports,
          SharedWindow,
          SeparateReduction>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              report_instance,
              group_shared_window);
    }
    if (group_lane == 0u) {
      atomicAdd(actual_test_count, 1u);
       if constexpr (AnchorMode || ExhaustiveReplay) {
        atomicOr(
            tested_bitmaps +
                static_cast<size_t>(row) * sparse_bitmap_words +
                (rank >> 5u),
            1u << (rank & 31u));
      }
      if (probable) {
        atomicAdd(positive_count, 1u);
        if constexpr (AnchorMode)
          atomicMin(anchors + row, descriptor.offset);
        atomicOr(
            sparse_positive_bitmaps +
                static_cast<size_t>(row) * sparse_bitmap_words +
                (rank >> 5u),
            1u << (rank & 31u));
         if constexpr (!ExhaustiveReplay)
           atomicCAS(row_dispositions + row,
                     kSparseCrtRowActive,
                     kSparseCrtRowNonempty);
       }
       if constexpr (!ExhaustiveReplay) {
         const uint32_t previous = atomicSub(row_remaining + row, 1u);
         if (previous == 1u) {
           atomicCAS(row_dispositions + row,
                     kSparseCrtRowActive,
                     kSparseCrtRowEmpty);
         }
       }
    }
  }
}

/* Two independent anchor bands, served by one global CGBN queue.  Tickets
 * are rank-major across all CRT rows: unlike the persistent per-row kernel,
 * the expensive modular arithmetic can occupy the whole device.  A base-two
 * hit is only a proposal; the host certifies the chosen pair and replays any
 * failed row exhaustively before a result is published. */
template <uint32_t BitCount, uint32_t ThreadsPerInstance>
__global__ void fermat_sparse_two_anchor_global_queue(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const uint32_t *admissible_offsets,
    uint32_t admissible_rank_count,
    const uint32_t *composite_bitmaps,
    uint32_t bitmap_words,
    uint64_t hazard_origin,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t conservative_minimum_gap,
    uint64_t generation,
    SparseCrtQueueState *queue,
    const uint64_t *row_generations,
    uint32_t *tested_bitmaps,
    uint32_t *positive_bitmaps,
    uint32_t *left_anchors,
    uint32_t *right_anchors,
    uint32_t *actual_test_count,
    uint32_t *positive_count,
    uint32_t *stale_generation_count,
    uint32_t *integrity_error_count) {
  constexpr uint32_t kGroupsPerBlock =
      kBlockThreads / ThreadsPerInstance;
  const uint32_t group = threadIdx.x / ThreadsPerInstance;
  const uint32_t lane = threadIdx.x % ThreadsPerInstance;
  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t first_lane =
      (warp_lane / ThreadsPerInstance) * ThreadsPerInstance;
  const uint32_t group_mask =
      ThreadsPerInstance == 32u
          ? UINT32_MAX
          : ((1u << ThreadsPerInstance) - 1u) << first_lane;
  const uint32_t instance = blockIdx.x * kGroupsPerBlock + group;
  if (queue->generation != generation) {
    if (lane == 0u)
      atomicAdd(stale_generation_count, 1u);
    return;
  }
  const uint32_t report_span = (window_size - 1u) / 2u;
  const uint32_t left_begin = report_span / 2u;
  const uint32_t left_end = min(conservative_minimum_gap, report_span);
  for (;;) {
    unsigned long long ticket = 0ull;
    if (lane == 0u)
      ticket = atomicAdd(&queue->next_ticket, 1ull);
    uint32_t low = static_cast<uint32_t>(ticket);
    uint32_t high = static_cast<uint32_t>(ticket >> 32u);
    low = __shfl_sync(group_mask, low, first_lane);
    high = __shfl_sync(group_mask, high, first_lane);
    ticket = (static_cast<unsigned long long>(high) << 32u) | low;
    if (ticket >= queue->ticket_count)
      return;
    const uint32_t row = static_cast<uint32_t>(ticket % row_count);
    const uint32_t rank = static_cast<uint32_t>(ticket / row_count);
    if (rank >= admissible_rank_count)
      return;
    bool evaluate = false;
    uint32_t *winner = nullptr;
    uint32_t offset = 0u;
    if (lane == 0u) {
      offset = admissible_offsets[rank];
      if (offset >= window_size) {
        atomicAdd(integrity_error_count, 1u);
      } else if (row_generations[row] != generation) {
        atomicAdd(stale_generation_count, 1u);
      } else {
        winner = offset >= left_begin && offset < left_end
                     ? left_anchors + row
                     : (offset >= report_span
                            ? right_anchors + row
                            : nullptr);
        if (winner != nullptr &&
            (composite_bitmaps[
                 static_cast<size_t>(row) * bitmap_words +
                 (rank >> 5u)] &
             (1u << (rank & 31u))) == 0u &&
            atomicAdd(winner, 0u) == UINT32_MAX) {
          evaluate = true;
        }
      }
    }
    evaluate = __shfl_sync(
                   group_mask, evaluate ? 1u : 0u, first_lane) != 0u;
    if (!evaluate)
      continue;
    offset = __shfl_sync(group_mask, offset, first_lane);
    CandidateDescriptor descriptor{};
    descriptor.hazard = hazard_origin + row;
    descriptor.offset = offset;
    descriptor.reserved = row;
    const bool probable = evaluate_base_two_binary<
        BitCount, ThreadsPerInstance, true, false, false>(
            report, candidate_base, candidate_step, descriptor, instance);
    if (lane == 0u) {
      atomicAdd(actual_test_count, 1u);
      atomicOr(tested_bitmaps +
                   static_cast<size_t>(row) * bitmap_words +
                   (rank >> 5u),
               1u << (rank & 31u));
      if (probable) {
        atomicAdd(positive_count, 1u);
        atomicOr(positive_bitmaps +
                     static_cast<size_t>(row) * bitmap_words +
                     (rank >> 5u),
                 1u << (rank & 31u));
        atomicMin(winner, offset);
      }
    }
  }
}

__global__ void finalize_sparse_two_anchor_global_rows(
    const uint32_t *left_anchors,
    const uint32_t *right_anchors,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t conservative_minimum_gap,
    uint32_t *row_dispositions) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= row_count)
    return;
  const uint32_t left = left_anchors[row];
  const uint32_t right = right_anchors[row];
  const uint32_t report_span = (window_size - 1u) / 2u;
  row_dispositions[row] =
      left != UINT32_MAX && right != UINT32_MAX &&
              left < conservative_minimum_gap &&
              right >= report_span && right < window_size &&
              right > left &&
              right - left < conservative_minimum_gap
          ? 1u
          : 2u;
}

/*
 * Persistent dense-descriptor service.  One block reserves a whole CGBN
 * group chunk with a single queue atomic; descriptors are already sieve
 * survivors and already carry their row, so the hot loop performs neither
 * 64-bit division/remainder nor composite bitmap rejection.  Round-robin
 * layout bounds same-row speculation while preserving the incumbent exact
 * terminal-state contract.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports>
__global__ void fermat_dense_sparse_crt_queue_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor *descriptors,
    uint32_t candidate_count,
    const uint32_t *rank_by_offset,
    uint32_t admissible_rank_count,
    uint32_t window_size,
    uint32_t sparse_bitmap_words,
    uint32_t row_count,
    uint64_t generation,
    SparseCrtQueueState *queue,
    const uint64_t *row_generations,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t *sparse_positive_bitmaps,
    uint32_t *actual_test_count,
    uint32_t *positive_count,
    uint32_t *stale_generation_count,
    uint32_t *integrity_error_count) {
  constexpr uint32_t kGroupsPerBlock =
      kBlockThreads / ThreadsPerInstance;
  static_assert(kBlockThreads % ThreadsPerInstance == 0u,
                "dense queue CGBN groups must partition the block");
  static_assert(ThreadsPerInstance <= 32u &&
                    (32u % ThreadsPerInstance) == 0u,
                "dense queue CGBN groups must partition one warp");

  const uint32_t group = threadIdx.x / ThreadsPerInstance;
  const uint32_t group_lane = threadIdx.x % ThreadsPerInstance;
  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t first_group_lane =
      (warp_lane / ThreadsPerInstance) * ThreadsPerInstance;
  const uint32_t group_mask =
      ThreadsPerInstance == 32u
          ? 0xffffffffu
          : ((1u << ThreadsPerInstance) - 1u) << first_group_lane;
  const uint32_t report_instance =
      blockIdx.x * kGroupsPerBlock + group;
  __shared__ unsigned long long chunk_base;

  if (queue->generation != generation) {
    if (threadIdx.x == 0u)
      atomicAdd(stale_generation_count, 1u);
    return;
  }

  while (true) {
    if (threadIdx.x == 0u) {
      chunk_base = atomicAdd(
          &queue->next_ticket,
          static_cast<unsigned long long>(kGroupsPerBlock));
    }
    __syncthreads();
    const unsigned long long base = chunk_base;
    if (base >= candidate_count)
      return;
    const unsigned long long wide_index = base + group;
    const bool in_range = wide_index < candidate_count;
    const uint32_t index = static_cast<uint32_t>(wide_index);
    CandidateDescriptor descriptor{};
    if (in_range)
      descriptor = descriptors[index];

    bool evaluate = false;
    uint32_t rank = kInvalidSparseCrtRank;
    if (in_range && group_lane == 0u &&
        descriptor.reserved != kInvalidCandidateLocalRow) {
      if (descriptor.reserved >= row_count ||
          descriptor.offset >= window_size) {
        atomicAdd(integrity_error_count, 1u);
      } else {
        rank = rank_by_offset[descriptor.offset];
        if (rank >= admissible_rank_count) {
          atomicAdd(integrity_error_count, 1u);
        } else if (row_generations[descriptor.reserved] != generation) {
          atomicAdd(stale_generation_count, 1u);
        } else {
          evaluate = atomicAdd(
                         row_dispositions + descriptor.reserved,
                         0u) == kSparseCrtRowActive;
        }
      }
    }
    evaluate = __shfl_sync(
                   group_mask,
                   evaluate ? 1u : 0u,
                   first_group_lane) != 0u;

    bool probable = false;
    if (evaluate) {
      probable = evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          EnableReports,
          false,
          false>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              report_instance,
              nullptr);
    }
    if (evaluate && group_lane == 0u) {
      atomicAdd(actual_test_count, 1u);
      if (probable) {
        atomicAdd(positive_count, 1u);
        atomicOr(
            sparse_positive_bitmaps +
                static_cast<size_t>(descriptor.reserved) *
                    sparse_bitmap_words +
                (rank >> 5u),
            1u << (rank & 31u));
        atomicCAS(row_dispositions + descriptor.reserved,
                  kSparseCrtRowActive,
                  kSparseCrtRowNonempty);
      }
      const uint32_t previous =
          atomicSub(row_remaining + descriptor.reserved, 1u);
      if (previous == 0u) {
        atomicAdd(integrity_error_count, 1u);
      } else if (previous == 1u) {
        atomicCAS(row_dispositions + descriptor.reserved,
                  kSparseCrtRowActive,
                  kSparseCrtRowEmpty);
      }
    }
    __syncthreads();
  }
}

/*
 * Persistent row service for the compact dense domain.  One warp owns one row
 * at a time and its eight TPI4 groups evaluate a bounded wave.  Completed
 * warps pull another row from the device queue, so long rows no longer pin a
 * block and the host no longer launches, compacts or synchronizes every wave.
 * A row has exactly one owner; its cursor, remaining count and disposition are
 * therefore updated without cross-row speculation or per-candidate atomics.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports,
          bool DirectSmallPower = false>
__global__ void fermat_dense_sparse_crt_row_queue_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor *descriptors,
    const uint32_t *candidate_offsets,
    const uint32_t *candidate_counts,
    uint32_t row_count,
    const uint32_t *rank_by_offset,
    uint32_t admissible_rank_count,
    uint32_t window_size,
    uint32_t sparse_bitmap_words,
    uint64_t generation,
    SparseCrtQueueState *queue,
    const uint64_t *row_generations,
    uint32_t *row_cursors,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t *sparse_positive_bitmaps,
    uint32_t *actual_test_count,
    uint32_t *positive_count,
    uint32_t *stale_generation_count,
    uint32_t *integrity_error_count) {
  constexpr uint32_t kWarpsPerBlock = kBlockThreads / 32u;
  constexpr uint32_t kGroupsPerWarp = 32u / ThreadsPerInstance;
  static_assert(ThreadsPerInstance == 4u,
                "dense row queue is qualified for TPI4 only");
  static_assert(kBlockThreads % 32u == 0u,
                "dense row queue requires whole warps");

  const uint32_t warp = threadIdx.x / 32u;
  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t group = warp_lane / ThreadsPerInstance;
  const uint32_t group_lane = warp_lane % ThreadsPerInstance;
  const uint32_t first_group_lane = group * ThreadsPerInstance;
  const uint32_t group_mask =
      ((1u << ThreadsPerInstance) - 1u) << first_group_lane;
  const uint32_t report_instance =
      (blockIdx.x * kWarpsPerBlock + warp) * kGroupsPerWarp + group;

  __shared__ uint32_t shared_rows[kWarpsPerBlock];
  __shared__ uint32_t shared_cursors[kWarpsPerBlock];
  __shared__ uint32_t shared_counts[kWarpsPerBlock];
  __shared__ uint32_t shared_done[kWarpsPerBlock];
  __shared__ uint8_t shared_results[kWarpsPerBlock][kGroupsPerWarp];

  if (queue->generation != generation) {
    if (warp_lane == 0u)
      atomicAdd(stale_generation_count, 1u);
    return;
  }

  while (true) {
    if (warp_lane == 0u) {
      const unsigned long long ticket =
          atomicAdd(&queue->next_ticket, 1ull);
      shared_rows[warp] =
          ticket < static_cast<unsigned long long>(row_count)
              ? static_cast<uint32_t>(ticket)
              : kInvalidCandidateLocalRow;
      shared_cursors[warp] = 0u;
      shared_counts[warp] = 0u;
      shared_done[warp] = 0u;
      if (shared_rows[warp] != kInvalidCandidateLocalRow) {
        const uint32_t row = shared_rows[warp];
        if (row_generations[row] != generation) {
          atomicAdd(stale_generation_count, 1u);
          shared_done[warp] = 1u;
        } else {
          const uint32_t count = candidate_counts[row];
          shared_counts[warp] = count;
          row_cursors[row] = 0u;
          if (count == 0u) {
            row_remaining[row] = 0u;
            row_dispositions[row] = kSparseCrtRowEmpty;
            shared_done[warp] = 1u;
          } else if (atomicAdd(row_dispositions + row, 0u) !=
                     kSparseCrtRowActive) {
            atomicAdd(integrity_error_count, 1u);
            shared_done[warp] = 1u;
          }
        }
      }
    }
    __syncwarp();
    if (shared_rows[warp] == kInvalidCandidateLocalRow)
      return;

    while (shared_done[warp] == 0u) {
      if (group_lane == 0u)
        shared_results[warp][group] = 0u;
      __syncwarp();

      const uint32_t row = shared_rows[warp];
      const uint32_t cursor = shared_cursors[warp];
      const uint32_t count = shared_counts[warp];
      const uint32_t remaining = cursor < count ? count - cursor : 0u;
      const uint32_t live = min(kGroupsPerWarp, remaining);
      bool probable = false;
      bool descriptor_valid = false;
      CandidateDescriptor descriptor{};
      if (group < live) {
        descriptor = descriptors[candidate_offsets[row] + cursor + group];
        descriptor_valid = descriptor.reserved == row &&
                           descriptor.offset < window_size;
        if (!descriptor_valid && group_lane == 0u)
          atomicAdd(integrity_error_count, 1u);
        descriptor_valid = __shfl_sync(
                               group_mask,
                               descriptor_valid ? 1u : 0u,
                               first_group_lane) != 0u;
        if (descriptor_valid) {
          probable = evaluate_base_two_windowed<
              BitCount,
              ThreadsPerInstance,
              WindowBits,
              FastBaseTwo,
              EnableReports,
              false,
              false,
              DirectSmallPower,
              DirectSmallPower>(
                  report,
                  candidate_base,
                  candidate_step,
                  descriptor,
                  report_instance,
                  nullptr);
        }
      }

      if (group < live && group_lane == 0u && probable) {
        const uint32_t rank = rank_by_offset[descriptor.offset];
        if (rank >= admissible_rank_count) {
          atomicAdd(integrity_error_count, 1u);
        } else {
          shared_results[warp][group] = 1u;
          atomicAdd(positive_count, 1u);
          atomicOr(
              sparse_positive_bitmaps +
                  static_cast<size_t>(row) * sparse_bitmap_words +
                  (rank >> 5u),
              1u << (rank & 31u));
        }
      }
      __syncwarp();

      if (warp_lane == 0u) {
        atomicAdd(actual_test_count, live);
        const uint32_t next_cursor = cursor + live;
        shared_cursors[warp] = next_cursor;
        row_cursors[row] = next_cursor;
        row_remaining[row] = count - next_cursor;
        bool positive = false;
        for (uint32_t index = 0u; index < live; ++index)
          positive = positive || shared_results[warp][index] != 0u;
        if (positive) {
          row_dispositions[row] = kSparseCrtRowNonempty;
          shared_done[warp] = 1u;
        } else if (next_cursor == count) {
          row_dispositions[row] = kSparseCrtRowEmpty;
          shared_done[warp] = 1u;
        }
      }
      __syncwarp();
    }
  }
}

#include "AstraResidentG2.cuh"

/*
 * One warp owns one sparse CRT row.  Four TPI8 groups execute one bounded
 * wave, then stop selecting work for that row as soon as any exact base-two
 * positive is observed.  The terminal wave is retained in full, while the
 * rank-major queue's cross-row speculative overrun is removed.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports,
          bool BinaryExponent>
__global__ void fermat_sparse_crt_warp_row_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const uint32_t *admissible_offsets,
    uint32_t admissible_rank_count,
    const uint32_t *sparse_composite_bitmaps,
    uint32_t sparse_bitmap_words,
    uint64_t hazard_origin,
    uint32_t row_count,
    uint64_t generation,
    const uint64_t *row_generations,
    uint32_t *row_remaining,
    uint32_t *row_dispositions,
    uint32_t *sparse_positive_bitmaps,
    uint32_t *actual_test_count,
    uint32_t *positive_count,
    uint32_t *stale_generation_count) {
  constexpr uint32_t kWarpsPerRow = 4u;
  constexpr uint32_t kRowBlockThreads = 32u * kWarpsPerRow;
  constexpr uint32_t kGroupsPerRow =
      kRowBlockThreads / ThreadsPerInstance;
  static_assert(ThreadsPerInstance == 8u,
                "warp-row is qualified for TPI8 only");
  static_assert(kGroupsPerRow == 16u,
                "warp-row requires sixteen PRP groups per wave");

  const uint32_t row = blockIdx.x;
  if (row >= row_count || blockDim.x != kRowBlockThreads)
    return;
  const uint32_t group = threadIdx.x / ThreadsPerInstance;
  const uint32_t group_lane = threadIdx.x % ThreadsPerInstance;
  __shared__ uint32_t next_rank;
  __shared__ uint32_t wave_count;
  __shared__ uint32_t wave_ranks[kGroupsPerRow];
  __shared__ uint8_t wave_results[kGroupsPerRow];
  __shared__ uint32_t row_done;

  if (threadIdx.x == 0u) {
    next_rank = 0u;
    wave_count = 0u;
    row_done = 0u;
    if (row_generations[row] != generation) {
      atomicAdd(stale_generation_count, 1u);
      row_done = 1u;
    } else if (atomicAdd(row_dispositions + row, 0u) !=
               kSparseCrtRowActive) {
      row_done = 1u;
    }
  }
  __syncthreads();

  while (row_done == 0u) {
    if (threadIdx.x < kGroupsPerRow)
      wave_results[threadIdx.x] = 0u;
    if (threadIdx.x == 0u) {
      wave_count = 0u;
      while (next_rank < admissible_rank_count &&
             wave_count < kGroupsPerRow) {
        const uint32_t rank = next_rank++;
        const uint32_t composite =
            sparse_composite_bitmaps[
                static_cast<size_t>(row) * sparse_bitmap_words +
                (rank >> 5u)] &
            (1u << (rank & 31u));
        if (composite == 0u)
          wave_ranks[wave_count++] = rank;
      }
      if (wave_count == 0u) {
        row_remaining[row] = 0u;
        atomicCAS(row_dispositions + row,
                  kSparseCrtRowActive,
                  kSparseCrtRowEmpty);
        row_done = 1u;
      } else {
        atomicAdd(actual_test_count, wave_count);
      }
    }
    __syncthreads();
    if (row_done != 0u)
      break;

    const uint32_t live = wave_count;
    bool probable = false;
    CandidateDescriptor descriptor{};
    uint32_t rank = 0u;
    if (group < live) {
      rank = wave_ranks[group];
      descriptor.hazard = hazard_origin + row;
      descriptor.offset = admissible_offsets[rank];
      descriptor.reserved = row;
      if constexpr (BinaryExponent) {
        probable = evaluate_base_two_binary<
            BitCount,
            ThreadsPerInstance,
            FastBaseTwo,
            EnableReports,
            false>(
                report,
                candidate_base,
                candidate_step,
                descriptor,
                row * kGroupsPerRow + group);
      } else {
        probable = evaluate_base_two_windowed<
            BitCount,
            ThreadsPerInstance,
            WindowBits,
            FastBaseTwo,
            EnableReports,
            false,
            false>(
                report,
                candidate_base,
                candidate_step,
                descriptor,
                row * kGroupsPerRow + group,
                nullptr);
      }
    }
    if (group < live && group_lane == 0u) {
      wave_results[group] = probable ? 1u : 0u;
      if (probable) {
        atomicAdd(positive_count, 1u);
        atomicOr(
            sparse_positive_bitmaps +
                static_cast<size_t>(row) * sparse_bitmap_words +
                (rank >> 5u),
            1u << (rank & 31u));
      }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
      const uint32_t previous_remaining = row_remaining[row];
      row_remaining[row] =
          previous_remaining > live ? previous_remaining - live : 0u;
      bool positive = false;
      for (uint32_t index = 0u; index < live; ++index)
        positive = positive || wave_results[index] != 0u;
      if (positive) {
        atomicCAS(row_dispositions + row,
                  kSparseCrtRowActive,
                  kSparseCrtRowNonempty);
        row_done = 1u;
      } else if (next_rank >= admissible_rank_count) {
        row_remaining[row] = 0u;
        atomicCAS(row_dispositions + row,
                  kSparseCrtRowActive,
                  kSparseCrtRowEmpty);
        row_done = 1u;
      }
    }
    __syncthreads();
  }
}

template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports,
          bool DirectExponentSource = false,
          bool SmallPowerWindow = false,
          bool SymmetricSquare = false>
__global__ void fermat_candidates_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor *descriptors,
    uint8_t *results,
    uint32_t count,
    uint32_t *positive_count) {
  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instance =
      global_thread / ThreadsPerInstance;
  if (instance >= count)
    return;

  const CandidateDescriptor descriptor = descriptors[instance];
  if (descriptor.reserved == kInvalidCandidateLocalRow) {
    if ((global_thread % ThreadsPerInstance) == 0u)
      results[instance] = 0u;
    return;
  }

  const bool probable =
      evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          EnableReports,
          false,
          SymmetricSquare,
          DirectExponentSource,
          SmallPowerWindow>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              instance);
  if ((global_thread % ThreadsPerInstance) == 0u) {
    results[instance] = probable ? 1u : 0u;
    if (probable)
      atomicAdd(positive_count, 1u);
  }
}

// NVIDIA G1 candidate: independent generic Montgomery arithmetic. Descriptor,
// row, sieve, frontier and network accounting are unchanged. Mode2 compares
// every result in the real Golden execution against its original CGBN kernel.
__global__ __launch_bounds__(96,4) void fermat_candidates_astra_gecc768(
    const uint32_t* base,const uint32_t* step,
    const CandidateDescriptor* descriptors,uint8_t* results,
    uint32_t count,uint32_t* positive_count) {
  const uint32_t instance=blockIdx.x*blockDim.x+threadIdx.x;
  if(instance>=count) return;
  const CandidateDescriptor descriptor=descriptors[instance];
  if(descriptor.reserved==kInvalidCandidateLocalRow) {
    results[instance]=0u;return;
  }
  const bool probable=astra_x006::descriptor_euler768(
      base,step,descriptor.reserved,descriptor.offset);
  results[instance]=probable?1u:0u;
  if(probable && positive_count) atomicAdd(positive_count,1u);
}

inline void astra_x006_begin(){unsigned zero=0;CUDA_CHECK(cudaMemcpyToSymbol(astra_x006::fault,&zero,sizeof(zero)));}
inline void astra_x006_check(){unsigned fault=0;CUDA_CHECK(cudaMemcpyFromSymbol(&fault,astra_x006::fault,sizeof(fault)));if(fault)throw std::runtime_error("X006 unsupported descriptor: whole batch rejected");}

template<uint32_t ReferenceTpi>
void launch_astra_gecc_or_reference(cgbn_error_report_t* report,
    cgbn_mem_t<768u>* base,cgbn_mem_t<768u>* step,
    const CandidateDescriptor* descriptors,uint8_t* results,
    uint32_t count,uint32_t* positive_count) {
  const char* option=std::getenv("GAPMINER_CRT_ASTRA_GECC_G1");
  int mode=option && std::strcmp(option,"1")==0?1:
                 option && std::strcmp(option,"2")==0?2:0;
#if defined(_WIN32)
  AstraG1Control* control=astra_g1_control(mode);
  if(control) {
    const LONG selected=InterlockedCompareExchange(&control->mode,0,0);
    mode=selected>=0 && selected<=2?static_cast<int>(selected):0;
    if(InterlockedCompareExchange(&control->fault,0,0)!=0)
      throw std::runtime_error("G1 control fault latched; batch rejected");
  }
#endif
  static std::atomic<int> previous{-1};
  if(previous.exchange(mode)!=mode) {
    std::fprintf(stderr,"[astra-x006] mode=%d (0=reference,1=candidate,2=full-shadow)\n",mode);
  }
  if(count==0u) return;
  constexpr uint32_t kAstraBlockThreads=96u;
  // The GECC backend is already selected by the controller. Avoid silently
  // switching small waves back to the separate CGBN exponentiation path.
  if(mode==1 && count>=32768u) {
#if defined(_WIN32)
    if(control)InterlockedIncrement64(&control->candidate_calls);
#endif
    astra_x006_begin();
    fermat_candidates_astra_gecc768<<<(count+kAstraBlockThreads-1u)/kAstraBlockThreads,kAstraBlockThreads>>>(
        reinterpret_cast<const uint32_t*>(base),reinterpret_cast<const uint32_t*>(step),
        descriptors,results,count,positive_count);
    CUDA_CHECK(cudaGetLastError());astra_x006_check();
    return;
  }
  constexpr uint32_t reference_instances=kBlockThreads/ReferenceTpi;
#if defined(_WIN32)
  if(control)InterlockedIncrement64(&control->reference_calls);
#endif
  fermat_candidates_windowed<768u,ReferenceTpi,5u,true,false,true,true,false>
      <<<(count+reference_instances-1u)/reference_instances,kBlockThreads>>>(
          report,base,step,descriptors,results,count,positive_count);
  if(mode!=2) return;
  CUDA_CHECK(cudaGetLastError());
  uint8_t* shadow=nullptr;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&shadow),count));
  try {
    astra_x006_begin();
    fermat_candidates_astra_gecc768<<<(count+kAstraBlockThreads-1u)/kAstraBlockThreads,kAstraBlockThreads>>>(
        reinterpret_cast<const uint32_t*>(base),reinterpret_cast<const uint32_t*>(step),
        descriptors,shadow,count,nullptr);
    CUDA_CHECK(cudaGetLastError());astra_x006_check();
    std::vector<uint8_t> golden(count),candidate(count);
    CUDA_CHECK(cudaMemcpy(golden.data(),results,count,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(candidate.data(),shadow,count,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(shadow));shadow=nullptr;
    if(golden!=candidate) {
#if defined(_WIN32)
      if(control)InterlockedExchange(&control->fault,1);
#endif
      throw std::runtime_error("G1 exact Golden shadow mismatch; batch rejected");
    }
#if defined(_WIN32)
    if(control)InterlockedExchangeAdd64(&control->shadow_tests,count);
#endif
    static std::atomic<uint64_t> total{0};
    const uint64_t before=total.fetch_add(count);
    if(before/1000000u!=(before+count)/1000000u || before==0u)
      std::fprintf(stderr,"[astra-x006] exact-shadow-tested=%llu mismatches=0\n",
          static_cast<unsigned long long>(before+count));
  } catch(...) { if(shadow)cudaFree(shadow);throw; }
}

/*
 * One CGBN instance owns one certified CRT row.  Every instance evaluates the
 * left endpoint.  The same instance evaluates the right endpoint if and only
 * if the left predicate passed; no descriptor queue, sieve, interior scan or
 * speculative wave exists in this lane.
 *
 * left_positive_count is both an integrity witness and the exact number of
 * conditional right-hand evaluations.  Consequently the physical work is
 * row_count + left_positive_count, and the host validates that identity before
 * publishing the bitmap.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo>
__global__ void fermat_certified_endpoint_pairs_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    uint32_t row_count,
    uint32_t right_delta,
    uint32_t *pair_positive_words,
    uint32_t *pair_positive_rows,
    uint32_t *left_positive_count,
    uint32_t *pair_positive_count,
    uint32_t *positive_count) {
  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instance =
      global_thread / ThreadsPerInstance;
  if (instance >= row_count)
    return;

  CandidateDescriptor descriptor{};
  descriptor.hazard = instance;
  descriptor.offset = 0u;
  descriptor.reserved = instance;
  const bool left_positive =
      evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          false>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              instance * 2u);
  const bool leader =
      (global_thread % ThreadsPerInstance) == 0u;
  if (leader && left_positive) {
    atomicAdd(left_positive_count, 1u);
    atomicAdd(positive_count, 1u);
  }
  if (!left_positive)
    return;

  descriptor.offset = right_delta;
  const bool right_positive =
      evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          false>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              instance * 2u + 1u);
  if (leader && right_positive) {
    const uint32_t slot = atomicAdd(pair_positive_count, 1u);
    pair_positive_rows[slot] = instance;
    atomicAdd(positive_count, 1u);
    atomicOr(pair_positive_words + (instance >> 5u),
             UINT32_C(1) << (instance & 31u));
  }
}

/*
 * Phase one of the exact anchored schedule.  All left endpoints run at full
 * device occupancy; only positive anchors enter the compact fallback queue.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool DirectExponentSource = false,
          bool SmallPowerWindow = false>
__global__ void fermat_anchored_endpoint_left_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    uint32_t row_count,
    const uint32_t *sparse_offsets,
    uint64_t hazard_origin,
    bool rotating_anchor,
    uint32_t *positive_rows,
    uint32_t *left_positive_count,
    uint32_t *actual_test_count,
    uint32_t *endpoint_positive_count) {
  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t row = global_thread / ThreadsPerInstance;
  if (row >= row_count)
    return;

  CandidateDescriptor descriptor{};
  descriptor.hazard = row;
  descriptor.offset = rotating_anchor
      ? sparse_offsets[
            rotating_anchor_rank_device(hazard_origin + row)]
      : 0u;
  descriptor.reserved = row;
  const bool positive =
      evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          false,
          false,
          false,
          DirectExponentSource,
          SmallPowerWindow>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              row);
  if ((global_thread % ThreadsPerInstance) != 0u)
    return;
  atomicAdd(actual_test_count, 1u);
  if (positive) {
    const uint32_t slot = atomicAdd(left_positive_count, 1u);
    positive_rows[slot] = row;
    atomicAdd(endpoint_positive_count, 1u);
  }
}

/*
 * Phase two consumes only positive anchors.  Every open-interval CRT
 * survivor is tested until the first positive blocker.  The right endpoint
 * is tested and published only after complete negative interior exhaustion.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          uint32_t FallbackLanes,
          bool DirectExponentSource = false,
          bool SmallPowerWindow = false>
__global__ void fermat_anchored_endpoint_interior_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const uint32_t *sparse_offsets,
    uint32_t sparse_count,
    uint32_t right_delta,
    uint32_t target_delta,
    uint64_t hazard_origin,
    bool rotating_anchor,
    const uint32_t *positive_rows,
    const uint32_t *left_positive_count,
    uint32_t *interior_positive_offsets,
    uint32_t *actual_test_count) {
  static_assert(FallbackLanes != 0u, "fallback lane count must be positive");
  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instances_per_block = blockDim.x / ThreadsPerInstance;
  const uint32_t group_index =
      blockIdx.x * instances_per_block +
      threadIdx.x / ThreadsPerInstance;
  const uint32_t group_stride = gridDim.x * instances_per_block;
  const bool leader =
      (global_thread % ThreadsPerInstance) == 0u;

  const uint32_t queue_count = *left_positive_count;
  const uint64_t total_work =
      static_cast<uint64_t>(queue_count) * FallbackLanes;
  for (uint64_t work_index = group_index;
       work_index < total_work;
       work_index += group_stride) {
    const uint32_t queue_index =
        static_cast<uint32_t>(work_index / FallbackLanes);
    const uint32_t lane =
        static_cast<uint32_t>(work_index % FallbackLanes);
    const uint32_t row = positive_rows[queue_index];
    const uint32_t anchor_rank = rotating_anchor
        ? rotating_anchor_rank_device(hazard_origin + row)
        : 0u;
    const uint32_t anchor_offset = sparse_offsets[anchor_rank];
    const uint32_t tail_end = rotating_anchor
        ? anchor_offset + target_delta
        : right_delta;

    CandidateDescriptor descriptor{};
    descriptor.hazard = row;
    descriptor.reserved = row;
    for (uint32_t rank = anchor_rank + 1u + lane; rank < sparse_count;
         rank += FallbackLanes) {
      const uint32_t offset = sparse_offsets[rank];
      if (offset <= anchor_offset || offset >= tail_end)
        break;
      /*
       * Another lane may already have found an earlier base-2 positive.  Every
       * lane still completes all of its assigned ranks below that offset, so
       * the final atomic minimum is the exact first positive in rank order.
       */
      if (offset >= interior_positive_offsets[row])
        break;
      descriptor.offset = offset;
      const bool blocker_positive =
          evaluate_base_two_windowed<
              BitCount,
              ThreadsPerInstance,
              WindowBits,
              FastBaseTwo,
              false,
              false,
              false,
              DirectExponentSource,
              SmallPowerWindow>(
                  report,
                  candidate_base,
                  candidate_step,
                  descriptor,
                  row);
      if (leader)
        atomicAdd(actual_test_count, 1u);
      if (blocker_positive) {
        if (leader)
          atomicMin(interior_positive_offsets + row, offset);
        break;
      }
    }
  }
}

/*
 * A dynamic-tail row needs no artificial right endpoint.  Once its START is
 * base-2 positive and every admissible offset strictly below the exact target
 * gap is negative, publish the START for the mandatory host PoW::valid gate.
 * The bitmap is therefore a routing decision, not another physical PRP.
 */
__global__ void publish_anchored_dynamic_tail_survivors(
    const uint32_t *positive_rows,
    const uint32_t *left_positive_count,
    const uint32_t *interior_positive_offsets,
    uint32_t *survivor_words) {
  const uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (queue_index >= *left_positive_count)
    return;
  const uint32_t row = positive_rows[queue_index];
  if (interior_positive_offsets[row] == UINT32_MAX) {
    atomicOr(survivor_words + (row >> 5u),
             UINT32_C(1) << (row & 31u));
  }
}

template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo>
__global__ void fermat_anchored_endpoint_right_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    uint32_t right_delta,
    const uint32_t *positive_rows,
    const uint32_t *left_positive_count,
    uint32_t *pair_positive_words,
    const uint32_t *interior_positive_offsets,
    uint32_t *actual_test_count,
    uint32_t *endpoint_positive_count) {
  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t queue_index =
      (threadIdx.x / ThreadsPerInstance) * gridDim.x + blockIdx.x;
  if (queue_index >= *left_positive_count)
    return;
  const uint32_t row = positive_rows[queue_index];
  if (interior_positive_offsets[row] != UINT32_MAX)
    return;
  const bool leader =
      (global_thread % ThreadsPerInstance) == 0u;

  CandidateDescriptor descriptor{};
  descriptor.hazard = row;
  descriptor.reserved = row;
  descriptor.offset = right_delta;
  const bool right_positive =
      evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          false>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              row);
  if (leader) {
    atomicAdd(actual_test_count, 1u);
    if (right_positive) {
      atomicAdd(endpoint_positive_count, 1u);
      atomicOr(pair_positive_words + (row >> 5u),
               UINT32_C(1) << (row & 31u));
    }
  }
}

/*
 * Bitmap-native CRT row frontier.
 *
 * One CUDA block owns one CRT row for one bounded epoch.  Thread zero resumes
 * the row's resident bitmap cursor; the block's CGBN groups test a bounded
 * number of waves in parallel and persist the cursor before returning.  A row
 * stops as soon as a complete wave contains an authenticated base-2 positive.
 * Only a row with no positive after exhausting every survivor remains EMPTY.
 *
 * This deliberately removes the descriptor compaction, prepare, scatter and
 * finalize kernels from the row-decision hot path.  Epochs bound Windows TDR
 * and cancellation exposure; a conditional CUDA Graph can later own the same
 * state transition without changing its semantics.  Every positive in the
 * terminal wave is still recorded, keeping the independent positive-count
 * and bitmap-popcount integrity equality exact.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports>
__global__ void fermat_crt_rows_bitmap_frontier_epoch_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const uint32_t *composite_bitmaps,
    const uint8_t *selected_rows,
    uint64_t hazard_origin,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t epoch_wave_count,
    uint32_t *row_scan_words,
    uint32_t *row_pending_bits,
    uint8_t *active_rows,
    uint32_t *prime_bitmaps,
    uint32_t *actual_test_count,
    uint32_t *positive_count) {
  constexpr uint32_t kGroupsPerBlock =
      kBlockThreads / ThreadsPerInstance;
  static_assert(kBlockThreads % ThreadsPerInstance == 0u,
                "CGBN groups must exactly partition the CUDA block");

  const uint32_t row = blockIdx.x;
  if (row >= row_count || blockDim.x != kBlockThreads) {
    return;
  }
  if ((selected_rows != nullptr && selected_rows[row] == 0u) ||
      active_rows[row] == 0u) {
    if (threadIdx.x == 0u)
      active_rows[row] = 0u;
    return;
  }

  const uint32_t group = threadIdx.x / ThreadsPerInstance;
  const uint32_t group_lane = threadIdx.x % ThreadsPerInstance;
  const uint32_t *const composite_row =
      composite_bitmaps + static_cast<size_t>(row) * bitmap_words;

  __shared__ uint32_t scan_word;
  __shared__ uint32_t survivor_word;
  __shared__ uint32_t survivor_word_base;
  __shared__ uint32_t wave_count;
  __shared__ uint32_t wave_positive;
  __shared__ uint32_t row_done;
  __shared__ uint32_t wave_offsets[kGroupsPerBlock];
  __shared__ uint8_t wave_results[kGroupsPerBlock];

  if (threadIdx.x == 0u) {
    scan_word = row_scan_words[row];
    survivor_word = row_pending_bits[row];
    survivor_word_base =
        survivor_word != 0u && scan_word != 0u
            ? (scan_word - 1u) * 32u
            : 0u;
    row_done = 0u;
  }
  __syncthreads();

  for (uint32_t epoch_wave = 0u;
       epoch_wave < epoch_wave_count;
       ++epoch_wave) {
    if (threadIdx.x < kGroupsPerBlock)
      wave_results[threadIdx.x] = 0u;
    if (threadIdx.x == 0u) {
      wave_count = 0u;
      wave_positive = 0u;
      while (wave_count < kGroupsPerBlock) {
        if (survivor_word == 0u) {
          if (scan_word >= bitmap_words)
            break;
          uint32_t valid_mask = 0xffffffffu;
          if (scan_word + 1u == bitmap_words &&
              (window_size & 31u) != 0u) {
            valid_mask = (1u << (window_size & 31u)) - 1u;
          }
          survivor_word = (~composite_row[scan_word]) & valid_mask;
          survivor_word_base = scan_word * 32u;
          ++scan_word;
          continue;
        }
        const uint32_t bit = static_cast<uint32_t>(
            __ffs(static_cast<int>(survivor_word)) - 1);
        wave_offsets[wave_count++] = survivor_word_base + bit;
        survivor_word &= survivor_word - 1u;
      }
      if (wave_count != 0u) {
        atomicAdd(actual_test_count, wave_count);
      } else {
        row_done = 1u;
      }
    }
    __syncthreads();

    const uint32_t live = wave_count;
    if (live == 0u)
      break;

    bool probable = false;
    CandidateDescriptor descriptor{};
    if (group < live) {
      descriptor.hazard = hazard_origin + row;
      descriptor.offset = wave_offsets[group];
      descriptor.reserved = row;
      probable = evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          EnableReports>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              row * kGroupsPerBlock + group);
    }
    if (group < live && group_lane == 0u) {
      wave_results[group] = probable ? 1u : 0u;
      if (probable) {
        atomicAdd(positive_count, 1u);
        atomicOr(
            prime_bitmaps +
                static_cast<size_t>(row) * bitmap_words +
                (descriptor.offset >> 5u),
            1u << (descriptor.offset & 31u));
      }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
      for (uint32_t index = 0u; index < live; ++index)
        wave_positive |= wave_results[index] != 0u ? 1u : 0u;
      if (wave_positive != 0u)
        row_done = 1u;
    }
    __syncthreads();
    if (row_done != 0u)
      break;
  }

  if (threadIdx.x == 0u) {
    row_scan_words[row] = scan_word;
    row_pending_bits[row] = survivor_word;
    if (row_done != 0u)
      active_rows[row] = 0u;
  }
}

/*
 * E03c3 persistent edge-inward frontier.  One block owns one complete CRT
 * row and never returns between waves.  The left and right halves of every
 * wave search simultaneously for speculative base-2 anchors.  Once both
 * anchors exist and their strict distance is below the conservative minimum
 * qualifying gap, the untouched interior is physically omitted.  Otherwise
 * the same block exhausts every still-untested survivor before returning.
 * Host code must authenticate both covered-row anchors exactly; a rejected
 * anchor taints the row and requires a complete replay before publication.
 */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports>
__global__ void fermat_crt_rows_persistent_edge_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const uint32_t *composite_bitmaps,
    const uint8_t *selected_rows,
    uint64_t hazard_origin,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t conservative_minimum_gap,
    uint32_t *tested_bitmaps,
    uint32_t *prime_bitmaps,
    uint32_t *left_anchors,
    uint32_t *right_anchors,
    uint32_t *row_dispositions,
    uint32_t *actual_test_count,
    uint32_t *positive_count) {
  constexpr uint32_t kGroupsPerBlock =
      kBlockThreads / ThreadsPerInstance;
  constexpr uint32_t kPerSide = kGroupsPerBlock / 2u;
  static_assert(kGroupsPerBlock >= 2u &&
                    (kGroupsPerBlock & 1u) == 0u,
                "persistent edge frontier requires paired CGBN groups");
  const uint32_t row = blockIdx.x;
  if (row >= row_count || blockDim.x != kBlockThreads)
    return;
  if (selected_rows != nullptr && selected_rows[row] == 0u)
    return;
  const uint32_t group = threadIdx.x / ThreadsPerInstance;
  const uint32_t group_lane = threadIdx.x % ThreadsPerInstance;
  const uint32_t *const composite =
      composite_bitmaps + static_cast<size_t>(row) * bitmap_words;
  uint32_t *const tested =
      tested_bitmaps + static_cast<size_t>(row) * bitmap_words;
  uint32_t *const positives =
      prime_bitmaps + static_cast<size_t>(row) * bitmap_words;

  __shared__ uint32_t offsets[kGroupsPerBlock];
  __shared__ uint8_t results[kGroupsPerBlock];
  __shared__ uint32_t left_cursor;
  __shared__ uint32_t right_cursor;
  __shared__ uint32_t left_anchor;
  __shared__ uint32_t right_anchor;
  __shared__ uint32_t left_count;
  __shared__ uint32_t wave_count;
  __shared__ uint32_t fallback;
  __shared__ uint32_t finished;

  if (threadIdx.x == 0u) {
    left_cursor = 0u;
    right_cursor = window_size;
    left_anchor = UINT32_MAX;
    right_anchor = UINT32_MAX;
    fallback = 0u;
    finished = 0u;
  }
  __syncthreads();

  while (finished == 0u) {
    if (threadIdx.x == 0u) {
      wave_count = 0u;
      left_count = 0u;
      if (fallback == 0u) {
        if (left_anchor == UINT32_MAX) {
          while (left_cursor < right_cursor && left_count < kPerSide) {
            const uint32_t offset = left_cursor++;
            const uint32_t mask = 1u << (offset & 31u);
            if ((composite[offset >> 5u] & mask) == 0u &&
                (tested[offset >> 5u] & mask) == 0u) {
              offsets[wave_count++] = offset;
              ++left_count;
            }
          }
        }
        if (right_anchor == UINT32_MAX) {
          uint32_t right_count = 0u;
          while (right_cursor > left_cursor && right_count < kPerSide) {
            const uint32_t offset = --right_cursor;
            const uint32_t mask = 1u << (offset & 31u);
            if ((composite[offset >> 5u] & mask) == 0u &&
                (tested[offset >> 5u] & mask) == 0u) {
              offsets[wave_count++] = offset;
              ++right_count;
            }
          }
        }
        if (wave_count == 0u) {
          fallback = 1u;
          left_cursor = 0u;
        }
      }
      if (fallback != 0u && wave_count == 0u) {
        while (left_cursor < window_size &&
               wave_count < kGroupsPerBlock) {
          const uint32_t offset = left_cursor++;
          const uint32_t mask = 1u << (offset & 31u);
          if ((composite[offset >> 5u] & mask) == 0u &&
              (tested[offset >> 5u] & mask) == 0u)
            offsets[wave_count++] = offset;
        }
        if (wave_count == 0u)
          finished = 1u;
      }
    }
    if (threadIdx.x < kGroupsPerBlock)
      results[threadIdx.x] = 0u;
    __syncthreads();
    if (finished != 0u)
      break;

    bool probable = false;
    CandidateDescriptor descriptor{};
    if (group < wave_count) {
      descriptor.hazard = hazard_origin + row;
      descriptor.offset = offsets[group];
      descriptor.reserved = row;
      probable = evaluate_base_two_windowed<
          BitCount,
          ThreadsPerInstance,
          WindowBits,
          FastBaseTwo,
          EnableReports>(
              report,
              candidate_base,
              candidate_step,
              descriptor,
              row * kGroupsPerBlock + group);
    }
    if (group < wave_count && group_lane == 0u)
      results[group] = probable ? 1u : 0u;
    __syncthreads();

    if (threadIdx.x == 0u) {
      atomicAdd(actual_test_count, wave_count);
      for (uint32_t index = 0u; index < wave_count; ++index) {
        const uint32_t offset = offsets[index];
        const uint32_t mask = 1u << (offset & 31u);
        atomicOr(tested + (offset >> 5u), mask);
        if (results[index] != 0u) {
          atomicOr(positives + (offset >> 5u), mask);
          atomicAdd(positive_count, 1u);
        }
      }
      if (fallback == 0u) {
        if (left_anchor == UINT32_MAX) {
          for (uint32_t index = 0u; index < left_count; ++index) {
            if (results[index] != 0u) {
              left_anchor = offsets[index];
              break;
            }
          }
        }
        if (right_anchor == UINT32_MAX) {
          for (uint32_t index = left_count; index < wave_count; ++index) {
            if (results[index] != 0u) {
              right_anchor = offsets[index];
              break;
            }
          }
        }
        if (left_anchor != UINT32_MAX && right_anchor != UINT32_MAX) {
          if (left_anchor < right_anchor &&
              right_anchor - left_anchor < conservative_minimum_gap) {
            finished = 1u;
          } else {
            fallback = 1u;
            left_cursor = 0u;
          }
        } else if (left_cursor >= right_cursor) {
          fallback = 1u;
          left_cursor = 0u;
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0u) {
    left_anchors[row] = left_anchor;
    right_anchors[row] = right_anchor;
    row_dispositions[row] = fallback == 0u ? 1u : 2u;
  }
}

/* Sparse-rank production mapping of the same operator.  Physical offset
 * order comes from rank_by_offset because PACER is allowed to permute the
 * sparse rank vector.  Bitmap bits remain indexed by rank. */
template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports,
          bool TwoAnchorMode = false>
__global__ void fermat_sparse_crt_rows_persistent_edge_windowed(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const uint32_t *sparse_offsets,
    const uint32_t *rank_by_offset,
    uint32_t rank_count,
    const uint32_t *composite_bitmaps,
    uint32_t sparse_bitmap_words,
    const uint8_t *selected_rows,
    uint64_t hazard_origin,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t conservative_minimum_gap,
    bool force_exhaustive,
    uint32_t *tested_bitmaps,
    uint32_t *positive_bitmaps,
    uint32_t *left_anchors,
    uint32_t *right_anchors,
    uint32_t *row_dispositions,
    uint32_t *actual_test_count,
    uint32_t *positive_count) {
  constexpr uint32_t kGroupsPerBlock =
      kBlockThreads / ThreadsPerInstance;
  constexpr uint32_t kPerSide = kGroupsPerBlock / 2u;
  static_assert(kGroupsPerBlock >= 2u &&
                    (kGroupsPerBlock & 1u) == 0u,
                "sparse persistent edge requires paired groups");
  const uint32_t row = blockIdx.x;
  if (row >= row_count || blockDim.x != kBlockThreads)
    return;
  if (selected_rows != nullptr && selected_rows[row] == 0u)
    return;
  const uint32_t group = threadIdx.x / ThreadsPerInstance;
  const uint32_t group_lane = threadIdx.x % ThreadsPerInstance;
  const uint32_t *const composite =
      composite_bitmaps + static_cast<size_t>(row) * sparse_bitmap_words;
  uint32_t *const tested =
      tested_bitmaps + static_cast<size_t>(row) * sparse_bitmap_words;
  uint32_t *const positives =
      positive_bitmaps + static_cast<size_t>(row) * sparse_bitmap_words;
  __shared__ uint32_t offsets[kGroupsPerBlock];
  __shared__ uint32_t ranks[kGroupsPerBlock];
  __shared__ uint8_t results[kGroupsPerBlock];
  __shared__ uint32_t left_cursor;
  __shared__ uint32_t right_cursor;
  __shared__ uint32_t left_anchor;
  __shared__ uint32_t right_anchor;
  __shared__ uint32_t left_count;
  __shared__ uint32_t wave_count;
  __shared__ uint32_t fallback;
  __shared__ uint32_t finished;
  if (threadIdx.x == 0u) {
    if constexpr (TwoAnchorMode) {
      const uint32_t report_span = (window_size - 1u) / 2u;
      left_cursor = report_span / 2u;
      right_cursor = report_span;
    } else {
      left_cursor = 0u;
      right_cursor = window_size;
    }
    left_anchor = UINT32_MAX;
    right_anchor = UINT32_MAX;
    fallback = force_exhaustive ? 1u : 0u;
    finished = 0u;
  }
  __syncthreads();
  while (finished == 0u) {
    if (threadIdx.x == 0u) {
      wave_count = 0u;
      left_count = 0u;
      if (fallback == 0u) {
        if (left_anchor == UINT32_MAX) {
          const uint32_t left_limit = TwoAnchorMode
              ? min(conservative_minimum_gap,
                    (window_size - 1u) / 2u)
              : right_cursor;
          while (left_cursor < left_limit && left_count < kPerSide) {
            const uint32_t offset = left_cursor++;
            const uint32_t rank = rank_by_offset[offset];
            if (rank < rank_count) {
              const uint32_t mask = 1u << (rank & 31u);
              if ((composite[rank >> 5u] & mask) == 0u &&
                  (tested[rank >> 5u] & mask) == 0u) {
                offsets[wave_count] = offset;
                ranks[wave_count++] = rank;
                ++left_count;
              }
            }
          }
        }
        if (right_anchor == UINT32_MAX) {
          uint32_t right_count = 0u;
          while ((TwoAnchorMode
                      ? right_cursor < window_size
                      : right_cursor > left_cursor) &&
                 right_count < kPerSide) {
            const uint32_t offset = TwoAnchorMode
                ? right_cursor++
                : --right_cursor;
            const uint32_t rank = rank_by_offset[offset];
            if (rank < rank_count) {
              const uint32_t mask = 1u << (rank & 31u);
              if ((composite[rank >> 5u] & mask) == 0u &&
                  (tested[rank >> 5u] & mask) == 0u) {
                offsets[wave_count] = offset;
                ranks[wave_count++] = rank;
                ++right_count;
              }
            }
          }
        }
        if (wave_count == 0u) {
          fallback = 1u;
          left_cursor = 0u;
        }
      }
      if (fallback != 0u && wave_count == 0u) {
        while (left_cursor < window_size &&
               wave_count < kGroupsPerBlock) {
          const uint32_t offset = left_cursor++;
          const uint32_t rank = rank_by_offset[offset];
          if (rank < rank_count) {
            const uint32_t mask = 1u << (rank & 31u);
            if ((composite[rank >> 5u] & mask) == 0u &&
                (tested[rank >> 5u] & mask) == 0u) {
              offsets[wave_count] = offset;
              ranks[wave_count++] = rank;
            }
          }
        }
        if (wave_count == 0u)
          finished = 1u;
      }
    }
    if (threadIdx.x < kGroupsPerBlock)
      results[threadIdx.x] = 0u;
    __syncthreads();
    if (finished != 0u)
      break;
    bool probable = false;
    CandidateDescriptor descriptor{};
    if (group < wave_count) {
      descriptor.hazard = hazard_origin + row;
      descriptor.offset = offsets[group];
      descriptor.reserved = row;
      if constexpr (TwoAnchorMode) {
        probable = evaluate_base_two_binary<
            BitCount,
            ThreadsPerInstance,
            FastBaseTwo,
            EnableReports,
            false>(
                report,
                candidate_base,
                candidate_step,
                descriptor,
                row * kGroupsPerBlock + group);
      } else {
        probable = evaluate_base_two_windowed<
            BitCount,
            ThreadsPerInstance,
            WindowBits,
            FastBaseTwo,
            EnableReports>(
                report,
                candidate_base,
                candidate_step,
                descriptor,
                row * kGroupsPerBlock + group);
      }
    }
    if (group < wave_count && group_lane == 0u)
      results[group] = probable ? 1u : 0u;
    __syncthreads();
    if (threadIdx.x == 0u) {
      atomicAdd(actual_test_count, wave_count);
      for (uint32_t index = 0u; index < wave_count; ++index) {
        const uint32_t rank = ranks[index];
        const uint32_t mask = 1u << (rank & 31u);
        atomicOr(tested + (rank >> 5u), mask);
        if (results[index] != 0u) {
          atomicOr(positives + (rank >> 5u), mask);
          atomicAdd(positive_count, 1u);
        }
      }
      if (fallback == 0u) {
        if (left_anchor == UINT32_MAX) {
          for (uint32_t index = 0u; index < left_count; ++index) {
            if (results[index] != 0u) {
              left_anchor = offsets[index];
              break;
            }
          }
        }
        if (right_anchor == UINT32_MAX) {
          for (uint32_t index = left_count; index < wave_count; ++index) {
            if (results[index] != 0u) {
              right_anchor = offsets[index];
              break;
            }
          }
        }
        if (left_anchor != UINT32_MAX && right_anchor != UINT32_MAX) {
          const bool certified =
              left_anchor < right_anchor &&
              right_anchor - left_anchor < conservative_minimum_gap &&
              (!TwoAnchorMode ||
               (left_anchor < conservative_minimum_gap &&
                right_anchor >= (window_size - 1u) / 2u));
          if (certified) {
            finished = 1u;
          } else {
            fallback = 1u;
            left_cursor = 0u;
          }
        } else if (left_cursor >= right_cursor) {
          fallback = 1u;
          left_cursor = 0u;
        }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0u) {
    left_anchors[row] = left_anchor;
    right_anchors[row] = right_anchor;
    row_dispositions[row] = fallback == 0u ? 1u : 2u;
  }
}

__global__ void scatter_sparse_positive_rows_to_full(
    const uint32_t *sparse_offsets,
    uint32_t rank_count,
    const uint32_t *sparse_positive_bitmaps,
    uint32_t sparse_bitmap_words,
    uint32_t row_count,
    uint32_t full_bitmap_words,
    uint32_t *full_prime_bitmaps) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = row_count * rank_count;
  if (index >= total)
    return;
  const uint32_t row = index / rank_count;
  const uint32_t rank = index - row * rank_count;
  if ((sparse_positive_bitmaps[
           static_cast<size_t>(row) * sparse_bitmap_words + (rank >> 5u)] &
       (1u << (rank & 31u))) == 0u)
    return;
  const uint32_t offset = sparse_offsets[rank];
  atomicOr(
      full_prime_bitmaps + static_cast<size_t>(row) * full_bitmap_words +
          (offset >> 5u),
      1u << (offset & 31u));
}

__global__ void clear_selected_sparse_frontier_rows(
    const uint8_t *selected_rows,
    uint32_t row_count,
    uint32_t sparse_bitmap_words,
    uint32_t *tested_bitmaps,
    uint32_t *positive_bitmaps,
    uint32_t *left_anchors,
    uint32_t *right_anchors,
    uint32_t *row_dispositions) {
  const uint32_t row = blockIdx.x;
  if (row >= row_count || selected_rows[row] == 0u)
    return;
  for (uint32_t word = threadIdx.x; word < sparse_bitmap_words;
       word += blockDim.x) {
    tested_bitmaps[static_cast<size_t>(row) * sparse_bitmap_words + word] =
        0u;
    positive_bitmaps[static_cast<size_t>(row) * sparse_bitmap_words + word] =
        0u;
  }
  if (threadIdx.x == 0u) {
    left_anchors[row] = UINT32_MAX;
    right_anchors[row] = UINT32_MAX;
    row_dispositions[row] = 2u;
  }
}

template <uint32_t BitCount,
          uint32_t ThreadsPerInstance,
          uint32_t WindowBits,
          bool FastBaseTwo,
          bool EnableReports>
__global__ void fermat_candidates_sliding_window(
    cgbn_error_report_t *report,
    cgbn_mem_t<BitCount> *candidate_base,
    cgbn_mem_t<BitCount> *candidate_step,
    const CandidateDescriptor *descriptors,
    uint8_t *results,
    uint32_t count,
    uint32_t *positive_count) {
  using context =
      cgbn_context_t<ThreadsPerInstance, CgbnParameters>;
  using env = cgbn_env_t<context, BitCount>;
  using bn = typename env::cgbn_t;
  using bn_local = typename env::cgbn_local_t;

  const uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instance =
      global_thread / ThreadsPerInstance;
  if (instance >= count)
    return;

  const CandidateDescriptor descriptor = descriptors[instance];
  if (descriptor.reserved == kInvalidCandidateLocalRow) {
    if ((global_thread % ThreadsPerInstance) == 0u)
      results[instance] = 0u;
    return;
  }

  constexpr cgbn_monitor_t monitor =
      EnableReports ? cgbn_report_monitor : cgbn_no_checks;
  context cgbn_context(monitor, report, instance);
  env cgbn_env(cgbn_context);
  bn modulus;
  bn exponent;
  bn step_value;
  bn delta;
  bn result;
  bn multiplier;
  bn_local odd_powers[1u << (WindowBits - 1u)];

  cgbn_load(cgbn_env, modulus, candidate_base);
  cgbn_load(cgbn_env, step_value, candidate_step);
  cgbn_mul_ui32(
      cgbn_env, delta, step_value, descriptor.reserved);
  cgbn_add_ui32(
      cgbn_env, delta, delta, descriptor.offset);
  cgbn_add(cgbn_env, modulus, modulus, delta);
  cgbn_sub_ui32(cgbn_env, exponent, modulus, 1u);
  cgbn_shift_right(cgbn_env, exponent, exponent, 1u);

  // Left-to-right sliding-window exponentiation.  Only odd powers of two are
  // stored: 2^1, 2^3, ..., 2^(2^WindowBits-1).  This halves the table and
  // performs fewer Montgomery multiplications than the full fixed window.
  uint32_t inverse = 0u;
  if constexpr (FastBaseTwo) {
    inverse = prepare_full_width_base_two_montgomery(
        cgbn_env, multiplier, modulus);
    cgbn_negate(cgbn_env, result, modulus);
  } else {
    cgbn_set_ui32(cgbn_env, result, 1u);
    inverse = cgbn_bn2mont(
        cgbn_env, result, result, modulus);
    cgbn_set_ui32(cgbn_env, multiplier, 2u);
    inverse = cgbn_bn2mont(
        cgbn_env, multiplier, multiplier, modulus);
  }
  cgbn_store(cgbn_env, odd_powers, multiplier);
#pragma nounroll
  for (uint32_t index = 1u;
       index < (1u << (WindowBits - 1u));
       ++index) {
    // Consecutive odd powers differ by a factor of four.  Two exact modular
    // doublings avoid both the table-setup square and every mont_mul here.
    double_modulo(cgbn_env, multiplier, modulus);
    double_modulo(cgbn_env, multiplier, modulus);
    cgbn_store(cgbn_env, odd_powers + index, multiplier);
  }

  int32_t position =
      static_cast<int32_t>(
          BitCount - cgbn_clz(cgbn_env, exponent) - 1u);
  while (position >= 0) {
    const uint32_t current_bit =
        cgbn_extract_bits_ui32(
            cgbn_env,
            exponent,
            static_cast<uint32_t>(position),
            1u);
    if (current_bit == 0u) {
      cgbn_mont_sqr(
          cgbn_env, result, result, modulus, inverse);
      --position;
      continue;
    }

    const int32_t requested_lower =
        position - static_cast<int32_t>(WindowBits) + 1;
    int32_t lower = requested_lower > 0 ? requested_lower : 0;
    while (lower < position &&
           cgbn_extract_bits_ui32(
               cgbn_env,
               exponent,
               static_cast<uint32_t>(lower),
               1u) == 0u) {
      ++lower;
    }
    const uint32_t width =
        static_cast<uint32_t>(position - lower + 1);
#pragma nounroll
    for (uint32_t square = 0u;
         square < width;
         ++square) {
      cgbn_mont_sqr(
          cgbn_env, result, result, modulus, inverse);
    }
    const uint32_t window_value =
        cgbn_extract_bits_ui32(
            cgbn_env,
            exponent,
            static_cast<uint32_t>(lower),
            width);
    cgbn_load(
        cgbn_env,
        multiplier,
        odd_powers + ((window_value - 1u) >> 1u));
    cgbn_mont_mul(cgbn_env,
                  result,
                  result,
                  multiplier,
                  modulus,
                  inverse);
    position = lower - 1;
  }
  cgbn_mont2bn(
      cgbn_env, result, result, modulus, inverse);

  const bool probable =
      passes_base_two_euler_jacobi(
          cgbn_env, result, modulus);
  if ((global_thread % ThreadsPerInstance) == 0u) {
    results[instance] = probable ? 1u : 0u;
    if (probable)
      atomicAdd(positive_count, 1u);
  }
}

uint32_t parse_u32(const char *text, const char *name) {
  char *end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || !end || *end != '\0' ||
      value > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return static_cast<uint32_t>(value);
}

double parse_double(const char *text, const char *name) {
  char *end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || !end || *end != '\0' || !std::isfinite(value))
    throw std::invalid_argument(std::string("invalid ") + name);
  return value;
}

Options parse_options(int argc, char **argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string flag = argv[index];
    if (index + 1 >= argc)
      throw std::invalid_argument("missing value after " + flag);
    const char *value = argv[++index];
    if (flag == "--mode")
      options.mode = value;
    else if (flag == "--fermat-core")
      options.fermat_core = value;
    else if (flag == "--sieve-core")
      options.sieve_core = value;
    else if (flag == "--residue-core")
      options.residue_core = value;
    else if (flag == "--crt-pattern")
      options.crt_pattern = value;
    else if (flag == "--crt-file")
      options.crt_file = value;
    else if (flag == "--prime-cache")
      options.prime_cache = value;
    else if (flag == "--hash-hex")
      options.hash_hex = value;
    else if (flag == "--fermat-window-bits")
      options.fermat_window_bits =
          parse_u32(value, "fermat-window-bits");
    else if (flag == "--cgbn-tpi")
      options.cgbn_tpi = parse_u32(value, "cgbn-tpi");
    else if (flag == "--device")
      options.device = static_cast<int>(parse_u32(value, "device"));
    else if (flag == "--shift")
      options.shift = parse_u32(value, "shift");
    else if (flag == "--sieve-primes") {
      options.sieve_primes = parse_u32(value, "sieve-primes");
      options.sieve_primes_explicit = true;
    }
    else if (flag == "--hazards" ||
             flag == "--windows-per-batch") {
      options.hazards = parse_u32(value, "hazards");
      options.hazards_explicit = true;
    }
    else if (flag == "--window-size")
      options.window_size = parse_u32(value, "window-size");
    else if (flag == "--crt-tail-round")
      options.crt_tail_round =
          parse_u32(value, "crt-tail-round");
    else if (flag == "--target-merit")
      options.target_merit =
          parse_double(value, "target-merit");
    else if (flag == "--select-percent")
      options.select_percent =
          parse_double(value, "select-percent");
    else if (flag == "--selection-policy")
      options.selection_policy = value;
    else if (flag == "--warmup")
      options.warmup_seconds = parse_double(value, "warmup");
    else if (flag == "--seconds")
      options.measure_seconds = parse_double(value, "seconds");
    else if (flag == "--repeats")
      options.repeats = parse_u32(value, "repeats");
    else if (flag == "--verify")
      options.verify = parse_u32(value, "verify");
    else if (flag == "--json")
      options.json_path = value;
    else
      throw std::invalid_argument("unknown option: " + flag);
  }
  if (options.mode != "gpu" && options.mode != "gpu-crt")
    throw std::invalid_argument("--mode must be gpu or gpu-crt");
  if (!options.hash_hex.empty()) {
    if (options.hash_hex.size() != 64u ||
        !std::all_of(
            options.hash_hex.begin(),
            options.hash_hex.end(),
            [](unsigned char character) {
              return std::isxdigit(character) != 0;
            })) {
      throw std::invalid_argument(
          "--hash-hex must be exactly 64 hexadecimal digits");
    }
  }
  if (options.fermat_core != "auto" &&
      options.fermat_core != "cgbn" &&
      options.fermat_core != "cgbn-sos" &&
      options.fermat_core != "cgbn-window" &&
      options.fermat_core != "cgbn-sliding") {
    throw std::invalid_argument(
        "--fermat-core must be auto, cgbn, cgbn-sos, "
        "cgbn-window, or cgbn-sliding; cuda320 is disabled "
        "because its full-width Montgomery arithmetic is not carry-safe");
  }
  if (options.sieve_core != "auto" &&
      options.sieve_core != "window" &&
      options.sieve_core != "combined") {
    throw std::invalid_argument(
        "--sieve-core must be auto, window, or combined");
  }
  if (options.residue_core != "division" &&
      options.residue_core != "reciprocal") {
    throw std::invalid_argument(
        "--residue-core must be division or reciprocal");
  }
  if (options.selection_policy != "ranked" &&
      options.selection_policy != "uniform") {
    throw std::invalid_argument(
        "--selection-policy must be ranked or uniform");
  }
  if (options.crt_pattern != "fixed" &&
      options.crt_pattern != "greedy") {
    throw std::invalid_argument(
        "--crt-pattern must be fixed or greedy");
  }
  if (options.mode == "gpu" && !options.crt_file.empty()) {
    throw std::invalid_argument(
        "--crt-file requires --mode gpu-crt");
  }
  if (!options.crt_file.empty() &&
      options.crt_pattern != "fixed") {
    throw std::invalid_argument(
        "--crt-file cannot be combined with --crt-pattern greedy");
  }
  if (options.shift < 14u || options.shift > 1024u) {
    throw std::invalid_argument(
        "--shift must be between 14 and 1024");
  }
  if (options.sieve_primes < kCrtPrimeCount ||
      options.sieve_primes > kMaximumSievePrimes ||
      options.hazards == 0u ||
      options.hazards > 65535u ||
      options.window_size > kMaximumWindowSize ||
      options.crt_tail_round > 256u ||
      (options.fermat_window_bits != 0u &&
       (options.fermat_window_bits < 4u ||
        options.fermat_window_bits > 6u)) ||
      (options.cgbn_tpi != 0u &&
       options.cgbn_tpi != 4u &&
       options.cgbn_tpi != 8u) ||
      options.verify == 0u ||
      options.target_merit <= 0.0 ||
      options.target_merit > 65535.0 ||
      options.select_percent <= 0.0 ||
      options.select_percent > 100.0 ||
      options.repeats == 0u ||
      options.measure_seconds <= 0.0 ||
      options.warmup_seconds < 0.0) {
    throw std::invalid_argument("pipeline options out of range");
  }
  return options;
}

std::vector<uint32_t> generate_primes(uint32_t count) {
  if (const char* mode = std::getenv("GAPMINER_ASTRA_STARTUP_FAST")) {
    if (std::strcmp(mode, "1") == 0 || std::strcmp(mode, "2") == 0)
      return astra_prime_table(count);
  }
  if (count == 0u)
    return {};
  uint32_t limit =
      count < 6u
          ? 15u
          : static_cast<uint32_t>(
                count * (std::log(static_cast<double>(count)) +
                         std::log(std::log(static_cast<double>(count)))) +
                32.0);
  for (;;) {
    std::vector<uint8_t> composite(limit + 1u, 0u);
    for (uint32_t prime = 2u; prime * prime <= limit; ++prime) {
      if (composite[prime])
        continue;
      for (uint32_t multiple = prime * prime;
           multiple <= limit;
           multiple += prime) {
        composite[multiple] = 1u;
      }
    }
    std::vector<uint32_t> primes;
    primes.reserve(count);
    for (uint32_t value = 2u;
         value <= limit && primes.size() < count;
         ++value) {
      if (!composite[value])
        primes.push_back(value);
    }
    if (primes.size() == count)
      return primes;
    limit *= 2u;
  }
}

uint64_t prime_checksum(const std::vector<uint32_t> &primes) {
  uint64_t checksum = UINT64_C(1469598103934665603);
  for (const uint32_t prime : primes) {
    for (uint32_t byte = 0u; byte < 4u; ++byte) {
      checksum ^=
          static_cast<uint8_t>(prime >> (byte * 8u));
      checksum *= UINT64_C(1099511628211);
    }
  }
  return checksum;
}

bool has_contiguous_prime_prefix(
    const std::vector<uint32_t> &primes,
    uint32_t inclusive_limit) {
  if (primes.empty() || primes.back() < inclusive_limit)
    return false;
  const auto prefix_end = std::upper_bound(
      primes.begin(), primes.end(), inclusive_limit);
  const std::size_t prefix_count =
      static_cast<std::size_t>(prefix_end - primes.begin());
  const std::vector<uint32_t> expected =
      generate_primes(static_cast<uint32_t>(prefix_count));
  return expected.size() == prefix_count &&
         std::equal(
             expected.begin(), expected.end(), primes.begin());
}

std::vector<uint32_t> load_or_generate_primes(
    uint32_t count,
    const std::string &cache_path,
    bool &cache_hit) {
  cache_hit = false;
  constexpr char magic[8] = {'G', 'A', 'P', 'P', 'R', 'M', '1', '\0'};
  constexpr uint32_t version = 1u;
  if (!cache_path.empty()) {
    std::ifstream input(cache_path, std::ios::in | std::ios::binary);
    if (input) {
      char stored_magic[8]{};
      uint32_t stored_version = 0u;
      uint32_t stored_count = 0u;
      uint64_t stored_checksum = 0u;
      input.read(stored_magic, sizeof(stored_magic));
      input.read(
          reinterpret_cast<char *>(&stored_version),
          sizeof(stored_version));
      input.read(
          reinterpret_cast<char *>(&stored_count),
          sizeof(stored_count));
      input.read(
          reinterpret_cast<char *>(&stored_checksum),
          sizeof(stored_checksum));
      if (input &&
          std::memcmp(stored_magic, magic, sizeof(magic)) == 0 &&
          stored_version == version &&
          stored_count >= count &&
          stored_count <= kMaximumSievePrimes) {
        std::vector<uint32_t> cached(stored_count);
        input.read(
            reinterpret_cast<char *>(cached.data()),
            static_cast<std::streamsize>(
                cached.size() * sizeof(uint32_t)));
        if (input &&
            cached.size() >= 2u &&
             cached[0] == 2u &&
             cached[1] == 3u &&
             std::is_sorted(cached.begin(), cached.end()) &&
             prime_checksum(cached) == stored_checksum &&
             (cached.size() < kGmp630PrimePrefixCount ||
              has_contiguous_prime_prefix(cached, 500000u))) {
          cached.resize(count);
          cache_hit = true;
          return cached;
        }
      }
    }
  }

  std::vector<uint32_t> generated = generate_primes(count);
  if (!cache_path.empty()) {
    const std::string temporary_path = cache_path + ".tmp";
    std::ofstream output(
        temporary_path,
        std::ios::out | std::ios::binary | std::ios::trunc);
    if (output) {
      const uint32_t stored_count =
          static_cast<uint32_t>(generated.size());
      const uint64_t checksum = prime_checksum(generated);
      output.write(magic, sizeof(magic));
      output.write(
          reinterpret_cast<const char *>(&version),
          sizeof(version));
      output.write(
          reinterpret_cast<const char *>(&stored_count),
          sizeof(stored_count));
      output.write(
          reinterpret_cast<const char *>(&checksum),
          sizeof(checksum));
      output.write(
          reinterpret_cast<const char *>(generated.data()),
          static_cast<std::streamsize>(
              generated.size() * sizeof(uint32_t)));
      output.close();
      if (output) {
        std::remove(cache_path.c_str());
        if (std::rename(
                temporary_path.c_str(), cache_path.c_str()) != 0) {
          std::remove(temporary_path.c_str());
        }
      }
    }
  }
  return generated;
}

struct CrtFileData {
  uint32_t prime_count = 0u;
  uint32_t interval_size = 0u;
  uint32_t candidate_count = 0u;
  std::string offset_decimal;
};

std::string trim_ascii_space(const std::string &value) {
  const std::string whitespace = " \t\r\n";
  const size_t first = value.find_first_not_of(whitespace);
  if (first == std::string::npos)
    return std::string();
  const size_t last = value.find_last_not_of(whitespace);
  return value.substr(first, last - first + 1u);
}

std::string read_crt_field(std::ifstream &input,
                           const char *expected_key,
                           const std::string &path) {
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error(
        "missing CRT field " + std::string(expected_key) +
        " in " + path);
  }
  const size_t separator = line.find(':');
  if (separator == std::string::npos ||
      trim_ascii_space(line.substr(0u, separator)) != expected_key) {
    throw std::runtime_error(
        "invalid CRT field; expected " +
        std::string(expected_key) + " in " + path);
  }
  return trim_ascii_space(line.substr(separator + 1u));
}

uint32_t parse_crt_u32(const std::string &text,
                       const char *field,
                       const std::string &path) {
  if (text.empty() || text.front() == '-')
    throw std::runtime_error(
        "invalid CRT integer " + std::string(field) +
        " in " + path);
  size_t parsed = 0u;
  unsigned long long value = 0u;
  try {
    value = std::stoull(text, &parsed, 10);
  } catch (const std::exception &) {
    throw std::runtime_error(
        "invalid CRT integer " + std::string(field) +
        " in " + path);
  }
  if (parsed != text.size() ||
      value > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error(
        "CRT integer out of range " + std::string(field) +
        " in " + path);
  }
  return static_cast<uint32_t>(value);
}

CrtFileData load_crt_file(const std::string &path) {
  std::ifstream input(path, std::ios::in | std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open CRT file: " + path);
  std::string header;
  if (!std::getline(input, header) ||
      trim_ascii_space(header) != "|== ChineseSet ==|") {
    throw std::runtime_error("invalid CRT header: " + path);
  }

  CrtFileData data;
  data.prime_count = parse_crt_u32(
      read_crt_field(input, "n_primes", path),
      "n_primes",
      path);
  data.interval_size = parse_crt_u32(
      read_crt_field(input, "size", path),
      "size",
      path);
  data.candidate_count = parse_crt_u32(
      read_crt_field(input, "n_candidates", path),
      "n_candidates",
      path);
  data.offset_decimal =
      read_crt_field(input, "offset", path);

  if (data.prime_count == 0u || data.prime_count > 1000u ||
      data.interval_size == 0u ||
      data.interval_size > kMaximumWindowSize ||
      data.candidate_count > data.interval_size ||
      data.offset_decimal.empty() ||
      data.offset_decimal.front() == '-') {
    throw std::runtime_error("CRT values out of range: " + path);
  }
  for (const char digit : data.offset_decimal) {
    if (digit < '0' || digit > '9')
      throw std::runtime_error("invalid decimal CRT offset: " + path);
  }
  for (std::string trailing; std::getline(input, trailing);) {
    if (!trim_ascii_space(trailing).empty())
      throw std::runtime_error("unexpected trailing CRT data: " + path);
  }
  return data;
}

uint32_t inverse_mod_u32(uint32_t value, uint32_t modulus) {
  int64_t old_r = value;
  int64_t r = modulus;
  int64_t old_s = 1;
  int64_t s = 0;
  while (r != 0) {
    const int64_t quotient = old_r / r;
    const int64_t next_r = old_r - quotient * r;
    old_r = r;
    r = next_r;
    const int64_t next_s = old_s - quotient * s;
    old_s = s;
    s = next_s;
  }
  if (old_r != 1)
    throw std::runtime_error("CRT modulus is not invertible");
  old_s %= static_cast<int64_t>(modulus);
  if (old_s < 0)
    old_s += modulus;
  return static_cast<uint32_t>(old_s);
}

struct GreedyCrtPattern {
  std::vector<uint32_t> composite_classes;
  uint32_t left_anchor = 0u;
  uint32_t right_anchor = 0u;
  uint32_t covered_internal_positions = 0u;
  uint32_t internal_positions = 0u;
};

GreedyCrtPattern build_greedy_crt_pattern(
    const std::vector<uint32_t> &primes,
    uint32_t prime_count,
    uint32_t window_size,
    uint32_t minimum_gap) {
  GreedyCrtPattern pattern;
  const uint32_t target_gap =
      minimum_gap + (minimum_gap & 1u);
  if (target_gap + 2u >= window_size)
    throw std::invalid_argument(
        "greedy CRT target does not fit inside the window");
  pattern.left_anchor = (window_size - target_gap) / 2u;
  if ((pattern.left_anchor & 1u) == 0u)
    ++pattern.left_anchor;
  pattern.right_anchor = pattern.left_anchor + target_gap;
  pattern.internal_positions = target_gap - 1u;
  std::vector<uint8_t> uncovered(window_size, 0u);
  for (uint32_t offset = pattern.left_anchor + 1u;
       offset < pattern.right_anchor;
       ++offset) {
    uncovered[offset] = 1u;
  }

  pattern.composite_classes.reserve(prime_count);
  for (uint32_t index = 0u; index < prime_count; ++index) {
    const uint32_t prime = primes[index];
    const uint32_t left_class =
        pattern.left_anchor % prime;
    const uint32_t right_class =
        pattern.right_anchor % prime;
    uint32_t best_class = 0u;
    uint32_t best_count = 0u;
    bool found = false;
    for (uint32_t residue = 0u;
         residue < prime;
         ++residue) {
      if (residue == left_class ||
          residue == right_class) {
        continue;
      }
      uint32_t count = 0u;
      uint32_t offset =
          pattern.left_anchor + 1u;
      const uint32_t adjustment =
          (residue + prime - offset % prime) % prime;
      offset += adjustment;
      for (; offset < pattern.right_anchor;
           offset += prime) {
        count += uncovered[offset] != 0u ? 1u : 0u;
      }
      if (!found || count > best_count) {
        best_class = residue;
        best_count = count;
        found = true;
      }
    }
    if (!found)
      throw std::runtime_error(
          "greedy CRT could not preserve both anchors");
    pattern.composite_classes.push_back(best_class);
    uint32_t offset =
        pattern.left_anchor + 1u;
    offset +=
        (best_class + prime - offset % prime) % prime;
    for (; offset < pattern.right_anchor;
         offset += prime) {
      if (uncovered[offset] != 0u) {
        uncovered[offset] = 0u;
        ++pattern.covered_internal_positions;
      }
    }
  }
  return pattern;
}

void import_hash(mpz_t hash, const std::string &hash_hex) {
  if (!hash_hex.empty()) {
    if (mpz_set_str(hash, hash_hex.c_str(), 16) != 0)
      throw std::runtime_error("failed to import --hash-hex");
    return;
  }
  mpz_import(
      hash,
      8u,
      -1,
      sizeof(uint32_t),
      0,
      0,
      kHashWords);
}

std::vector<uint32_t> export_words(const mpz_t value,
                                   uint32_t word_count) {
  std::vector<uint32_t> words(word_count, 0u);
  size_t exported = 0u;
  mpz_export(words.data(),
             &exported,
             -1,
             sizeof(uint32_t),
             0,
             0,
             value);
  if (exported > word_count)
    throw std::runtime_error("bigint exceeds CGBN bucket");
  return words;
}

uint64_t export_u64(const mpz_t value, const char *name) {
  if (mpz_sgn(value) < 0 || mpz_sizeinbase(value, 2) > 64u)
    throw std::runtime_error(std::string(name) + " does not fit uint64");
  uint64_t result = 0u;
  size_t exported = 0u;
  mpz_export(&result,
             &exported,
             -1,
             sizeof(result),
             0,
             0,
             value);
  return result;
}

/*
 * Bit-for-bit counterpart of PoWUtils::mpz_log2(..., 64), kept local to the
 * optional CUDA DLL so it does not acquire the wallet's OpenSSL/MPFR link
 * surface.  Gapcoin target_size() uses this fixed-point logarithm.
 */
void gapcoin_log2_fixed(mpz_t output,
                        mpz_srcptr source,
                        uint32_t accuracy) {
  if (mpz_sgn(source) <= 0)
    throw std::invalid_argument(
        "Gapcoin fixed logarithm requires a positive integer");
  ScopedMpz temporary;
  ScopedMpz value;
  mpz_set(value.value, source);
  mpz_set_ui(
      output,
      static_cast<unsigned long>(
          mpz_sizeinbase(value.value, 2) - 1u));
  uint32_t bits = 0u;
  const uint64_t shift64 =
      static_cast<uint64_t>(accuracy) +
      export_u64(output, "integer logarithm");
  if (shift64 > std::numeric_limits<mp_bitcnt_t>::max())
    throw std::overflow_error(
        "Gapcoin fixed logarithm shift overflow");
  const mp_bitcnt_t shift =
      static_cast<mp_bitcnt_t>(shift64);
  mpz_mul_2exp(output, output, accuracy);
  mpz_mul_2exp(value.value, value.value, accuracy);
  for (;;) {
    mpz_fdiv_q_2exp(temporary.value, value.value, shift);
    while (mpz_cmp_ui(temporary.value, 2u) < 0 &&
           bits <= accuracy) {
      mpz_mul(value.value, value.value, value.value);
      mpz_fdiv_q_2exp(value.value, value.value, shift);
      mpz_fdiv_q_2exp(
          temporary.value, value.value, shift);
      ++bits;
    }
    if (bits > accuracy)
      break;
    mpz_set_ui(temporary.value, 1u);
    mpz_mul_2exp(
        temporary.value, temporary.value, accuracy - bits);
    mpz_add(output, output, temporary.value);
    mpz_fdiv_q_2exp(value.value, value.value, 1u);
  }
}

uint64_t exact_gapcoin_target_size(mpz_srcptr start,
                                   uint64_t target) {
  ScopedMpz logarithm;
  ScopedMpz encoded_target;
  ScopedMpz target_size;
  ScopedMpz log2e112;
  gapcoin_log2_fixed(logarithm.value, start, 64u);
  mpz_import(encoded_target.value,
             1u,
             -1,
             sizeof(target),
             0,
             0,
             &target);
  if (mpz_set_str(
          log2e112.value,
          "171547652b82fe1777d0ffda0d23a",
          16) != 0) {
    throw std::runtime_error(
        "failed to initialize Gapcoin log2(e) constant");
  }
  mpz_mul(
      target_size.value,
      logarithm.value,
      encoded_target.value);
  mpz_fdiv_q(
      target_size.value,
      target_size.value,
      log2e112.value);
  return export_u64(
      target_size.value, "Gapcoin target size");
}

uint32_t conservative_gap_start_threshold(
    mpz_srcptr minimum_start,
    uint64_t exact_target) {
  const uint64_t target_size =
      exact_gapcoin_target_size(minimum_start, exact_target);
  /*
   * Gapcoin adds rand % floor(2/log(start)) to the fixed-point merit.
   * If K=floor(target*log(start)), every gap g <= K-2 has:
   *
   *   floor(g/log(start)) + floor(2/log(start)) - 1 < target.
   *
   * Retaining from K-2 (rather than the tighter K-1) is therefore a
   * deliberately fail-open lower bound.  target_size is monotone in start,
   * so evaluating the minimum progression value is safe for every later
   * hazard in the shift interval.
   */
  const uint64_t conservative =
      target_size > 2u ? target_size - 2u : 0u;
  if (conservative >
      std::numeric_limits<uint32_t>::max()) {
    throw std::overflow_error(
        "conservative Gapcoin gap threshold exceeds uint32");
  }
  return static_cast<uint32_t>(conservative);
}

std::string format_uuid(const cudaUUID_t &uuid) {
  std::ostringstream output;
  output << "GPU-" << std::hex << std::setfill('0');
  for (uint32_t index = 0u; index < 16u; ++index) {
    output << std::setw(2)
           << static_cast<unsigned>(
                  static_cast<unsigned char>(uuid.bytes[index]));
    if (index == 3u || index == 5u || index == 7u || index == 9u)
      output << '-';
  }
  return output.str();
}

struct Pipeline {
  Options options;
  std::vector<uint32_t> primes;
  std::vector<uint32_t> template_words;
  mpz_t base;
  mpz_t upper_bound;
  mpz_t step_big;
  uint64_t step = 0u;
  uint64_t hazard_space = 0u;
  uint64_t verification_origin = 0u;
  uint32_t window_size = 0u;
  uint32_t bitmap_words = 0u;
  uint32_t active_sieve_primes = 0u;
  uint32_t active_fermat_window_bits = 0u;
  uint32_t minimum_gap_for_target = 0u;
  uint32_t compaction_minimum_gap = 0u;
  uint64_t target_merit_encoded = 0u;
  uint32_t first_marking_prime = 0u;
  uint32_t combined_first_prime = 0u;
  uint32_t crt_prime_count = 0u;
  uint32_t crt_file_interval_size = 0u;
  uint32_t crt_file_candidate_count = 0u;
  uint32_t crt_recounted_candidate_count = 0u;
  uint32_t crt_validation_tail_size = 0u;
  uint32_t crt_left_anchor = 0u;
  uint32_t crt_right_anchor = 0u;
  double crt_target_coverage = 0.0;
  double crt_modeled_valid_probability = 0.0;
  double crt_modeled_expected_fermat_tests = 0.0;
  double crt_generator_priority = 0.0;
  double model_interval_merit = 0.0;
  double model_average_candidates = 0.0;
  double model_log_one_minus_q = 0.0;
  double model_missing_merit = 0.0;
  std::string active_crt_pattern = "none";
  std::string active_fermat_core;
  std::string active_sieve_core;

  void *device_base = nullptr;
  void *device_batch_base = nullptr;
  void *device_step = nullptr;
  uint32_t *device_rebind_quotient = nullptr;
  uint32_t bigint_bits = 0u;
  uint32_t threads_per_instance = 0u;
  bool full_width_modulus = false;
  bool prime_cache_hit = false;
  bool gmp630_prime_prefix_verified = false;
  double prime_initialization_seconds = 0.0;
  double static_residue_gpu_seconds = 0.0;
  bool sieve_core_autotuned = false;
  double sieve_window_mean_seconds = 0.0;
  double sieve_combined_mean_seconds = 0.0;
  bool sieve_depth_autotuned = false;
  std::vector<uint32_t> sieve_depth_trials;
  std::vector<double> sieve_depth_mean_gpu_seconds;
  std::vector<double> sieve_depth_mean_wall_seconds;
  std::vector<double> sieve_depth_mean_probable_primes_per_wall_second;
  bool cgbn_tpi_autotuned = false;
  double cgbn_tpi4_mean_fermat_seconds = 0.0;
  double cgbn_tpi8_mean_fermat_seconds = 0.0;
  bool fermat_variant_autotuned = false;
  std::vector<std::string> fermat_variant_names;
  std::vector<double> fermat_variant_mean_seconds;
  uint32_t *device_primes = nullptr;
  uint32_t *device_occ_zero_primes = nullptr;
  uint32_t *device_occ_zero_base_residues = nullptr;
  uint32_t *device_occ_zero_step_residues = nullptr;
  uint32_t *device_occ_zero_batch_base_residues = nullptr;
  uint32_t *device_occ_zero_drop_primes = nullptr;
  uint32_t *device_occ_zero_drop_base_residues = nullptr;
  uint32_t *device_occ_zero_drop_step_residues = nullptr;
  uint32_t *device_occ_zero_drop_batch_base_residues = nullptr;
  uint32_t *device_occ_zero_repair_bitmaps = nullptr;
  uint32_t *device_template = nullptr;
  uint32_t *device_base_residues = nullptr;
  uint32_t *device_step_residues = nullptr;
  AstraReturnBasis* device_astra_return_basis = nullptr;
  uint2* device_astra_return_hits = nullptr;
  uint32_t astra_basis_first=0u, astra_basis_end=0u, astra_basis_width=0u;
  const uint32_t* astra_basis_primes=nullptr;
  const uint32_t* astra_basis_steps=nullptr;
  bool astra_hits_valid=false;
  uint64_t astra_hits_epoch=0u, astra_hits_next_origin=0u;
  uint32_t *device_batch_base_residues = nullptr;
  uint32_t *device_bitmaps = nullptr;
  uint32_t *device_prime_bitmaps = nullptr;
  uint32_t *device_persistent_edge_tested_bitmaps = nullptr;
  uint32_t *device_persistent_edge_left_anchors = nullptr;
  uint32_t *device_persistent_edge_right_anchors = nullptr;
  uint32_t *device_persistent_edge_row_dispositions = nullptr;
  uint32_t *device_sparse_crt_offsets = nullptr;
  uint32_t *device_sparse_crt_rank_by_offset = nullptr;
  uint32_t *device_sparse_crt_composite_bitmaps = nullptr;
  uint32_t *device_sparse_crt_positive_bitmaps = nullptr;
  SparseCrtQueueState *device_sparse_crt_queue = nullptr;
  uint64_t *device_sparse_crt_row_generations = nullptr;
  uint32_t *device_sparse_crt_row_remaining = nullptr;
  uint32_t *device_sparse_crt_row_dispositions = nullptr;
  uint32_t *device_sparse_crt_pacer_tail_rows = nullptr;
  uint32_t *device_sparse_crt_pacer_tail_count = nullptr;
  uint32_t *device_sparse_crt_actual_test_count = nullptr;
  uint32_t *device_sparse_crt_stale_generation_count = nullptr;
  uint32_t *device_sparse_crt_integrity_error_count = nullptr;
  PacerFinalizeSummary *device_pacer_finalize_summary = nullptr;
  gapminer_cuda_detail::SparseTailCalendarRecord
      *device_sparse_tail_calendar_records = nullptr;
  uint32_t *device_pacer_negative_plane = nullptr;
  uint32_t *device_pacer_tail_tape_counts = nullptr;
  uint32_t *device_pacer_tail_tape_offsets = nullptr;
  uint32_t *device_pacer_tail_tape_keys_in = nullptr;
  uint32_t *device_pacer_tail_tape_keys_out = nullptr;
  uint32_t *device_pacer_tail_tape_bits_in = nullptr;
  uint32_t *device_pacer_tail_tape_bits_out = nullptr;
  uint32_t *device_pacer_tail_tape_reduced_keys = nullptr;
  uint32_t *device_pacer_tail_tape_reduced_bits = nullptr;
  uint32_t *device_pacer_tail_tape_reduced_count = nullptr;
  void *device_pacer_tail_tape_temporary = nullptr;
  uint32_t *device_gap_start_bitmaps = nullptr;
  GapSelectedRun *device_gap_selected_runs = nullptr;
  uint32_t *device_first_prime_offsets = nullptr;
  uint32_t *device_last_prime_offsets = nullptr;
  CandidateDescriptor *device_descriptors = nullptr;
  CandidateDescriptor *device_wave_descriptors = nullptr;
  CandidateDescriptor *device_gap_start_descriptors = nullptr;
  GapSparseDescriptor *device_gap_anchor_descriptors = nullptr;
  GapSparseDescriptor *device_gap_provisional_descriptors = nullptr;
  uint8_t *device_results = nullptr;
  uint8_t *device_wave_results = nullptr;
  uint8_t *device_wave_active_rows = nullptr;
  uint32_t *device_wave_actual_test_count = nullptr;
  uint32_t *device_bitmap_frontier_active_count = nullptr;
  CandidateDescriptor *device_verification_descriptors = nullptr;
  uint8_t *device_verification_results = nullptr;
  uint32_t *device_candidate_counts = nullptr;
  uint32_t *device_selected_candidate_counts = nullptr;
  uint8_t *device_selected_hazard_mask = nullptr;
  uint32_t *device_candidate_offsets = nullptr;
  uint32_t *device_candidate_cursors = nullptr;
  uint32_t *device_gap_start_counts = nullptr;
  uint32_t *device_gap_start_offsets = nullptr;
  uint32_t *device_gap_selected_run_count = nullptr;
  uint32_t *device_gap_anchor_count = nullptr;
  uint32_t *device_gap_provisional_count = nullptr;
  uint32_t *device_gap_sparse_overflow = nullptr;
  uint32_t *device_hazard_scores = nullptr;
  uint32_t *device_sorted_hazard_scores = nullptr;
  uint32_t *device_hazard_ids = nullptr;
  uint32_t *device_sorted_hazard_ids = nullptr;
  void *device_scan_temporary = nullptr;
  size_t scan_temporary_bytes = 0u;
  void *device_sort_temporary = nullptr;
  size_t sort_temporary_bytes = 0u;
  uint32_t *device_positive_count = nullptr;
  double *device_modeled_hazard_sum = nullptr;
  double *device_equivalent_prime_sum = nullptr;
  uint32_t *device_qualified_gap_count = nullptr;
  uint32_t *device_maximum_gap = nullptr;
  uint32_t *device_gap_open_tail_count = nullptr;
  uint32_t *device_gap_selection_discontinuity_count = nullptr;
  unsigned long long *device_progressive_crt_required_tests =
      nullptr;
  uint32_t *device_progressive_active_count = nullptr;
  void *device_gmp630_n = nullptr;
  void *device_gmp630_mr_odd = nullptr;
  void *device_gmp630_lucas_odd = nullptr;
  void *device_gmp630_extra_base = nullptr;
  int64_t *device_gmp630_d = nullptr;
  int64_t *device_gmp630_q = nullptr;
  uint32_t *device_gmp630_mr_v2 = nullptr;
  uint32_t *device_gmp630_lucas_v2 = nullptr;
  uint32_t *device_gmp630_precheck = nullptr;
  uint32_t *device_gmp630_source = nullptr;
  uint8_t *device_gmp630_verdict = nullptr;
  uint32_t *device_gmp630_output_source = nullptr;
  cgbn_error_report_t *report = nullptr;
  cudaEvent_t event_start = nullptr;
  cudaEvent_t event_after_sieve = nullptr;
  cudaEvent_t event_after_fermat = nullptr;
  cudaEvent_t event_gmp630_prp_start = nullptr;
  cudaEvent_t event_gmp630_prp_end = nullptr;
  uint32_t capacity = 0u;
  uint32_t gmp630_prp_capacity = 0u;
  std::mutex gmp630_prp_mutex;
  uint32_t host_candidate_count = 0u;
  std::vector<uint32_t> host_row_candidate_counts;
  uint32_t *host_row_wavefront_prime_bitmaps = nullptr;
  size_t host_row_wavefront_prime_bitmap_capacity_words = 0u;
  uint32_t last_row_wavefront_certification_inputs = 0u;
  uint32_t last_row_wavefront_exact_fallbacks = 0u;
#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
  bool harness_capture_sieve_only = false;
  HarnessSieveCapture harness_sieve_capture;
  CandidateDescriptor *harness_host_descriptors = nullptr;
  uint8_t *harness_host_results = nullptr;
  uint32_t *harness_host_positive_count = nullptr;
  cgbn_error_report_t *harness_host_report = nullptr;
  uint32_t harness_host_capacity = 0u;
  bool harness_batch_base_ready = false;
  uint64_t harness_batch_base_origin = 0u;
#endif
  std::vector<uint32_t> host_persistent_edge_row_dispositions;
  std::vector<uint32_t> host_persistent_edge_left_anchors;
  std::vector<uint32_t> host_persistent_edge_right_anchors;
  std::vector<uint32_t> sparse_crt_offsets;
  std::vector<uint32_t> sparse_crt_rank_by_offset;
  std::vector<uint32_t> sparse_crt_base_residues;
  std::vector<uint32_t> occ_zero_indices;
  std::vector<uint32_t> occ_zero_primes;
  std::vector<uint32_t> occ_zero_drop_indices;
  std::vector<uint32_t> occ_zero_drop_primes;
  std::string occ_zero_artifact_path;
  uint32_t occ_zero_small_count = 0u;
  uint32_t occ_zero_drop_count = 0u;
  uint32_t sparse_crt_dividing_prime_count = 0u;
  uint32_t sparse_crt_bitmap_words = 0u;
  uint64_t last_sparse_crt_generation = 0u;
  uint64_t sparse_crt_binding_epoch = 1u;
  // X031: qualification is attached to a geometry/phase, not to every nonce.
  // Periodic fresh-input checking remains explicit and is spread over phases.
  std::vector<std::vector<uint64_t>> mithril_qualified_sieve_shapes;
  uint64_t mithril_last_periodic_group = UINT64_MAX;
  uint64_t mithril_audit_count = 0u;
  uint64_t mithril_audit_cache_evictions = 0u;
  uint32_t sparse_crt_composite_capacity_rows = 0u;
  gapminer_cuda_detail::SparseCrtMacroSieveCache
      sparse_crt_macro_sieve_cache;
  gapminer_cuda_detail::SparseCrtMacroSieveCache
      occ_zero_repair_cache;
  uint64_t sparse_crt_macro_productions = 0u;
  uint64_t sparse_crt_macro_serves = 0u;
  uint64_t sparse_crt_macro_legacy_batches = 0u;
  uint32_t last_sparse_crt_macro_action = 0u;
  uint32_t last_sparse_crt_macro_slice = 0u;
  uint64_t occ_zero_repair_productions = 0u;
  uint64_t occ_zero_repair_serves = 0u;
  uint64_t occ_zero_repair_legacy_batches = 0u;
  uint32_t last_occ_zero_repair_action = 0u;
  uint32_t last_occ_zero_repair_slice = 0u;
  uint32_t sparse_crt_queue_blocks = 0u;
  uint32_t sparse_crt_queue_threads = 32u;
  bool pacer_abi_row_decisions_ready = false;
  uint32_t host_positive_count = 0u;
  uint32_t host_certified_endpoint_left_positive_rows = 0u;
  std::vector<uint32_t> host_certified_endpoint_pair_words;
  uint32_t host_gap_start_count = 0u;
  uint32_t host_gap_selected_run_count = 0u;
  uint32_t host_gap_anchor_count = 0u;
  uint32_t host_gap_provisional_count = 0u;
  uint32_t host_gap_sparse_overflow = 0u;
  uint32_t host_gap_open_tail_count = 0u;
  uint32_t host_gap_selection_discontinuity_count = 0u;
  uint32_t host_gap_bridge_checks = 0u;
  uint32_t host_gap_gmp_anchor_tests = 0u;
  uint32_t host_gap_confirmed_blockers = 0u;
  uint32_t host_gap_rejected_anchor_pseudoprimes = 0u;
  uint32_t host_gap_fail_open_start_checks = 0u;
  uint32_t host_gap_hidden_start_repairs = 0u;
  uint32_t host_gap_provisional_start_rejections = 0u;
  uint32_t host_gap_final_start_count = 0u;
  uint32_t host_gap_sparse_shadow_mismatches = 0u;
  uint32_t host_gap_sparse_fallbacks = 0u;
  double host_gap_compaction_seconds = 0.0;
  uint32_t host_qualified_gap_count = 0u;
  uint32_t host_maximum_gap = 0u;
  uint64_t host_progressive_crt_required_tests = 0u;
  uint32_t selected_hazards = 0u;
  uint32_t allocated_hazards = 0u;
  bool crt_row_wavefront_enabled = false;
  bool crt_bitmap_row_frontier_enabled = false;
  bool crt_persistent_edge_frontier_enabled = false;
  bool crt_two_anchor_frontier_enabled = false;
  bool crt_two_anchor_global_queue_enabled = false;
  bool persistent_edge_frontier_ready = false;
  uint32_t host_persistent_edge_actual_tests = 0u;
  uint32_t host_persistent_edge_covered_rows = 0u;
  uint32_t host_persistent_edge_fallback_rows = 0u;
  uint32_t host_persistent_edge_certified_candidates = 0u;
  uint32_t host_persistent_edge_hostile_replay_tests = 0u;
  bool crt_bitmap_frontier_active_tail_break_enabled = false;
  bool crt_sparse_rank_queue_enabled = false;
  bool crt_sparse_warp_row_enabled = false;
  uint32_t crt_pacer_probe_count = 0u;
  uint32_t crt_pacer_prefilter_prime_count = 262144u;
  bool crt_pacer_gmp_euler_audit_enabled = false;
  bool crt_pacer_sparse_tail_calendar_enabled = false;
  bool crt_pacer_sorted_tail_tape_enabled = false;
  bool crt_pacer_negative_plane_cache_enabled = false;
  uint32_t sparse_tail_calendar_first_prime = 0u;
  uint32_t sparse_tail_calendar_record_count = 0u;
  uint32_t sparse_tail_calendar_base_mod8 = 0u;
  uint32_t sparse_tail_calendar_step_mod8 = 0u;
  uint32_t pacer_tail_tape_event_capacity = 0u;
  uint32_t pacer_tail_tape_event_count = 0u;
  size_t pacer_tail_tape_temporary_bytes = 0u;
  bool pacer_tail_tape_valid = false;
  uint64_t pacer_tail_tape_binding_epoch = 0u;
  uint64_t pacer_tail_tape_origin = 0u;
  uint32_t pacer_tail_tape_next_slice = 0u;
  uint64_t pacer_negative_plane_productions = 0u;
  uint64_t pacer_negative_plane_serves = 0u;
  uint64_t pacer_negative_plane_legacy_batches = 0u;
  uint32_t last_pacer_negative_plane_action = 0u;
  uint32_t last_pacer_negative_plane_slice = 0u;
  uint64_t pacer_negative_plane_generation = 1u;
  uint32_t pacer_negative_plane_consumer_rows = 0u;
  uint32_t pacer_negative_plane_producer_rows = 0u;
  gapminer_cuda_detail::PacerNegativePlaneCache
      pacer_negative_plane_cache;
  bool crt_sparse_dense_negative_plane_cache_enabled = false;
  bool crt_sparse_tpi4_enabled = false;
  bool crt_sparse_dense_tpi4_enabled = false;
  bool crt_sparse_dense_queue_enabled = false;
  bool crt_sparse_dense_active_compact_enabled = false;
  bool crt_sparse_dense_row_queue_enabled = false;
  bool crt_sparse_dense_rolling_compact_enabled = false;
  uint32_t crt_sparse_dense_wave_width = 8u;
  uint32_t crt_sparse_dense_tail_wave_width = 0u;
  bool crt_sparse_macro_sieve_cache_enabled = false;
  bool crt_sparse_two_tier_tail_enabled = false;
  bool crt_sparse_occ_zero_enabled = false;
  bool crt_sparse_occ_zero_repair_requested = false;
  bool crt_sparse_occ_zero_repair_enabled = false;
  uint32_t crt_sparse_occ_zero_repair_rows = 1024u;
  uint32_t crt_sparse_macro_producer_rows =
      gapminer_cuda_detail::SparseCrtMacroSieveCache::
          kDefaultProducerRows;
  bool crt_sparse_shared_window_enabled = false;
  bool crt_sparse_separate_reduction_enabled = false;
  bool crt_sparse_binary_exponent_enabled = false;
  bool crt_host_exact_microbatch_enabled = false;
  bool crt_full_exact_bitmap_enabled = false;
  uint32_t crt_row_wave_width = 16u;
  uint32_t crt_bitmap_frontier_epoch_waves = 4u;
  double host_modeled_hazard_sum = 0.0;
  double host_equivalent_prime_sum = 0.0;
  uint64_t static_residue_verification_mismatches = 0u;
  uint64_t batch_base_verification_mismatches = 0u;
  uint64_t batch_residue_verification_mismatches = 0u;
  uint32_t bitmap_verification_rows = 0u;
  uint64_t bitmap_verification_mismatches = 0u;
  uint32_t bitmap_candidate_count_mismatches = 0u;
  uint64_t descriptor_verification_mismatches = 0u;
  uint64_t gap_compaction_verification_mismatches = 0u;
  uint32_t fermat_verification_mismatches = 0u;
  double last_sieve_gpu_seconds = 0.0;
  double last_fermat_gpu_seconds = 0.0;
  double last_input_count_d2h_wall_seconds = 0.0;
  double last_native_output_d2h_wall_seconds = 0.0;
  double last_bitmap_frontier_control_d2h_wall_seconds = 0.0;
  uint32_t last_bitmap_frontier_planned_epochs = 0u;
  uint32_t last_bitmap_frontier_executed_epochs = 0u;
  uint32_t last_bitmap_frontier_control_copies = 0u;
  double last_gmp630_prp_gpu_seconds = 0.0;
  double last_gmp630_prp_h2d_seconds = 0.0;
  double last_gmp630_prp_d2h_seconds = 0.0;
  double last_gmp630_prp_total_seconds = 0.0;
  double last_gmp630_prp_prepare_seconds = 0.0;
  bool last_rebind_incremental_residues = false;
  uint32_t last_rebind_quotient_words = 0u;
  uint64_t gmp630_prp_batch_calls = 0u;
  bool hazard_batch_autotuned = false;
  std::vector<uint32_t> hazard_batch_trials;
  std::vector<double> hazard_batch_mean_wall_seconds;
  std::vector<double> hazard_batch_mean_probable_primes_per_second;
  uint32_t active_crt_tail_round = 16u;
  bool crt_tail_round_autotuned = false;
  std::vector<uint32_t> crt_tail_round_trials;
  std::vector<double> crt_tail_round_mean_wall_seconds;
  std::vector<double> crt_tail_round_mean_hazards_per_second;

  explicit Pipeline(const Options &input) : options(input) {
    mpz_inits(base, upper_bound, step_big, nullptr);
  }

  ~Pipeline() {
    int previous_device = -1;
    const bool restore_device =
        cudaGetDevice(&previous_device) == cudaSuccess;
    (void)cudaSetDevice(options.device);
    if (host_row_wavefront_prime_bitmaps)
      cudaFreeHost(host_row_wavefront_prime_bitmaps);
#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
    if (harness_host_report)
      cudaFreeHost(harness_host_report);
    if (harness_host_positive_count)
      cudaFreeHost(harness_host_positive_count);
    if (harness_host_results)
      cudaFreeHost(harness_host_results);
    if (harness_host_descriptors)
      cudaFreeHost(harness_host_descriptors);
#endif
    cudaFree(device_gmp630_output_source);
    cudaFree(device_gmp630_verdict);
    cudaFree(device_gmp630_source);
    cudaFree(device_gmp630_precheck);
    cudaFree(device_gmp630_lucas_v2);
    cudaFree(device_gmp630_mr_v2);
    cudaFree(device_gmp630_q);
    cudaFree(device_gmp630_d);
    cudaFree(device_gmp630_extra_base);
    cudaFree(device_gmp630_lucas_odd);
    cudaFree(device_gmp630_mr_odd);
    cudaFree(device_gmp630_n);
    if (event_gmp630_prp_end)
      cudaEventDestroy(event_gmp630_prp_end);
    if (event_gmp630_prp_start)
      cudaEventDestroy(event_gmp630_prp_start);
    if (event_after_fermat)
      cudaEventDestroy(event_after_fermat);
    if (event_after_sieve)
      cudaEventDestroy(event_after_sieve);
    if (event_start)
      cudaEventDestroy(event_start);
    if (report)
      cgbn_error_report_free(report);
    cudaFree(device_equivalent_prime_sum);
    cudaFree(device_modeled_hazard_sum);
    cudaFree(device_positive_count);
    cudaFree(device_maximum_gap);
    cudaFree(device_gap_selection_discontinuity_count);
    cudaFree(device_gap_open_tail_count);
    cudaFree(device_progressive_crt_required_tests);
    cudaFree(device_progressive_active_count);
    cudaFree(device_qualified_gap_count);
    cudaFree(device_sort_temporary);
    cudaFree(device_sorted_hazard_ids);
    cudaFree(device_hazard_ids);
    cudaFree(device_sorted_hazard_scores);
    cudaFree(device_hazard_scores);
    cudaFree(device_candidate_cursors);
    cudaFree(device_gap_sparse_overflow);
    cudaFree(device_gap_provisional_count);
    cudaFree(device_gap_anchor_count);
    cudaFree(device_gap_selected_run_count);
    cudaFree(device_gap_start_offsets);
    cudaFree(device_gap_start_counts);
    cudaFree(device_scan_temporary);
    cudaFree(device_candidate_offsets);
    cudaFree(device_selected_hazard_mask);
    cudaFree(device_selected_candidate_counts);
    cudaFree(device_candidate_counts);
    cudaFree(device_bitmap_frontier_active_count);
    cudaFree(device_wave_actual_test_count);
    cudaFree(device_wave_active_rows);
    cudaFree(device_verification_results);
    cudaFree(device_verification_descriptors);
    cudaFree(device_results);
    cudaFree(device_wave_results);
    cudaFree(device_gap_provisional_descriptors);
    cudaFree(device_gap_anchor_descriptors);
    cudaFree(device_gap_start_descriptors);
    cudaFree(device_descriptors);
    cudaFree(device_wave_descriptors);
    cudaFree(device_last_prime_offsets);
    cudaFree(device_first_prime_offsets);
    cudaFree(device_gap_selected_runs);
    cudaFree(device_pacer_tail_tape_temporary);
    cudaFree(device_pacer_tail_tape_reduced_count);
    cudaFree(device_pacer_tail_tape_reduced_bits);
    cudaFree(device_pacer_tail_tape_reduced_keys);
    cudaFree(device_pacer_tail_tape_bits_out);
    cudaFree(device_pacer_tail_tape_bits_in);
    cudaFree(device_pacer_tail_tape_keys_out);
    cudaFree(device_pacer_tail_tape_keys_in);
    cudaFree(device_pacer_tail_tape_offsets);
    cudaFree(device_pacer_tail_tape_counts);
    cudaFree(device_pacer_negative_plane);
    cudaFree(device_sparse_tail_calendar_records);
    cudaFree(device_pacer_finalize_summary);
    cudaFree(device_sparse_crt_integrity_error_count);
    cudaFree(device_sparse_crt_stale_generation_count);
    cudaFree(device_sparse_crt_actual_test_count);
    cudaFree(device_sparse_crt_pacer_tail_count);
    cudaFree(device_sparse_crt_pacer_tail_rows);
    cudaFree(device_sparse_crt_row_dispositions);
    cudaFree(device_sparse_crt_row_remaining);
    cudaFree(device_sparse_crt_row_generations);
    cudaFree(device_sparse_crt_queue);
    cudaFree(device_sparse_crt_positive_bitmaps);
    cudaFree(device_sparse_crt_composite_bitmaps);
    cudaFree(device_sparse_crt_rank_by_offset);
    cudaFree(device_sparse_crt_offsets);
    cudaFree(device_persistent_edge_row_dispositions);
    cudaFree(device_persistent_edge_right_anchors);
    cudaFree(device_persistent_edge_left_anchors);
    cudaFree(device_persistent_edge_tested_bitmaps);
    cudaFree(device_prime_bitmaps);
    cudaFree(device_gap_start_bitmaps);
    cudaFree(device_bitmaps);
    cudaFree(device_occ_zero_repair_bitmaps);
    cudaFree(device_occ_zero_drop_batch_base_residues);
    cudaFree(device_occ_zero_drop_step_residues);
    cudaFree(device_occ_zero_drop_base_residues);
    cudaFree(device_occ_zero_drop_primes);
    cudaFree(device_occ_zero_batch_base_residues);
    cudaFree(device_occ_zero_step_residues);
    cudaFree(device_occ_zero_base_residues);
    cudaFree(device_occ_zero_primes);
    cudaFree(device_batch_base_residues);
    cudaFree(device_step_residues);
    cudaFree(device_astra_return_basis);
    cudaFree(device_astra_return_hits);
    cudaFree(device_base_residues);
    cudaFree(device_template);
    cudaFree(device_primes);
    cudaFree(device_step);
    cudaFree(device_rebind_quotient);
    cudaFree(device_batch_base);
    cudaFree(device_base);
    mpz_clears(base, upper_bound, step_big, nullptr);
    if (restore_device &&
        previous_device != static_cast<int>(options.device)) {
      (void)cudaSetDevice(previous_device);
    }
  }

  void initialize() {
    AstraStartupTrace startup("initialize", options.device);
    CUDA_CHECK(cudaSetDevice(options.device));
    startup.mark("cuda_context_ready");
    CUDA_CHECK(cudaEventCreate(&event_start));
    CUDA_CHECK(cudaEventCreate(&event_after_sieve));
    CUDA_CHECK(cudaEventCreate(&event_after_fermat));
    CUDA_CHECK(cudaEventCreate(&event_gmp630_prp_start));
    CUDA_CHECK(cudaEventCreate(&event_gmp630_prp_end));
    active_sieve_primes =
        options.sieve_primes_explicit
            ? options.sieve_primes
            : std::min<uint32_t>(1000000u, options.sieve_primes);
    CrtFileData crt_file;
    const bool external_crt_range = options.external_crt_range;
    const char *const host_exact_microbatch_value =
        std::getenv("GAPMINER_CRT_HOST_EXACT_MICROBATCH");
    if (host_exact_microbatch_value != nullptr &&
        std::strcmp(host_exact_microbatch_value, "0") != 0 &&
        std::strcmp(host_exact_microbatch_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT host exact microbatch must be exactly 0 or 1");
    }
    crt_host_exact_microbatch_enabled =
        host_exact_microbatch_value != nullptr &&
        std::strcmp(host_exact_microbatch_value, "1") == 0;
    const char *const full_exact_bitmap_value =
        std::getenv("GAPMINER_CRT_FULL_EXACT_BITMAP");
    if (full_exact_bitmap_value != nullptr &&
        std::strcmp(full_exact_bitmap_value, "0") != 0 &&
        std::strcmp(full_exact_bitmap_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT full exact bitmap must be exactly 0 or 1");
    }
    crt_full_exact_bitmap_enabled =
        external_crt_range && full_exact_bitmap_value != nullptr &&
        std::strcmp(full_exact_bitmap_value, "1") == 0;
    const char *const wavefront_value =
        std::getenv("GAPMINER_CRT_DEVICE_WAVEFRONT");
    const bool row_wavefront_requested =
        external_crt_range && wavefront_value != nullptr &&
        std::strcmp(wavefront_value, "1") == 0;
    /*
     * R5 E07 falsified stop-first row retirement as a coverage-equivalent
     * production primitive.  Keep its laboratory code available for replay,
     * but never let an inherited environment switch route live search into
     * that closed fingerprint.  The request falls open to the complete path.
     */
    crt_row_wavefront_enabled = false;
    if (row_wavefront_requested) {
      std::cerr
          << "CRT_DEVICE_WAVEFRONT enabled=0 fallback=r5_e07_closed\n";
    }
    const char *const bitmap_frontier_value =
        std::getenv("GAPMINER_CRT_BITMAP_ROW_FRONTIER");
    crt_bitmap_row_frontier_enabled =
        external_crt_range && !crt_row_wavefront_enabled &&
        bitmap_frontier_value != nullptr &&
        std::strcmp(bitmap_frontier_value, "1") == 0;
    const char *const persistent_edge_frontier_value =
        std::getenv("GAPMINER_CRT_PERSISTENT_EDGE_FRONTIER");
    if (persistent_edge_frontier_value != nullptr &&
        std::strcmp(persistent_edge_frontier_value, "0") != 0 &&
        std::strcmp(persistent_edge_frontier_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT persistent edge frontier must be exactly 0 or 1");
    }
    crt_persistent_edge_frontier_enabled =
        external_crt_range && !crt_row_wavefront_enabled &&
        persistent_edge_frontier_value != nullptr &&
        std::strcmp(persistent_edge_frontier_value, "1") == 0;
    const char *const two_anchor_frontier_value =
        std::getenv("GAPMINER_CRT_TWO_ANCHOR_FRONTIER");
    if (two_anchor_frontier_value != nullptr &&
        std::strcmp(two_anchor_frontier_value, "0") != 0 &&
        std::strcmp(two_anchor_frontier_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT two-anchor frontier must be exactly 0 or 1");
    }
    crt_two_anchor_frontier_enabled =
        two_anchor_frontier_value != nullptr &&
        std::strcmp(two_anchor_frontier_value, "1") == 0;
    const char *const two_anchor_global_value =
        std::getenv("GAPMINER_CRT_TWO_ANCHOR_GLOBAL_QUEUE");
    if (two_anchor_global_value != nullptr &&
        std::strcmp(two_anchor_global_value, "0") != 0 &&
        std::strcmp(two_anchor_global_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT two-anchor global queue must be exactly 0 or 1");
    }
    crt_two_anchor_global_queue_enabled =
        two_anchor_global_value != nullptr &&
        std::strcmp(two_anchor_global_value, "1") == 0;
    if (crt_two_anchor_global_queue_enabled &&
        !crt_two_anchor_frontier_enabled)
      throw std::invalid_argument(
          "CRT two-anchor global queue requires the two-anchor frontier");
#if !GAPMINER_CUDA_WIZZ_S1024_ONLY
    if (crt_two_anchor_frontier_enabled)
      throw std::invalid_argument(
          "CRT two-anchor frontier is qualified only for the isolated S1024 build");
#endif
    const char *const bitmap_active_tail_break_value =
        std::getenv("GAPMINER_CRT_BITMAP_ACTIVE_TAIL_BREAK");
    if (bitmap_active_tail_break_value != nullptr &&
        bitmap_active_tail_break_value[0] != '\0' &&
        std::strcmp(bitmap_active_tail_break_value, "0") != 0 &&
        std::strcmp(bitmap_active_tail_break_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT bitmap active-tail break must be exactly 0 or 1");
    }
    crt_bitmap_frontier_active_tail_break_enabled =
        !crt_row_wavefront_enabled &&
        bitmap_active_tail_break_value != nullptr &&
        std::strcmp(bitmap_active_tail_break_value, "1") == 0;
    if (crt_bitmap_frontier_active_tail_break_enabled &&
        !crt_bitmap_row_frontier_enabled) {
      throw std::invalid_argument(
          "CRT bitmap active-tail break requires bitmap row frontier");
    }
    const char *const sparse_rank_queue_value =
        std::getenv("GAPMINER_CRT_SPARSE_RANK_QUEUE");
    crt_sparse_rank_queue_enabled =
        external_crt_range && !crt_row_wavefront_enabled &&
        sparse_rank_queue_value != nullptr &&
        std::strcmp(sparse_rank_queue_value, "1") == 0;
    const char *const sparse_warp_row_value =
        std::getenv("GAPMINER_CRT_SPARSE_WARP_ROW");
    if (sparse_warp_row_value != nullptr &&
        std::strcmp(sparse_warp_row_value, "0") != 0 &&
        std::strcmp(sparse_warp_row_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT sparse warp-row must be exactly 0 or 1");
    }
    crt_sparse_warp_row_enabled =
        !crt_row_wavefront_enabled && sparse_warp_row_value != nullptr &&
        std::strcmp(sparse_warp_row_value, "1") == 0;
    if (crt_sparse_warp_row_enabled &&
        !crt_sparse_rank_queue_enabled) {
      throw std::invalid_argument(
          "CRT sparse warp-row requires sparse rank queue");
    }
    const char *const pacer_probe_count_value =
        std::getenv("GAPMINER_CRT_PACER_PROBES");
    if (!crt_row_wavefront_enabled && pacer_probe_count_value != nullptr) {
      crt_pacer_probe_count = parse_u32(
          pacer_probe_count_value, "CRT PACER probe count");
      if (crt_pacer_probe_count > kOccZeroRankCount) {
        throw std::invalid_argument(
            "CRT PACER probe count must be in [0,761]");
      }
    }
    if (crt_pacer_probe_count != 0u &&
        !crt_sparse_rank_queue_enabled) {
      throw std::invalid_argument(
          "CRT PACER requires sparse rank queue");
    }
    const char *const pacer_prefilter_prime_count_value =
        std::getenv("GAPMINER_CRT_PACER_PREFILTER_PRIMES");
    if (pacer_prefilter_prime_count_value != nullptr) {
      crt_pacer_prefilter_prime_count = parse_u32(
          pacer_prefilter_prime_count_value,
          "CRT PACER prefilter prime count");
    }
    if (crt_pacer_probe_count != 0u &&
        crt_pacer_prefilter_prime_count > active_sieve_primes) {
      throw std::invalid_argument(
          "CRT PACER prefilter prime count exceeds the active sieve domain");
    }
    const char *const pacer_gmp_euler_audit_value =
        std::getenv("GAPMINER_CRT_PACER_GMP_EULER_AUDIT");
    if (pacer_gmp_euler_audit_value != nullptr &&
        std::strcmp(pacer_gmp_euler_audit_value, "0") != 0 &&
        std::strcmp(pacer_gmp_euler_audit_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT PACER GMP Euler audit must be exactly 0 or 1");
    }
    crt_pacer_gmp_euler_audit_enabled =
        crt_pacer_probe_count != 0u &&
        pacer_gmp_euler_audit_value != nullptr &&
        std::strcmp(pacer_gmp_euler_audit_value, "1") == 0;
    const char *const pacer_sparse_tail_calendar_value =
        std::getenv("GAPMINER_CRT_PACER_SPARSE_TAIL_CALENDAR");
    if (pacer_sparse_tail_calendar_value != nullptr &&
        std::strcmp(pacer_sparse_tail_calendar_value, "0") != 0 &&
        std::strcmp(pacer_sparse_tail_calendar_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT PACER sparse tail calendar must be exactly 0 or 1");
    }
    crt_pacer_sparse_tail_calendar_enabled =
        !crt_row_wavefront_enabled &&
        pacer_sparse_tail_calendar_value != nullptr &&
        std::strcmp(pacer_sparse_tail_calendar_value, "1") == 0;
    if (crt_pacer_sparse_tail_calendar_enabled &&
        (!crt_sparse_rank_queue_enabled ||
         crt_pacer_probe_count != kOccZeroRankCount)) {
      throw std::invalid_argument(
          "CRT PACER sparse tail calendar requires the complete 761-rank PACER queue");
    }
    const char *const pacer_sorted_tail_tape_value =
        std::getenv("GAPMINER_CRT_PACER_SORTED_TAIL_TAPE");
    if (pacer_sorted_tail_tape_value != nullptr &&
        std::strcmp(pacer_sorted_tail_tape_value, "0") != 0 &&
        std::strcmp(pacer_sorted_tail_tape_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT PACER sorted tail tape must be exactly 0 or 1");
    }
    crt_pacer_sorted_tail_tape_enabled =
        !crt_row_wavefront_enabled &&
        pacer_sorted_tail_tape_value != nullptr &&
        std::strcmp(pacer_sorted_tail_tape_value, "1") == 0;
    if (crt_pacer_sorted_tail_tape_enabled &&
        (!crt_sparse_rank_queue_enabled ||
         crt_pacer_probe_count != kOccZeroRankCount)) {
      throw std::invalid_argument(
          "CRT PACER sorted tail tape requires the complete 761-rank PACER queue");
    }
    const char *const pacer_negative_plane_value =
        std::getenv("GAPMINER_CRT_PACER_NEGATIVE_PLANE_CACHE");
    if (pacer_negative_plane_value != nullptr &&
        std::strcmp(pacer_negative_plane_value, "0") != 0 &&
        std::strcmp(pacer_negative_plane_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT PACER negative-plane cache must be exactly 0 or 1");
    }
    crt_pacer_negative_plane_cache_enabled =
        !crt_row_wavefront_enabled &&
        pacer_negative_plane_value != nullptr &&
        std::strcmp(pacer_negative_plane_value, "1") == 0;
    if (crt_pacer_negative_plane_cache_enabled &&
        (!crt_sparse_rank_queue_enabled ||
         crt_pacer_probe_count != kOccZeroRankCount)) {
      throw std::invalid_argument(
          "CRT PACER negative-plane cache requires the complete 761-rank PACER queue");
    }
    /* The fused plane has no event tape, scan, sort, reduce, or tape D2H. */
    if (crt_pacer_negative_plane_cache_enabled)
      crt_pacer_sorted_tail_tape_enabled = false;
    const char *const sparse_tpi4_value =
        std::getenv("GAPMINER_CRT_SPARSE_TPI4");
    if (sparse_tpi4_value != nullptr &&
        std::strcmp(sparse_tpi4_value, "0") != 0 &&
        std::strcmp(sparse_tpi4_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT sparse TPI4 must be exactly 0 or 1");
    }
    crt_sparse_tpi4_enabled =
        !crt_row_wavefront_enabled && sparse_tpi4_value != nullptr &&
        std::strcmp(sparse_tpi4_value, "1") == 0;
    if (crt_sparse_tpi4_enabled && !crt_sparse_rank_queue_enabled) {
      throw std::invalid_argument(
          "CRT sparse TPI4 requires sparse rank queue");
    }
    const char *const sparse_dense_tpi4_value =
        std::getenv("GAPMINER_CRT_SPARSE_DENSE_TPI4");
    if (sparse_dense_tpi4_value != nullptr &&
        std::strcmp(sparse_dense_tpi4_value, "0") != 0 &&
        std::strcmp(sparse_dense_tpi4_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT sparse dense TPI4 must be exactly 0 or 1");
    }
    crt_sparse_dense_tpi4_enabled =
        !crt_row_wavefront_enabled && sparse_dense_tpi4_value != nullptr &&
        std::strcmp(sparse_dense_tpi4_value, "1") == 0;
    if (crt_sparse_dense_tpi4_enabled &&
        !crt_sparse_rank_queue_enabled) {
      throw std::invalid_argument(
          "CRT sparse dense TPI4 requires sparse rank queue");
    }
    if (crt_sparse_dense_tpi4_enabled) {
      const char *const sparse_dense_queue_value =
          std::getenv("GAPMINER_CRT_SPARSE_DENSE_QUEUE");
      if (sparse_dense_queue_value != nullptr &&
          std::strcmp(sparse_dense_queue_value, "0") != 0 &&
          std::strcmp(sparse_dense_queue_value, "1") != 0) {
        throw std::invalid_argument(
            "CRT sparse dense queue must be exactly 0 or 1");
      }
      crt_sparse_dense_queue_enabled =
          sparse_dense_queue_value != nullptr &&
          std::strcmp(sparse_dense_queue_value, "1") == 0;
      const char *const sparse_dense_active_compact_value =
          std::getenv("GAPMINER_CRT_SPARSE_DENSE_ACTIVE_COMPACT");
      if (sparse_dense_active_compact_value != nullptr &&
          std::strcmp(sparse_dense_active_compact_value, "0") != 0 &&
          std::strcmp(sparse_dense_active_compact_value, "1") != 0) {
        throw std::invalid_argument(
            "CRT sparse dense active compaction must be exactly 0 or 1");
      }
      crt_sparse_dense_active_compact_enabled =
          sparse_dense_active_compact_value != nullptr &&
          std::strcmp(sparse_dense_active_compact_value, "1") == 0;
      const char *const sparse_dense_row_queue_value =
          std::getenv("GAPMINER_CRT_SPARSE_DENSE_ROW_QUEUE");
      if (sparse_dense_row_queue_value != nullptr &&
          std::strcmp(sparse_dense_row_queue_value, "0") != 0 &&
          std::strcmp(sparse_dense_row_queue_value, "1") != 0) {
        throw std::invalid_argument(
            "CRT sparse dense row queue must be exactly 0 or 1");
      }
      crt_sparse_dense_row_queue_enabled =
          sparse_dense_row_queue_value != nullptr &&
          std::strcmp(sparse_dense_row_queue_value, "1") == 0;
      const char *const sparse_dense_rolling_compact_value =
          std::getenv("GAPMINER_CRT_SPARSE_DENSE_ROLLING_COMPACT");
      if (sparse_dense_rolling_compact_value != nullptr &&
          std::strcmp(sparse_dense_rolling_compact_value, "0") != 0 &&
          std::strcmp(sparse_dense_rolling_compact_value, "1") != 0) {
        throw std::invalid_argument(
            "CRT sparse dense rolling compaction must be exactly 0 or 1");
      }
      crt_sparse_dense_rolling_compact_enabled =
          sparse_dense_rolling_compact_value != nullptr &&
          std::strcmp(sparse_dense_rolling_compact_value, "1") == 0;
      const uint32_t dense_schedulers =
          (crt_sparse_dense_queue_enabled ? 1u : 0u) +
          (crt_sparse_dense_active_compact_enabled ? 1u : 0u) +
          (crt_sparse_dense_row_queue_enabled ? 1u : 0u) +
          (crt_sparse_dense_rolling_compact_enabled ? 1u : 0u);
      if (dense_schedulers > 1u) {
        throw std::invalid_argument(
            "select only one dense sparse scheduler");
      }
      const char *const sparse_dense_wave_value =
          std::getenv("GAPMINER_CRT_SPARSE_DENSE_WAVE_WIDTH");
      if (sparse_dense_wave_value != nullptr &&
          sparse_dense_wave_value[0] != '\0') {
        crt_sparse_dense_wave_width = parse_u32(
            sparse_dense_wave_value, "CRT sparse dense wave width");
      }
      if (crt_sparse_dense_wave_width == 0u ||
          crt_sparse_dense_wave_width > 128u) {
        throw std::invalid_argument(
            "CRT sparse dense wave width must be in 1..128");
      }
      const char *const sparse_dense_wave_auto_value =
          std::getenv("GAPMINER_CRT_SPARSE_DENSE_WAVE_WIDTH_AUTO");
      if (sparse_dense_wave_auto_value != nullptr &&
          std::strcmp(sparse_dense_wave_auto_value, "0") != 0 &&
          std::strcmp(sparse_dense_wave_auto_value, "1") != 0) {
        throw std::invalid_argument(
            "CRT sparse dense automatic wave width must be exactly 0 or 1");
      }
      if (sparse_dense_wave_auto_value != nullptr &&
          std::strcmp(sparse_dense_wave_auto_value, "1") == 0) {
        cudaDeviceProp dense_properties{};
        CUDA_CHECK(cudaGetDeviceProperties(
            &dense_properties, options.device));
        crt_sparse_dense_wave_width =
            dense_properties.multiProcessorCount >= 64 ? 20u : 16u;
      }
      const char *const sparse_dense_tail_wave_value =
          std::getenv("GAPMINER_CRT_SPARSE_DENSE_TAIL_WAVE_WIDTH");
      if (sparse_dense_tail_wave_value != nullptr &&
          sparse_dense_tail_wave_value[0] != '\0') {
        crt_sparse_dense_tail_wave_width = parse_u32(
            sparse_dense_tail_wave_value,
            "CRT sparse dense tail wave width");
        if (crt_sparse_dense_tail_wave_width == 0u ||
            crt_sparse_dense_tail_wave_width >
                crt_sparse_dense_wave_width) {
          throw std::invalid_argument(
              "CRT sparse dense tail wave width must be in 1..initial width");
        }
        if (!crt_sparse_dense_active_compact_enabled &&
            !crt_sparse_dense_rolling_compact_enabled) {
          throw std::invalid_argument(
              "CRT sparse dense tail waves require active compaction");
        }
      }
    }
    const char *const sparse_dense_negative_plane_value =
        std::getenv("GAPMINER_CRT_SPARSE_DENSE_NEGATIVE_PLANE_CACHE");
    if (sparse_dense_negative_plane_value != nullptr &&
        std::strcmp(sparse_dense_negative_plane_value, "0") != 0 &&
        std::strcmp(sparse_dense_negative_plane_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT sparse dense negative-plane cache must be exactly 0 or 1");
    }
    crt_sparse_dense_negative_plane_cache_enabled =
        !crt_row_wavefront_enabled &&
        sparse_dense_negative_plane_value != nullptr &&
        std::strcmp(sparse_dense_negative_plane_value, "1") == 0;
    if (crt_sparse_dense_negative_plane_cache_enabled &&
        (!crt_sparse_rank_queue_enabled ||
         !crt_sparse_dense_tpi4_enabled)) {
      throw std::invalid_argument(
          "CRT sparse dense negative-plane cache requires the dense TPI4 sparse rank queue");
    }
    if (crt_sparse_dense_negative_plane_cache_enabled &&
        (crt_pacer_sparse_tail_calendar_enabled ||
         crt_pacer_sorted_tail_tape_enabled ||
         crt_pacer_negative_plane_cache_enabled)) {
      throw std::invalid_argument(
          "CRT sparse dense negative-plane cache is mutually exclusive with PACER tail producers");
    }
    const char *const sparse_macro_sieve_value =
        std::getenv("GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE");
    if (sparse_macro_sieve_value != nullptr &&
        std::strcmp(sparse_macro_sieve_value, "0") != 0 &&
        std::strcmp(sparse_macro_sieve_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT sparse macro sieve cache must be exactly 0 or 1");
    }
    crt_sparse_macro_sieve_cache_enabled =
        !crt_row_wavefront_enabled && sparse_macro_sieve_value != nullptr &&
        std::strcmp(sparse_macro_sieve_value, "1") == 0;
    if (crt_sparse_macro_sieve_cache_enabled &&
        !crt_sparse_rank_queue_enabled) {
      throw std::invalid_argument(
          "CRT sparse macro sieve cache requires sparse rank queue");
    }
    const char *const occ_zero_artifact_value =
        std::getenv("GAPMINER_CRT_SPARSE_OCC_ZERO_ARTIFACT");
    if (!crt_row_wavefront_enabled && occ_zero_artifact_value != nullptr) {
      if (occ_zero_artifact_value[0] == '\0') {
        throw std::invalid_argument(
            "CRT sparse OCC-zero artifact path must not be empty");
      }
      if (!crt_sparse_rank_queue_enabled) {
        throw std::invalid_argument(
            "CRT sparse OCC-zero requires sparse rank queue");
      }
      occ_zero_artifact_path = occ_zero_artifact_value;
    }
    const char *const occ_zero_repair_value =
        std::getenv("GAPMINER_CRT_OCC_REPAIR_CACHE");
    if (occ_zero_repair_value != nullptr &&
        std::strcmp(occ_zero_repair_value, "0") != 0 &&
        std::strcmp(occ_zero_repair_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT OCC repair cache must be exactly 0 or 1");
    }
    crt_sparse_occ_zero_repair_requested =
        !crt_row_wavefront_enabled && occ_zero_repair_value != nullptr &&
        std::strcmp(occ_zero_repair_value, "1") == 0;
    if (crt_sparse_occ_zero_repair_requested &&
        occ_zero_artifact_path.empty()) {
      throw std::invalid_argument(
          "CRT OCC repair cache requires an OCC-zero artifact");
    }
    const char *const occ_zero_repair_rows_value =
        std::getenv("GAPMINER_CRT_OCC_REPAIR_ROWS");
    if (occ_zero_repair_rows_value != nullptr) {
      crt_sparse_occ_zero_repair_rows = parse_u32(
          occ_zero_repair_rows_value, "CRT OCC repair rows");
    }
    if (!gapminer_cuda_detail::SparseCrtMacroSieveCache::
            supports_producer_rows(crt_sparse_occ_zero_repair_rows) ||
        !occ_zero_repair_cache.configure_producer_rows(
            crt_sparse_occ_zero_repair_rows)) {
      throw std::invalid_argument(
          "CRT OCC repair rows must be one of "
          "128, 256, 512, 1024, 2048 or 4096");
    }
    const char *const sparse_macro_rows_value =
        std::getenv("GAPMINER_CRT_SPARSE_MACRO_ROWS");
    if (sparse_macro_rows_value != nullptr) {
      crt_sparse_macro_producer_rows = parse_u32(
          sparse_macro_rows_value, "CRT sparse macro producer rows");
    }
    if (!gapminer_cuda_detail::SparseCrtMacroSieveCache::
            supports_producer_rows(crt_sparse_macro_producer_rows) ||
        !sparse_crt_macro_sieve_cache.configure_producer_rows(
            crt_sparse_macro_producer_rows)) {
      throw std::invalid_argument(
          "CRT sparse macro producer rows must be one of "
          "128, 256, 512, 1024, 2048 or 4096");
    }
    const char *const sparse_two_tier_tail_value =
        std::getenv("GAPMINER_CRT_SPARSE_TWO_TIER_TAIL");
    if (sparse_two_tier_tail_value != nullptr &&
        std::strcmp(sparse_two_tier_tail_value, "0") != 0 &&
        std::strcmp(sparse_two_tier_tail_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT sparse two-tier tail must be exactly 0 or 1");
    }
    crt_sparse_two_tier_tail_enabled =
        !crt_row_wavefront_enabled && sparse_two_tier_tail_value != nullptr &&
        std::strcmp(sparse_two_tier_tail_value, "1") == 0;
    if (crt_sparse_two_tier_tail_enabled &&
        !crt_sparse_macro_sieve_cache_enabled) {
      throw std::invalid_argument(
          "CRT sparse two-tier tail requires macro sieve cache");
    }
    if (crt_sparse_two_tier_tail_enabled &&
        crt_sparse_macro_producer_rows != 4096u) {
      // The process-level request may be inherited by another GPU whose
      // per-device Horizon profile deliberately keeps the historical macro
      // geometry.  That device must remain exact and fully operational.
      crt_sparse_two_tier_tail_enabled = false;
    }
    const char *const sparse_shared_window_value =
        std::getenv("GAPMINER_CRT_SPARSE_SHARED_WINDOW");
    crt_sparse_shared_window_enabled =
        crt_sparse_rank_queue_enabled &&
        sparse_shared_window_value != nullptr &&
        std::strcmp(sparse_shared_window_value, "1") == 0;
    const char *const sparse_separate_reduction_value =
        std::getenv("GAPMINER_CRT_SPARSE_SEPARATE_REDUCTION");
    crt_sparse_separate_reduction_enabled =
        crt_sparse_rank_queue_enabled &&
        sparse_separate_reduction_value != nullptr &&
        std::strcmp(sparse_separate_reduction_value, "1") == 0;
    const char *const sparse_binary_exponent_value =
        std::getenv("GAPMINER_CRT_SPARSE_BINARY_EXPONENT");
    crt_sparse_binary_exponent_enabled =
        crt_sparse_rank_queue_enabled &&
        sparse_binary_exponent_value != nullptr &&
        std::strcmp(sparse_binary_exponent_value, "1") == 0;
    const uint32_t sparse_arithmetic_experiments =
        (crt_sparse_shared_window_enabled ? 1u : 0u) +
        (crt_sparse_separate_reduction_enabled ? 1u : 0u) +
        (crt_sparse_binary_exponent_enabled ? 1u : 0u);
    if (sparse_arithmetic_experiments > 1u) {
      throw std::invalid_argument(
          "shared-window, separate-reduction and binary-exponent CRT experiments are mutually exclusive");
    }
    if (crt_sparse_tpi4_enabled && sparse_arithmetic_experiments != 0u) {
      throw std::invalid_argument(
          "CRT sparse TPI4 must be qualified without other arithmetic experiments");
    }
    if (crt_sparse_dense_tpi4_enabled &&
        (crt_sparse_tpi4_enabled || crt_sparse_warp_row_enabled ||
         crt_persistent_edge_frontier_enabled ||
         crt_sparse_shared_window_enabled ||
         crt_sparse_separate_reduction_enabled)) {
      throw std::invalid_argument(
          "CRT sparse dense TPI4 requires the unmodified exhaustive sparse row contract");
    }
    if (crt_sparse_warp_row_enabled &&
        (crt_sparse_tpi4_enabled ||
         crt_sparse_shared_window_enabled ||
         crt_sparse_separate_reduction_enabled)) {
      throw std::invalid_argument(
          "CRT sparse warp-row requires TPI8 without shared-window or separate-reduction experiments");
    }
    const uint32_t experimental_row_engines =
        (crt_row_wavefront_enabled ? 1u : 0u) +
        (crt_bitmap_row_frontier_enabled ? 1u : 0u) +
        (crt_sparse_rank_queue_enabled ? 1u : 0u);
    if (experimental_row_engines > 1u) {
      throw std::invalid_argument(
          "select only one experimental CRT row engine");
    }
    if (crt_persistent_edge_frontier_enabled &&
        !crt_sparse_rank_queue_enabled) {
      throw std::invalid_argument(
          "CRT persistent edge frontier requires the sparse rank queue");
    }
    if (crt_two_anchor_frontier_enabled &&
        !crt_persistent_edge_frontier_enabled)
      throw std::invalid_argument(
          "CRT two-anchor frontier requires the persistent sparse frontier");
    if (crt_sparse_rank_queue_enabled) {
      cudaDeviceProp properties{};
      CUDA_CHECK(cudaGetDeviceProperties(&properties, options.device));
      uint32_t blocks_per_sm = 4u;
      const char *const blocks_per_sm_value =
          std::getenv("GAPMINER_CRT_SPARSE_QUEUE_BLOCKS_PER_SM");
      if (blocks_per_sm_value != nullptr && blocks_per_sm_value[0] != '\0') {
        blocks_per_sm = parse_u32(
            blocks_per_sm_value, "CRT sparse queue blocks per SM");
      }
      if (blocks_per_sm == 0u || blocks_per_sm > 8u) {
        throw std::invalid_argument(
            "CRT sparse queue blocks per SM must be in 1..8");
      }
      sparse_crt_queue_blocks =
          static_cast<uint32_t>(properties.multiProcessorCount) *
          blocks_per_sm;
      if (sparse_crt_queue_blocks == 0u) {
        throw std::runtime_error(
            "CUDA device reports no SM for the sparse CRT queue");
      }
      const char *const queue_threads_value =
          std::getenv("GAPMINER_CRT_SPARSE_QUEUE_THREADS");
      if (queue_threads_value != nullptr && queue_threads_value[0] != '\0') {
        sparse_crt_queue_threads = parse_u32(
            queue_threads_value, "CRT sparse queue threads");
      }
      if (sparse_crt_queue_threads != 32u &&
          sparse_crt_queue_threads != 64u &&
          sparse_crt_queue_threads != 128u) {
        throw std::invalid_argument(
            "CRT sparse queue threads must be 32, 64 or 128");
      }
    }
    if (crt_bitmap_row_frontier_enabled) {
      const char *const epoch_waves_value =
          std::getenv("GAPMINER_CRT_BITMAP_EPOCH_WAVES");
      if (epoch_waves_value != nullptr && epoch_waves_value[0] != '\0') {
        crt_bitmap_frontier_epoch_waves =
            parse_u32(epoch_waves_value, "CRT bitmap frontier epoch waves");
      }
      if (crt_bitmap_frontier_epoch_waves == 0u ||
          crt_bitmap_frontier_epoch_waves > 32u) {
        throw std::invalid_argument(
            "CRT bitmap frontier epoch waves must be in 1..32");
      }
    }
    if (crt_row_wavefront_enabled) {
      const char *const wave_width_value =
          std::getenv("GAPMINER_CRT_DEVICE_WAVE_WIDTH");
      if (wave_width_value != nullptr && wave_width_value[0] != '\0')
        crt_row_wave_width = parse_u32(wave_width_value, "CRT wave width");
      if (crt_row_wave_width == 0u || crt_row_wave_width > 128u)
        throw std::invalid_argument("CRT wave width must be in 1..128");
    }
    const bool use_crt_file =
        options.mode == "gpu-crt" && !options.crt_file.empty();
    if (external_crt_range &&
        (options.mode != "gpu" ||
         !options.crt_file.empty() ||
         options.external_base_words_le.empty() ||
         options.external_step_words_le.empty() ||
         options.external_hazard_space == 0u)) {
      throw std::invalid_argument(
          "external CRT range has incomplete or conflicting pipeline options");
    }
    if (use_crt_file) {
      crt_file = load_crt_file(options.crt_file);
      if (crt_file.prime_count > options.sieve_primes) {
        throw std::invalid_argument(
            "CRT n_primes exceeds --sieve-primes");
      }
      window_size = crt_file.interval_size;
    } else if (options.window_size != 0u) {
      window_size = options.window_size;
    } else if (options.shift <= 64u) {
      window_size = kLegacyWindowSize;
    } else if (options.shift == 129u) {
      window_size = 8192u;
    } else if (options.shift == 512u) {
      window_size = 16384u;
    } else {
      window_size = 32768u;
    }
    active_fermat_core =
        options.fermat_core == "auto"
            ? "cgbn-window"
            : options.fermat_core;
    active_fermat_window_bits =
        options.fermat_window_bits != 0u
            ? options.fermat_window_bits
            : (options.shift <= 512u ? 5u : 6u);
    const auto prime_initialization_start =
        std::chrono::steady_clock::now();
    startup.mark("prime_table_begin");
    primes = load_or_generate_primes(
        options.sieve_primes,
        options.prime_cache,
        prime_cache_hit);
    if (!options.prime_cache.empty() && !prime_cache_hit)
      throw std::runtime_error(
          "explicit prime cache failed exact validation");
    gmp630_prime_prefix_verified =
        has_contiguous_prime_prefix(primes, 500000u);
    startup.mark("prime_table_ready");
    prime_initialization_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            prime_initialization_start).count();
    combined_first_prime = static_cast<uint32_t>(
        std::lower_bound(
            primes.begin(), primes.end(), window_size + 1u) -
        primes.begin());

    mpz_t hash;
    mpz_t raw_base;
    mpz_t primorial;
    mpz_t crt_offset;
    mpz_t crt_modulus;
    mpz_t temporary;
    mpz_inits(hash,
              raw_base,
              primorial,
              crt_offset,
              crt_modulus,
              temporary,
              nullptr);
    import_hash(hash, options.hash_hex);
    mpz_mul_2exp(raw_base, hash, options.shift);
    signed long base_exponent = 0;
    const double base_mantissa =
        mpz_get_d_2exp(&base_exponent, raw_base);
    const double base_log =
        std::log(base_mantissa) +
        static_cast<double>(base_exponent) * std::log(2.0);
    target_merit_encoded =
        options.exact_target_override != 0u
            ? options.exact_target_override
            : static_cast<uint64_t>(std::llround(
                  options.target_merit *
                  static_cast<double>(kMeritFixedPointScale)));
    const uint64_t exact_minimum_gap =
        exact_gapcoin_target_size(
            raw_base, target_merit_encoded);
    if (exact_minimum_gap >
        std::numeric_limits<uint32_t>::max()) {
      throw std::overflow_error(
          "Gapcoin target size exceeds uint32");
    }
    minimum_gap_for_target =
        static_cast<uint32_t>(exact_minimum_gap);
    if (use_crt_file) {
      const uint32_t validation_tail =
          (minimum_gap_for_target + 7u) & ~7u;
      const uint64_t required_window =
          static_cast<uint64_t>(crt_file.interval_size) +
          validation_tail;
      if (required_window > kMaximumWindowSize) {
        throw std::invalid_argument(
            "CRT file interval plus target validation tail exceeds "
            "the maximum window size");
      }
      if (options.window_size != 0u &&
          options.window_size < required_window) {
        throw std::invalid_argument(
            "--window-size is too short to certify every CRT-file "
            "candidate against the requested target merit");
      }
      window_size =
          options.window_size != 0u
              ? options.window_size
              : static_cast<uint32_t>(required_window);
      crt_validation_tail_size =
          window_size - crt_file.interval_size;
    } else if (!external_crt_range &&
               window_size < minimum_gap_for_target) {
      throw std::invalid_argument(
          "window is shorter than the target-merit minimum gap; "
          "increase --window-size");
    }
    bitmap_words = (window_size + 31u) / 32u;
    combined_first_prime = static_cast<uint32_t>(
        std::lower_bound(
            primes.begin(), primes.end(), window_size + 1u) -
        primes.begin());
    template_words.assign(bitmap_words, 0u);
    mpz_set_ui(upper_bound, 1u);
    mpz_mul_2exp(upper_bound, upper_bound, options.shift);
    mpz_add(upper_bound, upper_bound, raw_base);

    if (external_crt_range) {
      mpz_import(base,
                 options.external_base_words_le.size(),
                 -1,
                 sizeof(uint32_t),
                 0,
                 0,
                 options.external_base_words_le.data());
      mpz_import(step_big,
                 options.external_step_words_le.size(),
                 -1,
                 sizeof(uint32_t),
                 0,
                 0,
                 options.external_step_words_le.data());
      if (mpz_sgn(base) <= 0 || mpz_sgn(step_big) <= 0) {
        throw std::invalid_argument(
            "external CRT range has a non-positive base or step");
      }
      step = mpz_sizeinbase(step_big, 2) <= 64u
                 ? export_u64(step_big, "external CRT step")
                 : 0u;
      first_marking_prime = 0u;
      /*
       * The authenticated executor supplies the complete row space.  Keep
       * base fixed for the work/template and advance batches with execute's
       * hazard origin; this is what permits persistent CUDA allocations and
       * cached residues across consecutive row jobs.
       */
      mpz_import(temporary,
                 1u,
                 -1,
                 sizeof(options.external_hazard_space),
                 0,
                 0,
                 &options.external_hazard_space);
      mpz_mul(temporary, temporary, step_big);
      mpz_add(upper_bound, base, temporary);
    } else if (options.mode == "gpu-crt") {
      crt_prime_count =
          use_crt_file ? crt_file.prime_count : kCrtPrimeCount;
      active_crt_pattern =
          use_crt_file ? "file" : options.crt_pattern;
      mpz_set_ui(primorial, 1u);
      for (uint32_t index = 0u; index < crt_prime_count; ++index)
        mpz_mul_ui(primorial, primorial, primes[index]);
      mpz_set(step_big, primorial);
      step = mpz_sizeinbase(step_big, 2) <= 64u
                 ? export_u64(step_big, "CRT primorial")
                 : 0u;

      const uint32_t even_target_gap =
          minimum_gap_for_target +
          (minimum_gap_for_target & 1u);
      crt_left_anchor =
          (window_size - even_target_gap) / 2u;
      if ((crt_left_anchor & 1u) == 0u)
        ++crt_left_anchor;
      crt_right_anchor =
          crt_left_anchor + even_target_gap;

      if (use_crt_file) {
        if (mpz_set_str(
                crt_offset,
                crt_file.offset_decimal.c_str(),
                10) != 0) {
          throw std::runtime_error(
              "failed to import decimal CRT offset");
        }
        if (mpz_sgn(crt_offset) < 0 ||
            mpz_cmp(crt_offset, primorial) >= 0) {
          throw std::runtime_error(
              "CRT offset is outside its primorial");
        }
        if (mpz_odd_p(crt_offset)) {
          throw std::runtime_error(
              "CRT offset must be even");
        }
        crt_file_candidate_count =
            crt_file.candidate_count;
        crt_file_interval_size =
            crt_file.interval_size;
        crt_left_anchor = 0u;
        crt_right_anchor = crt_file.interval_size - 1u;
      } else if (options.crt_pattern == "fixed") {
        if (mpz_set_str(crt_offset, kCrtOffsetText, 10) != 0)
          throw std::runtime_error(
              "failed to import built-in CRT offset");
        if (mpz_odd_p(crt_offset))
          mpz_sub_ui(crt_offset, crt_offset, 1u);
      } else {
        const GreedyCrtPattern pattern =
            build_greedy_crt_pattern(
                primes,
                crt_prime_count,
                window_size,
                minimum_gap_for_target);
        crt_left_anchor = pattern.left_anchor;
        crt_right_anchor = pattern.right_anchor;
        mpz_set_ui(crt_offset, 0u);
        mpz_set_ui(crt_modulus, 1u);
        for (uint32_t index = 0u;
             index < crt_prime_count;
             ++index) {
          const uint32_t prime = primes[index];
          const uint32_t target =
              (prime -
               pattern.composite_classes[index]) %
              prime;
          const uint32_t current =
              static_cast<uint32_t>(
                  mpz_fdiv_ui(crt_offset, prime));
          const uint32_t modulus =
              static_cast<uint32_t>(
                  mpz_fdiv_ui(crt_modulus, prime));
          const uint32_t inverse =
              inverse_mod_u32(modulus, prime);
          const uint32_t delta =
              (target + prime - current) % prime;
          const uint32_t multiplier =
              static_cast<uint32_t>(
                  static_cast<uint64_t>(delta) * inverse %
                  prime);
          mpz_addmul_ui(
              crt_offset, crt_modulus, multiplier);
          mpz_mul_ui(crt_modulus, crt_modulus, prime);
        }
        if (mpz_cmp(crt_modulus, primorial) != 0)
          throw std::runtime_error(
              "greedy CRT modulus reconstruction failed");
      }
      // Match ChineseSieve exactly: floor(raw / P) + 1, even when raw is
      // already divisible by the CRT primorial.
      mpz_fdiv_q(temporary, raw_base, primorial);
      mpz_add_ui(temporary, temporary, 1u);
      mpz_mul(base, temporary, primorial);
      mpz_add(base, base, crt_offset);
      if (mpz_odd_p(base))
        throw std::runtime_error(
            "CRT pattern produced an odd base");
      first_marking_prime = crt_prime_count;

      std::vector<uint32_t> crt_base_residues(
          crt_prime_count);
      for (uint32_t index = 0u;
           index < crt_prime_count;
           ++index) {
        crt_base_residues[index] =
            static_cast<uint32_t>(
                mpz_fdiv_ui(base, primes[index]));
      }
      if (use_crt_file) {
        uint32_t full_composite_positions = 0u;
        for (uint32_t offset = 0u;
             offset < crt_file.interval_size;
             ++offset) {
          bool composite = false;
          for (uint32_t index = 0u;
               index < crt_prime_count && !composite;
               ++index) {
            const uint32_t prime = primes[index];
            composite =
                ((crt_base_residues[index] + offset) %
                 prime) == 0u;
          }
          full_composite_positions += composite ? 1u : 0u;
        }
        const uint32_t full_recount =
            crt_file.interval_size -
            full_composite_positions;
        if (full_recount != crt_file_candidate_count) {
          throw std::runtime_error(
              "CRT n_candidates mismatch: file=" +
              std::to_string(crt_file_candidate_count) +
              " recounted=" +
              std::to_string(full_recount));
        }
      }
      uint32_t composite_positions = 0u;
      for (uint32_t offset = 0u; offset < window_size; ++offset) {
        bool composite = false;
        for (uint32_t index = 0u;
             index < crt_prime_count && !composite;
             ++index) {
          const uint32_t prime = primes[index];
          composite =
              ((crt_base_residues[index] + offset) % prime) ==
              0u;
        }
        if (composite) {
          template_words[offset >> 5u] |= 1u << (offset & 31u);
          ++composite_positions;
        }
      }
      crt_recounted_candidate_count =
          window_size - composite_positions;
      uint32_t covered = 0u;
      const uint32_t coverage_begin =
          use_crt_file ? 0u : crt_left_anchor + 1u;
      const uint32_t coverage_end =
          use_crt_file
              ? crt_file.interval_size
              : crt_right_anchor;
      for (uint32_t offset = coverage_begin;
           offset < coverage_end;
           ++offset) {
        covered +=
            (template_words[offset >> 5u] >>
             (offset & 31u)) &
            1u;
      }
      crt_target_coverage =
          static_cast<double>(covered) /
          static_cast<double>(coverage_end - coverage_begin);

      long double small_prime_survival = 1.0L;
      for (uint32_t index = 0u;
           index < crt_prime_count;
           ++index) {
        small_prime_survival *=
            1.0L -
            1.0L /
                static_cast<long double>(primes[index]);
      }
      const long double average_candidates =
          static_cast<long double>(window_size) *
          small_prime_survival;
      const long double modeled_log_number =
          static_cast<long double>(256u + options.shift) *
          std::log(2.0L);
      const long double interval_merit =
          static_cast<long double>(window_size) /
          modeled_log_number;
      const long double q =
          -std::expm1(-interval_merit / average_candidates);
      const long double log_empty =
          static_cast<long double>(
              crt_recounted_candidate_count) *
          std::log1p(-q);
      const long double valid_probability =
          std::exp(
              log_empty -
              std::max(
                  0.0L,
                  static_cast<long double>(
                      options.target_merit) -
                      interval_merit));
      const long double expected_tests =
          q > 0.0L
              ? -std::expm1(log_empty) / q
              : static_cast<long double>(
                    crt_recounted_candidate_count);
      if (expected_tests > 0.0L &&
          std::isfinite(valid_probability) &&
          std::isfinite(expected_tests)) {
        crt_modeled_valid_probability =
            static_cast<double>(valid_probability);
        crt_modeled_expected_fermat_tests =
            static_cast<double>(expected_tests);
        crt_generator_priority =
            static_cast<double>(
                valid_probability / expected_tests);
      }
    } else {
      mpz_set(base, raw_base);
      step = window_size;
      mpz_set_ui(step_big, step);
      first_marking_prime = 0u;
    }
    /*
     * Dispatch from the exact authenticated work domain.  The largest
     * candidate owned by one hash/shift work item is
     * ((hash + 1) << shift) - 1.  Computing this value from raw_base avoids
     * nominal-shift dispatch while keeping every later CRT rebind inside the
     * same allocation bucket.
     */
    mpz_set_ui(temporary, 1u);
    mpz_mul_2exp(temporary, temporary, options.shift);
    mpz_add(temporary, temporary, raw_base);
    mpz_sub_ui(temporary, temporary, 1u);
    const std::size_t actual_domain_bits =
        mpz_sizeinbase(temporary, 2);
    if (actual_domain_bits >
        std::numeric_limits<uint32_t>::max()) {
      throw std::overflow_error(
          "authenticated work-domain width exceeds uint32");
    }
    bigint_bits =
        gapminer::cuda::cgbn_precision_bits_for_candidate_bits(
            static_cast<uint32_t>(actual_domain_bits));
    if (bigint_bits == 0u) {
      throw std::invalid_argument(
          "authenticated work domain has no CGBN precision tier");
    }
    threads_per_instance =
        options.cgbn_tpi != 0u
            ? options.cgbn_tpi
            : external_crt_range
                  ? 8u
                  : (actual_domain_bits <= 384u ? 4u : 8u);
    startup.mark("sparse_domain_begin");
    if (crt_sparse_rank_queue_enabled)
      initialize_sparse_crt_domain();
    startup.mark("sparse_domain_ready");
    compaction_minimum_gap =
        conservative_gap_start_threshold(
            base, target_merit_encoded);
    if (crt_two_anchor_frontier_enabled) {
      const char *const lookahead_value =
          std::getenv("GAPMINER_CRT_LOOKAHEAD");
      if (lookahead_value == nullptr ||
          std::strcmp(lookahead_value, "1") != 0 ||
          window_size < 3u || (window_size & 1u) == 0u ||
          static_cast<uint64_t>((window_size - 1u) / 2u) +
                  compaction_minimum_gap > window_size) {
        throw std::invalid_argument(
            "CRT two-anchor frontier requires a complete certified lookahead scan");
      }
    }
    full_width_modulus =
        mpz_sizeinbase(base, 2) == bigint_bits;
    if (threads_per_instance == 4u &&
        bigint_bits > 512u &&
        !full_width_modulus) {
      throw std::invalid_argument(
          "--cgbn-tpi 4 requires a full-width modulus for the "
          "specialized fixed-base-two Montgomery conversion; use "
          "--cgbn-tpi 8 for this work");
    }
#if GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
    const bool wizz_sparse_profile =
        crt_sparse_rank_queue_enabled &&
        !crt_row_wavefront_enabled &&
        (options.external_crt_certified_endpoint_pairs ||
         crt_sparse_binary_exponent_enabled);
    const bool wizz_row_wavefront_profile =
        crt_row_wavefront_enabled &&
        !crt_sparse_rank_queue_enabled &&
        !options.external_crt_certified_endpoint_pairs &&
        !crt_sparse_binary_exponent_enabled;
    if (!options.external_crt_range ||
        options.shift != kWizzQualifiedShift ||
        bigint_bits != kWizzQualifiedBits ||
        threads_per_instance != 8u ||
        !full_width_modulus ||
        options.force_generic_base_two ||
        active_fermat_core != "cgbn-window" ||
        active_fermat_window_bits != 5u ||
        crt_bitmap_row_frontier_enabled ||
        crt_sparse_tpi4_enabled ||
        crt_sparse_shared_window_enabled ||
        crt_sparse_separate_reduction_enabled ||
        (!wizz_sparse_profile && !wizz_row_wavefront_profile)) {
      std::ostringstream detail;
      detail << "WIZZ single-shift CUDA shape mismatch"
             << " external=" << options.external_crt_range
             << " shift=" << options.shift
             << " bits=" << bigint_bits
             << " tpi=" << threads_per_instance
             << " full_width=" << full_width_modulus
             << " generic=" << options.force_generic_base_two
             << " core=" << active_fermat_core
             << " window=" << active_fermat_window_bits
             << " sparse=" << crt_sparse_rank_queue_enabled
             << " wave=" << crt_row_wavefront_enabled
             << " bitmap=" << crt_bitmap_row_frontier_enabled
             << " tpi4=" << crt_sparse_tpi4_enabled
             << " shared=" << crt_sparse_shared_window_enabled
             << " separate=" << crt_sparse_separate_reduction_enabled
             << " endpoint="
             << options.external_crt_certified_endpoint_pairs
             << " binary=" << crt_sparse_binary_exponent_enabled;
      throw std::invalid_argument(detail.str());
    }
#endif

    signed long model_base_exponent = 0;
    const double model_base_mantissa =
        mpz_get_d_2exp(&model_base_exponent, base);
    const double model_base_log =
        std::log(model_base_mantissa) +
        static_cast<double>(model_base_exponent) *
            std::log(2.0);
    model_interval_merit =
        static_cast<double>(window_size) /
        model_base_log;
    long double complete_sieve_survival = 1.0L;
    for (const uint32_t prime : primes) {
      complete_sieve_survival *=
          1.0L -
          1.0L / static_cast<long double>(prime);
    }
    model_average_candidates =
        static_cast<double>(
            static_cast<long double>(window_size) *
            complete_sieve_survival);
    const double safe_average =
        std::max(model_average_candidates, 1e-12);
    const double model_q =
        -std::expm1(
            -model_interval_merit / safe_average);
    model_log_one_minus_q = std::log1p(-model_q);
    model_missing_merit =
        std::max(
            0.0,
            options.target_merit -
                model_interval_merit);

    if (mpz_cmp(upper_bound, base) <= 0)
      throw std::runtime_error("empty shift interval");
    mpz_sub(temporary, upper_bound, base);
    mpz_fdiv_q(temporary, temporary, step_big);
    if (mpz_sizeinbase(temporary, 2) > 64u)
      hazard_space = std::numeric_limits<uint64_t>::max();
    else
      hazard_space = export_u64(temporary, "hazard space");
    if (hazard_space == 0u)
      throw std::runtime_error("no complete hazard/window in shift interval");
    if (options.hazards > hazard_space)
      options.hazards = static_cast<uint32_t>(hazard_space);
    allocated_hazards = options.hazards;
    active_sieve_core =
        options.sieve_core == "auto"
            ? "window"
            : options.sieve_core;
    initialize_sparse_crt_occ_zero();
    selected_hazards = std::max<uint32_t>(
        1u,
        static_cast<uint32_t>(std::ceil(
            static_cast<double>(options.hazards) *
            options.select_percent / 100.0)));
    const uint64_t raw_positions =
        static_cast<uint64_t>(options.hazards) * window_size;
    if (raw_positions >
        std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument(
          "hazards/windows-per-batch times window-size exceeds "
          "the 32-bit exact compaction range");
    }
    if (options.shift >= 129u) {
      const uint64_t last_full_origin =
          hazard_space > options.hazards
              ? hazard_space - options.hazards
              : 0u;
      const uint64_t stress_origin = 1ull << 40u;
      if (last_full_origin >= stress_origin) {
        verification_origin = stress_origin;
      } else if (last_full_origin != 0u) {
        const uint64_t mixed =
            UINT64_C(0x9e3779b97f4a7c15) ^
            (static_cast<uint64_t>(options.shift) << 32u) ^
            target_merit_encoded;
        verification_origin =
            mixed % (last_full_origin + 1u);
      }
    }

    const std::vector<uint32_t> base_words =
        export_words(base, bigint_bits / 32u);
    const std::vector<uint32_t> step_words =
        export_words(step_big, bigint_bits / 32u);
    CUDA_CHECK(cudaMalloc(
        &device_base, bigint_bits / 8u));
    CUDA_CHECK(cudaMalloc(
        &device_batch_base, bigint_bits / 8u));
    CUDA_CHECK(cudaMalloc(
        &device_step, bigint_bits / 8u));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_rebind_quotient),
        bigint_bits / 8u));
    CUDA_CHECK(cudaMemcpy(device_base,
                          base_words.data(),
                          bigint_bits / 8u,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_step,
                          step_words.data(),
                          bigint_bits / 8u,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_primes),
        primes.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(device_primes,
                          primes.data(),
                          primes.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_template),
        template_words.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(device_template,
                          template_words.data(),
                          template_words.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_base_residues),
        primes.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_step_residues),
        primes.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaEventRecord(event_start));
    if (options.residue_core == "division") {
      prepare_static_residues_division<<<
          (options.sieve_primes + 255u) / 256u, 256u>>>(
              device_primes,
              options.sieve_primes,
              static_cast<const uint32_t *>(device_base),
              static_cast<const uint32_t *>(device_step),
              bigint_bits / 32u,
              device_base_residues,
              device_step_residues);
    } else {
      prepare_static_residues_reciprocal<<<
          (options.sieve_primes + 255u) / 256u, 256u>>>(
              device_primes,
              options.sieve_primes,
              static_cast<const uint32_t *>(device_base),
              static_cast<const uint32_t *>(device_step),
              bigint_bits / 32u,
              device_base_residues,
              device_step_residues);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(event_after_sieve));
    CUDA_CHECK(cudaEventSynchronize(event_after_sieve));
    float static_residue_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &static_residue_milliseconds, event_start, event_after_sieve));
    static_residue_gpu_seconds =
        static_cast<double>(static_residue_milliseconds) / 1000.0;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_batch_base_residues),
        primes.size() * sizeof(uint32_t)));
    if (crt_sparse_occ_zero_enabled) {
      const uint32_t occ_count = static_cast<uint32_t>(
          occ_zero_indices.size());
      const size_t occ_bytes =
          static_cast<size_t>(occ_count) * sizeof(uint32_t);
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_occ_zero_primes),
          occ_bytes));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_occ_zero_base_residues),
          occ_bytes));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_occ_zero_step_residues),
          occ_bytes));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_occ_zero_batch_base_residues),
          occ_bytes));
      CUDA_CHECK(cudaMemcpy(
          device_occ_zero_primes,
          occ_zero_primes.data(),
          occ_bytes,
          cudaMemcpyHostToDevice));
      if (options.residue_core == "division") {
        prepare_static_residues_division<<<
            (occ_count + 255u) / 256u, 256u>>>(
                device_occ_zero_primes,
                occ_count,
                static_cast<const uint32_t *>(device_base),
                static_cast<const uint32_t *>(device_step),
                bigint_bits / 32u,
                device_occ_zero_base_residues,
                device_occ_zero_step_residues);
      } else {
        prepare_static_residues_reciprocal<<<
            (occ_count + 255u) / 256u, 256u>>>(
                device_occ_zero_primes,
                occ_count,
                static_cast<const uint32_t *>(device_base),
                static_cast<const uint32_t *>(device_step),
                bigint_bits / 32u,
                device_occ_zero_base_residues,
                device_occ_zero_step_residues);
      }
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());

      if (crt_sparse_occ_zero_repair_enabled) {
        const uint32_t drop_count = static_cast<uint32_t>(
            occ_zero_drop_primes.size());
        const size_t drop_bytes =
            static_cast<size_t>(drop_count) * sizeof(uint32_t);
        bool allocated = drop_count != 0u;
        auto allocate_drop = [&](uint32_t **pointer) {
          if (!allocated)
            return;
          const cudaError_t status = cudaMalloc(
              reinterpret_cast<void **>(pointer), drop_bytes);
          if (status != cudaSuccess) {
            (void)cudaGetLastError();
            allocated = false;
          }
        };
        allocate_drop(&device_occ_zero_drop_primes);
        allocate_drop(&device_occ_zero_drop_base_residues);
        allocate_drop(&device_occ_zero_drop_step_residues);
        allocate_drop(&device_occ_zero_drop_batch_base_residues);
        if (!allocated) {
          cudaFree(device_occ_zero_drop_batch_base_residues);
          cudaFree(device_occ_zero_drop_step_residues);
          cudaFree(device_occ_zero_drop_base_residues);
          cudaFree(device_occ_zero_drop_primes);
          device_occ_zero_drop_batch_base_residues = nullptr;
          device_occ_zero_drop_step_residues = nullptr;
          device_occ_zero_drop_base_residues = nullptr;
          device_occ_zero_drop_primes = nullptr;
          crt_sparse_occ_zero_repair_enabled = false;
          crt_sparse_occ_zero_enabled = false;
          std::cerr
              << "CRT_OCC_REPAIR enabled=0 fallback=allocation_failed\n";
        } else {
          CUDA_CHECK(cudaMemcpy(
              device_occ_zero_drop_primes,
              occ_zero_drop_primes.data(),
              drop_bytes,
              cudaMemcpyHostToDevice));
          if (options.residue_core == "division") {
            prepare_static_residues_division<<<
                (drop_count + 255u) / 256u, 256u>>>(
                    device_occ_zero_drop_primes,
                    drop_count,
                    static_cast<const uint32_t *>(device_base),
                    static_cast<const uint32_t *>(device_step),
                    bigint_bits / 32u,
                    device_occ_zero_drop_base_residues,
                    device_occ_zero_drop_step_residues);
          } else {
            prepare_static_residues_reciprocal<<<
                (drop_count + 255u) / 256u, 256u>>>(
                    device_occ_zero_drop_primes,
                    drop_count,
                    static_cast<const uint32_t *>(device_base),
                    static_cast<const uint32_t *>(device_step),
                    bigint_bits / 32u,
                    device_occ_zero_drop_base_residues,
                    device_occ_zero_drop_step_residues);
          }
          CUDA_CHECK(cudaGetLastError());
          CUDA_CHECK(cudaDeviceSynchronize());
        }
      }
    }
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_bitmaps),
        static_cast<size_t>(options.hazards) *
            bitmap_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_prime_bitmaps),
        static_cast<size_t>(options.hazards) *
            bitmap_words * sizeof(uint32_t)));
    if (crt_persistent_edge_frontier_enabled) {
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_persistent_edge_tested_bitmaps),
          static_cast<size_t>(options.hazards) * bitmap_words *
              sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_persistent_edge_left_anchors),
          static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_persistent_edge_right_anchors),
          static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_persistent_edge_row_dispositions),
          static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
    }
    if (crt_sparse_rank_queue_enabled) {
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_sparse_crt_offsets),
          sparse_crt_offsets.size() * sizeof(uint32_t)));
      CUDA_CHECK(cudaMemcpy(
          device_sparse_crt_offsets,
          sparse_crt_offsets.data(),
          sparse_crt_offsets.size() * sizeof(uint32_t),
          cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_sparse_crt_rank_by_offset),
          sparse_crt_rank_by_offset.size() * sizeof(uint32_t)));
      CUDA_CHECK(cudaMemcpy(
          device_sparse_crt_rank_by_offset,
          sparse_crt_rank_by_offset.data(),
          sparse_crt_rank_by_offset.size() * sizeof(uint32_t),
          cudaMemcpyHostToDevice));
      const size_t sparse_bitmap_bytes =
          static_cast<size_t>(options.hazards) *
          sparse_crt_bitmap_words * sizeof(uint32_t);
      sparse_crt_composite_capacity_rows = options.hazards;
      if (crt_sparse_macro_sieve_cache_enabled &&
          options.hazards ==
              gapminer_cuda_detail::SparseCrtMacroSieveCache::
                  kConsumerRows) {
        sparse_crt_composite_capacity_rows =
            sparse_crt_macro_sieve_cache.producer_rows();
      } else {
        crt_sparse_macro_sieve_cache_enabled = false;
      }
      const size_t sparse_composite_bytes =
          static_cast<size_t>(sparse_crt_composite_capacity_rows) *
          sparse_crt_bitmap_words * sizeof(uint32_t);
      cudaError_t sparse_composite_status = cudaMalloc(
          reinterpret_cast<void **>(
              &device_sparse_crt_composite_bitmaps),
          sparse_composite_bytes);
      if (sparse_composite_status == cudaErrorMemoryAllocation &&
          sparse_crt_composite_capacity_rows > options.hazards) {
        (void)cudaGetLastError();
        device_sparse_crt_composite_bitmaps = nullptr;
        sparse_crt_composite_capacity_rows = options.hazards;
        crt_sparse_macro_sieve_cache_enabled = false;
        sparse_crt_macro_sieve_cache.invalidate();
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void **>(
                &device_sparse_crt_composite_bitmaps),
            sparse_bitmap_bytes));
      } else {
        CUDA_CHECK(sparse_composite_status);
      }
      if (crt_sparse_occ_zero_repair_enabled) {
        const size_t repair_bytes =
            static_cast<size_t>(occ_zero_repair_cache.producer_rows()) *
            sparse_crt_bitmap_words * sizeof(uint32_t);
        const cudaError_t repair_status = cudaMalloc(
            reinterpret_cast<void **>(&device_occ_zero_repair_bitmaps),
            repair_bytes);
        if (repair_status != cudaSuccess) {
          (void)cudaGetLastError();
          device_occ_zero_repair_bitmaps = nullptr;
          crt_sparse_occ_zero_repair_enabled = false;
          crt_sparse_occ_zero_enabled = false;
          occ_zero_repair_cache.invalidate();
          std::cerr
              << "CRT_OCC_REPAIR enabled=0 fallback=bitmap_allocation_failed\n";
        } else {
          std::cout << "CRT_OCC_REPAIR enabled=1 rows="
                    << occ_zero_repair_cache.producer_rows()
                    << " dropped=" << occ_zero_drop_count << '\n';
        }
      }
      if (crt_sparse_two_tier_tail_enabled &&
          (!crt_sparse_macro_sieve_cache_enabled ||
           active_sieve_primes != 16000000u ||
           active_sieve_core != "combined" ||
           crt_sparse_occ_zero_enabled)) {
        /* Unsupported scope falls open to the complete historical marking. */
        crt_sparse_two_tier_tail_enabled = false;
      }
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_sparse_crt_positive_bitmaps),
          sparse_bitmap_bytes));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_sparse_crt_queue),
          sizeof(SparseCrtQueueState)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_sparse_crt_row_generations),
          static_cast<size_t>(options.hazards) * sizeof(uint64_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_sparse_crt_row_remaining),
          static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_sparse_crt_row_dispositions),
          static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_sparse_crt_actual_test_count),
          sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_sparse_crt_stale_generation_count),
          sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(
              &device_sparse_crt_integrity_error_count),
          sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_pacer_finalize_summary),
          sizeof(PacerFinalizeSummary)));
      if (crt_pacer_sparse_tail_calendar_enabled ||
          crt_pacer_sorted_tail_tape_enabled ||
          crt_pacer_negative_plane_cache_enabled ||
          crt_sparse_dense_negative_plane_cache_enabled) {
        const bool qualified_geometry =
            options.shift == 512u && bigint_bits == 768u &&
            window_size == kOccZeroWindowSize &&
            sparse_crt_offsets.size() == kOccZeroRankCount &&
            active_sieve_primes <= primes.size();
        const uint32_t calendar_end =
            crt_sparse_dense_negative_plane_cache_enabled
                ? static_cast<uint32_t>(primes.size())
                : active_sieve_primes;
        const uint32_t value_tail_first = qualified_geometry
            ? static_cast<uint32_t>(std::lower_bound(
                  primes.begin(), primes.begin() + calendar_end,
                  gapminer_cuda_detail::kSparseTailCalendarMinimumFactor) -
              primes.begin())
            : calendar_end;
        sparse_tail_calendar_first_prime =
            crt_sparse_dense_negative_plane_cache_enabled
                ? std::max<uint32_t>(value_tail_first, active_sieve_primes)
                : std::max<uint32_t>(
                      value_tail_first, crt_pacer_prefilter_prime_count);
        sparse_tail_calendar_record_count =
            sparse_tail_calendar_first_prime < calendar_end
                ? calendar_end - sparse_tail_calendar_first_prime
                : 0u;
        if (!qualified_geometry || sparse_tail_calendar_record_count == 0u) {
          crt_pacer_sparse_tail_calendar_enabled = false;
          crt_pacer_sorted_tail_tape_enabled = false;
          crt_pacer_negative_plane_cache_enabled = false;
          crt_sparse_dense_negative_plane_cache_enabled = false;
          std::cerr
              << "CRT_TAIL_FILTER enabled=0 fallback=unsupported_geometry\n";
        } else {
          const size_t record_bytes =
              static_cast<size_t>(sparse_tail_calendar_record_count) *
              sizeof(gapminer_cuda_detail::SparseTailCalendarRecord);
          CUDA_CHECK(cudaMalloc(
              reinterpret_cast<void **>(
                  &device_sparse_tail_calendar_records),
              record_bytes));
          CUDA_CHECK(cudaMemset(
              device_sparse_crt_integrity_error_count, 0,
              sizeof(uint32_t)));
          gapminer_cuda_detail::prepare_sparse_tail_calendar_records<<<
              (sparse_tail_calendar_record_count + 255u) / 256u, 256u>>>(
                  device_primes,
                  sparse_tail_calendar_first_prime,
                  sparse_tail_calendar_record_count,
                  static_cast<const uint32_t *>(device_base),
                  static_cast<const uint32_t *>(device_step),
                  bigint_bits / 32u,
                  window_size - 1u,
                  device_sparse_tail_calendar_records,
                  device_sparse_crt_integrity_error_count);
          CUDA_CHECK(cudaGetLastError());
          uint32_t preparation_errors = 0u;
          CUDA_CHECK(cudaMemcpy(
              &preparation_errors,
              device_sparse_crt_integrity_error_count,
              sizeof(preparation_errors),
              cudaMemcpyDeviceToHost));
          if (preparation_errors != 0u) {
            cudaFree(device_sparse_tail_calendar_records);
            device_sparse_tail_calendar_records = nullptr;
            crt_pacer_sparse_tail_calendar_enabled = false;
            crt_pacer_sorted_tail_tape_enabled = false;
            crt_sparse_dense_negative_plane_cache_enabled = false;
            sparse_tail_calendar_record_count = 0u;
            CUDA_CHECK(cudaMemset(
                device_sparse_crt_integrity_error_count, 0,
                sizeof(uint32_t)));
            std::cerr
                << "CRT_PACER_TAIL_FILTER enabled=0 fallback=record_integrity\n";
          } else {
            sparse_tail_calendar_base_mod8 = static_cast<uint32_t>(
                mpz_fdiv_ui(base, 8u));
            sparse_tail_calendar_step_mod8 = static_cast<uint32_t>(
                mpz_fdiv_ui(step_big, 8u));
            const bool negative_plane_requested =
                crt_pacer_negative_plane_cache_enabled ||
                crt_sparse_dense_negative_plane_cache_enabled;
            if (negative_plane_requested) {
              const uint32_t consumer_rows = options.hazards;
              const bool default_pacer_geometry =
                  consumer_rows == gapminer_cuda_detail::
                                       PacerNegativePlaneCache::kConsumerRows;
              const bool producer_extent_fits =
                  default_pacer_geometry ||
                  consumer_rows <= UINT32_MAX / 2u;
              const uint32_t producer_rows = default_pacer_geometry
                  ? gapminer_cuda_detail::PacerNegativePlaneCache::
                        kProducerRows
                  : consumer_rows * 2u;
              const bool configured =
                  producer_extent_fits &&
                  pacer_negative_plane_cache.configure(
                      consumer_rows, producer_rows);
              if (!configured) {
                crt_pacer_negative_plane_cache_enabled = false;
                crt_sparse_dense_negative_plane_cache_enabled = false;
                pacer_negative_plane_consumer_rows = 0u;
                pacer_negative_plane_producer_rows = 0u;
                std::cerr
                    << "CRT_NEGATIVE_PLANE enabled=0 fallback=consumer_rows\n";
              } else {
                pacer_negative_plane_consumer_rows = consumer_rows;
                pacer_negative_plane_producer_rows = producer_rows;
                const size_t negative_plane_bytes =
                    static_cast<size_t>(producer_rows) *
                    sparse_crt_bitmap_words * sizeof(uint32_t);
                const cudaError_t negative_plane_status = cudaMalloc(
                    reinterpret_cast<void **>(&device_pacer_negative_plane),
                    negative_plane_bytes);
                if (negative_plane_status != cudaSuccess) {
                  (void)cudaGetLastError();
                  device_pacer_negative_plane = nullptr;
                  crt_pacer_negative_plane_cache_enabled = false;
                  crt_sparse_dense_negative_plane_cache_enabled = false;
                  pacer_negative_plane_consumer_rows = 0u;
                  pacer_negative_plane_producer_rows = 0u;
                  pacer_negative_plane_cache.invalidate();
                  std::cerr
                      << "CRT_NEGATIVE_PLANE enabled=0 fallback=allocation\n";
                } else {
                  std::cout
                      << "CRT_NEGATIVE_PLANE enabled=1 producer_rows="
                      << producer_rows
                      << " consumer_rows=" << consumer_rows
                      << " bytes=" << negative_plane_bytes
                      << " pacer="
                      << (crt_pacer_negative_plane_cache_enabled ? 1 : 0)
                      << " dense="
                      << (crt_sparse_dense_negative_plane_cache_enabled ? 1 : 0)
                      << '\n';
                }
              }
            }
            if (crt_pacer_sorted_tail_tape_enabled) {
              const uint64_t capacity64 =
                  static_cast<uint64_t>(sparse_tail_calendar_record_count) *
                  2u;
              pacer_tail_tape_event_capacity =
                  capacity64 <= UINT32_MAX
                      ? static_cast<uint32_t>(capacity64)
                      : 0u;
              cudaError_t tape_status =
                  pacer_tail_tape_event_capacity != 0u
                      ? cudaSuccess
                      : cudaErrorInvalidValue;
              const auto allocate_tape =
                  [&](uint32_t **pointer, size_t bytes) {
                    if (tape_status == cudaSuccess) {
                      tape_status = cudaMalloc(
                          reinterpret_cast<void **>(pointer), bytes);
                    }
                  };
              const size_t count_bytes =
                  (static_cast<size_t>(
                       sparse_tail_calendar_record_count) + 1u) *
                  sizeof(uint32_t);
              const size_t event_bytes =
                  static_cast<size_t>(pacer_tail_tape_event_capacity) *
                  sizeof(uint32_t);
              allocate_tape(&device_pacer_tail_tape_counts, count_bytes);
              allocate_tape(&device_pacer_tail_tape_offsets, count_bytes);
              allocate_tape(&device_pacer_tail_tape_keys_in, event_bytes);
              allocate_tape(&device_pacer_tail_tape_keys_out, event_bytes);
              allocate_tape(&device_pacer_tail_tape_bits_in, event_bytes);
              allocate_tape(&device_pacer_tail_tape_bits_out, event_bytes);
              allocate_tape(
                  &device_pacer_tail_tape_reduced_keys, event_bytes);
              allocate_tape(
                  &device_pacer_tail_tape_reduced_bits, event_bytes);
              allocate_tape(
                  &device_pacer_tail_tape_reduced_count,
                  sizeof(uint32_t));
              size_t scan_bytes = 0u;
              size_t sort_bytes = 0u;
              size_t reduce_bytes = 0u;
              if (tape_status == cudaSuccess) {
                tape_status = cub::DeviceScan::ExclusiveSum(
                    nullptr, scan_bytes,
                    device_pacer_tail_tape_counts,
                    device_pacer_tail_tape_offsets,
                    static_cast<size_t>(
                        sparse_tail_calendar_record_count) + 1u);
              }
              if (tape_status == cudaSuccess) {
                tape_status = cub::DeviceRadixSort::SortPairs(
                    nullptr, sort_bytes,
                    device_pacer_tail_tape_keys_in,
                    device_pacer_tail_tape_keys_out,
                    device_pacer_tail_tape_bits_in,
                    device_pacer_tail_tape_bits_out,
                    pacer_tail_tape_event_capacity);
              }
              if (tape_status == cudaSuccess) {
                tape_status = cub::DeviceReduce::ReduceByKey(
                    nullptr, reduce_bytes,
                    device_pacer_tail_tape_keys_out,
                    device_pacer_tail_tape_reduced_keys,
                    device_pacer_tail_tape_bits_out,
                    device_pacer_tail_tape_reduced_bits,
                    device_pacer_tail_tape_reduced_count,
                    gapminer_cuda_detail::SparseTailBitwiseOr{},
                    pacer_tail_tape_event_capacity);
              }
              pacer_tail_tape_temporary_bytes = std::max(
                  scan_bytes, std::max(sort_bytes, reduce_bytes));
              if (tape_status == cudaSuccess) {
                tape_status = cudaMalloc(
                    &device_pacer_tail_tape_temporary,
                    pacer_tail_tape_temporary_bytes);
              }
              if (tape_status != cudaSuccess) {
                (void)cudaGetLastError();
                cudaFree(device_pacer_tail_tape_temporary);
                cudaFree(device_pacer_tail_tape_reduced_count);
                cudaFree(device_pacer_tail_tape_reduced_bits);
                cudaFree(device_pacer_tail_tape_reduced_keys);
                cudaFree(device_pacer_tail_tape_bits_out);
                cudaFree(device_pacer_tail_tape_bits_in);
                cudaFree(device_pacer_tail_tape_keys_out);
                cudaFree(device_pacer_tail_tape_keys_in);
                cudaFree(device_pacer_tail_tape_offsets);
                cudaFree(device_pacer_tail_tape_counts);
                device_pacer_tail_tape_temporary = nullptr;
                device_pacer_tail_tape_reduced_count = nullptr;
                device_pacer_tail_tape_reduced_bits = nullptr;
                device_pacer_tail_tape_reduced_keys = nullptr;
                device_pacer_tail_tape_bits_out = nullptr;
                device_pacer_tail_tape_bits_in = nullptr;
                device_pacer_tail_tape_keys_out = nullptr;
                device_pacer_tail_tape_keys_in = nullptr;
                device_pacer_tail_tape_offsets = nullptr;
                device_pacer_tail_tape_counts = nullptr;
                pacer_tail_tape_event_capacity = 0u;
                pacer_tail_tape_temporary_bytes = 0u;
                crt_pacer_sorted_tail_tape_enabled = false;
                std::cerr
                    << "CRT_PACER_SORTED_TAIL_TAPE enabled=0 fallback=allocation\n";
              }
            }
            std::cout
                << "CRT_PACER_TAIL_FILTER records="
                << sparse_tail_calendar_record_count
                << " record_bytes=" << record_bytes
                << " direct="
                << (crt_pacer_sparse_tail_calendar_enabled ? 1 : 0)
                << " negative_plane="
                << ((crt_pacer_negative_plane_cache_enabled ||
                     crt_sparse_dense_negative_plane_cache_enabled)
                        ? 1
                        : 0)
                << " sorted_tape="
                << (crt_pacer_sorted_tail_tape_enabled ? 1 : 0)
                << " tape_capacity=" << pacer_tail_tape_event_capacity
                << " tape_temp_bytes="
                << pacer_tail_tape_temporary_bytes << '\n';
          }
        }
      }
    }
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_start_bitmaps),
        static_cast<size_t>(options.hazards) *
            bitmap_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_selected_runs),
        static_cast<size_t>(options.hazards) *
            sizeof(GapSelectedRun)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_first_prime_offsets),
        static_cast<size_t>(options.hazards) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_last_prime_offsets),
        static_cast<size_t>(options.hazards) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_candidate_counts),
        (static_cast<size_t>(options.hazards) + 1u) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_selected_candidate_counts),
        (static_cast<size_t>(options.hazards) + 1u) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_selected_hazard_mask),
        static_cast<size_t>(options.hazards) *
            sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_candidate_offsets),
        (static_cast<size_t>(options.hazards) + 1u) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_candidate_cursors),
        static_cast<size_t>(options.hazards) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_wave_active_rows),
        static_cast<size_t>(options.hazards) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_wave_actual_test_count),
        sizeof(uint32_t)));
    if (crt_bitmap_frontier_active_tail_break_enabled ||
        crt_sparse_dense_active_compact_enabled ||
        crt_sparse_dense_rolling_compact_enabled) {
      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&device_bitmap_frontier_active_count),
          sizeof(uint32_t)));
    }
    host_row_candidate_counts.resize(options.hazards, 0u);
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_start_counts),
        (static_cast<size_t>(options.hazards) + 1u) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_start_offsets),
        (static_cast<size_t>(options.hazards) + 1u) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_selected_run_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_anchor_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_provisional_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_sparse_overflow),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_hazard_scores),
        static_cast<size_t>(options.hazards) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_sorted_hazard_scores),
        static_cast<size_t>(options.hazards) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_hazard_ids),
        static_cast<size_t>(options.hazards) *
            sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_sorted_hazard_ids),
        static_cast<size_t>(options.hazards) *
            sizeof(uint32_t)));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr,
        scan_temporary_bytes,
        device_candidate_counts,
        device_candidate_offsets,
        options.hazards + 1u));
    CUDA_CHECK(cudaMalloc(
        &device_scan_temporary, scan_temporary_bytes));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr,
        sort_temporary_bytes,
        device_hazard_scores,
        device_sorted_hazard_scores,
        device_hazard_ids,
        device_sorted_hazard_ids,
        options.hazards));
    CUDA_CHECK(cudaMalloc(
        &device_sort_temporary, sort_temporary_bytes));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_positive_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_modeled_hazard_sum),
        sizeof(double)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_equivalent_prime_sum),
        sizeof(double)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_qualified_gap_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_maximum_gap),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gap_open_tail_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(
            &device_gap_selection_discontinuity_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(
            &device_progressive_crt_required_tests),
        sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(
            &device_progressive_active_count),
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_verification_descriptors),
        static_cast<size_t>(options.verify) *
            sizeof(CandidateDescriptor)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_verification_results),
        static_cast<size_t>(options.verify) * sizeof(uint8_t)));
    allocate_cgbn_report_checked(&report);

    set_active_hazards(
        options.hazards_explicit
            ? allocated_hazards
            : std::min<uint32_t>(64u, allocated_hazards));
    if (options.crt_tail_round != 0u)
      active_crt_tail_round = options.crt_tail_round;

    mpz_clears(hash,
               raw_base,
               primorial,
               crt_offset,
               crt_modulus,
               temporary,
               nullptr);
  }

  void invalidate_pacer_tail_word_tape() {
    pacer_tail_tape_valid = false;
    pacer_tail_tape_binding_epoch = 0u;
    pacer_tail_tape_origin = 0u;
    pacer_tail_tape_next_slice = 0u;
    pacer_tail_tape_event_count = 0u;
  }

  void invalidate_pacer_negative_plane_cache() {
    pacer_negative_plane_cache.invalidate();
    ++pacer_negative_plane_generation;
    if (pacer_negative_plane_generation == 0u)
      ++pacer_negative_plane_generation;
  }

  void invalidate_sparse_crt_macro_sieve_cache() {
    sparse_crt_macro_sieve_cache.invalidate();
    occ_zero_repair_cache.invalidate();
    invalidate_pacer_tail_word_tape();
    invalidate_pacer_negative_plane_cache();
  }

  void advance_sparse_crt_binding_epoch() {
    invalidate_sparse_crt_macro_sieve_cache();
    ++sparse_crt_binding_epoch;
    if (sparse_crt_binding_epoch == 0u)
      ++sparse_crt_binding_epoch;
  }

  void set_active_hazards(uint32_t hazards) {
    if (hazards == 0u || hazards > allocated_hazards)
      throw std::invalid_argument(
          "active hazard batch exceeds its allocated capacity");
    if (options.hazards != hazards)
      invalidate_sparse_crt_macro_sieve_cache();
    options.hazards = hazards;
    selected_hazards = std::max<uint32_t>(
        1u,
        static_cast<uint32_t>(std::ceil(
            static_cast<double>(hazards) *
            options.select_percent / 100.0)));
  }

  bool supports_certified_endpoint_pair_kernel() const {
    return options.external_crt_range &&
           options.external_crt_certified_endpoint_pairs &&
           bigint_bits == 768u &&
           (threads_per_instance == 4u ||
            threads_per_instance == 8u) &&
           active_fermat_window_bits == 5u &&
           full_width_modulus &&
           !options.force_generic_base_two &&
           (!options.external_crt_anchored_endpoint_fallback ||
            (crt_sparse_rank_queue_enabled &&
             device_sparse_crt_offsets != nullptr &&
             device_sparse_crt_positive_bitmaps != nullptr &&
             device_sparse_crt_actual_test_count != nullptr));
  }

  uint32_t execute_certified_endpoint_pairs(
      uint64_t origin,
      uint32_t right_delta) {
    if (!supports_certified_endpoint_pair_kernel()) {
      throw std::logic_error(
          "certified endpoint-pair CUDA kernel does not support this "
          "arithmetic shape");
    }
    if (right_delta <= 2u || (right_delta & 1u) != 0u ||
        options.hazards == 0u) {
      throw std::invalid_argument(
          "certified endpoint-pair CUDA geometry is invalid");
    }
    const bool anchored_fallback =
        options.external_crt_anchored_endpoint_fallback;
    const bool single_anchor_dynamic_tail = anchored_fallback && []() {
      const char *const value =
          std::getenv("GAPMINER_CRT_SINGLE_ANCHOR_DYNAMIC_TAIL");
      return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    const bool rotating_anchor_dynamic_tail =
        single_anchor_dynamic_tail && []() {
          const char *const value = std::getenv(
              "GAPMINER_CRT_ROTATING_ANCHOR_DYNAMIC_TAIL");
          return value != nullptr && std::strcmp(value, "1") == 0;
        }();
    const bool single_anchor_direct_trunk =
        single_anchor_dynamic_tail && []() {
          const char *const value =
              std::getenv("GAPMINER_CRT_SINGLE_ANCHOR_DIRECT_TRUNK");
          return value != nullptr && std::strcmp(value, "1") == 0;
        }();
    const bool endpoint_first_repair =
        anchored_fallback && !single_anchor_dynamic_tail && []() {
      const char *const value =
          std::getenv("GAPMINER_CRT_ENDPOINT_FIRST_REPAIR");
      return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    const bool endpoint_first_trace = endpoint_first_repair && []() {
      const char *const value =
          std::getenv("GAPMINER_CRT_ENDPOINT_FIRST_TRACE");
      return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    const auto trace_endpoint_first = [&](const char *stage) {
      if (endpoint_first_trace) {
        std::cerr << "ENDPOINT_FIRST_TRACE stage=" << stage
                  << " hazards=" << options.hazards << std::endl;
      }
    };
    /*
     * Gapcoin gaps above two are even.  PoWCore therefore admits the even
     * endpoint immediately below an odd target_size (2k+1 -> 2k); the host
     * CrtCandidatePlanBuilder uses the same consensus boundary.  Keeping the
     * raw odd target here both excluded the final qualified CRT rank and
     * misclassified a valid endpoint at distance 2k as an interior blocker.
     */
    const uint32_t dynamic_tail_target_delta =
        minimum_gap_for_target & ~UINT32_C(1);
    if (anchored_fallback &&
        (sparse_crt_offsets.size() < 2u ||
         sparse_crt_offsets.front() != 0u ||
         (!single_anchor_dynamic_tail &&
          sparse_crt_offsets.back() != right_delta))) {
      throw std::logic_error(
          "anchored endpoint fallback lost its complete sparse CRT domain");
    }
    if (rotating_anchor_dynamic_tail &&
        (sparse_crt_offsets.size() < kOccZeroRankCount ||
         sparse_crt_offsets.front() != 0u ||
         dynamic_tail_target_delta <= 2u ||
         window_size <= dynamic_tail_target_delta ||
         sparse_crt_offsets[kOccZeroRankCount - 1u] >
             window_size - dynamic_tail_target_delta - 1u)) {
      std::ostringstream detail;
      detail << "rotating dynamic tail lost its qualified 761-rank coverage"
             << " ranks=" << sparse_crt_offsets.size()
             << " first="
             << (sparse_crt_offsets.empty()
                     ? UINT32_MAX
                     : sparse_crt_offsets.front())
             << " rank760="
             << (sparse_crt_offsets.size() < kOccZeroRankCount
                     ? UINT32_MAX
                     : sparse_crt_offsets[kOccZeroRankCount - 1u])
             << " window=" << window_size
             << " raw_target=" << minimum_gap_for_target
             << " even_target=" << dynamic_tail_target_delta;
      throw std::logic_error(detail.str());
    }
    const uint32_t pair_word_count =
        (options.hazards + 31u) / 32u;
    if (pair_word_count > options.hazards + 1u) {
      throw std::logic_error(
          "certified endpoint-pair bitmap exceeds scratch capacity");
    }

    pacer_abi_row_decisions_ready = false;
    last_input_count_d2h_wall_seconds = 0.0;
    last_native_output_d2h_wall_seconds = 0.0;
    host_candidate_count = 0u;
    host_certified_endpoint_left_positive_rows = 0u;
    host_certified_endpoint_pair_words.assign(pair_word_count, 0u);
    trace_endpoint_first("begin");

    CUDA_CHECK(cudaEventRecord(event_start));
    CUDA_CHECK(cudaMemset(device_positive_count, 0, sizeof(uint32_t)));
    /* Reuse always-allocated compaction scratch only in this disjoint mode. */
    CUDA_CHECK(cudaMemset(
        device_candidate_counts, 0, sizeof(uint32_t)));
    uint32_t *const pair_positive_words = anchored_fallback
        ? device_sparse_crt_positive_bitmaps
        : device_candidate_offsets;
    CUDA_CHECK(cudaMemset(
        pair_positive_words,
        0,
        static_cast<size_t>(pair_word_count) * sizeof(uint32_t)));
    if (anchored_fallback) {
      CUDA_CHECK(cudaMemset(
          device_sparse_crt_actual_test_count, 0, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(
          device_first_prime_offsets,
          0xff,
          static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
      if (endpoint_first_repair) {
        CUDA_CHECK(cudaMemset(
            device_wave_actual_test_count, 0, sizeof(uint32_t)));
      }
    }
    prepare_batch_base<<<1u, 1u>>>(
        static_cast<const uint32_t *>(device_base),
        static_cast<const uint32_t *>(device_step),
        static_cast<uint32_t *>(device_batch_base),
        bigint_bits / 32u,
        origin);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(event_after_sieve));

    const uint32_t instances_per_block =
        kBlockThreads / threads_per_instance;
    const uint32_t blocks =
        (options.hazards + instances_per_block - 1u) /
        instances_per_block;
    constexpr uint32_t kAnchoredFallbackLanes = 32u;
    const uint64_t fallback_work =
        static_cast<uint64_t>(options.hazards) *
        kAnchoredFallbackLanes;
    if (fallback_work > UINT32_MAX) {
      throw std::runtime_error(
          "anchored endpoint fallback launch geometry overflow");
    }
    const uint32_t fallback_blocks =
        (std::min)(
            UINT32_C(512),
            (static_cast<uint32_t>(fallback_work) +
             instances_per_block - 1u) /
                instances_per_block);
    const uint32_t dynamic_tail_publish_blocks =
        (options.hazards + kBlockThreads - 1u) / kBlockThreads;
    auto *typed_base =
        reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base);
    auto *typed_step =
        reinterpret_cast<cgbn_mem_t<768u> *>(device_step);
    if (anchored_fallback && !endpoint_first_repair &&
        threads_per_instance == 4u) {
      fermat_anchored_endpoint_left_windowed<
          768u, 4u, 5u, true, true, true>
          <<<blocks, kBlockThreads>>>(
              report,
              typed_base,
              typed_step,
              options.hazards,
              device_sparse_crt_offsets,
              origin,
              rotating_anchor_dynamic_tail,
              device_candidate_offsets,
              device_candidate_counts,
              device_sparse_crt_actual_test_count,
              device_positive_count);
      CUDA_CHECK(cudaGetLastError());
      if (single_anchor_direct_trunk) {
        /*
         * The START bitmap is only a speculative router.  The mandatory
         * PoW::valid trunk gate validates START exactly and computes its real
         * next prime, so scanning the same interior here duplicates work and
         * collapses occupancy.  Publish every base-2-positive START instead.
         */
        publish_anchored_dynamic_tail_survivors
            <<<dynamic_tail_publish_blocks, kBlockThreads>>>(
                device_candidate_offsets,
                device_candidate_counts,
                device_first_prime_offsets,
                pair_positive_words);
      } else {
        fermat_anchored_endpoint_interior_windowed<
            768u, 4u, 5u, true, kAnchoredFallbackLanes, true, true>
            <<<fallback_blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_sparse_crt_offsets,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                right_delta,
                dynamic_tail_target_delta,
                origin,
                rotating_anchor_dynamic_tail,
                device_candidate_offsets,
                device_candidate_counts,
                device_first_prime_offsets,
                device_sparse_crt_actual_test_count);
        CUDA_CHECK(cudaGetLastError());
        if (single_anchor_dynamic_tail) {
          publish_anchored_dynamic_tail_survivors
              <<<dynamic_tail_publish_blocks, kBlockThreads>>>(
                  device_candidate_offsets,
                  device_candidate_counts,
                  device_first_prime_offsets,
                  pair_positive_words);
        } else {
          fermat_anchored_endpoint_right_windowed<
              768u, 4u, 5u, true>
              <<<blocks, kBlockThreads>>>(
                  report,
                  typed_base,
                  typed_step,
                  right_delta,
                  device_candidate_offsets,
                  device_candidate_counts,
                  pair_positive_words,
                  device_first_prime_offsets,
                  device_sparse_crt_actual_test_count,
                  device_positive_count);
        }
      }
    } else if (anchored_fallback && !endpoint_first_repair) {
      fermat_anchored_endpoint_left_windowed<
          768u, 8u, 5u, true>
          <<<blocks, kBlockThreads>>>(
              report,
              typed_base,
              typed_step,
              options.hazards,
              device_sparse_crt_offsets,
              origin,
              rotating_anchor_dynamic_tail,
              device_candidate_offsets,
              device_candidate_counts,
              device_sparse_crt_actual_test_count,
              device_positive_count);
      CUDA_CHECK(cudaGetLastError());
      if (single_anchor_direct_trunk) {
        publish_anchored_dynamic_tail_survivors
            <<<dynamic_tail_publish_blocks, kBlockThreads>>>(
                device_candidate_offsets,
                device_candidate_counts,
                device_first_prime_offsets,
                pair_positive_words);
      } else {
        fermat_anchored_endpoint_interior_windowed<
            768u, 8u, 5u, true, kAnchoredFallbackLanes>
            <<<fallback_blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_sparse_crt_offsets,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                right_delta,
                dynamic_tail_target_delta,
                origin,
                rotating_anchor_dynamic_tail,
                device_candidate_offsets,
                device_candidate_counts,
                device_first_prime_offsets,
                device_sparse_crt_actual_test_count);
        CUDA_CHECK(cudaGetLastError());
        if (single_anchor_dynamic_tail) {
          publish_anchored_dynamic_tail_survivors
              <<<dynamic_tail_publish_blocks, kBlockThreads>>>(
                  device_candidate_offsets,
                  device_candidate_counts,
                  device_first_prime_offsets,
                  pair_positive_words);
        } else {
          fermat_anchored_endpoint_right_windowed<
              768u, 8u, 5u, true>
              <<<blocks, kBlockThreads>>>(
                  report,
                  typed_base,
                  typed_step,
                  right_delta,
                  device_candidate_offsets,
                  device_candidate_counts,
                  pair_positive_words,
                  device_first_prime_offsets,
                  device_sparse_crt_actual_test_count,
                  device_positive_count);
        }
      }
    } else if (threads_per_instance == 4u) {
      /*
       * Endpoint-first repair tests both anchors at full occupancy, compacts
       * only the double-positive rows, and scans the complete sparse interior
       * for that rare queue.  Base-2 interior positives are classified in one
       * pinned batch; only pseudoprime rows resume later sparse offsets.  No
       * ordinary row reaches the host next-prime boundary.
       */
      fermat_certified_endpoint_pairs_windowed<
          768u, 4u, 5u, true>
          <<<blocks, kBlockThreads>>>(
              report,
              typed_base,
              typed_step,
              options.hazards,
              right_delta,
              pair_positive_words,
              device_candidate_offsets,
              device_candidate_counts,
              device_sparse_crt_actual_test_count,
              device_positive_count);
      CUDA_CHECK(cudaGetLastError());
      fermat_anchored_endpoint_interior_windowed<
          768u, 4u, 5u, true, kAnchoredFallbackLanes>
          <<<fallback_blocks, kBlockThreads>>>(
              report,
              typed_base,
              typed_step,
              device_sparse_crt_offsets,
              static_cast<uint32_t>(sparse_crt_offsets.size()),
              right_delta,
              dynamic_tail_target_delta,
              origin,
              false,
              device_candidate_offsets,
              device_sparse_crt_actual_test_count,
              device_first_prime_offsets,
              device_wave_actual_test_count);
    } else {
      fermat_certified_endpoint_pairs_windowed<
          768u, 8u, 5u, true>
          <<<blocks, kBlockThreads>>>(
              report,
              typed_base,
              typed_step,
              options.hazards,
              right_delta,
              pair_positive_words,
              device_candidate_offsets,
              device_candidate_counts,
              device_sparse_crt_actual_test_count,
              device_positive_count);
      CUDA_CHECK(cudaGetLastError());
      fermat_anchored_endpoint_interior_windowed<
          768u, 8u, 5u, true, kAnchoredFallbackLanes>
          <<<fallback_blocks, kBlockThreads>>>(
              report,
              typed_base,
              typed_step,
              device_sparse_crt_offsets,
              static_cast<uint32_t>(sparse_crt_offsets.size()),
              right_delta,
              dynamic_tail_target_delta,
              origin,
              false,
              device_candidate_offsets,
              device_sparse_crt_actual_test_count,
              device_first_prime_offsets,
              device_wave_actual_test_count);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(event_after_fermat));
    trace_endpoint_first("kernels_queued");

    const auto output_started = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(
        &host_certified_endpoint_left_positive_rows,
        device_candidate_counts,
        sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &host_positive_count,
        device_positive_count,
        sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        host_certified_endpoint_pair_words.data(),
        pair_positive_words,
        static_cast<size_t>(pair_word_count) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    trace_endpoint_first("primary_outputs_copied");
    uint32_t actual_tests = single_anchor_direct_trunk
        ? options.hazards
        : options.hazards + host_certified_endpoint_left_positive_rows;
    if (anchored_fallback && !endpoint_first_repair &&
        !single_anchor_direct_trunk) {
      CUDA_CHECK(cudaMemcpy(
          &actual_tests,
          device_sparse_crt_actual_test_count,
          sizeof(actual_tests),
          cudaMemcpyDeviceToHost));
      if (actual_tests < options.hazards) {
        throw std::runtime_error(
            "anchored endpoint fallback under-counted physical tests");
      }

      std::vector<uint32_t> interior_positive_offsets(
          options.hazards, UINT32_MAX);
      CUDA_CHECK(cudaMemcpy(
          interior_positive_offsets.data(),
          device_first_prime_offsets,
          static_cast<size_t>(options.hazards) * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      /*
       * A base-2 positive is only a possible blocker.  The former code
       * confirmed each one synchronously with mpz_probab_prime_p(...,25),
       * serialising the sparse CUDA queue on the host.  Prepare every first
       * positive once, classify the whole wave with the pinned GMP-6.3 CUDA
       * predicate, and retain the canonical host predicate as a per-item
       * fail-open fallback.  Only the exceptionally rare base-2
       * pseudoprimes continue into the later sparse offsets on the host.
       */
      std::vector<uint32_t> first_positive_rows;
      std::vector<std::unique_ptr<ScopedMpz>>
          first_positive_candidates;
      std::vector<mpz_srcptr> first_positive_inputs;
      first_positive_rows.reserve(
          host_certified_endpoint_left_positive_rows);
      first_positive_candidates.reserve(
          host_certified_endpoint_left_positive_rows);
      first_positive_inputs.reserve(
          host_certified_endpoint_left_positive_rows);

      ScopedMpz hazard;
      ScopedMpz row_base;
      ScopedMpz exponent;
      ScopedMpz residue;
      ScopedMpz expected;
      for (uint32_t row = 0u; row < options.hazards; ++row) {
        const uint32_t first_positive = interior_positive_offsets[row];
        if (first_positive == UINT32_MAX)
          continue;
        const uint64_t hazard_index = origin + row;
        mpz_import(
            hazard.value,
            1u,
            -1,
            sizeof(hazard_index),
            0,
            0,
            &hazard_index);
        mpz_mul(row_base.value, hazard.value, step_big);
        mpz_add(row_base.value, row_base.value, base);
        first_positive_candidates.emplace_back(
            std::make_unique<ScopedMpz>());
        mpz_add_ui(
            first_positive_candidates.back()->value,
            row_base.value,
            first_positive);
        first_positive_rows.push_back(row);
        first_positive_inputs.push_back(
            first_positive_candidates.back()->value);
        ++actual_tests;
      }

      std::vector<Gmp630PrpClassification> first_classifications;
      bool cuda_classification_available = true;
      try {
        first_classifications =
            classify_gmp630_candidates(first_positive_inputs);
      } catch (...) {
        cuda_classification_available = false;
      }
      if (first_classifications.size() !=
          first_positive_inputs.size()) {
        cuda_classification_available = false;
      }

      ScopedMpz candidate;
      for (size_t candidate_index = 0u;
           candidate_index < first_positive_rows.size();
           ++candidate_index) {
        const uint32_t row = first_positive_rows[candidate_index];
        const uint32_t first_positive = interior_positive_offsets[row];
        bool first_is_exact_blocker = false;
        bool first_is_exact_composite = false;
        if (cuda_classification_available) {
          const Gmp630PrpClassification &classification =
              first_classifications[candidate_index];
          if (classification.source_index == candidate_index &&
              classification.verdict ==
                  Gmp630PrpVerdict::Gmp630Probable) {
            first_is_exact_blocker = true;
          } else if (classification.source_index == candidate_index &&
                     classification.verdict ==
                         Gmp630PrpVerdict::Composite) {
            first_is_exact_composite = true;
          }
        }
        if (!first_is_exact_blocker && !first_is_exact_composite) {
          /* Unknown, malformed or arithmetic-error items remain exact. */
          ++actual_tests;
          first_is_exact_blocker =
              mpz_probab_prime_p(
                  first_positive_candidates[candidate_index]->value,
                  25) != 0;
          first_is_exact_composite = !first_is_exact_blocker;
        }
        if (first_is_exact_blocker)
          continue;

        const uint64_t hazard_index = origin + row;
        mpz_import(
            hazard.value,
            1u,
            -1,
            sizeof(hazard_index),
            0,
            0,
            &hazard_index);
        mpz_mul(row_base.value, hazard.value, step_big);
        mpz_add(row_base.value, row_base.value, base);

        bool exact_interior_blocker = false;
        for (uint32_t offset : sparse_crt_offsets) {
          if (offset <= first_positive || offset >= right_delta)
            continue;
          mpz_add_ui(candidate.value, row_base.value, offset);
          ++actual_tests;
          if (mpz_probab_prime_p(candidate.value, 25) != 0) {
            exact_interior_blocker = true;
            break;
          }
        }
        if (exact_interior_blocker)
          continue;

        if (single_anchor_dynamic_tail) {
          host_certified_endpoint_pair_words[row >> 5u] |=
              UINT32_C(1) << (row & 31u);
          continue;
        }

        mpz_add_ui(candidate.value, row_base.value, right_delta);
        ++actual_tests;
        if (gmp_base_two_euler_jacobi(
                candidate.value,
                exponent.value,
                residue.value,
                expected.value)) {
          ++host_positive_count;
          host_certified_endpoint_pair_words[row >> 5u] |=
              UINT32_C(1) << (row & 31u);
        }
      }
    }
    if (endpoint_first_repair) {
      uint32_t endpoint_pair_count = 0u;
      uint32_t interior_base_two_tests = 0u;
      CUDA_CHECK(cudaMemcpy(
          &endpoint_pair_count,
          device_sparse_crt_actual_test_count,
          sizeof(endpoint_pair_count),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &interior_base_two_tests,
          device_wave_actual_test_count,
          sizeof(interior_base_two_tests),
          cudaMemcpyDeviceToHost));
      if (endpoint_first_trace) {
        std::cerr << "ENDPOINT_FIRST_TRACE stage=repair_counts"
                  << " hazards=" << options.hazards
                  << " left="
                  << host_certified_endpoint_left_positive_rows
                  << " pairs=" << endpoint_pair_count
                  << " interior_tests=" << interior_base_two_tests
                  << std::endl;
      }
      if (endpoint_pair_count >
          host_certified_endpoint_left_positive_rows) {
        throw std::runtime_error(
            "endpoint-first pair queue exceeds its left-positive parent");
      }
      uint32_t bitmap_pair_count = 0u;
      for (uint32_t word : host_certified_endpoint_pair_words) {
        while (word != 0u) {
          word &= word - 1u;
          ++bitmap_pair_count;
        }
      }
      if (bitmap_pair_count != endpoint_pair_count) {
        throw std::runtime_error(
            "endpoint-first pair queue/bitmap conservation failed");
      }
      if (interior_base_two_tests >
          endpoint_pair_count *
              static_cast<uint32_t>(sparse_crt_offsets.size())) {
        throw std::runtime_error(
            "endpoint-first interior work exceeds its sparse domain");
      }
      if (actual_tests > UINT32_MAX - interior_base_two_tests) {
        throw std::overflow_error(
            "endpoint-first physical test count overflow");
      }
      actual_tests += interior_base_two_tests;

      std::vector<uint32_t> interior_positive_offsets(
          options.hazards, UINT32_MAX);
      CUDA_CHECK(cudaMemcpy(
          interior_positive_offsets.data(),
          device_first_prime_offsets,
          static_cast<size_t>(options.hazards) * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));

      std::vector<uint32_t> first_positive_rows;
      std::vector<std::unique_ptr<ScopedMpz>> first_positive_candidates;
      std::vector<mpz_srcptr> first_positive_inputs;
      first_positive_rows.reserve(endpoint_pair_count);
      first_positive_candidates.reserve(endpoint_pair_count);
      first_positive_inputs.reserve(endpoint_pair_count);
      ScopedMpz hazard;
      ScopedMpz row_base;
      for (uint32_t row = 0u; row < options.hazards; ++row) {
        const uint32_t bit = UINT32_C(1) << (row & 31u);
        if ((host_certified_endpoint_pair_words[row >> 5u] & bit) == 0u)
          continue;
        const uint32_t first_positive = interior_positive_offsets[row];
        if (first_positive == UINT32_MAX)
          continue;
        if (first_positive == 0u || first_positive >= right_delta) {
          throw std::runtime_error(
              "endpoint-first interior witness escaped the open interval");
        }
        const uint64_t hazard_index = origin + row;
        mpz_import(
            hazard.value, 1u, -1, sizeof(hazard_index), 0, 0,
            &hazard_index);
        mpz_mul(row_base.value, hazard.value, step_big);
        mpz_add(row_base.value, row_base.value, base);
        first_positive_candidates.emplace_back(
            std::make_unique<ScopedMpz>());
        mpz_add_ui(
            first_positive_candidates.back()->value,
            row_base.value,
            first_positive);
        first_positive_rows.push_back(row);
        first_positive_inputs.push_back(
            first_positive_candidates.back()->value);
      }

      std::vector<Gmp630PrpClassification> first_classifications;
      bool cuda_classification_available = true;
      if (endpoint_first_trace) {
        std::cerr << "ENDPOINT_FIRST_TRACE stage=classify_begin"
                  << " candidates=" << first_positive_inputs.size()
                  << std::endl;
      }
      try {
        first_classifications =
            classify_gmp630_candidates(first_positive_inputs);
      } catch (...) {
        cuda_classification_available = false;
      }
      trace_endpoint_first("classify_end");
      if (first_classifications.size() != first_positive_inputs.size())
        cuda_classification_available = false;

      ScopedMpz candidate;
      ScopedMpz exponent;
      ScopedMpz residue;
      ScopedMpz expected;
      for (size_t candidate_index = 0u;
           candidate_index < first_positive_rows.size();
           ++candidate_index) {
        const uint32_t row = first_positive_rows[candidate_index];
        const uint32_t first_positive = interior_positive_offsets[row];
        bool exact_blocker = false;
        bool exact_composite = false;
        if (cuda_classification_available) {
          const Gmp630PrpClassification &classification =
              first_classifications[candidate_index];
          if (classification.source_index == candidate_index &&
              classification.verdict ==
                  Gmp630PrpVerdict::Gmp630Probable) {
            exact_blocker = true;
          } else if (classification.source_index == candidate_index &&
                     classification.verdict ==
                         Gmp630PrpVerdict::Composite) {
            exact_composite = true;
          }
        }
        if (!exact_blocker && !exact_composite) {
          ++actual_tests;
          exact_blocker =
              mpz_probab_prime_p(
                  first_positive_candidates[candidate_index]->value,
                  25) != 0;
          exact_composite = !exact_blocker;
        }

        if (!exact_blocker) {
          const uint64_t hazard_index = origin + row;
          mpz_import(
              hazard.value, 1u, -1, sizeof(hazard_index), 0, 0,
              &hazard_index);
          mpz_mul(row_base.value, hazard.value, step_big);
          mpz_add(row_base.value, row_base.value, base);
          for (uint32_t offset : sparse_crt_offsets) {
            if (offset <= first_positive || offset >= right_delta)
              continue;
            mpz_add_ui(candidate.value, row_base.value, offset);
            ++actual_tests;
            if (!gmp_base_two_euler_jacobi(
                    candidate.value,
                    exponent.value,
                    residue.value,
                    expected.value)) {
              continue;
            }
            ++actual_tests;
            if (mpz_probab_prime_p(candidate.value, 25) != 0) {
              exact_blocker = true;
              break;
            }
          }
        }
        if (exact_blocker) {
          host_certified_endpoint_pair_words[row >> 5u] &=
              ~(UINT32_C(1) << (row & 31u));
        }
      }
    }
    last_native_output_d2h_wall_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - output_started).count();

    const uint32_t used_last_bits = options.hazards & 31u;
    if (used_last_bits != 0u) {
      const uint32_t valid_mask =
          (UINT32_C(1) << used_last_bits) - 1u;
      if ((host_certified_endpoint_pair_words.back() & ~valid_mask) != 0u) {
        throw std::runtime_error(
            "certified endpoint-pair CUDA bitmap has non-zero unused bits");
      }
    }
    uint32_t pair_positive_rows = 0u;
    for (uint32_t word : host_certified_endpoint_pair_words) {
      while (word != 0u) {
        word &= word - 1u;
        ++pair_positive_rows;
      }
    }
    const uint32_t expected_positive_count =
        single_anchor_dynamic_tail
            ? host_certified_endpoint_left_positive_rows
            : host_certified_endpoint_left_positive_rows +
                  pair_positive_rows;
    if (endpoint_first_repair)
      host_positive_count = expected_positive_count;
    if (host_certified_endpoint_left_positive_rows > options.hazards ||
        pair_positive_rows >
            host_certified_endpoint_left_positive_rows ||
        host_positive_count != expected_positive_count) {
      throw std::runtime_error(
          "certified endpoint-pair CUDA count/bitmap integrity mismatch");
    }
    trace_endpoint_first("complete");

    float sieve_milliseconds = 0.0f;
    float fermat_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &sieve_milliseconds, event_start, event_after_sieve));
    CUDA_CHECK(cudaEventElapsedTime(
        &fermat_milliseconds,
        event_after_sieve,
        event_after_fermat));
    last_sieve_gpu_seconds =
        static_cast<double>(sieve_milliseconds) / 1000.0;
    last_fermat_gpu_seconds =
        static_cast<double>(fermat_milliseconds) / 1000.0;
    return actual_tests;
  }

  void initialize_sparse_crt_domain() {
    if (!options.external_crt_range || mpz_sgn(step_big) <= 0)
      throw std::invalid_argument(
          "sparse CRT rank queue requires an external positive row step");

    mpz_t certified_prefix;
    mpz_init_set_ui(certified_prefix, 1u);
    sparse_crt_dividing_prime_count = 0u;
    while (sparse_crt_dividing_prime_count < active_sieve_primes) {
      const uint32_t prime = primes[sparse_crt_dividing_prime_count];
      if (mpz_divisible_ui_p(step_big, prime) == 0)
        break;
      mpz_mul_ui(certified_prefix, certified_prefix, prime);
      ++sparse_crt_dividing_prime_count;
    }
    const bool exact_prefix =
        sparse_crt_dividing_prime_count != 0u &&
        mpz_cmp(certified_prefix, step_big) == 0;
    mpz_clear(certified_prefix);
    if (!exact_prefix) {
      throw std::invalid_argument(
          "sparse CRT rank queue requires a certified prime-prefix row step");
    }
    if (sparse_crt_dividing_prime_count >= active_sieve_primes) {
      throw std::invalid_argument(
          "sparse CRT rank queue has no post-CRT sieve primes");
    }

    sparse_crt_base_residues.resize(
        sparse_crt_dividing_prime_count, 0u);
    for (uint32_t index = 0u;
         index < sparse_crt_dividing_prime_count;
         ++index) {
      sparse_crt_base_residues[index] = static_cast<uint32_t>(
          mpz_fdiv_ui(base, primes[index]));
    }

    sparse_crt_offsets.clear();
    mithril_qualified_sieve_shapes.clear();
    mithril_last_periodic_group = UINT64_MAX;
    sparse_crt_rank_by_offset.assign(
        window_size, kInvalidSparseCrtRank);
    for (uint32_t offset = 0u; offset < window_size; ++offset) {
      bool admissible = true;
      for (uint32_t index = 0u;
           index < sparse_crt_dividing_prime_count;
           ++index) {
        const uint32_t prime = primes[index];
        if ((sparse_crt_base_residues[index] + offset % prime) %
                prime ==
            0u) {
          admissible = false;
          break;
        }
      }
      if (!admissible)
        continue;
      const uint32_t rank =
          static_cast<uint32_t>(sparse_crt_offsets.size());
      sparse_crt_rank_by_offset[offset] = rank;
      sparse_crt_offsets.push_back(offset);
    }
    if (sparse_crt_offsets.empty()) {
      throw std::runtime_error(
          "certified sparse CRT quotient domain is empty");
    }
    if (crt_pacer_probe_count != 0u) {
      if (window_size != kOccZeroWindowSize ||
          sparse_crt_offsets.size() != kOccZeroRankCount) {
        throw std::invalid_argument(
            "CRT PACER model is qualified only for the S512 761-rank domain");
      }
      std::stable_sort(
          sparse_crt_offsets.begin(),
          sparse_crt_offsets.end(),
          [](uint32_t left, uint32_t right) {
            const uint32_t left_bin = left / kPacerOffsetBinWidth;
            const uint32_t right_bin = right / kPacerOffsetBinWidth;
            const uint8_t left_priority =
                kPacerOffsetBinPriority[left_bin];
            const uint8_t right_priority =
                kPacerOffsetBinPriority[right_bin];
            return left_priority != right_priority
                       ? left_priority < right_priority
                       : left < right;
          });
      std::fill(
          sparse_crt_rank_by_offset.begin(),
          sparse_crt_rank_by_offset.end(),
          kInvalidSparseCrtRank);
      for (uint32_t rank = 0u;
           rank < sparse_crt_offsets.size();
           ++rank) {
        sparse_crt_rank_by_offset[sparse_crt_offsets[rank]] = rank;
      }
    }
    sparse_crt_bitmap_words =
        (static_cast<uint32_t>(sparse_crt_offsets.size()) + 31u) / 32u;
  }

  void initialize_sparse_crt_occ_zero() {
    if (occ_zero_artifact_path.empty())
      return;
    try {
      if (active_sieve_primes != kOccZeroPrimeCount ||
          sparse_crt_dividing_prime_count != kOccZeroCrtPrimeCount ||
          sparse_crt_offsets.size() != kOccZeroRankCount ||
          window_size != kOccZeroWindowSize ||
          primes.size() < kOccZeroPrimeCount ||
          primes[kOccZeroPrimeCount - 1u] != kOccZeroLastPrime ||
          active_sieve_core != "combined") {
        std::ostringstream scope;
        scope << "unsupported OCC-zero runtime scope"
              << " active_primes=" << active_sieve_primes
              << " crt_primes=" << sparse_crt_dividing_prime_count
              << " ranks=" << sparse_crt_offsets.size()
              << " window=" << window_size
              << " prime_table=" << primes.size()
              << " last_prime="
              << (primes.size() >= kOccZeroPrimeCount
                      ? primes[kOccZeroPrimeCount - 1u]
                      : 0u)
              << " sieve_core=" << active_sieve_core;
        throw std::runtime_error(scope.str());
      }

      std::ifstream input(
          occ_zero_artifact_path.c_str(),
          std::ios::in | std::ios::binary);
      if (!input)
        throw std::runtime_error("cannot open OCC-zero artifact");
      auto read_u32 = [&]() {
        unsigned char bytes[4]{};
        input.read(reinterpret_cast<char *>(bytes), sizeof(bytes));
        if (!input)
          throw std::runtime_error("truncated OCC-zero artifact");
        return static_cast<uint32_t>(bytes[0]) |
               (static_cast<uint32_t>(bytes[1]) << 8u) |
               (static_cast<uint32_t>(bytes[2]) << 16u) |
               (static_cast<uint32_t>(bytes[3]) << 24u);
      };
      auto fnv_u32 = [](uint64_t hash, uint32_t value) {
        for (uint32_t shift = 0u; shift < 32u; shift += 8u) {
          hash ^= static_cast<unsigned char>(value >> shift);
          hash *= UINT64_C(1099511628211);
        }
        return hash;
      };

      char magic[8]{};
      input.read(magic, sizeof(magic));
      if (!input || std::memcmp(magic, "E03DOZ02", 8u) != 0)
        throw std::runtime_error("bad OCC-zero artifact magic");
      const uint32_t version = read_u32();
      const uint32_t prime_count = read_u32();
      const uint32_t tail_first = read_u32();
      const uint32_t crt_prime_count = read_u32();
      const uint32_t rank_count = read_u32();
      const uint32_t scan_end = read_u32();
      const uint32_t drop_count = read_u32();
      const uint32_t marking_kept_count = read_u32();
      const uint32_t last_prime = read_u32();
      if (version != 2u || prime_count != kOccZeroPrimeCount ||
          tail_first != kOccZeroTailFirst ||
          crt_prime_count != kOccZeroCrtPrimeCount ||
          rank_count != kOccZeroRankCount ||
          scan_end != kOccZeroScanEnd ||
          last_prime != kOccZeroLastPrime ||
          drop_count == 0u ||
          marking_kept_count !=
              kOccZeroPrimeCount - kOccZeroCrtPrimeCount - drop_count) {
        throw std::runtime_error("bad OCC-zero artifact header");
      }

      std::vector<uint32_t> drop_indices;
      drop_indices.reserve(drop_count);
      std::unordered_map<uint32_t, bool> zero_by_divisor;
      uint64_t payload_fnv = UINT64_C(14695981039346656037);
      uint32_t previous = kOccZeroTailFirst - 1u;
      for (uint32_t record = 0u; record < drop_count; ++record) {
        const uint32_t prime_index = read_u32();
        const uint32_t divisor = read_u32();
        payload_fnv = fnv_u32(payload_fnv, prime_index);
        payload_fnv = fnv_u32(payload_fnv, divisor);
        if (prime_index <= previous || prime_index < kOccZeroTailFirst ||
            prime_index >= kOccZeroPrimeCount || divisor <= 1u ||
            (divisor & 1u) == 0u ||
            divisor > UINT32_MAX / 2u ||
            (primes[prime_index] - 1u) % divisor != 0u) {
          throw std::runtime_error("bad OCC-zero artifact record");
        }
        uint32_t remaining = divisor;
        for (uint32_t index = 1u;
             index < kOccZeroCrtPrimeCount;
             ++index) {
          const uint32_t factor = primes[index];
          if (remaining % factor != 0u)
            continue;
          remaining /= factor;
          if (remaining % factor == 0u)
            throw std::runtime_error("non-squarefree OCC-zero divisor");
        }
        if (remaining != 1u)
          throw std::runtime_error("foreign OCC-zero divisor factor");

        auto cached = zero_by_divisor.find(divisor);
        if (cached == zero_by_divisor.end()) {
          const uint32_t modulus = 2u * divisor;
          const uint32_t base_residue = static_cast<uint32_t>(
              mpz_fdiv_ui(base, modulus));
          bool zero = true;
          for (const uint32_t offset : sparse_crt_offsets) {
            if ((static_cast<uint64_t>(base_residue) + offset) %
                    modulus ==
                1u) {
              zero = false;
              break;
            }
          }
          cached = zero_by_divisor.emplace(divisor, zero).first;
        }
        if (!cached->second)
          throw std::runtime_error("false OCC-zero divisor certificate");
        drop_indices.push_back(prime_index);
        previous = prime_index;
      }
      if (input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("trailing OCC-zero artifact bytes");
      if (!occ_zero_payload_is_allowlisted(payload_fnv))
        throw std::runtime_error("OCC-zero artifact checksum mismatch");

      occ_zero_indices.clear();
      occ_zero_primes.clear();
      occ_zero_drop_indices = drop_indices;
      occ_zero_drop_primes.clear();
      occ_zero_drop_primes.reserve(drop_indices.size());
      for (const uint32_t index : drop_indices)
        occ_zero_drop_primes.push_back(primes[index]);
      occ_zero_indices.reserve(marking_kept_count);
      occ_zero_primes.reserve(marking_kept_count);
      std::size_t drop_cursor = 0u;
      for (uint32_t index = kOccZeroCrtPrimeCount;
           index < kOccZeroPrimeCount;
           ++index) {
        if (drop_cursor < drop_indices.size() &&
            drop_indices[drop_cursor] == index) {
          ++drop_cursor;
          continue;
        }
        occ_zero_indices.push_back(index);
        occ_zero_primes.push_back(primes[index]);
      }
      if (drop_cursor != drop_indices.size() ||
          occ_zero_indices.size() != marking_kept_count)
        throw std::runtime_error("OCC-zero complement mismatch");
      occ_zero_small_count = static_cast<uint32_t>(
          std::lower_bound(
              occ_zero_primes.begin(),
              occ_zero_primes.end(),
              window_size + 1u) -
          occ_zero_primes.begin());
      occ_zero_drop_count = drop_count;
      crt_sparse_occ_zero_enabled = true;
      crt_sparse_occ_zero_repair_enabled =
          crt_sparse_occ_zero_repair_requested;
      std::cout << "CRT_OCC_ZERO enabled=1 dropped="
                << occ_zero_drop_count
                << " kept=" << occ_zero_indices.size()
                << " small=" << occ_zero_small_count
                << " payload_fnv=" << payload_fnv << '\n';
    } catch (const std::exception &error) {
      crt_sparse_occ_zero_enabled = false;
      crt_sparse_occ_zero_repair_enabled = false;
      occ_zero_indices.clear();
      occ_zero_primes.clear();
      occ_zero_drop_indices.clear();
      occ_zero_drop_primes.clear();
      occ_zero_small_count = 0u;
      occ_zero_drop_count = 0u;
      std::cerr << "CRT_OCC_ZERO enabled=0 fallback="
                << error.what() << '\n';
    }
  }

  /*
   * A new GBT generation changes the authenticated integer base, but not the
   * CUDA program, prime table, CRT step, bitmap geometry or allocations.
   * Reconstructing the entire Pipeline and rerunning the million-prime cold
   * oracle for every template consumed most of the observed wall time.  This
   * rebind updates only the state that is mathematically base-dependent.
   *
   * The reciprocal residue kernel was differentially certified when the
   * Pipeline was constructed.  A small exact GMP canary is still checked on
   * every rebind so a bad copy, launch or representation change fails closed
   * before any row can be reported EMPTY.
   */
  void rebind_external_crt_range(
      mpz_srcptr rebound_base,
      mpz_srcptr rebound_raw_base,
      uint64_t rebound_hazard_space,
      uint64_t rebound_exact_target) {
    if (!options.external_crt_range || rebound_hazard_space == 0u)
      throw std::invalid_argument("invalid external CRT range rebind");
    if (options.hazards > rebound_hazard_space)
      throw std::invalid_argument(
          "external CRT range rebind is shorter than the active batch");
    if (mpz_sgn(rebound_base) <= 0 ||
        mpz_sizeinbase(rebound_base, 2) > bigint_bits) {
      throw std::invalid_argument(
          "external CRT range rebind exceeds its CGBN width");
    }
#if GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
    if (mpz_sizeinbase(rebound_base, 2) != kWizzQualifiedBits) {
      throw std::invalid_argument(
          "WIZZ single-shift rebind requires its full-width base");
    }
#endif
    if (crt_sparse_rank_queue_enabled) {
      if (sparse_crt_base_residues.size() !=
          sparse_crt_dividing_prime_count) {
        throw std::runtime_error(
            "sparse CRT quotient certificate is incomplete");
      }
      for (uint32_t index = 0u;
           index < sparse_crt_dividing_prime_count;
           ++index) {
        const uint32_t rebound_residue = static_cast<uint32_t>(
            mpz_fdiv_ui(rebound_base, primes[index]));
        if (rebound_residue != sparse_crt_base_residues[index]) {
          throw std::invalid_argument(
              "external CRT rebind changed the certified quotient domain");
        }
      }
    }

    ScopedMpz rebind_delta;
    ScopedMpz rebind_quotient;
    ScopedMpz rebind_remainder;
    ScopedMpz rebind_quotient_magnitude;
    mpz_sub(rebind_delta.value, rebound_base, base);
    mpz_tdiv_qr(
        rebind_quotient.value,
        rebind_remainder.value,
        rebind_delta.value,
        step_big);
    const char *const incremental_rebind_value =
        std::getenv("GAPMINER_CRT_INCREMENTAL_REBIND");
    if (incremental_rebind_value != nullptr &&
        std::strcmp(incremental_rebind_value, "0") != 0 &&
        std::strcmp(incremental_rebind_value, "1") != 0) {
      throw std::invalid_argument(
          "CRT incremental rebind must be exactly 0 or 1");
    }
    const bool incremental_rebind_enabled =
        incremental_rebind_value == nullptr ||
        std::strcmp(incremental_rebind_value, "1") == 0;
    const bool incremental_residues =
        incremental_rebind_enabled &&
        mpz_sgn(rebind_remainder.value) == 0 &&
        mpz_sizeinbase(rebind_quotient.value, 2u) <= bigint_bits;
    const bool quotient_is_negative =
        mpz_sgn(rebind_quotient.value) < 0;
    mpz_abs(
        rebind_quotient_magnitude.value,
        rebind_quotient.value);
    const uint32_t quotient_word_count = incremental_residues
        ? static_cast<uint32_t>((std::max)(
              std::size_t{1u},
              (mpz_sizeinbase(rebind_quotient_magnitude.value, 2u) + 31u) /
                  32u))
        : 0u;
    std::vector<uint32_t> quotient_words;
    if (incremental_residues) {
      quotient_words = export_words(
          rebind_quotient_magnitude.value,
          bigint_bits / 32u);
    }

    advance_sparse_crt_binding_epoch();

    mpz_set(base, rebound_base);
    hazard_space = rebound_hazard_space;
    options.external_hazard_space = rebound_hazard_space;
    target_merit_encoded = rebound_exact_target;
    options.exact_target_override = rebound_exact_target;
    options.target_merit = std::ldexp(
        static_cast<double>(rebound_exact_target), -48);

    const uint64_t exact_minimum_gap =
        exact_gapcoin_target_size(
            rebound_raw_base, target_merit_encoded);
    if (exact_minimum_gap >
        std::numeric_limits<uint32_t>::max()) {
      throw std::overflow_error(
          "rebound Gapcoin target size exceeds uint32");
    }
    minimum_gap_for_target =
        static_cast<uint32_t>(exact_minimum_gap);
    compaction_minimum_gap =
        conservative_gap_start_threshold(
            base, target_merit_encoded);

    mpz_set(upper_bound, base);
    mpz_t rebound_space;
    mpz_init(rebound_space);
    mpz_import(rebound_space,
               1u,
               -1,
               sizeof(rebound_hazard_space),
               0,
               0,
               &rebound_hazard_space);
    mpz_addmul(upper_bound, step_big, rebound_space);
    mpz_clear(rebound_space);

    full_width_modulus =
        mpz_sizeinbase(base, 2) == bigint_bits;
    if (threads_per_instance == 4u && bigint_bits > 512u &&
        !full_width_modulus) {
      throw std::invalid_argument(
          "rebound CRT base cannot use the selected TPI4 lowering");
    }

    const std::vector<uint32_t> base_words =
        export_words(base, bigint_bits / 32u);
    options.external_base_words_le = base_words;
    CUDA_CHECK(cudaMemcpy(
        device_base,
        base_words.data(),
        bigint_bits / 8u,
        cudaMemcpyHostToDevice));

    last_rebind_incremental_residues = incremental_residues;
    last_rebind_quotient_words = quotient_word_count;
    if (incremental_residues) {
      CUDA_CHECK(cudaMemcpy(
          device_rebind_quotient,
          quotient_words.data(),
          static_cast<size_t>(quotient_word_count) * sizeof(uint32_t),
          cudaMemcpyHostToDevice));
      advance_base_residues_by_step_quotient<<<
          (active_sieve_primes + 255u) / 256u, 256u>>>(
              device_primes,
              active_sieve_primes,
              device_rebind_quotient,
              quotient_word_count,
              quotient_is_negative ? 1u : 0u,
              device_step_residues,
              device_base_residues);
    } else {
      prepare_base_residues_reciprocal<<<
          (active_sieve_primes + 255u) / 256u, 256u>>>(
              device_primes,
              active_sieve_primes,
              static_cast<const uint32_t *>(device_base),
              bigint_bits / 32u,
              device_base_residues);
    }
    CUDA_CHECK(cudaGetLastError());
    if (crt_sparse_occ_zero_enabled) {
      const uint32_t occ_count = static_cast<uint32_t>(
          occ_zero_indices.size());
      if (incremental_residues) {
        advance_base_residues_by_step_quotient<<<
            (occ_count + 255u) / 256u, 256u>>>(
                device_occ_zero_primes,
                occ_count,
                device_rebind_quotient,
                quotient_word_count,
                quotient_is_negative ? 1u : 0u,
                device_occ_zero_step_residues,
                device_occ_zero_base_residues);
      } else {
        prepare_base_residues_reciprocal<<<
            (occ_count + 255u) / 256u, 256u>>>(
                device_occ_zero_primes,
                occ_count,
                static_cast<const uint32_t *>(device_base),
                bigint_bits / 32u,
                device_occ_zero_base_residues);
      }
      CUDA_CHECK(cudaGetLastError());
      if (crt_sparse_occ_zero_repair_enabled) {
        const uint32_t drop_count = static_cast<uint32_t>(
            occ_zero_drop_primes.size());
        if (incremental_residues) {
          advance_base_residues_by_step_quotient<<<
              (drop_count + 255u) / 256u, 256u>>>(
                  device_occ_zero_drop_primes,
                  drop_count,
                  device_rebind_quotient,
                  quotient_word_count,
                  quotient_is_negative ? 1u : 0u,
                  device_occ_zero_drop_step_residues,
                  device_occ_zero_drop_base_residues);
        } else {
          prepare_base_residues_reciprocal<<<
              (drop_count + 255u) / 256u, 256u>>>(
                  device_occ_zero_drop_primes,
                  drop_count,
                  static_cast<const uint32_t *>(device_base),
                  bigint_bits / 32u,
                  device_occ_zero_drop_base_residues);
        }
        CUDA_CHECK(cudaGetLastError());
      }
    }

    constexpr uint32_t kResidueCanaryCount = 32u;
    const uint32_t canary_count =
        std::min<uint32_t>(active_sieve_primes, kResidueCanaryCount);
    std::vector<uint32_t> actual_base_residues(canary_count, 0u);
    CUDA_CHECK(cudaMemcpy(
        actual_base_residues.data(),
        device_base_residues,
        static_cast<size_t>(canary_count) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    for (uint32_t index = 0u; index < canary_count; ++index) {
      const uint32_t expected = static_cast<uint32_t>(
          mpz_fdiv_ui(base, primes[index]));
      if (actual_base_residues[index] != expected) {
        throw std::runtime_error(
            "external CRT range rebind residue canary mismatch");
      }
    }
    if (device_sparse_tail_calendar_records != nullptr &&
        sparse_tail_calendar_record_count != 0u) {
      CUDA_CHECK(cudaMemset(
          device_sparse_crt_integrity_error_count, 0,
          sizeof(uint32_t)));
      gapminer_cuda_detail::prepare_sparse_tail_calendar_records<<<
          (sparse_tail_calendar_record_count + 255u) / 256u, 256u>>>(
              device_primes,
              sparse_tail_calendar_first_prime,
              sparse_tail_calendar_record_count,
              static_cast<const uint32_t *>(device_base),
              static_cast<const uint32_t *>(device_step),
              bigint_bits / 32u,
              window_size - 1u,
              device_sparse_tail_calendar_records,
              device_sparse_crt_integrity_error_count);
      CUDA_CHECK(cudaGetLastError());
      uint32_t preparation_errors = 0u;
      CUDA_CHECK(cudaMemcpy(
          &preparation_errors,
          device_sparse_crt_integrity_error_count,
          sizeof(preparation_errors),
          cudaMemcpyDeviceToHost));
      if (preparation_errors != 0u) {
        throw std::runtime_error(
            "external CRT tail-calendar rebind integrity mismatch");
      }
      sparse_tail_calendar_base_mod8 = static_cast<uint32_t>(
          mpz_fdiv_ui(base, 8u));
    }
  }

  void ensure_candidate_capacity(uint32_t requested) {
    if (requested <= capacity)
      return;
    uint64_t grown =
        static_cast<uint64_t>(requested) +
        std::max<uint64_t>(requested / 8u, 4096u);
    grown = std::min<uint64_t>(
        grown, std::numeric_limits<uint32_t>::max());
    cudaFree(device_results);
    cudaFree(device_gap_provisional_descriptors);
    cudaFree(device_gap_anchor_descriptors);
    cudaFree(device_gap_start_descriptors);
    cudaFree(device_descriptors);
    cudaFree(device_wave_descriptors);
    cudaFree(device_wave_results);
    device_results = nullptr;
    device_wave_results = nullptr;
    device_gap_provisional_descriptors = nullptr;
    device_gap_anchor_descriptors = nullptr;
    device_gap_start_descriptors = nullptr;
    device_descriptors = nullptr;
    device_wave_descriptors = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_descriptors),
        static_cast<size_t>(grown) *
            sizeof(CandidateDescriptor)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_results),
        static_cast<size_t>(grown) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_wave_descriptors),
        static_cast<size_t>(grown) * sizeof(CandidateDescriptor)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_wave_results),
        static_cast<size_t>(grown) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(
            &device_gap_start_descriptors),
        static_cast<size_t>(grown) *
            sizeof(CandidateDescriptor)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(
            &device_gap_anchor_descriptors),
        static_cast<size_t>(grown) *
            sizeof(GapSparseDescriptor)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(
            &device_gap_provisional_descriptors),
        static_cast<size_t>(grown) *
            sizeof(GapSparseDescriptor)));
    capacity = static_cast<uint32_t>(grown);
  }

#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
  void enable_harness_sieve_capture() {
    harness_sieve_capture = HarnessSieveCapture{};
    harness_capture_sieve_only = true;
  }

  void capture_harness_sieve_receipt(
      uint64_t origin,
      uint32_t initial_fermat_window,
      const uint32_t *counts_for_scan,
      uint32_t upstream_d2h_copy_count,
      double upstream_d2h_wall_seconds) {
    const auto capture_started = std::chrono::steady_clock::now();
    if (!harness_capture_sieve_only ||
        options.mode != "gpu-crt" || options.crt_file.empty() ||
        initial_fermat_window != crt_file_interval_size ||
        crt_file_candidate_count == 0u ||
        selected_hazards != options.hazards || bigint_bits != 768u ||
        threads_per_instance != 8u || active_fermat_window_bits != 5u ||
        !full_width_modulus || options.force_generic_base_two ||
        active_fermat_core != "cgbn-window") {
      throw std::runtime_error(
          "offline replay capture requires the complete production "
          "S512 768/TPI8/W5 CRT stream");
    }

    HarnessSieveCapture receipt;
    receipt.origin = origin;
    if (upstream_d2h_copy_count != 2u) {
      throw std::runtime_error(
          "offline replay capture upstream D2H shape is not exactly two");
    }
    if (!std::isfinite(upstream_d2h_wall_seconds) ||
        upstream_d2h_wall_seconds < 0.0) {
      throw std::runtime_error(
          "offline replay capture upstream D2H time is invalid");
    }
    receipt.upstream_d2h_wall_seconds = upstream_d2h_wall_seconds;
    for (uint32_t offset = 0u; offset < crt_file_interval_size; ++offset) {
      const bool rejected_by_crt =
          (template_words[offset >> 5u] &
           (1u << (offset & 31u))) != 0u;
      if (!rejected_by_crt)
        receipt.canonical_offsets.push_back(offset);
    }
    receipt.raw_count = static_cast<uint32_t>(
        receipt.canonical_offsets.size());
    if (receipt.raw_count != crt_file_candidate_count ||
        receipt.raw_count != 761u) {
      throw std::runtime_error(
          "offline replay raw CRT cardinality is not the canonical 761");
    }
    if (options.hazards > UINT32_MAX / receipt.raw_count) {
      throw std::overflow_error(
          "offline replay canonical ordinal exceeds uint32");
    }

    std::vector<uint32_t> rank_by_offset(
        crt_file_interval_size, UINT32_MAX);
    for (uint32_t rank = 0u; rank < receipt.raw_count; ++rank) {
      const uint32_t offset = receipt.canonical_offsets[rank];
      if (offset >= rank_by_offset.size() ||
          rank_by_offset[offset] != UINT32_MAX) {
        throw std::runtime_error(
            "offline replay raw CRT offset duplicate or overflow");
      }
      rank_by_offset[offset] = rank;
    }

    std::vector<uint32_t> row_counts(options.hazards, 0u);
    std::vector<uint32_t> row_offsets(options.hazards + 1u, 0u);
    std::vector<uint32_t> sieve_bitmaps(
        static_cast<size_t>(options.hazards) * bitmap_words, 0u);
    std::vector<CandidateDescriptor> descriptors(host_candidate_count);
    const auto d2h_started = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(
        row_counts.data(), counts_for_scan,
        static_cast<size_t>(options.hazards) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        row_offsets.data(), device_candidate_offsets,
        static_cast<size_t>(options.hazards + 1u) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        sieve_bitmaps.data(), device_bitmaps,
        sieve_bitmaps.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (host_candidate_count != 0u) {
      CUDA_CHECK(cudaMemcpy(
          descriptors.data(), device_descriptors,
        descriptors.size() * sizeof(CandidateDescriptor),
        cudaMemcpyDeviceToHost));
    }
    receipt.d2h_copy_count = upstream_d2h_copy_count +
                             (host_candidate_count == 0u ? 3u : 4u);
    receipt.internal_d2h_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - d2h_started).count();
    receipt.capture_d2h_wall_seconds =
        receipt.upstream_d2h_wall_seconds +
        receipt.internal_d2h_wall_seconds;
    if (!std::isfinite(receipt.capture_d2h_wall_seconds) ||
        receipt.capture_d2h_wall_seconds < 0.0) {
      throw std::runtime_error(
          "offline replay capture total D2H time is invalid");
    }

    if (row_offsets.front() != 0u ||
        row_offsets.back() != host_candidate_count) {
      throw std::runtime_error(
          "offline replay candidate prefix-sum boundary mismatch");
    }
    receipt.rows.resize(options.hazards);
    receipt.dispositions_by_row_rank.assign(
        static_cast<size_t>(options.hazards) * receipt.raw_count, 0u);
    receipt.survivors.reserve(host_candidate_count);
    for (uint32_t row = 0u; row < options.hazards; ++row) {
      if (row_offsets[row] > row_offsets[row + 1u] ||
          row_offsets[row + 1u] > host_candidate_count ||
          row_offsets[row + 1u] - row_offsets[row] != row_counts[row]) {
        throw std::runtime_error(
            "offline replay row prefix-sum/count mismatch");
      }
      HarnessRowPartition partition;
      partition.raw_count = receipt.raw_count;
      const uint32_t *bitmap =
          sieve_bitmaps.data() + static_cast<size_t>(row) * bitmap_words;
      for (uint32_t rank = 0u; rank < receipt.raw_count; ++rank) {
        const uint32_t offset = receipt.canonical_offsets[rank];
        const bool survives =
            (bitmap[offset >> 5u] & (1u << (offset & 31u))) == 0u;
        receipt.dispositions_by_row_rank[
            static_cast<size_t>(row) * receipt.raw_count + rank] =
                survives ? 1u : 0u;
        partition.survivor_count += survives ? 1u : 0u;
        partition.sieve_rejected_count += survives ? 0u : 1u;
      }
      if (partition.survivor_count != row_counts[row] ||
          partition.sieve_rejected_count + partition.survivor_count !=
              partition.raw_count) {
        throw std::runtime_error(
            "offline replay canonical row partition mismatch");
      }
      receipt.rows[row] = partition;

      std::vector<uint8_t> seen(receipt.raw_count, 0u);
      for (uint32_t index = row_offsets[row];
           index < row_offsets[row + 1u]; ++index) {
        const CandidateDescriptor descriptor = descriptors[index];
        if (descriptor.reserved != row ||
            descriptor.hazard != origin + row ||
            descriptor.offset >= rank_by_offset.size()) {
          throw std::runtime_error(
              "offline replay descriptor row/hazard/offset mismatch");
        }
        const uint32_t rank = rank_by_offset[descriptor.offset];
        if (rank == UINT32_MAX || seen[rank] != 0u ||
            receipt.dispositions_by_row_rank[
                static_cast<size_t>(row) * receipt.raw_count + rank] == 0u) {
          throw std::runtime_error(
              "offline replay descriptor duplicate, foreign, or rejected");
        }
        seen[rank] = 1u;
        receipt.survivors.push_back(HarnessDescriptorIdentity{
            descriptor, rank, row * receipt.raw_count + rank});
      }
      for (uint32_t rank = 0u; rank < receipt.raw_count; ++rank) {
        const bool expected = receipt.dispositions_by_row_rank[
                                  static_cast<size_t>(row) *
                                      receipt.raw_count + rank] != 0u;
        if ((seen[rank] != 0u) != expected) {
          throw std::runtime_error(
              "offline replay descriptor omission or disposition mismatch");
        }
      }
    }
    if (receipt.survivors.size() != host_candidate_count)
      throw std::runtime_error(
          "offline replay descriptor total mismatch");
    receipt.capture_total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - capture_started).count();
    harness_sieve_capture = std::move(receipt);
  }

  void validate_harness_descriptors(
      uint64_t origin,
      const std::vector<HarnessDescriptorIdentity> &input) const {
    if (bigint_bits != 768u || threads_per_instance != 8u ||
        active_fermat_window_bits != 5u || !full_width_modulus ||
        options.force_generic_base_two ||
        active_fermat_core != "cgbn-window" ||
        harness_sieve_capture.origin != origin ||
        harness_sieve_capture.raw_count != 761u) {
      throw std::runtime_error(
          "offline replay arbitrary batch has an invalid evaluator shape");
    }
    if (input.size() > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error(
          "offline replay arbitrary batch exceeds uint32 capacity");
    std::vector<uint8_t> seen(
        static_cast<size_t>(options.hazards) *
            harness_sieve_capture.raw_count,
        0u);
    for (size_t index = 0u; index < input.size(); ++index) {
      const HarnessDescriptorIdentity &record = input[index];
      const CandidateDescriptor &descriptor = record.descriptor;
      const uint32_t expected_ordinal =
          descriptor.reserved * harness_sieve_capture.raw_count +
          record.canonical_rank;
      if (record.ordinal != expected_ordinal ||
          descriptor.reserved >= options.hazards ||
          descriptor.hazard != origin + descriptor.reserved ||
          record.canonical_rank >= harness_sieve_capture.raw_count ||
          descriptor.offset != harness_sieve_capture.canonical_offsets[
                                   record.canonical_rank]) {
        throw std::runtime_error(
            "offline replay arbitrary descriptor identity/order mismatch");
      }
      const size_t key =
          static_cast<size_t>(descriptor.reserved) *
              harness_sieve_capture.raw_count +
          record.canonical_rank;
      if (seen[key] != 0u ||
          harness_sieve_capture.dispositions_by_row_rank[key] == 0u) {
        throw std::runtime_error(
            "offline replay arbitrary descriptor duplicate or non-survivor");
      }
      seen[key] = 1u;
    }
  }

  void ensure_harness_host_capacity(uint32_t requested) {
    if (harness_host_positive_count == nullptr) {
      CUDA_CHECK(cudaMallocHost(
          reinterpret_cast<void **>(&harness_host_positive_count),
          sizeof(uint32_t)));
    }
    if (harness_host_report == nullptr) {
      CUDA_CHECK(cudaMallocHost(
          reinterpret_cast<void **>(&harness_host_report),
          sizeof(cgbn_error_report_t)));
    }
    if (requested <= harness_host_capacity)
      return;
    uint64_t grown = static_cast<uint64_t>(requested) +
                     std::max<uint64_t>(requested / 8u, 4096u);
    grown = std::min<uint64_t>(
        grown, std::numeric_limits<uint32_t>::max());
    if (harness_host_results)
      CUDA_CHECK(cudaFreeHost(harness_host_results));
    if (harness_host_descriptors)
      CUDA_CHECK(cudaFreeHost(harness_host_descriptors));
    harness_host_results = nullptr;
    harness_host_descriptors = nullptr;
    CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void **>(&harness_host_descriptors),
        static_cast<size_t>(grown) * sizeof(CandidateDescriptor)));
    CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void **>(&harness_host_results),
        static_cast<size_t>(grown) * sizeof(uint8_t)));
    harness_host_capacity = static_cast<uint32_t>(grown);
  }

  HarnessBatchReceipt execute_harness_descriptors(
      uint64_t origin,
      const std::vector<HarnessDescriptorIdentity> &input) {
    validate_harness_descriptors(origin, input);
    HarnessBatchReceipt receipt;
    receipt.results.assign(input.size(), 0u);
    if (input.empty())
      return receipt;

    const auto total_started = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaSetDevice(options.device));
    const uint32_t count = static_cast<uint32_t>(input.size());
    ensure_candidate_capacity(count);
    ensure_harness_host_capacity(count);
    for (size_t index = 0u; index < input.size(); ++index)
      harness_host_descriptors[index] = input[index].descriptor;

    CUDA_CHECK(cudaEventRecord(event_start));
    CUDA_CHECK(cudaMemcpyAsync(
        device_descriptors, harness_host_descriptors,
        static_cast<size_t>(count) * sizeof(CandidateDescriptor),
        cudaMemcpyHostToDevice, 0));
    ++receipt.h2d_copy_count;
    CUDA_CHECK(cudaEventRecord(event_gmp630_prp_start));

    *harness_host_report = make_reset_cgbn_report();
    CUDA_CHECK(cudaMemcpyAsync(
        report, harness_host_report, sizeof(cgbn_error_report_t),
        cudaMemcpyHostToDevice, 0));
    ++receipt.h2d_copy_count;
    CUDA_CHECK(cudaMemsetAsync(
        device_positive_count, 0, sizeof(uint32_t), 0));
    const bool prepare_batch_base_now =
        !harness_batch_base_ready || harness_batch_base_origin != origin;
    if (prepare_batch_base_now) {
      prepare_batch_base<<<1u, 1u>>>(
          static_cast<const uint32_t *>(device_base),
          static_cast<const uint32_t *>(device_step),
          static_cast<uint32_t *>(device_batch_base),
          bigint_bits / 32u, origin);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(event_after_sieve));

    const uint32_t instances_per_block = kBlockThreads / 8u;
    const uint32_t blocks =
        (count + instances_per_block - 1u) / instances_per_block;
    fermat_candidates_windowed<768u, 8u, 5u, true, false>
        <<<blocks, kBlockThreads>>>(
            report,
            reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
            reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
            device_descriptors, device_results, count,
            device_positive_count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(event_after_fermat));
    CUDA_CHECK(cudaMemcpyAsync(
        harness_host_results, device_results,
        static_cast<size_t>(count) * sizeof(uint8_t),
        cudaMemcpyDeviceToHost, 0));
    ++receipt.d2h_copy_count;
    CUDA_CHECK(cudaMemcpyAsync(
        harness_host_positive_count, device_positive_count,
        sizeof(uint32_t), cudaMemcpyDeviceToHost, 0));
    ++receipt.d2h_copy_count;
    CUDA_CHECK(cudaMemcpyAsync(
        harness_host_report, report, sizeof(cgbn_error_report_t),
        cudaMemcpyDeviceToHost, 0));
    ++receipt.d2h_copy_count;
    CUDA_CHECK(cudaEventRecord(event_gmp630_prp_end));
    CUDA_CHECK(cudaEventSynchronize(event_gmp630_prp_end));
    ++receipt.explicit_sync_count;
    if (prepare_batch_base_now) {
      harness_batch_base_ready = true;
      harness_batch_base_origin = origin;
    }

    float h2d_milliseconds = 0.0f;
    float setup_milliseconds = 0.0f;
    float kernel_milliseconds = 0.0f;
    float d2h_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &h2d_milliseconds, event_start, event_gmp630_prp_start));
    CUDA_CHECK(cudaEventElapsedTime(
        &setup_milliseconds, event_gmp630_prp_start, event_after_sieve));
    CUDA_CHECK(cudaEventElapsedTime(
        &kernel_milliseconds, event_after_sieve, event_after_fermat));
    CUDA_CHECK(cudaEventElapsedTime(
        &d2h_milliseconds, event_after_fermat, event_gmp630_prp_end));
    receipt.h2d_wall_seconds =
        static_cast<double>(h2d_milliseconds) / 1000.0;
    receipt.setup_wall_seconds =
        static_cast<double>(setup_milliseconds) / 1000.0;
    receipt.kernel_gpu_seconds =
        static_cast<double>(kernel_milliseconds) / 1000.0;
    receipt.d2h_wall_seconds =
        static_cast<double>(d2h_milliseconds) / 1000.0;
    std::copy_n(
        harness_host_results, count, receipt.results.begin());
    receipt.positive_count = *harness_host_positive_count;
    const cgbn_error_report_t report_snapshot = *harness_host_report;
    if (report_snapshot._error != cgbn_no_error) {
      throw std::runtime_error(
          std::string("offline replay CGBN error: ") +
          cgbn_error_string(
              const_cast<cgbn_error_report_t *>(&report_snapshot)));
    }
    const uint32_t counted = static_cast<uint32_t>(std::count(
        receipt.results.begin(), receipt.results.end(), uint8_t{1u}));
    if (counted != receipt.positive_count ||
        std::any_of(receipt.results.begin(), receipt.results.end(),
                    [](uint8_t value) { return value > 1u; })) {
      throw std::runtime_error(
          "offline replay result cardinality/domain mismatch");
    }
    receipt.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    return receipt;
  }
#endif

#if 0
  CrtBlockerWitnessFilterStats filter_crt_blockers_base3_mr(
      const CandidateDescriptor *input,
      uint32_t count,
      CandidateDescriptor *output) {
    CrtBlockerWitnessFilterStats stats;
    stats.input_count = count;
    stats.survivor_count = count;
    last_crt_blocker_witness_gpu_seconds = 0.0;
    if (count == 0u)
      return stats;
    if (input == nullptr || output == nullptr || report == nullptr ||
        device_positive_count == nullptr || count > capacity) {
      throw std::invalid_argument(
          "CRT blocker witness filter received invalid storage");
    }

    CUDA_CHECK(cudaSetDevice(options.device));
    CUDA_CHECK(cudaMemset(
        device_positive_count, 0, sizeof(uint32_t)));
    reset_cgbn_report_checked(report);
    CUDA_CHECK(cudaEventRecord(
        event_crt_blocker_witness_start));

    auto launch = [&](auto bits_tag,
                      auto tpi_tag,
                      auto full_width_tag) {
      constexpr uint32_t bits = decltype(bits_tag)::value;
      constexpr uint32_t tpi = decltype(tpi_tag)::value;
      constexpr bool full_width =
          decltype(full_width_tag)::value;
      constexpr uint32_t instances_per_block =
          kBlockThreads / tpi;
      const uint64_t launch_blocks =
          (static_cast<uint64_t>(count) +
           instances_per_block - 1u) /
          instances_per_block;
      if (launch_blocks == 0u ||
          launch_blocks >
              std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error(
            "CRT blocker witness CUDA grid exceeds uint32 range");
      }
      filter_crt_blockers_base3_mr_kernel<
          bits, tpi, full_width, true>
          <<<static_cast<uint32_t>(launch_blocks),
             kBlockThreads>>>(
              report,
              reinterpret_cast<cgbn_mem_t<bits> *>(
                  device_batch_base),
              reinterpret_cast<cgbn_mem_t<bits> *>(device_step),
              input,
              count,
              output,
              device_positive_count);
    };

#if GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
    if (bigint_bits != kWizzQualifiedBits ||
        threads_per_instance != 8u ||
        !full_width_modulus) {
      throw std::logic_error(
          "WIZZ single-shift blocker witness requires qualified bits/TPI8/full-width");
    }
    launch(
        std::integral_constant<uint32_t, kWizzQualifiedBits>{},
        std::integral_constant<uint32_t, 8u>{},
        std::true_type{});
#else
    auto dispatch_tpi = [&](auto bits_tag) {
      if (full_width_modulus && threads_per_instance == 4u) {
        launch(
            bits_tag,
            std::integral_constant<uint32_t, 4u>{},
            std::true_type{});
      } else if (full_width_modulus &&
                 threads_per_instance == 8u) {
        launch(
            bits_tag,
            std::integral_constant<uint32_t, 8u>{},
            std::true_type{});
      } else if (!full_width_modulus &&
                 threads_per_instance == 8u) {
        launch(
            bits_tag,
            std::integral_constant<uint32_t, 8u>{},
            std::false_type{});
      } else if constexpr (decltype(bits_tag)::value <= 512u) {
        if (!full_width_modulus &&
            threads_per_instance == 4u) {
          launch(
              bits_tag,
              std::integral_constant<uint32_t, 4u>{},
              std::false_type{});
          return;
        }
        throw std::logic_error(
            "unsupported CRT blocker witness CGBN TPI");
      } else {
        throw std::logic_error(
            "unsupported CRT blocker witness CGBN TPI");
      }
    };
    if (bigint_bits == 288u) {
      dispatch_tpi(
          std::integral_constant<uint32_t, 288u>{});
    } else if (bigint_bits == 320u) {
      dispatch_tpi(
          std::integral_constant<uint32_t, 320u>{});
    } else if (bigint_bits == 384u) {
      dispatch_tpi(
          std::integral_constant<uint32_t, 384u>{});
    } else if (bigint_bits == 512u) {
      dispatch_tpi(
          std::integral_constant<uint32_t, 512u>{});
    } else if (bigint_bits == 768u) {
      dispatch_tpi(
          std::integral_constant<uint32_t, 768u>{});
    } else if (bigint_bits == 1024u) {
      dispatch_tpi(
          std::integral_constant<uint32_t, 1024u>{});
    } else if (bigint_bits == 1280u) {
      dispatch_tpi(
          std::integral_constant<uint32_t, 1280u>{});
    } else {
      throw std::logic_error(
          "unsupported CRT blocker witness CGBN bucket");
    }
#endif
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(
        event_crt_blocker_witness_end));
    CUDA_CHECK(cudaEventSynchronize(
        event_crt_blocker_witness_end));
    float kernel_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &kernel_milliseconds,
        event_crt_blocker_witness_start,
        event_crt_blocker_witness_end));
    last_crt_blocker_witness_gpu_seconds =
        static_cast<double>(kernel_milliseconds) / 1000.0;

    ++crt_blocker_witness_batches;
    crt_blocker_witness_inputs += count;
    if (read_cgbn_report_checked(report)._error != cgbn_no_error) {
      stats.arithmetic_fail_open = true;
      ++crt_blocker_witness_fail_open_batches;
      crt_blocker_witness_survivors += count;
      return stats;
    }

    CUDA_CHECK(cudaMemcpy(
        &stats.survivor_count,
        device_positive_count,
        sizeof(stats.survivor_count),
        cudaMemcpyDeviceToHost));
    if (stats.survivor_count > count) {
      throw std::runtime_error(
          "CRT blocker witness survivor counter exceeds input");
    }
    crt_blocker_witness_composites +=
        count - stats.survivor_count;
    crt_blocker_witness_survivors += stats.survivor_count;
    return stats;
  }
#endif

  void ensure_gmp630_prp_capacity(uint32_t requested) {
    if (requested <= gmp630_prp_capacity)
      return;
    uint64_t grown =
        static_cast<uint64_t>(requested) +
        std::max<uint64_t>(requested / 8u, 256u);
    grown = std::min<uint64_t>(
        grown, std::numeric_limits<uint32_t>::max());
    /*
     * Invalidate the advertised capacity before releasing anything.  If a
     * later cudaMalloc throws, destruction or a retry can safely free the
     * partially rebuilt set; no stale non-zero capacity can expose null
     * buffers.
     */
    gmp630_prp_capacity = 0u;
    cudaFree(device_gmp630_output_source);
    cudaFree(device_gmp630_verdict);
    cudaFree(device_gmp630_source);
    cudaFree(device_gmp630_precheck);
    cudaFree(device_gmp630_lucas_v2);
    cudaFree(device_gmp630_mr_v2);
    cudaFree(device_gmp630_q);
    cudaFree(device_gmp630_d);
    cudaFree(device_gmp630_extra_base);
    cudaFree(device_gmp630_lucas_odd);
    cudaFree(device_gmp630_mr_odd);
    cudaFree(device_gmp630_n);
    device_gmp630_output_source = nullptr;
    device_gmp630_verdict = nullptr;
    device_gmp630_source = nullptr;
    device_gmp630_precheck = nullptr;
    device_gmp630_lucas_v2 = nullptr;
    device_gmp630_mr_v2 = nullptr;
    device_gmp630_q = nullptr;
    device_gmp630_d = nullptr;
    device_gmp630_extra_base = nullptr;
    device_gmp630_lucas_odd = nullptr;
    device_gmp630_mr_odd = nullptr;
    device_gmp630_n = nullptr;

    const size_t bigint_bytes =
        static_cast<size_t>(grown) *
        (bigint_bits / 8u);
    CUDA_CHECK(cudaMalloc(
        &device_gmp630_n, bigint_bytes));
    CUDA_CHECK(cudaMalloc(
        &device_gmp630_mr_odd, bigint_bytes));
    CUDA_CHECK(cudaMalloc(
        &device_gmp630_lucas_odd, bigint_bytes));
    CUDA_CHECK(cudaMalloc(
        &device_gmp630_extra_base, bigint_bytes));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gmp630_d),
        static_cast<size_t>(grown) * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gmp630_q),
        static_cast<size_t>(grown) * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gmp630_mr_v2),
        static_cast<size_t>(grown) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gmp630_lucas_v2),
        static_cast<size_t>(grown) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gmp630_precheck),
        static_cast<size_t>(grown) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gmp630_source),
        static_cast<size_t>(grown) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_gmp630_verdict),
        static_cast<size_t>(grown) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(
            &device_gmp630_output_source),
        static_cast<size_t>(grown) * sizeof(uint32_t)));
    gmp630_prp_capacity = static_cast<uint32_t>(grown);
  }

  std::vector<Gmp630PrpClassification>
  classify_gmp630_prp(
      const Gmp630PreparedPrpInput *inputs,
      size_t input_count) {
    std::lock_guard<std::mutex> operation_lock(
        gmp630_prp_mutex);
    const auto total_start =
        std::chrono::steady_clock::now();
    last_gmp630_prp_gpu_seconds = 0.0;
    last_gmp630_prp_h2d_seconds = 0.0;
    last_gmp630_prp_d2h_seconds = 0.0;
    last_gmp630_prp_total_seconds = 0.0;
    if (input_count == 0u)
      return {};
    if (inputs == nullptr)
      throw std::invalid_argument(
          "GMP-6.3 prepared PRP inputs are null");
    if (input_count >
        (std::numeric_limits<uint32_t>::max() -
         (kBlockThreads - 1u)) /
            8u) {
      throw std::overflow_error(
          "GMP-6.3 prepared PRP batch exceeds launch range");
    }
    CUDA_CHECK(cudaSetDevice(options.device));
    const uint32_t count =
        static_cast<uint32_t>(input_count);
    ensure_gmp630_prp_capacity(count);

    const uint32_t word_count = bigint_bits / 32u;
    std::vector<uint32_t> host_n(
        static_cast<size_t>(count) * word_count, 0u);
    std::vector<uint32_t> host_mr_odd(
        static_cast<size_t>(count) * word_count, 0u);
    std::vector<uint32_t> host_lucas_odd(
        static_cast<size_t>(count) * word_count, 0u);
    std::vector<uint32_t> host_extra_base(
        static_cast<size_t>(count) * word_count, 0u);
    std::vector<int64_t> host_d(count, 0);
    std::vector<int64_t> host_q(count, 0);
    std::vector<uint32_t> host_mr_v2(count, 0u);
    std::vector<uint32_t> host_lucas_v2(count, 0u);
    std::vector<uint32_t> host_precheck(count, 0u);
    std::vector<uint32_t> host_source(count, 0u);
    std::vector<uint8_t> host_verdict(
        count,
        static_cast<uint8_t>(
            Gmp630PrpVerdict::ArithmeticError));
    std::vector<uint32_t> host_output_source(count, 0u);

    ScopedMpz reconstructed;
    ScopedMpz expected;
    ScopedMpz maximum_extra_base;
    auto fits_device_small = [](int64_t value) {
      if (value == INT64_MIN)
        return false;
      const uint64_t magnitude =
          value < 0
              ? static_cast<uint64_t>(-value)
              : static_cast<uint64_t>(value);
      return magnitude <= UINT32_MAX;
    };
    auto export_at = [word_count](
                         std::vector<uint32_t> &destination,
                         uint32_t index,
                         mpz_srcptr value) {
      if (value == nullptr || mpz_sgn(value) < 0 ||
          mpz_sizeinbase(value, 2u) >
              static_cast<std::size_t>(word_count) * 32u) {
        return false;
      }
      size_t exported = 0u;
      mpz_export(
          destination.data() +
              static_cast<size_t>(index) * word_count,
          &exported,
          -1,
          sizeof(uint32_t),
          0,
          0,
          value);
      return exported <= word_count;
    };

    for (uint32_t index = 0u; index < count; ++index) {
      const Gmp630PreparedPrpInput &input = inputs[index];
      host_source[index] = input.source_index;
      host_d[index] = input.selfridge_d;
      host_q[index] = input.selfridge_q;
      host_mr_v2[index] = input.mr_v2;
      host_lucas_v2[index] = input.lucas_v2;
      host_precheck[index] =
          static_cast<uint32_t>(input.precheck);
      if (input.precheck !=
          Gmp630PreparedPrecheck::Ready) {
        continue;
      }

      bool valid =
          input.n != nullptr &&
          input.mr_odd != nullptr &&
          input.lucas_odd != nullptr &&
          input.extra_mr_base != nullptr &&
          mpz_sgn(input.n) > 0 &&
          mpz_odd_p(input.n) != 0 &&
          mpz_sizeinbase(input.n, 2u) >= 270u &&
          mpz_sizeinbase(input.n, 2u) <= bigint_bits &&
          mpz_sgn(input.mr_odd) > 0 &&
          mpz_odd_p(input.mr_odd) != 0 &&
          mpz_sgn(input.lucas_odd) > 0 &&
          mpz_odd_p(input.lucas_odd) != 0 &&
          input.mr_v2 != 0u &&
          input.mr_v2 < bigint_bits &&
          input.lucas_v2 != 0u &&
          input.lucas_v2 < bigint_bits &&
          fits_device_small(input.selfridge_d) &&
          fits_device_small(input.selfridge_q) &&
          input.selfridge_d != 0;
      if (valid) {
        valid =
            ((1 - input.selfridge_d) % 4) == 0 &&
            ((1 - input.selfridge_d) / 4) ==
                input.selfridge_q;
      }
      if (valid) {
        mpz_mul_2exp(
            reconstructed.value,
            input.mr_odd,
            input.mr_v2);
        mpz_add_ui(reconstructed.value,
                   reconstructed.value,
                   1u);
        valid =
            mpz_cmp(reconstructed.value, input.n) == 0;
      }
      if (valid) {
        mpz_mul_2exp(
            reconstructed.value,
            input.lucas_odd,
            input.lucas_v2);
        mpz_add_ui(expected.value, input.n, 1u);
        valid =
            mpz_cmp(reconstructed.value,
                    expected.value) == 0;
      }
      if (valid) {
        mpz_sub_ui(
            maximum_extra_base.value, input.n, 2u);
        valid =
            mpz_cmp_ui(input.extra_mr_base, 3u) >= 0 &&
            mpz_cmp(input.extra_mr_base,
                    maximum_extra_base.value) <= 0;
      }
      if (valid) {
        valid =
            export_at(host_n, index, input.n) &&
            export_at(
                host_mr_odd, index, input.mr_odd) &&
            export_at(
                host_lucas_odd,
                index,
                input.lucas_odd) &&
            export_at(
                host_extra_base,
                index,
                input.extra_mr_base);
      }
      if (!valid) {
        /*
         * Internal value 3 is intentionally outside the public precheck
         * enum.  The kernel maps it to ArithmeticError without touching
         * any bigint field, so one malformed item cannot poison neighbors.
         */
        host_precheck[index] = 3u;
      }
    }

    const auto h2d_start =
        std::chrono::steady_clock::now();
    const size_t bigint_bytes =
        static_cast<size_t>(count) * bigint_bits / 8u;
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_n,
        host_n.data(),
        bigint_bytes,
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_mr_odd,
        host_mr_odd.data(),
        bigint_bytes,
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_lucas_odd,
        host_lucas_odd.data(),
        bigint_bytes,
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_extra_base,
        host_extra_base.data(),
        bigint_bytes,
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_d,
        host_d.data(),
        static_cast<size_t>(count) * sizeof(int64_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_q,
        host_q.data(),
        static_cast<size_t>(count) * sizeof(int64_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_mr_v2,
        host_mr_v2.data(),
        static_cast<size_t>(count) * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_lucas_v2,
        host_lucas_v2.data(),
        static_cast<size_t>(count) * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_precheck,
        host_precheck.data(),
        static_cast<size_t>(count) * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_gmp630_source,
        host_source.data(),
        static_cast<size_t>(count) * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    last_gmp630_prp_h2d_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            h2d_start).count();

    reset_cgbn_report_checked(report);
    CUDA_CHECK(cudaEventRecord(event_gmp630_prp_start));
    auto launch = [&](auto bit_tag) {
      constexpr uint32_t bits =
          decltype(bit_tag)::value;
      constexpr uint32_t tpi = 8u;
      const uint64_t launch_threads =
          static_cast<uint64_t>(count) * tpi;
      const uint64_t launch_blocks =
          (launch_threads + kBlockThreads - 1u) /
          kBlockThreads;
      if (launch_blocks >
          std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error(
            "GMP-6.3 PRP CUDA grid exceeds uint32 range");
      }
      const uint32_t blocks =
          static_cast<uint32_t>(launch_blocks);
      classify_gmp630_prepared_prp_kernel<
          bits, tpi, true>
          <<<blocks, kBlockThreads>>>(
              report,
              static_cast<
                  const cgbn_mem_t<bits> *>(
                  device_gmp630_n),
              static_cast<
                  const cgbn_mem_t<bits> *>(
                  device_gmp630_mr_odd),
              static_cast<
                  const cgbn_mem_t<bits> *>(
                  device_gmp630_lucas_odd),
              static_cast<
                  const cgbn_mem_t<bits> *>(
                  device_gmp630_extra_base),
              device_gmp630_d,
              device_gmp630_q,
              device_gmp630_mr_v2,
              device_gmp630_lucas_v2,
              device_gmp630_precheck,
              device_gmp630_source,
              device_gmp630_verdict,
              device_gmp630_output_source,
              count);
    };
#if GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
    if (bigint_bits != kWizzQualifiedBits) {
      throw std::logic_error(
          "WIZZ single-shift GMP-6.3 PRP requires qualified-width inputs");
    }
    launch(std::integral_constant<uint32_t, kWizzQualifiedBits>{});
#else
    if (bigint_bits == 288u) {
      launch(std::integral_constant<uint32_t, 288u>{});
    } else if (bigint_bits == 320u) {
      launch(std::integral_constant<uint32_t, 320u>{});
    } else if (bigint_bits == 384u) {
      launch(std::integral_constant<uint32_t, 384u>{});
    } else if (bigint_bits == 512u) {
      launch(std::integral_constant<uint32_t, 512u>{});
    } else if (bigint_bits == 768u) {
      launch(std::integral_constant<uint32_t, 768u>{});
    } else if (bigint_bits == 1024u) {
      launch(std::integral_constant<uint32_t, 1024u>{});
    } else if (bigint_bits == 1280u) {
      launch(std::integral_constant<uint32_t, 1280u>{});
    } else {
      throw std::logic_error(
          "unsupported GMP-6.3 PRP CGBN bucket");
    }
#endif
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(event_gmp630_prp_end));
    CUDA_CHECK(cudaEventSynchronize(event_gmp630_prp_end));
    float kernel_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &kernel_milliseconds,
        event_gmp630_prp_start,
        event_gmp630_prp_end));
    last_gmp630_prp_gpu_seconds =
        static_cast<double>(kernel_milliseconds) / 1000.0;

    std::vector<Gmp630PrpClassification> result(count);
    if (read_cgbn_report_checked(report)._error != cgbn_no_error) {
      for (uint32_t index = 0u; index < count; ++index) {
        result[index].source_index = host_source[index];
        result[index].verdict =
            Gmp630PrpVerdict::ArithmeticError;
      }
      last_gmp630_prp_total_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() -
              total_start).count();
      return result;
    }

    const auto d2h_start =
        std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(
        host_verdict.data(),
        device_gmp630_verdict,
        static_cast<size_t>(count) * sizeof(uint8_t),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        host_output_source.data(),
        device_gmp630_output_source,
        static_cast<size_t>(count) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    last_gmp630_prp_d2h_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            d2h_start).count();
    for (uint32_t index = 0u; index < count; ++index) {
      result[index].source_index = host_source[index];
      const uint8_t raw = host_verdict[index];
      result[index].verdict =
          host_output_source[index] == host_source[index] &&
              raw <= static_cast<uint8_t>(
                         Gmp630PrpVerdict::ArithmeticError)
              ? static_cast<Gmp630PrpVerdict>(raw)
              : Gmp630PrpVerdict::ArithmeticError;
    }
    last_gmp630_prp_total_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            total_start).count();
    return result;
  }

  std::vector<Gmp630PrpClassification>
  classify_host_exact_microbatch(
      const std::vector<mpz_srcptr> &candidates) {
    const auto total_started = std::chrono::steady_clock::now();
    last_gmp630_prp_gpu_seconds = 0.0;
    last_gmp630_prp_h2d_seconds = 0.0;
    last_gmp630_prp_d2h_seconds = 0.0;
    last_gmp630_prp_total_seconds = 0.0;
    last_gmp630_prp_prepare_seconds = 0.0;

    std::vector<Gmp630PrpClassification> classifications(
        candidates.size());
    for (std::size_t index = 0u; index < candidates.size(); ++index) {
      classifications[index].source_index =
          static_cast<uint32_t>(index);
      classifications[index].verdict = Gmp630PrpVerdict::Unknown;
    }
    if (candidates.empty())
      return classifications;

#if defined(GAPMINER_CUDA_PLUGIN_BUILD)
    const auto prepare_started = std::chrono::steady_clock::now();
    std::vector<gapminer::gpu::LittleEndianWords> values;
    values.reserve(candidates.size());
    for (mpz_srcptr candidate : candidates) {
      if (candidate == nullptr || mpz_sgn(candidate) < 0) {
        values.emplace_back(1u, 0u);
        continue;
      }
      const std::size_t requested_words = (std::max)(
          std::size_t{1u},
          (mpz_sizeinbase(candidate, 2u) + 31u) / 32u);
      values.emplace_back(requested_words, 0u);
      std::size_t exported_words = 0u;
      mpz_export(
          values.back().data(),
          &exported_words,
          -1,
          sizeof(uint32_t),
          0,
          0,
          candidate);
      values.back().resize((std::max)(std::size_t{1u}, exported_words));
    }
    last_gmp630_prp_prepare_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - prepare_started).count();

    classifications =
        SharedExactHostMicrobatch::instance().classify(values);
#endif
    last_gmp630_prp_total_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - total_started).count();
    return classifications;
  }

  std::vector<Gmp630PrpClassification>
  classify_gmp630_candidates(
      const std::vector<mpz_srcptr> &candidates) {
    if (crt_host_exact_microbatch_enabled)
      return classify_host_exact_microbatch(candidates);
    const auto prepare_started =
        std::chrono::steady_clock::now();
    last_gmp630_prp_prepare_seconds = 0.0;
    std::vector<Gmp630PrpClassification> unavailable(
        candidates.size());
    for (std::size_t index = 0u;
         index < candidates.size();
         ++index) {
      unavailable[index].source_index =
          static_cast<uint32_t>(index);
      unavailable[index].verdict =
          Gmp630PrpVerdict::Unknown;
    }
    if (candidates.empty())
      return unavailable;
    if (candidates.size() >
        std::numeric_limits<uint32_t>::max())
      throw std::overflow_error(
          "GMP-6.3 PRP candidate batch exceeds source index range");

#if __GNU_MP_VERSION != 6 || \
    __GNU_MP_VERSION_MINOR != 3 || \
    __GNU_MP_VERSION_PATCHLEVEL != 0 || \
    GMP_LIMB_BITS != 64 || \
    GMP_NAIL_BITS != 0
    return unavailable;
#else
    if (gmp_version == nullptr ||
        std::strcmp(gmp_version, "6.3.0") != 0) {
      return unavailable;
    }
#endif

    std::vector<std::unique_ptr<Gmp630OwnedPreparedPrp>>
        owned;
    owned.reserve(candidates.size());
    std::vector<Gmp630PreparedPrpInput> prepared(
        candidates.size());
    for (std::size_t index = 0u;
         index < candidates.size();
         ++index) {
      owned.emplace_back(
          std::make_unique<Gmp630OwnedPreparedPrp>());
      prepare_gmp630_prp(
          candidates[index],
          static_cast<uint32_t>(index),
          owned.back().get(),
          &prepared[index]);
    }
    last_gmp630_prp_prepare_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            prepare_started).count();
    return classify_gmp630_prp(
        prepared.data(), prepared.size());
  }

  void ensure_row_wavefront_prime_bitmap_capacity(size_t requested_words) {
    if (requested_words <=
        host_row_wavefront_prime_bitmap_capacity_words)
      return;
    const size_t grown_words = requested_words +
        std::max<size_t>(requested_words / 2u, 256u);
    if (grown_words >
        std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
      throw std::overflow_error(
          "row-wavefront host bitmap capacity overflow");
    }
    if (host_row_wavefront_prime_bitmaps != nullptr) {
      CUDA_CHECK(cudaFreeHost(host_row_wavefront_prime_bitmaps));
      host_row_wavefront_prime_bitmaps = nullptr;
      host_row_wavefront_prime_bitmap_capacity_words = 0u;
    }
    CUDA_CHECK(cudaMallocHost(
        reinterpret_cast<void **>(
            &host_row_wavefront_prime_bitmaps),
        grown_words * sizeof(uint32_t)));
    host_row_wavefront_prime_bitmap_capacity_words = grown_words;
  }

  /*
   * A base-2-positive wave is allowed to retire a row speculatively, but it
   * must not silently remove the rest of that row.  Classify every retiring
   * observation in one GMP-6.3-compatible CUDA batch.  Unknown/malformed
   * classifications fall back item-by-item to the canonical host predicate.
   * A composite response taints only its own row.  execute() then replays the
   * untouched exhaustive descriptor ledger for exactly those rows; certified
   * rows remain committed.  Unknown classifications are resolved by the
   * canonical host predicate before a row can remain certified.
   */
  uint32_t classify_row_wavefront_replay_rows(
      uint64_t origin,
      std::vector<uint8_t> &replay_rows) {
    replay_rows.assign(options.hazards, 0u);
    const size_t word_count =
        static_cast<size_t>(options.hazards) * bitmap_words;
    ensure_row_wavefront_prime_bitmap_capacity(word_count);
    CUDA_CHECK(cudaMemcpy(
        host_row_wavefront_prime_bitmaps,
        device_prime_bitmaps,
        word_count * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));

    std::vector<std::unique_ptr<ScopedMpz>> owned_candidates;
    std::vector<mpz_srcptr> candidate_inputs;
    std::vector<uint32_t> candidate_rows;
    owned_candidates.reserve(options.hazards);
    candidate_inputs.reserve(options.hazards);
    candidate_rows.reserve(options.hazards);
    ScopedMpz hazard;
    ScopedMpz row_base;
    for (uint32_t row = 0u; row < options.hazards; ++row) {
      const uint64_t hazard_index = origin + row;
      mpz_import(
          hazard.value,
          1u,
          -1,
          sizeof(hazard_index),
          0,
          0,
          &hazard_index);
      mpz_mul(row_base.value, hazard.value, step_big);
      mpz_add(row_base.value, row_base.value, base);
      const uint32_t *const row_words =
          host_row_wavefront_prime_bitmaps +
          static_cast<size_t>(row) * bitmap_words;
      for (uint32_t word = 0u; word < bitmap_words; ++word) {
        const uint32_t bits = row_words[word];
        if (bits == 0u)
          continue;
        for (uint32_t bit = 0u; bit < 32u; ++bit) {
          if ((bits & (UINT32_C(1) << bit)) == 0u)
            continue;
          const uint32_t offset = word * 32u + bit;
          if (offset >= window_size) {
            throw std::runtime_error(
                "row-wavefront retirement bitmap exceeds its window");
          }
          owned_candidates.emplace_back(
              std::make_unique<ScopedMpz>());
          mpz_add_ui(
              owned_candidates.back()->value,
              row_base.value,
              offset);
          candidate_inputs.push_back(
              owned_candidates.back()->value);
          candidate_rows.push_back(row);
        }
      }
    }

    if (candidate_inputs.size() >
        std::numeric_limits<uint32_t>::max()) {
      throw std::overflow_error(
          "row-wavefront retirement batch exceeds uint32");
    }
    last_row_wavefront_certification_inputs =
        static_cast<uint32_t>(candidate_inputs.size());
    if (candidate_inputs.empty())
      return 0u;

    std::vector<Gmp630PrpClassification> classifications;
    try {
      classifications = classify_gmp630_candidates(candidate_inputs);
    } catch (...) {
      classifications.clear();
    }
    for (size_t index = 0u;
         index < candidate_inputs.size();
         ++index) {
      bool probable = false;
      bool classified = false;
      if (index < classifications.size() &&
          classifications[index].source_index == index) {
        if (classifications[index].verdict ==
            Gmp630PrpVerdict::Gmp630Probable) {
          probable = true;
          classified = true;
        } else if (classifications[index].verdict ==
                   Gmp630PrpVerdict::Composite) {
          classified = true;
        }
      }
      if (!classified) {
        probable =
            mpz_probab_prime_p(candidate_inputs[index], 25) != 0;
      }
      if (!probable)
        replay_rows[candidate_rows[index]] = 1u;
    }
    return static_cast<uint32_t>(std::count(
        replay_rows.begin(), replay_rows.end(), uint8_t{1u}));
  }

  /*
   * Convert the complete base-2-positive bitmap into the canonical GMP-6.3
   * probable-prime bitmap in one dense CUDA classification wave.  Unlike the
   * rotating-anchor experiment this retains every CRT coordinate and therefore
   * every possible consecutive-prime pair.  Composite classifications clear
   * only their own bit; malformed/unknown items fail open through the pinned
   * host predicate before any bit may remain set.
   */
  uint32_t classify_full_exact_prime_bitmap(uint64_t origin) {
    const size_t word_count =
        static_cast<size_t>(options.hazards) * bitmap_words;
    ensure_row_wavefront_prime_bitmap_capacity(word_count);
    CUDA_CHECK(cudaMemcpy(
        host_row_wavefront_prime_bitmaps,
        device_prime_bitmaps,
        word_count * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));

    std::vector<std::unique_ptr<ScopedMpz>> owned_candidates;
    std::vector<mpz_srcptr> candidate_inputs;
    std::vector<uint32_t> candidate_rows;
    std::vector<uint32_t> candidate_offsets;
    ScopedMpz hazard;
    ScopedMpz row_base;
    for (uint32_t row = 0u; row < options.hazards; ++row) {
      const uint32_t *const row_words =
          host_row_wavefront_prime_bitmaps +
          static_cast<size_t>(row) * bitmap_words;
      bool row_has_positive = false;
      for (uint32_t word = 0u; word < bitmap_words; ++word) {
        if (row_words[word] != 0u) {
          row_has_positive = true;
          break;
        }
      }
      if (!row_has_positive)
        continue;

      const uint64_t hazard_index = origin + row;
      mpz_import(
          hazard.value,
          1u,
          -1,
          sizeof(hazard_index),
          0,
          0,
          &hazard_index);
      mpz_mul(row_base.value, hazard.value, step_big);
      mpz_add(row_base.value, row_base.value, base);
      for (uint32_t word = 0u; word < bitmap_words; ++word) {
        uint32_t bits = row_words[word];
        while (bits != 0u) {
          uint32_t bit = 0u;
          while ((bits & (UINT32_C(1) << bit)) == 0u)
            ++bit;
          bits &= bits - 1u;
          const uint32_t offset = word * 32u + bit;
          if (offset >= window_size) {
            throw std::runtime_error(
                "full exact bitmap exceeds its CRT window");
          }
          owned_candidates.emplace_back(
              std::make_unique<ScopedMpz>());
          mpz_add_ui(
              owned_candidates.back()->value,
              row_base.value,
              offset);
          candidate_inputs.push_back(
              owned_candidates.back()->value);
          candidate_rows.push_back(row);
          candidate_offsets.push_back(offset);
        }
      }
    }

    if (candidate_inputs.size() >
        std::numeric_limits<uint32_t>::max()) {
      throw std::overflow_error(
          "full exact bitmap batch exceeds uint32");
    }
    if (candidate_inputs.empty()) {
      const uint32_t zero = 0u;
      CUDA_CHECK(cudaMemcpy(
          device_positive_count,
          &zero,
          sizeof(zero),
          cudaMemcpyHostToDevice));
      host_positive_count = 0u;
      return 0u;
    }

    std::vector<Gmp630PrpClassification> classifications;
    try {
      classifications = classify_gmp630_candidates(candidate_inputs);
    } catch (...) {
      classifications.clear();
    }

    uint32_t exact_positive_count = 0u;
    for (size_t index = 0u; index < candidate_inputs.size(); ++index) {
      bool probable = false;
      bool classified = false;
      if (index < classifications.size() &&
          classifications[index].source_index == index) {
        if (classifications[index].verdict ==
            Gmp630PrpVerdict::Gmp630Probable) {
          probable = true;
          classified = true;
        } else if (classifications[index].verdict ==
                   Gmp630PrpVerdict::Composite) {
          classified = true;
        }
      }
      if (!classified) {
        probable =
            mpz_probab_prime_p(candidate_inputs[index], 25) != 0;
      }
      if (probable) {
        ++exact_positive_count;
        continue;
      }
      const uint32_t row = candidate_rows[index];
      const uint32_t offset = candidate_offsets[index];
      host_row_wavefront_prime_bitmaps[
          static_cast<size_t>(row) * bitmap_words +
          (offset >> 5u)] &=
          ~(UINT32_C(1) << (offset & 31u));
    }

    CUDA_CHECK(cudaMemcpy(
        device_prime_bitmaps,
        host_row_wavefront_prime_bitmaps,
        word_count * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_positive_count,
        &exact_positive_count,
        sizeof(exact_positive_count),
        cudaMemcpyHostToDevice));
    host_positive_count = exact_positive_count;
    return static_cast<uint32_t>(candidate_inputs.size());
  }

  /*
   * PACER changes the unit of work instead of merely reordering the full
   * sieve.  A deliberately shallow exact factor front end first removes the
   * cheapest composite coordinates, then one persistent rank-major base-2
   * service searches the remaining domain.  On the qualified S512 corpus a
   * 262144-prime prefix cuts the first-witness Euler work from about 48.7 to
   * about 19 tests/row while touching only 1.64% of the historical 16M-prime
   * factor domain.
   *
   * The negotiated row-decision invariant is exactly the authenticated
   * base-2 Euler-Jacobi observation stream (ABI v2), not GMP's stronger
   * endpoint probable-prime predicate.  Reconstructing every winning row and
   * running the pinned GMP-6.3 endpoint classifier here repeated stronger work
   * that neither proves nor belongs to this screening decision.  The exact
   * CGBN result is therefore the production authority.  An explicit audit
   * mode exhaustively recomputes the complete row decision with GMP mpz_powm;
   * any disagreement still falls open to the untouched full path.
   */
  bool try_exact_pacer_presieve(uint64_t origin) {
    pacer_abi_row_decisions_ready = false;
    if (crt_pacer_probe_count == 0u)
      return false;
    const uint32_t probe_count = std::min<uint32_t>(
        crt_pacer_probe_count,
        static_cast<uint32_t>(sparse_crt_offsets.size()));
    if (probe_count == 0u)
      return false;

    /* PACER never consumes the OCC repair bitmap.  Keep the ordinary macro
     * cache available as an exact prefix cache, but invalidate the independent
     * repair transaction so a PACER success cannot leave it live. */
    occ_zero_repair_cache.invalidate();
    const uint32_t probe_words = (probe_count + 31u) / 32u;
    const size_t probe_bitmap_bytes =
        static_cast<size_t>(options.hazards) * probe_words *
        sizeof(uint32_t);

    const uint32_t prefilter_end = std::min<uint32_t>(
        crt_pacer_prefilter_prime_count, active_sieve_primes);
    const uint32_t sparse_first = sparse_crt_dividing_prime_count;
    const uint32_t split = std::min<uint32_t>(
        prefilter_end,
        std::max<uint32_t>(sparse_first, combined_first_prime));
    gapminer_cuda_detail::SparseCrtMacroSieveKey prefix_key;
    prefix_key.binding_epoch = sparse_crt_binding_epoch;
    prefix_key.hazard_space = hazard_space;
    prefix_key.consumer_rows = options.hazards;
    prefix_key.window_size = window_size;
    prefix_key.bitmap_words = probe_words;
    prefix_key.sparse_bitmap_words = probe_words;
    prefix_key.sparse_rank_count = probe_count;
    prefix_key.dividing_prime_count = sparse_first;
    prefix_key.active_sieve_primes = prefilter_end;
    prefix_key.combined_first_prime = split;
    prefix_key.sieve_core_tag =
        crt_pacer_negative_plane_cache_enabled
            ? 0x105u
            : (crt_pacer_sparse_tail_calendar_enabled ? 0x104u : 4u);
    gapminer_cuda_detail::SparseCrtMacroSievePlan prefix_plan{
        gapminer_cuda_detail::SparseCrtMacroSieveAction::kLegacy,
        0u,
        options.hazards};
    if (options.hazards ==
        gapminer_cuda_detail::SparseCrtMacroSieveCache::kConsumerRows) {
      prefix_plan = sparse_crt_macro_sieve_cache.plan(
          crt_sparse_macro_sieve_cache_enabled &&
              sparse_crt_composite_capacity_rows >=
                  sparse_crt_macro_sieve_cache.producer_rows(),
          false,
          origin,
          prefix_key);
    } else {
      sparse_crt_macro_sieve_cache.invalidate();
    }
    const bool produce_prefix =
        prefix_plan.action ==
        gapminer_cuda_detail::SparseCrtMacroSieveAction::kProduce;
    const bool serve_prefix =
        prefix_plan.action ==
        gapminer_cuda_detail::SparseCrtMacroSieveAction::kServe;
    const uint32_t marking_rows = prefix_plan.marking_rows;
    gapminer_cuda_detail::PacerNegativePlaneKey negative_plane_key;
    negative_plane_key.binding_epoch = sparse_crt_binding_epoch;
    negative_plane_key.generation = pacer_negative_plane_generation;
    negative_plane_key.hazard_space = hazard_space;
    negative_plane_key.consumer_rows = options.hazards;
    negative_plane_key.producer_rows =
        pacer_negative_plane_cache.producer_rows();
    negative_plane_key.window_size = window_size;
    negative_plane_key.bitmap_words = probe_words;
    negative_plane_key.rank_count = probe_count;
    negative_plane_key.first_record = sparse_tail_calendar_first_prime;
    negative_plane_key.record_count = sparse_tail_calendar_record_count;
    negative_plane_key.base_mod8 = sparse_tail_calendar_base_mod8;
    negative_plane_key.step_mod8 = sparse_tail_calendar_step_mod8;
    const bool negative_plane_eligible =
        crt_pacer_negative_plane_cache_enabled &&
        device_pacer_negative_plane != nullptr &&
        device_sparse_tail_calendar_records != nullptr &&
        options.hazards == pacer_negative_plane_cache.consumer_rows() &&
        probe_count == kOccZeroRankCount;
    const auto negative_plane_plan = pacer_negative_plane_cache.plan(
        negative_plane_eligible, false, origin, negative_plane_key);
    const bool produce_negative_plane =
        negative_plane_plan.action ==
        gapminer_cuda_detail::PacerNegativePlaneAction::kProduce;
    const bool serve_negative_plane =
        negative_plane_plan.action ==
        gapminer_cuda_detail::PacerNegativePlaneAction::kServe;
    last_pacer_negative_plane_action =
        static_cast<uint32_t>(negative_plane_plan.action);
    last_pacer_negative_plane_slice = negative_plane_plan.slice;
    bool produce_tail_tape = false;
    bool serve_tail_tape = false;
    uint32_t tail_tape_slice = 0u;
    uint32_t tail_tape_event_count = 0u;
    if (crt_pacer_sorted_tail_tape_enabled) {
      if (pacer_tail_tape_valid) {
        const uint64_t expected_origin =
            pacer_tail_tape_origin +
            static_cast<uint64_t>(pacer_tail_tape_next_slice) *
                gapminer_cuda_detail::kPacerTailTapeConsumerRows;
        if (pacer_tail_tape_binding_epoch == sparse_crt_binding_epoch &&
            pacer_tail_tape_next_slice <
                gapminer_cuda_detail::kPacerTailTapeConsumers &&
            origin == expected_origin) {
          serve_tail_tape = true;
          tail_tape_slice = pacer_tail_tape_next_slice;
          tail_tape_event_count = pacer_tail_tape_event_count;
        } else {
          invalidate_pacer_tail_word_tape();
        }
      }
      if (!serve_tail_tape &&
          hazard_space >= gapminer_cuda_detail::kPacerTailTapeRows &&
          origin <= hazard_space -
              gapminer_cuda_detail::kPacerTailTapeRows) {
        produce_tail_tape = true;
      }
    }
    last_sparse_crt_macro_action =
        static_cast<uint32_t>(prefix_plan.action);
    last_sparse_crt_macro_slice = prefix_plan.slice;

    const auto fail_pacer = [&]() {
      pacer_abi_row_decisions_ready = false;
      invalidate_sparse_crt_macro_sieve_cache();
      return false;
    };
    const auto commit_tail_tape = [&]() {
      if (produce_tail_tape) {
        pacer_tail_tape_valid = true;
        pacer_tail_tape_binding_epoch = sparse_crt_binding_epoch;
        pacer_tail_tape_origin = origin;
        pacer_tail_tape_next_slice = 1u;
        pacer_tail_tape_event_count = tail_tape_event_count;
        return true;
      }
      if (!serve_tail_tape)
        return true;
      if (!pacer_tail_tape_valid ||
          pacer_tail_tape_binding_epoch != sparse_crt_binding_epoch ||
          pacer_tail_tape_next_slice != tail_tape_slice ||
          pacer_tail_tape_event_count != tail_tape_event_count) {
        return false;
      }
      ++pacer_tail_tape_next_slice;
      if (pacer_tail_tape_next_slice ==
          gapminer_cuda_detail::kPacerTailTapeConsumers) {
        invalidate_pacer_tail_word_tape();
      }
      return true;
    };
    const auto commit_negative_plane = [&]() {
      if (!produce_negative_plane)
        return true;
      return pacer_negative_plane_cache.commit_producer(
          origin, negative_plane_key);
    };
    if (serve_prefix) {
      const uint32_t *const source =
          device_sparse_crt_composite_bitmaps +
          static_cast<size_t>(prefix_plan.slice) *
              gapminer_cuda_detail::SparseCrtMacroSieveCache::
                  kConsumerRows *
              probe_words;
      CUDA_CHECK(cudaMemcpyAsync(
          device_sparse_crt_composite_bitmaps,
          source,
          probe_bitmap_bytes,
          cudaMemcpyDeviceToDevice,
          cudaStreamPerThread));
    } else {
      CUDA_CHECK(cudaMemset(
          device_sparse_crt_composite_bitmaps,
          0,
          static_cast<size_t>(marking_rows) * probe_words *
              sizeof(uint32_t)));
    }
    CUDA_CHECK(cudaMemset(
        device_sparse_crt_positive_bitmaps, 0, probe_bitmap_bytes));
    CUDA_CHECK(cudaMemset(
        device_sparse_crt_actual_test_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_sparse_crt_stale_generation_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_sparse_crt_integrity_error_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(device_positive_count, 0, sizeof(uint32_t)));

    /*
     * The previous PACER mapping spent almost all of its saved sieve time on
     * base-2 exponentiations for coordinates that a tiny prefix rejects much
     * more cheaply.  Reuse the production factor kernels, but constrain their
     * rank writes to the PACER prefix so partial-probe experiments cannot
     * alias a following row.  This is one GPU dependency chain (prefix mark ->
     * persistent rank queue), with no host inspection or launch-per-rank loop.
     */
    if (!serve_prefix && prefilter_end > sparse_first) {
      prepare_batch_residues<<<
          (prefilter_end + 255u) / 256u, 256u>>>(
              device_primes,
              device_base_residues,
              device_step_residues,
              origin,
              prefilter_end,
              device_batch_base_residues);
      CUDA_CHECK(cudaGetLastError());
      if (split > sparse_first) {
        const dim3 small_grid(
            (split - sparse_first + 127u) / 128u,
            marking_rows,
            1u);
        mark_sparse_crt_composites<<<small_grid, 128u>>>(
            device_primes,
            device_base_residues,
            device_step_residues,
            sparse_first,
            split,
            origin,
            marking_rows,
            device_sparse_crt_rank_by_offset,
            window_size,
            probe_count,
            probe_words,
            device_sparse_crt_composite_bitmaps);
        CUDA_CHECK(cudaGetLastError());
      }
      if (split < prefilter_end) {
        mark_sparse_crt_composites_combined_euclid<<<
            (prefilter_end - split + 255u) / 256u, 256u>>>(
                device_primes,
                device_batch_base_residues,
                device_step_residues,
                split,
                prefilter_end,
                marking_rows,
                device_sparse_crt_rank_by_offset,
                window_size,
                probe_count,
                probe_words,
                device_sparse_crt_composite_bitmaps);
        CUDA_CHECK(cudaGetLastError());
      }
    }
    if (produce_negative_plane) {
      const size_t negative_plane_bytes =
          static_cast<size_t>(pacer_negative_plane_cache.producer_rows()) *
          probe_words * sizeof(uint32_t);
      CUDA_CHECK(cudaMemset(
          device_pacer_negative_plane, 0, negative_plane_bytes));
      /*
       * This is the exact SparseTailFactorCalendar predicate writing a
       * reusable negative plane.  Compatible events stay clear; clear is
       * therefore unresolved and the untouched CGBN path remains authoritative.
       */
      gapminer_cuda_detail::mark_sparse_tail_euler_negatives<<<
          (sparse_tail_calendar_record_count + 127u) / 128u, 128u>>>(
              device_sparse_tail_calendar_records,
              sparse_tail_calendar_record_count,
              device_sparse_crt_rank_by_offset,
              window_size,
              probe_count,
              probe_words,
              origin,
              pacer_negative_plane_cache.producer_rows(),
              sparse_tail_calendar_base_mod8,
              sparse_tail_calendar_step_mod8,
              device_pacer_negative_plane,
              device_sparse_crt_integrity_error_count);
      CUDA_CHECK(cudaGetLastError());
    }
    if (produce_negative_plane || serve_negative_plane) {
      const uint32_t slice_words =
          pacer_negative_plane_cache.consumer_rows() * probe_words;
      const uint32_t *const source = device_pacer_negative_plane +
          static_cast<size_t>(negative_plane_plan.slice) * slice_words;
      or_sparse_crt_bitmaps<<<
          (slice_words + 255u) / 256u, 256u>>>(
              device_sparse_crt_composite_bitmaps,
              source,
              slice_words);
      CUDA_CHECK(cudaGetLastError());
    }
    if (produce_tail_tape) {
      CUDA_CHECK(cudaMemset(
          device_pacer_tail_tape_counts, 0,
          (static_cast<size_t>(sparse_tail_calendar_record_count) + 1u) *
              sizeof(uint32_t)));
      gapminer_cuda_detail::count_sparse_tail_word_events<<<
          (sparse_tail_calendar_record_count + 127u) / 128u, 128u>>>(
              device_sparse_tail_calendar_records,
              sparse_tail_calendar_record_count,
              device_sparse_crt_rank_by_offset,
              window_size,
              probe_count,
              origin,
              gapminer_cuda_detail::kPacerTailTapeRows,
              device_pacer_tail_tape_counts,
              device_sparse_crt_integrity_error_count);
      CUDA_CHECK(cudaGetLastError());
      size_t tape_scan_bytes = pacer_tail_tape_temporary_bytes;
      CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
          device_pacer_tail_tape_temporary,
          tape_scan_bytes,
          device_pacer_tail_tape_counts,
          device_pacer_tail_tape_offsets,
          static_cast<size_t>(sparse_tail_calendar_record_count) + 1u));
      CUDA_CHECK(cudaMemcpy(
          &tail_tape_event_count,
          device_pacer_tail_tape_offsets +
              sparse_tail_calendar_record_count,
          sizeof(tail_tape_event_count),
          cudaMemcpyDeviceToHost));
      if (tail_tape_event_count > pacer_tail_tape_event_capacity)
        return fail_pacer();
      if (tail_tape_event_count != 0u) {
        gapminer_cuda_detail::emit_sparse_tail_word_events<<<
            (sparse_tail_calendar_record_count + 127u) / 128u, 128u>>>(
                device_sparse_tail_calendar_records,
                sparse_tail_calendar_record_count,
                device_sparse_crt_rank_by_offset,
                window_size,
                probe_count,
                probe_words,
                origin,
                gapminer_cuda_detail::kPacerTailTapeRows,
                sparse_tail_calendar_base_mod8,
                sparse_tail_calendar_step_mod8,
                device_pacer_tail_tape_offsets,
                pacer_tail_tape_event_capacity,
                device_pacer_tail_tape_keys_in,
                device_pacer_tail_tape_bits_in,
                device_sparse_crt_integrity_error_count);
        CUDA_CHECK(cudaGetLastError());
        size_t tape_sort_bytes = pacer_tail_tape_temporary_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            device_pacer_tail_tape_temporary,
            tape_sort_bytes,
            device_pacer_tail_tape_keys_in,
            device_pacer_tail_tape_keys_out,
            device_pacer_tail_tape_bits_in,
            device_pacer_tail_tape_bits_out,
            tail_tape_event_count));
        size_t tape_reduce_bytes = pacer_tail_tape_temporary_bytes;
        CUDA_CHECK(cub::DeviceReduce::ReduceByKey(
            device_pacer_tail_tape_temporary,
            tape_reduce_bytes,
            device_pacer_tail_tape_keys_out,
            device_pacer_tail_tape_reduced_keys,
            device_pacer_tail_tape_bits_out,
            device_pacer_tail_tape_reduced_bits,
            device_pacer_tail_tape_reduced_count,
            gapminer_cuda_detail::SparseTailBitwiseOr{},
            tail_tape_event_count));
      } else {
        CUDA_CHECK(cudaMemset(
            device_pacer_tail_tape_reduced_count, 0, sizeof(uint32_t)));
      }
    }
    if ((produce_tail_tape || serve_tail_tape) &&
        tail_tape_event_count != 0u) {
      gapminer_cuda_detail::serve_sparse_tail_word_slice<<<
          (tail_tape_event_count + 255u) / 256u, 256u>>>(
              device_pacer_tail_tape_reduced_keys,
              device_pacer_tail_tape_reduced_bits,
              device_pacer_tail_tape_reduced_count,
              tail_tape_event_count,
              tail_tape_slice,
              probe_words,
              device_sparse_crt_composite_bitmaps,
              device_sparse_crt_integrity_error_count);
      CUDA_CHECK(cudaGetLastError());
    } else if (!serve_prefix && !produce_negative_plane &&
               !serve_negative_plane &&
               crt_pacer_sparse_tail_calendar_enabled) {
      gapminer_cuda_detail::mark_sparse_tail_euler_negatives<<<
          (sparse_tail_calendar_record_count + 127u) / 128u, 128u>>>(
              device_sparse_tail_calendar_records,
              sparse_tail_calendar_record_count,
              device_sparse_crt_rank_by_offset,
              window_size,
              probe_count,
              probe_words,
              origin,
              marking_rows,
              sparse_tail_calendar_base_mod8,
              sparse_tail_calendar_step_mod8,
              device_sparse_crt_composite_bitmaps,
              device_sparse_crt_integrity_error_count);
      CUDA_CHECK(cudaGetLastError());
    }

    ++last_sparse_crt_generation;
    if (last_sparse_crt_generation == 0u)
      ++last_sparse_crt_generation;
    initialize_sparse_crt_row_states<<<
        (options.hazards + 127u) / 128u, 128u>>>(
            device_sparse_crt_composite_bitmaps,
            options.hazards,
            probe_count,
            probe_words,
            last_sparse_crt_generation,
            device_sparse_crt_row_generations,
            device_sparse_crt_row_remaining,
            device_sparse_crt_row_dispositions);
    CUDA_CHECK(cudaGetLastError());
    initialize_sparse_crt_queue<<<1u, 1u>>>(
        device_sparse_crt_queue,
        last_sparse_crt_generation,
        static_cast<unsigned long long>(probe_count) * options.hazards);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(event_after_sieve));

    if (crt_sparse_warp_row_enabled) {
      fermat_sparse_crt_warp_row_windowed<
          768u, 8u, 5u, true, false, true>
          <<<options.hazards, 128u>>>(
              report,
              reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
              reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
              device_sparse_crt_offsets,
              probe_count,
              device_sparse_crt_composite_bitmaps,
              probe_words,
              origin,
              options.hazards,
              last_sparse_crt_generation,
              device_sparse_crt_row_generations,
              device_sparse_crt_row_remaining,
              device_sparse_crt_row_dispositions,
              device_sparse_crt_positive_bitmaps,
              device_sparse_crt_actual_test_count,
              device_positive_count,
              device_sparse_crt_stale_generation_count);
    } else {
#if GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE
    fermat_sparse_crt_rank_queue_native_cios_s512
        <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
            reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
            reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
            device_sparse_crt_offsets,
            probe_count,
            device_sparse_crt_composite_bitmaps,
            probe_words,
            options.hazards,
            last_sparse_crt_generation,
            device_sparse_crt_queue,
            device_sparse_crt_row_generations,
            device_sparse_crt_row_remaining,
            device_sparse_crt_row_dispositions,
            device_sparse_crt_positive_bitmaps,
            device_sparse_crt_actual_test_count,
            device_positive_count,
            device_sparse_crt_stale_generation_count,
            device_sparse_crt_integrity_error_count);
#elif GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
    fermat_sparse_crt_rank_queue_windowed<
        kWizzQualifiedBits, 8u, 5u, true, false, false, false, true>
        <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
            report,
            reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base),
            reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step),
            device_sparse_crt_offsets,
            probe_count,
            device_sparse_crt_composite_bitmaps,
            probe_words,
            origin,
            options.hazards,
            last_sparse_crt_generation,
            device_sparse_crt_queue,
            device_sparse_crt_row_generations,
            device_sparse_crt_row_remaining,
            device_sparse_crt_row_dispositions,
            device_sparse_crt_positive_bitmaps,
            device_sparse_crt_actual_test_count,
            device_positive_count,
            device_sparse_crt_stale_generation_count);
#else
    if (crt_sparse_binary_exponent_enabled) {
      fermat_sparse_crt_rank_queue_windowed<
          768u, 8u, 5u, true, false, false, false, true>
          <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
              report,
              reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
              reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
              device_sparse_crt_offsets,
              probe_count,
              device_sparse_crt_composite_bitmaps,
              probe_words,
              origin,
              options.hazards,
              last_sparse_crt_generation,
              device_sparse_crt_queue,
              device_sparse_crt_row_generations,
              device_sparse_crt_row_remaining,
              device_sparse_crt_row_dispositions,
              device_sparse_crt_positive_bitmaps,
              device_sparse_crt_actual_test_count,
              device_positive_count,
              device_sparse_crt_stale_generation_count);
    } else {
      fermat_sparse_crt_rank_queue_windowed<
          768u, 8u, 5u, true, false, false, false, false>
          <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
              report,
              reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
              reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
              device_sparse_crt_offsets,
              probe_count,
              device_sparse_crt_composite_bitmaps,
              probe_words,
              origin,
              options.hazards,
              last_sparse_crt_generation,
              device_sparse_crt_queue,
              device_sparse_crt_row_generations,
              device_sparse_crt_row_remaining,
              device_sparse_crt_row_dispositions,
              device_sparse_crt_positive_bitmaps,
              device_sparse_crt_actual_test_count,
              device_positive_count,
              device_sparse_crt_stale_generation_count);
    }
#endif
    }
    CUDA_CHECK(cudaGetLastError());

    const bool complete_domain =
        probe_count == static_cast<uint32_t>(sparse_crt_offsets.size());
    const uint32_t decision_words = (options.hazards + 31u) / 32u;
    CUDA_CHECK(cudaMemset(
        device_pacer_finalize_summary, 0, sizeof(PacerFinalizeSummary)));
    finalize_pacer_rows_to_abi<<<decision_words, 32u>>>(
        device_sparse_crt_positive_bitmaps,
        options.hazards,
        probe_count,
        probe_words,
        last_sparse_crt_generation,
        device_sparse_crt_row_generations,
        device_sparse_crt_row_remaining,
        device_sparse_crt_row_dispositions,
        complete_domain,
        device_candidate_offsets,
        device_pacer_finalize_summary);
    CUDA_CHECK(cudaGetLastError());
    snapshot_pacer_finalize_summary<<<1u, 1u>>>(
        device_sparse_crt_actual_test_count,
        device_positive_count,
        device_sparse_crt_stale_generation_count,
        device_sparse_crt_integrity_error_count,
        device_pacer_finalize_summary);
    CUDA_CHECK(cudaGetLastError());

    const auto fused_summary_d2h_started =
        std::chrono::steady_clock::now();
    PacerFinalizeSummary fused_summary{};
    CUDA_CHECK(cudaMemcpy(
        &fused_summary,
        device_pacer_finalize_summary,
        sizeof(fused_summary),
        cudaMemcpyDeviceToHost));
    last_input_count_d2h_wall_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            fused_summary_d2h_started).count();
    if (fused_summary.stale_generation_count != 0u ||
        fused_summary.integrity_error_count != 0u ||
        fused_summary.reconstructed_positive_count !=
            fused_summary.physical_positive_count ||
        fused_summary.terminal_nonempty_rows > options.hazards ||
        fused_summary.physical_positive_count <
            fused_summary.terminal_nonempty_rows) {
      return fail_pacer();
    }

    /*
     * Production consumes the already-packed ABI bitmap in
     * collect_crt_blockers.  Only the explicit differential audit retains
     * the former full D2H -> CPU decision -> H2D path as an oracle.
     */
    std::vector<uint32_t> fused_empty_words;
    if (!crt_pacer_gmp_euler_audit_enabled) {
      host_candidate_count = fused_summary.actual_test_count;
      host_positive_count = fused_summary.terminal_nonempty_rows;
      pacer_abi_row_decisions_ready = true;
      CUDA_CHECK(cudaEventRecord(event_after_fermat));
      CUDA_CHECK(cudaEventSynchronize(event_after_fermat));

      float sieve_milliseconds = 0.0f;
      float fermat_milliseconds = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(
          &sieve_milliseconds, event_start, event_after_sieve));
      CUDA_CHECK(cudaEventElapsedTime(
          &fermat_milliseconds, event_after_sieve, event_after_fermat));
      last_sieve_gpu_seconds =
          static_cast<double>(sieve_milliseconds) / 1000.0;
      last_fermat_gpu_seconds =
          static_cast<double>(fermat_milliseconds) / 1000.0;
      host_modeled_hazard_sum = 0.0;
      host_equivalent_prime_sum = 0.0;
      host_qualified_gap_count = 0u;
      host_maximum_gap = 0u;
      host_progressive_crt_required_tests = 0u;
      host_gap_start_count = 0u;
      host_gap_open_tail_count = 0u;
      host_gap_selection_discontinuity_count = 0u;
      host_gap_selected_run_count = 0u;
      host_gap_anchor_count = 0u;
      host_gap_provisional_count = 0u;
      host_gap_sparse_overflow = 0u;
      if (produce_prefix &&
          !sparse_crt_macro_sieve_cache.commit_producer(
              origin, prefix_key)) {
        return fail_pacer();
      }
      if (!commit_negative_plane())
        return fail_pacer();
      if (!commit_tail_tape())
        return fail_pacer();
      if (produce_prefix)
        ++sparse_crt_macro_productions;
      else if (serve_prefix)
        ++sparse_crt_macro_serves;
      else
        ++sparse_crt_macro_legacy_batches;
      if (produce_negative_plane)
        ++pacer_negative_plane_productions;
      else if (serve_negative_plane)
        ++pacer_negative_plane_serves;
      else if (crt_pacer_negative_plane_cache_enabled ||
               crt_sparse_dense_negative_plane_cache_enabled)
        ++pacer_negative_plane_legacy_batches;
      return true;
    }

    fused_empty_words.resize(decision_words, 0u);
    CUDA_CHECK(cudaMemcpy(
        fused_empty_words.data(),
        device_candidate_offsets,
        static_cast<size_t>(decision_words) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));

    const auto d2h_started = std::chrono::steady_clock::now();
    std::vector<uint32_t> probe_bitmaps(
        static_cast<size_t>(options.hazards) * probe_words, 0u);
    uint32_t actual_tests = 0u;
    uint32_t counted_positives = 0u;
    uint32_t stale_generations = 0u;
    uint32_t integrity_errors = 0u;
    std::vector<uint64_t> row_generations(options.hazards, 0u);
    std::vector<uint32_t> row_remaining(options.hazards, 0u);
    std::vector<uint32_t> row_dispositions(
        options.hazards, kSparseCrtRowActive);
    std::vector<uint32_t> audit_composite_bitmaps;
    if (crt_pacer_gmp_euler_audit_enabled) {
      audit_composite_bitmaps.resize(
          static_cast<size_t>(options.hazards) * probe_words, 0u);
      CUDA_CHECK(cudaMemcpy(
          audit_composite_bitmaps.data(),
          device_sparse_crt_composite_bitmaps,
          probe_bitmap_bytes,
          cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaMemcpy(
        probe_bitmaps.data(),
        device_sparse_crt_positive_bitmaps,
        probe_bitmap_bytes,
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &actual_tests,
        device_sparse_crt_actual_test_count,
        sizeof(actual_tests),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &counted_positives,
        device_positive_count,
        sizeof(counted_positives),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &stale_generations,
        device_sparse_crt_stale_generation_count,
        sizeof(stale_generations),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &integrity_errors,
        device_sparse_crt_integrity_error_count,
        sizeof(integrity_errors),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        row_generations.data(),
        device_sparse_crt_row_generations,
        static_cast<size_t>(options.hazards) * sizeof(uint64_t),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        row_remaining.data(),
        device_sparse_crt_row_remaining,
        static_cast<size_t>(options.hazards) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        row_dispositions.data(),
        device_sparse_crt_row_dispositions,
        static_cast<size_t>(options.hazards) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost));
    last_input_count_d2h_wall_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - d2h_started).count();
    if (stale_generations != 0u || integrity_errors != 0u)
      return fail_pacer();

    std::vector<uint32_t> selected_ranks(options.hazards, UINT32_MAX);
    std::vector<uint32_t> selected_rows;
    selected_rows.reserve(options.hazards);
    uint32_t bitmap_positives = 0u;
    for (uint32_t row = 0u; row < options.hazards; ++row) {
      if (row_generations[row] != last_sparse_crt_generation)
        return fail_pacer();
      const uint32_t *const words =
          probe_bitmaps.data() + static_cast<size_t>(row) * probe_words;
      uint32_t row_positives = 0u;
      for (uint32_t word = 0u; word < probe_words; ++word) {
        uint32_t bits = words[word];
        if (word + 1u == probe_words && (probe_count & 31u) != 0u)
          bits &= (1u << (probe_count & 31u)) - 1u;
        uint32_t popcount_bits = bits;
        while (popcount_bits != 0u) {
          popcount_bits &= popcount_bits - 1u;
          ++bitmap_positives;
          ++row_positives;
        }
        if (selected_ranks[row] == UINT32_MAX && bits != 0u) {
          uint32_t bit_index = 0u;
          while ((bits & 1u) == 0u) {
            bits >>= 1u;
            ++bit_index;
          }
          selected_ranks[row] = word * 32u +
                                bit_index;
        }
      }
      if (selected_ranks[row] == UINT32_MAX) {
        /*
         * With the complete 761-rank domain, exhausting every candidate is
         * itself an exact EMPTY certificate.  Treating that certificate as
         * a batch failure would reintroduce the entire sieve for one empty
         * row and erase the useful consequence of PACER.
         */
        if (!complete_domain || row_positives != 0u ||
            row_remaining[row] != 0u ||
            row_dispositions[row] != kSparseCrtRowEmpty) {
          return fail_pacer();
        }
      } else {
        if (row_positives == 0u ||
            row_dispositions[row] != kSparseCrtRowNonempty) {
          return fail_pacer();
        }
        selected_rows.push_back(row);
      }
    }
    if (bitmap_positives != counted_positives)
      return fail_pacer();

    if (crt_pacer_gmp_euler_audit_enabled) {
      ScopedMpz row_base;
      ScopedMpz hazard_value;
      ScopedMpz candidate;
      ScopedMpz exponent;
      ScopedMpz residue;
      ScopedMpz expected;
      uint64_t audited_survivors = 0u;
      uint32_t audit_mismatches = 0u;
      uint32_t abi_bit_mismatches = 0u;
      std::vector<uint32_t> expected_empty_words(decision_words, 0u);
      for (uint32_t row = 0u; row < options.hazards; ++row) {
        if (selected_ranks[row] == UINT32_MAX)
          expected_empty_words[row >> 5u] |= 1u << (row & 31u);
      }
      for (uint32_t word = 0u; word < decision_words; ++word) {
        uint32_t differing =
            fused_empty_words[word] ^ expected_empty_words[word];
        while (differing != 0u) {
          differing &= differing - 1u;
          ++abi_bit_mismatches;
        }
      }
      audit_mismatches += abi_bit_mismatches;
      for (uint32_t row = 0u; row < options.hazards; ++row) {
        const uint64_t hazard = origin + row;
        mpz_import(
            hazard_value.value, 1u, -1, sizeof(hazard), 0, 0, &hazard);
        mpz_mul(row_base.value, hazard_value.value, step_big);
        mpz_add(row_base.value, row_base.value, base);
        bool oracle_nonempty = false;
        const uint32_t *const composite_words =
            audit_composite_bitmaps.data() +
            static_cast<size_t>(row) * probe_words;
        const uint32_t *const positive_words =
            probe_bitmaps.data() +
            static_cast<size_t>(row) * probe_words;
        for (uint32_t rank = 0u; rank < probe_count; ++rank) {
          const uint32_t mask = 1u << (rank & 31u);
          const bool prefix_composite =
              (composite_words[rank >> 5u] & mask) != 0u;
          const bool gpu_positive =
              (positive_words[rank >> 5u] & mask) != 0u;
          if (prefix_composite) {
            if (gpu_positive)
              ++audit_mismatches;
            continue;
          }
          ++audited_survivors;
          mpz_add_ui(
              candidate.value,
              row_base.value,
              sparse_crt_offsets[rank]);
          const bool oracle_positive =
              gmp_base_two_euler_jacobi(
                  candidate.value,
                  exponent.value,
                  residue.value,
                  expected.value);
          oracle_nonempty = oracle_nonempty || oracle_positive;
          // Differential audit is exact in both directions.  A missing GPU
          // positive can otherwise remain hidden whenever another rank keeps
          // the same row non-empty.
          if (gpu_positive != oracle_positive)
            ++audit_mismatches;
        }
        const bool gpu_nonempty =
            selected_ranks[row] != UINT32_MAX;
        if (gpu_nonempty != oracle_nonempty)
          ++audit_mismatches;
      }
      std::cerr
          << "CUDA_CRT_PACER_GMP_EULER_AUDIT"
          << " origin=" << origin
          << " rows=" << options.hazards
          << " ranks=" << probe_count
          << " survivors=" << audited_survivors
          << " gpu_positives=" << bitmap_positives
          << " abi_bit_mismatches=" << abi_bit_mismatches
          << " mismatches=" << audit_mismatches
          << '\n';
      if (audit_mismatches != 0u) {
        throw std::runtime_error(
            "CRT PACER GMP Euler audit found a GPU/oracle divergence");
      }
    }

    const size_t full_bitmap_words =
        static_cast<size_t>(options.hazards) * sparse_crt_bitmap_words;
    std::vector<uint32_t> exact_positive_bitmaps(full_bitmap_words, 0u);
    std::vector<uint32_t> dispositions(
        options.hazards, kSparseCrtRowEmpty);
    for (const uint32_t row : selected_rows) {
      const uint32_t rank = selected_ranks[row];
      exact_positive_bitmaps[
          static_cast<size_t>(row) * sparse_crt_bitmap_words +
          (rank >> 5u)] = 1u << (rank & 31u);
      dispositions[row] = kSparseCrtRowNonempty;
    }
    std::vector<uint32_t> remaining(options.hazards, 0u);
    CUDA_CHECK(cudaMemcpy(
        device_sparse_crt_positive_bitmaps,
        exact_positive_bitmaps.data(),
        full_bitmap_words * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_sparse_crt_row_dispositions,
        dispositions.data(),
        static_cast<size_t>(options.hazards) * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_sparse_crt_row_remaining,
        remaining.data(),
        static_cast<size_t>(options.hazards) * sizeof(uint32_t),
        cudaMemcpyHostToDevice));
    host_candidate_count = actual_tests;
    host_positive_count =
        static_cast<uint32_t>(selected_rows.size());
    CUDA_CHECK(cudaMemcpy(
        device_positive_count,
        &host_positive_count,
        sizeof(host_positive_count),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(event_after_fermat));
    CUDA_CHECK(cudaEventSynchronize(event_after_fermat));

    float sieve_milliseconds = 0.0f;
    float fermat_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &sieve_milliseconds, event_start, event_after_sieve));
    CUDA_CHECK(cudaEventElapsedTime(
        &fermat_milliseconds, event_after_sieve, event_after_fermat));
    last_sieve_gpu_seconds =
        static_cast<double>(sieve_milliseconds) / 1000.0;
    last_fermat_gpu_seconds =
        static_cast<double>(fermat_milliseconds) / 1000.0;
    host_modeled_hazard_sum = 0.0;
    host_equivalent_prime_sum = 0.0;
    host_qualified_gap_count = 0u;
    host_maximum_gap = 0u;
    host_progressive_crt_required_tests = 0u;
    host_gap_start_count = 0u;
    host_gap_open_tail_count = 0u;
    host_gap_selection_discontinuity_count = 0u;
    host_gap_selected_run_count = 0u;
    host_gap_anchor_count = 0u;
    host_gap_provisional_count = 0u;
    host_gap_sparse_overflow = 0u;
    if (produce_prefix &&
        !sparse_crt_macro_sieve_cache.commit_producer(
            origin, prefix_key)) {
      return fail_pacer();
    }
    if (!commit_negative_plane())
      return fail_pacer();
    if (!commit_tail_tape())
      return fail_pacer();
    if (produce_prefix)
      ++sparse_crt_macro_productions;
    else if (serve_prefix)
      ++sparse_crt_macro_serves;
    else
      ++sparse_crt_macro_legacy_batches;
    if (produce_negative_plane)
      ++pacer_negative_plane_productions;
    else if (serve_negative_plane)
      ++pacer_negative_plane_serves;
    else if (crt_pacer_negative_plane_cache_enabled ||
             crt_sparse_dense_negative_plane_cache_enabled)
      ++pacer_negative_plane_legacy_batches;
    return true;
  }

  uint32_t execute(uint64_t origin,
                   bool checked,
                   bool copy_native_outputs,
                   bool allow_row_wavefront = false) {
    // Diagnostic-only progress markers. They add no device synchronization and
    // stay silent unless the isolated CUDA contract test opts in explicitly.
    static const bool trace_execute_stages = []() {
      const char *const value = std::getenv("GAPMINER_CUDA_EXECUTE_TRACE");
      return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    const auto trace_execute_stage = [&](const char *stage) {
      if (trace_execute_stages)
        std::cerr << "CUDA_EXECUTE_TRACE stage=" << stage
                  << " checked=" << checked << std::endl;
    };
    trace_execute_stage("begin");
    const bool external_independent_gap_rows =
        options.mode == "gpu" && options.external_crt_range &&
        options.external_crt_independent_gap_rows;
    const bool persistent_sparse_frontier =
        crt_persistent_edge_frontier_enabled &&
        external_independent_gap_rows;
    const bool produce_gap_candidates =
        options.mode == "gpu" &&
        (!options.external_crt_range ||
         external_independent_gap_rows);
    pacer_abi_row_decisions_ready = false;
    last_sparse_crt_macro_action = 0u;
    last_sparse_crt_macro_slice = 0u;
    last_pacer_negative_plane_action = 0u;
    last_pacer_negative_plane_slice = 0u;
    last_occ_zero_repair_action = 0u;
    last_occ_zero_repair_slice = 0u;
    last_input_count_d2h_wall_seconds = 0.0;
    last_native_output_d2h_wall_seconds = 0.0;
    last_bitmap_frontier_control_d2h_wall_seconds = 0.0;
    last_bitmap_frontier_planned_epochs = 0u;
    last_bitmap_frontier_executed_epochs = 0u;
    last_bitmap_frontier_control_copies = 0u;
    last_row_wavefront_certification_inputs = 0u;
    last_row_wavefront_exact_fallbacks = 0u;
    persistent_edge_frontier_ready = false;
    host_persistent_edge_actual_tests = 0u;
    host_persistent_edge_covered_rows = 0u;
    host_persistent_edge_fallback_rows = 0u;
    host_persistent_edge_certified_candidates = 0u;
    host_persistent_edge_hostile_replay_tests = 0u;
    host_persistent_edge_row_dispositions.clear();
    host_persistent_edge_left_anchors.clear();
    host_persistent_edge_right_anchors.clear();
    CUDA_CHECK(cudaEventRecord(event_start));
    CUDA_CHECK(cudaMemset(device_positive_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_modeled_hazard_sum, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(
        device_equivalent_prime_sum, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(
        device_qualified_gap_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(device_maximum_gap, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_gap_open_tail_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_gap_selection_discontinuity_count,
        0,
        sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_gap_selected_run_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_gap_anchor_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_gap_provisional_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_gap_sparse_overflow, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(
        device_progressive_crt_required_tests,
        0,
        sizeof(unsigned long long)));
    prepare_batch_base<<<1u, 1u>>>(
        static_cast<const uint32_t *>(device_base),
        static_cast<const uint32_t *>(device_step),
        static_cast<uint32_t *>(device_batch_base),
        bigint_bits / 32u,
        origin);
    CUDA_CHECK(cudaGetLastError());
    trace_execute_stage("batch_base_queued");
    const bool sparse_rank_queue =
        crt_sparse_rank_queue_enabled && options.external_crt_range &&
        allow_row_wavefront && !checked &&
        active_fermat_core == "cgbn-window";
    if (!sparse_rank_queue)
      invalidate_sparse_crt_macro_sieve_cache();
    if (sparse_rank_queue) {
      if (selected_hazards != options.hazards) {
        throw std::runtime_error(
            "sparse CRT rank queue requires every requested row");
      }
#if GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
      constexpr uint32_t kSparseQualifiedBits = kWizzQualifiedBits;
#else
      constexpr uint32_t kSparseQualifiedBits = 768u;
#endif
      if (bigint_bits != kSparseQualifiedBits ||
          threads_per_instance != 8u ||
          active_fermat_window_bits != 5u ||
          !full_width_modulus ||
          options.force_generic_base_two ||
          crt_sparse_tpi4_enabled ||
          crt_sparse_shared_window_enabled ||
          crt_sparse_separate_reduction_enabled) {
        throw std::runtime_error(
            "sparse CRT rank queue requires the selected full-width/TPI8/W5 lowering");
      }
#if GAPMINER_CUDA_WIZZ_S1024_ONLY
      if (!crt_sparse_binary_exponent_enabled) {
        throw std::runtime_error(
            "WIZZ S1024 sparse lowering requires the binary-exponent path");
      }
#endif
      if (!persistent_sparse_frontier &&
          try_exact_pacer_presieve(origin))
        return host_candidate_count;
      CUDA_CHECK(cudaMemset(device_positive_count, 0, sizeof(uint32_t)));
      const size_t sparse_bitmap_bytes =
          static_cast<size_t>(options.hazards) *
          sparse_crt_bitmap_words * sizeof(uint32_t);
      constexpr uint32_t kTwoTierTailFirstPrime = 1000000u;
      const bool two_tier_tail =
          crt_sparse_two_tier_tail_enabled;
      const uint32_t marking_prime_count =
          crt_sparse_occ_zero_enabled
              ? static_cast<uint32_t>(occ_zero_indices.size())
              : active_sieve_primes;
      const uint32_t sparse_first =
          crt_sparse_occ_zero_enabled
              ? 0u
              : sparse_crt_dividing_prime_count;
      const uint32_t marking_split =
          crt_sparse_occ_zero_enabled
              ? occ_zero_small_count
              : std::max(sparse_first, combined_first_prime);
      const uint32_t *const marking_primes =
          crt_sparse_occ_zero_enabled
              ? device_occ_zero_primes
              : device_primes;
      const uint32_t *const marking_base_residues =
          crt_sparse_occ_zero_enabled
              ? device_occ_zero_base_residues
              : device_base_residues;
      const uint32_t *const marking_step_residues =
          crt_sparse_occ_zero_enabled
              ? device_occ_zero_step_residues
              : device_step_residues;
      uint32_t *const marking_batch_base_residues =
          crt_sparse_occ_zero_enabled
              ? device_occ_zero_batch_base_residues
              : device_batch_base_residues;
      gapminer_cuda_detail::PacerNegativePlaneKey dense_negative_plane_key;
      dense_negative_plane_key.binding_epoch = sparse_crt_binding_epoch;
      dense_negative_plane_key.generation = pacer_negative_plane_generation;
      dense_negative_plane_key.hazard_space = hazard_space;
      dense_negative_plane_key.consumer_rows = options.hazards;
      dense_negative_plane_key.producer_rows =
          pacer_negative_plane_cache.producer_rows();
      dense_negative_plane_key.window_size = window_size;
      dense_negative_plane_key.bitmap_words = sparse_crt_bitmap_words;
      dense_negative_plane_key.rank_count =
          static_cast<uint32_t>(sparse_crt_offsets.size());
      dense_negative_plane_key.first_record =
          sparse_tail_calendar_first_prime;
      dense_negative_plane_key.record_count =
          sparse_tail_calendar_record_count;
      dense_negative_plane_key.base_mod8 = sparse_tail_calendar_base_mod8;
      dense_negative_plane_key.step_mod8 = sparse_tail_calendar_step_mod8;
      const bool dense_negative_plane_eligible =
          crt_sparse_dense_negative_plane_cache_enabled &&
          device_pacer_negative_plane != nullptr &&
          device_sparse_tail_calendar_records != nullptr &&
          options.hazards == pacer_negative_plane_cache.consumer_rows() &&
          sparse_crt_offsets.size() == kOccZeroRankCount &&
          sparse_tail_calendar_record_count != 0u;
      const auto dense_negative_plane_plan =
          pacer_negative_plane_cache.plan(
              dense_negative_plane_eligible, false, origin,
              dense_negative_plane_key);
      const bool produce_dense_negative_plane =
          dense_negative_plane_plan.action ==
          gapminer_cuda_detail::PacerNegativePlaneAction::kProduce;
      const bool serve_dense_negative_plane =
          dense_negative_plane_plan.action ==
          gapminer_cuda_detail::PacerNegativePlaneAction::kServe;
      if (dense_negative_plane_eligible) {
        last_pacer_negative_plane_action = static_cast<uint32_t>(
            dense_negative_plane_plan.action);
        last_pacer_negative_plane_slice =
            dense_negative_plane_plan.slice;
      }
      gapminer_cuda_detail::SparseCrtMacroSieveKey macro_key;
      macro_key.binding_epoch = sparse_crt_binding_epoch;
      macro_key.hazard_space = hazard_space;
      macro_key.consumer_rows = options.hazards;
      macro_key.window_size = window_size;
      macro_key.bitmap_words = bitmap_words;
      macro_key.sparse_bitmap_words = sparse_crt_bitmap_words;
      macro_key.sparse_rank_count =
          static_cast<uint32_t>(sparse_crt_offsets.size());
      macro_key.dividing_prime_count =
          sparse_first;
      macro_key.active_sieve_primes = marking_prime_count;
      macro_key.combined_first_prime = marking_split;
      macro_key.sieve_core_tag =
          active_sieve_core == "combined" ? 1u : 2u;
      gapminer_cuda_detail::SparseCrtMacroSievePlan macro_plan{
          gapminer_cuda_detail::SparseCrtMacroSieveAction::kLegacy,
          0u,
          options.hazards};
      if (options.hazards ==
          gapminer_cuda_detail::SparseCrtMacroSieveCache::kConsumerRows) {
        macro_plan = sparse_crt_macro_sieve_cache.plan(
            crt_sparse_macro_sieve_cache_enabled &&
                sparse_crt_composite_capacity_rows >=
                    sparse_crt_macro_sieve_cache.producer_rows(),
            false,
            origin,
            macro_key);
      } else {
        invalidate_sparse_crt_macro_sieve_cache();
      }
      const bool produce_macro =
          macro_plan.action ==
          gapminer_cuda_detail::SparseCrtMacroSieveAction::kProduce;
      const bool serve_macro_slice =
          macro_plan.action ==
          gapminer_cuda_detail::SparseCrtMacroSieveAction::kServe;
      const uint32_t marking_rows = macro_plan.marking_rows;
      last_sparse_crt_macro_action =
          static_cast<uint32_t>(macro_plan.action);
      last_sparse_crt_macro_slice = macro_plan.slice;
      if (produce_macro)
        ++sparse_crt_macro_productions;
      else if (serve_macro_slice)
        ++sparse_crt_macro_serves;
      else
        ++sparse_crt_macro_legacy_batches;

      if (serve_macro_slice) {
        const uint32_t *const source =
            device_sparse_crt_composite_bitmaps +
            static_cast<size_t>(macro_plan.slice) *
                gapminer_cuda_detail::SparseCrtMacroSieveCache::
                    kConsumerRows *
                sparse_crt_bitmap_words;
        CUDA_CHECK(cudaMemcpyAsync(
            device_sparse_crt_composite_bitmaps,
            source,
            sparse_bitmap_bytes,
            cudaMemcpyDeviceToDevice,
            cudaStreamPerThread));
      } else {
        CUDA_CHECK(cudaMemset(
            device_sparse_crt_composite_bitmaps,
            0,
            static_cast<size_t>(marking_rows) *
                sparse_crt_bitmap_words * sizeof(uint32_t)));
      }
      CUDA_CHECK(cudaMemset(
          device_sparse_crt_positive_bitmaps, 0, sparse_bitmap_bytes));
      CUDA_CHECK(cudaMemset(
          device_sparse_crt_actual_test_count, 0, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(
          device_sparse_crt_stale_generation_count, 0, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(
          device_sparse_crt_integrity_error_count, 0, sizeof(uint32_t)));

      const uint32_t sparse_marking_count =
          marking_prime_count - sparse_first;
      // S1: preserve the exact factor domain, remove repeated tail setup.
      // Offset 44 was reserved in G4T. This isolated build assigns it only
      // 0=reference, 1=amortized, 2=full bitmap shadow. No thermal admission.
      int astra_s1_mode = 0;
#if defined(_WIN32)
      AstraG2Control* const s1_control = astra_g2_control();
      if (s1_control && options.hazards >= 2048u &&
          options.hazards <= 24576u && active_sieve_core == "combined" &&
          !two_tier_tail && !crt_sparse_occ_zero_enabled &&
          !produce_macro && !serve_macro_slice &&
          !produce_dense_negative_plane && !serve_dense_negative_plane) {
        const LONG selected = InterlockedCompareExchange(
            &s1_control->reserved, 0, 0);
        if (selected < 0 || selected > 4)
          throw std::runtime_error("S1 invalid sieve mode; batch rejected");
        astra_s1_mode = static_cast<int>(selected);
      }
#endif
      // Private selected-row sieve. Pin the generation BEFORE marking: the
      // existing queue commits it below. Unsupported cache paths keep X025.
      uint64_t mithril_next_generation = last_sparse_crt_generation + 1u;
      if (mithril_next_generation == 0u) ++mithril_next_generation;
      const uint32_t mithril_stride = mithril_selection_stride();
      const uint32_t mithril_phase = static_cast<uint32_t>(mithril_next_generation % mithril_stride);
      // Pin startup/qualification semantics at batch entry. A controller may
      // advance while another context still finishes an old shadow batch.
      const int mithril_entry_g2_mode = astra_g2_mode(astra_g2_control());
      const bool mithril_selected_sieve = crt_sparse_dense_tpi4_enabled &&
          !crt_sparse_dense_queue_enabled && active_sieve_core == "combined" &&
          mithril_entry_g2_mode == 1 &&
          (astra_s1_mode == 0 || astra_s1_mode == 1) &&
          !two_tier_tail && !crt_sparse_occ_zero_enabled &&
          !crt_sparse_occ_zero_repair_enabled && !produce_macro && !serve_macro_slice &&
          !produce_dense_negative_plane && !serve_dense_negative_plane &&
          marking_rows == options.hazards;
      // The qualified controller normally enables S6 (mode1). Replace that
      // sieve, not its control map. For a shadow the original chunked sieve is
      // the oracle; otherwise neither original marking route runs below.
      if (mithril_selected_sieve) {astra_s1_mode = 0;astra_hits_valid=false;}
      const std::vector<uint64_t> mithril_sieve_shape{
          marking_rows,mithril_phase,mithril_stride,marking_prime_count,
          window_size,sparse_crt_offsets.size(),sparse_crt_bitmap_words};
      const uint64_t mithril_audit_group =
          sparse_crt_binding_epoch/mithril_audit_epoch_group();
      const bool mithril_cold_shape = mithril_selected_sieve &&
          std::find(mithril_qualified_sieve_shapes.begin(), mithril_qualified_sieve_shapes.end(),
              mithril_sieve_shape) == mithril_qualified_sieve_shapes.end();
      const bool mithril_periodic_due = mithril_selected_sieve &&
          marking_rows == allocated_hazards && marking_rows > mithril_phase &&
          mithril_audit_group != mithril_last_periodic_group &&
          mithril_phase == mithril_audit_group % mithril_stride;
      const bool mithril_sieve_shadow = mithril_cold_shape || mithril_periodic_due;
      const auto mithril_audit_started = std::chrono::steady_clock::now();
      const bool mithril_deep_active = mithril_selected_sieve && mithril_informed_percent() &&
          mithril_selected_deep_sieve_enabled() && marking_prime_count>50000u;
      std::vector<uint32_t> mithril_deep_shadow_reference;
      if ((!mithril_selected_sieve || mithril_sieve_shadow) &&
          !serve_macro_slice && sparse_marking_count != 0u &&
          astra_s1_mode != 1 && astra_s1_mode != 3 && astra_s1_mode != 4) {
        if (two_tier_tail && produce_macro &&
            marking_rows == 4096u &&
            active_sieve_core == "combined") {
          const uint32_t prefix_end = kTwoTierTailFirstPrime;
          const uint32_t prefix_split = std::min<uint32_t>(
              prefix_end, marking_split);
          constexpr uint32_t kMaximumRowsPerPrefixLaunch = 1024u;
          for (uint32_t row_offset = 0u;
               row_offset < marking_rows;
               row_offset += kMaximumRowsPerPrefixLaunch) {
            const uint32_t chunk_rows = std::min<uint32_t>(
                kMaximumRowsPerPrefixLaunch,
                marking_rows - row_offset);
            const uint64_t chunk_origin = origin + row_offset;
            uint32_t *const chunk_bitmaps =
                device_sparse_crt_composite_bitmaps +
                static_cast<size_t>(row_offset) * sparse_crt_bitmap_words;
            prepare_batch_residues<<<
                (prefix_end + 255u) / 256u, 256u>>>(
                    device_primes,
                    device_base_residues,
                    device_step_residues,
                    chunk_origin,
                    prefix_end,
                    device_batch_base_residues);
            CUDA_CHECK(cudaGetLastError());
            const uint32_t small_count = prefix_split - sparse_first;
            if (small_count != 0u) {
              const dim3 small_grid(
                  (small_count + 127u) / 128u,
                  chunk_rows,
                  1u);
              mark_sparse_crt_composites<<<small_grid, 128u>>>(
                  device_primes,
                  device_base_residues,
                  device_step_residues,
                  sparse_first,
                  prefix_split,
                  chunk_origin,
                  chunk_rows,
                   device_sparse_crt_rank_by_offset,
                   window_size,
                   static_cast<uint32_t>(sparse_crt_offsets.size()),
                   sparse_crt_bitmap_words,
                   chunk_bitmaps);
            }
            if (prefix_split < prefix_end) {
              mark_sparse_crt_composites_combined_euclid<<<
                  (prefix_end - prefix_split + 255u) / 256u, 256u>>>(
                      device_primes,
                      device_batch_base_residues,
                      device_step_residues,
                      prefix_split,
                      prefix_end,
                      chunk_rows,
                      device_sparse_crt_rank_by_offset,
                      window_size,
                      static_cast<uint32_t>(sparse_crt_offsets.size()),
                      sparse_crt_bitmap_words,
                      chunk_bitmaps);
            }
            CUDA_CHECK(cudaGetLastError());
          }

          const uint32_t tail_prime_count =
              active_sieve_primes - kTwoTierTailFirstPrime;
          prepare_batch_residues<<<
              (tail_prime_count + 255u) / 256u, 256u>>>(
                  device_primes + kTwoTierTailFirstPrime,
                  device_base_residues + kTwoTierTailFirstPrime,
                  device_step_residues + kTwoTierTailFirstPrime,
                  origin,
                  tail_prime_count,
                  device_batch_base_residues +
                      kTwoTierTailFirstPrime);
          CUDA_CHECK(cudaGetLastError());
          constexpr uint32_t kTailPrimesPerLaunch = 1000000u;
          for (uint32_t first = kTwoTierTailFirstPrime;
               first < active_sieve_primes;
               first += kTailPrimesPerLaunch) {
            const uint32_t end = std::min<uint32_t>(
                active_sieve_primes,
                first + kTailPrimesPerLaunch);
            mark_sparse_crt_composites_combined_euclid<<<
                (end - first + 255u) / 256u, 256u>>>(
                    device_primes,
                    device_batch_base_residues,
                    device_step_residues,
                    first,
                    end,
                    marking_rows,
                    device_sparse_crt_rank_by_offset,
                    window_size,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),
                    sparse_crt_bitmap_words,
                    device_sparse_crt_composite_bitmaps);
            CUDA_CHECK(cudaGetLastError());
          }
        } else {
        /*
         * Keep every producer launch within the already-qualified 1024-row
         * envelope.  Larger runtime geometries are exact concatenations of
         * those launches, avoiding a single 2048/4096-row Windows TDR-sized
         * kernel while retaining one cache transaction and one slice map.
         */
        constexpr uint32_t kMaximumRowsPerMacroMarkingLaunch = 1024u;
        for (uint32_t row_offset = 0u;
             row_offset < marking_rows;
             row_offset += kMaximumRowsPerMacroMarkingLaunch) {
          const uint32_t chunk_rows = std::min<uint32_t>(
              kMaximumRowsPerMacroMarkingLaunch,
              marking_rows - row_offset);
          const uint64_t chunk_origin = origin + row_offset;
          uint32_t *const chunk_bitmaps =
              device_sparse_crt_composite_bitmaps +
              static_cast<size_t>(row_offset) * sparse_crt_bitmap_words;
          if (active_sieve_core == "combined") {
            prepare_batch_residues<<<
                (marking_prime_count + 255u) / 256u, 256u>>>(
                    marking_primes,
                    marking_base_residues,
                    marking_step_residues,
                    chunk_origin,
                    marking_prime_count,
                    marking_batch_base_residues);
            CUDA_CHECK(cudaGetLastError());
            const uint32_t split = marking_split;
            const uint32_t small_count = split - sparse_first;
            if (small_count != 0u) {
              const dim3 small_grid(
                  (small_count + 127u) / 128u,
                  chunk_rows,
                  1u);
              mark_sparse_crt_composites<<<small_grid, 128u>>>(
                  marking_primes,
                  marking_base_residues,
                  marking_step_residues,
                  sparse_first,
                  split,
                  chunk_origin,
                  chunk_rows,
                  device_sparse_crt_rank_by_offset,
                  window_size,
                  static_cast<uint32_t>(sparse_crt_offsets.size()),
                  sparse_crt_bitmap_words,
                  chunk_bitmaps);
            }
            const uint32_t combined_count = marking_prime_count - split;
            if (combined_count != 0u) {
              mark_sparse_crt_composites_combined_euclid<<<
                  (combined_count + 255u) / 256u, 256u>>>(
                      marking_primes,
                      marking_batch_base_residues,
                      marking_step_residues,
                      split,
                      marking_prime_count,
                      chunk_rows,
                      device_sparse_crt_rank_by_offset,
                      window_size,
                      static_cast<uint32_t>(sparse_crt_offsets.size()),
                      sparse_crt_bitmap_words,
                      chunk_bitmaps);
            }
          } else {
            const dim3 grid(
                (sparse_marking_count + 127u) / 128u,
                chunk_rows,
                1u);
            mark_sparse_crt_composites<<<grid, 128u>>>(
                marking_primes,
                marking_base_residues,
                marking_step_residues,
                sparse_first,
                marking_prime_count,
                chunk_origin,
                chunk_rows,
                device_sparse_crt_rank_by_offset,
                window_size,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                sparse_crt_bitmap_words,
                chunk_bitmaps);
          }
          CUDA_CHECK(cudaGetLastError());
        }
        }
      }

      if (mithril_selected_sieve) {
        std::vector<uint32_t> reference;
        if (mithril_sieve_shadow) {
          reference.resize(sparse_bitmap_bytes / sizeof(uint32_t));
          CUDA_CHECK(cudaMemcpy(reference.data(), device_sparse_crt_composite_bitmaps,
              sparse_bitmap_bytes, cudaMemcpyDeviceToHost));
          if(mithril_deep_active){
            // Preserve the independent full-depth oracle for the final selected
            // stage; separately qualify the unchanged shallow score geometry.
            mithril_deep_shadow_reference.swap(reference);
            reference.resize(sparse_bitmap_bytes/sizeof(uint32_t));
            CUDA_CHECK(cudaMemset(device_sparse_crt_composite_bitmaps,0,sparse_bitmap_bytes));
            // The Euclidean return kernel emits at most one offset per row.
            // It is valid only beyond the original small-prime split: p below
            // the window length can divide several offsets within that row.
            // Reuse the independently qualified chunked two-part oracle, NOT
            // the inverse-frontier candidate, for the shallow comparison.
            const uint32_t shallow_split=std::min(marking_split,50000u);
            for(uint32_t row_offset=0u;row_offset<marking_rows;row_offset+=1024u){
              const uint32_t chunk_rows=std::min(1024u,marking_rows-row_offset);
              const uint64_t chunk_origin=origin+row_offset;
              uint32_t* const chunk_bitmap=device_sparse_crt_composite_bitmaps+
                  size_t(row_offset)*sparse_crt_bitmap_words;
              prepare_batch_residues<<<(50000u+255u)/256u,256u>>>(marking_primes,
                  marking_base_residues,marking_step_residues,chunk_origin,50000u,marking_batch_base_residues);
              CUDA_CHECK(cudaGetLastError());
              if(shallow_split>sparse_first){
                const dim3 grid((shallow_split-sparse_first+127u)/128u,chunk_rows,1u);
                mark_sparse_crt_composites<<<grid,128u>>>(marking_primes,
                    marking_base_residues,marking_step_residues,sparse_first,shallow_split,
                    chunk_origin,chunk_rows,device_sparse_crt_rank_by_offset,window_size,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),sparse_crt_bitmap_words,chunk_bitmap);
                CUDA_CHECK(cudaGetLastError());
              }
              if(shallow_split<50000u){
                mark_sparse_crt_composites_combined_euclid<<<(50000u-shallow_split+255u)/256u,256u>>>(
                    marking_primes,marking_batch_base_residues,marking_step_residues,
                    shallow_split,50000u,chunk_rows,device_sparse_crt_rank_by_offset,
                    window_size,static_cast<uint32_t>(sparse_crt_offsets.size()),
                    sparse_crt_bitmap_words,chunk_bitmap);
                CUDA_CHECK(cudaGetLastError());
              }
            }
            CUDA_CHECK(cudaMemcpy(reference.data(),device_sparse_crt_composite_bitmaps,
                sparse_bitmap_bytes,cudaMemcpyDeviceToHost));
          }
        }
        CUDA_CHECK(cudaMemset(device_sparse_crt_composite_bitmaps, 0, sparse_bitmap_bytes));
        prepare_batch_residues<<<(marking_prime_count + 255u) / 256u, 256u>>>(
            marking_primes, marking_base_residues, marking_step_residues,
            origin, marking_prime_count, marking_batch_base_residues);
        CUDA_CHECK(cudaGetLastError());
        const uint32_t selected_count = marking_rows > mithril_phase ?
            1u + (marking_rows - 1u - mithril_phase) / mithril_stride : 0u;
        if(mithril_informed_percent()){
          const bool selected_deep=mithril_selected_deep_sieve_enabled();
          if(mithril_stride!=1u || marking_prime_count<50000u ||
             (!selected_deep&&marking_prime_count!=50000u) || sparse_first!=73u ||
             window_size!=11318u || sparse_crt_offsets.size()!=768u)
            throw std::runtime_error("Inverse frontier requires qualified full 50000-prime P73 domain");
          // Keep the exact original ranking at 50k even when the physical pool is deeper.
          const uint32_t score_prime_count=50000u;
          auto& scratch=mithril_informed_scratch();scratch.ensure_inverse(marking_prime_count);
          mithril_prepare_prime_inverses<<<(score_prime_count-sparse_first+255u)/256u,256u>>>(
              marking_primes,marking_step_residues,sparse_first,score_prime_count,scratch.inverse);
          CUDA_CHECK(cudaGetLastError());
          const uint32_t tasks=(score_prime_count-sparse_first)*static_cast<uint32_t>(sparse_crt_offsets.size());
          mithril_mark_inverse_frontier<<<(tasks+255u)/256u,256u>>>(marking_primes,
              marking_batch_base_residues,scratch.inverse,sparse_first,score_prime_count,
              device_sparse_crt_offsets,static_cast<uint32_t>(sparse_crt_offsets.size()),
              marking_rows,sparse_crt_bitmap_words,device_sparse_crt_composite_bitmaps);
          CUDA_CHECK(cudaGetLastError());
        }else{
        if (selected_count && marking_split > sparse_first) {
          const dim3 grid((marking_split-sparse_first+127u)/128u,selected_count,1u);
          mithril_mark_selected_small<<<grid,128u>>>(marking_primes,
              marking_batch_base_residues,marking_step_residues,sparse_first,
              marking_split,marking_rows,mithril_phase,mithril_stride,device_sparse_crt_rank_by_offset,
              window_size,static_cast<uint32_t>(sparse_crt_offsets.size()),
              sparse_crt_bitmap_words,device_sparse_crt_composite_bitmaps);
          CUDA_CHECK(cudaGetLastError());
        }
        // Bound launch work by primes; never restart the progression per row chunk.
        for (uint32_t first=marking_split; selected_count && first<marking_prime_count;
             first+=131072u) {
          const uint32_t end=std::min(marking_prime_count,first+131072u);
          mithril_mark_selected_euclid<<<(end-first+255u)/256u,256u>>>(marking_primes,
              marking_batch_base_residues,marking_step_residues,first,end,
              marking_rows,mithril_phase,mithril_stride,device_sparse_crt_rank_by_offset,window_size,
              static_cast<uint32_t>(sparse_crt_offsets.size()),sparse_crt_bitmap_words,
              device_sparse_crt_composite_bitmaps);
          CUDA_CHECK(cudaGetLastError());
        }
        }
        if (mithril_sieve_shadow) {
          std::vector<uint32_t> actual(reference.size());
          CUDA_CHECK(cudaMemcpy(actual.data(),device_sparse_crt_composite_bitmaps,
              sparse_bitmap_bytes,cudaMemcpyDeviceToHost));
          const auto mithril_compare_started = std::chrono::steady_clock::now();
          for(uint32_t row=mithril_phase;row<marking_rows;row+=mithril_stride)
            for(uint32_t word=0u;word<sparse_crt_bitmap_words;++word){
              const size_t index=static_cast<size_t>(row)*sparse_crt_bitmap_words+word;
              if(actual[index]!=reference[index]){
                std::ostringstream mismatch;
                mismatch<<"Mithril shallow bitmap mismatch row="<<row<<" word="<<word
                    <<" actual="<<actual[index]<<" reference="<<reference[index]
                    <<" score_primes="<<(mithril_deep_active?50000u:marking_prime_count)
                    <<" physical_primes="<<marking_prime_count;
                throw std::runtime_error(mismatch.str());
              }
            }
          const double mithril_compare_ms = std::chrono::duration<double,std::milli>(
              std::chrono::steady_clock::now()-mithril_compare_started).count();
          if(mithril_cold_shape && !mithril_deep_active){
            // Bounded FIFO; never invalidate every other qualified phase.
            if(mithril_qualified_sieve_shapes.size()>=512u){
              mithril_qualified_sieve_shapes.erase(mithril_qualified_sieve_shapes.begin());
              ++mithril_audit_cache_evictions;
            }
            mithril_qualified_sieve_shapes.push_back(mithril_sieve_shape);
          }
          if(mithril_periodic_due && !mithril_deep_active)mithril_last_periodic_group=mithril_audit_group;
          ++mithril_audit_count;
          const double mithril_audit_wall_ms = std::chrono::duration<double,std::milli>(
              std::chrono::steady_clock::now()-mithril_audit_started).count();
          std::fprintf(stderr,"[mithril-selected-sieve] rows=%u stride=%u phase=%u selected=%u audit_epoch_group=%u bitmap_errors=0 cold=%u periodic=%u group=%llu audits=%llu cache=%zu evictions=%llu oracle_and_selected_wall_ms=%.6f compare_ms=%.6f bitmap_d2h_bytes=%zu score_primes=%u deep_pending=%u\n",
              marking_rows,mithril_stride,mithril_phase,selected_count,mithril_audit_epoch_group(),
              mithril_cold_shape?1u:0u,mithril_periodic_due?1u:0u,
              static_cast<unsigned long long>(mithril_audit_group),
              static_cast<unsigned long long>(mithril_audit_count),
              mithril_qualified_sieve_shapes.size(),
              static_cast<unsigned long long>(mithril_audit_cache_evictions),
              mithril_audit_wall_ms,mithril_compare_ms,(mithril_deep_active?3u:2u)*sparse_bitmap_bytes,
              mithril_deep_active?50000u:marking_prime_count,mithril_deep_active?1u:0u);
          if(const char* audit_path=std::getenv("GAPMINER_MITHRIL_AUDIT_REPORT_FILE")){
            static std::mutex audit_report_mutex;
            std::lock_guard<std::mutex> guard(audit_report_mutex);
            std::ofstream audit_report(audit_path,std::ios::app);
            if(!audit_report)throw std::runtime_error("Cannot write Mithril audit receipt");
            audit_report << "{\"event\":\"mithril_sieve_audit\",\"steady_ns\":"
                << std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count()
                << ",\"utc_epoch_ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()
                << ",\"context\":\"" << static_cast<const void*>(this) << "\",\"epoch\":" << sparse_crt_binding_epoch
                << ",\"group\":" << mithril_audit_group << ",\"rows\":" << marking_rows
                << ",\"phase\":" << mithril_phase << ",\"stride\":" << mithril_stride
                << ",\"selected\":" << selected_count << ",\"cold\":" << (mithril_cold_shape?1:0)
                << ",\"periodic\":" << (mithril_periodic_due?1:0)
                << ",\"count\":" << mithril_audit_count << ",\"cache\":" << mithril_qualified_sieve_shapes.size()
                << ",\"evictions\":" << mithril_audit_cache_evictions
                << ",\"oracle_and_selected_wall_ms\":" << mithril_audit_wall_ms
                << ",\"host_compare_ms\":" << mithril_compare_ms
                << ",\"bitmap_d2h_bytes\":" << (mithril_deep_active?3u:2u)*sparse_bitmap_bytes
                << ",\"score_primes\":" << (mithril_deep_active?50000u:marking_prime_count)
                << ",\"deep_pending\":" << (mithril_deep_active?1:0)
                << ",\"bitmap_errors\":0}\n";
            audit_report.flush();
            if(!audit_report)throw std::runtime_error("Incomplete Mithril audit receipt");
          }
        }
      }
      if (astra_s1_mode != 0 && sparse_marking_count != 0u) {
        std::vector<uint32_t> s1_reference;
        if (astra_s1_mode == 2) {
          s1_reference.resize(sparse_bitmap_bytes / sizeof(uint32_t));
          CUDA_CHECK(cudaMemcpy(s1_reference.data(),
              device_sparse_crt_composite_bitmaps, sparse_bitmap_bytes,
              cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaMemset(device_sparse_crt_composite_bitmaps,
            0, sparse_bitmap_bytes));
        // Small-prime work keeps the qualified 1024-row mapping. Large
        // primes walk one complete consumer range, not 24 restarted ranges.
        const uint32_t prefix_end = std::min(marking_prime_count,
            std::max(marking_split, 1000000u));
        for (uint32_t row_offset = 0u; row_offset < marking_rows;
             row_offset += 1024u) {
          const uint32_t chunk_rows = std::min(1024u,
              marking_rows - row_offset);
          uint32_t* const chunk_bitmap = device_sparse_crt_composite_bitmaps +
              static_cast<size_t>(row_offset) * sparse_crt_bitmap_words;
          prepare_batch_residues<<<(prefix_end + 255u) / 256u, 256u>>>(
              marking_primes, marking_base_residues, marking_step_residues,
              origin + row_offset, prefix_end, marking_batch_base_residues);
          CUDA_CHECK(cudaGetLastError());
          if (marking_split > sparse_first) {
            const dim3 grid((marking_split-sparse_first+127u)/128u,
                chunk_rows, 1u);
            mark_sparse_crt_composites<<<grid,128u>>>(marking_primes,
                marking_base_residues, marking_step_residues,
                sparse_first, marking_split, origin + row_offset,
                chunk_rows, device_sparse_crt_rank_by_offset, window_size,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                sparse_crt_bitmap_words, chunk_bitmap);
            CUDA_CHECK(cudaGetLastError());
          }
          if (prefix_end > marking_split) {
            mark_sparse_crt_composites_combined_euclid<<<
                (prefix_end-marking_split+255u)/256u,256u>>>(
                    marking_primes, marking_batch_base_residues,
                    marking_step_residues, marking_split, prefix_end,
                    chunk_rows, device_sparse_crt_rank_by_offset, window_size,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),
                    sparse_crt_bitmap_words, chunk_bitmap);
            CUDA_CHECK(cudaGetLastError());
          }
        }
        if (marking_prime_count > prefix_end) {
          const uint32_t tail_count = marking_prime_count - prefix_end;
          if(astra_s1_mode!=3 && !device_astra_return_basis){
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(
                &device_astra_return_basis),primes.size()*sizeof(AstraReturnBasis)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(
                &device_astra_return_hits),primes.size()*sizeof(uint2)));
          }
          const bool astra_basis_changed = astra_basis_first!=prefix_end ||
              astra_basis_end!=marking_prime_count || astra_basis_width!=window_size ||
              astra_basis_primes!=marking_primes || astra_basis_steps!=marking_step_residues;
          if(astra_s1_mode!=3 && astra_basis_changed){
            astra_hits_valid=false;
            for(uint32_t first=prefix_end;first<marking_prime_count;first+=131072u){
              const uint32_t end=std::min(marking_prime_count,first+131072u);
              astra_prepare_return_basis<<<(end-first+255u)/256u,256u>>>(
                  marking_primes,marking_step_residues,first,end,window_size,
                  device_astra_return_basis,device_sparse_crt_integrity_error_count);
              CUDA_CHECK(cudaGetLastError());
            }
            uint32_t basis_errors=0;
            CUDA_CHECK(cudaMemcpy(&basis_errors,device_sparse_crt_integrity_error_count,
                sizeof(basis_errors),cudaMemcpyDeviceToHost));
            if(basis_errors)throw std::runtime_error("S2 invalid exact return basis; batch rejected");
            astra_basis_first=prefix_end;astra_basis_end=marking_prime_count;
            astra_basis_width=window_size;astra_basis_primes=marking_primes;
            astra_basis_steps=marking_step_residues;
          }
          // Mode4 is same-binary S2 without cross-batch reuse. Mode3 is S1.
          const bool reuse_astra_hits = astra_s1_mode!=3 && astra_s1_mode!=4 &&
              astra_hits_valid && astra_hits_epoch==sparse_crt_binding_epoch &&
              astra_hits_next_origin==origin && !astra_basis_changed;
          astra_hits_valid=false;
          if(!reuse_astra_hits){
          prepare_batch_residues<<<(tail_count+255u)/256u,256u>>>(
              marking_primes + prefix_end, marking_base_residues + prefix_end,
              marking_step_residues + prefix_end, origin, tail_count,
              marking_batch_base_residues + prefix_end);
          CUDA_CHECK(cudaGetLastError());
          }
          // Partition prime ownership, not row history. Bounded launches
          // retain Windows TDR protection without restarting each row slice.
          for (uint32_t first = prefix_end; first < marking_prime_count;
               first += 131072u) {
            const uint32_t end = std::min(marking_prime_count,first+131072u);
            if(astra_s1_mode==3){
            mark_sparse_crt_composites_combined_euclid<<<
                (end-first+255u)/256u,256u>>>(marking_primes,
                    marking_batch_base_residues, marking_step_residues,
                    first, end, marking_rows, device_sparse_crt_rank_by_offset,
                    window_size, static_cast<uint32_t>(sparse_crt_offsets.size()),
                    sparse_crt_bitmap_words, device_sparse_crt_composite_bitmaps);
            CUDA_CHECK(cudaGetLastError());
            }else{
              if(!reuse_astra_hits){
              astra_prepare_return_hits<<<(end-first+255u)/256u,256u>>>(
                  marking_primes,marking_batch_base_residues,marking_step_residues,
                  device_astra_return_basis,first,end,window_size,marking_rows,
                  device_astra_return_hits,device_sparse_crt_integrity_error_count);
              CUDA_CHECK(cudaGetLastError());
              }
              astra_mark_return_hits<<<(end-first+255u)/256u,256u>>>(
                  marking_step_residues,device_astra_return_basis,device_astra_return_hits,
                  first,end,marking_rows,device_sparse_crt_rank_by_offset,window_size,
                  static_cast<uint32_t>(sparse_crt_offsets.size()),sparse_crt_bitmap_words,
                  device_sparse_crt_composite_bitmaps,device_sparse_crt_integrity_error_count);
              CUDA_CHECK(cudaGetLastError());
            }
          }
          if(astra_s1_mode!=3 && astra_s1_mode!=4 &&
              origin <= UINT64_MAX-marking_rows){
            astra_hits_epoch=sparse_crt_binding_epoch;
            astra_hits_next_origin=origin+marking_rows;
            astra_hits_valid=true;
          }
        }
        if (astra_s1_mode == 2) {
          std::vector<uint32_t> s1_candidate(s1_reference.size());
          CUDA_CHECK(cudaMemcpy(s1_candidate.data(),
              device_sparse_crt_composite_bitmaps, sparse_bitmap_bytes,
              cudaMemcpyDeviceToHost));
          if (s1_candidate != s1_reference) {
#if defined(_WIN32)
            if (s1_control) InterlockedExchange(&s1_control->fault,1);
#endif
            throw std::runtime_error("S1 complete sieve bitmap mismatch; batch rejected");
          }
#if defined(_WIN32)
          if (s1_control) InterlockedExchangeAdd64(
              &s1_control->sieve_shadow_rows, marking_rows);
#endif
        }
      }

      if (produce_dense_negative_plane) {
        const size_t negative_plane_bytes =
            static_cast<size_t>(
                pacer_negative_plane_cache.producer_rows()) *
            sparse_crt_bitmap_words * sizeof(uint32_t);
        CUDA_CHECK(cudaMemset(
            device_pacer_negative_plane, 0, negative_plane_bytes));
        /*
         * The dense path reuses the exact SparseTailFactorCalendar
         * predicate directly in the live sieve transaction.  Only
         * Euler-incompatible proper-factor events are ORed; clear remains
         * unresolved and the ordinary rank queue/PRP verifier is unchanged.
         */
        gapminer_cuda_detail::mark_sparse_tail_euler_negatives<<<
            (sparse_tail_calendar_record_count + 127u) / 128u, 128u>>>(
                device_sparse_tail_calendar_records,
                sparse_tail_calendar_record_count,
                device_sparse_crt_rank_by_offset,
                window_size,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                sparse_crt_bitmap_words,
                origin,
                pacer_negative_plane_cache.producer_rows(),
                sparse_tail_calendar_base_mod8,
                sparse_tail_calendar_step_mod8,
                device_pacer_negative_plane,
                device_sparse_crt_integrity_error_count);
        CUDA_CHECK(cudaGetLastError());
      }
      if (produce_dense_negative_plane || serve_dense_negative_plane) {
        const uint32_t slice_words =
            pacer_negative_plane_cache.consumer_rows() *
            sparse_crt_bitmap_words;
        const uint32_t *const source =
            device_pacer_negative_plane +
            static_cast<size_t>(dense_negative_plane_plan.slice) *
                slice_words;
        or_sparse_crt_bitmaps<<<
            (slice_words + 255u) / 256u, 256u>>>(
                device_sparse_crt_composite_bitmaps,
                source,
                slice_words);
        CUDA_CHECK(cudaGetLastError());
      }

      gapminer_cuda_detail::SparseCrtMacroSieveKey repair_key;
      gapminer_cuda_detail::SparseCrtMacroSievePlan repair_plan{
          gapminer_cuda_detail::SparseCrtMacroSieveAction::kLegacy,
          0u,
          options.hazards};
      bool produce_repair = false;
      bool serve_repair = false;
      if (crt_sparse_occ_zero_repair_enabled) {
        repair_key = macro_key;
        repair_key.dividing_prime_count = 0u;
        repair_key.active_sieve_primes = occ_zero_drop_count;
        repair_key.combined_first_prime = 0u;
        repair_key.sieve_core_tag = 3u;
        repair_plan = occ_zero_repair_cache.plan(
            device_occ_zero_repair_bitmaps != nullptr,
            false,
            origin,
            repair_key);
        produce_repair =
            repair_plan.action ==
            gapminer_cuda_detail::SparseCrtMacroSieveAction::kProduce;
        serve_repair =
            repair_plan.action ==
            gapminer_cuda_detail::SparseCrtMacroSieveAction::kServe;
        last_occ_zero_repair_action =
            static_cast<uint32_t>(repair_plan.action);
        last_occ_zero_repair_slice = repair_plan.slice;
        if (produce_repair)
          ++occ_zero_repair_productions;
        else if (serve_repair)
          ++occ_zero_repair_serves;
        else
          ++occ_zero_repair_legacy_batches;

        const uint32_t drop_count = occ_zero_drop_count;
        const uint32_t repair_rows = repair_plan.marking_rows;
        const uint32_t *repair_source = nullptr;
        if (serve_repair) {
          repair_source =
              device_occ_zero_repair_bitmaps +
              static_cast<size_t>(repair_plan.slice) *
                  gapminer_cuda_detail::SparseCrtMacroSieveCache::
                      kConsumerRows *
                  sparse_crt_bitmap_words;
        } else {
          uint32_t *const repair_destination =
              produce_repair
                  ? device_occ_zero_repair_bitmaps
                  : device_sparse_crt_composite_bitmaps;
          if (produce_repair) {
            CUDA_CHECK(cudaMemset(
                repair_destination,
                0,
                static_cast<size_t>(repair_rows) *
                    sparse_crt_bitmap_words * sizeof(uint32_t)));
          }
          prepare_batch_residues<<<
              (drop_count + 255u) / 256u, 256u>>>(
                  device_occ_zero_drop_primes,
                  device_occ_zero_drop_base_residues,
                  device_occ_zero_drop_step_residues,
                  origin,
                  drop_count,
                  device_occ_zero_drop_batch_base_residues);
          CUDA_CHECK(cudaGetLastError());
          constexpr uint32_t kRepairPrimesPerLaunch = 1000000u;
          for (uint32_t first = 0u;
               first < drop_count;
               first += kRepairPrimesPerLaunch) {
            const uint32_t end = std::min<uint32_t>(
                drop_count, first + kRepairPrimesPerLaunch);
            mark_sparse_crt_composites_combined_euclid<<<
                (end - first + 255u) / 256u, 256u>>>(
                    device_occ_zero_drop_primes,
                    device_occ_zero_drop_batch_base_residues,
                    device_occ_zero_drop_step_residues,
                    first,
                    end,
                    repair_rows,
                    device_sparse_crt_rank_by_offset,
                    window_size,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),
                    sparse_crt_bitmap_words,
                    repair_destination);
            CUDA_CHECK(cudaGetLastError());
          }
          if (produce_repair)
            repair_source = device_occ_zero_repair_bitmaps;
        }
        if (repair_source != nullptr) {
          const uint32_t repair_word_count =
              options.hazards * sparse_crt_bitmap_words;
          or_sparse_crt_bitmaps<<<
              (repair_word_count + 255u) / 256u, 256u>>>(
                  device_sparse_crt_composite_bitmaps,
                  repair_source,
                  repair_word_count);
          CUDA_CHECK(cudaGetLastError());
        }
      }

      last_sparse_crt_generation = mithril_next_generation;
      // Private canary: move the existing 500k exact factor mark ahead of
      // admission. The original full-depth shadow is required on a cold or
      // periodic qualification, not on every already-qualified batch.
      const bool x088_deep_first=[](){
        const char* p=std::getenv("GAPMINER_X088_DEEP_FIRST");
        if(!p || !*p || std::strcmp(p,"0")==0)return false;
        if(std::strcmp(p,"1")==0)return true;
        throw std::runtime_error("X088 deep-first QA must be 0 or 1");
      }();
      // The live controller first qualifies the unchanged S6/G2 reference in
      // G2 modes 0 and 2.  The replayer had entered mode 1 immediately; an
      // unconditional canary gate rejected every cold startup job before the
      // controller mappings could advance.  Only qualified mode 1 may use the
      // deep-first admission path; mode 1 still fails closed on any mismatch.
      if(x088_deep_first && mithril_entry_g2_mode==1){
        if(!mithril_selected_sieve || !mithril_selected_deep_sieve_enabled() ||
           !mithril_factor_lattice_enabled() || mithril_informed_percent()!=20u ||
           options.hazards==0u || options.hazards>24576u ||
           marking_rows!=options.hazards || mithril_stride!=1u ||
           marking_prime_count!=500000u || sparse_first!=73u ||
           sparse_crt_offsets.size()!=768u || sparse_crt_bitmap_words!=24u ||
           window_size!=11318u ||
           (mithril_sieve_shadow &&
            mithril_deep_shadow_reference.size()!=sparse_bitmap_bytes/sizeof(uint32_t)))
          throw std::runtime_error("X091 deep-first geometry/oracle gate failed");
        auto& scratch=mithril_informed_scratch();
        scratch.ensure_inverse(marking_prime_count);
        scratch.ensure_lattice(marking_prime_count,window_size);
        if(mithril_sieve_shadow)
          CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        const auto deep_started=std::chrono::steady_clock::now();
        mithril_prepare_prime_inverses<<<(marking_prime_count-50000u+255u)/256u,256u>>>(
            marking_primes,marking_step_residues,50000u,marking_prime_count,scratch.inverse);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(scratch.lattice_lookup,0xff,size_t(window_size)*sizeof(int32_t)));
        mithril_lattice_lookup<<<1u,256u>>>(device_sparse_crt_offsets,768u,window_size,
            scratch.lattice_lookup,scratch.lattice_bounds);
        CUDA_CHECK(cudaGetLastError());
        mithril_prepare_lattice<<<(marking_prime_count-50000u+127u)/128u,128u>>>(
            marking_primes,marking_step_residues,50000u,marking_prime_count,scratch.lattice_basis);
        CUDA_CHECK(cudaGetLastError());
        mithril_mark_selected_lattice<<<(marking_prime_count-50000u+127u)/128u,128u>>>(
            marking_primes,scratch.inverse,scratch.lattice_basis,marking_batch_base_residues,
            device_sparse_crt_offsets,scratch.lattice_lookup,scratch.lattice_bounds,
            nullptr,device_sparse_crt_composite_bitmaps,50000u,marking_prime_count,
            options.hazards,768u,sparse_crt_bitmap_words,window_size);
        CUDA_CHECK(cudaGetLastError());
        if(mithril_sieve_shadow){
          CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
          const double deep_ms=std::chrono::duration<double,std::milli>(
              std::chrono::steady_clock::now()-deep_started).count();
          std::vector<uint32_t> deep_actual(mithril_deep_shadow_reference.size());
          CUDA_CHECK(cudaMemcpy(deep_actual.data(),device_sparse_crt_composite_bitmaps,
              sparse_bitmap_bytes,cudaMemcpyDeviceToHost));
          if(deep_actual!=mithril_deep_shadow_reference)
            throw std::runtime_error("X091 deep-first full bitmap differs from independent 500k oracle");
          std::fprintf(stderr,"[x091-deep-first-audit] rows=%u primes=%u kernel_and_setup_ms=%.6f full_bitmap_bytes=%zu bitmap_errors=0\n",
              options.hazards,marking_prime_count,deep_ms,sparse_bitmap_bytes);
        }
      }
      initialize_sparse_crt_row_states<<<
          (options.hazards + 127u) / 128u, 128u>>>(
              device_sparse_crt_composite_bitmaps,
              options.hazards,
              static_cast<uint32_t>(sparse_crt_offsets.size()),
              sparse_crt_bitmap_words,
              last_sparse_crt_generation,
              device_sparse_crt_row_generations,
              device_sparse_crt_row_remaining,
              device_sparse_crt_row_dispositions,
              mithril_selected_sieve?mithril_stride:0u);
      CUDA_CHECK(cudaGetLastError());
      const uint32_t informed_percent=mithril_informed_percent();
      const bool informed_active=informed_percent && mithril_selected_sieve;
      const int audit_slice=mithril_audit_slice();
      const bool x088_rank_ordered=[](){
        const char* p=std::getenv("GAPMINER_X088_RANK_ORDERED");
        if(!p || !*p || std::strcmp(p,"0")==0)return false;
        if(std::strcmp(p,"1")==0)return true;
        throw std::runtime_error("X088 rank-order QA must be 0 or 1");
      }();
      const bool x088_rank_active=x088_rank_ordered && mithril_entry_g2_mode==1;
      if(x088_rank_active && (!informed_active || !mithril_selected_sieve ||
          options.hazards==0u || options.hazards>24576u ||
          mithril_stride!=1u || window_size!=11318u ||
          sparse_crt_offsets.size()!=768u || sparse_crt_bitmap_words!=24u))
        throw std::runtime_error("X088 rank-order QA requires 1..24576-row P73 geometry");
      if(audit_slice>=0 && (!informed_active || informed_percent!=20u ||
          mithril_stride!=1u || marking_rows!=options.hazards ||
          options.hazards>24576u))
        throw std::runtime_error("X088 requires a complete P73 stride-1 top-20 batch");
      const uint32_t* informed_rows=nullptr;
      const uint32_t* informed_mask=nullptr;
      uint32_t informed_count=0u;
      if(informed_active){
        const bool selected_deep=mithril_selected_deep_sieve_enabled();
        if(!mithril_host_free_prefix_enabled() || mithril_stride!=1u || marking_prime_count<50000u ||
           (!selected_deep&&marking_prime_count!=50000u) || sparse_first!=73u ||
           window_size!=11318u || sparse_crt_offsets.size()!=768u)
          throw std::runtime_error("Informed frontier requires full P73 S512 window and 50000-prime sieve");
        auto& informed_scratch=mithril_informed_scratch();
        informed_count=informed_scratch.run(options.hazards,informed_percent,audit_slice,
            marking_batch_base_residues+sparse_first,marking_primes+sparse_first,device_sparse_crt_row_remaining,
            device_sparse_crt_row_dispositions);
        informed_rows=informed_scratch.ids_out+informed_scratch.selected_begin;
        informed_mask=informed_scratch.mask;
        if(const char* dump=std::getenv("GAPMINER_X088_ADMISSION_DUMP")){
          if(!*dump)throw std::runtime_error("X088 admission dump path is empty");
          std::ifstream existing(dump,std::ios::binary);
          if(existing.good())throw std::runtime_error("X088 admission dump already exists");
          std::vector<uint32_t> order(options.hazards),mask(options.hazards);
          CUDA_CHECK(cudaMemcpy(order.data(),informed_scratch.ids_out,
              size_t(options.hazards)*sizeof(uint32_t),cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(mask.data(),informed_mask,
              size_t(options.hazards)*sizeof(uint32_t),cudaMemcpyDeviceToHost));
          std::vector<uint8_t> seen(options.hazards,0u);
          uint32_t selected=0u;
          for(uint32_t ticket=0;ticket<options.hazards;++ticket){
            const uint32_t row=order[ticket];
            if(row>=options.hazards || seen[row]++)
              throw std::runtime_error("X088 sorted row IDs are not a permutation");
            const bool expected=ticket>=informed_scratch.selected_begin &&
                ticket<informed_scratch.selected_begin+informed_count;
            if(mask[row]!=(expected?1u:0u))
              throw std::runtime_error("X088 admitted mask differs from sorted slice");
            selected+=mask[row];
          }
          if(selected!=informed_count)throw std::runtime_error("X088 selected-count mismatch");
          std::ofstream out(dump,std::ios::binary|std::ios::trunc);
          if(!out)throw std::runtime_error("X088 admission dump could not open");
          out<<"X088_MASK generation="<<last_sparse_crt_generation
             <<" origin="<<origin<<" rows="<<options.hazards
             <<" begin="<<informed_scratch.selected_begin
             <<" count="<<informed_count<<" slice="<<audit_slice
             <<" shift="<<options.shift<<" window="<<window_size
             <<" ranks="<<sparse_crt_offsets.size()
             <<" workhash="<<options.hash_hex<<"\nSTEP_LE32";
          for(const uint32_t word:options.external_step_words_le)out<<' '<<word;
          out<<"\nBASE_LE32";
          for(const uint32_t word:options.external_base_words_le)out<<' '<<word;
          out<<"\nORDER";
          for(const uint32_t row:order)out<<' '<<row;
          out<<"\nADMITTED";
          for(const uint32_t row:order)if(mask[row])out<<' '<<row;
          out<<'\n';out.flush();
          if(!out)throw std::runtime_error("X088 admission dump write failed");
        }
        if(selected_deep && marking_prime_count>50000u){
          // Add exact small factors only to the already selected rows. The admission
          // permutation, tie rule, generation and skipped states remain unchanged.
          if(!x088_deep_first){
          mithril_prepare_prime_inverses<<<(marking_prime_count-50000u+255u)/256u,256u>>>(
              marking_primes,marking_step_residues,50000u,marking_prime_count,informed_scratch.inverse);
          CUDA_CHECK(cudaGetLastError());
          // X057: exact factor-event geometry, with actual descriptor order.
          // Rebuild from THIS generation on GPU; no stale-step cache assumption.
          const bool factor_lattice=mithril_factor_lattice_enabled() &&
              options.hazards>0u && options.hazards<=24576u && marking_prime_count<=500000u;
          if(factor_lattice){
            informed_scratch.ensure_lattice(marking_prime_count,window_size);
            CUDA_CHECK(cudaMemset(informed_scratch.lattice_lookup,0xff,size_t(window_size)*sizeof(int32_t)));
            mithril_lattice_lookup<<<1u,256u>>>(device_sparse_crt_offsets,
                static_cast<uint32_t>(sparse_crt_offsets.size()),window_size,
                informed_scratch.lattice_lookup,informed_scratch.lattice_bounds);
            CUDA_CHECK(cudaGetLastError());
            mithril_prepare_lattice<<<(marking_prime_count-50000u+127u)/128u,128u>>>(
                marking_primes,marking_step_residues,50000u,marking_prime_count,informed_scratch.lattice_basis);
            CUDA_CHECK(cudaGetLastError());
            mithril_mark_selected_lattice<<<(marking_prime_count-50000u+127u)/128u,128u>>>(
                marking_primes,informed_scratch.inverse,informed_scratch.lattice_basis,
                marking_batch_base_residues,device_sparse_crt_offsets,informed_scratch.lattice_lookup,
                informed_scratch.lattice_bounds,informed_mask,device_sparse_crt_composite_bitmaps,
                50000u,marking_prime_count,options.hazards,static_cast<uint32_t>(sparse_crt_offsets.size()),
                sparse_crt_bitmap_words,window_size);
            CUDA_CHECK(cudaGetLastError());
          }else for(uint32_t first=50000u;first<marking_prime_count;){
            const uint32_t count=std::min(131072u,marking_prime_count-first),end=first+count;
            const uint32_t tasks=count*static_cast<uint32_t>(sparse_crt_offsets.size());
            mithril_mark_selected_deep<<<(tasks+255u)/256u,256u>>>(marking_primes,
                marking_batch_base_residues,informed_scratch.inverse,first,end,
                device_sparse_crt_offsets,static_cast<uint32_t>(sparse_crt_offsets.size()),
                options.hazards,sparse_crt_bitmap_words,informed_mask,device_sparse_crt_composite_bitmaps);
            CUDA_CHECK(cudaGetLastError());first=end;
          }
          }
          mithril_refresh_selected_deep_states<<<(options.hazards+127u)/128u,128u>>>(
              device_sparse_crt_composite_bitmaps,options.hazards,
              static_cast<uint32_t>(sparse_crt_offsets.size()),sparse_crt_bitmap_words,
              informed_mask,device_sparse_crt_row_remaining,device_sparse_crt_row_dispositions);
          CUDA_CHECK(cudaGetLastError());
          if(mithril_sieve_shadow){
            if(mithril_deep_shadow_reference.size()!=sparse_bitmap_bytes/sizeof(uint32_t))
              throw std::runtime_error("Missing independent deep bitmap oracle");
            std::vector<uint32_t> actual(mithril_deep_shadow_reference.size()),selected(informed_count);
            CUDA_CHECK(cudaMemcpy(actual.data(),device_sparse_crt_composite_bitmaps,
                sparse_bitmap_bytes,cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(selected.data(),informed_rows,
                size_t(informed_count)*sizeof(uint32_t),cudaMemcpyDeviceToHost));
            for(const uint32_t row:selected){
              if(row>=options.hazards)throw std::runtime_error("Invalid selected deep audit identity");
              for(uint32_t word=0;word<sparse_crt_bitmap_words;++word){
                const size_t index=size_t(row)*sparse_crt_bitmap_words+word;
                if(actual[index]!=mithril_deep_shadow_reference[index])
                  throw std::runtime_error("Selected deep bitmap differs from full-depth independent oracle");
              }
            }
            // Publish qualification only once BOTH shallow and deep boundaries pass.
            if(mithril_cold_shape){
              if(mithril_qualified_sieve_shapes.size()>=512u){
                mithril_qualified_sieve_shapes.erase(mithril_qualified_sieve_shapes.begin());
                ++mithril_audit_cache_evictions;
              }
              mithril_qualified_sieve_shapes.push_back(mithril_sieve_shape);
            }
            if(mithril_periodic_due)mithril_last_periodic_group=mithril_audit_group;
            const double wall_ms=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-mithril_audit_started).count();
            const size_t bytes=4u*sparse_bitmap_bytes+size_t(informed_count)*sizeof(uint32_t);
            std::fprintf(stderr,"[mithril-selected-deep-audit] generation=%llu score_primes=%u physical_primes=%u audited_rows=%u bitmap_errors=0 total_audit_path_ms=%.6f bitmap_and_ids_d2h_bytes=%zu\n",
                static_cast<unsigned long long>(last_sparse_crt_generation),x088_deep_first?marking_prime_count:50000u,marking_prime_count,
                informed_count,wall_ms,bytes);
            if(const char* path=std::getenv("GAPMINER_MITHRIL_AUDIT_REPORT_FILE")){
              static std::mutex deep_audit_mutex;
              std::lock_guard<std::mutex> guard(deep_audit_mutex);
              std::ofstream log(std::string(path)+".deep.jsonl",std::ios::app);
              if(!log)throw std::runtime_error("Cannot write deep sieve audit receipt");
              log<<"{\"event\":\"mithril_selected_deep_audit\",\"context\":\""<<static_cast<const void*>(this)
                 <<"\",\"generation\":"<<last_sparse_crt_generation<<",\"epoch\":"<<sparse_crt_binding_epoch
                 <<",\"score_primes\":"<<(x088_deep_first?marking_prime_count:50000u)<<",\"physical_primes\":"<<marking_prime_count
                 <<",\"audited_rows\":"<<informed_count<<",\"bitmap_errors\":0,\"total_audit_path_ms\":"<<wall_ms
                 <<",\"bitmap_and_ids_d2h_bytes\":"<<bytes<<"}\n";
              log.flush();if(!log)throw std::runtime_error("Deep sieve audit receipt write failed");
            }
          }
        }
        std::fprintf(stderr,"[mithril-informed] generation=%llu input=%u admitted=%u skipped=%u percent=%u sieve_primes=%u score_primes=%u selected_deep=%u precision=full-terminal\n",
            static_cast<unsigned long long>(last_sparse_crt_generation),options.hazards,
            informed_count,options.hazards-informed_count,informed_percent,marking_prime_count,
            x088_deep_first?marking_prime_count:50000u,selected_deep?1u:0u);
      }
      const unsigned long long ticket_count =
          static_cast<unsigned long long>(sparse_crt_offsets.size()) *
          options.hazards;
      initialize_sparse_crt_queue<<<1u, 1u>>>(
          device_sparse_crt_queue,
          last_sparse_crt_generation,
          ticket_count);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaEventRecord(event_after_sieve));
      const auto anchor_stage_started =
          std::chrono::steady_clock::now();
      std::vector<uint8_t> initial_global_replay_mask(
          options.hazards, 0u);

      if (crt_sparse_dense_tpi4_enabled) {
        const bool mithril_host_free_prefix =
            mithril_host_free_prefix_enabled() && mithril_selected_sieve;
        if (mithril_host_free_prefix &&
            astra_g2_mode(astra_g2_control()) != 1) {
          throw std::runtime_error("Mithril host-free prefix requires stable G4 mode1");
        }
        const uint32_t mithril_selected_rows = informed_active?informed_count:options.hazards > mithril_phase ?
            1u + (options.hazards - 1u - mithril_phase) / mithril_stride : 0u;
        const uint64_t mithril_descriptor_bound64 =
            static_cast<uint64_t>(mithril_selected_rows) * sparse_crt_offsets.size();
        if (mithril_host_free_prefix && mithril_descriptor_bound64 >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
          throw std::overflow_error("Mithril selected descriptor bound exceeds uint32 range");
        }
        const uint32_t mithril_descriptor_bound = mithril_host_free_prefix ?
            static_cast<uint32_t>(mithril_descriptor_bound64) : 0u;
        CUDA_CHECK(cudaMemcpy(
            device_candidate_counts,
            device_sparse_crt_row_remaining,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t),
            cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(
            device_candidate_counts + options.hazards,
            0,
            sizeof(uint32_t)));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            device_scan_temporary,
            scan_temporary_bytes,
            device_candidate_counts,
            device_candidate_offsets,
            options.hazards + 1u));
        uint32_t dense_candidate_count = 0u;
        uint32_t maximum_dense_row_candidates = 0u;
        uint32_t dense_round_robin_slots = 0u;
        uint32_t dense_wave_slots = 0u;
        if (mithril_host_free_prefix) {
          // This is a capacity bound, NEVER a count of candidates or PRPs.
          // G4 uses neither the round-robin allocation nor the wave buffers.
          maximum_dense_row_candidates = static_cast<uint32_t>(sparse_crt_offsets.size());
          ensure_candidate_capacity(mithril_descriptor_bound);
        } else {
          CUDA_CHECK(cudaMemcpy(
              &dense_candidate_count,
              device_candidate_offsets + options.hazards,
              sizeof(dense_candidate_count),
              cudaMemcpyDeviceToHost));
          const uint64_t dense_upper_bound =
              static_cast<uint64_t>(options.hazards) *
              static_cast<uint64_t>(sparse_crt_offsets.size());
          if (dense_candidate_count > dense_upper_bound) {
            throw std::runtime_error(
                "sparse dense TPI4 candidate count exceeds authenticated domain");
          }
          CUDA_CHECK(cudaMemcpy(
              host_row_candidate_counts.data(),
              device_candidate_counts,
              static_cast<size_t>(options.hazards) * sizeof(uint32_t),
              cudaMemcpyDeviceToHost));
          maximum_dense_row_candidates =
              *std::max_element(
                  host_row_candidate_counts.begin(),
                  host_row_candidate_counts.begin() + options.hazards);
          const uint64_t dense_round_robin_slots64 =
              static_cast<uint64_t>(maximum_dense_row_candidates) *
              static_cast<uint64_t>(options.hazards);
          if (dense_round_robin_slots64 >
              static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error(
                "sparse dense queue slots exceed uint32 range");
          }
          dense_round_robin_slots = static_cast<uint32_t>(dense_round_robin_slots64);
          const uint64_t dense_wave_slots64 =
              static_cast<uint64_t>(options.hazards) *
              static_cast<uint64_t>(crt_sparse_dense_wave_width);
          if (dense_wave_slots64 >
              static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error(
                "sparse dense TPI4 wave slots exceed uint32 range");
          }
          dense_wave_slots = static_cast<uint32_t>(dense_wave_slots64);
          ensure_candidate_capacity(
              std::max(dense_candidate_count,
                  std::max(dense_wave_slots, dense_round_robin_slots)));
        }
        CUDA_CHECK(cudaMemset(
            device_candidate_cursors,
            0,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_wave_active_rows,
            1,
            static_cast<size_t>(options.hazards) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(
            device_sparse_crt_actual_test_count,
            0,
            sizeof(uint32_t)));
        // Unknown exact total on the opt-in path: zero-count selected rows are
        // handled entirely by the prefix kernel, without descriptor reads.
        if (mithril_host_free_prefix ? mithril_selected_rows != 0u :
                                      dense_candidate_count != 0u) {
          if (crt_sparse_dense_queue_enabled) {
            CUDA_CHECK(cudaMemset(
                device_descriptors,
                0xff,
                static_cast<size_t>(dense_round_robin_slots) *
                    sizeof(CandidateDescriptor)));
            compact_sparse_crt_survivors_round_robin<<<
                options.hazards, 256u>>>(
                    device_sparse_crt_composite_bitmaps,
                    device_sparse_crt_offsets,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),
                    sparse_crt_bitmap_words,
                    origin,
                    options.hazards,
                    device_candidate_counts,
                    device_candidate_cursors,
                    device_descriptors,
                    device_sparse_crt_integrity_error_count);
            CUDA_CHECK(cudaGetLastError());
            validate_dense_sparse_crt_compaction<<<
                (options.hazards + 127u) / 128u, 128u>>>(
                    device_candidate_counts,
                    device_candidate_cursors,
                    options.hazards,
                    device_sparse_crt_integrity_error_count);
            CUDA_CHECK(cudaGetLastError());
            initialize_sparse_crt_queue<<<1u, 1u>>>(
                device_sparse_crt_queue,
                last_sparse_crt_generation,
                dense_round_robin_slots);
            CUDA_CHECK(cudaGetLastError());
            fermat_dense_sparse_crt_queue_windowed<
                768u, 4u, 5u, true, false>
                <<<sparse_crt_queue_blocks, kBlockThreads>>>(
                    report,
                    reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                    reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                    device_descriptors,
                    dense_round_robin_slots,
                    device_sparse_crt_rank_by_offset,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),
                    window_size,
                    sparse_crt_bitmap_words,
                    options.hazards,
                    last_sparse_crt_generation,
                    device_sparse_crt_queue,
                    device_sparse_crt_row_generations,
                    device_sparse_crt_row_remaining,
                    device_sparse_crt_row_dispositions,
                    device_sparse_crt_positive_bitmaps,
                    device_sparse_crt_actual_test_count,
                    device_positive_count,
                    device_sparse_crt_stale_generation_count,
                    device_sparse_crt_integrity_error_count);
            CUDA_CHECK(cudaGetLastError());
          } else {
          if (x088_rank_active) {
            compact_mithril_survivors_rank_ordered_qa<<<options.hazards,256u>>>(
                device_sparse_crt_composite_bitmaps,device_sparse_crt_offsets,
                static_cast<uint32_t>(sparse_crt_offsets.size()),sparse_crt_bitmap_words,
                origin,options.hazards,mithril_phase,mithril_stride,
                mithril_descriptor_bound,device_candidate_offsets,device_candidate_counts,
                device_candidate_cursors,device_descriptors,
                device_sparse_crt_integrity_error_count,informed_mask);
          } else if (mithril_host_free_prefix) {
            compact_mithril_survivors_guarded<<<options.hazards, 256u>>>(
                device_sparse_crt_composite_bitmaps, device_sparse_crt_offsets,
                static_cast<uint32_t>(sparse_crt_offsets.size()), sparse_crt_bitmap_words,
                origin, options.hazards, mithril_phase, mithril_stride,
                mithril_descriptor_bound, device_candidate_offsets, device_candidate_counts,
                device_candidate_cursors, device_descriptors,
                device_sparse_crt_integrity_error_count,informed_mask);
          } else {
          compact_sparse_crt_survivors_indexed<<<
              options.hazards, 256u>>>(
                  device_sparse_crt_composite_bitmaps,
                  device_sparse_crt_offsets,
                  static_cast<uint32_t>(sparse_crt_offsets.size()),
                  sparse_crt_bitmap_words,
                  origin,
                  options.hazards,
                  device_candidate_offsets,
                  device_candidate_counts,
                  device_candidate_cursors,
                  device_descriptors);
          }
          CUDA_CHECK(cudaGetLastError());
          // X088 diagnostic only: capture the actual post-compaction prefix
          // before PRP. The warp-atomic descriptor order is not rank-stable.
          if (informed_active) {
            if (const char* path=std::getenv("GAPMINER_X088_DESCRIPTOR_DUMP")) {
              if (!*path) throw std::runtime_error("X088 descriptor dump path is empty");
              std::ifstream existing(path,std::ios::binary);
              if (existing.good()) throw std::runtime_error("X088 descriptor dump already exists");
              std::vector<uint32_t> ids(informed_count),counts(options.hazards),offsets(options.hazards+1u);
              std::vector<CandidateDescriptor> descriptors(mithril_descriptor_bound);
              CUDA_CHECK(cudaMemcpy(ids.data(),informed_rows,size_t(informed_count)*sizeof(uint32_t),cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpy(counts.data(),device_candidate_counts,size_t(options.hazards)*sizeof(uint32_t),cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpy(offsets.data(),device_candidate_offsets,size_t(options.hazards+1u)*sizeof(uint32_t),cudaMemcpyDeviceToHost));
              CUDA_CHECK(cudaMemcpy(descriptors.data(),device_descriptors,size_t(mithril_descriptor_bound)*sizeof(CandidateDescriptor),cudaMemcpyDeviceToHost));
              std::ofstream out(path,std::ios::binary|std::ios::trunc);
              if (!out) throw std::runtime_error("X088 descriptor dump could not open");
              out << "X088_DESCRIPTOR_PREFIX workhash=" << options.hash_hex << " origin=" << origin
                  << " rows=" << options.hazards << " generation=" << last_sparse_crt_generation
                  << " selected=" << informed_count << " descriptor_bound=" << mithril_descriptor_bound << '\n';
              for (const uint32_t row:ids) {
                if (row>=options.hazards || offsets[row]>mithril_descriptor_bound ||
                    counts[row]>mithril_descriptor_bound-offsets[row])
                  throw std::runtime_error("X088 descriptor dump row bound failed");
                out << row << ' ' << counts[row];
                for (uint32_t i=0;i<std::min<uint32_t>(counts[row],4u);++i) {
                  const auto& descriptor=descriptors[offsets[row]+i];
                  if (descriptor.reserved!=row || descriptor.hazard!=origin+row)
                    throw std::runtime_error("X088 descriptor dump identity failed");
                  out << ' ' << descriptor.offset;
                }
                out << '\n';
              }
              out.flush();
              if (!out) throw std::runtime_error("X088 descriptor dump write failed");
            }
          }
          const uint32_t dense_tail_wave_width =
              crt_sparse_dense_tail_wave_width == 0u
                  ? crt_sparse_dense_wave_width
                  : crt_sparse_dense_tail_wave_width;
          const uint32_t dense_wave_rounds =
              (maximum_dense_row_candidates + dense_tail_wave_width - 1u) /
              dense_tail_wave_width;
          CUDA_CHECK(cudaMemset(
              device_candidate_cursors,
              0,
              static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
          constexpr uint32_t kDenseTpi = 4u;
          constexpr uint32_t kDenseInstancesPerBlock =
              kBlockThreads / kDenseTpi;
          AstraG2Control* g2_control=astra_g2_control();
          const uint32_t requested_witness_owners=mithril_minimal_witness_owners();
          const int observed_g2_mode=astra_g2_mode(g2_control);
          const int g2_mode=requested_witness_owners ? mithril_entry_g2_mode : observed_g2_mode;
          if(mithril_selected_sieve && observed_g2_mode!=1)
            throw std::runtime_error("Mithril selection mode changed inside a sampled sieve batch");
#if defined(_WIN32)
          // Per-worker thermal admission, never a result/coverage shortcut.
          // Zero request adds no stream wait or sleep. The measured wall cost
          // includes draining preceding stream work and is charged to E2E.
          if(g2_control) {
            const LONG cooldown=InterlockedCompareExchange(&g2_control->cooldown_ms,0,0);
            if(cooldown<0 || cooldown>500)astra_g2_fault(g2_control,"Invalid thermal admission budget");
            if(cooldown>0) {
              const ULONGLONG before=GetTickCount64();
              CUDA_CHECK(cudaStreamSynchronize(nullptr));
              Sleep(static_cast<DWORD>(cooldown));
              InterlockedExchangeAdd64(&g2_control->thermal_gate_wall_ms,
                  static_cast<LONG64>(GetTickCount64()-before));
            }
          }
#endif
          const uint32_t minimal_witness_owners=mithril_qualified_owners(
              requested_witness_owners,options.external_crt_minimal_witness_decisions,
              mithril_selected_sieve,g2_mode,crt_sparse_rank_queue_enabled,
              pacer_abi_row_decisions_ready);
          if(informed_active && (g2_mode!=1 || minimal_witness_owners!=8u))
            throw std::runtime_error("Informed admission requires qualified G4 eight-owner terminal decisions");
          const AstraG2Domain g2_domain{
              report,
              reinterpret_cast<cgbn_mem_t<768u>*>(device_batch_base),
              reinterpret_cast<cgbn_mem_t<768u>*>(device_step),
              device_descriptors,device_candidate_offsets,device_candidate_counts,
              options.hazards,device_sparse_crt_rank_by_offset,
              static_cast<uint32_t>(sparse_crt_offsets.size()),window_size,sparse_crt_bitmap_words,
              last_sparse_crt_generation,device_sparse_crt_queue,device_sparse_crt_row_generations,
              device_candidate_cursors,device_sparse_crt_row_remaining,device_sparse_crt_row_dispositions,
              device_sparse_crt_positive_bitmaps,device_sparse_crt_actual_test_count,device_positive_count,
              device_sparse_crt_stale_generation_count,device_sparse_crt_integrity_error_count,
              g2_mode==1?2u:0u,mithril_stride,minimal_witness_owners,
              informed_rows,informed_mask,informed_count};
          std::unique_ptr<AstraG2Shadow> g2_shadow;
          if(g2_mode==2)g2_shadow=astra_g2_shadow(g2_domain,g2_control);
          if(g2_mode==1 || g2_mode==3) {
            if(g2_mode==3)launch_astra_resident_g2(g2_domain);
            else launch_astra_group_refill_g4(g2_domain);
#if defined(_WIN32)
            if(g2_control)InterlockedIncrement64(&g2_control->candidate_calls);
#endif
          } else {
#if defined(_WIN32)
            if(g2_control)InterlockedIncrement64(&g2_control->reference_calls);
#endif
          if (crt_sparse_dense_rolling_compact_enabled) {
            CUDA_CHECK(cudaMemset(
                device_bitmap_frontier_active_count,
                0,
                sizeof(uint32_t)));
            compact_dense_sparse_active_rows<<<
                (options.hazards + 255u) / 256u, 256u>>>(
                    device_wave_active_rows,
                    options.hazards,
                    device_hazard_ids,
                    device_bitmap_frontier_active_count);
            CUDA_CHECK(cudaGetLastError());
            uint32_t rolling_active_row_count = 0u;
            CUDA_CHECK(cudaMemcpy(
                &rolling_active_row_count,
                device_bitmap_frontier_active_count,
                sizeof(rolling_active_row_count),
                cudaMemcpyDeviceToHost));
            if (rolling_active_row_count > options.hazards) {
              throw std::runtime_error(
                  "dense rolling active row count exceeds row domain");
            }
            uint32_t *rolling_active_rows = device_hazard_ids;
            uint32_t *rolling_next_rows = device_sorted_hazard_ids;
            for (uint32_t wave = 0u;
                 wave < dense_wave_rounds &&
                 rolling_active_row_count != 0u;
                 ++wave) {
              const uint32_t active_wave_width =
                  wave == 0u
                      ? crt_sparse_dense_wave_width
                      : dense_tail_wave_width;
              const uint32_t active_wave_slots =
                  rolling_active_row_count * active_wave_width;
              const uint32_t active_dense_blocks =
                  (active_wave_slots + kDenseInstancesPerBlock - 1u) /
                  kDenseInstancesPerBlock;
              prepare_dense_sparse_active_wave<<<
                  (active_wave_slots + 255u) / 256u, 256u>>>(
                      device_descriptors,
                      device_candidate_offsets,
                      device_candidate_counts,
                      device_candidate_cursors,
                      rolling_active_rows,
                      rolling_active_row_count,
                      active_wave_width,
                      device_wave_descriptors,
                      device_wave_results,
                      device_sparse_crt_actual_test_count);
              CUDA_CHECK(cudaGetLastError());
              launch_astra_gecc_or_reference<kDenseTpi>(
                      report,
                      reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                      reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                      device_wave_descriptors,
                      device_wave_results,
                      active_wave_slots,
                      device_positive_count);
              CUDA_CHECK(cudaGetLastError());
              scatter_dense_sparse_crt_results<<<
                  (active_wave_slots + 255u) / 256u, 256u>>>(
                      device_wave_descriptors,
                      device_wave_results,
                      active_wave_slots,
                      device_sparse_crt_rank_by_offset,
                      static_cast<uint32_t>(sparse_crt_offsets.size()),
                      sparse_crt_bitmap_words,
                      options.hazards,
                      device_sparse_crt_positive_bitmaps,
                      device_sparse_crt_row_dispositions,
                      device_sparse_crt_integrity_error_count);
              CUDA_CHECK(cudaGetLastError());
              CUDA_CHECK(cudaMemset(
                  device_bitmap_frontier_active_count,
                  0,
                  sizeof(uint32_t)));
              finalize_dense_sparse_active_wave<<<
                  (rolling_active_row_count + 127u) / 128u, 128u>>>(
                      device_wave_results,
                      device_candidate_counts,
                      rolling_active_rows,
                      rolling_active_row_count,
                      active_wave_width,
                      device_candidate_cursors,
                      device_wave_active_rows,
                      device_sparse_crt_row_remaining,
                      device_sparse_crt_row_dispositions,
                      device_sparse_crt_integrity_error_count,
                      rolling_next_rows,
                      device_bitmap_frontier_active_count,
                      options.hazards);
              CUDA_CHECK(cudaGetLastError());
              uint32_t next_active_row_count = 0u;
              CUDA_CHECK(cudaMemcpy(
                  &next_active_row_count,
                  device_bitmap_frontier_active_count,
                  sizeof(next_active_row_count),
                  cudaMemcpyDeviceToHost));
              if (next_active_row_count > rolling_active_row_count ||
                  next_active_row_count > options.hazards) {
                throw std::runtime_error(
                    "dense rolling active row count increased");
              }
              rolling_active_row_count = next_active_row_count;
              std::swap(rolling_active_rows, rolling_next_rows);
            }
            if (rolling_active_row_count != 0u) {
              throw std::runtime_error(
                  "dense rolling compaction exhausted its bounded waves");
            }
          } else if (crt_sparse_dense_row_queue_enabled) {
            initialize_sparse_crt_queue<<<1u, 1u>>>(
                device_sparse_crt_queue,
                last_sparse_crt_generation,
                options.hazards);
            CUDA_CHECK(cudaGetLastError());
            fermat_dense_sparse_crt_row_queue_windowed<
                768u, kDenseTpi, 5u, true, false>
                <<<sparse_crt_queue_blocks, kBlockThreads>>>(
                    report,
                    reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                    reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                    device_descriptors,
                    device_candidate_offsets,
                    device_candidate_counts,
                    options.hazards,
                    device_sparse_crt_rank_by_offset,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),
                    window_size,
                    sparse_crt_bitmap_words,
                    last_sparse_crt_generation,
                    device_sparse_crt_queue,
                    device_sparse_crt_row_generations,
                    device_candidate_cursors,
                    device_sparse_crt_row_remaining,
                    device_sparse_crt_row_dispositions,
                    device_sparse_crt_positive_bitmaps,
                    device_sparse_crt_actual_test_count,
                    device_positive_count,
                    device_sparse_crt_stale_generation_count,
                    device_sparse_crt_integrity_error_count);
            CUDA_CHECK(cudaGetLastError());
          } else if (crt_sparse_dense_active_compact_enabled) {
            for (uint32_t wave = 0u;
                 wave < dense_wave_rounds;
                 ++wave) {
              const uint32_t active_wave_width =
                  wave == 0u
                      ? crt_sparse_dense_wave_width
                      : dense_tail_wave_width;
              CUDA_CHECK(cudaMemset(
                  device_bitmap_frontier_active_count,
                  0,
                  sizeof(uint32_t)));
              compact_dense_sparse_active_rows<<<
                  (options.hazards + 255u) / 256u, 256u>>>(
                      device_wave_active_rows,
                      options.hazards,
                      device_hazard_ids,
                      device_bitmap_frontier_active_count);
              CUDA_CHECK(cudaGetLastError());
              uint32_t active_row_count = 0u;
              CUDA_CHECK(cudaMemcpy(
                  &active_row_count,
                  device_bitmap_frontier_active_count,
                  sizeof(active_row_count),
                  cudaMemcpyDeviceToHost));
              if (active_row_count == 0u)
                break;
              if (active_row_count > options.hazards) {
                throw std::runtime_error(
                    "dense active row count exceeds row domain");
              }
              const uint32_t active_wave_slots =
                  active_row_count * active_wave_width;
              const uint32_t active_dense_blocks =
                  (active_wave_slots + kDenseInstancesPerBlock - 1u) /
                  kDenseInstancesPerBlock;
              prepare_dense_sparse_active_wave<<<
                  (active_wave_slots + 255u) / 256u, 256u>>>(
                      device_descriptors,
                      device_candidate_offsets,
                      device_candidate_counts,
                      device_candidate_cursors,
                      device_hazard_ids,
                      active_row_count,
                      active_wave_width,
                      device_wave_descriptors,
                      device_wave_results,
                      device_sparse_crt_actual_test_count);
              CUDA_CHECK(cudaGetLastError());
              launch_astra_gecc_or_reference<kDenseTpi>(
                      report,
                      reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                      reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                      device_wave_descriptors,
                      device_wave_results,
                      active_wave_slots,
                      device_positive_count);
              CUDA_CHECK(cudaGetLastError());
              scatter_dense_sparse_crt_results<<<
                  (active_wave_slots + 255u) / 256u, 256u>>>(
                      device_wave_descriptors,
                      device_wave_results,
                      active_wave_slots,
                      device_sparse_crt_rank_by_offset,
                      static_cast<uint32_t>(sparse_crt_offsets.size()),
                      sparse_crt_bitmap_words,
                      options.hazards,
                      device_sparse_crt_positive_bitmaps,
                      device_sparse_crt_row_dispositions,
                      device_sparse_crt_integrity_error_count);
              CUDA_CHECK(cudaGetLastError());
              finalize_dense_sparse_active_wave<<<
                  (active_row_count + 127u) / 128u, 128u>>>(
                      device_wave_results,
                      device_candidate_counts,
                      device_hazard_ids,
                      active_row_count,
                      active_wave_width,
                      device_candidate_cursors,
                      device_wave_active_rows,
                      device_sparse_crt_row_remaining,
                      device_sparse_crt_row_dispositions,
                      device_sparse_crt_integrity_error_count,
                      nullptr,
                      nullptr,
                      0u);
              CUDA_CHECK(cudaGetLastError());
            }
          } else {
            const uint32_t dense_blocks =
                (dense_wave_slots + kDenseInstancesPerBlock - 1u) /
                kDenseInstancesPerBlock;
            for (uint32_t wave = 0u;
                 wave < dense_wave_rounds;
                 ++wave) {
              prepare_crt_candidate_wave<<<
                  (dense_wave_slots + 255u) / 256u, 256u>>>(
                      device_descriptors,
                      device_candidate_offsets,
                      device_candidate_counts,
                      device_candidate_cursors,
                      device_wave_active_rows,
                      options.hazards,
                      crt_sparse_dense_wave_width,
                      device_wave_descriptors,
                      device_wave_results,
                      device_sparse_crt_actual_test_count);
              CUDA_CHECK(cudaGetLastError());
              launch_astra_gecc_or_reference<kDenseTpi>(
                      report,
                      reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                      reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                      device_wave_descriptors,
                      device_wave_results,
                      dense_wave_slots,
                      device_positive_count);
              CUDA_CHECK(cudaGetLastError());
              scatter_dense_sparse_crt_results<<<
                  (dense_wave_slots + 255u) / 256u, 256u>>>(
                      device_wave_descriptors,
                      device_wave_results,
                      dense_wave_slots,
                      device_sparse_crt_rank_by_offset,
                      static_cast<uint32_t>(sparse_crt_offsets.size()),
                      sparse_crt_bitmap_words,
                      options.hazards,
                      device_sparse_crt_positive_bitmaps,
                      device_sparse_crt_row_dispositions,
                      device_sparse_crt_integrity_error_count);
              CUDA_CHECK(cudaGetLastError());
              finalize_dense_sparse_crt_wave_rows<<<
                  (options.hazards + 127u) / 128u, 128u>>>(
                      device_wave_results,
                      device_candidate_counts,
                      options.hazards,
                      crt_sparse_dense_wave_width,
                      device_candidate_cursors,
                      device_wave_active_rows,
                      device_sparse_crt_row_remaining,
                      device_sparse_crt_row_dispositions,
                      device_sparse_crt_integrity_error_count);
              CUDA_CHECK(cudaGetLastError());
            }
          }
          }
          if (g2_mode == 1) {
            static std::atomic<bool> first_row_accounting{false};
            if (!first_row_accounting.exchange(true)) {
              if (mithril_host_free_prefix) {
                CUDA_CHECK(cudaMemcpy(
                    host_row_candidate_counts.data(), device_candidate_counts,
                    static_cast<size_t>(options.hazards) * sizeof(uint32_t),
                    cudaMemcpyDeviceToHost));
              }
              std::uint64_t count_bins[4] = {};
              std::uint64_t disposition_bins[4] = {};
              std::uint64_t candidate_total = 0u;
              std::uint32_t candidate_maximum = 0u;
              std::vector<std::uint32_t> terminal_rows(options.hazards);
              CUDA_CHECK(cudaMemcpy(
                  terminal_rows.data(), device_sparse_crt_row_dispositions,
                  static_cast<size_t>(options.hazards) * sizeof(std::uint32_t),
                  cudaMemcpyDeviceToHost));
              for (std::uint32_t row = 0u; row < options.hazards; ++row) {
                const auto count = host_row_candidate_counts[row];
                ++count_bins[std::min<std::uint32_t>(count, 3u)];
                candidate_total += count;
                candidate_maximum = std::max(candidate_maximum, count);
                const auto disposition = terminal_rows[row];
                if (disposition < 4u)
                  ++disposition_bins[disposition];
              }
              std::fprintf(stderr,
                  "[astra-row-accounting] rows=%u candidates=%llu max=%u "
                  "count_0=%llu count_1=%llu count_2=%llu count_gt2=%llu "
                  "active=%llu empty=%llu nonempty=%llu skipped=%llu\n",
                  options.hazards,
                  static_cast<unsigned long long>(candidate_total),
                  candidate_maximum,
                  static_cast<unsigned long long>(count_bins[0]),
                  static_cast<unsigned long long>(count_bins[1]),
                  static_cast<unsigned long long>(count_bins[2]),
                  static_cast<unsigned long long>(count_bins[3]),
                  static_cast<unsigned long long>(disposition_bins[0]),
                  static_cast<unsigned long long>(disposition_bins[1]),
                  static_cast<unsigned long long>(disposition_bins[2]),
                  static_cast<unsigned long long>(disposition_bins[3]));
            }
          }
          verify_astra_g2_shadow(g2_shadow,g2_domain,g2_control);
          }
        }
      } else if (persistent_sparse_frontier) {
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_tested_bitmaps,
            0,
            sparse_bitmap_bytes));
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_left_anchors,
            0xff,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_right_anchors,
            0xff,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_row_dispositions,
            0,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
#if GAPMINER_CUDA_WIZZ_S1024_ONLY
        if (crt_two_anchor_global_queue_enabled) {
          const uint32_t report_span = (window_size - 1u) / 2u;
          const uint32_t left_begin = report_span / 2u;
          const uint32_t left_end =
              std::min(compaction_minimum_gap, report_span);
          if (left_begin >= left_end || report_span >= window_size)
            throw std::runtime_error(
                "two-anchor dual queue has no complete witness bands");
          const unsigned long long band_ticket_count =
              static_cast<unsigned long long>(sparse_crt_offsets.size()) *
              options.hazards;
          const auto launch_anchor_band =
              [&](uint32_t begin, uint32_t end, uint32_t *anchors) {
                fermat_sparse_crt_rank_queue_windowed<
                    kWizzQualifiedBits, 8u, 5u,
                    true, false, false, false, true, true>
                    <<<sparse_crt_queue_blocks,
                       sparse_crt_queue_threads>>>(
                        report,
                        reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base),
                        reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step),
                        device_sparse_crt_offsets,
                        static_cast<uint32_t>(sparse_crt_offsets.size()),
                        device_sparse_crt_composite_bitmaps,
                        sparse_crt_bitmap_words,
                        origin,
                        options.hazards,
                        last_sparse_crt_generation,
                        device_sparse_crt_queue,
                        device_sparse_crt_row_generations,
                        device_sparse_crt_row_remaining,
                        device_sparse_crt_row_dispositions,
                        device_sparse_crt_positive_bitmaps,
                        device_sparse_crt_actual_test_count,
                        device_positive_count,
                        device_sparse_crt_stale_generation_count,
                        device_persistent_edge_tested_bitmaps,
                        anchors,
                        begin,
                        end);
                CUDA_CHECK(cudaGetLastError());
              };
          launch_anchor_band(
              left_begin, left_end,
              device_persistent_edge_left_anchors);
          initialize_sparse_crt_row_states<<<
              (options.hazards + 127u) / 128u, 128u>>>(
                  device_sparse_crt_composite_bitmaps,
                  options.hazards,
                  static_cast<uint32_t>(sparse_crt_offsets.size()),
                  sparse_crt_bitmap_words,
                  last_sparse_crt_generation,
                  device_sparse_crt_row_generations,
                  device_sparse_crt_row_remaining,
                  device_sparse_crt_row_dispositions);
          CUDA_CHECK(cudaGetLastError());
          initialize_sparse_crt_queue<<<1u, 1u>>>(
              device_sparse_crt_queue,
              last_sparse_crt_generation,
              band_ticket_count);
          CUDA_CHECK(cudaGetLastError());
          launch_anchor_band(
              report_span, window_size,
              device_persistent_edge_right_anchors);
          finalize_sparse_two_anchor_global_rows<<<
              (options.hazards + 127u) / 128u, 128u>>>(
                  device_persistent_edge_left_anchors,
                  device_persistent_edge_right_anchors,
                  options.hazards,
                  window_size,
                  compaction_minimum_gap,
                  device_persistent_edge_row_dispositions);
          CUDA_CHECK(cudaGetLastError());
          std::vector<uint32_t> dispositions(options.hazards);
          CUDA_CHECK(cudaMemcpy(
              dispositions.data(),
              device_persistent_edge_row_dispositions,
              dispositions.size() * sizeof(uint32_t),
              cudaMemcpyDeviceToHost));
          const char *const force_replay_value =
              std::getenv("GAPMINER_CRT_FORCE_EXHAUSTIVE_REPLAY");
          const bool force_replay = force_replay_value != nullptr &&
              std::strcmp(force_replay_value, "1") == 0;
          if (force_replay) {
            std::fill(dispositions.begin(), dispositions.end(), 2u);
            CUDA_CHECK(cudaMemcpy(
                device_persistent_edge_row_dispositions,
                dispositions.data(),
                dispositions.size() * sizeof(uint32_t),
                cudaMemcpyHostToDevice));
          }
          std::vector<uint8_t> replay_mask(options.hazards, 0u);
          bool needs_replay = false;
          for (uint32_t row = 0u; row < options.hazards; ++row) {
            if (dispositions[row] != 1u && dispositions[row] != 2u)
              throw std::runtime_error(
                  "two-anchor global queue left a row undecided");
            if (dispositions[row] == 2u) {
              replay_mask[row] = 1u;
              initial_global_replay_mask[row] = 1u;
              needs_replay = true;
            }
          }
          if (needs_replay) {
            CUDA_CHECK(cudaMemcpy(
                device_wave_active_rows,
                replay_mask.data(),
                replay_mask.size() * sizeof(uint8_t),
                cudaMemcpyHostToDevice));
            std::vector<uint8_t> confirmed_mask(options.hazards, 0u);
            CUDA_CHECK(cudaMemcpy(
                confirmed_mask.data(),
                device_wave_active_rows,
                confirmed_mask.size() * sizeof(uint8_t),
                cudaMemcpyDeviceToHost));
            if (confirmed_mask != replay_mask)
              throw std::runtime_error(
                  "two-anchor exhaustive replay mask roundtrip failed");
            initialize_sparse_crt_queue<<<1u, 1u>>>(
                device_sparse_crt_queue,
                last_sparse_crt_generation,
                band_ticket_count);
            CUDA_CHECK(cudaGetLastError());
            fermat_sparse_crt_rank_queue_windowed<
                kWizzQualifiedBits, 8u, 5u,
                true, false, false, false, true, false, true>
                <<<sparse_crt_queue_blocks,
                   sparse_crt_queue_threads>>>(
                    report,
                    reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base),
                    reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step),
                    device_sparse_crt_offsets,
                    static_cast<uint32_t>(sparse_crt_offsets.size()),
                    device_sparse_crt_composite_bitmaps,
                    sparse_crt_bitmap_words,
                    origin,
                    options.hazards,
                    last_sparse_crt_generation,
                    device_sparse_crt_queue,
                    device_sparse_crt_row_generations,
                    device_sparse_crt_row_remaining,
                    device_sparse_crt_row_dispositions,
                    device_sparse_crt_positive_bitmaps,
                    device_sparse_crt_actual_test_count,
                    device_positive_count,
                    device_sparse_crt_stale_generation_count,
                    device_persistent_edge_tested_bitmaps,
                    nullptr,
                    0u,
                    0u,
                    device_wave_active_rows);
            CUDA_CHECK(cudaGetLastError());
          }
        } else if (crt_two_anchor_frontier_enabled) {
          fermat_sparse_crt_rows_persistent_edge_windowed<
              kWizzQualifiedBits, 8u, 5u, true, false, true>
              <<<options.hazards, kBlockThreads>>>(
                  report,
                  reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base),
                  reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step),
                  device_sparse_crt_offsets,
                  device_sparse_crt_rank_by_offset,
                  static_cast<uint32_t>(sparse_crt_offsets.size()),
                  device_sparse_crt_composite_bitmaps,
                  sparse_crt_bitmap_words,
                  nullptr,
                  origin,
                  options.hazards,
                  window_size,
                  compaction_minimum_gap,
                  false,
                  device_persistent_edge_tested_bitmaps,
                  device_sparse_crt_positive_bitmaps,
                  device_persistent_edge_left_anchors,
                  device_persistent_edge_right_anchors,
                  device_persistent_edge_row_dispositions,
                  device_sparse_crt_actual_test_count,
                  device_positive_count);
        } else
#endif
        fermat_sparse_crt_rows_persistent_edge_windowed<
            768u, 4u, 5u, true, false>
            <<<options.hazards, kBlockThreads>>>(
                report,
                reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                device_sparse_crt_offsets,
                device_sparse_crt_rank_by_offset,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                device_sparse_crt_composite_bitmaps,
                sparse_crt_bitmap_words,
                nullptr,
                origin,
                options.hazards,
                window_size,
                compaction_minimum_gap,
                false,
                device_persistent_edge_tested_bitmaps,
                device_sparse_crt_positive_bitmaps,
                device_persistent_edge_left_anchors,
                device_persistent_edge_right_anchors,
                device_persistent_edge_row_dispositions,
                device_sparse_crt_actual_test_count,
                device_positive_count);
      } else {
        if (crt_sparse_warp_row_enabled) {
          fermat_sparse_crt_warp_row_windowed<
              768u, 8u, 5u, true, false, true>
              <<<options.hazards, 128u>>>(
                  report,
                  reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                  reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                  device_sparse_crt_offsets,
                  static_cast<uint32_t>(sparse_crt_offsets.size()),
                  device_sparse_crt_composite_bitmaps,
                  sparse_crt_bitmap_words,
                  origin,
                  options.hazards,
                  last_sparse_crt_generation,
                  device_sparse_crt_row_generations,
                  device_sparse_crt_row_remaining,
                  device_sparse_crt_row_dispositions,
                  device_sparse_crt_positive_bitmaps,
                  device_sparse_crt_actual_test_count,
                  device_positive_count,
                  device_sparse_crt_stale_generation_count);
        } else {
#if GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE
      fermat_sparse_crt_rank_queue_native_cios_s512
          <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
              reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
              reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
              device_sparse_crt_offsets,
              static_cast<uint32_t>(sparse_crt_offsets.size()),
              device_sparse_crt_composite_bitmaps,
              sparse_crt_bitmap_words,
              options.hazards,
              last_sparse_crt_generation,
              device_sparse_crt_queue,
              device_sparse_crt_row_generations,
              device_sparse_crt_row_remaining,
              device_sparse_crt_row_dispositions,
              device_sparse_crt_positive_bitmaps,
              device_sparse_crt_actual_test_count,
              device_positive_count,
              device_sparse_crt_stale_generation_count,
              device_sparse_crt_integrity_error_count);
#elif GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
      fermat_sparse_crt_rank_queue_windowed<
          kWizzQualifiedBits, 8u, 5u, true, false, false, false, true>
          <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
              report,
              reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base),
              reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step),
              device_sparse_crt_offsets,
              static_cast<uint32_t>(sparse_crt_offsets.size()),
              device_sparse_crt_composite_bitmaps,
              sparse_crt_bitmap_words,
              origin,
              options.hazards,
              last_sparse_crt_generation,
              device_sparse_crt_queue,
              device_sparse_crt_row_generations,
              device_sparse_crt_row_remaining,
              device_sparse_crt_row_dispositions,
              device_sparse_crt_positive_bitmaps,
              device_sparse_crt_actual_test_count,
              device_positive_count,
              device_sparse_crt_stale_generation_count);
#else
      if (crt_sparse_binary_exponent_enabled) {
        fermat_sparse_crt_rank_queue_windowed<
            768u, 8u, 5u, true, false, false, false, true>
            <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
                report,
                reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                device_sparse_crt_offsets,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                device_sparse_crt_composite_bitmaps,
                sparse_crt_bitmap_words,
                origin,
                options.hazards,
                last_sparse_crt_generation,
                device_sparse_crt_queue,
                device_sparse_crt_row_generations,
                device_sparse_crt_row_remaining,
                device_sparse_crt_row_dispositions,
                device_sparse_crt_positive_bitmaps,
                device_sparse_crt_actual_test_count,
                device_positive_count,
                device_sparse_crt_stale_generation_count);
      } else {
        fermat_sparse_crt_rank_queue_windowed<
            768u, 8u, 5u, true, false, false, false, false>
            <<<sparse_crt_queue_blocks, sparse_crt_queue_threads>>>(
                report,
                reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                device_sparse_crt_offsets,
                static_cast<uint32_t>(sparse_crt_offsets.size()),
                device_sparse_crt_composite_bitmaps,
                sparse_crt_bitmap_words,
                origin,
                options.hazards,
                last_sparse_crt_generation,
                device_sparse_crt_queue,
                device_sparse_crt_row_generations,
                device_sparse_crt_row_remaining,
                device_sparse_crt_row_dispositions,
                device_sparse_crt_positive_bitmaps,
                device_sparse_crt_actual_test_count,
                device_positive_count,
                device_sparse_crt_stale_generation_count);
      }
#endif
        }
      }
      CUDA_CHECK(cudaGetLastError());
      if (persistent_sparse_frontier) {
        const uint32_t rank_count =
            static_cast<uint32_t>(sparse_crt_offsets.size());
        std::vector<uint32_t> composite(
            static_cast<size_t>(options.hazards) * sparse_crt_bitmap_words);
        std::vector<uint32_t> tested(composite.size());
        std::vector<uint32_t> positives(composite.size());
        host_persistent_edge_row_dispositions.resize(options.hazards);
        host_persistent_edge_left_anchors.resize(options.hazards);
        host_persistent_edge_right_anchors.resize(options.hazards);
        const auto snapshot = [&]() {
          CUDA_CHECK(cudaMemcpy(
              composite.data(),
              device_sparse_crt_composite_bitmaps,
              sparse_bitmap_bytes,
              cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(
              tested.data(),
              device_persistent_edge_tested_bitmaps,
              sparse_bitmap_bytes,
              cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(
              positives.data(),
              device_sparse_crt_positive_bitmaps,
              sparse_bitmap_bytes,
              cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(
              host_persistent_edge_row_dispositions.data(),
              device_persistent_edge_row_dispositions,
              static_cast<size_t>(options.hazards) * sizeof(uint32_t),
              cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(
              host_persistent_edge_left_anchors.data(),
              device_persistent_edge_left_anchors,
              static_cast<size_t>(options.hazards) * sizeof(uint32_t),
              cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(
              host_persistent_edge_right_anchors.data(),
              device_persistent_edge_right_anchors,
              static_cast<size_t>(options.hazards) * sizeof(uint32_t),
              cudaMemcpyDeviceToHost));
        };
        snapshot();
        const std::vector<uint32_t> first_snapshot_composite = composite;
        const std::vector<uint32_t> first_snapshot_tested = tested;
        const std::vector<uint32_t> first_snapshot_dispositions =
            host_persistent_edge_row_dispositions;
        std::vector<uint8_t> hostile_replay_mask(options.hazards, 0u);
        const auto anchor_snapshot_finished =
            std::chrono::steady_clock::now();

        std::vector<uint32_t> tainted_rows;
        uint32_t anchor_gpu_classified = 0u;
        uint32_t anchor_gpu_fallback = 0u;
        uint32_t anchor_gpu_shadow_mismatch = 0u;
#if !GAPMINER_E03C5_UNSAFE_SPECULATIVE_CEILING
        std::vector<uint32_t> rows_to_verify;
        rows_to_verify.reserve(options.hazards);
        std::vector<uint8_t> tainted_flags(options.hazards, 0u);
        for (uint32_t row = 0u; row < options.hazards; ++row) {
          const uint32_t disposition =
              host_persistent_edge_row_dispositions[row];
          if (disposition != 1u && disposition != 2u) {
            throw std::runtime_error(
                "persistent sparse edge row has invalid disposition");
          }
          if (disposition != 1u)
            continue;
          const uint32_t left = host_persistent_edge_left_anchors[row];
          const uint32_t right = host_persistent_edge_right_anchors[row];
          bool valid = left != UINT32_MAX && left < right &&
                       right < window_size &&
                       right - left < compaction_minimum_gap;
          if (crt_two_anchor_frontier_enabled) {
            const uint32_t report_span = (window_size - 1u) / 2u;
            valid = valid && left < compaction_minimum_gap &&
                    right >= report_span;
          }
          if (valid) {
            const uint32_t left_rank =
                sparse_crt_rank_by_offset[left];
            const uint32_t right_rank =
                sparse_crt_rank_by_offset[right];
            valid = left_rank < rank_count && right_rank < rank_count;
            if (valid) {
              const size_t row_word =
                  static_cast<size_t>(row) * sparse_crt_bitmap_words;
              const uint32_t left_mask = 1u << (left_rank & 31u);
              const uint32_t right_mask = 1u << (right_rank & 31u);
              valid =
                  (tested[row_word + (left_rank >> 5u)] & left_mask) != 0u &&
                  (positives[row_word + (left_rank >> 5u)] & left_mask) != 0u &&
                  (tested[row_word + (right_rank >> 5u)] & right_mask) != 0u &&
                  (positives[row_word + (right_rank >> 5u)] & right_mask) != 0u;
            }
          }
          if (valid)
            rows_to_verify.push_back(row);
          else
            tainted_flags[row] = 1u;
        }
        const char *const parallel_value =
            std::getenv("GAPMINER_CRT_ANCHOR_PARALLEL");
        const char *const gpu_batch_value =
            std::getenv("GAPMINER_CRT_ANCHOR_GPU_BATCH");
        const bool gpu_batch =
            gpu_batch_value != nullptr &&
            std::strcmp(gpu_batch_value, "1") == 0 &&
            crt_two_anchor_frontier_enabled;
        const char *const shadow_value =
            std::getenv("GAPMINER_CRT_ANCHOR_GPU_SHADOW");
        const bool gpu_shadow =
            gpu_batch && shadow_value != nullptr &&
            std::strcmp(shadow_value, "1") == 0;
        if (gpu_batch) {
          std::vector<std::unique_ptr<ScopedMpz>> anchor_values;
          std::vector<mpz_srcptr> anchor_inputs;
          std::vector<uint32_t> anchor_rows;
          anchor_values.reserve(rows_to_verify.size() * 2u);
          anchor_inputs.reserve(rows_to_verify.size() * 2u);
          anchor_rows.reserve(rows_to_verify.size() * 2u);
          ScopedMpz hazard_value;
          ScopedMpz row_base;
          ScopedMpz delta;
          for (const uint32_t row : rows_to_verify) {
            const uint64_t absolute_hazard = origin + row;
            mpz_import(
                hazard_value.value, 1u, -1,
                sizeof(absolute_hazard), 0, 0,
                &absolute_hazard);
            mpz_mul(delta.value, hazard_value.value, step_big);
            mpz_add(row_base.value, base, delta.value);
            for (const uint32_t offset : {
                     host_persistent_edge_left_anchors[row],
                     host_persistent_edge_right_anchors[row]}) {
              anchor_values.emplace_back(
                  std::make_unique<ScopedMpz>());
              mpz_add_ui(
                  anchor_values.back()->value, row_base.value, offset);
              anchor_inputs.push_back(anchor_values.back()->value);
              anchor_rows.push_back(row);
            }
          }
          std::vector<Gmp630PrpClassification> classifications;
          try {
            classifications = classify_gmp630_candidates(anchor_inputs);
          } catch (...) {
            /* An unavailable accelerator is not a reason to lose a row. */
          }
          ScopedMpz canonical_previous;
          ScopedMpz canonical_next;
          const auto canonical_anchor = [&](mpz_srcptr candidate) {
            mpz_sub_ui(canonical_previous.value, candidate, 2u);
            mpz_nextprime(
                canonical_next.value, canonical_previous.value);
            return mpz_cmp(canonical_next.value, candidate) == 0;
          };
          for (size_t index = 0u; index < anchor_inputs.size(); ++index) {
            bool known = false;
            bool gpu_probable = false;
            if (classifications.size() == anchor_inputs.size() &&
                classifications[index].source_index == index) {
              const Gmp630PrpVerdict verdict =
                  classifications[index].verdict;
              known = verdict == Gmp630PrpVerdict::Gmp630Probable ||
                      verdict == Gmp630PrpVerdict::Composite;
              gpu_probable =
                  verdict == Gmp630PrpVerdict::Gmp630Probable;
            }
            bool probable = gpu_probable;
            if (!known || gpu_shadow) {
              const bool canonical = canonical_anchor(
                  anchor_inputs[index]);
              if (!known) {
                probable = canonical;
                ++anchor_gpu_fallback;
              } else if (canonical != gpu_probable) {
                probable = canonical;
                ++anchor_gpu_shadow_mismatch;
              }
            } else {
              ++anchor_gpu_classified;
            }
            if (!probable)
              tainted_flags[anchor_rows[index]] = 1u;
          }
        } else {
        const bool parallel_exact =
            parallel_value != nullptr &&
            std::strcmp(parallel_value, "1") == 0 &&
            crt_two_anchor_frontier_enabled;
        const uint32_t worker_count =
            parallel_exact
                ? std::min<uint32_t>(
                      8u, static_cast<uint32_t>(rows_to_verify.size()))
                : 1u;
        std::atomic<size_t> next_row{0u};
        std::exception_ptr validation_error;
        std::mutex validation_error_mutex;
        const auto verify_rows = [&]() {
          try {
            ScopedMpz hazard_value;
            ScopedMpz row_base;
            ScopedMpz candidate;
            ScopedMpz delta;
            ScopedMpz canonical_previous;
            ScopedMpz canonical_next;
            for (;;) {
              const size_t index =
                  next_row.fetch_add(1u, std::memory_order_relaxed);
              if (index >= rows_to_verify.size())
                break;
              const uint32_t row = rows_to_verify[index];
              const uint64_t absolute_hazard = origin + row;
              mpz_import(
                  hazard_value.value, 1u, -1,
                  sizeof(absolute_hazard), 0, 0,
                  &absolute_hazard);
              mpz_mul(delta.value, hazard_value.value, step_big);
              mpz_add(row_base.value, base, delta.value);
              const auto anchor_is_exact = [&](uint32_t offset) {
                mpz_set(candidate.value, row_base.value);
                mpz_add_ui(candidate.value, candidate.value, offset);
                mpz_sub_ui(
                    canonical_previous.value, candidate.value, 2u);
                mpz_nextprime(
                    canonical_next.value, canonical_previous.value);
                return mpz_cmp(
                    canonical_next.value, candidate.value) == 0;
              };
              if (!anchor_is_exact(
                      host_persistent_edge_left_anchors[row]) ||
                  !anchor_is_exact(
                      host_persistent_edge_right_anchors[row])) {
                tainted_flags[row] = 1u;
              }
            }
          } catch (...) {
            std::lock_guard<std::mutex> lock(validation_error_mutex);
            if (!validation_error)
              validation_error = std::current_exception();
          }
        };
        std::vector<std::thread> validators;
        try {
          for (uint32_t worker = 1u; worker < worker_count; ++worker)
            validators.emplace_back(verify_rows);
          verify_rows();
        } catch (...) {
          for (std::thread &worker : validators)
            worker.join();
          throw;
        }
        for (std::thread &worker : validators)
          worker.join();
        if (validation_error)
          std::rethrow_exception(validation_error);
        }
        for (uint32_t row = 0u; row < options.hazards; ++row) {
          if (tainted_flags[row] != 0u)
            tainted_rows.push_back(row);
        }
#endif

        if (crt_two_anchor_global_queue_enabled) {
          const char *const timing_trace =
              std::getenv("GAPMINER_CRT_CAUSAL_TRACE");
          if (timing_trace != nullptr &&
              std::strcmp(timing_trace, "1") == 0) {
            const auto anchor_validation_finished =
                std::chrono::steady_clock::now();
            std::cerr
                << "CUDA_TWO_ANCHOR_STAGE"
                << " rows=" << options.hazards
                << " candidate_snapshot_wall_s="
                << std::chrono::duration<double>(
                       anchor_snapshot_finished -
                       anchor_stage_started).count()
                << " host_validation_wall_s="
                << std::chrono::duration<double>(
                        anchor_validation_finished -
                        anchor_snapshot_finished).count()
                << " gpu_anchor_classified=" << anchor_gpu_classified
                << " gpu_anchor_fallback=" << anchor_gpu_fallback
                << " gpu_anchor_shadow_mismatch="
                << anchor_gpu_shadow_mismatch
                << " tainted=" << tainted_rows.size()
                << '\n';
          }
        }

        if (!tainted_rows.empty()) {
          std::vector<uint8_t> replay_mask(options.hazards, 0u);
          for (const uint32_t row : tainted_rows) {
            replay_mask[row] = 1u;
            hostile_replay_mask[row] = 1u;
          }
          CUDA_CHECK(cudaMemcpy(
              device_wave_active_rows,
              replay_mask.data(),
              replay_mask.size() * sizeof(uint8_t),
              cudaMemcpyHostToDevice));
          clear_selected_sparse_frontier_rows<<<
              options.hazards, 128u>>>(
                  device_wave_active_rows,
                  options.hazards,
                  sparse_crt_bitmap_words,
                  device_persistent_edge_tested_bitmaps,
                  device_sparse_crt_positive_bitmaps,
                  device_persistent_edge_left_anchors,
                  device_persistent_edge_right_anchors,
                  device_persistent_edge_row_dispositions);
          CUDA_CHECK(cudaGetLastError());
#if GAPMINER_CUDA_WIZZ_S1024_ONLY
          if (crt_two_anchor_global_queue_enabled) {
            initialize_sparse_crt_queue<<<1u, 1u>>>(
                device_sparse_crt_queue,
                last_sparse_crt_generation,
                static_cast<unsigned long long>(rank_count) *
                    options.hazards);
            CUDA_CHECK(cudaGetLastError());
            fermat_sparse_crt_rank_queue_windowed<
                kWizzQualifiedBits, 8u, 5u,
                true, false, false, false, true, false, true>
                <<<sparse_crt_queue_blocks,
                   sparse_crt_queue_threads>>>(
                    report,
                    reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base),
                    reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step),
                    device_sparse_crt_offsets,
                    rank_count,
                    device_sparse_crt_composite_bitmaps,
                    sparse_crt_bitmap_words,
                    origin,
                    options.hazards,
                    last_sparse_crt_generation,
                    device_sparse_crt_queue,
                    device_sparse_crt_row_generations,
                    device_sparse_crt_row_remaining,
                    device_sparse_crt_row_dispositions,
                    device_sparse_crt_positive_bitmaps,
                    device_sparse_crt_actual_test_count,
                    device_positive_count,
                    device_sparse_crt_stale_generation_count,
                    device_persistent_edge_tested_bitmaps,
                    nullptr,
                    0u,
                    0u,
                    device_wave_active_rows);
          } else if (crt_two_anchor_frontier_enabled) {
            fermat_sparse_crt_rows_persistent_edge_windowed<
                kWizzQualifiedBits, 8u, 5u, true, false, true>
                <<<options.hazards, kBlockThreads>>>(
                    report,
                    reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base),
                    reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step),
                    device_sparse_crt_offsets,
                    device_sparse_crt_rank_by_offset,
                    rank_count,
                    device_sparse_crt_composite_bitmaps,
                    sparse_crt_bitmap_words,
                    device_wave_active_rows,
                    origin,
                    options.hazards,
                    window_size,
                    compaction_minimum_gap,
                    true,
                    device_persistent_edge_tested_bitmaps,
                    device_sparse_crt_positive_bitmaps,
                    device_persistent_edge_left_anchors,
                    device_persistent_edge_right_anchors,
                    device_persistent_edge_row_dispositions,
                    device_sparse_crt_actual_test_count,
                    device_positive_count);
          } else
#endif
          fermat_sparse_crt_rows_persistent_edge_windowed<
              768u, 4u, 5u, true, false>
              <<<options.hazards, kBlockThreads>>>(
                  report,
                  reinterpret_cast<cgbn_mem_t<768u> *>(device_batch_base),
                  reinterpret_cast<cgbn_mem_t<768u> *>(device_step),
                  device_sparse_crt_offsets,
                  device_sparse_crt_rank_by_offset,
                  rank_count,
                  device_sparse_crt_composite_bitmaps,
                  sparse_crt_bitmap_words,
                  device_wave_active_rows,
                  origin,
                  options.hazards,
                  window_size,
                  compaction_minimum_gap,
                  true,
                  device_persistent_edge_tested_bitmaps,
                  device_sparse_crt_positive_bitmaps,
                  device_persistent_edge_left_anchors,
                  device_persistent_edge_right_anchors,
                  device_persistent_edge_row_dispositions,
                  device_sparse_crt_actual_test_count,
                  device_positive_count);
          CUDA_CHECK(cudaGetLastError());
          snapshot();
          host_persistent_edge_hostile_replay_tests = 0u;
          for (const uint32_t row : tainted_rows) {
            if (host_persistent_edge_row_dispositions[row] != 2u) {
              throw std::runtime_error(
                  "persistent sparse hostile replay did not exhaust row");
            }
          }
        }

        uint64_t survivor_count = 0u;
        uint64_t tested_count = 0u;
        uint64_t positive_count = 0u;
        host_persistent_edge_covered_rows = 0u;
        host_persistent_edge_fallback_rows = 0u;
        for (uint32_t row = 0u; row < options.hazards; ++row) {
          const uint32_t disposition =
              host_persistent_edge_row_dispositions[row];
          host_persistent_edge_covered_rows += disposition == 1u ? 1u : 0u;
          host_persistent_edge_fallback_rows += disposition == 2u ? 1u : 0u;
          for (uint32_t word = 0u; word < sparse_crt_bitmap_words; ++word) {
            uint32_t valid_mask = UINT32_MAX;
            if (word + 1u == sparse_crt_bitmap_words &&
                (rank_count & 31u) != 0u)
              valid_mask = (1u << (rank_count & 31u)) - 1u;
            const size_t index =
                static_cast<size_t>(row) * sparse_crt_bitmap_words + word;
            const uint32_t survivors = (~composite[index]) & valid_mask;
            const uint32_t row_tested = tested[index] & valid_mask;
            const uint32_t row_positive = positives[index] & valid_mask;
            if ((row_tested & ~survivors) != 0u ||
                (row_positive & ~row_tested) != 0u ||
                (disposition == 2u && row_tested != survivors)) {
              std::ostringstream failure;
              failure << "persistent sparse frontier violates bitmap conservation"
                      << " origin=" << origin
                      << " row=" << row
                      << " word=" << word
                      << " disposition=" << disposition
                      << " initial_disposition="
                      << first_snapshot_dispositions[row]
                      << " initial_replay="
                      << static_cast<uint32_t>(
                             initial_global_replay_mask[row])
                      << " hostile_replay="
                      << static_cast<uint32_t>(hostile_replay_mask[row])
                      << " left=" << host_persistent_edge_left_anchors[row]
                      << " right=" << host_persistent_edge_right_anchors[row]
                      << " rank_count=" << rank_count
                      << " survivors=0x" << std::hex << survivors
                      << " tested=0x" << row_tested
                      << " positives=0x" << row_positive
                      << " first_survivors=0x"
                      << ((~first_snapshot_composite[index]) & valid_mask)
                      << " first_tested=0x"
                      << (first_snapshot_tested[index] & valid_mask)
                      << " extra=0x" << (row_tested & ~survivors)
                      << " untested=0x" << (survivors & ~row_tested)
                      << " unaccounted=0x" << (row_positive & ~row_tested);
              throw std::runtime_error(failure.str());
            }
            uint32_t bits = survivors;
            while (bits != 0u) {
              bits &= bits - 1u;
              ++survivor_count;
            }
            bits = row_tested;
            while (bits != 0u) {
              bits &= bits - 1u;
              ++tested_count;
            }
            bits = row_positive;
            while (bits != 0u) {
              bits &= bits - 1u;
              ++positive_count;
            }
          }
        }
        uint32_t physical_tests = 0u;
        CUDA_CHECK(cudaMemcpy(
            &physical_tests,
            device_sparse_crt_actual_test_count,
            sizeof(physical_tests),
            cudaMemcpyDeviceToHost));
        if (tested_count > survivor_count ||
            physical_tests < tested_count ||
            survivor_count - tested_count > UINT32_MAX ||
            positive_count > UINT32_MAX) {
          throw std::runtime_error(
              "persistent sparse frontier count conservation failed");
        }
        host_persistent_edge_actual_tests = physical_tests;
        host_persistent_edge_certified_candidates =
            static_cast<uint32_t>(survivor_count - tested_count);
        host_persistent_edge_hostile_replay_tests =
            physical_tests - static_cast<uint32_t>(tested_count);
        host_positive_count = static_cast<uint32_t>(positive_count);
        CUDA_CHECK(cudaMemcpy(
            device_positive_count,
            &host_positive_count,
            sizeof(host_positive_count),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(
            device_prime_bitmaps,
            0,
            static_cast<size_t>(options.hazards) * bitmap_words *
                sizeof(uint32_t)));
        const uint32_t scatter_count = options.hazards * rank_count;
        scatter_sparse_positive_rows_to_full<<<
            (scatter_count + 255u) / 256u, 256u>>>(
                device_sparse_crt_offsets,
                rank_count,
                device_sparse_crt_positive_bitmaps,
                sparse_crt_bitmap_words,
                options.hazards,
                bitmap_words,
                device_prime_bitmaps);
        CUDA_CHECK(cudaGetLastError());
        persistent_edge_frontier_ready = true;
      }
      CUDA_CHECK(cudaEventRecord(event_after_fermat));

      const auto sparse_d2h_started =
          std::chrono::steady_clock::now();
      uint32_t stale_generations = 0u;
      uint32_t integrity_errors = 0u;
      CUDA_CHECK(cudaMemcpy(
          &host_candidate_count,
          device_sparse_crt_actual_test_count,
          sizeof(host_candidate_count),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &host_positive_count,
          device_positive_count,
          sizeof(host_positive_count),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &stale_generations,
          device_sparse_crt_stale_generation_count,
          sizeof(stale_generations),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &integrity_errors,
          device_sparse_crt_integrity_error_count,
          sizeof(integrity_errors),
          cudaMemcpyDeviceToHost));
      last_input_count_d2h_wall_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - sparse_d2h_started).count();
      if (stale_generations != 0u || integrity_errors != 0u) {
        invalidate_pacer_negative_plane_cache();
        throw std::runtime_error(
            "sparse CRT rank queue observed stale or invalid S512 state");
      }
      host_modeled_hazard_sum = 0.0;
      host_equivalent_prime_sum = 0.0;
      host_qualified_gap_count = 0u;
      host_maximum_gap = 0u;
      host_progressive_crt_required_tests = 0u;
      host_gap_start_count = 0u;
      host_gap_open_tail_count = 0u;
      host_gap_selection_discontinuity_count = 0u;
      host_gap_selected_run_count = 0u;
      host_gap_anchor_count = 0u;
      host_gap_provisional_count = 0u;
      host_gap_sparse_overflow = 0u;

      float sieve_milliseconds = 0.0f;
      float fermat_milliseconds = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(
          &sieve_milliseconds, event_start, event_after_sieve));
      CUDA_CHECK(cudaEventElapsedTime(
          &fermat_milliseconds, event_after_sieve, event_after_fermat));
      last_sieve_gpu_seconds =
          static_cast<double>(sieve_milliseconds) / 1000.0;
      last_fermat_gpu_seconds =
          static_cast<double>(fermat_milliseconds) / 1000.0;
      if (produce_macro &&
          !sparse_crt_macro_sieve_cache.commit_producer(
              origin, macro_key)) {
        invalidate_pacer_negative_plane_cache();
        throw std::runtime_error(
            "sparse CRT macro sieve producer commit failed");
      }
      if (produce_repair &&
          !occ_zero_repair_cache.commit_producer(
              origin, repair_key)) {
        invalidate_pacer_negative_plane_cache();
        throw std::runtime_error(
            "CRT OCC repair producer commit failed");
      }
      if (produce_dense_negative_plane &&
          !pacer_negative_plane_cache.commit_producer(
              origin, dense_negative_plane_key)) {
        throw std::runtime_error(
            "dense negative-plane producer commit failed");
      }
      if (produce_dense_negative_plane)
        ++pacer_negative_plane_productions;
      else if (serve_dense_negative_plane)
        ++pacer_negative_plane_serves;
      else if (crt_sparse_dense_negative_plane_cache_enabled)
        ++pacer_negative_plane_legacy_batches;
      return host_candidate_count;
    }
    if (active_sieve_core == "combined") {
      trace_execute_stage("dense_sieve_begin");
      prepare_batch_residues<<<
          (active_sieve_primes + 255u) / 256u, 256u>>>(
              device_primes,
              device_base_residues,
              device_step_residues,
              origin,
              active_sieve_primes,
              device_batch_base_residues);
      CUDA_CHECK(cudaGetLastError());
    }
    const uint32_t bitmap_total = options.hazards * bitmap_words;
    initialize_bitmaps<<<
        (bitmap_total + 255u) / 256u, 256u>>>(
            device_template,
            device_bitmaps,
            options.hazards,
            bitmap_words);
    CUDA_CHECK(cudaGetLastError());

    const uint32_t marking_count =
        active_sieve_primes - first_marking_prime;
    if (marking_count != 0u) {
      if (active_sieve_core == "combined") {
        const uint32_t split =
            std::max(first_marking_prime, combined_first_prime);
        const uint32_t small_count = split - first_marking_prime;
        if (small_count != 0u) {
          const dim3 small_grid(
              (small_count + 127u) / 128u,
              options.hazards,
              1u);
          mark_composites<<<small_grid, 128u>>>(
              device_primes,
              device_base_residues,
              device_step_residues,
              first_marking_prime,
              split,
              origin,
              options.hazards,
              device_bitmaps,
              window_size,
              bitmap_words);
        }
        const uint32_t combined_count =
            active_sieve_primes - split;
        if (combined_count != 0u) {
          mark_composites_combined_euclid<<<
              (combined_count + 255u) / 256u, 256u>>>(
              device_primes,
              device_batch_base_residues,
              device_step_residues,
              split,
              active_sieve_primes,
              options.hazards,
              device_bitmaps,
              window_size,
              bitmap_words);
        }
      } else {
        const dim3 grid(
            (marking_count + 127u) / 128u,
            options.hazards,
            1u);
        mark_composites<<<grid, 128u>>>(
            device_primes,
            device_base_residues,
            device_step_residues,
            first_marking_prime,
            active_sieve_primes,
            origin,
            options.hazards,
            device_bitmaps,
            window_size,
            bitmap_words);
      }
      CUDA_CHECK(cudaGetLastError());
    }

    const bool progressive_crt =
        options.mode == "gpu-crt" &&
        !options.crt_file.empty() &&
        !checked;
    const uint32_t initial_fermat_window =
        progressive_crt
            ? crt_file_interval_size
            : window_size;
    count_candidates<<<options.hazards, 256u>>>(
        device_bitmaps,
        options.hazards,
        initial_fermat_window,
        bitmap_words,
        device_candidate_counts);
    CUDA_CHECK(cudaGetLastError());
    const char *const row_score_trace =
        std::getenv("GAPMINER_ROW_SCORE_TRACE");
    if (row_score_trace != nullptr &&
        std::strcmp(row_score_trace, "1") == 0) {
      score_hazard_windows<<<
          (options.hazards + 255u) / 256u, 256u>>>(
              device_bitmaps,
              options.hazards,
              window_size,
              bitmap_words,
              minimum_gap_for_target,
              device_candidate_counts,
              device_hazard_scores,
              device_hazard_ids);
      CUDA_CHECK(cudaGetLastError());
    }
    uint32_t *counts_for_scan = device_candidate_counts;
    if (selected_hazards < options.hazards) {
      CUDA_CHECK(cudaMemset(
          device_selected_hazard_mask,
          0,
          static_cast<size_t>(options.hazards) *
              sizeof(uint8_t)));
      CUDA_CHECK(cudaMemset(
          device_selected_candidate_counts,
          0,
          (static_cast<size_t>(options.hazards) + 1u) *
              sizeof(uint32_t)));
      if (options.selection_policy == "ranked") {
        score_hazard_windows<<<
            (options.hazards + 255u) / 256u, 256u>>>(
                device_bitmaps,
                options.hazards,
                window_size,
                bitmap_words,
                minimum_gap_for_target,
                device_candidate_counts,
                device_hazard_scores,
                device_hazard_ids);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            device_sort_temporary,
            sort_temporary_bytes,
            device_hazard_scores,
            device_sorted_hazard_scores,
            device_hazard_ids,
            device_sorted_hazard_ids,
            options.hazards));
        select_best_hazard_counts<<<
            (selected_hazards + 255u) / 256u, 256u>>>(
                device_sorted_hazard_ids,
                device_candidate_counts,
                selected_hazards,
                device_selected_candidate_counts,
                device_selected_hazard_mask);
      } else {
        select_uniform_hazard_counts<<<
            (selected_hazards + 255u) / 256u, 256u>>>(
                device_candidate_counts,
                options.hazards,
                selected_hazards,
                device_selected_candidate_counts,
                device_selected_hazard_mask);
      }
      CUDA_CHECK(cudaGetLastError());
      counts_for_scan = device_selected_candidate_counts;
    } else {
      CUDA_CHECK(cudaMemset(
          device_selected_hazard_mask,
          1,
          static_cast<size_t>(options.hazards) *
              sizeof(uint8_t)));
    }
    if (!progressive_crt && !options.external_crt_range) {
      accumulate_interval_model<<<
          (options.hazards + 255u) / 256u, 256u>>>(
              device_candidate_counts,
              device_selected_hazard_mask,
              options.hazards,
              model_log_one_minus_q,
              model_missing_merit,
              model_interval_merit,
              device_modeled_hazard_sum,
              device_equivalent_prime_sum);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemset(
        counts_for_scan + options.hazards,
        0,
        sizeof(uint32_t)));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        device_scan_temporary,
        scan_temporary_bytes,
        counts_for_scan,
        device_candidate_offsets,
        options.hazards + 1u));
    trace_execute_stage("dense_sieve_queued");
    const auto input_count_d2h_started =
        std::chrono::steady_clock::now();
#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
    uint32_t harness_upstream_d2h_copy_count = 0u;
#endif
    CUDA_CHECK(cudaMemcpy(&host_candidate_count,
                          device_candidate_offsets +
                              options.hazards,
                          sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
    trace_execute_stage("candidate_count_copied");
#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
    ++harness_upstream_d2h_copy_count;
#endif
    /*
     * Progressive CRT reuses device_candidate_counts for each tail round.
     * Preserve the initial full-window counts before that destructive reuse;
     * verify() must compare the bitmap oracle with the counts produced by the
     * same initial sieve, not with the final (usually zero) tail scratch.
     */
    if (copy_native_outputs) {
      CUDA_CHECK(cudaMemcpy(
          host_row_candidate_counts.data(),
          device_candidate_counts,
          static_cast<size_t>(options.hazards) * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
      ++harness_upstream_d2h_copy_count;
#endif
    }
    const bool bitmap_row_frontier =
        crt_bitmap_row_frontier_enabled && options.external_crt_range &&
        allow_row_wavefront && !progressive_crt && !checked &&
        active_fermat_core == "cgbn-window";
    const bool persistent_edge_frontier =
        crt_persistent_edge_frontier_enabled &&
        external_independent_gap_rows && allow_row_wavefront &&
        !crt_sparse_rank_queue_enabled && !progressive_crt && !checked &&
        active_fermat_core == "cgbn-window";
    const bool row_wavefront =
        !bitmap_row_frontier && !persistent_edge_frontier &&
        crt_row_wavefront_enabled &&
        options.external_crt_range &&
        allow_row_wavefront && !progressive_crt && !checked;
    uint32_t maximum_row_candidates = 0u;
    if ((row_wavefront || bitmap_row_frontier) &&
        host_candidate_count != 0u) {
      CUDA_CHECK(cudaMemcpy(
          host_row_candidate_counts.data(),
          counts_for_scan,
          static_cast<size_t>(options.hazards) * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
      ++harness_upstream_d2h_copy_count;
#endif
      maximum_row_candidates = *std::max_element(
          host_row_candidate_counts.begin(),
          host_row_candidate_counts.begin() + options.hazards);
    }
    last_input_count_d2h_wall_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            input_count_d2h_started).count();
    if (host_candidate_count != 0u && !bitmap_row_frontier &&
        !persistent_edge_frontier) {
      const uint32_t wave_slots = row_wavefront
                                      ? options.hazards * crt_row_wave_width
                                      : 0u;
      ensure_candidate_capacity(
          std::max(host_candidate_count, wave_slots));
      CUDA_CHECK(cudaMemset(
          device_candidate_cursors,
          0,
          static_cast<size_t>(options.hazards) *
              sizeof(uint32_t)));
      compact_candidates_indexed<<<options.hazards, 256u>>>(
          device_bitmaps,
          origin,
          options.hazards,
          device_descriptors,
          device_candidate_offsets,
          counts_for_scan,
          device_candidate_cursors,
          initial_fermat_window,
          bitmap_words);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemset(
        device_prime_bitmaps,
        0,
        static_cast<size_t>(options.hazards) *
            bitmap_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaEventRecord(event_after_sieve));

#if defined(GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS)
    if (harness_capture_sieve_only) {
      capture_harness_sieve_receipt(
          origin, initial_fermat_window, counts_for_scan,
          harness_upstream_d2h_copy_count,
          last_input_count_d2h_wall_seconds);
      harness_capture_sieve_only = false;
      CUDA_CHECK(cudaEventRecord(event_after_fermat));
      CUDA_CHECK(cudaEventSynchronize(event_after_fermat));
      ++harness_sieve_capture.explicit_sync_count;
      const uint32_t expected_capture_d2h_copies =
          host_candidate_count == 0u ? 5u : 6u;
      if (harness_sieve_capture.d2h_copy_count !=
              expected_capture_d2h_copies ||
          harness_sieve_capture.explicit_sync_count != 1u) {
        throw std::runtime_error(
            "offline replay capture copy/sync accounting mismatch");
      }
      float sieve_milliseconds = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(
          &sieve_milliseconds, event_start, event_after_sieve));
      last_sieve_gpu_seconds =
          static_cast<double>(sieve_milliseconds) / 1000.0;
      last_fermat_gpu_seconds = 0.0;
      return host_candidate_count;
    }
#endif

    auto launch_fermat_batch =
        [&](CandidateDescriptor *device_descriptors,
            uint8_t *device_results,
            uint32_t host_candidate_count) {
      const uint32_t instances_per_block =
          kBlockThreads / threads_per_instance;
      const uint32_t blocks =
          (host_candidate_count + instances_per_block - 1u) /
          instances_per_block;
#if GAPMINER_CUDA_WIZZ_S512_ONLY || GAPMINER_CUDA_WIZZ_S1024_ONLY
      if (bigint_bits != kWizzQualifiedBits ||
          threads_per_instance != 8u ||
          active_fermat_window_bits != 5u ||
          !full_width_modulus ||
          options.force_generic_base_two ||
          active_fermat_core != "cgbn-window" ||
          bitmap_row_frontier) {
        throw std::logic_error(
            "WIZZ single-shift Fermat launch requires qualified bits/TPI8/W5 fast cgbn-window");
      }
      auto *typed_base =
          reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_batch_base);
      auto *typed_step =
          reinterpret_cast<cgbn_mem_t<kWizzQualifiedBits> *>(device_step);
      if (checked) {
        fermat_candidates_windowed<kWizzQualifiedBits, 8u, 5u, true, true>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      } else {
        fermat_candidates_windowed<kWizzQualifiedBits, 8u, 5u, true, false>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      }
#else
      auto launch = [&](auto bits_tag,
                        auto tpi_tag,
                        auto window_tag,
                        auto fast_base_two_tag) {
      constexpr uint32_t bits = decltype(bits_tag)::value;
      constexpr uint32_t tpi = decltype(tpi_tag)::value;
      constexpr uint32_t window_bits =
          decltype(window_tag)::value;
      constexpr bool fast_base_two =
          decltype(fast_base_two_tag)::value;
      auto *typed_base =
          reinterpret_cast<cgbn_mem_t<bits> *>(device_batch_base);
      auto *typed_step =
          reinterpret_cast<cgbn_mem_t<bits> *>(device_step);
      if (persistent_edge_frontier) {
        if constexpr (bits == 768u && (tpi == 4u || tpi == 8u) &&
                      window_bits == 5u && fast_base_two) {
          fermat_crt_rows_persistent_edge_windowed<
              bits, tpi, window_bits, fast_base_two, false>
              <<<options.hazards, kBlockThreads>>>(
                  report,
                  typed_base,
                  typed_step,
                  device_bitmaps,
                  device_selected_hazard_mask,
                  origin,
                  options.hazards,
                  initial_fermat_window,
                  bitmap_words,
                  compaction_minimum_gap,
                  device_persistent_edge_tested_bitmaps,
                  device_prime_bitmaps,
                  device_persistent_edge_left_anchors,
                  device_persistent_edge_right_anchors,
                  device_persistent_edge_row_dispositions,
                  device_wave_actual_test_count,
                  device_positive_count);
        } else {
          throw std::runtime_error(
              "persistent edge frontier is not qualified for this arithmetic lowering");
        }
      } else if (bitmap_row_frontier) {
        /*
         * The first falsifiable gate is the measured shift-512 lowering:
         * 768-bit, fixed window 5, full-width base two.  Both TPI4 and TPI8
         * are valid for this exact-width bucket: D15 selects TPI4 for the
         * authenticated full-width domain, while the earlier frontier corpus
         * used TPI8.  Keep other widths on the legacy path until each has its
         * own differential corpus.
         */
        if constexpr (bits == 768u && (tpi == 4u || tpi == 8u) &&
                      window_bits == 5u && fast_base_two) {
          fermat_crt_rows_bitmap_frontier_epoch_windowed<
              bits, tpi, window_bits, fast_base_two, false>
              <<<options.hazards, kBlockThreads>>>(
                  report,
                  typed_base,
                  typed_step,
                  device_bitmaps,
                  device_selected_hazard_mask,
                  origin,
                  options.hazards,
                  initial_fermat_window,
                  bitmap_words,
                  crt_bitmap_frontier_epoch_waves,
                  device_candidate_cursors,
                  device_candidate_offsets,
                  device_wave_active_rows,
                  device_prime_bitmaps,
                  device_wave_actual_test_count,
                  device_positive_count);
        } else {
          throw std::runtime_error(
              "bitmap row frontier is not qualified for this arithmetic lowering");
        }
      } else if (active_fermat_core == "cgbn-sliding" && checked) {
        fermat_candidates_sliding_window<
            bits, tpi, window_bits, fast_base_two, true>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      } else if (active_fermat_core == "cgbn-sliding") {
        fermat_candidates_sliding_window<
            bits, tpi, window_bits, fast_base_two, false>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      } else if (active_fermat_core == "cgbn-window" && checked) {
        fermat_candidates_windowed<
            bits, tpi, window_bits, fast_base_two, true>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      } else if (active_fermat_core == "cgbn-window") {
        fermat_candidates_windowed<
            bits, tpi, window_bits, fast_base_two, false>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      } else if (active_fermat_core == "cgbn-sos" && checked) {
        if constexpr (bits == 768u && tpi == 8u) {
          fermat_candidates<
              bits, tpi, fast_base_two, true, true>
              <<<blocks, kBlockThreads>>>(
                  report,
                  typed_base,
                  typed_step,
                  device_descriptors,
                  device_results,
                  host_candidate_count,
                  device_positive_count);
        } else {
          throw std::logic_error(
              "cgbn-sos requires 768-bit TPI=8");
        }
      } else if (active_fermat_core == "cgbn-sos") {
        if constexpr (bits == 768u && tpi == 8u) {
          fermat_candidates<
              bits, tpi, fast_base_two, true, false>
              <<<blocks, kBlockThreads>>>(
                  report,
                  typed_base,
                  typed_step,
                  device_descriptors,
                  device_results,
                  host_candidate_count,
                  device_positive_count);
        } else {
          throw std::logic_error(
              "cgbn-sos requires 768-bit TPI=8");
        }
      } else if (checked) {
        fermat_candidates<
            bits, tpi, fast_base_two, false, true>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      } else {
        fermat_candidates<
            bits, tpi, fast_base_two, false, false>
            <<<blocks, kBlockThreads>>>(
                report,
                typed_base,
                typed_step,
                device_descriptors,
                device_results,
                host_candidate_count,
                device_positive_count);
      }
      };
      auto launch_selected_window =
          [&](auto bits_tag,
              auto tpi_tag,
              auto fast_base_two_tag) {
        if (active_fermat_window_bits == 4u) {
          launch(
              bits_tag,
              tpi_tag,
              std::integral_constant<uint32_t, 4u>{},
              fast_base_two_tag);
        } else if (active_fermat_window_bits == 5u) {
          launch(
              bits_tag,
              tpi_tag,
              std::integral_constant<uint32_t, 5u>{},
              fast_base_two_tag);
        } else {
          launch(
              bits_tag,
              tpi_tag,
              std::integral_constant<uint32_t, 6u>{},
              fast_base_two_tag);
        }
      };
      auto launch_width =
          [&](auto bits_tag, auto tpi_tag) {
        constexpr uint32_t bits = decltype(bits_tag)::value;
        constexpr uint32_t tpi = decltype(tpi_tag)::value;
        /*
         * CGBN's general bn2mont path requires LIMBS <= TPI.  A TPI=4
         * instance above 512 bits deliberately uses the full-width
         * fixed-base-two conversion instead, so do not instantiate the
         * impossible partial-width bn2mont kernel for that combination.
         * Pipeline initialization already rejects TPI=4 when the modulus
         * is not exactly full width.
         */
        if constexpr (tpi == 4u && bits > 512u) {
          launch_selected_window(
              bits_tag, tpi_tag, std::true_type{});
        } else {
          const bool supports_fast_base_two =
              !options.force_generic_base_two &&
              full_width_modulus &&
              bits > 512u &&
              (bits % (tpi * 32u)) == 0u;
          if (supports_fast_base_two) {
            launch_selected_window(
                bits_tag, tpi_tag, std::true_type{});
          } else {
            launch_selected_window(
                bits_tag, tpi_tag, std::false_type{});
          }
        }
      };
      if (bigint_bits == 288u) {
        if (threads_per_instance == 4u) {
          launch_width(
              std::integral_constant<uint32_t, 288u>{},
              std::integral_constant<uint32_t, 4u>{});
        } else {
          launch_width(
              std::integral_constant<uint32_t, 288u>{},
              std::integral_constant<uint32_t, 8u>{});
        }
      } else if (bigint_bits == 320u) {
        if (threads_per_instance == 4u) {
          launch_width(
              std::integral_constant<uint32_t, 320u>{},
              std::integral_constant<uint32_t, 4u>{});
        } else {
          launch_width(
              std::integral_constant<uint32_t, 320u>{},
              std::integral_constant<uint32_t, 8u>{});
        }
      } else if (bigint_bits == 384u) {
        if (threads_per_instance == 4u) {
          launch_width(
              std::integral_constant<uint32_t, 384u>{},
              std::integral_constant<uint32_t, 4u>{});
        } else {
          launch_width(
              std::integral_constant<uint32_t, 384u>{},
              std::integral_constant<uint32_t, 8u>{});
        }
      } else if (bigint_bits == 512u) {
        if (threads_per_instance == 4u) {
          launch_width(
              std::integral_constant<uint32_t, 512u>{},
              std::integral_constant<uint32_t, 4u>{});
        } else {
          launch_width(
              std::integral_constant<uint32_t, 512u>{},
              std::integral_constant<uint32_t, 8u>{});
        }
      } else if (bigint_bits == 768u) {
        if (threads_per_instance == 4u) {
          launch_width(
              std::integral_constant<uint32_t, 768u>{},
              std::integral_constant<uint32_t, 4u>{});
        } else {
          launch_width(
              std::integral_constant<uint32_t, 768u>{},
              std::integral_constant<uint32_t, 8u>{});
        }
      } else if (bigint_bits == 1024u) {
        if (threads_per_instance == 4u) {
          launch_width(
              std::integral_constant<uint32_t, 1024u>{},
              std::integral_constant<uint32_t, 4u>{});
        } else {
          launch_width(
              std::integral_constant<uint32_t, 1024u>{},
              std::integral_constant<uint32_t, 8u>{});
        }
      } else {
        if (threads_per_instance == 4u) {
          launch_width(
              std::integral_constant<uint32_t, 1280u>{},
              std::integral_constant<uint32_t, 4u>{});
        } else {
          launch_width(
              std::integral_constant<uint32_t, 1280u>{},
              std::integral_constant<uint32_t, 8u>{});
        }
      }
#endif
    };
    const uint32_t exhaustive_candidate_count = host_candidate_count;
    if (host_candidate_count != 0u) {
      if (persistent_edge_frontier) {
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_tested_bitmaps,
            0,
            static_cast<size_t>(options.hazards) * bitmap_words *
                sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_left_anchors,
            0xff,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_right_anchors,
            0xff,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_persistent_edge_row_dispositions,
            0,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_wave_actual_test_count, 0, sizeof(uint32_t)));
        launch_fermat_batch(nullptr, nullptr, host_candidate_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(
            &host_candidate_count,
            device_wave_actual_test_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        host_persistent_edge_actual_tests = host_candidate_count;
        host_persistent_edge_row_dispositions.resize(options.hazards);
        host_persistent_edge_left_anchors.resize(options.hazards);
        host_persistent_edge_right_anchors.resize(options.hazards);
        CUDA_CHECK(cudaMemcpy(
            host_persistent_edge_row_dispositions.data(),
            device_persistent_edge_row_dispositions,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            host_persistent_edge_left_anchors.data(),
            device_persistent_edge_left_anchors,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            host_persistent_edge_right_anchors.data(),
            device_persistent_edge_right_anchors,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        for (const uint32_t disposition :
             host_persistent_edge_row_dispositions) {
          host_persistent_edge_covered_rows += disposition == 1u ? 1u : 0u;
          host_persistent_edge_fallback_rows += disposition == 2u ? 1u : 0u;
        }
        if (host_candidate_count >
            std::accumulate(
                host_row_candidate_counts.begin(),
                host_row_candidate_counts.begin() + options.hazards,
                uint64_t{0u})) {
          throw std::runtime_error(
              "persistent edge frontier tested more candidates than sieve produced");
        }
        host_persistent_edge_certified_candidates =
            static_cast<uint32_t>(
                std::accumulate(
                    host_row_candidate_counts.begin(),
                    host_row_candidate_counts.begin() + options.hazards,
                    uint64_t{0u}) - host_candidate_count);
        persistent_edge_frontier_ready = true;
      } else if (bitmap_row_frontier) {
        const uint32_t instances_per_block =
            kBlockThreads / threads_per_instance;
        const uint32_t tests_per_epoch =
            instances_per_block * crt_bitmap_frontier_epoch_waves;
        const uint32_t epoch_rounds =
            (maximum_row_candidates + tests_per_epoch - 1u) /
            tests_per_epoch;
        last_bitmap_frontier_planned_epochs = epoch_rounds;
        CUDA_CHECK(cudaMemset(
            device_candidate_cursors,
            0,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_candidate_offsets,
            0,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_wave_active_rows,
            1,
            static_cast<size_t>(options.hazards) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(
            device_wave_actual_test_count, 0, sizeof(uint32_t)));
        uint32_t remaining_active_rows = options.hazards;
        for (uint32_t epoch = 0u; epoch < epoch_rounds; ++epoch) {
          launch_fermat_batch(nullptr, nullptr, host_candidate_count);
          CUDA_CHECK(cudaGetLastError());
          ++last_bitmap_frontier_executed_epochs;
          if (crt_bitmap_frontier_active_tail_break_enabled) {
            const auto control_d2h_started =
                std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemset(
                device_bitmap_frontier_active_count,
                0,
                sizeof(uint32_t)));
            gapminer_cuda_detail::count_active_bitmap_frontier_rows<<<
                (options.hazards + 255u) / 256u, 256u>>>(
                    device_wave_active_rows,
                    device_selected_hazard_mask,
                    device_candidate_cursors,
                    device_candidate_offsets,
                    device_bitmaps,
                    options.hazards,
                    initial_fermat_window,
                    bitmap_words,
                    device_bitmap_frontier_active_count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(
                &remaining_active_rows,
                device_bitmap_frontier_active_count,
                sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
            last_bitmap_frontier_control_d2h_wall_seconds +=
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() -
                    control_d2h_started).count();
            ++last_bitmap_frontier_control_copies;
            if (remaining_active_rows > selected_hazards) {
              throw std::runtime_error(
                  "bitmap frontier active-row count exceeds selected rows");
            }
            if (remaining_active_rows == 0u)
              break;
          }
        }
        if (crt_bitmap_frontier_active_tail_break_enabled &&
            (last_bitmap_frontier_control_copies !=
                 last_bitmap_frontier_executed_epochs ||
             remaining_active_rows != 0u)) {
          throw std::runtime_error(
              "bitmap frontier ended with unaccounted active rows");
        }
        CUDA_CHECK(cudaMemcpy(
            &host_candidate_count,
            device_wave_actual_test_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
      } else if (row_wavefront) {
        const uint32_t wave_slots =
            options.hazards * crt_row_wave_width;
        const uint32_t wave_rounds =
            (maximum_row_candidates + crt_row_wave_width - 1u) /
            crt_row_wave_width;
        CUDA_CHECK(cudaMemset(
            device_candidate_cursors,
            0,
            static_cast<size_t>(options.hazards) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(
            device_wave_active_rows,
            1,
            static_cast<size_t>(options.hazards) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(
            device_wave_actual_test_count, 0, sizeof(uint32_t)));
        for (uint32_t wave = 0u; wave < wave_rounds; ++wave) {
          prepare_crt_candidate_wave<<<
              (wave_slots + 255u) / 256u, 256u>>>(
                  device_descriptors,
                  device_candidate_offsets,
                  counts_for_scan,
                  device_candidate_cursors,
                  device_wave_active_rows,
                  options.hazards,
                  crt_row_wave_width,
                  device_wave_descriptors,
                  device_wave_results,
                  device_wave_actual_test_count);
          CUDA_CHECK(cudaGetLastError());
          launch_fermat_batch(
              device_wave_descriptors,
              device_wave_results,
              wave_slots);
          CUDA_CHECK(cudaGetLastError());
          scatter_probable_primes<<<
              (wave_slots + 255u) / 256u, 256u>>>(
                  device_wave_descriptors,
                  device_wave_results,
                  wave_slots,
                  bitmap_words,
                  device_prime_bitmaps);
          CUDA_CHECK(cudaGetLastError());
          finalize_crt_candidate_wave<<<
              (options.hazards + 127u) / 128u, 128u>>>(
                  device_wave_results,
                  counts_for_scan,
                  options.hazards,
                  crt_row_wave_width,
                  device_candidate_cursors,
                  device_wave_active_rows);
          CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaMemcpy(
            &host_candidate_count,
            device_wave_actual_test_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        std::vector<uint8_t> replay_rows;
        const uint32_t replay_row_count =
            classify_row_wavefront_replay_rows(origin, replay_rows);
        if (replay_row_count != 0u) {
          ++last_row_wavefront_exact_fallbacks;
          uint64_t replay_candidate_count = 0u;
          for (uint32_t row = 0u; row < options.hazards; ++row) {
            if (replay_rows[row] != 0u)
              replay_candidate_count += host_row_candidate_counts[row];
          }
          if (replay_candidate_count >
                  std::numeric_limits<uint32_t>::max() ||
              replay_candidate_count + host_candidate_count >
                  std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error(
                "row-wavefront exact replay count exceeds uint32");
          }
          CUDA_CHECK(cudaMemcpy(
              device_wave_active_rows,
              replay_rows.data(),
              replay_rows.size() * sizeof(uint8_t),
              cudaMemcpyHostToDevice));
          clear_selected_prime_rows<<<options.hazards, 128u>>>(
              device_wave_active_rows,
              options.hazards,
              bitmap_words,
              device_prime_bitmaps);
          CUDA_CHECK(cudaGetLastError());
          mask_candidates_for_selected_rows<<<
              (exhaustive_candidate_count + 255u) / 256u, 256u>>>(
                  device_descriptors,
                  exhaustive_candidate_count,
                  device_wave_active_rows,
                  options.hazards,
                  device_wave_descriptors,
                  device_wave_results);
          CUDA_CHECK(cudaGetLastError());
          launch_fermat_batch(
              device_wave_descriptors,
              device_wave_results,
              exhaustive_candidate_count);
          CUDA_CHECK(cudaGetLastError());
          scatter_probable_primes<<<
              (exhaustive_candidate_count + 255u) / 256u, 256u>>>(
                  device_wave_descriptors,
                  device_wave_results,
                  exhaustive_candidate_count,
                  bitmap_words,
                  device_prime_bitmaps);
          CUDA_CHECK(cudaGetLastError());
          CUDA_CHECK(cudaMemset(
              device_positive_count, 0, sizeof(uint32_t)));
          count_prime_bitmap_bits<<<options.hazards, 128u>>>(
              device_prime_bitmaps,
              options.hazards,
              window_size,
              bitmap_words,
              device_positive_count);
          CUDA_CHECK(cudaGetLastError());
          host_candidate_count +=
              static_cast<uint32_t>(replay_candidate_count);
        }
      } else {
        launch_fermat_batch(
            device_descriptors,
            device_results,
            host_candidate_count);
        CUDA_CHECK(cudaGetLastError());
        scatter_probable_primes<<<
            (host_candidate_count + 255u) / 256u, 256u>>>(
                device_descriptors,
                device_results,
                host_candidate_count,
                bitmap_words,
                device_prime_bitmaps);
        CUDA_CHECK(cudaGetLastError());
      }
    }
    if (progressive_crt) {
      uint64_t progressive_test_count = host_candidate_count;
      CUDA_CHECK(cudaMemset(
          device_progressive_active_count,
          0,
          sizeof(uint32_t)));
      initialize_progressive_tail<<<
          (options.hazards + 255u) / 256u, 256u>>>(
              device_prime_bitmaps,
              options.hazards,
              bitmap_words,
              crt_file_interval_size,
              window_size,
              minimum_gap_for_target,
              device_candidate_cursors,
              device_first_prime_offsets,
              device_selected_hazard_mask,
              device_progressive_active_count);
      CUDA_CHECK(cudaGetLastError());
      uint32_t active_tail_hazards = 0u;
      CUDA_CHECK(cudaMemcpy(
          &active_tail_hazards,
          device_progressive_active_count,
          sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      while (active_tail_hazards != 0u) {
        count_progressive_tail_round<<<
            (options.hazards + 255u) / 256u, 256u>>>(
                device_bitmaps,
                options.hazards,
                bitmap_words,
                active_crt_tail_round,
                device_selected_hazard_mask,
                device_candidate_cursors,
                device_first_prime_offsets,
                device_hazard_scores,
                device_candidate_counts);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(
            device_candidate_counts + options.hazards,
            0,
            sizeof(uint32_t)));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            device_scan_temporary,
            scan_temporary_bytes,
            device_candidate_counts,
            device_candidate_offsets,
            options.hazards + 1u));
        uint32_t tail_candidate_count = 0u;
        CUDA_CHECK(cudaMemcpy(
            &tail_candidate_count,
            device_candidate_offsets + options.hazards,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        if (tail_candidate_count != 0u) {
          ensure_candidate_capacity(tail_candidate_count);
          compact_progressive_tail_round<<<
              (options.hazards + 255u) / 256u, 256u>>>(
                  device_bitmaps,
                  origin,
                  options.hazards,
                  bitmap_words,
                  device_hazard_scores,
                  device_candidate_cursors,
                  device_candidate_offsets,
                  device_descriptors);
          CUDA_CHECK(cudaGetLastError());
          launch_fermat_batch(
              device_descriptors,
              device_results,
              tail_candidate_count);
          CUDA_CHECK(cudaGetLastError());
          scatter_probable_primes<<<
              (tail_candidate_count + 255u) / 256u, 256u>>>(
                  device_descriptors,
                  device_results,
                  tail_candidate_count,
                  bitmap_words,
                  device_prime_bitmaps);
          CUDA_CHECK(cudaGetLastError());
          mark_progressive_tail_hits<<<
              (tail_candidate_count + 255u) / 256u, 256u>>>(
                  device_descriptors,
                  device_results,
                  tail_candidate_count,
                  device_selected_hazard_mask);
          CUDA_CHECK(cudaGetLastError());
          progressive_test_count += tail_candidate_count;
        }
        CUDA_CHECK(cudaMemset(
            device_progressive_active_count,
            0,
            sizeof(uint32_t)));
        finalize_progressive_tail_round<<<
            (options.hazards + 255u) / 256u, 256u>>>(
                options.hazards,
                device_candidate_cursors,
                device_first_prime_offsets,
                device_selected_hazard_mask,
                device_progressive_active_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(
            &active_tail_hazards,
            device_progressive_active_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
      }
      if (progressive_test_count >
          std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(
            "progressive CRT Fermat count exceeds uint32");
      }
      host_candidate_count =
          static_cast<uint32_t>(progressive_test_count);
    }
    if (crt_full_exact_bitmap_enabled &&
        options.external_crt_range && !checked &&
        origin != verification_origin) {
      const uint32_t exact_bitmap_inputs =
          classify_full_exact_prime_bitmap(origin);
      if (host_candidate_count >
          UINT32_MAX - exact_bitmap_inputs) {
        throw std::overflow_error(
            "full exact bitmap physical test count overflow");
      }
      host_candidate_count += exact_bitmap_inputs;
    }
    CUDA_CHECK(cudaEventRecord(event_after_fermat));
    trace_execute_stage("fermat_queued");
    if (!options.external_crt_range) {
      analyze_internal_gaps<<<
          (options.hazards + 255u) / 256u, 256u>>>(
              device_prime_bitmaps,
              options.hazards,
              window_size,
              bitmap_words,
              minimum_gap_for_target,
              options.mode == "gpu-crt" &&
                      !options.crt_file.empty()
                  ? crt_file_interval_size
                  : window_size,
              options.mode == "gpu-crt" &&
                  !options.crt_file.empty(),
              device_first_prime_offsets,
              device_last_prime_offsets,
              device_qualified_gap_count,
              device_maximum_gap);
      CUDA_CHECK(cudaGetLastError());
    }
    if (options.mode == "gpu-crt" &&
        !options.crt_file.empty()) {
      count_progressive_crt_tests<<<
          (options.hazards + 255u) / 256u, 256u>>>(
              device_bitmaps,
              device_prime_bitmaps,
              options.hazards,
              window_size,
              bitmap_words,
              crt_file_interval_size,
              minimum_gap_for_target,
              device_progressive_crt_required_tests);
      CUDA_CHECK(cudaGetLastError());
    }
    if (produce_gap_candidates) {
      if (!external_independent_gap_rows) {
        analyze_contiguous_window_boundaries<<<1u, 1u>>>(
            device_first_prime_offsets,
            device_last_prime_offsets,
                options.hazards,
                window_size,
                minimum_gap_for_target,
                device_selected_hazard_mask,
                device_qualified_gap_count,
            device_maximum_gap);
        CUDA_CHECK(cudaGetLastError());
      }

      CUDA_CHECK(cudaMemset(
          device_gap_start_bitmaps,
          0,
          static_cast<size_t>(options.hazards) *
              bitmap_words * sizeof(uint32_t)));
      mark_internal_gap_starts<<<
          (options.hazards + 255u) / 256u, 256u>>>(
              device_prime_bitmaps,
              device_selected_hazard_mask,
              options.hazards,
              window_size,
              bitmap_words,
              compaction_minimum_gap,
              external_independent_gap_rows,
              device_gap_start_bitmaps,
              device_gap_open_tail_count);
      CUDA_CHECK(cudaGetLastError());
      if (!external_independent_gap_rows) {
        mark_contiguous_gap_boundaries<<<1u, 1u>>>(
            device_first_prime_offsets,
            device_last_prime_offsets,
            device_selected_hazard_mask,
            options.hazards,
            window_size,
            compaction_minimum_gap,
            bitmap_words,
            device_gap_start_bitmaps,
            device_gap_open_tail_count,
            device_gap_selection_discontinuity_count);
      }
      CUDA_CHECK(cudaGetLastError());
      count_marked_gap_starts<<<options.hazards, 256u>>>(
          device_gap_start_bitmaps,
          options.hazards,
          window_size,
          bitmap_words,
          device_gap_start_counts);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemset(
          device_gap_start_counts + options.hazards,
          0,
          sizeof(uint32_t)));
      CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
          device_scan_temporary,
          scan_temporary_bytes,
          device_gap_start_counts,
          device_gap_start_offsets,
          options.hazards + 1u));
      compact_marked_gap_starts<<<
          (options.hazards + 255u) / 256u, 256u>>>(
              device_gap_start_bitmaps,
              origin,
              options.hazards,
              window_size,
              bitmap_words,
              device_gap_start_offsets,
              device_gap_start_descriptors);
      CUDA_CHECK(cudaGetLastError());

      /*
       * Stage-1 sparse path.  The legacy marked-start stream above remains
       * resident for a per-round set-equality shadow check in the executor;
       * it is not copied as a full bitmap on the normal sparse path.
       */
      if (capacity != 0u) {
        if (external_independent_gap_rows) {
          build_independent_gap_row_runs<<<1u, 1u>>>(
              device_selected_hazard_mask,
              options.hazards,
              device_gap_selected_runs,
              device_gap_selected_run_count);
        } else {
          build_selected_gap_runs<<<1u, 1u>>>(
              device_selected_hazard_mask,
              options.hazards,
              device_gap_selected_runs,
              device_gap_selected_run_count);
        }
        CUDA_CHECK(cudaGetLastError());
        select_greedy_gap_anchors<<<
            (options.hazards + 127u) / 128u, 128u>>>(
                device_prime_bitmaps,
                bitmap_words,
                window_size,
                compaction_minimum_gap,
                origin,
                device_gap_selected_runs,
                device_gap_selected_run_count,
                device_gap_anchor_descriptors,
                device_gap_provisional_descriptors,
                capacity,
                device_gap_anchor_count,
                device_gap_provisional_count,
                device_gap_sparse_overflow);
        CUDA_CHECK(cudaGetLastError());
      }
    }
    if (copy_native_outputs) {
      const auto native_output_d2h_started =
          std::chrono::steady_clock::now();
      CUDA_CHECK(cudaMemcpy(&host_positive_count,
                            device_positive_count,
                            sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &host_modeled_hazard_sum,
          device_modeled_hazard_sum,
          sizeof(double),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &host_equivalent_prime_sum,
          device_equivalent_prime_sum,
          sizeof(double),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &host_qualified_gap_count,
          device_qualified_gap_count,
          sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          &host_maximum_gap,
          device_maximum_gap,
          sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      if (produce_gap_candidates) {
        CUDA_CHECK(cudaMemcpy(
            &host_gap_start_count,
            device_gap_start_offsets + options.hazards,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            &host_gap_open_tail_count,
            device_gap_open_tail_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            &host_gap_selection_discontinuity_count,
            device_gap_selection_discontinuity_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            &host_gap_selected_run_count,
            device_gap_selected_run_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            &host_gap_anchor_count,
            device_gap_anchor_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            &host_gap_provisional_count,
            device_gap_provisional_count,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            &host_gap_sparse_overflow,
            device_gap_sparse_overflow,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
      } else {
        host_gap_start_count = 0u;
        host_gap_open_tail_count = 0u;
        host_gap_selection_discontinuity_count = 0u;
        host_gap_selected_run_count = 0u;
        host_gap_anchor_count = 0u;
        host_gap_provisional_count = 0u;
        host_gap_sparse_overflow = 0u;
      }
      CUDA_CHECK(cudaMemcpy(
          &host_progressive_crt_required_tests,
          device_progressive_crt_required_tests,
          sizeof(unsigned long long),
          cudaMemcpyDeviceToHost));
      last_native_output_d2h_wall_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() -
              native_output_d2h_started).count();
    } else {
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    float sieve_milliseconds = 0.0f;
    float fermat_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &sieve_milliseconds, event_start, event_after_sieve));
    CUDA_CHECK(cudaEventElapsedTime(
        &fermat_milliseconds,
        event_after_sieve,
        event_after_fermat));
    last_sieve_gpu_seconds =
        static_cast<double>(sieve_milliseconds) / 1000.0;
    last_fermat_gpu_seconds =
        static_cast<double>(fermat_milliseconds) / 1000.0;
    return host_candidate_count;
  }

  uint32_t verify() {
    AstraStartupTrace startup("verify", options.device);
    const char* fast_env = std::getenv("GAPMINER_ASTRA_STARTUP_FAST");
    const bool fast_reference = options.external_crt_range &&
        active_sieve_primes == primes.size() && fast_env &&
        (std::strcmp(fast_env, "1") == 0 || std::strcmp(fast_env, "2") == 0);
    const bool audit_reference = fast_reference && std::strcmp(fast_env, "2") == 0;
    struct RestoreHazards {
      Pipeline* pipeline;
      uint32_t rows;
      ~RestoreHazards() { pipeline->set_active_hazards(rows); }
    } restore_hazards{this, options.hazards};
    // Production-size sparse bitmap/prefix QA remains in the Golden guard.
    // The separate dense reference self-test retains 8 all-prime bitmap rows
    // and 256 stratified GMP samples, with a bounded 256-row descriptor gate.
    // Audit mode also retains the full original batch for differential QA.
    if (fast_reference && !audit_reference)
      set_active_hazards(std::min<uint32_t>(options.hazards, 256u));
    /*
     * Exercise the reporting specialization first so CGBN can fail closed,
     * then run the exact unchecked specialization used by the mining hot
     * path.  All bitmap and GMP comparisons below intentionally consume the
     * second run; otherwise the oracle would certify a different template
     * instantiation than production.
     */
    execute(verification_origin, true, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    startup.mark("reporting_execute_ready");
    if (report == nullptr)
      throw std::runtime_error(
          "CGBN error report became null during verification");
    const cgbn_error_report_t report_snapshot =
        read_cgbn_report_checked(report);
    if (report_snapshot._error != cgbn_no_error) {
      throw std::runtime_error(
          std::string("CGBN error: ") +
          cgbn_error_string(
              const_cast<cgbn_error_report_t *>(&report_snapshot)));
    }
    const uint32_t count =
        execute(verification_origin, false, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    startup.mark("production_execute_ready");
    /*
     * Certify the custom 64-bit-origin multi-limb reconstruction used as the
     * Fermat batch base.  Sampling Fermat outputs alone cannot prove this
     * stage because the same wrong base could consistently feed every later
     * kernel.
     */
    batch_base_verification_mismatches = 0u;
    {
      std::vector<uint32_t> batch_base_words(
          bigint_bits / 32u);
      CUDA_CHECK(cudaMemcpy(
          batch_base_words.data(),
          device_batch_base,
          batch_base_words.size() * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      ScopedMpz actual_batch_base;
      ScopedMpz expected_batch_base;
      ScopedMpz origin_value;
      ScopedMpz origin_delta;
      mpz_import(
          actual_batch_base.value,
          batch_base_words.size(),
          -1,
          sizeof(uint32_t),
          0,
          0,
          batch_base_words.data());
      mpz_import(
          origin_value.value,
          1u,
          -1,
          sizeof(verification_origin),
          0,
          0,
          &verification_origin);
      mpz_mul(
          origin_delta.value,
          origin_value.value,
          step_big);
      mpz_add(
          expected_batch_base.value,
          base,
          origin_delta.value);
      if (mpz_cmp(
              actual_batch_base.value,
              expected_batch_base.value) != 0) {
        batch_base_verification_mismatches = 1u;
        std::cerr
            << "batch-base verification mismatch origin="
            << verification_origin << '\n';
      }
    }
    /*
     * Verify the static residue kernel independently.  The bitmap oracle
     * below is seeded from independently computed GMP residues rather than
     * GPU-produced batch residues, so the producer and verifier cannot share
     * the same reciprocal-reduction failure.  This is outside the timed hot
     * path and runs once per constructed work pipeline.
     */
    startup.mark("batch_base_oracle_ready");
    static_residue_verification_mismatches = 0u;
    batch_residue_verification_mismatches = 0u;
    bitmap_verification_mismatches = 0u;
    bitmap_candidate_count_mismatches = 0u;
    descriptor_verification_mismatches = 0u;
    bitmap_verification_rows = std::min<uint32_t>(options.hazards, 8u);
    const uint32_t verification_initial_fermat_window =
        options.mode == "gpu-crt" && !options.crt_file.empty()
            ? crt_file_interval_size : window_size;
    prepare_batch_residues<<<(active_sieve_primes + 255u) / 256u, 256u>>>(
        device_primes, device_base_residues, device_step_residues,
        verification_origin, active_sieve_primes, device_batch_base_residues);
    CUDA_CHECK(cudaGetLastError());
    std::vector<uint32_t> actual_bitmaps(
        static_cast<size_t>(options.hazards) * bitmap_words);
    std::vector<uint32_t> actual_candidate_counts(
        host_row_candidate_counts.begin(), host_row_candidate_counts.end());
    CUDA_CHECK(cudaMemcpy(actual_bitmaps.data(), device_bitmaps,
        actual_bitmaps.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::vector<uint32_t> expected_bitmaps(
        static_cast<size_t>(bitmap_verification_rows) * bitmap_words, 0u);
    astra_startup_reference::Result gpu_reference;
    if (fast_reference) {
      std::vector<uint32_t> reference_base(bigint_bits/32u, 0u);
      std::vector<uint32_t> reference_step(bigint_bits/32u, 0u);
      if (mpz_sizeinbase(base,2)>bigint_bits || mpz_sizeinbase(step_big,2)>bigint_bits)
        throw std::runtime_error("startup oracle integer exceeds authenticated width");
      size_t exported=0u;
      mpz_export(reference_base.data(), &exported, -1, sizeof(uint32_t), 0, 0, base);
      mpz_export(reference_step.data(), &exported, -1, sizeof(uint32_t), 0, 0, step_big);
      gpu_reference = astra_startup_reference::run(primes,reference_base,reference_step,
          verification_origin,device_base_residues,device_step_residues,
          device_batch_base_residues,bitmap_verification_rows,window_size,
          bitmap_words,audit_reference);
      expected_bitmaps = gpu_reference.bitmap;
      startup.mark("independent_device_reference_ready");
      if (audit_reference) {
        if (gpu_reference.base.size()!=active_sieve_primes ||
            gpu_reference.step.size()!=active_sieve_primes ||
            gpu_reference.batch.size()!=active_sieve_primes)
          throw std::runtime_error("incomplete startup audit residue arrays");
        if (active_sieve_primes>=3u) {
          // Scratch copies only: never corrupt the producer's actual buffers.
          std::vector<uint32_t> p(3u),b(3u),s(3u),q(3u);
          const uint32_t indices[3]={0u,active_sieve_primes/2u,active_sieve_primes-1u};
          for(uint32_t i=0u;i<3u;++i) {
            p[i]=primes[indices[i]];b[i]=gpu_reference.base[indices[i]];
            s[i]=gpu_reference.step[indices[i]];q[i]=gpu_reference.batch[indices[i]];
          }
          b[0]^=1u;s[2]^=1u;q[1]^=1u;
          astra_startup_reference::Buffer<uint32_t> db(3u),ds(3u),dq(3u);
          CUDA_CHECK(cudaMemcpy(db.data,b.data(),3u*sizeof(uint32_t),cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(ds.data,s.data(),3u*sizeof(uint32_t),cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(dq.data,q.data(),3u*sizeof(uint32_t),cudaMemcpyHostToDevice));
          const auto injected=astra_startup_reference::run(p,reference_base,reference_step,
              verification_origin,db.data,ds.data,dq.data,bitmap_verification_rows,
              window_size,bitmap_words,false);
          if(injected.static_faults!=2u || injected.batch_faults!=1u)
            throw std::runtime_error("startup oracle failed injected-fault rejection");
          startup.mark("injected_faults_rejected");
        }
      }
    }
    if (!fast_reference || audit_reference) {
      std::vector<uint32_t> expected_batch_base_residues(active_sieve_primes);
    {
      std::vector<uint32_t> static_base_residues(
          active_sieve_primes);
      std::vector<uint32_t> static_step_residues(
          active_sieve_primes);
      CUDA_CHECK(cudaMemcpy(
          static_base_residues.data(),
          device_base_residues,
          static_base_residues.size() * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          static_step_residues.data(),
          device_step_residues,
          static_step_residues.size() * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      for (uint32_t index = 0u;
           index < active_sieve_primes;
           ++index) {
        const uint32_t prime = primes[index];
        const uint32_t expected_base =
            static_cast<uint32_t>(mpz_fdiv_ui(base, prime));
        const uint32_t expected_step =
            static_cast<uint32_t>(mpz_fdiv_ui(step_big, prime));
        const uint64_t origin_mod =
            verification_origin % prime;
        expected_batch_base_residues[index] =
            static_cast<uint32_t>(
                (static_cast<uint64_t>(expected_base) +
                 origin_mod * expected_step) %
                prime);
        if (audit_reference &&
            (gpu_reference.base[index] != expected_base ||
             gpu_reference.step[index] != expected_step ||
             gpu_reference.batch[index] != expected_batch_base_residues[index]))
          ++static_residue_verification_mismatches;
        if (static_base_residues[index] != expected_base ||
            static_step_residues[index] != expected_step) {
          if (static_residue_verification_mismatches < 8u) {
            std::cerr
                << "static-residue verification mismatch prime_index="
                << index
                << " prime=" << prime
                << " expected_base=" << expected_base
                << " actual_base=" << static_base_residues[index]
                << " expected_step=" << expected_step
                << " actual_step=" << static_step_residues[index]
                << '\n';
          }
          ++static_residue_verification_mismatches;
        }
      }
    }

      startup.mark("static_residue_oracle_ready");
      std::vector<uint32_t> batch_base_residues(active_sieve_primes);
      std::vector<uint32_t> step_residues(active_sieve_primes);
      CUDA_CHECK(cudaMemcpy(batch_base_residues.data(),device_batch_base_residues,
          batch_base_residues.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(step_residues.data(),device_step_residues,
          step_residues.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    batch_residue_verification_mismatches = 0u;
    for (uint32_t index = 0u;
         index < active_sieve_primes;
         ++index) {
      if (batch_base_residues[index] !=
          expected_batch_base_residues[index]) {
        if (batch_residue_verification_mismatches < 8u) {
          std::cerr
              << "batch-residue verification mismatch prime_index="
              << index
              << " prime=" << primes[index]
              << " expected="
              << expected_batch_base_residues[index]
              << " actual=" << batch_base_residues[index]
              << '\n';
        }
        ++batch_residue_verification_mismatches;
      }
    }


      std::fill(expected_bitmaps.begin(), expected_bitmaps.end(), 0u);
    // Transpose the verifier: each prime advances through the checked hazards
    // by modular addition.  The old row-major loop performed one variable
    // 64-bit division per prime and row (120M divisions at 15M primes).
    // This is exactly base + row*step (mod prime), but requires no division
    // after the GPU-provided canonical base and step residues.
    for (uint32_t index = 0u;
         index < active_sieve_primes;
         ++index) {
      const uint32_t prime = primes[index];
      const uint32_t step_residue = step_residues[index];
      uint32_t residue =
          expected_batch_base_residues[index];
      for (uint32_t row = 0u;
           row < bitmap_verification_rows;
           ++row) {
        uint32_t offset =
            residue == 0u ? 0u : prime - residue;
        uint32_t *expected =
            expected_bitmaps.data() +
            static_cast<size_t>(row) * bitmap_words;
        for (; offset < window_size; offset += prime)
          expected[offset >> 5u] |=
              1u << (offset & 31u);
        const uint64_t next =
            static_cast<uint64_t>(residue) + step_residue;
        residue = static_cast<uint32_t>(
            next >= prime ? next - prime : next);
      }
    }

      if (audit_reference && expected_bitmaps != gpu_reference.bitmap)
        ++bitmap_verification_mismatches;
    }
    if (fast_reference) {
      static_residue_verification_mismatches += gpu_reference.static_faults;
      batch_residue_verification_mismatches += gpu_reference.batch_faults;
    }
    startup.mark("all_prime_residue_bitmap_reference_ready");

    for (uint32_t row = 0u;
         row < bitmap_verification_rows;
         ++row) {
      uint32_t expected_candidates = 0u;
      const uint32_t *actual =
          actual_bitmaps.data() +
          static_cast<size_t>(row) * bitmap_words;
      const uint32_t *expected =
          expected_bitmaps.data() +
          static_cast<size_t>(row) * bitmap_words;
      for (uint32_t offset = 0u;
           offset < window_size;
           ++offset) {
        const bool expected_composite =
            (expected[offset >> 5u] &
             (1u << (offset & 31u))) != 0u;
        const bool actual_composite =
            (actual[offset >> 5u] &
             (1u << (offset & 31u))) != 0u;
        if (offset < verification_initial_fermat_window) {
          expected_candidates +=
              expected_composite ? 0u : 1u;
        }
        if (expected_composite != actual_composite) {
          if (bitmap_verification_mismatches < 8u) {
            std::cerr
                << "bitmap verification mismatch row=" << row
                << " hazard="
                << verification_origin + row
                << " offset=" << offset
                << " expected_composite="
                << expected_composite
                << " actual_composite="
                << actual_composite << '\n';
          }
          ++bitmap_verification_mismatches;
        }
      }
      if (actual_candidate_counts[row] !=
          expected_candidates) {
        if (bitmap_candidate_count_mismatches < 8u) {
          std::cerr
              << "candidate-count verification mismatch row="
              << row
              << " hazard=" << verification_origin + row
              << " expected=" << expected_candidates
              << " actual=" << actual_candidate_counts[row]
              << '\n';
        }
        ++bitmap_candidate_count_mismatches;
      }
    }

    /*
     * Certify compaction over the complete independent batch.  The exact
     * arithmetic bitmap oracle above remains stratified, but every emitted
     * descriptor must be a unique survivor of its actual row and the
     * per-row compacted cardinality must equal the sieve count.  This closes
     * silent skip/duplicate/cross-row failure modes in the compactor.
     */
    const bool complete_independent_stream =
        selected_hazards == options.hazards &&
        !(options.mode == "gpu-crt" &&
          !options.crt_file.empty());
    if (complete_independent_stream) {
      std::vector<CandidateDescriptor> all_descriptors(count);
      if (count != 0u) {
        CUDA_CHECK(cudaMemcpy(
            all_descriptors.data(),
            device_descriptors,
            all_descriptors.size() *
                sizeof(CandidateDescriptor),
            cudaMemcpyDeviceToHost));
      }
      std::vector<uint32_t> descriptor_rows(
          options.hazards, 0u);
      std::vector<uint64_t> descriptor_keys;
      descriptor_keys.reserve(all_descriptors.size());
      for (uint32_t index = 0u; index < count; ++index) {
        const CandidateDescriptor descriptor =
            all_descriptors[index];
        bool valid =
            descriptor.reserved < options.hazards &&
            descriptor.hazard ==
                verification_origin + descriptor.reserved &&
            descriptor.offset < window_size;
        if (valid) {
          const uint32_t *actual =
              actual_bitmaps.data() +
              static_cast<size_t>(descriptor.reserved) *
                  bitmap_words;
          valid =
              (actual[descriptor.offset >> 5u] &
               (1u << (descriptor.offset & 31u))) == 0u;
          if (valid &&
              descriptor.reserved <
                  bitmap_verification_rows) {
            const uint32_t *expected =
                expected_bitmaps.data() +
                static_cast<size_t>(descriptor.reserved) *
                    bitmap_words;
            valid =
                (expected[descriptor.offset >> 5u] &
                 (1u << (descriptor.offset & 31u))) == 0u;
          }
        }
        if (!valid) {
          if (descriptor_verification_mismatches < 8u) {
            std::cerr
                << "descriptor verification mismatch index="
                << index
                << " hazard=" << descriptor.hazard
                << " row=" << descriptor.reserved
                << " offset=" << descriptor.offset << '\n';
          }
          ++descriptor_verification_mismatches;
          continue;
        }
        ++descriptor_rows[descriptor.reserved];
        descriptor_keys.push_back(
            (static_cast<uint64_t>(descriptor.reserved) << 32u) |
            descriptor.offset);
      }
      for (uint32_t row = 0u;
           row < options.hazards;
           ++row) {
        if (descriptor_rows[row] !=
            actual_candidate_counts[row]) {
          if (descriptor_verification_mismatches < 8u) {
            std::cerr
                << "descriptor row-count mismatch row=" << row
                << " expected=" << actual_candidate_counts[row]
                << " actual=" << descriptor_rows[row] << '\n';
          }
          ++descriptor_verification_mismatches;
        }
      }
      std::sort(
          descriptor_keys.begin(), descriptor_keys.end());
      for (std::size_t index = 1u;
           index < descriptor_keys.size();
           ++index) {
        if (descriptor_keys[index] ==
            descriptor_keys[index - 1u]) {
          if (descriptor_verification_mismatches < 8u) {
            std::cerr
                << "duplicate compacted descriptor key="
                << descriptor_keys[index] << '\n';
          }
          ++descriptor_verification_mismatches;
        }
      }
      if (descriptor_keys.size() != count) {
        ++descriptor_verification_mismatches;
      }
    }

    /*
     * Deterministic oracle for the real GPU gap-start bitmap and descriptor
     * compactor.  It covers internal gaps, empty selected rows, contiguous
     * row boundaries, selection discontinuities and the final fail-open
     * tail.  This oracle intentionally uses base-2 observations only; the
     * executor's host-side GMP repair is a separate consensus layer.
     */
    startup.mark("bitmap_oracle_ready");
    gap_compaction_verification_mismatches = 0u;
    const bool verify_external_independent_gap_rows =
        options.mode == "gpu" && options.external_crt_range &&
        options.external_crt_independent_gap_rows;
    if (options.mode == "gpu" &&
        (!options.external_crt_range ||
         verify_external_independent_gap_rows)) {
      const size_t bitmap_size =
          static_cast<size_t>(options.hazards) *
          bitmap_words;
      std::vector<uint32_t> prime_bitmaps(bitmap_size);
      std::vector<uint32_t> actual_gap_bitmaps(bitmap_size);
      std::vector<uint8_t> selected_mask(options.hazards);
      CUDA_CHECK(cudaMemcpy(
          prime_bitmaps.data(),
          device_prime_bitmaps,
          bitmap_size * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          actual_gap_bitmaps.data(),
          device_gap_start_bitmaps,
          bitmap_size * sizeof(uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          selected_mask.data(),
          device_selected_hazard_mask,
          selected_mask.size() * sizeof(uint8_t),
          cudaMemcpyDeviceToHost));
      std::vector<uint32_t> expected_gap_bitmaps(
          bitmap_size, 0u);
      auto mark_expected =
          [&](uint32_t hazard, uint32_t offset) {
            expected_gap_bitmaps[
                static_cast<size_t>(hazard) *
                    bitmap_words +
                (offset >> 5u)] |=
                1u << (offset & 31u);
          };

      if (verify_external_independent_gap_rows) {
        for (uint32_t hazard = 0u;
             hazard < options.hazards;
             ++hazard) {
          if (selected_mask[hazard] == 0u)
            continue;
          const uint32_t *row =
              prime_bitmaps.data() +
              static_cast<size_t>(hazard) * bitmap_words;
          uint32_t previous_offset = 0u;
          bool have_previous = false;
          for (uint32_t offset = 0u;
               offset < window_size;
               ++offset) {
            if ((row[offset >> 5u] &
                 (1u << (offset & 31u))) == 0u) {
              continue;
            }
            if (have_previous &&
                offset - previous_offset >=
                    compaction_minimum_gap) {
              mark_expected(hazard, previous_offset);
            }
            previous_offset = offset;
            have_previous = true;
          }
          if (have_previous)
            mark_expected(hazard, previous_offset);
        }
      } else {
        bool run_active = false;
        bool have_previous = false;
        uint32_t previous_hazard = 0u;
        uint32_t previous_offset = 0u;
        uint64_t previous_global = 0u;
        for (uint32_t hazard = 0u;
             hazard < options.hazards;
             ++hazard) {
          if (selected_mask[hazard] == 0u) {
            if (run_active && have_previous)
              mark_expected(previous_hazard, previous_offset);
            run_active = false;
            have_previous = false;
            continue;
          }
          run_active = true;
          const uint32_t *row =
              prime_bitmaps.data() +
              static_cast<size_t>(hazard) * bitmap_words;
          for (uint32_t offset = 0u;
               offset < window_size;
               ++offset) {
            if ((row[offset >> 5u] &
                 (1u << (offset & 31u))) == 0u) {
              continue;
            }
            const uint64_t global =
                static_cast<uint64_t>(hazard) *
                    window_size +
                offset;
            if (have_previous &&
                global - previous_global >=
                    compaction_minimum_gap) {
              mark_expected(
                  previous_hazard, previous_offset);
            }
            previous_hazard = hazard;
            previous_offset = offset;
            previous_global = global;
            have_previous = true;
          }
        }
        if (run_active && have_previous)
          mark_expected(previous_hazard, previous_offset);
      }

      uint32_t expected_count = 0u;
      for (size_t word = 0u;
           word < bitmap_size;
           ++word) {
        if (actual_gap_bitmaps[word] !=
            expected_gap_bitmaps[word]) {
          if (gap_compaction_verification_mismatches < 8u) {
            std::cerr
                << "gap-start bitmap mismatch word=" << word
                << " expected=" << expected_gap_bitmaps[word]
                << " actual=" << actual_gap_bitmaps[word]
                << '\n';
          }
          ++gap_compaction_verification_mismatches;
        }
        uint32_t marked = expected_gap_bitmaps[word];
        while (marked != 0u) {
          ++expected_count;
          marked &= marked - 1u;
        }
      }
      if (host_gap_start_count != expected_count) {
        std::cerr
            << "gap-start count mismatch expected="
            << expected_count
            << " actual=" << host_gap_start_count << '\n';
        ++gap_compaction_verification_mismatches;
      }
      std::vector<CandidateDescriptor> gap_descriptors(
          host_gap_start_count);
      if (host_gap_start_count != 0u) {
        CUDA_CHECK(cudaMemcpy(
            gap_descriptors.data(),
            device_gap_start_descriptors,
            static_cast<size_t>(host_gap_start_count) *
                sizeof(CandidateDescriptor),
            cudaMemcpyDeviceToHost));
      }
      uint32_t descriptor_index = 0u;
      for (uint32_t hazard = 0u;
           hazard < options.hazards;
           ++hazard) {
        const uint32_t *row =
            expected_gap_bitmaps.data() +
            static_cast<size_t>(hazard) * bitmap_words;
        for (uint32_t offset = 0u;
             offset < window_size;
             ++offset) {
          if ((row[offset >> 5u] &
               (1u << (offset & 31u))) == 0u) {
            continue;
          }
          const bool valid =
              descriptor_index < gap_descriptors.size() &&
              gap_descriptors[descriptor_index].hazard ==
                  verification_origin + hazard &&
              gap_descriptors[descriptor_index].reserved ==
                  hazard &&
              gap_descriptors[descriptor_index].offset ==
                  offset;
          if (!valid) {
            if (gap_compaction_verification_mismatches < 8u) {
              std::cerr
                  << "gap-start descriptor mismatch index="
                  << descriptor_index
                  << " expected_hazard="
                  << verification_origin + hazard
                  << " expected_offset=" << offset << '\n';
            }
            ++gap_compaction_verification_mismatches;
          }
          ++descriptor_index;
        }
      }
      if (descriptor_index != gap_descriptors.size())
        ++gap_compaction_verification_mismatches;
    }

    const uint32_t samples = std::min(options.verify, count);
    startup.mark("gap_compaction_oracle_ready");
    std::vector<CandidateDescriptor> descriptors(samples);
    std::vector<uint8_t> results(samples);
    if (samples != 0u) {
      gather_verification_samples<<<
          (samples + 255u) / 256u, 256u>>>(
              device_descriptors,
              device_results,
              count,
              samples,
              device_verification_descriptors,
              device_verification_results);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpy(
          descriptors.data(),
          device_verification_descriptors,
          samples * sizeof(CandidateDescriptor),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          results.data(),
          device_verification_results,
          samples * sizeof(uint8_t),
          cudaMemcpyDeviceToHost));
    }

    uint32_t mismatches = 0u;
    mpz_t candidate;
    mpz_t delta_value;
    mpz_t hazard_value;
    mpz_t exponent;
    mpz_t residue;
    mpz_inits(candidate,
              delta_value,
              hazard_value,
              exponent,
              residue,
              nullptr);
    for (uint32_t sample = 0u; sample < samples; ++sample) {
      const uint32_t index = static_cast<uint32_t>(
          (static_cast<uint64_t>(sample) * count) / samples);
      const CandidateDescriptor descriptor = descriptors[sample];
      mpz_set(candidate, base);
      mpz_import(hazard_value,
                 1u,
                 -1,
                 sizeof(descriptor.hazard),
                 0,
                 0,
                 &descriptor.hazard);
      mpz_mul(delta_value, hazard_value, step_big);
      mpz_add_ui(delta_value, delta_value, descriptor.offset);
      mpz_add(candidate, candidate, delta_value);

      // Full all-prime sieve correctness is already checked independently by
      // the eight exact bitmap rows above.  Repeating all 15M/20M trial
      // divisions for every Fermat sample made a 64-sample gate perform up to
      // 1.28 billion redundant weak-CPU divisions.  Keep a bounded descriptor
      // sanity check here, then compare the complete GPU and GMP Fermat result.
      bool sieve_ok = true;
      const uint32_t trial_prime_count =
          std::min<uint32_t>(
              kVerificationTrialDivisionPrimes,
              static_cast<uint32_t>(primes.size()));
      for (uint32_t prime_index = 0u;
           prime_index < trial_prime_count;
           ++prime_index) {
        if (mpz_fdiv_ui(candidate, primes[prime_index]) == 0u) {
          sieve_ok = false;
          break;
        }
      }
      mpz_sub_ui(exponent, candidate, 1u);
      mpz_fdiv_q_2exp(exponent, exponent, 1u);
      mpz_set_ui(residue, 2u);
      mpz_powm(residue, residue, exponent, candidate);
      const unsigned long modulo_eight =
          mpz_fdiv_ui(candidate, 8u);
      bool expected_probable = false;
      if (modulo_eight == 1u || modulo_eight == 7u) {
        expected_probable =
            mpz_cmp_ui(residue, 1u) == 0;
      } else {
        mpz_sub_ui(delta_value, candidate, 1u);
        expected_probable =
            mpz_cmp(residue, delta_value) == 0;
      }
      const uint8_t expected =
          expected_probable ? 1u : 0u;
      if (!sieve_ok || results[sample] != expected) {
        if (mismatches < 8u) {
          std::cerr << "verification mismatch index=" << index
                    << " hazard=" << descriptor.hazard
                    << " offset=" << descriptor.offset
                    << " sieve_ok=" << sieve_ok
                    << " expected=" << static_cast<unsigned>(expected)
                    << " actual=" << static_cast<unsigned>(results[sample])
                    << '\n';
        }
        ++mismatches;
      }
    }
    mpz_clears(candidate,
               delta_value,
               hazard_value,
               exponent,
               residue,
               nullptr);
    fermat_verification_mismatches = mismatches;
    const uint64_t total_mismatches =
        static_residue_verification_mismatches +
        batch_base_verification_mismatches +
        batch_residue_verification_mismatches +
        bitmap_verification_mismatches +
        bitmap_candidate_count_mismatches +
        descriptor_verification_mismatches +
        gap_compaction_verification_mismatches +
        fermat_verification_mismatches;
    invalidate_sparse_crt_macro_sieve_cache();
    return total_mismatches >
                   std::numeric_limits<uint32_t>::max()
               ? std::numeric_limits<uint32_t>::max()
               : static_cast<uint32_t>(total_mismatches);
  }

  void autotune_cgbn_tpi() {
    if (options.cgbn_tpi != 0u ||
        cgbn_tpi_autotuned ||
        (bigint_bits > 512u && !full_width_modulus)) {
      return;
    }

    // Warm both compatible kernels outside the timing, then alternate
    // A/B/B/A over the exact same deterministic batch.  Correctness is
    // checked once for the selected configuration after all autotuners,
    // avoiding repeated host/GMP verification on weak CPUs.
    threads_per_instance = 8u;
    execute(verification_origin, false, true);
    threads_per_instance = 4u;
    execute(verification_origin, false, true);

    double tpi4_seconds = 0.0;
    double tpi8_seconds = 0.0;
    const uint32_t sequence[4] = {8u, 4u, 4u, 8u};
    for (const uint32_t tpi : sequence) {
      threads_per_instance = tpi;
      execute(verification_origin, false, true);
      if (tpi == 4u)
        tpi4_seconds += last_fermat_gpu_seconds;
      else
        tpi8_seconds += last_fermat_gpu_seconds;
    }
    cgbn_tpi4_mean_fermat_seconds = tpi4_seconds / 2.0;
    cgbn_tpi8_mean_fermat_seconds = tpi8_seconds / 2.0;
    threads_per_instance =
        cgbn_tpi4_mean_fermat_seconds <
                cgbn_tpi8_mean_fermat_seconds
            ? 4u
            : 8u;
    cgbn_tpi_autotuned = true;
  }

  void autotune_fermat_variant() {
    if ((options.fermat_core != "auto" &&
         options.fermat_window_bits != 0u) ||
        options.fermat_core == "cgbn") {
      return;
    }

    struct Trial {
      std::string core;
      uint32_t window_bits;
      uint32_t tpi;
      double total_seconds = 0.0;
      uint32_t samples = 0u;
    };
    std::vector<Trial> trials;
    auto add_trial = [&](const std::string &core,
                         uint32_t window_bits,
                         uint32_t tpi) {
      trials.push_back(
          Trial{core, window_bits, tpi, 0.0, 0u});
    };

    std::vector<uint32_t> compatible_tpis;
    if (options.cgbn_tpi != 0u) {
      compatible_tpis.push_back(options.cgbn_tpi);
    } else if (bigint_bits > 512u && !full_width_modulus) {
      compatible_tpis.push_back(8u);
    } else {
      compatible_tpis.push_back(4u);
      compatible_tpis.push_back(8u);
    }

    if (options.fermat_core == "auto") {
      for (const uint32_t tpi : compatible_tpis)
        add_trial("cgbn", 4u, tpi);
    } else if (options.fermat_core == "cgbn-sos") {
      for (const uint32_t tpi : compatible_tpis)
        add_trial("cgbn-sos", 4u, tpi);
    }

    const uint32_t first_window =
        options.fermat_window_bits != 0u
            ? options.fermat_window_bits
            : 4u;
    const uint32_t last_window =
        options.fermat_window_bits != 0u
            ? options.fermat_window_bits
            : 6u;
    for (uint32_t window_bits = first_window;
         window_bits <= last_window;
         ++window_bits) {
      if (options.fermat_core == "auto" ||
          options.fermat_core == "cgbn-window") {
        for (const uint32_t tpi : compatible_tpis)
          add_trial("cgbn-window", window_bits, tpi);
      }
      if (options.fermat_core == "auto" ||
          options.fermat_core == "cgbn-sliding") {
        for (const uint32_t tpi : compatible_tpis)
          add_trial("cgbn-sliding", window_bits, tpi);
      }
    }
    if (trials.size() <= 1u)
      return;

    // Warm every compatible kernel outside the measurements.
    for (const Trial &trial : trials) {
      active_fermat_core = trial.core;
      active_fermat_window_bits = trial.window_bits;
      threads_per_instance = trial.tpi;
      execute(verification_origin, false, true);
    }

    // Forward/reverse order gives each variant two samples while balancing
    // boost-clock and thermal drift without involving the host CPU.
    for (size_t index = 0u; index < trials.size(); ++index) {
      Trial &trial = trials[index];
      active_fermat_core = trial.core;
      active_fermat_window_bits = trial.window_bits;
      threads_per_instance = trial.tpi;
      execute(verification_origin, false, true);
      trial.total_seconds += last_fermat_gpu_seconds;
      ++trial.samples;
    }
    for (size_t index = trials.size(); index-- > 0u;) {
      Trial &trial = trials[index];
      active_fermat_core = trial.core;
      active_fermat_window_bits = trial.window_bits;
      threads_per_instance = trial.tpi;
      execute(verification_origin, false, true);
      trial.total_seconds += last_fermat_gpu_seconds;
      ++trial.samples;
    }

    size_t best = 0u;
    double best_mean = std::numeric_limits<double>::infinity();
    fermat_variant_names.clear();
    fermat_variant_mean_seconds.clear();
    for (size_t index = 0u; index < trials.size(); ++index) {
      const Trial &trial = trials[index];
      const double mean =
          trial.total_seconds / static_cast<double>(trial.samples);
      const std::string name =
          trial.core == "cgbn" || trial.core == "cgbn-sos"
              ? trial.core + "-tpi" +
                    std::to_string(trial.tpi)
              : trial.core + "-w" +
                    std::to_string(trial.window_bits) +
                    "-tpi" + std::to_string(trial.tpi);
      fermat_variant_names.push_back(name);
      fermat_variant_mean_seconds.push_back(mean);
      if (mean < best_mean) {
        best = index;
        best_mean = mean;
      }
    }
    active_fermat_core = trials[best].core;
    active_fermat_window_bits = trials[best].window_bits;
    threads_per_instance = trials[best].tpi;
    if (options.cgbn_tpi == 0u) {
      for (size_t index = 0u; index < trials.size(); ++index) {
        const Trial &trial = trials[index];
        if (trial.core != trials[best].core ||
            trial.window_bits != trials[best].window_bits) {
          continue;
        }
        const double mean =
            trial.total_seconds /
            static_cast<double>(trial.samples);
        if (trial.tpi == 4u)
          cgbn_tpi4_mean_fermat_seconds = mean;
        else if (trial.tpi == 8u)
          cgbn_tpi8_mean_fermat_seconds = mean;
      }
      cgbn_tpi_autotuned = true;
    }
    fermat_variant_autotuned = true;
  }

  void autotune_sieve_depth() {
    if (options.sieve_primes_explicit)
      return;

    const uint32_t minimum_depth =
        std::max(first_marking_prime + 1u, crt_prime_count);
    constexpr uint32_t candidates[] = {
        250000u, 1000000u, 5000000u, 20000000u, 50000000u};
    sieve_depth_trials.clear();
    for (const uint32_t depth : candidates) {
      if (depth >= minimum_depth && depth <= options.sieve_primes)
        sieve_depth_trials.push_back(depth);
    }
    if (sieve_depth_trials.empty() ||
        sieve_depth_trials.back() != options.sieve_primes) {
      sieve_depth_trials.push_back(options.sieve_primes);
    }
    std::sort(
        sieve_depth_trials.begin(), sieve_depth_trials.end());
    sieve_depth_trials.erase(
        std::unique(
            sieve_depth_trials.begin(), sieve_depth_trials.end()),
        sieve_depth_trials.end());
    if (sieve_depth_trials.size() == 1u) {
      active_sieve_primes = sieve_depth_trials.front();
      sieve_depth_trials.clear();
      return;
    }

    // Every depth sees the same deterministic hazard batch.  Score the
    // physical base-2 probable primes returned per wall-clock second, so GPU
    // launches, copies, and a weak host CPU are all represented.  This remains
    // valid even when a deeper sieve removes a rare base-2 pseudoprime that a
    // shallower sieve would have sent to Fermat.
    struct DepthSample {
      double gpu_seconds;
      double wall_seconds;
      double probable_primes_per_wall_second;
    };
    auto execute_depth = [&](uint32_t depth) {
      active_sieve_primes = depth;
      const auto start = std::chrono::steady_clock::now();
      execute(verification_origin, false, true);
      const double wall_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start).count();
      const double gpu_seconds =
          last_sieve_gpu_seconds + last_fermat_gpu_seconds;
      return DepthSample{
          gpu_seconds,
          wall_seconds,
          static_cast<double>(host_positive_count) / wall_seconds};
    };

    // Warm-up is excluded.  The measured forward/reverse order balances
    // boost-clock and thermal drift on both small and large NVIDIA GPUs.
    for (const uint32_t depth : sieve_depth_trials)
      execute_depth(depth);
    std::vector<double> totals(
        sieve_depth_trials.size(), 0.0);
    std::vector<double> wall_totals(
        sieve_depth_trials.size(), 0.0);
    std::vector<double> pps_totals(
        sieve_depth_trials.size(), 0.0);
    std::vector<uint32_t> samples(
        sieve_depth_trials.size(), 0u);
    for (size_t index = 0u;
         index < sieve_depth_trials.size();
         ++index) {
      const auto sample =
          execute_depth(sieve_depth_trials[index]);
      totals[index] += sample.gpu_seconds;
      wall_totals[index] += sample.wall_seconds;
      pps_totals[index] +=
          sample.probable_primes_per_wall_second;
      ++samples[index];
    }
    for (size_t index = sieve_depth_trials.size();
         index-- > 0u;) {
      const auto sample =
          execute_depth(sieve_depth_trials[index]);
      totals[index] += sample.gpu_seconds;
      wall_totals[index] += sample.wall_seconds;
      pps_totals[index] +=
          sample.probable_primes_per_wall_second;
      ++samples[index];
    }

    size_t best = 0u;
    double best_pps = -1.0;
    sieve_depth_mean_gpu_seconds.resize(
        sieve_depth_trials.size());
    sieve_depth_mean_wall_seconds.resize(
        sieve_depth_trials.size());
    sieve_depth_mean_probable_primes_per_wall_second.resize(
        sieve_depth_trials.size());
    for (size_t index = 0u;
         index < sieve_depth_trials.size();
         ++index) {
      const double mean =
          totals[index] / static_cast<double>(samples[index]);
      const double mean_pps =
          pps_totals[index] /
          static_cast<double>(samples[index]);
      sieve_depth_mean_gpu_seconds[index] = mean;
      sieve_depth_mean_wall_seconds[index] =
          wall_totals[index] /
          static_cast<double>(samples[index]);
      sieve_depth_mean_probable_primes_per_wall_second[index] =
          mean_pps;
      if (mean_pps > best_pps) {
        best = index;
        best_pps = mean_pps;
      }
    }
    active_sieve_primes = sieve_depth_trials[best];
    sieve_depth_autotuned = true;
  }

  void autotune_hazard_batch() {
    if (options.hazards_explicit)
      return;

    hazard_batch_trials.clear();
    for (uint32_t hazards = 32u;
         hazards <= allocated_hazards;
         hazards <<= 1u) {
      hazard_batch_trials.push_back(hazards);
      if (hazards > std::numeric_limits<uint32_t>::max() / 2u)
        break;
    }
    if (hazard_batch_trials.empty() ||
        hazard_batch_trials.back() != allocated_hazards) {
      hazard_batch_trials.push_back(allocated_hazards);
    }
    std::sort(
        hazard_batch_trials.begin(), hazard_batch_trials.end());
    hazard_batch_trials.erase(
        std::unique(
            hazard_batch_trials.begin(),
            hazard_batch_trials.end()),
        hazard_batch_trials.end());
    if (hazard_batch_trials.size() == 1u) {
      set_active_hazards(hazard_batch_trials.front());
      hazard_batch_trials.clear();
      return;
    }

    struct BatchSample {
      double wall_seconds;
      double probable_primes_per_second;
    };
    auto execute_batch = [&](uint32_t hazards) {
      set_active_hazards(hazards);
      const auto start = std::chrono::steady_clock::now();
      execute(verification_origin, false, true);
      const double wall_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start).count();
      return BatchSample{
          wall_seconds,
          static_cast<double>(host_positive_count) /
              wall_seconds};
    };

    // Every candidate is warmed once.  Forward/reverse measurement then
    // balances boost and thermal drift.  The latency cap keeps work changes
    // responsive instead of selecting an arbitrarily huge throughput batch.
    for (const uint32_t hazards : hazard_batch_trials)
      execute_batch(hazards);
    std::vector<double> wall_totals(
        hazard_batch_trials.size(), 0.0);
    std::vector<double> pps_totals(
        hazard_batch_trials.size(), 0.0);
    std::vector<uint32_t> samples(
        hazard_batch_trials.size(), 0u);
    for (size_t index = 0u;
         index < hazard_batch_trials.size();
         ++index) {
      const BatchSample sample =
          execute_batch(hazard_batch_trials[index]);
      wall_totals[index] += sample.wall_seconds;
      pps_totals[index] +=
          sample.probable_primes_per_second;
      ++samples[index];
    }
    for (size_t index = hazard_batch_trials.size();
         index-- > 0u;) {
      const BatchSample sample =
          execute_batch(hazard_batch_trials[index]);
      wall_totals[index] += sample.wall_seconds;
      pps_totals[index] +=
          sample.probable_primes_per_second;
      ++samples[index];
    }

    hazard_batch_mean_wall_seconds.resize(
        hazard_batch_trials.size());
    hazard_batch_mean_probable_primes_per_second.resize(
        hazard_batch_trials.size());
    constexpr double kMaximumResponsiveBatchSeconds = 0.75;
    size_t best = 0u;
    double best_pps = -1.0;
    bool found_responsive = false;
    for (size_t index = 0u;
         index < hazard_batch_trials.size();
         ++index) {
      const double mean_wall =
          wall_totals[index] /
          static_cast<double>(samples[index]);
      const double mean_pps =
          pps_totals[index] /
          static_cast<double>(samples[index]);
      hazard_batch_mean_wall_seconds[index] = mean_wall;
      hazard_batch_mean_probable_primes_per_second[index] =
          mean_pps;
      const bool responsive =
          mean_wall <= kMaximumResponsiveBatchSeconds;
      if ((responsive && !found_responsive) ||
          (responsive == found_responsive &&
           mean_pps > best_pps)) {
        best = index;
        best_pps = mean_pps;
        found_responsive = responsive;
      }
    }
    set_active_hazards(hazard_batch_trials[best]);
    hazard_batch_autotuned = true;
  }

  void autotune_crt_tail_round() {
    if (options.mode != "gpu-crt" ||
        options.crt_file.empty() ||
        options.crt_tail_round != 0u) {
      return;
    }
    constexpr uint32_t candidates[] = {
        4u, 8u, 16u, 32u, 64u, 128u};
    crt_tail_round_trials.assign(
        candidates,
        candidates + sizeof(candidates) / sizeof(candidates[0]));
    auto execute_round = [&](uint32_t round_size) {
      active_crt_tail_round = round_size;
      const auto start = std::chrono::steady_clock::now();
      execute(verification_origin, false, true);
      return std::chrono::duration<double>(
                 std::chrono::steady_clock::now() - start)
          .count();
    };

    for (const uint32_t round_size : crt_tail_round_trials)
      execute_round(round_size);
    std::vector<double> totals(
        crt_tail_round_trials.size(), 0.0);
    std::vector<uint32_t> samples(
        crt_tail_round_trials.size(), 0u);
    for (size_t index = 0u;
         index < crt_tail_round_trials.size();
         ++index) {
      totals[index] +=
          execute_round(crt_tail_round_trials[index]);
      ++samples[index];
    }
    for (size_t index = crt_tail_round_trials.size();
         index-- > 0u;) {
      totals[index] +=
          execute_round(crt_tail_round_trials[index]);
      ++samples[index];
    }

    crt_tail_round_mean_wall_seconds.resize(
        crt_tail_round_trials.size());
    crt_tail_round_mean_hazards_per_second.resize(
        crt_tail_round_trials.size());
    size_t best = 0u;
    double best_hazards_per_second = -1.0;
    for (size_t index = 0u;
         index < crt_tail_round_trials.size();
         ++index) {
      const double mean_wall =
          totals[index] /
          static_cast<double>(samples[index]);
      const double hazards_per_second =
          static_cast<double>(options.hazards) / mean_wall;
      crt_tail_round_mean_wall_seconds[index] = mean_wall;
      crt_tail_round_mean_hazards_per_second[index] =
          hazards_per_second;
      if (hazards_per_second > best_hazards_per_second) {
        best = index;
        best_hazards_per_second = hazards_per_second;
      }
    }
    active_crt_tail_round = crt_tail_round_trials[best];
    crt_tail_round_autotuned = true;
  }

  void autotune_sieve_core() {
    if (options.sieve_core != "auto")
      return;

    // Warm both kernels outside the timing, then compare the exact same
    // deterministic batch in A/B/B/A order. CUDA events isolate the sieve
    // stage, so the Fermat core and a weak host CPU cannot bias the choice.
    // The selected end-to-end configuration is verified once afterwards.
    active_sieve_core = "window";
    execute(verification_origin, false, true);
    active_sieve_core = "combined";
    execute(verification_origin, false, true);

    double window_seconds = 0.0;
    double combined_seconds = 0.0;
    const char *sequence[4] = {
        "window", "combined", "combined", "window"};
    for (const char *core : sequence) {
      active_sieve_core = core;
      execute(verification_origin, false, true);
      if (active_sieve_core == "window")
        window_seconds += last_sieve_gpu_seconds;
      else
        combined_seconds += last_sieve_gpu_seconds;
    }
    sieve_window_mean_seconds = window_seconds / 2.0;
    sieve_combined_mean_seconds = combined_seconds / 2.0;
    active_sieve_core =
        sieve_combined_mean_seconds < sieve_window_mean_seconds
            ? "combined"
            : "window";
    sieve_core_autotuned = true;
  }
};

struct Rate {
  double elapsed = 0.0;
  double batch_wall_seconds = 0.0;
  double maximum_batch_wall_seconds = 0.0;
  double input_count_d2h_wall_seconds = 0.0;
  double native_output_d2h_wall_seconds = 0.0;
  double bitmap_frontier_control_d2h_wall_seconds = 0.0;
  uint64_t bitmap_frontier_planned_epochs = 0u;
  uint64_t bitmap_frontier_executed_epochs = 0u;
  uint64_t bitmap_frontier_control_copies = 0u;
  uint64_t batches = 0u;
  uint64_t hazards = 0u;
  uint64_t selected_hazards = 0u;
  uint64_t positions = 0u;
  uint64_t fermat_tests = 0u;
  uint64_t positives = 0u;
  uint64_t progressive_crt_required_tests = 0u;
  double modeled_hazard = 0.0;
  double equivalent_primes = 0.0;
  uint64_t qualified_gaps = 0u;
  uint32_t maximum_gap = 0u;
  double sieve_gpu_seconds = 0.0;
  double fermat_gpu_seconds = 0.0;
  double sieve_positions_per_second = 0.0;
  double sieve_stage_positions_per_second = 0.0;
  double mining_pps_total = 0.0;
  double gpu_probable_primes_per_second = 0.0;
  double modeled_hazard_per_second = 0.0;
  double qualified_gap_candidates_per_second = 0.0;
  double fermat_tests_per_second = 0.0;
  double fermat_stage_tests_per_second = 0.0;
  double hazards_per_second = 0.0;
};

int run(const Options &options) {
  Pipeline pipeline(options);
  pipeline.initialize();
  pipeline.autotune_sieve_core();
  pipeline.autotune_fermat_variant();
  pipeline.autotune_cgbn_tpi();
  pipeline.autotune_sieve_depth();
  pipeline.autotune_hazard_batch();
  pipeline.autotune_crt_tail_round();
  cudaDeviceProp device{};
  CUDA_CHECK(cudaGetDeviceProperties(&device, options.device));

  const auto verification_start =
      std::chrono::steady_clock::now();
  const uint32_t mismatches = pipeline.verify();
  const double verification_seconds =
      std::chrono::duration<double>(
          std::chrono::steady_clock::now() -
          verification_start).count();
  if (mismatches != 0u) {
    std::cerr << "correctness FAIL: " << mismatches << " mismatches\n";
    return EXIT_FAILURE;
  }

  uint64_t origin = 0u;
  auto next_origin = [&]() {
    const uint64_t hazards = pipeline.options.hazards;
    if (origin > pipeline.hazard_space - hazards)
      origin = 0u;
    const uint64_t current = origin;
    origin += hazards;
    return current;
  };

  const auto warmup_start = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(
             std::chrono::steady_clock::now() - warmup_start).count() <
         options.warmup_seconds) {
    pipeline.execute(next_origin(), false, true);
  }

  std::vector<Rate> rates;
  for (uint32_t repeat = 0u; repeat < options.repeats; ++repeat) {
    Rate rate;
    const auto start = std::chrono::steady_clock::now();
    do {
      const auto batch_started = std::chrono::steady_clock::now();
      const uint32_t batch_fermat_tests =
          pipeline.execute(next_origin(), false, true);
      const double batch_wall_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - batch_started).count();
      rate.fermat_tests += batch_fermat_tests;
      rate.batch_wall_seconds += batch_wall_seconds;
      rate.maximum_batch_wall_seconds =
          std::max(rate.maximum_batch_wall_seconds, batch_wall_seconds);
      rate.input_count_d2h_wall_seconds +=
          pipeline.last_input_count_d2h_wall_seconds;
      rate.native_output_d2h_wall_seconds +=
          pipeline.last_native_output_d2h_wall_seconds;
      rate.bitmap_frontier_control_d2h_wall_seconds +=
          pipeline.last_bitmap_frontier_control_d2h_wall_seconds;
      rate.bitmap_frontier_planned_epochs +=
          pipeline.last_bitmap_frontier_planned_epochs;
      rate.bitmap_frontier_executed_epochs +=
          pipeline.last_bitmap_frontier_executed_epochs;
      rate.bitmap_frontier_control_copies +=
          pipeline.last_bitmap_frontier_control_copies;
      rate.positives += pipeline.host_positive_count;
      rate.progressive_crt_required_tests +=
          pipeline.host_progressive_crt_required_tests;
      rate.modeled_hazard +=
          pipeline.host_modeled_hazard_sum;
      rate.equivalent_primes +=
          pipeline.host_equivalent_prime_sum;
      rate.qualified_gaps +=
          pipeline.host_qualified_gap_count;
      rate.maximum_gap =
          std::max(rate.maximum_gap, pipeline.host_maximum_gap);
      rate.sieve_gpu_seconds +=
          pipeline.last_sieve_gpu_seconds;
      rate.fermat_gpu_seconds +=
          pipeline.last_fermat_gpu_seconds;
      ++rate.batches;
      rate.elapsed = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start).count();
    } while (rate.elapsed < options.measure_seconds);
    rate.hazards =
        rate.batches * static_cast<uint64_t>(pipeline.options.hazards);
    rate.selected_hazards =
        rate.batches *
        static_cast<uint64_t>(pipeline.selected_hazards);
    rate.positions = rate.hazards * pipeline.window_size;
    rate.sieve_positions_per_second = rate.positions / rate.elapsed;
    rate.sieve_stage_positions_per_second =
        rate.positions / rate.sieve_gpu_seconds;
    rate.mining_pps_total =
        rate.equivalent_primes / rate.elapsed;
    rate.gpu_probable_primes_per_second =
        rate.positives / rate.elapsed;
    rate.modeled_hazard_per_second =
        rate.modeled_hazard / rate.elapsed;
    rate.qualified_gap_candidates_per_second =
        rate.qualified_gaps / rate.elapsed;
    rate.fermat_tests_per_second = rate.fermat_tests / rate.elapsed;
    rate.fermat_stage_tests_per_second =
        rate.fermat_tests / rate.fermat_gpu_seconds;
    rate.hazards_per_second = rate.hazards / rate.elapsed;
    rates.push_back(rate);
    std::cout << "repeat " << (repeat + 1u)
              << ": real_fermat_tests_per_second=" << std::fixed
              << std::setprecision(2)
              << rate.fermat_tests_per_second
              << " real_probable_prime_pps="
              << rate.gpu_probable_primes_per_second
              << " sieve_positions_per_second="
              << rate.sieve_positions_per_second
              << " sieve_stage_positions_per_second="
              << rate.sieve_stage_positions_per_second
              << " diagnostic_modeled_equivalent_pps="
              << rate.mining_pps_total
              << " diagnostic_modeled_qualifying_gap_rate_per_second="
              << std::setprecision(12)
              << rate.modeled_hazard_per_second
              << std::setprecision(2)
              << " qualified_gap_candidates_per_second="
              << rate.qualified_gap_candidates_per_second
              << " fermat_stage_tests_per_second="
              << rate.fermat_stage_tests_per_second
              << " gpu_stage_wall_fraction="
              << ((rate.batch_wall_seconds == 0.0)
                      ? 0.0
                      : (rate.sieve_gpu_seconds +
                         rate.fermat_gpu_seconds) /
                            rate.batch_wall_seconds)
              << " blocking_d2h_wall_seconds="
              << (rate.input_count_d2h_wall_seconds +
                  rate.native_output_d2h_wall_seconds +
                  rate.bitmap_frontier_control_d2h_wall_seconds)
              << " bitmap_frontier_planned_epochs="
              << rate.bitmap_frontier_planned_epochs
              << " bitmap_frontier_executed_epochs="
              << rate.bitmap_frontier_executed_epochs
              << " bitmap_frontier_control_copies="
              << rate.bitmap_frontier_control_copies
              << " bitmap_frontier_control_d2h_wall_seconds="
              << rate.bitmap_frontier_control_d2h_wall_seconds
              << " maximum_batch_wall_seconds="
              << rate.maximum_batch_wall_seconds;
    if (options.mode == "gpu-crt")
      std::cout << " hazards_per_second=" << rate.hazards_per_second;
    std::cout << " elapsed_seconds=" << rate.elapsed
              << " batches=" << rate.batches
              << " hazards=" << rate.hazards
              << " selected_hazards=" << rate.selected_hazards
              << " positions=" << rate.positions
              << " fermat_tests=" << rate.fermat_tests
              << " probable_primes=" << rate.positives
              << " exact_progressive_crt_required_tests="
              << rate.progressive_crt_required_tests
              << " qualified_gap_candidates="
              << rate.qualified_gaps
              << " maximum_observed_gap="
              << rate.maximum_gap << '\n';
  }

  auto mean_of = [&](auto selector) {
    double sum = 0.0;
    for (const Rate &rate : rates)
      sum += selector(rate);
    return sum / rates.size();
  };
  const double mean_sieve_positions =
      mean_of([](const Rate &rate) {
        return rate.sieve_positions_per_second;
      });
  const double mean_pps =
      mean_of([](const Rate &rate) { return rate.mining_pps_total; });
  const double mean_gpu_probable_primes =
      mean_of([](const Rate &rate) {
        return rate.gpu_probable_primes_per_second;
      });
  const double mean_modeled_hazard =
      mean_of([](const Rate &rate) {
        return rate.modeled_hazard_per_second;
      });
  const double mean_fermat =
      mean_of([](const Rate &rate) {
        return rate.fermat_tests_per_second;
      });
  const double mean_qualified_gaps =
      mean_of([](const Rate &rate) {
        return rate.qualified_gap_candidates_per_second;
      });
  const double mean_sieve_stage =
      mean_of([](const Rate &rate) {
        return rate.sieve_stage_positions_per_second;
      });
  const double mean_fermat_stage =
      mean_of([](const Rate &rate) {
        return rate.fermat_stage_tests_per_second;
      });
  const double mean_hazards =
      mean_of([](const Rate &rate) { return rate.hazards_per_second; });
  double total_elapsed = 0.0;
  uint64_t total_batches = 0u;
  uint64_t total_hazards = 0u;
  uint64_t total_selected_hazards = 0u;
  uint64_t total_positions = 0u;
  uint64_t total_fermat_tests = 0u;
  uint64_t total_probable_primes = 0u;
  uint64_t total_progressive_crt_required_tests = 0u;
  double total_modeled_hazard = 0.0;
  double total_equivalent_primes = 0.0;
  uint64_t total_qualified_gaps = 0u;
  uint32_t maximum_observed_gap = 0u;
  double total_sieve_gpu_seconds = 0.0;
  double total_fermat_gpu_seconds = 0.0;
  double total_batch_wall_seconds = 0.0;
  double maximum_batch_wall_seconds = 0.0;
  double total_input_count_d2h_wall_seconds = 0.0;
  double total_native_output_d2h_wall_seconds = 0.0;
  double total_bitmap_frontier_control_d2h_wall_seconds = 0.0;
  uint64_t total_bitmap_frontier_planned_epochs = 0u;
  uint64_t total_bitmap_frontier_executed_epochs = 0u;
  uint64_t total_bitmap_frontier_control_copies = 0u;
  for (const Rate &rate : rates) {
    total_elapsed += rate.elapsed;
    total_batches += rate.batches;
    total_hazards += rate.hazards;
    total_selected_hazards += rate.selected_hazards;
    total_positions += rate.positions;
    total_fermat_tests += rate.fermat_tests;
    total_probable_primes += rate.positives;
    total_progressive_crt_required_tests +=
        rate.progressive_crt_required_tests;
    total_modeled_hazard += rate.modeled_hazard;
    total_equivalent_primes += rate.equivalent_primes;
    total_qualified_gaps += rate.qualified_gaps;
    maximum_observed_gap =
        std::max(maximum_observed_gap, rate.maximum_gap);
    total_sieve_gpu_seconds += rate.sieve_gpu_seconds;
    total_fermat_gpu_seconds += rate.fermat_gpu_seconds;
    total_batch_wall_seconds += rate.batch_wall_seconds;
    maximum_batch_wall_seconds =
        std::max(maximum_batch_wall_seconds,
                 rate.maximum_batch_wall_seconds);
    total_input_count_d2h_wall_seconds +=
        rate.input_count_d2h_wall_seconds;
    total_native_output_d2h_wall_seconds +=
        rate.native_output_d2h_wall_seconds;
    total_bitmap_frontier_control_d2h_wall_seconds +=
        rate.bitmap_frontier_control_d2h_wall_seconds;
    total_bitmap_frontier_planned_epochs +=
        rate.bitmap_frontier_planned_epochs;
    total_bitmap_frontier_executed_epochs +=
        rate.bitmap_frontier_executed_epochs;
    total_bitmap_frontier_control_copies +=
        rate.bitmap_frontier_control_copies;
  }

  std::ostringstream json;
  json << std::fixed << std::setprecision(12)
       << '{'
       << "\"schema\":\"gapminer-gpu-pipeline-v3\","
       << "\"benchmark_level\":\"native_pipeline\","
       << "\"mode\":\"" << options.mode << "\","
       << "\"fermat_core\":\""
       << pipeline.active_fermat_core << "\","
       << "\"fermat_window_bits\":"
       << pipeline.active_fermat_window_bits << ','
       << "\"sieve_core\":\""
       << pipeline.active_sieve_core << "\","
       << "\"autotune\":{"
       << "\"sieve_core_autotuned\":"
       << (pipeline.sieve_core_autotuned ? "true" : "false") << ','
       << "\"selected_sieve_core\":\""
       << pipeline.active_sieve_core << "\","
       << "\"window_mean_sieve_seconds\":";
  if (pipeline.sieve_core_autotuned)
    json << pipeline.sieve_window_mean_seconds;
  else
    json << "null";
  json << ','
       << "\"combined_mean_sieve_seconds\":";
  if (pipeline.sieve_core_autotuned)
    json << pipeline.sieve_combined_mean_seconds;
  else
    json << "null";
  json << ','
       << "\"cgbn_tpi_autotuned\":"
       << (pipeline.cgbn_tpi_autotuned ? "true" : "false") << ','
       << "\"selected_cgbn_tpi\":"
       << pipeline.threads_per_instance << ','
       << "\"tpi4_mean_fermat_seconds\":";
  if (pipeline.cgbn_tpi_autotuned)
    json << pipeline.cgbn_tpi4_mean_fermat_seconds;
  else
    json << "null";
  json << ','
       << "\"tpi8_mean_fermat_seconds\":";
  if (pipeline.cgbn_tpi_autotuned)
    json << pipeline.cgbn_tpi8_mean_fermat_seconds;
  else
    json << "null";
  json << ','
       << "\"fermat_variant_autotuned\":"
       << (pipeline.fermat_variant_autotuned ? "true" : "false") << ','
       << "\"selected_fermat_core\":\""
       << pipeline.active_fermat_core << "\","
       << "\"selected_fermat_window_bits\":"
       << pipeline.active_fermat_window_bits << ','
       << "\"fermat_variant_trials\":[";
  for (size_t index = 0u;
       index < pipeline.fermat_variant_names.size();
       ++index) {
    if (index != 0u)
      json << ',';
    json << "{\"variant\":\""
         << pipeline.fermat_variant_names[index]
         << "\",\"mean_fermat_seconds\":"
         << pipeline.fermat_variant_mean_seconds[index]
         << '}';
  }
  json << "],"
       << "\"sieve_depth_autotuned\":"
       << (pipeline.sieve_depth_autotuned ? "true" : "false") << ','
       << "\"selected_sieve_prime_count\":"
       << pipeline.active_sieve_primes << ','
       << "\"maximum_loaded_sieve_prime_count\":"
       << pipeline.options.sieve_primes << ','
       << "\"sieve_depth_trials\":[";
  for (size_t index = 0u;
       index < pipeline.sieve_depth_trials.size();
       ++index) {
    if (index != 0u)
      json << ',';
    json << "{\"sieve_prime_count\":"
         << pipeline.sieve_depth_trials[index]
         << ",\"mean_gpu_seconds_per_batch\":"
         << pipeline.sieve_depth_mean_gpu_seconds[index]
         << ",\"mean_wall_seconds_per_batch\":"
         << pipeline.sieve_depth_mean_wall_seconds[index]
         << ",\"mean_physical_probable_primes_per_wall_second\":"
         << pipeline
                .sieve_depth_mean_probable_primes_per_wall_second[index]
         << '}';
  }
  json << "],"
       << "\"hazard_batch_autotuned\":"
       << (pipeline.hazard_batch_autotuned ? "true" : "false")
       << ','
       << "\"selected_hazards_per_batch\":"
       << pipeline.options.hazards << ','
       << "\"maximum_allocated_hazards_per_batch\":"
       << pipeline.allocated_hazards << ','
       << "\"maximum_responsive_batch_seconds\":0.750000000000,"
       << "\"hazard_batch_trials\":[";
  for (size_t index = 0u;
       index < pipeline.hazard_batch_trials.size();
       ++index) {
    if (index != 0u)
      json << ',';
    json << "{\"hazards_per_batch\":"
         << pipeline.hazard_batch_trials[index]
         << ",\"mean_wall_seconds_per_batch\":"
         << pipeline.hazard_batch_mean_wall_seconds[index]
         << ",\"mean_physical_probable_primes_per_wall_second\":"
         << pipeline
                .hazard_batch_mean_probable_primes_per_second[index]
         << '}';
  }
  json << "],"
       << "\"crt_tail_round_autotuned\":"
       << (pipeline.crt_tail_round_autotuned
               ? "true"
               : "false")
       << ','
       << "\"selected_crt_tail_candidates_per_round\":"
       << pipeline.active_crt_tail_round << ','
       << "\"crt_tail_round_trials\":[";
  for (size_t index = 0u;
       index < pipeline.crt_tail_round_trials.size();
       ++index) {
    if (index != 0u)
      json << ',';
    json << "{\"candidates_per_round\":"
         << pipeline.crt_tail_round_trials[index]
         << ",\"mean_wall_seconds_per_batch\":"
         << pipeline.crt_tail_round_mean_wall_seconds[index]
         << ",\"mean_certified_hazards_per_second\":"
         << pipeline
                .crt_tail_round_mean_hazards_per_second[index]
         << '}';
  }
  json << "]},"
       << "\"device\":{"
       << "\"cuda_index\":" << options.device << ','
       << "\"name\":\"" << device.name << "\","
       << "\"uuid\":\"" << format_uuid(device.uuid) << "\"},"
       << "\"work\":{"
       << "\"shift\":" << options.shift << ','
       << "\"input_hash_hex\":";
  if (options.hash_hex.empty())
    json << "null";
  else
    json << '"' << options.hash_hex << '"';
  json << ','
       << "\"bigint_bits\":" << pipeline.bigint_bits << ','
       << "\"threads_per_instance\":"
       << pipeline.threads_per_instance << ','
       << "\"bitmap_row_frontier_enabled\":"
       << (pipeline.crt_bitmap_row_frontier_enabled ? "true" : "false")
       << ','
       << "\"bitmap_active_tail_break_enabled\":"
       << (pipeline.crt_bitmap_frontier_active_tail_break_enabled
               ? "true"
               : "false")
       << ','
       << "\"crt_tail_candidates_per_round\":"
       << pipeline.active_crt_tail_round << ','
       << "\"target_merit_encoded\":"
       << pipeline.target_merit_encoded << ','
       << "\"target_merit\":" << options.target_merit << ','
       << "\"prime_cache_enabled\":"
       << (!options.prime_cache.empty() ? "true" : "false") << ','
       << "\"prime_cache_hit\":"
       << (pipeline.prime_cache_hit ? "true" : "false") << ','
       << "\"prime_initialization_seconds\":"
       << pipeline.prime_initialization_seconds << ','
       << "\"static_residue_core\":\""
       << options.residue_core << "\","
       << "\"static_residue_gpu_seconds\":"
       << pipeline.static_residue_gpu_seconds << ','
       << "\"sieve_prime_count\":"
       << pipeline.active_sieve_primes << ','
       << "\"maximum_loaded_sieve_prime_count\":"
       << pipeline.options.sieve_primes << ','
       << "\"window_positions\":" << pipeline.window_size << ','
       << "\"model_interval_merit\":"
       << pipeline.model_interval_merit << ','
       << "\"model_average_post_sieve_candidates\":"
       << pipeline.model_average_candidates << ','
       << "\"minimum_gap_positions_for_target\":"
       << pipeline.minimum_gap_for_target << ','
       << "\"direct_window_coverage\":"
       << (static_cast<double>(pipeline.window_size) /
           pipeline.minimum_gap_for_target) << ','
       << (options.mode == "gpu"
               ? "\"windows_per_batch\":"
               : "\"hazards_per_batch\":")
       << pipeline.options.hazards << ','
       << "\"selection_percent\":"
       << options.select_percent << ','
       << "\"selected_hazards_per_batch\":"
       << pipeline.selected_hazards << ','
       << "\"selection_policy\":\""
       << options.selection_policy << "\","
       << "\"selection_score\":\""
       << (options.selection_policy == "ranked"
               ? "minimum word-aligned sieve survivors in a target-length span"
               : "uniformly spaced control windows")
       << "\","
       << "\"hazard_space\":" << pipeline.hazard_space << ','
       << "\"pacer_negative_plane_cache_enabled\":"
       << (pipeline.crt_pacer_negative_plane_cache_enabled
               ? "true"
               : "false")
       << ','
       << "\"sparse_dense_negative_plane_cache_enabled\":"
       << (pipeline.crt_sparse_dense_negative_plane_cache_enabled
               ? "true"
               : "false")
       << ','
       << "\"negative_plane_consumer_rows\":"
       << pipeline.pacer_negative_plane_consumer_rows << ','
       << "\"negative_plane_producer_rows\":"
       << pipeline.pacer_negative_plane_producer_rows << ','
       << "\"pacer_negative_plane_productions\":"
       << pipeline.pacer_negative_plane_productions << ','
       << "\"pacer_negative_plane_serves\":"
       << pipeline.pacer_negative_plane_serves << ','
       << "\"pacer_negative_plane_legacy_batches\":"
       << pipeline.pacer_negative_plane_legacy_batches << ','
       << "\"crt_prime_count\":"
       << (options.mode == "gpu-crt"
               ? pipeline.crt_prime_count
               : 0u)
       << ','
       << "\"crt_pattern\":\""
       << (options.mode == "gpu-crt"
               ? pipeline.active_crt_pattern
               : "none")
       << "\","
       << "\"crt_file_candidate_count\":";
  if (options.mode == "gpu-crt" &&
      !options.crt_file.empty())
    json << pipeline.crt_file_candidate_count;
  else
    json << "null";
  json
       << ','
       << "\"crt_file_interval_size\":";
  if (options.mode == "gpu-crt" &&
      !options.crt_file.empty())
    json << pipeline.crt_file_interval_size;
  else
    json << "null";
  json
       << ','
       << "\"crt_recounted_candidate_count\":";
  if (options.mode == "gpu-crt")
    json << pipeline.crt_recounted_candidate_count;
  else
    json << "null";
  json
       << ','
       << "\"crt_validation_tail_size\":";
  if (options.mode == "gpu-crt" &&
      !options.crt_file.empty())
    json << pipeline.crt_validation_tail_size;
  else
    json << "null";
  json
       << ','
       << "\"crt_left_anchor\":"
       << (options.mode == "gpu-crt"
               ? std::to_string(pipeline.crt_left_anchor)
               : "null")
       << ','
       << "\"crt_right_anchor\":"
       << (options.mode == "gpu-crt"
               ? std::to_string(pipeline.crt_right_anchor)
               : "null")
       << ','
       << "\"crt_target_small_prime_coverage\":";
  if (options.mode == "gpu-crt")
    json << pipeline.crt_target_coverage;
  else
    json << "null";
  json
       << ','
       << "\"crt_modeled_valid_probability_per_hazard\":";
  if (options.mode == "gpu-crt")
    json << pipeline.crt_modeled_valid_probability;
  else
    json << "null";
  json
       << ','
       << "\"crt_modeled_expected_fermat_tests_per_hazard\":";
  if (options.mode == "gpu-crt")
    json << pipeline.crt_modeled_expected_fermat_tests;
  else
    json << "null";
  json
       << ','
       << "\"crt_generator_priority\":";
  if (options.mode == "gpu-crt")
    json << pipeline.crt_generator_priority;
  else
    json << "null";
  json
       << "},"
       << "\"correctness\":{"
       << "\"passed\":true,\"mismatches\":0,"
       << "\"static_residue_mismatches\":"
       << pipeline.static_residue_verification_mismatches << ','
       << "\"batch_base_mismatches\":"
       << pipeline.batch_base_verification_mismatches << ','
       << "\"batch_residue_mismatches\":"
       << pipeline.batch_residue_verification_mismatches << ','
       << "\"bitmap_verification_rows\":"
       << pipeline.bitmap_verification_rows << ','
       << "\"bitmap_mismatches\":"
       << pipeline.bitmap_verification_mismatches << ','
       << "\"candidate_count_mismatch_rows\":"
       << pipeline.bitmap_candidate_count_mismatches << ','
       << "\"descriptor_mismatches\":"
       << pipeline.descriptor_verification_mismatches << ','
       << "\"fermat_mismatches\":"
       << pipeline.fermat_verification_mismatches << ','
       << "\"descriptor_trial_division_primes\":"
       << std::min<uint32_t>(
              kVerificationTrialDivisionPrimes,
              pipeline.active_sieve_primes)
       << ','
       << "\"verification_samples\":" << options.verify << ','
       << "\"verification_hazard_origin\":"
       << pipeline.verification_origin << "},"
       << "\"timing\":{"
       << "\"verification_seconds\":" << verification_seconds << ','
       << "\"warmup_seconds\":" << options.warmup_seconds << ','
       << "\"measure_seconds\":" << options.measure_seconds << ','
       << "\"repeats\":" << options.repeats << "},"
       << "\"native_counters\":{"
       << "\"elapsed_seconds\":" << total_elapsed << ','
       << "\"completed_batches\":" << total_batches << ','
       << "\"completed_hazards\":" << total_hazards << ','
       << "\"selected_hazards\":"
       << total_selected_hazards << ','
       << "\"completed_sieve_positions\":" << total_positions << ','
       << "\"completed_fermat_tests\":" << total_fermat_tests << ','
       << "\"bitmap_frontier_planned_epochs\":"
       << total_bitmap_frontier_planned_epochs << ','
       << "\"bitmap_frontier_executed_epochs\":"
       << total_bitmap_frontier_executed_epochs << ','
       << "\"bitmap_frontier_control_copies\":"
       << total_bitmap_frontier_control_copies << ','
       << "\"gpu_probable_primes\":" << total_probable_primes << "},"
       << "\"exact_progressive_crt_analysis\":{"
       << "\"full_window_fermat_tests\":" << total_fermat_tests << ','
       << "\"required_progressive_fermat_tests\":"
       << total_progressive_crt_required_tests << ','
       << "\"avoidable_tail_fermat_tests\":"
       << (total_fermat_tests >=
                   total_progressive_crt_required_tests
               ? total_fermat_tests -
                     total_progressive_crt_required_tests
               : 0u)
       << "},"
       << "\"diagnostic_model_counters\":{"
       << "\"modeled_hazard_sum\":" << total_modeled_hazard << ','
       << "\"equivalent_mining_primes\":"
       << total_equivalent_primes << "},"
       << "\"gap_counters\":{"
       << "\"qualified_gap_candidates\":"
       << total_qualified_gaps << ','
       << "\"maximum_observed_gap\":"
       << maximum_observed_gap << "},"
       << "\"gpu_stage_timing\":{"
       << "\"sieve_seconds\":" << total_sieve_gpu_seconds << ','
       << "\"fermat_seconds\":" << total_fermat_gpu_seconds << "},"
       << "\"pipeline_boundary_timing\":{"
       << "\"completed_batch_wall_seconds\":"
       << total_batch_wall_seconds << ','
       << "\"maximum_batch_wall_seconds\":"
       << maximum_batch_wall_seconds << ','
       << "\"input_count_blocking_d2h_wall_seconds\":"
       << total_input_count_d2h_wall_seconds << ','
       << "\"native_output_blocking_d2h_wall_seconds\":"
       << total_native_output_d2h_wall_seconds << ','
       << "\"bitmap_frontier_control_blocking_d2h_wall_seconds\":"
       << total_bitmap_frontier_control_d2h_wall_seconds << ','
       << "\"total_blocking_d2h_wall_seconds\":"
       << (total_input_count_d2h_wall_seconds +
           total_native_output_d2h_wall_seconds +
           total_bitmap_frontier_control_d2h_wall_seconds) << ','
       << "\"gpu_stage_wall_fraction\":"
       << ((total_batch_wall_seconds == 0.0)
               ? 0.0
               : (total_sieve_gpu_seconds +
                  total_fermat_gpu_seconds) /
                     total_batch_wall_seconds) << ','
       << "\"diagnostic_non_gpu_boundary_seconds\":"
       << std::max(
              0.0,
              total_batch_wall_seconds -
                  total_sieve_gpu_seconds -
                  total_fermat_gpu_seconds)
       << "},"
       << "\"metric_definitions\":{"
       << "\"real_fermat_tests_per_second\":"
          "\"physical compacted candidates actually executed by the GPU per wall-clock second\","
       << "\"real_probable_prime_pps\":"
          "\"physical base-2 Fermat probable primes returned by the GPU per wall-clock second; never greater than real Fermat tests per second\","
       << "\"sieve_positions_per_second\":"
          "\"exact raw sieve positions completed per second\","
       << "\"diagnostic_modeled_equivalent_pps\":"
          "\"non-physical historical GapMiner model output; excluded from primary performance comparisons\","
       << "\"diagnostic_modeled_qualifying_gap_rate_per_second\":"
          "\"sum of per-interval modeled valid-gap probabilities divided by wall-clock time\","
       << "\"qualified_gap_candidates_per_second\":"
          "\"consecutive GPU probable-prime gaps meeting the target minimum per second\","
       << "\"exact_progressive_crt_required_tests\":"
          "\"retrospective physical count of core tests plus only the tail survivors needed to reach the first endpoint or prove the target span; not a modeled rate\","
       << "\"fermat_tests_per_second\":"
          "\"compacted candidates tested by base-2 Fermat per second\","
       << "\"sieve_stage_positions_per_second\":"
          "\"raw positions divided only by measured GPU sieve-stage time\","
       << "\"fermat_stage_tests_per_second\":"
          "\"Fermat tests divided only by measured GPU Fermat-stage time\","
       << "\"hazards_per_second\":"
          "\"complete adaptive-window CRT geometries processed per second\""
       << ','
       << "\"bitmap_frontier_epochs\":"
          "\"planned versus actually executed bitmap-frontier epochs; an early stop is valid only after a fresh device count proves zero selected active rows\""
       << ','
       << "\"bitmap_frontier_control_blocking_d2h_wall_seconds\":"
          "\"wall time of opt-in zero-active-row control copies, included in total blocking D2H and full execute-call wall time\""
       << ','
       << "\"gpu_stage_wall_fraction\":"
          "\"sum of CUDA-event sieve and Fermat stage time divided by measured execute-call wall time; diagnostic only and not a hardware utilization percentage\""
       << ','
       << "\"diagnostic_non_gpu_boundary_seconds\":"
          "\"execute-call wall time not covered by the sieve/Fermat CUDA-event intervals; includes launch, synchronization, copies and host boundary overhead and may overlap device work only where the runtime permits it\""
       << "},"
       << "\"summary\":{"
       << "\"mean_real_fermat_tests_per_second\":"
       << mean_fermat << ','
       << "\"mean_real_probable_prime_pps\":"
       << mean_gpu_probable_primes << ','
       << "\"mean_sieve_positions_per_second\":"
       << mean_sieve_positions << ','
       << "\"mean_sieve_stage_positions_per_second\":"
       << mean_sieve_stage << ','
       << "\"diagnostic_mean_modeled_equivalent_pps\":"
       << mean_pps << ','
       << "\"diagnostic_mean_modeled_qualifying_gap_rate_per_second\":"
       << mean_modeled_hazard << ','
       << "\"mean_qualified_gap_candidates_per_second\":"
       << mean_qualified_gaps << ','
       << "\"mean_fermat_stage_tests_per_second\":"
       << mean_fermat_stage << ','
       << "\"mean_hazards_per_second\":";
  if (options.mode == "gpu-crt")
    json << mean_hazards;
  else
    json << "null";
  json << "}}";

  std::cout << "GAPMINER_PIPELINE_JSON " << json.str() << '\n';
  if (!options.json_path.empty()) {
    std::ofstream output(options.json_path,
                         std::ios::out | std::ios::trunc);
    if (!output)
      throw std::runtime_error("cannot open JSON output");
    output << json.str() << '\n';
  }
  return EXIT_SUCCESS;
}

}  // namespace

#if !defined(GAPMINER_CUDA_PLUGIN_BUILD) && \
    !defined(GAPMINER_CUDA_PIPELINE_NO_MAIN)
int main(int argc, char **argv) {
  try {
    return run(parse_options(argc, argv));
  } catch (const std::exception &error) {
    std::cerr << "fatal: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
#endif
