#include "GpuJobBuilder.h"

#include <gmp.h>

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {
namespace {

template <typename T>
void init_header(T *value) {
  std::memset(value, 0, sizeof(*value));
  value->struct_size = sizeof(*value);
  value->abi_version = GM_GPU_ABI_V2;
}

void require_canonical_words(const LittleEndianWords &words,
                             std::uint32_t maximum_words,
                             const char *name) {
  if (words.empty() || words.size() > maximum_words)
    throw std::invalid_argument(std::string(name) +
                                " has an invalid word count");
  if (words.size() > 1u && words.back() == 0u)
    throw std::invalid_argument(std::string(name) +
                                " is not canonically normalized");
}

void set_words(gm_gpu_words_v2 *destination,
               const LittleEndianWords &source,
               std::uint32_t maximum_words,
               const char *name) {
  require_canonical_words(source, maximum_words, name);
  init_header(destination);
  destination->word_count = static_cast<std::uint32_t>(source.size());
  for (std::size_t index = 0; index < source.size(); ++index)
    destination->words_le[index] = source[index];
}

LittleEndianWords export_words(mpz_srcptr value,
                               std::uint32_t maximum_words,
                               const char *name) {
  if (mpz_sgn(value) < 0)
    throw std::invalid_argument(std::string(name) + " is negative");
  LittleEndianWords result(
      static_cast<std::size_t>(maximum_words), 0u);
  std::size_t written = 0u;
  mpz_export(result.data(), &written, -1, sizeof(std::uint32_t), 0, 0,
             value);
  if (written == 0u) {
    result.resize(1u);
    return result;
  }
  if (written > maximum_words)
    throw std::invalid_argument(std::string(name) +
                                " exceeds the ABI word capacity");
  result.resize(written);
  return result;
}

void import_words(mpz_t destination, const LittleEndianWords &source) {
  mpz_import(destination, source.size(), -1, sizeof(std::uint32_t), 0, 0,
             source.data());
}

void import_hash(mpz_t destination, const GpuWork &work) {
  mpz_import(destination, work.header_hash_words_le.size(), -1,
             sizeof(std::uint32_t), 0, 0,
             work.header_hash_words_le.data());
}

void validate_work(const GpuWork &work, GpuMiningMode expected_mode) {
  if (work.mode != expected_mode)
    throw std::invalid_argument("GPU work mode does not match job builder");
  /* Zero is the CUDA cancellation sentinel, never a valid work epoch. */
  if (work.generation == 0u)
    throw std::invalid_argument("GPU work generation must be non-zero");
  if (work.shift < 14u || work.shift > GM_GPU_V2_MAX_SHIFT_BITS)
    throw std::invalid_argument("GPU work shift is outside ABI-v2 limits");
  if (work.target == 0u)
    throw std::invalid_argument("GPU work target must be non-zero");
  if (effective_search_target_q48(work) == 0u)
    throw std::invalid_argument("GPU work search target must be non-zero");
  /* make_gpu_work() requires exactly a 256-bit hash; retain that invariant */
  if ((work.header_hash_words_le[7] & UINT32_C(0x80000000)) == 0u)
    throw std::invalid_argument("GPU work hash is not canonical 256-bit");
}

void set_work(gm_gpu_work_id_v2 *destination,
              const GpuWork &work) {
  init_header(destination);
  destination->generation = work.generation;
  destination->device_index = work.device_index;
  destination->mode = work.mode == GpuMiningMode::kGpu
                          ? GM_GPU_MODE_INDEPENDENT
                          : GM_GPU_MODE_CRT;
  destination->shift = work.shift;
  destination->nonce = work.nonce;
  destination->exact_target = work.target;
  std::memcpy(destination->header_hash_words_le,
              work.header_hash_words_le.data(),
              sizeof(destination->header_hash_words_le));
}

void require_request(std::uint64_t client_round_id,
                     std::uint32_t candidate_budget) {
  if (client_round_id == 0u)
    throw std::invalid_argument("GPU job client_round_id must be non-zero");
  if (candidate_budget == 0u)
    throw std::invalid_argument("GPU job candidate budget must be non-zero");
}

void require_adder_in_shift(mpz_srcptr adder, std::uint16_t shift) {
  if (mpz_sgn(adder) < 0 || mpz_sizeinbase(adder, 2) > shift)
    throw std::invalid_argument(
        "GPU canonical adder is outside the active shift interval");
}

void set_zero_crt_geometry(gm_gpu_crt_geometry_v2 *geometry) {
  init_header(geometry);
}

void require_independent_job(const gm_gpu_job_v2 &job) {
  if (job.struct_size < sizeof(job) ||
      job.abi_version != GM_GPU_ABI_V2 ||
      job.work.struct_size < sizeof(job.work) ||
      job.work.abi_version != GM_GPU_ABI_V2 ||
      job.work.mode != GM_GPU_MODE_INDEPENDENT ||
      job.step.struct_size < sizeof(job.step) ||
      job.step.abi_version != GM_GPU_ABI_V2 ||
      job.step.word_count == 0u ||
      job.step.word_count > GM_GPU_V2_MAX_CANDIDATE_WORDS) {
    throw std::invalid_argument("invalid independent ABI-v2 job");
  }
}

}  // namespace

gm_gpu_job_v2 build_gpu_independent_job(
    const GpuWork &work,
    const GpuIndependentJobRequest &request) {
  validate_work(work, GpuMiningMode::kGpu);
  require_request(request.client_round_id, request.candidate_budget);
  require_canonical_words(request.canonical_adder,
                          GM_GPU_V2_MAX_ADDER_WORDS,
                          "GPU canonical adder");
  require_canonical_words(request.window_stride,
                          GM_GPU_V2_MAX_CANDIDATE_WORDS,
                          "GPU independent window stride");

  mpz_t hash;
  mpz_t base;
  mpz_t adder;
  mpz_t stride;
  mpz_init(hash);
  mpz_init(base);
  mpz_init(adder);
  mpz_init(stride);
  import_hash(hash, work);
  import_words(adder, request.canonical_adder);
  import_words(stride, request.window_stride);
  require_adder_in_shift(adder, work.shift);
  if (mpz_sgn(stride) <= 0) {
    mpz_clear(stride);
    mpz_clear(adder);
    mpz_clear(base);
    mpz_clear(hash);
    throw std::invalid_argument("GPU independent window stride must be positive");
  }
  mpz_mul_2exp(base, hash, work.shift);
  mpz_add(base, base, adder);

  gm_gpu_job_v2 job;
  init_header(&job);
  set_work(&job.work, work);
  job.client_round_id = request.client_round_id;
  job.dispatch_flags = request.cancellable
                           ? static_cast<std::uint32_t>(
                                 GM_GPU_JOB_CANCELLABLE)
                           : 0u;
  job.requested_candidate_budget = request.candidate_budget;
  job.search_target_q48 = work.search_target_q48;
  set_words(&job.base, export_words(base, GM_GPU_V2_MAX_CANDIDATE_WORDS,
                                    "GPU independent base"),
            GM_GPU_V2_MAX_CANDIDATE_WORDS, "GPU independent base");
  set_words(&job.step, request.window_stride,
            GM_GPU_V2_MAX_CANDIDATE_WORDS,
            "GPU independent window stride");
  set_words(&job.canonical_adder, request.canonical_adder,
            GM_GPU_V2_MAX_ADDER_WORDS, "GPU canonical adder");
  set_zero_crt_geometry(&job.crt_geometry);

  mpz_clear(stride);
  mpz_clear(adder);
  mpz_clear(base);
  mpz_clear(hash);
  return job;
}

gm_gpu_job_v2 build_gpu_crt_job(
    const GpuWork &work,
    const GpuCrtJobRequest &request) {
  validate_work(work, GpuMiningMode::kGpuCrt);
  require_request(request.client_round_id, request.candidate_budget);
  if (request.round.generation != work.generation ||
      request.round.device_index != work.device_index)
    throw std::invalid_argument("GPU CRT round has foreign work identity");
  if (request.round.scan_begin >= request.round.scan_end)
    throw std::invalid_argument("GPU CRT round is empty or reversed");
  if (request.round.scan_end - request.round.scan_begin >
      GM_GPU_V2_MAX_CRT_SCAN_SPAN) {
    throw std::invalid_argument(
        "GPU CRT scan span exceeds the executor's exact-range limit");
  }
  if (request.row_count == 0u ||
      request.row_count > GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH) {
    throw std::invalid_argument(
        "GPU CRT row count is outside the executor batch limit");
  }
  const bool row_batch = request.row_batch || request.row_count > 1u;
  if (request.accept_compact_crt_observations && !row_batch) {
    throw std::invalid_argument(
        "compact GPU CRT observations require the row-batch protocol");
  }
  if (request.accept_compact_crt_observations &&
      request.row_count > GM_GPU_V2_MAX_COMPACT_CRT_ROWS_PER_BATCH) {
    throw std::invalid_argument(
        "compact GPU CRT observations exceed their eight-bit row encoding");
  }
  if (request.accept_crt_empty_row_decisions && !row_batch) {
    throw std::invalid_argument(
        "GPU CRT empty-row decisions require the row-batch protocol");
  }
  if (request.accept_crt_frontier_candidates && !row_batch) {
    throw std::invalid_argument(
        "GPU CRT frontier candidates require the row-batch protocol");
  }
  if (request.accept_crt_certified_endpoint_pairs && !row_batch) {
    throw std::invalid_argument(
        "GPU CRT certified endpoint pairs require the row-batch protocol");
  }
  if (request.accept_crt_certified_endpoint_pairs &&
      (request.round.scan_begin + 1u >= request.round.scan_end ||
       ((request.round.scan_end - 1u - request.round.scan_begin) & 1u) !=
           0u)) {
    throw std::invalid_argument(
        "GPU CRT certified endpoints require a positive even gap");
  }
  if (request.accept_crt_frontier_candidates &&
      request.row_count > GM_GPU_V2_MAX_CRT_FRONTIER_ROWS_PER_BATCH) {
    throw std::invalid_argument(
        "GPU CRT frontier candidates exceed terminal bitmap storage");
  }
  const unsigned negotiated_formats =
      (request.accept_gmp630_prp_blockers ? 1u : 0u) +
      (request.accept_compact_crt_observations ? 1u : 0u) +
      (request.accept_crt_empty_row_decisions ? 1u : 0u) +
      (request.accept_crt_frontier_candidates ? 1u : 0u) +
      (request.accept_crt_certified_endpoint_pairs ? 1u : 0u);
  if (negotiated_formats > 1u) {
    throw std::invalid_argument(
        "GPU CRT result formats are mutually exclusive");
  }
  if (request.round.hazard_index >
      (std::numeric_limits<std::uint64_t>::max)() -
          (request.row_count - 1u)) {
    throw std::invalid_argument("GPU CRT row batch overflows hazard indices");
  }
  const std::uint64_t requested_positions =
      static_cast<std::uint64_t>(
          request.round.scan_end - request.round.scan_begin) *
      request.row_count;
  if (request.candidate_budget > requested_positions) {
    throw std::invalid_argument(
        "GPU CRT candidate budget exceeds the requested row batch");
  }
  require_canonical_words(request.crt_modulus,
                          GM_GPU_V2_MAX_CANDIDATE_WORDS,
                          "GPU CRT modulus");
  require_canonical_words(request.crt_offset,
                          GM_GPU_V2_MAX_CANDIDATE_WORDS,
                          "GPU CRT offset");

  mpz_t hash;
  mpz_t shifted_hash;
  mpz_t modulus;
  mpz_t offset;
  mpz_t quotient;
  mpz_t base;
  mpz_t adder;
  mpz_t start;
  mpz_t hazard;
  mpz_t last_start;
  mpz_t interval_end;
  mpz_t shift_limit;
  mpz_init(hash);
  mpz_init(shifted_hash);
  mpz_init(modulus);
  mpz_init(offset);
  mpz_init(quotient);
  mpz_init(base);
  mpz_init(adder);
  mpz_init(start);
  mpz_init(hazard);
  mpz_init(last_start);
  mpz_init(interval_end);
  mpz_init(shift_limit);
  import_hash(hash, work);
  mpz_mul_2exp(shifted_hash, hash, work.shift);
  import_words(modulus, request.crt_modulus);
  import_words(offset, request.crt_offset);
  if (mpz_sgn(modulus) <= 0 || mpz_even_p(modulus) == 0 ||
      mpz_sgn(offset) < 0 ||
      mpz_cmp(offset, modulus) >= 0 || mpz_odd_p(offset) != 0) {
    mpz_clear(shift_limit); mpz_clear(interval_end); mpz_clear(last_start);
    mpz_clear(hazard); mpz_clear(start); mpz_clear(adder); mpz_clear(base);
    mpz_clear(quotient); mpz_clear(offset); mpz_clear(modulus);
    mpz_clear(shifted_hash); mpz_clear(hash);
    throw std::invalid_argument(
        "GPU CRT modulus/offset is not a normalized even geometry");
  }
  /* B = (floor(R/P) + 1) * P + O, exactly as ABI-v2 defines it. */
  mpz_fdiv_q(quotient, shifted_hash, modulus);
  mpz_add_ui(quotient, quotient, 1u);
  mpz_mul(base, quotient, modulus);
  mpz_add(base, base, offset);
  mpz_sub(adder, base, shifted_hash);
  require_adder_in_shift(adder, work.shift);
  mpz_import(hazard, 1u, -1, sizeof(request.round.hazard_index), 0, 0,
             &request.round.hazard_index);
  mpz_mul(start, modulus, hazard);
  mpz_add(start, start, base);
  mpz_set(last_start, start);
  mpz_addmul_ui(last_start, modulus, request.row_count - 1u);
  mpz_set(interval_end, last_start);
  mpz_add_ui(interval_end, interval_end, request.round.scan_end);
  mpz_set_ui(shift_limit, 1u);
  mpz_mul_2exp(shift_limit, shift_limit, work.shift);
  mpz_add(shift_limit, shift_limit, shifted_hash);
  if (mpz_cmp(interval_end, shift_limit) > 0) {
    mpz_clear(shift_limit); mpz_clear(interval_end); mpz_clear(last_start);
    mpz_clear(hazard); mpz_clear(start); mpz_clear(adder); mpz_clear(base);
    mpz_clear(quotient); mpz_clear(offset); mpz_clear(modulus);
    mpz_clear(shifted_hash); mpz_clear(hash);
    throw std::invalid_argument(
        "GPU CRT row batch exceeds the active shift interval");
  }

  gm_gpu_job_v2 job;
  init_header(&job);
  set_work(&job.work, work);
  job.client_round_id = request.client_round_id;
  job.dispatch_flags =
      static_cast<std::uint32_t>(GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM) |
      (request.accept_gmp630_prp_blockers
           ? static_cast<std::uint32_t>(
                 GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS)
           : 0u) |
      (request.accept_compact_crt_observations
           ? static_cast<std::uint32_t>(
                 GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS)
           : 0u) |
      (request.accept_crt_empty_row_decisions
           ? static_cast<std::uint32_t>(
                 GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS)
            : 0u) |
      (request.accept_crt_frontier_candidates
           ? static_cast<std::uint32_t>(
                 GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES)
           : 0u) |
      (request.accept_crt_certified_endpoint_pairs
           ? static_cast<std::uint32_t>(
                 GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS)
           : 0u) |
      (request.cancellable
           ? static_cast<std::uint32_t>(GM_GPU_JOB_CANCELLABLE)
           : 0u);
  job.requested_candidate_budget = request.candidate_budget;
  job.search_target_q48 = work.search_target_q48;
  set_words(&job.base, export_words(base, GM_GPU_V2_MAX_CANDIDATE_WORDS,
                                    "GPU CRT base"),
            GM_GPU_V2_MAX_CANDIDATE_WORDS, "GPU CRT base");
  set_words(&job.step, request.crt_modulus,
            GM_GPU_V2_MAX_CANDIDATE_WORDS, "GPU CRT step");
  set_words(&job.canonical_adder,
            export_words(adder, GM_GPU_V2_MAX_ADDER_WORDS,
                         "GPU CRT canonical adder"),
            GM_GPU_V2_MAX_ADDER_WORDS, "GPU CRT canonical adder");
  init_header(&job.crt_geometry);
  job.crt_geometry.generation = work.generation;
  job.crt_geometry.device_index = work.device_index;
  job.crt_geometry.nonce = work.nonce;
  if (row_batch) {
    job.crt_geometry.geometry_flags =
        GM_GPU_CRT_GEOMETRY_ROW_BATCH |
        GM_GPU_CRT_GEOMETRY_ENCODE_ROW_COUNT(request.row_count);
  }
  job.crt_geometry.hazard_index = request.round.hazard_index;
  job.crt_geometry.client_round_id = request.client_round_id;
  job.crt_geometry.scan_begin = request.round.scan_begin;
  job.crt_geometry.scan_end = request.round.scan_end;
  job.crt_geometry.resume_cursor = request.round.scan_begin;
  job.crt_geometry.candidate_budget = request.candidate_budget;
  set_words(&job.crt_geometry.start,
            export_words(start, GM_GPU_V2_MAX_CANDIDATE_WORDS,
                         "GPU CRT row start"),
            GM_GPU_V2_MAX_CANDIDATE_WORDS, "GPU CRT row start");
  set_words(&job.crt_geometry.step, request.crt_modulus,
            GM_GPU_V2_MAX_CANDIDATE_WORDS, "GPU CRT geometry step");
  set_words(&job.crt_geometry.crt_modulus, request.crt_modulus,
            GM_GPU_V2_MAX_CANDIDATE_WORDS, "GPU CRT modulus");
  set_words(&job.crt_geometry.crt_offset, request.crt_offset,
            GM_GPU_V2_MAX_CANDIDATE_WORDS, "GPU CRT offset");

  mpz_clear(shift_limit); mpz_clear(interval_end); mpz_clear(last_start);
  mpz_clear(hazard); mpz_clear(start); mpz_clear(adder); mpz_clear(base);
  mpz_clear(quotient); mpz_clear(offset); mpz_clear(modulus);
  mpz_clear(shifted_hash); mpz_clear(hash);
  return job;
}

void validate_gpu_independent_descriptor(
    const gm_gpu_job_v2 &job,
    const GpuPipelineCandidateDescriptor &descriptor) {
  require_independent_job(job);
  LittleEndianWords step(job.step.words_le,
                          job.step.words_le + job.step.word_count);
  mpz_t stride;
  mpz_init(stride);
  import_words(stride, step);
  const bool in_range = mpz_cmp_ui(stride, descriptor.offset) > 0;
  mpz_clear(stride);
  if (!in_range)
    throw std::invalid_argument(
        "GPU independent descriptor offset exceeds job window stride");
}

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer
