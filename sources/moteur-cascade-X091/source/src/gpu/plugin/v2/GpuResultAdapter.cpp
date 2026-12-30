#include "GpuResultAdapter.h"

#include <gmp.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {
namespace {

template <typename T>
void require_header(const T &value, const char *name) {
  if (value.struct_size < sizeof(T) ||
      value.abi_version != GM_GPU_ABI_V2) {
    throw std::invalid_argument(
        std::string(name) + " has an invalid ABI header");
  }
}

bool all_zero(const void *data, std::size_t size) {
  const unsigned char *bytes =
      static_cast<const unsigned char *>(data);
  for (std::size_t index = 0; index < size; ++index) {
    if (bytes[index] != 0u)
      return false;
  }
  return true;
}

bool is_crt_row_batch(const gm_gpu_job_v2 &job) {
  return (job.crt_geometry.geometry_flags &
          GM_GPU_CRT_GEOMETRY_ROW_BATCH) != 0u;
}

std::uint32_t crt_row_count(const gm_gpu_job_v2 &job) {
  if (!is_crt_row_batch(job))
    return 1u;
  return GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(
      job.crt_geometry.geometry_flags);
}

void require_words(
    const gm_gpu_words_v2 &words,
    std::uint32_t maximum_words,
    bool allow_empty,
    const char *name) {
  require_header(words, name);
  if (words.reserved0 != 0u ||
      words.word_count > maximum_words ||
      (!allow_empty && words.word_count == 0u)) {
    throw std::invalid_argument(
        std::string(name) + " has an invalid word count");
  }
  if (words.word_count != 0u &&
      words.words_le[words.word_count - 1u] == 0u &&
      words.word_count != 1u) {
    throw std::invalid_argument(
        std::string(name) + " is not canonically normalized");
  }
  for (std::uint32_t index = words.word_count;
       index < GM_GPU_V2_MAX_CANDIDATE_WORDS;
       ++index) {
    if (words.words_le[index] != 0u) {
      throw std::invalid_argument(
          std::string(name) + " hides data beyond word_count");
    }
  }
}

void require_authoritative_work(const GpuWork &work) {
  if (work.generation == 0u ||
      (work.mode != GpuMiningMode::kGpu &&
       work.mode != GpuMiningMode::kGpuCrt) ||
      work.shift < 14u ||
      work.shift > GM_GPU_V2_MAX_SHIFT_BITS ||
      work.target == 0u ||
      (work.header_hash_words_le[7] & UINT32_C(0x80000000)) == 0u) {
    throw std::invalid_argument(
        "GPU active work violates the ABI-v2 consensus identity contract");
  }
}

LittleEndianWords copy_words(
    const gm_gpu_words_v2 &words) {
  return LittleEndianWords(
      words.words_le,
      words.words_le + words.word_count);
}

LittleEndianWords export_words(mpz_srcptr value) {
  LittleEndianWords words(
      GM_GPU_V2_MAX_CANDIDATE_WORDS, 0u);
  std::size_t written = 0u;
  mpz_export(words.data(),
             &written,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             value);
  if (written == 0u)
    written = 1u;
  if (written > GM_GPU_V2_MAX_CANDIDATE_WORDS)
    throw std::invalid_argument(
        "reconstructed CRT blocker exceeds the ABI integer capacity");
  words.resize(written);
  return words;
}

std::uint32_t load_compact_crt_word(
    const gm_gpu_result_v2 &result,
    std::uint32_t index) {
  const unsigned char *payload =
      reinterpret_cast<const unsigned char *>(result.candidates);
  const std::size_t byte_offset =
      static_cast<std::size_t>(index) * sizeof(std::uint32_t);
  return static_cast<std::uint32_t>(payload[byte_offset]) |
         (static_cast<std::uint32_t>(payload[byte_offset + 1u]) << 8u) |
         (static_cast<std::uint32_t>(payload[byte_offset + 2u]) << 16u) |
         (static_cast<std::uint32_t>(payload[byte_offset + 3u]) << 24u);
}

std::uint32_t load_frontier_empty_row_word(
    const gm_gpu_result_v2 &result,
    std::uint32_t index) {
  const unsigned char *payload =
      reinterpret_cast<const unsigned char *>(
          result.blocker_count > GM_GPU_V2_MAX_RECORDS_PER_RESULT
              ? static_cast<const void *>(result.candidates)
              : static_cast<const void *>(result.blockers));
  const std::size_t byte_offset =
      static_cast<std::size_t>(index) * sizeof(std::uint32_t);
  return static_cast<std::uint32_t>(payload[byte_offset]) |
         (static_cast<std::uint32_t>(payload[byte_offset + 1u]) << 8u) |
         (static_cast<std::uint32_t>(payload[byte_offset + 2u]) << 16u) |
         (static_cast<std::uint32_t>(payload[byte_offset + 3u]) << 24u);
}

void import_words(mpz_t output,
                  const gm_gpu_words_v2 &words) {
  mpz_import(output,
             words.word_count,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             words.words_le);
}

void import_hash(
    mpz_t output,
    const std::uint32_t hash_words[8]) {
  mpz_import(output,
             8u,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             hash_words);
}

bool same_work(const gm_gpu_work_id_v2 &wire,
               const GpuWork &work) {
  const std::uint32_t expected_mode =
      work.mode == GpuMiningMode::kGpu
          ? GM_GPU_MODE_INDEPENDENT
          : GM_GPU_MODE_CRT;
  return wire.generation == work.generation &&
         wire.device_index == work.device_index &&
         wire.mode == expected_mode &&
         wire.shift == work.shift &&
         wire.nonce == work.nonce &&
         wire.exact_target == work.target &&
         std::memcmp(
             wire.header_hash_words_le,
             work.header_hash_words_le.data(),
             sizeof(wire.header_hash_words_le)) == 0;
}

bool same_wire_work(const gm_gpu_work_id_v2 &left,
                    const gm_gpu_work_id_v2 &right) {
  return std::memcmp(&left, &right, sizeof(left)) == 0;
}

void require_equal_mpz(mpz_srcptr left,
                       mpz_srcptr right,
                       const char *message) {
  if (mpz_cmp(left, right) != 0)
    throw std::invalid_argument(message);
}

void reconstruct_progression_value(
    mpz_t output,
    const gm_gpu_job_v2 &job,
    std::uint64_t hazard_index,
    std::uint32_t offset) {
  mpz_t step;
  mpz_t hazard;
  mpz_init(step);
  mpz_init(hazard);
  import_words(output, job.base);
  import_words(step, job.step);
  mpz_import(hazard,
             1u,
             -1,
             sizeof(hazard_index),
             0,
             0,
             &hazard_index);
  mpz_addmul(output, step, hazard);
  mpz_add_ui(output, output, offset);
  mpz_clear(hazard);
  mpz_clear(step);
}

void require_exact_candidate_record(
    const gm_gpu_candidate_record_v2 &record,
    const gm_gpu_job_v2 &job,
    std::uint32_t expected_candidate_index) {
  require_header(record, "candidate record");
  require_words(record.adder,
                GM_GPU_V2_MAX_ADDER_WORDS,
                false,
                "candidate adder");
  require_words(record.candidate,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "candidate integer");
  if (record.generation != job.work.generation ||
      record.device_index != job.work.device_index ||
      record.mode != job.work.mode ||
      record.shift != job.work.shift ||
      record.nonce != job.work.nonce ||
      record.client_round_id != job.client_round_id ||
      record.candidate_index != expected_candidate_index) {
    throw std::invalid_argument(
        "candidate record has foreign work identity");
  }
  if (job.work.mode == GM_GPU_MODE_INDEPENDENT) {
    mpz_t stride;
    mpz_init(stride);
    import_words(stride, job.step);
    const bool offset_in_window =
        mpz_cmp_ui(stride, record.candidate_offset) > 0;
    mpz_clear(stride);
    if (!offset_in_window)
      throw std::invalid_argument(
          "independent candidate offset exceeds its window stride");
  }

  mpz_t wire_candidate;
  mpz_t progression_candidate;
  mpz_t wire_adder;
  mpz_t expected_adder;
  mpz_t shifted_hash;
  mpz_init(wire_candidate);
  mpz_init(progression_candidate);
  mpz_init(wire_adder);
  mpz_init(expected_adder);
  mpz_init(shifted_hash);
  import_words(wire_candidate, record.candidate);
  import_words(wire_adder, record.adder);
  reconstruct_progression_value(
      progression_candidate,
      job,
      record.hazard_index,
      record.candidate_offset);
  import_hash(shifted_hash, job.work.header_hash_words_le);
  mpz_mul_2exp(shifted_hash, shifted_hash, job.work.shift);
  mpz_sub(expected_adder, progression_candidate, shifted_hash);
  if (mpz_sgn(expected_adder) < 0 ||
      mpz_sizeinbase(expected_adder, 2) > job.work.shift) {
    mpz_clear(shifted_hash);
    mpz_clear(expected_adder);
    mpz_clear(wire_adder);
    mpz_clear(progression_candidate);
    mpz_clear(wire_candidate);
    throw std::invalid_argument(
        "candidate lies outside the active shift interval");
  }
  require_equal_mpz(
      wire_candidate,
      progression_candidate,
      "candidate record does not match base + hazard*step + offset");
  require_equal_mpz(
      wire_adder,
      expected_adder,
      "candidate adder does not match candidate - hash<<shift");
  mpz_clear(shifted_hash);
  mpz_clear(expected_adder);
  mpz_clear(wire_adder);
  mpz_clear(progression_candidate);
  mpz_clear(wire_candidate);
}

void require_exact_blocker_record(
    const gm_gpu_blocker_record_v2 &record,
    const gm_gpu_job_v2 &job,
    const gm_gpu_result_v2 &result,
    std::uint32_t chunk_begin) {
  require_header(record, "CRT blocker record");
  require_words(record.blocker,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "CRT blocker integer");
  const std::uint32_t rows = crt_row_count(job);
  const std::uint64_t first_hazard =
      job.crt_geometry.hazard_index;
  const bool hazard_in_batch =
      record.hazard_index >= first_hazard &&
      record.hazard_index - first_hazard < rows;
  const std::uint32_t lower_offset =
      is_crt_row_batch(job)
          ? job.crt_geometry.scan_begin : chunk_begin;
  if (record.generation != job.work.generation ||
      record.device_index != job.work.device_index ||
      record.mode != GM_GPU_MODE_CRT ||
      record.shift != job.work.shift ||
      record.nonce != job.work.nonce ||
      !hazard_in_batch ||
      record.client_round_id != job.client_round_id ||
      record.scan_begin != result.scan_begin ||
      record.tested_end != result.tested_end ||
      record.resume_cursor != result.resume_cursor ||
      record.blocker_offset < lower_offset ||
      record.blocker_offset >= result.tested_end) {
    throw std::invalid_argument(
        "CRT blocker record has foreign or impossible geometry");
  }

  mpz_t wire_blocker;
  mpz_t expected_blocker;
  mpz_init(wire_blocker);
  mpz_init(expected_blocker);
  import_words(wire_blocker, record.blocker);
  reconstruct_progression_value(
      expected_blocker,
      job,
      record.hazard_index,
      record.blocker_offset);
  require_equal_mpz(
      wire_blocker,
      expected_blocker,
      "CRT blocker does not match base + hazard*step + offset");
  mpz_clear(expected_blocker);
  mpz_clear(wire_blocker);
}

}  // namespace

GpuResultAdapter::GpuResultAdapter(
    GpuPipelineBridge *bridge,
    bool synthetic_plugin,
    bool allow_synthetic_plugin)
    : bridge_(bridge),
      synthetic_plugin_(synthetic_plugin),
      allow_synthetic_plugin_(allow_synthetic_plugin),
      has_work_(false),
      has_job_(false),
      work_(),
      job_(),
      expected_chunk_sequence_(0u),
      next_candidate_index_(0u),
      previous_tested_end_(0u),
      previous_blocker_hazard_(0u),
      previous_blocker_offset_(0u),
      have_previous_blocker_(false),
      have_result_prp_mode_(false),
      result_prp_mode_(false),
      have_result_compact_mode_(false),
      result_compact_mode_(false),
      have_result_empty_row_mode_(false),
      result_empty_row_mode_(false),
      have_result_frontier_mode_(false),
      result_frontier_mode_(false),
      have_result_endpoint_pair_mode_(false),
      result_endpoint_pair_mode_(false),
      previous_candidate_hazard_(0u),
      previous_candidate_offset_(0u),
      have_previous_candidate_(false),
      empty_row_words_(),
      endpoint_pair_words_(),
      candidates_(),
      crt_candidates_(),
      blockers_(),
      has_completed_crt_row_batch_(false),
      completed_crt_row_batch_() {
  if (bridge_ == NULL)
    throw std::invalid_argument(
        "GPU result adapter requires a pipeline bridge");
  if (synthetic_plugin_ && !allow_synthetic_plugin_)
    throw std::invalid_argument(
        "synthetic GPU executor is forbidden in production");
}

void GpuResultAdapter::activate_work(
    const GpuWork &work,
    bool activate_bridge) {
  if (has_job_ || has_completed_crt_row_batch_)
    throw std::logic_error(
        "cannot replace GPU work with an active or unconsumed result stream");
  require_authoritative_work(work);
  work_ = work;
  if (activate_bridge)
    bridge_->activate_work(work);
  has_work_ = true;
}

void GpuResultAdapter::validate_job(
    const gm_gpu_job_v2 &job) const {
  if (!has_work_)
    throw std::logic_error("GPU adapter has no active work");
  require_header(job, "GPU job");
  require_header(job.work, "GPU job work");
  if (!same_work(job.work, work_) ||
      job.work.work_flags != 0u || job.work.reserved0 != 0u ||
      job.search_target_q48 != work_.search_target_q48)
    throw std::invalid_argument(
        "GPU job does not match the authoritative work");
  if (job.client_round_id == 0u)
    throw std::invalid_argument("GPU client_round_id must be non-zero");
  if (job.requested_candidate_budget == 0u)
    throw std::invalid_argument(
        "GPU candidate budget must be non-zero");
  const std::uint32_t known_job_flags =
      GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM |
      GM_GPU_JOB_CANCELLABLE |
      GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS |
      GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS |
      GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS |
      GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES |
      GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS;
  if ((job.dispatch_flags & ~known_job_flags) != 0u)
    throw std::invalid_argument("GPU job has unknown dispatch flags");
  require_words(job.base,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "GPU job base");
  require_words(job.step,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "GPU job step");
  require_words(job.canonical_adder,
                GM_GPU_V2_MAX_ADDER_WORDS,
                false,
                "GPU canonical adder");
  require_header(job.crt_geometry, "GPU CRT geometry");

  mpz_t shifted_hash;
  mpz_t base;
  mpz_t step;
  mpz_t canonical_adder;
  mpz_t expected_base;
  mpz_init(shifted_hash);
  mpz_init(base);
  mpz_init(step);
  mpz_init(canonical_adder);
  mpz_init(expected_base);
  import_hash(shifted_hash, job.work.header_hash_words_le);
  mpz_mul_2exp(
      shifted_hash, shifted_hash, job.work.shift);
  import_words(base, job.base);
  import_words(step, job.step);
  import_words(canonical_adder, job.canonical_adder);
  mpz_add(expected_base, shifted_hash, canonical_adder);
  const bool common_geometry_valid =
      mpz_sgn(step) > 0 &&
      mpz_sizeinbase(canonical_adder, 2) <= job.work.shift &&
      mpz_cmp(base, expected_base) == 0;
  mpz_clear(expected_base);
  mpz_clear(canonical_adder);
  if (!common_geometry_valid) {
    mpz_clear(step);
    mpz_clear(base);
    mpz_clear(shifted_hash);
    throw std::invalid_argument(
        "GPU job violates base=hash<<shift+canonical_adder "
        "or has a zero stride");
  }

  if (job.work.mode == GM_GPU_MODE_INDEPENDENT) {
    if ((job.dispatch_flags &
         (GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM |
           GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS |
           GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS |
           GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS |
           GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES |
           GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS)) != 0u) {
      throw std::invalid_argument(
          "independent GPU job requests a CRT blocker stream");
    }
    const unsigned char *geometry_data =
        reinterpret_cast<const unsigned char *>(
            &job.crt_geometry) +
        offsetof(gm_gpu_crt_geometry_v2, generation);
    const std::size_t geometry_data_size =
        sizeof(job.crt_geometry) -
        offsetof(gm_gpu_crt_geometry_v2, generation);
    if (!all_zero(geometry_data, geometry_data_size))
      throw std::invalid_argument(
          "independent GPU job carries CRT geometry");
    mpz_clear(step);
    mpz_clear(base);
    mpz_clear(shifted_hash);
    return;
  }

  if (job.work.mode != GM_GPU_MODE_CRT) {
    mpz_clear(step);
    mpz_clear(base);
    mpz_clear(shifted_hash);
    throw std::invalid_argument("GPU job mode is invalid");
  }
  if ((job.dispatch_flags &
       GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM) == 0u) {
    throw std::invalid_argument(
        "GPU-CRT job does not require a complete result stream");
  }
  const gm_gpu_crt_geometry_v2 &geometry =
      job.crt_geometry;
  const bool row_batch = is_crt_row_batch(job);
  const bool compact_observations =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS) != 0u;
  const bool gmp630_observations =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS) != 0u;
  const bool empty_row_decisions =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) != 0u;
  const bool frontier_candidates =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES) != 0u;
  const bool certified_endpoint_pairs =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u;
  const unsigned negotiated_formats =
      (compact_observations ? 1u : 0u) +
      (gmp630_observations ? 1u : 0u) +
      (empty_row_decisions ? 1u : 0u) +
      (frontier_candidates ? 1u : 0u) +
      (certified_endpoint_pairs ? 1u : 0u);
  if ((compact_observations || empty_row_decisions || frontier_candidates ||
       certified_endpoint_pairs) &&
      !row_batch) {
    throw std::invalid_argument(
        "GPU-CRT compact results require the row-batch protocol");
  }
  if (negotiated_formats > 1u) {
    throw std::invalid_argument(
        "GPU-CRT result formats are mutually exclusive");
  }
  const std::uint32_t rows = crt_row_count(job);
  if (frontier_candidates &&
      rows > GM_GPU_V2_MAX_CRT_FRONTIER_ROWS_PER_BATCH) {
    throw std::invalid_argument(
        "GPU-CRT frontier row batch exceeds terminal bitmap storage");
  }
  if (certified_endpoint_pairs &&
      (geometry.scan_begin + 1u >= geometry.scan_end ||
       ((geometry.scan_end - 1u - geometry.scan_begin) & 1u) != 0u)) {
    throw std::invalid_argument(
        "GPU-CRT certified endpoint-pair geometry is invalid");
  }
  const std::uint32_t unknown_geometry_flags =
      geometry.geometry_flags &
      ~GM_GPU_CRT_GEOMETRY_KNOWN_MASK;
  const bool row_encoding_valid =
      row_batch
          ? rows >= 1u &&
                rows <= GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH
          : rows == 1u && geometry.geometry_flags == 0u;
  const std::uint64_t row_positions =
      static_cast<std::uint64_t>(
          geometry.scan_end - geometry.scan_begin) * rows;
  if (geometry.generation != job.work.generation ||
      geometry.device_index != job.work.device_index ||
      geometry.nonce != job.work.nonce ||
      unknown_geometry_flags != 0u ||
      !row_encoding_valid ||
      geometry.reserved0 != 0u ||
      geometry.client_round_id != job.client_round_id ||
      geometry.scan_begin >= geometry.scan_end ||
      geometry.scan_end - geometry.scan_begin >
          GM_GPU_V2_MAX_CRT_SCAN_SPAN ||
      geometry.resume_cursor != geometry.scan_begin ||
      geometry.candidate_budget == 0u ||
      geometry.candidate_budget != job.requested_candidate_budget ||
      geometry.candidate_budget > row_positions ||
      geometry.hazard_index >
          (std::numeric_limits<std::uint64_t>::max)() - (rows - 1u)) {
    throw std::invalid_argument(
        "GPU-CRT job geometry is inconsistent");
  }
  require_words(geometry.start,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "GPU-CRT START");
  require_words(geometry.step,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "GPU-CRT step");
  require_words(geometry.crt_modulus,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "GPU-CRT modulus");
  require_words(geometry.crt_offset,
                GM_GPU_V2_MAX_CANDIDATE_WORDS,
                false,
                "GPU-CRT offset");

  mpz_t start;
  mpz_t geometry_step;
  mpz_t modulus;
  mpz_t offset;
  mpz_t expected_start;
  mpz_t expected_crt_base;
  mpz_t quotient;
  mpz_t hazard;
  mpz_t last_start;
  mpz_t shift_limit;
  mpz_init(start);
  mpz_init(geometry_step);
  mpz_init(modulus);
  mpz_init(offset);
  mpz_init(expected_start);
  mpz_init(expected_crt_base);
  mpz_init(quotient);
  mpz_init(hazard);
  mpz_init(last_start);
  mpz_init(shift_limit);
  import_words(start, geometry.start);
  import_words(geometry_step, geometry.step);
  import_words(modulus, geometry.crt_modulus);
  import_words(offset, geometry.crt_offset);
  mpz_import(hazard,
             1u,
             -1,
             sizeof(geometry.hazard_index),
             0,
             0,
             &geometry.hazard_index);

  bool crt_geometry_valid =
      mpz_sgn(modulus) > 0 &&
      mpz_even_p(modulus) != 0 &&
      mpz_cmp(offset, modulus) < 0 &&
      mpz_even_p(offset) != 0 &&
      mpz_cmp(step, modulus) == 0 &&
      mpz_cmp(geometry_step, modulus) == 0;
  if (crt_geometry_valid) {
    mpz_fdiv_q(quotient, shifted_hash, modulus);
    mpz_add_ui(quotient, quotient, 1u);
    mpz_mul(expected_crt_base, quotient, modulus);
    mpz_add(expected_crt_base, expected_crt_base, offset);
    crt_geometry_valid =
        mpz_cmp(base, expected_crt_base) == 0;
  }
  if (crt_geometry_valid) {
    mpz_set(expected_start, base);
    mpz_addmul(expected_start, modulus, hazard);
    crt_geometry_valid =
        mpz_cmp(start, expected_start) == 0;
  }
  if (crt_geometry_valid) {
    mpz_set(last_start, start);
    mpz_addmul_ui(last_start, modulus, rows - 1u);
    mpz_add_ui(last_start, last_start, geometry.scan_end);
    mpz_set_ui(shift_limit, 1u);
    mpz_mul_2exp(shift_limit, shift_limit, job.work.shift);
    mpz_add(shift_limit, shift_limit, shifted_hash);
    crt_geometry_valid = mpz_cmp(last_start, shift_limit) <= 0;
  }
  mpz_clear(shift_limit);
  mpz_clear(last_start);
  mpz_clear(hazard);
  mpz_clear(quotient);
  mpz_clear(expected_crt_base);
  mpz_clear(expected_start);
  mpz_clear(offset);
  mpz_clear(modulus);
  mpz_clear(geometry_step);
  mpz_clear(start);
  mpz_clear(step);
  mpz_clear(base);
  mpz_clear(shifted_hash);
  if (!crt_geometry_valid) {
    throw std::invalid_argument(
        "GPU-CRT job violates the canonical primorial lattice");
  }
}

void GpuResultAdapter::register_submitted_job(
    const gm_gpu_job_v2 &job) {
  if (has_job_ || has_completed_crt_row_batch_)
    throw std::logic_error(
        "GPU adapter already has an active or unconsumed result stream");
  validate_job(job);
  job_ = job;
  has_job_ = true;
  expected_chunk_sequence_ = 0u;
  next_candidate_index_ = 0u;
  previous_tested_end_ =
      job.work.mode == GM_GPU_MODE_CRT
          ? job.crt_geometry.scan_begin
          : 0u;
  previous_blocker_hazard_ = 0u;
  previous_blocker_offset_ = 0u;
  have_previous_blocker_ = false;
  have_result_prp_mode_ = false;
  result_prp_mode_ = false;
  have_result_compact_mode_ = false;
  result_compact_mode_ = false;
  have_result_empty_row_mode_ = false;
  result_empty_row_mode_ = false;
  have_result_frontier_mode_ = false;
  result_frontier_mode_ = false;
  have_result_endpoint_pair_mode_ = false;
  result_endpoint_pair_mode_ = false;
  previous_candidate_hazard_ = 0u;
  previous_candidate_offset_ = 0u;
  have_previous_candidate_ = false;
  empty_row_words_.clear();
  endpoint_pair_words_.clear();
  candidates_.clear();
  crt_candidates_.clear();
  blockers_.clear();
}

void GpuResultAdapter::validate_result_envelope(
    const gm_gpu_result_v2 &result) const {
  if (!has_job_)
    throw std::logic_error(
        "GPU result arrived without an active job");
  require_header(result, "GPU result");
  require_header(result.work, "GPU result work");
  const std::uint64_t expected_hazard =
      job_.work.mode == GM_GPU_MODE_CRT
          ? job_.crt_geometry.hazard_index
          : 0u;
  if (!same_wire_work(result.work, job_.work) ||
      result.client_round_id != job_.client_round_id ||
      result.hazard_index != expected_hazard) {
    std::string mismatches;
#define GM_IDENTITY_MISMATCH(field, label)                         \
    do {                                                              \
      if (result.work.field != job_.work.field) {                     \
        if (!mismatches.empty())                                      \
          mismatches += ',';                                          \
        mismatches += label;                                          \
      }                                                               \
    } while (false)
    GM_IDENTITY_MISMATCH(generation, "generation");
    GM_IDENTITY_MISMATCH(device_index, "device");
    GM_IDENTITY_MISMATCH(mode, "mode");
    GM_IDENTITY_MISMATCH(shift, "shift");
    GM_IDENTITY_MISMATCH(nonce, "nonce");
    GM_IDENTITY_MISMATCH(exact_target, "target");
    GM_IDENTITY_MISMATCH(work_flags, "work_flags");
    GM_IDENTITY_MISMATCH(reserved0, "work_reserved");
#undef GM_IDENTITY_MISMATCH
    if (std::memcmp(result.work.header_hash_words_le,
                    job_.work.header_hash_words_le,
                    sizeof(result.work.header_hash_words_le)) != 0) {
      if (!mismatches.empty())
        mismatches += ',';
      mismatches += "header_hash";
    }
    if (result.client_round_id != job_.client_round_id) {
      if (!mismatches.empty())
        mismatches += ',';
      mismatches += "round";
    }
    if (result.hazard_index != expected_hazard) {
      if (!mismatches.empty())
        mismatches += ',';
      mismatches += "hazard";
    }
    throw std::invalid_argument(
        "GPU result identity mismatch [" + mismatches +
        "]: expected generation=" +
        std::to_string(job_.work.generation) + " round=" +
        std::to_string(job_.client_round_id) + " hazard=" +
        std::to_string(expected_hazard) + " nonce=" +
        std::to_string(job_.work.nonce) + "; received generation=" +
        std::to_string(result.work.generation) + " round=" +
        std::to_string(result.client_round_id) + " hazard=" +
        std::to_string(result.hazard_index) + " nonce=" +
        std::to_string(result.work.nonce));
  }
  if (result.chunk_sequence != expected_chunk_sequence_) {
    throw std::invalid_argument(
        "GPU result chunk sequence gap: expected " +
        std::to_string(expected_chunk_sequence_) + " but received " +
        std::to_string(result.chunk_sequence));
  }
  if (result.reserved0 != 0u)
    throw std::invalid_argument("GPU result has non-zero reserved bytes");
  if (result.result_kind != GM_GPU_RESULT_OBSERVATIONS &&
      result.result_kind != GM_GPU_RESULT_ROUND_COMPLETE &&
      result.result_kind != GM_GPU_RESULT_CANCELLED &&
      result.result_kind != GM_GPU_RESULT_STALE &&
      result.result_kind != GM_GPU_RESULT_BACKEND_ERROR) {
    throw std::invalid_argument("GPU result has an unknown result kind");
  }
  const bool more =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_MORE) != 0u;
  const bool terminal =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_TERMINAL) != 0u;
  if (more == terminal)
    throw std::invalid_argument(
        "GPU result must set exactly one of MORE or TERMINAL");
  const bool test_only =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_TEST_ONLY) != 0u;
  if (test_only != synthetic_plugin_ ||
      (test_only && !allow_synthetic_plugin_)) {
    throw std::invalid_argument(
        "GPU result synthetic marker violates host policy");
  }
  const std::uint32_t known_result_flags =
      GM_GPU_RESULT_FLAG_OUTPUT_FULL |
      GM_GPU_RESULT_FLAG_TEST_ONLY |
      GM_GPU_RESULT_FLAG_CANCELLED |
      GM_GPU_RESULT_FLAG_MORE |
      GM_GPU_RESULT_FLAG_TERMINAL |
      GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED |
      GM_GPU_RESULT_FLAG_COMPACT_CRT_OBSERVATIONS |
      GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS |
      GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES |
      GM_GPU_RESULT_FLAG_CRT_CERTIFIED_ENDPOINT_PAIRS;
  if ((result.result_flags & ~known_result_flags) != 0u)
    throw std::invalid_argument("GPU result has unknown flags");
  const bool gmp630_prp_validated =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED) != 0u;
  const bool compact_observations =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_COMPACT_CRT_OBSERVATIONS) != 0u;
  const bool compact_negotiated =
      (job_.dispatch_flags &
       GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS) != 0u;
  const bool empty_row_decisions =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS) != 0u;
  const bool empty_row_negotiated =
      (job_.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) != 0u;
  const bool frontier_candidates =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES) != 0u;
  const bool frontier_negotiated =
      (job_.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES) != 0u;
  const bool certified_endpoint_pairs =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u;
  const bool certified_endpoint_pairs_negotiated =
      (job_.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u;
  const bool successful =
      result.result_kind == GM_GPU_RESULT_OBSERVATIONS ||
      result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE;
  if (frontier_candidates) {
    const std::uint32_t rows = crt_row_count(job_);
    const std::uint32_t expected_words =
        (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
        GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    const std::uint32_t expected_blocker_words = terminal ? expected_words : 0u;
    if (!frontier_negotiated || compact_observations ||
        empty_row_decisions || certified_endpoint_pairs ||
        gmp630_prp_validated ||
        job_.work.mode != GM_GPU_MODE_CRT ||
        !is_crt_row_batch(job_) ||
         result.candidate_count > GM_GPU_V2_MAX_RECORDS_PER_RESULT ||
         (terminal &&
          rows > GM_GPU_V2_MAX_RECORDS_PER_RESULT *
                     GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD &&
          result.candidate_count != 0u) ||
        result.blocker_count != expected_blocker_words ||
        result.scan_begin != job_.crt_geometry.scan_begin ||
        result.tested_end != job_.crt_geometry.scan_end ||
        result.resume_cursor != job_.crt_geometry.scan_end) {
      throw std::invalid_argument(
          "GPU-CRT frontier result violates its negotiated transaction "
          "contract");
    }
  } else if (certified_endpoint_pairs) {
    const std::uint32_t rows = crt_row_count(job_);
    const std::uint32_t expected_words =
        (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
        GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    if (!certified_endpoint_pairs_negotiated || compact_observations ||
        empty_row_decisions || frontier_candidates ||
        job_.work.mode != GM_GPU_MODE_CRT ||
        !is_crt_row_batch(job_) || gmp630_prp_validated ||
        result.candidate_count != 0u ||
        result.blocker_count != expected_words ||
        result.result_kind != GM_GPU_RESULT_ROUND_COMPLETE ||
        !terminal || more ||
        result.scan_begin != job_.crt_geometry.scan_begin ||
        result.tested_end != job_.crt_geometry.scan_end ||
        result.resume_cursor != job_.crt_geometry.scan_end ||
        (result.result_flags &
         GM_GPU_RESULT_FLAG_OUTPUT_FULL) != 0u) {
      throw std::invalid_argument(
          "GPU-CRT certified endpoint-pair result violates its bitmap contract");
    }
  } else if (empty_row_decisions) {
    const std::uint32_t rows = crt_row_count(job_);
    const std::uint32_t expected_words =
        (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
        GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    if (!empty_row_negotiated || compact_observations ||
        job_.work.mode != GM_GPU_MODE_CRT ||
        !is_crt_row_batch(job_) || gmp630_prp_validated ||
        result.candidate_count != 0u ||
        result.blocker_count != expected_words ||
        result.result_kind != GM_GPU_RESULT_ROUND_COMPLETE ||
        !terminal || more ||
        (result.result_flags &
         GM_GPU_RESULT_FLAG_OUTPUT_FULL) != 0u) {
      throw std::invalid_argument(
          "GPU-CRT empty-row result violates its negotiated bitmap contract");
    }
  } else if (compact_observations) {
    if (!compact_negotiated ||
        job_.work.mode != GM_GPU_MODE_CRT ||
        !is_crt_row_batch(job_) ||
        gmp630_prp_validated ||
        result.candidate_count != 0u ||
        result.blocker_count >
            GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS) {
      throw std::invalid_argument(
          "compact GPU-CRT result violates its negotiated payload contract");
    }
  } else if (result.candidate_count >
                 GM_GPU_V2_MAX_RECORDS_PER_RESULT ||
             result.blocker_count >
                 GM_GPU_V2_MAX_RECORDS_PER_RESULT) {
    throw std::invalid_argument(
        "GPU result exceeds its fixed record capacity");
  }
  if (successful && compact_observations != compact_negotiated) {
    throw std::invalid_argument(
        "GPU result stream changed its negotiated CRT wire format");
  }
  if (successful && empty_row_decisions != empty_row_negotiated) {
    throw std::invalid_argument(
        "GPU result stream changed its negotiated CRT row-decision format");
  }
  if (successful && frontier_candidates != frontier_negotiated) {
    throw std::invalid_argument(
        "GPU result stream changed its negotiated CRT frontier format");
  }
  if (successful &&
      certified_endpoint_pairs != certified_endpoint_pairs_negotiated) {
    throw std::invalid_argument(
        "GPU result stream changed its certified endpoint-pair format");
  }
  if (!successful && compact_observations) {
    throw std::invalid_argument(
        "terminal GPU control result carries a compact payload marker");
  }
  if (!successful && empty_row_decisions) {
    throw std::invalid_argument(
        "terminal GPU control result carries a CRT row-decision marker");
  }
  if (!successful && frontier_candidates) {
    throw std::invalid_argument(
        "terminal GPU control result carries a CRT frontier marker");
  }
  if (!successful && certified_endpoint_pairs) {
    throw std::invalid_argument(
        "terminal GPU control result carries a certified endpoint-pair marker");
  }
  if (gmp630_prp_validated &&
      (job_.work.mode != GM_GPU_MODE_CRT ||
       (job_.dispatch_flags &
        GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS) == 0u)) {
    throw std::invalid_argument(
        "GPU GMP630 PRP marker was not negotiated by the CRT job");
  }
  if (more) {
    if (result.result_kind !=
        GM_GPU_RESULT_OBSERVATIONS) {
      throw std::invalid_argument(
          "non-terminal GPU chunk is not an observation chunk");
    }
    if ((result.result_flags &
         GM_GPU_RESULT_FLAG_CANCELLED) != 0u) {
      throw std::invalid_argument(
          "non-terminal GPU chunk is marked cancelled");
    }
    if (empty_row_decisions || certified_endpoint_pairs) {
      throw std::invalid_argument(
          "GPU-CRT row bitmaps cannot be split across result chunks");
    }
    if ((result.result_flags &
         GM_GPU_RESULT_FLAG_OUTPUT_FULL) != 0u &&
        (frontier_candidates
             ? result.candidate_count != GM_GPU_V2_MAX_RECORDS_PER_RESULT
             : compact_observations
             ? result.blocker_count !=
                   GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS
             : result.candidate_count + result.blocker_count !=
                   GM_GPU_V2_MAX_RECORDS_PER_RESULT)) {
      throw std::invalid_argument(
          "GPU OUTPUT_FULL chunk did not fill its payload");
    }
  } else {
    if ((result.result_flags &
         GM_GPU_RESULT_FLAG_OUTPUT_FULL) != 0u ||
        result.result_kind == GM_GPU_RESULT_OBSERVATIONS) {
      throw std::invalid_argument(
          "terminal GPU chunk has invalid observation flags or kind");
    }
    if (result.result_kind == GM_GPU_RESULT_CANCELLED) {
      if ((result.result_flags &
           GM_GPU_RESULT_FLAG_CANCELLED) == 0u) {
        throw std::invalid_argument(
            "cancelled GPU result lacks its cancellation marker");
      }
    } else if ((result.result_flags &
                GM_GPU_RESULT_FLAG_CANCELLED) != 0u) {
      throw std::invalid_argument(
          "successful or non-cancelled GPU result carries cancellation marker");
    }
  }
}

void GpuResultAdapter::buffer_candidates(
    const gm_gpu_result_v2 &result) {
  const bool frontier_candidates =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES) != 0u;
  if (!frontier_candidates &&
      (job_.work.mode != GM_GPU_MODE_INDEPENDENT ||
       result.blocker_count != 0u)) {
    throw std::invalid_argument(
        "candidate records appeared in the wrong GPU mode");
  }
  if (frontier_candidates &&
      (job_.work.mode != GM_GPU_MODE_CRT ||
       !is_crt_row_batch(job_))) {
    throw std::invalid_argument(
        "CRT frontier candidates appeared outside a row batch");
  }
  for (std::uint32_t index = 0u;
       index < result.candidate_count;
       ++index) {
    if (next_candidate_index_ >= job_.requested_candidate_budget) {
      throw std::invalid_argument(
          "GPU candidate stream exceeds its submitted budget");
    }
    const gm_gpu_candidate_record_v2 &record =
        result.candidates[index];
    require_exact_candidate_record(
        record, job_, next_candidate_index_);
    ++next_candidate_index_;
    if (frontier_candidates) {
      const std::uint64_t first_hazard =
          job_.crt_geometry.hazard_index;
      const std::uint32_t rows = crt_row_count(job_);
      if (record.hazard_index < first_hazard ||
          record.hazard_index - first_hazard >= rows ||
          record.candidate_offset < job_.crt_geometry.scan_begin ||
          record.candidate_offset >= job_.crt_geometry.scan_end ||
          (have_previous_candidate_ &&
           (record.hazard_index < previous_candidate_hazard_ ||
            (record.hazard_index == previous_candidate_hazard_ &&
             record.candidate_offset <= previous_candidate_offset_)))) {
        throw std::invalid_argument(
            "CRT frontier candidates escaped, duplicated or reordered their "
            "submitted row batch");
      }
      GpuCrtFrontierCandidateResult candidate;
      candidate.hazard_index = record.hazard_index;
      candidate.candidate_offset = record.candidate_offset;
      candidate.candidate.generation = record.generation;
      candidate.candidate.device_index = record.device_index;
      candidate.candidate.nonce = record.nonce;
      candidate.candidate.adder = copy_words(record.adder);
      crt_candidates_.push_back(std::move(candidate));
      previous_candidate_hazard_ = record.hazard_index;
      previous_candidate_offset_ = record.candidate_offset;
      have_previous_candidate_ = true;
      continue;
    }
    GpuPipelineNonCrtCandidateContext candidate;
    candidate.generation = record.generation;
    candidate.device_index = record.device_index;
    candidate.nonce = record.nonce;
    candidate.adder = copy_words(record.adder);
    candidates_.push_back(std::move(candidate));
  }
  if (!frontier_candidates ||
      (result.result_flags & GM_GPU_RESULT_FLAG_TERMINAL) == 0u) {
    return;
  }

  const std::uint32_t rows = crt_row_count(job_);
  const std::uint32_t expected_words =
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
      GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (!empty_row_words_.empty() ||
      result.blocker_count != expected_words) {
    throw std::invalid_argument(
        "CRT frontier terminal bitmap is duplicated or has the wrong size");
  }
  empty_row_words_.reserve(expected_words);
  for (std::uint32_t index = 0u; index < expected_words; ++index) {
    empty_row_words_.push_back(
        load_frontier_empty_row_word(result, index));
  }
  const std::uint32_t used_last_bits =
      rows % GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (used_last_bits != 0u) {
    const std::uint32_t valid_mask =
        (UINT32_C(1) << used_last_bits) - 1u;
    if ((empty_row_words_.back() & ~valid_mask) != 0u) {
      throw std::invalid_argument(
          "CRT frontier empty-row bitmap has non-zero unused bits");
    }
  }
  for (const GpuCrtFrontierCandidateResult &candidate : crt_candidates_) {
    const std::uint64_t local_row =
        candidate.hazard_index - job_.crt_geometry.hazard_index;
    const std::uint32_t word =
        empty_row_words_[static_cast<std::size_t>(local_row / 32u)];
    if ((word & (UINT32_C(1) << (local_row % 32u))) != 0u) {
      throw std::invalid_argument(
          "CRT frontier candidate contradicts the terminal empty-row bitmap");
    }
  }
}

void GpuResultAdapter::buffer_blockers(
    const gm_gpu_result_v2 &result) {
  if (job_.work.mode != GM_GPU_MODE_CRT ||
      result.candidate_count != 0u)
    throw std::invalid_argument(
        "CRT blocker records appeared in the wrong GPU mode");
  const bool row_batch = is_crt_row_batch(job_);
  const bool empty_row_decisions =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS) != 0u;
  const bool certified_endpoint_pairs =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u;
  if (empty_row_decisions || certified_endpoint_pairs) {
    const std::uint32_t rows = crt_row_count(job_);
    const std::uint32_t expected_words =
        (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
        GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    std::vector<std::uint32_t> &words = certified_endpoint_pairs
        ? endpoint_pair_words_
        : empty_row_words_;
    if (!row_batch || !words.empty() ||
        result.blocker_count != expected_words) {
      throw std::invalid_argument(
          "GPU-CRT row bitmap is duplicated or has the wrong size");
    }
    words.reserve(expected_words);
    for (std::uint32_t index = 0u; index < expected_words; ++index)
      words.push_back(load_compact_crt_word(result, index));
    const std::uint32_t used_last_bits =
        rows % GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    if (used_last_bits != 0u) {
      const std::uint32_t valid_mask =
          (UINT32_C(1) << used_last_bits) - 1u;
      if ((words.back() & ~valid_mask) != 0u) {
        throw std::invalid_argument(
            "GPU-CRT row bitmap has non-zero unused bits");
      }
    }
    return;
  }
  if (row_batch) {
    if (result.scan_begin != job_.crt_geometry.scan_begin ||
        result.tested_end != job_.crt_geometry.scan_end ||
        result.resume_cursor != result.tested_end) {
      throw std::invalid_argument(
          "GPU-CRT row-batch result does not cover its common range");
    }
  } else if (result.scan_begin != job_.crt_geometry.scan_begin ||
             result.tested_end <= previous_tested_end_ ||
             result.tested_end > job_.crt_geometry.scan_end ||
             result.resume_cursor != result.tested_end) {
      throw std::invalid_argument(
          "GPU-CRT result cursor is not contiguous or bounded");
  }

  const bool compact_observations =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_COMPACT_CRT_OBSERVATIONS) != 0u;
  if (compact_observations) {
    const std::uint32_t rows = crt_row_count(job_);
    const std::uint32_t span =
        job_.crt_geometry.scan_end -
        job_.crt_geometry.scan_begin;
    for (std::uint32_t index = 0u;
         index < result.blocker_count;
         ++index) {
      if (blockers_.size() >= job_.requested_candidate_budget) {
        throw std::invalid_argument(
            "compact GPU-CRT blocker stream exceeds its submitted budget");
      }
      const std::uint32_t word =
          load_compact_crt_word(result, index);
      if ((word & GM_GPU_V2_COMPACT_CRT_RESERVED_MASK) != 0u) {
        throw std::invalid_argument(
            "compact GPU-CRT observation has non-zero reserved bits");
      }
      const std::uint32_t local_row =
          GM_GPU_V2_COMPACT_CRT_DECODE_ROW(word);
      const std::uint32_t offset_delta =
          GM_GPU_V2_COMPACT_CRT_DECODE_OFFSET_DELTA(word);
      if (local_row >= rows || offset_delta >= span) {
        throw std::invalid_argument(
            "compact GPU-CRT observation escaped its row batch");
      }
      const std::uint64_t hazard_index =
          job_.crt_geometry.hazard_index + local_row;
      const std::uint64_t absolute_offset =
          static_cast<std::uint64_t>(
              job_.crt_geometry.scan_begin) +
          offset_delta;
      if (absolute_offset >= job_.crt_geometry.scan_end ||
          absolute_offset >
              (std::numeric_limits<std::uint32_t>::max)()) {
        throw std::invalid_argument(
            "compact GPU-CRT observation offset overflowed");
      }
      const std::uint32_t blocker_offset =
          static_cast<std::uint32_t>(absolute_offset);
      if (have_previous_blocker_ &&
          (hazard_index < previous_blocker_hazard_ ||
           (hazard_index == previous_blocker_hazard_ &&
            blocker_offset <= previous_blocker_offset_))) {
        throw std::invalid_argument(
            "compact GPU-CRT observations are duplicated or unordered");
      }

      mpz_t exact_blocker;
      mpz_init(exact_blocker);
      reconstruct_progression_value(
          exact_blocker, job_, hazard_index, blocker_offset);
      LittleEndianWords exact_words;
      try {
        exact_words = export_words(exact_blocker);
      } catch (...) {
        mpz_clear(exact_blocker);
        throw;
      }
      mpz_clear(exact_blocker);

      GpuPipelinePrpBlockerContext blocker;
      blocker.generation = job_.work.generation;
      blocker.device_index = job_.work.device_index;
      blocker.hazard_index = hazard_index;
      blocker.nonce = job_.work.nonce;
      blocker.blocker_offset = blocker_offset;
      blocker.gmp630_prp_validated = false;
      blocker.blocker = std::move(exact_words);
      blockers_.push_back(std::move(blocker));
      previous_blocker_hazard_ = hazard_index;
      previous_blocker_offset_ = blocker_offset;
      have_previous_blocker_ = true;
    }
    return;
  }

  std::uint32_t previous_offset = 0u;
  bool have_previous = false;
  for (std::uint32_t index = 0u;
       index < result.blocker_count;
       ++index) {
    const gm_gpu_blocker_record_v2 &record =
        result.blockers[index];
    require_exact_blocker_record(
        record, job_, result, previous_tested_end_);
    if (row_batch) {
      if (have_previous_blocker_ &&
          (record.hazard_index < previous_blocker_hazard_ ||
           (record.hazard_index == previous_blocker_hazard_ &&
            record.blocker_offset <= previous_blocker_offset_))) {
        throw std::invalid_argument(
            "GPU-CRT row-batch blockers are duplicated or unordered");
      }
      previous_blocker_hazard_ = record.hazard_index;
      previous_blocker_offset_ = record.blocker_offset;
      have_previous_blocker_ = true;
    } else if (have_previous &&
               record.blocker_offset <= previous_offset) {
        throw std::invalid_argument(
            "GPU-CRT blocker offsets are duplicated or unordered");
    }
    previous_offset = record.blocker_offset;
    have_previous = true;

    GpuPipelinePrpBlockerContext blocker;
    blocker.generation = record.generation;
    blocker.device_index = record.device_index;
    blocker.hazard_index = record.hazard_index;
    blocker.nonce = record.nonce;
    blocker.blocker_offset = record.blocker_offset;
    blocker.gmp630_prp_validated =
        (result.result_flags &
         GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED) != 0u;
    blocker.blocker = copy_words(record.blocker);
    blockers_.push_back(std::move(blocker));
    if (blockers_.size() > job_.requested_candidate_budget) {
      throw std::invalid_argument(
          "GPU-CRT blocker stream exceeds its submitted budget");
    }
  }
  if (!row_batch)
    previous_tested_end_ = result.tested_end;
}

GpuResultDisposition
GpuResultAdapter::forward_completed_round(
    const gm_gpu_result_v2 &result) {
  if (job_.work.mode == GM_GPU_MODE_CRT) {
    if (result.tested_end != job_.crt_geometry.scan_end ||
        result.resume_cursor != job_.crt_geometry.scan_end) {
      throw std::invalid_argument(
          "terminal GPU-CRT result did not exhaust its range");
    }
    if (is_crt_row_batch(job_)) {
      GpuCrtRowBatchResult completed;
      completed.generation = job_.work.generation;
      completed.device_index = job_.work.device_index;
      completed.first_hazard_index =
          job_.crt_geometry.hazard_index;
      completed.row_count = crt_row_count(job_);
      completed.scan_begin = job_.crt_geometry.scan_begin;
      completed.tested_end = result.tested_end;
      completed.gmp630_prp_validated = result_prp_mode_;
      completed.empty_row_decisions_authenticated =
          result_empty_row_mode_;
      completed.frontier_candidates_authenticated =
          result_frontier_mode_;
      completed.certified_endpoint_pairs_authenticated =
          result_endpoint_pair_mode_;
      completed.empty_row_words = std::move(empty_row_words_);
      completed.endpoint_pair_words = std::move(endpoint_pair_words_);
      completed.frontier_candidates = std::move(crt_candidates_);
      completed.blockers = std::move(blockers_);
      discard_active_job();
      completed_crt_row_batch_ = std::move(completed);
      has_completed_crt_row_batch_ = true;
      return GpuResultDisposition::kCrtRowBatchReady;
    }
    GpuPipelineRoundContext round;
    round.generation = job_.work.generation;
    round.device_index = job_.work.device_index;
    round.hazard_index = job_.crt_geometry.hazard_index;
    round.scan_begin = job_.crt_geometry.scan_begin;
    round.tested_end = result.tested_end;
    bridge_->submit_crt_round(round, blockers_);
  } else {
    for (const GpuPipelineNonCrtCandidateContext &candidate :
         candidates_) {
      bridge_->submit_non_crt_candidate(candidate);
    }
  }
  discard_active_job();
  return GpuResultDisposition::kRoundForwarded;
}

GpuCrtRowBatchResult
GpuResultAdapter::take_completed_crt_row_batch() {
  if (!has_completed_crt_row_batch_)
    throw std::logic_error("no completed GPU-CRT row batch is available");
  GpuCrtRowBatchResult result =
      std::move(completed_crt_row_batch_);
  completed_crt_row_batch_ = GpuCrtRowBatchResult{};
  has_completed_crt_row_batch_ = false;
  return result;
}

GpuResultDisposition GpuResultAdapter::consume_result(
    const gm_gpu_result_v2 &result) {
  validate_result_envelope(result);
  const bool result_prp_mode =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED) != 0u;
  const bool result_compact_mode =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_COMPACT_CRT_OBSERVATIONS) != 0u;
  const bool result_empty_row_mode =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS) != 0u;
  const bool result_frontier_mode =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES) != 0u;
  const bool result_endpoint_pair_mode =
      (result.result_flags &
       GM_GPU_RESULT_FLAG_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u;
  if ((result.result_kind == GM_GPU_RESULT_BACKEND_ERROR &&
       result.backend_status == GM_GPU_OK) ||
      (result.result_kind != GM_GPU_RESULT_BACKEND_ERROR &&
       result.backend_status != GM_GPU_OK)) {
    throw std::invalid_argument(
        "GPU result kind and backend status disagree");
  }

  if (result.result_kind ==
          GM_GPU_RESULT_CANCELLED ||
      result.result_kind == GM_GPU_RESULT_STALE ||
      result.result_kind ==
          GM_GPU_RESULT_BACKEND_ERROR) {
    if ((result.result_flags &
         GM_GPU_RESULT_FLAG_TERMINAL) == 0u ||
        result_prp_mode ||
        result_compact_mode ||
        result_empty_row_mode ||
        result_frontier_mode ||
        result_endpoint_pair_mode ||
        result.candidate_count != 0u ||
        result.blocker_count != 0u) {
      throw std::invalid_argument(
          "terminal GPU control result carries raw observations");
    }
    const GpuResultDisposition disposition =
        result.result_kind ==
                GM_GPU_RESULT_CANCELLED
            ? GpuResultDisposition::kCancelled
            : result.result_kind ==
                      GM_GPU_RESULT_STALE
                  ? GpuResultDisposition::kStale
                  : GpuResultDisposition::kBackendError;
    discard_active_job();
    return disposition;
  }

  if (!have_result_prp_mode_) {
    have_result_prp_mode_ = true;
    result_prp_mode_ = result_prp_mode;
  } else if (result_prp_mode_ != result_prp_mode) {
    throw std::invalid_argument(
        "GPU result stream changed GMP630 PRP trust mode between chunks");
  }
  if (!have_result_compact_mode_) {
    have_result_compact_mode_ = true;
    result_compact_mode_ = result_compact_mode;
  } else if (result_compact_mode_ != result_compact_mode) {
    throw std::invalid_argument(
        "GPU result stream changed compact CRT wire format between chunks");
  }
  if (!have_result_empty_row_mode_) {
    have_result_empty_row_mode_ = true;
    result_empty_row_mode_ = result_empty_row_mode;
  } else if (result_empty_row_mode_ != result_empty_row_mode) {
    throw std::invalid_argument(
        "GPU result stream changed CRT row-decision mode between chunks");
  }
  if (!have_result_frontier_mode_) {
    have_result_frontier_mode_ = true;
    result_frontier_mode_ = result_frontier_mode;
  } else if (result_frontier_mode_ != result_frontier_mode) {
    throw std::invalid_argument(
        "GPU result stream changed CRT frontier mode between chunks");
  }
  if (!have_result_endpoint_pair_mode_) {
    have_result_endpoint_pair_mode_ = true;
    result_endpoint_pair_mode_ = result_endpoint_pair_mode;
  } else if (result_endpoint_pair_mode_ != result_endpoint_pair_mode) {
    throw std::invalid_argument(
        "GPU result stream changed certified endpoint-pair mode between chunks");
  }

  if (result_frontier_mode)
    buffer_candidates(result);
  else if (job_.work.mode == GM_GPU_MODE_CRT)
    buffer_blockers(result);
  else
    buffer_candidates(result);
  if ((result.result_flags &
       GM_GPU_RESULT_FLAG_MORE) != 0u) {
    if (expected_chunk_sequence_ ==
        std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument(
          "GPU result chunk sequence overflowed");
    }
    ++expected_chunk_sequence_;
    return GpuResultDisposition::kChunkBuffered;
  }
  if (result.result_kind !=
      GM_GPU_RESULT_ROUND_COMPLETE) {
    throw std::invalid_argument(
        "terminal successful GPU result is not ROUND_COMPLETE");
  }
  return forward_completed_round(result);
}

void GpuResultAdapter::discard_active_job() {
  has_job_ = false;
  expected_chunk_sequence_ = 0u;
  next_candidate_index_ = 0u;
  previous_tested_end_ = 0u;
  previous_blocker_hazard_ = 0u;
  previous_blocker_offset_ = 0u;
  have_previous_blocker_ = false;
  have_result_prp_mode_ = false;
  result_prp_mode_ = false;
  have_result_compact_mode_ = false;
  result_compact_mode_ = false;
  have_result_empty_row_mode_ = false;
  result_empty_row_mode_ = false;
  have_result_frontier_mode_ = false;
  result_frontier_mode_ = false;
  have_result_endpoint_pair_mode_ = false;
  result_endpoint_pair_mode_ = false;
  previous_candidate_hazard_ = 0u;
  previous_candidate_offset_ = 0u;
  have_previous_candidate_ = false;
  empty_row_words_.clear();
  endpoint_pair_words_.clear();
  candidates_.clear();
  crt_candidates_.clear();
  blockers_.clear();
  std::memset(&job_, 0, sizeof(job_));
}

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer
