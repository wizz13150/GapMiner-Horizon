#ifndef GAPMINER_GPU_CRT_FRONTIER_RESULT_LANE_H
#define GAPMINER_GPU_CRT_FRONTIER_RESULT_LANE_H

#include "gapminer_gpu_executor_abi_v2.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {
namespace frontier_lane {

/*
 * Experimental, default-off result lane carried inside the fixed ABI-v2
 * result payload.  These bits are deliberately outside the current v2 known
 * masks.  Production negotiation must route the result here before invoking
 * the legacy adapter; a rejected lane returns the original legacy result
 * object, rather than manufacturing a partial row decision.
 */
constexpr std::uint64_t kCapability = UINT64_C(0x0000000000000800);
constexpr std::uint32_t kJobAcceptFlag = UINT32_C(0x00000020);
constexpr std::uint32_t kResultFlag = UINT32_C(0x00000100);
constexpr std::uint32_t kMagic = UINT32_C(0x46545243);  // "CRTF" in LE32.
constexpr std::uint32_t kWireVersion = 1u;
constexpr std::uint32_t kBoundaryAnchorProposal = UINT32_MAX;

constexpr std::uint32_t kKnownJobFlags =
    GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM |
    GM_GPU_JOB_CANCELLABLE |
    GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS |
    GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS |
    GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS;
constexpr std::uint32_t kKnownResultFlags =
    GM_GPU_RESULT_FLAG_OUTPUT_FULL |
    GM_GPU_RESULT_FLAG_TEST_ONLY |
    GM_GPU_RESULT_FLAG_CANCELLED |
    GM_GPU_RESULT_FLAG_MORE |
    GM_GPU_RESULT_FLAG_TERMINAL |
    GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED |
    GM_GPU_RESULT_FLAG_COMPACT_CRT_OBSERVATIONS |
    GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS;
static_assert((kJobAcceptFlag & kKnownJobFlags) == 0u,
              "frontier job bit collides with ABI-v2");
static_assert((kResultFlag & kKnownResultFlags) == 0u,
              "frontier result bit collides with ABI-v2");
static_assert(sizeof(gm_gpu_result_v2) == 10512u,
              "frontier overlay requires the reviewed ABI-v2 layout");
static_assert(offsetof(gm_gpu_result_v2, candidates) ==
                  GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET,
              "frontier overlay payload offset changed");

struct FrontierLaneOptions {
  bool enabled = false;
};

enum class ExactCandidateDecision : std::uint32_t {
  kUnknown = 0u,
  kComposite = 1u,
  kPrime = 2u
};

enum class ExactBracketDecision : std::uint32_t {
  kUnknown = 0u,
  kBelowTarget = 1u,
  kQualifyingGap = 2u,
  /* Prefix/suffix touching a scan boundary are never promoted as gaps. */
  kExhaustiveFallback = 3u
};

struct AuthoritativeFrontierRow {
  std::uint64_t hazard_index = 0u;
  std::vector<std::uint32_t> candidate_offsets;
};

struct AuthoritativeFrontierDomain {
  std::vector<AuthoritativeFrontierRow> rows;
};

struct FrontierProposal {
  std::uint32_t row_ordinal = 0u;
  std::uint32_t candidate_ordinal = 0u;
  std::uint32_t candidate_offset = 0u;
  ExactCandidateDecision claimed_decision =
      ExactCandidateDecision::kUnknown;
};

/*
 * An exact certificate may account for an ordered run of candidates without
 * materializing individual terminal records.  It never asserts a gap by
 * itself; the verifier independently authenticates the certificate.
 */
struct FrontierCertifiedSpan {
  std::uint32_t row_ordinal = 0u;
  std::uint32_t first_candidate_ordinal = 0u;
  std::uint32_t candidate_count = 0u;
  std::uint64_t certificate_identity = 0u;
};

/*
 * Brackets geometrically partition each complete row.  Internal anchors are
 * global proposal ordinals and must resolve to exact-prime proposals.  The
 * boundary sentinel refers only to the authoritative scan boundary.
 */
struct FrontierBracket {
  std::uint32_t row_ordinal = 0u;
  std::uint32_t bracket_ordinal = 0u;
  std::uint32_t left_offset = 0u;
  std::uint32_t right_offset = 0u;
  std::uint32_t left_anchor_proposal = kBoundaryAnchorProposal;
  std::uint32_t right_anchor_proposal = kBoundaryAnchorProposal;
  ExactBracketDecision claimed_decision =
      ExactBracketDecision::kUnknown;
  std::uint64_t certificate_identity = 0u;
};

struct FrontierProducerPayload {
  std::uint64_t generation = 0u;
  std::uint64_t client_round_id = 0u;
  std::uint64_t domain_identity = 0u;
  std::uint64_t first_hazard_index = 0u;
  std::uint32_t device_index = 0u;
  std::uint32_t nonce = 0u;
  std::uint32_t row_count = 0u;
  std::uint32_t scan_begin = 0u;
  std::uint32_t scan_end = 0u;
  std::uint32_t total_candidate_count = 0u;
  std::uint32_t tested_negative_count = 0u;
  std::uint32_t certified_candidate_count = 0u;
  std::uint32_t qualifying_bracket_count = 0u;
  /* One bit per authoritative candidate, flattened row-major. */
  std::vector<std::uint8_t> tested_negative_bitmap;
  std::uint64_t negative_certificate_identity = 0u;
  std::vector<FrontierProposal> proposals;
  std::vector<FrontierCertifiedSpan> certified_spans;
  std::vector<FrontierBracket> brackets;
};

class ExactFrontierVerifier {
 public:
  virtual ~ExactFrontierVerifier() {}

  virtual ExactCandidateDecision verify_candidate(
      const gm_gpu_job_v2& job,
      const AuthoritativeFrontierDomain& domain,
      const FrontierProposal& proposal) const = 0;

  /*
   * Authenticates all Euler-negative terminal decisions in one bounded
   * differential replay.  It replaces one GMP call per negative; it does not
   * weaken the exact verifier applied to every proposed positive anchor.
   */
  virtual bool verify_tested_negative_bitmap(
      const gm_gpu_job_v2& job,
      const AuthoritativeFrontierDomain& domain,
      const std::vector<std::uint8_t>& tested_negative_bitmap,
      std::uint32_t tested_negative_count,
      std::uint64_t certificate_identity) const = 0;

  virtual bool verify_certified_span(
      const gm_gpu_job_v2& job,
      const AuthoritativeFrontierDomain& domain,
      const FrontierCertifiedSpan& span) const = 0;

  virtual ExactBracketDecision verify_bracket(
      const gm_gpu_job_v2& job,
      const AuthoritativeFrontierDomain& domain,
      const FrontierBracket& bracket) const = 0;
};

enum class FailOpenReason {
  kNone,
  kDisabled,
  kNotNegotiated,
  kAuthoritativeDomainInvalid,
  kStaleWork,
  kMalformedEnvelope,
  kMalformedPayload,
  kDomainIdentityMismatch,
  kProposalOrderMismatch,
  kExactDecisionMismatch,
  kVerifierUnavailable,
  kCertificateMismatch,
  kBracketMismatch,
  kIncomplete,
  kConservationMismatch
};

struct ValidatedFrontierLane {
  std::uint64_t domain_identity = 0u;
  std::uint32_t total_candidate_count = 0u;
  std::uint32_t tested_negative_count = 0u;
  std::uint32_t explicitly_verified_count = 0u;
  std::uint32_t certificate_accounted_count = 0u;
  std::uint32_t qualifying_bracket_count = 0u;
  std::vector<FrontierProposal> proposals;
  std::vector<std::uint8_t> tested_negative_bitmap;
  std::vector<FrontierCertifiedSpan> certified_spans;
  std::vector<FrontierBracket> brackets;
};

struct FrontierHostOutcome {
  bool accepted = false;
  FailOpenReason reason = FailOpenReason::kMalformedPayload;
  /* Non-null on every rejection; the pointed-to object is never mutated. */
  const gm_gpu_result_v2* legacy_empty_row_result = nullptr;
  ValidatedFrontierLane validated;
};

namespace detail {

constexpr std::size_t kHeaderBytes = 136u;
constexpr std::size_t kProposalBytes = 16u;
constexpr std::size_t kSpanBytes = 24u;
constexpr std::size_t kBracketBytes = 40u;
constexpr std::size_t kPayloadDigestOffset = 128u;
constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

inline const std::uint8_t* payload_bytes(
    const gm_gpu_result_v2& result) noexcept {
  return reinterpret_cast<const std::uint8_t*>(&result) +
         GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET;
}

inline std::uint8_t* payload_bytes(gm_gpu_result_v2& result) noexcept {
  return reinterpret_cast<std::uint8_t*>(&result) +
         GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET;
}

inline std::uint64_t mix_byte(std::uint64_t digest,
                              std::uint8_t value) noexcept {
  return (digest ^ value) * kFnvPrime;
}

inline std::uint64_t mix32(std::uint64_t digest,
                           std::uint32_t value) noexcept {
  for (unsigned int i = 0u; i < 4u; ++i)
    digest = mix_byte(digest,
                      static_cast<std::uint8_t>(value >> (i * 8u)));
  return digest;
}

inline std::uint64_t mix64(std::uint64_t digest,
                           std::uint64_t value) noexcept {
  for (unsigned int i = 0u; i < 8u; ++i)
    digest = mix_byte(digest,
                      static_cast<std::uint8_t>(value >> (i * 8u)));
  return digest;
}

inline std::uint64_t bytes_digest(const std::uint8_t* data,
                                  std::size_t bytes) noexcept {
  std::uint64_t digest = kFnvOffset;
  for (std::size_t i = 0u; i < bytes; ++i)
    digest = mix_byte(digest, data[i]);
  return digest;
}

class Writer {
 public:
  Writer(std::uint8_t* data, std::size_t capacity)
      : data_(data), capacity_(capacity), cursor_(0u), ok_(true) {}

  void u32(std::uint32_t value) noexcept {
    if (!reserve(4u)) return;
    for (unsigned int i = 0u; i < 4u; ++i)
      data_[cursor_++] = static_cast<std::uint8_t>(value >> (i * 8u));
  }

  void u64(std::uint64_t value) noexcept {
    if (!reserve(8u)) return;
    for (unsigned int i = 0u; i < 8u; ++i)
      data_[cursor_++] = static_cast<std::uint8_t>(value >> (i * 8u));
  }

  void u8(std::uint8_t value) noexcept {
    if (!reserve(1u)) return;
    data_[cursor_++] = value;
  }

  void bytes(const std::uint8_t* values, std::size_t count) noexcept {
    if (!reserve(count)) return;
    if (count != 0u) std::memcpy(data_ + cursor_, values, count);
    cursor_ += count;
  }

  bool ok() const noexcept { return ok_; }
  std::size_t cursor() const noexcept { return cursor_; }

 private:
  bool reserve(std::size_t bytes) noexcept {
    if (bytes > capacity_ - cursor_) {
      ok_ = false;
      return false;
    }
    return true;
  }

  std::uint8_t* data_;
  std::size_t capacity_;
  std::size_t cursor_;
  bool ok_;
};

class Reader {
 public:
  Reader(const std::uint8_t* data, std::size_t bytes)
      : data_(data), bytes_(bytes), cursor_(0u), ok_(true) {}

  std::uint32_t u32() noexcept {
    if (!reserve(4u)) return 0u;
    std::uint32_t value = 0u;
    for (unsigned int i = 0u; i < 4u; ++i)
      value |= static_cast<std::uint32_t>(data_[cursor_++]) << (i * 8u);
    return value;
  }

  std::uint64_t u64() noexcept {
    if (!reserve(8u)) return 0u;
    std::uint64_t value = 0u;
    for (unsigned int i = 0u; i < 8u; ++i)
      value |= static_cast<std::uint64_t>(data_[cursor_++]) << (i * 8u);
    return value;
  }

  std::uint8_t u8() noexcept {
    if (!reserve(1u)) return 0u;
    return data_[cursor_++];
  }

  bool ok() const noexcept { return ok_; }
  std::size_t cursor() const noexcept { return cursor_; }

 private:
  bool reserve(std::size_t bytes) noexcept {
    if (bytes > bytes_ - cursor_) {
      ok_ = false;
      return false;
    }
    return true;
  }

  const std::uint8_t* data_;
  std::size_t bytes_;
  std::size_t cursor_;
  bool ok_;
};

inline bool valid_words(const gm_gpu_words_v2& words) noexcept {
  return words.struct_size == sizeof(words) &&
         words.abi_version == GM_GPU_ABI_V2 &&
         words.reserved0 == 0u &&
         words.word_count <= GM_GPU_V2_MAX_CANDIDATE_WORDS;
}

inline std::uint64_t mix_words(std::uint64_t digest,
                               const gm_gpu_words_v2& words) noexcept {
  digest = mix32(digest, words.word_count);
  for (std::uint32_t i = 0u; i < words.word_count; ++i)
    digest = mix32(digest, words.words_le[i]);
  return digest;
}

inline std::uint32_t row_count(const gm_gpu_job_v2& job) noexcept {
  if ((job.crt_geometry.geometry_flags & GM_GPU_CRT_GEOMETRY_ROW_BATCH) == 0u)
    return 0u;
  return GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(
      job.crt_geometry.geometry_flags);
}

inline bool same_work(const gm_gpu_work_id_v2& left,
                      const gm_gpu_work_id_v2& right) noexcept {
  if (left.struct_size != sizeof(left) ||
      left.abi_version != GM_GPU_ABI_V2 ||
      left.reserved0 != 0u ||
      left.generation != right.generation ||
      left.device_index != right.device_index ||
      left.mode != right.mode || left.shift != right.shift ||
      left.nonce != right.nonce ||
      left.exact_target != right.exact_target ||
      left.work_flags != right.work_flags) return false;
  for (std::uint32_t i = 0u; i < GM_GPU_V2_HEADER_HASH_WORDS; ++i)
    if (left.header_hash_words_le[i] != right.header_hash_words_le[i])
      return false;
  return true;
}

inline bool valid_authoritative_domain(
    const gm_gpu_job_v2& job,
    const AuthoritativeFrontierDomain& domain) noexcept {
  const gm_gpu_crt_geometry_v2& geometry = job.crt_geometry;
  const std::uint32_t rows = row_count(job);
  if (job.struct_size < sizeof(job) || job.abi_version != GM_GPU_ABI_V2 ||
      job.work.struct_size != sizeof(job.work) ||
      job.work.abi_version != GM_GPU_ABI_V2 ||
      job.work.reserved0 != 0u || job.work.mode != GM_GPU_MODE_CRT ||
      geometry.struct_size != sizeof(geometry) ||
      geometry.abi_version != GM_GPU_ABI_V2 || geometry.reserved0 != 0u ||
      geometry.generation != job.work.generation ||
      geometry.device_index != job.work.device_index ||
      geometry.nonce != job.work.nonce ||
      geometry.client_round_id != job.client_round_id || rows == 0u ||
      rows != domain.rows.size() ||
      geometry.scan_begin >= geometry.scan_end ||
      geometry.scan_end - geometry.scan_begin >
          GM_GPU_V2_MAX_CRT_SCAN_SPAN ||
      !valid_words(job.base) || !valid_words(job.step) ||
      !valid_words(job.canonical_adder) || !valid_words(geometry.start) ||
      !valid_words(geometry.step) || !valid_words(geometry.crt_modulus) ||
      !valid_words(geometry.crt_offset)) return false;
  for (std::uint32_t row = 0u; row < rows; ++row) {
    const AuthoritativeFrontierRow& current = domain.rows[row];
    if (current.hazard_index != geometry.hazard_index + row) return false;
    std::uint32_t previous = geometry.scan_begin;
    bool first = true;
    for (const std::uint32_t offset : current.candidate_offsets) {
      if (offset <= geometry.scan_begin || offset >= geometry.scan_end ||
          (!first && offset <= previous)) return false;
      previous = offset;
      first = false;
    }
  }
  return true;
}

inline FrontierHostOutcome fallback(
    FailOpenReason reason,
    const gm_gpu_result_v2& legacy_empty_row_result) noexcept {
  FrontierHostOutcome outcome;
  outcome.accepted = false;
  outcome.reason = reason;
  outcome.legacy_empty_row_result = &legacy_empty_row_result;
  return outcome;
}

}  // namespace detail

inline std::uint64_t frontier_domain_identity(
    const gm_gpu_job_v2& job,
    const AuthoritativeFrontierDomain& domain) noexcept {
  if (!detail::valid_authoritative_domain(job, domain)) return 0u;
  std::uint64_t digest = detail::kFnvOffset;
  digest = detail::mix64(digest, job.work.generation);
  digest = detail::mix32(digest, job.work.device_index);
  digest = detail::mix32(digest, job.work.mode);
  digest = detail::mix32(digest, job.work.shift);
  digest = detail::mix32(digest, job.work.nonce);
  digest = detail::mix64(digest, job.work.exact_target);
  for (std::uint32_t word : job.work.header_hash_words_le)
    digest = detail::mix32(digest, word);
  digest = detail::mix32(digest, job.work.work_flags);
  digest = detail::mix64(digest, job.client_round_id);
  digest = detail::mix32(digest, job.dispatch_flags);
  digest = detail::mix32(digest, job.requested_candidate_budget);
  digest = detail::mix64(digest, job.search_target_q48);
  const gm_gpu_crt_geometry_v2& geometry = job.crt_geometry;
  digest = detail::mix64(digest, geometry.hazard_index);
  digest = detail::mix32(digest, geometry.geometry_flags);
  digest = detail::mix32(digest, geometry.scan_begin);
  digest = detail::mix32(digest, geometry.scan_end);
  digest = detail::mix32(digest, geometry.resume_cursor);
  digest = detail::mix32(digest, geometry.candidate_budget);
  digest = detail::mix_words(digest, job.base);
  digest = detail::mix_words(digest, job.step);
  digest = detail::mix_words(digest, job.canonical_adder);
  digest = detail::mix_words(digest, geometry.start);
  digest = detail::mix_words(digest, geometry.step);
  digest = detail::mix_words(digest, geometry.crt_modulus);
  digest = detail::mix_words(digest, geometry.crt_offset);
  digest = detail::mix32(digest,
                         static_cast<std::uint32_t>(domain.rows.size()));
  for (const AuthoritativeFrontierRow& row : domain.rows) {
    digest = detail::mix64(digest, row.hazard_index);
    digest = detail::mix32(
        digest, static_cast<std::uint32_t>(row.candidate_offsets.size()));
    for (const std::uint32_t offset : row.candidate_offsets)
      digest = detail::mix32(digest, offset);
  }
  return digest == 0u ? 1u : digest;
}

/*
 * Serialize an untrusted producer payload.  Basic capacity is checked here;
 * all semantic checks intentionally remain at the host trust boundary.  When
 * disabled or on failure, destination is byte-for-byte untouched.
 */
inline bool encode_frontier_result(
    const FrontierLaneOptions& options,
    const gm_gpu_job_v2& job,
    const FrontierProducerPayload& payload,
    gm_gpu_result_v2* destination) noexcept {
  if (!options.enabled || destination == nullptr ||
      (job.dispatch_flags & kJobAcceptFlag) == 0u) return false;
  const std::uint64_t negative_storage_bytes =
      (static_cast<std::uint64_t>(payload.tested_negative_bitmap.size()) +
       3u) & ~UINT64_C(3);
  const std::uint64_t bytes64 = detail::kHeaderBytes +
      negative_storage_bytes +
      static_cast<std::uint64_t>(payload.proposals.size()) *
          detail::kProposalBytes +
      static_cast<std::uint64_t>(payload.certified_spans.size()) *
          detail::kSpanBytes +
      static_cast<std::uint64_t>(payload.brackets.size()) *
          detail::kBracketBytes;
  if (bytes64 > GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES ||
      payload.proposals.size() > UINT32_MAX ||
      payload.tested_negative_bitmap.size() > UINT32_MAX ||
      payload.certified_spans.size() > UINT32_MAX ||
      payload.brackets.size() > UINT32_MAX) return false;

  gm_gpu_result_v2 encoded{};
  encoded.struct_size = sizeof(encoded);
  encoded.abi_version = GM_GPU_ABI_V2;
  encoded.work = job.work;
  encoded.client_round_id = job.client_round_id;
  encoded.hazard_index = job.crt_geometry.hazard_index;
  encoded.chunk_sequence = 0u;
  encoded.scan_begin = job.crt_geometry.scan_begin;
  encoded.tested_end = job.crt_geometry.scan_end;
  encoded.resume_cursor = job.crt_geometry.scan_end;
  encoded.result_kind = GM_GPU_RESULT_ROUND_COMPLETE;
  encoded.result_flags = GM_GPU_RESULT_FLAG_TERMINAL | kResultFlag;
  encoded.candidate_count = 0u;
  encoded.blocker_count = static_cast<std::uint32_t>(bytes64 / 4u);
  encoded.backend_status = GM_GPU_OK;

  std::uint8_t* bytes = detail::payload_bytes(encoded);
  detail::Writer writer(bytes, static_cast<std::size_t>(bytes64));
  writer.u32(kMagic);
  writer.u32(kWireVersion);
  writer.u32(static_cast<std::uint32_t>(detail::kHeaderBytes));
  writer.u32(static_cast<std::uint32_t>(bytes64));
  writer.u32(static_cast<std::uint32_t>(detail::kProposalBytes));
  writer.u32(static_cast<std::uint32_t>(detail::kSpanBytes));
  writer.u32(static_cast<std::uint32_t>(detail::kBracketBytes));
  writer.u32(0u);
  writer.u64(payload.generation);
  writer.u64(payload.client_round_id);
  writer.u64(payload.domain_identity);
  writer.u64(payload.first_hazard_index);
  writer.u32(payload.device_index);
  writer.u32(payload.nonce);
  writer.u32(payload.row_count);
  writer.u32(payload.scan_begin);
  writer.u32(payload.scan_end);
  writer.u32(static_cast<std::uint32_t>(payload.proposals.size()));
  writer.u32(static_cast<std::uint32_t>(payload.certified_spans.size()));
  writer.u32(static_cast<std::uint32_t>(payload.brackets.size()));
  writer.u32(payload.total_candidate_count);
  writer.u32(payload.certified_candidate_count);
  writer.u32(payload.qualifying_bracket_count);
  writer.u32(static_cast<std::uint32_t>(
      payload.tested_negative_bitmap.size()));
  writer.u32(payload.tested_negative_count);
  writer.u32(0u);
  writer.u64(payload.negative_certificate_identity);
  writer.u64(0u);  // Payload digest; filled after records are written.
  writer.bytes(payload.tested_negative_bitmap.data(),
               payload.tested_negative_bitmap.size());
  for (std::uint64_t i = payload.tested_negative_bitmap.size();
       i < negative_storage_bytes; ++i)
    writer.u8(0u);
  for (const FrontierProposal& proposal : payload.proposals) {
    writer.u32(proposal.row_ordinal);
    writer.u32(proposal.candidate_ordinal);
    writer.u32(proposal.candidate_offset);
    writer.u32(static_cast<std::uint32_t>(proposal.claimed_decision));
  }
  for (const FrontierCertifiedSpan& span : payload.certified_spans) {
    writer.u32(span.row_ordinal);
    writer.u32(span.first_candidate_ordinal);
    writer.u32(span.candidate_count);
    writer.u32(0u);
    writer.u64(span.certificate_identity);
  }
  for (const FrontierBracket& bracket : payload.brackets) {
    writer.u32(bracket.row_ordinal);
    writer.u32(bracket.bracket_ordinal);
    writer.u32(bracket.left_offset);
    writer.u32(bracket.right_offset);
    writer.u32(bracket.left_anchor_proposal);
    writer.u32(bracket.right_anchor_proposal);
    writer.u32(static_cast<std::uint32_t>(bracket.claimed_decision));
    writer.u32(0u);
    writer.u64(bracket.certificate_identity);
  }
  if (!writer.ok() || writer.cursor() != bytes64) return false;
  const std::uint64_t digest = detail::bytes_digest(
      bytes + detail::kHeaderBytes,
      static_cast<std::size_t>(bytes64) - detail::kHeaderBytes);
  for (unsigned int i = 0u; i < 8u; ++i)
    bytes[detail::kPayloadDigestOffset + i] =
        static_cast<std::uint8_t>(digest >> (i * 8u));
  *destination = encoded;
  return true;
}

inline FrontierHostOutcome validate_frontier_result_or_fallback(
    const FrontierLaneOptions& options,
    const gm_gpu_job_v2& job,
    const AuthoritativeFrontierDomain& domain,
    const gm_gpu_result_v2& encoded,
    const ExactFrontierVerifier& verifier,
    const gm_gpu_result_v2& legacy_empty_row_result) noexcept {
  using detail::fallback;
  if (!options.enabled)
    return fallback(FailOpenReason::kDisabled, legacy_empty_row_result);
  if ((job.dispatch_flags & kJobAcceptFlag) == 0u)
    return fallback(FailOpenReason::kNotNegotiated,
                    legacy_empty_row_result);
  if (!detail::valid_authoritative_domain(job, domain))
    return fallback(FailOpenReason::kAuthoritativeDomainInvalid,
                    legacy_empty_row_result);
  if (encoded.work.generation != job.work.generation ||
      encoded.client_round_id != job.client_round_id)
    return fallback(FailOpenReason::kStaleWork, legacy_empty_row_result);
  if (encoded.struct_size != sizeof(encoded) ||
      encoded.abi_version != GM_GPU_ABI_V2 ||
      !detail::same_work(encoded.work, job.work) ||
      encoded.hazard_index != job.crt_geometry.hazard_index ||
      encoded.chunk_sequence != 0u ||
      encoded.scan_begin != job.crt_geometry.scan_begin ||
      encoded.tested_end != job.crt_geometry.scan_end ||
      encoded.resume_cursor != job.crt_geometry.scan_end ||
      encoded.result_kind != GM_GPU_RESULT_ROUND_COMPLETE ||
      encoded.result_flags != (GM_GPU_RESULT_FLAG_TERMINAL | kResultFlag) ||
      encoded.candidate_count != 0u || encoded.backend_status != GM_GPU_OK ||
      encoded.reserved0 != 0u || encoded.blocker_count == 0u ||
      encoded.blocker_count > GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS)
    return fallback(FailOpenReason::kMalformedEnvelope,
                    legacy_empty_row_result);

  try {
    const std::size_t encoded_bytes =
        static_cast<std::size_t>(encoded.blocker_count) * 4u;
    const std::uint8_t* bytes = detail::payload_bytes(encoded);
    detail::Reader reader(bytes, encoded_bytes);
    const std::uint32_t magic = reader.u32();
    const std::uint32_t version = reader.u32();
    const std::uint32_t header_bytes = reader.u32();
    const std::uint32_t total_bytes = reader.u32();
    const std::uint32_t proposal_bytes = reader.u32();
    const std::uint32_t span_bytes = reader.u32();
    const std::uint32_t bracket_bytes = reader.u32();
    const std::uint32_t reserved0 = reader.u32();
    const std::uint64_t generation = reader.u64();
    const std::uint64_t client_round_id = reader.u64();
    const std::uint64_t domain_identity = reader.u64();
    const std::uint64_t first_hazard_index = reader.u64();
    const std::uint32_t device_index = reader.u32();
    const std::uint32_t nonce = reader.u32();
    const std::uint32_t rows = reader.u32();
    const std::uint32_t scan_begin = reader.u32();
    const std::uint32_t scan_end = reader.u32();
    const std::uint32_t proposal_count = reader.u32();
    const std::uint32_t span_count = reader.u32();
    const std::uint32_t bracket_count = reader.u32();
    const std::uint32_t claimed_total = reader.u32();
    const std::uint32_t claimed_certified = reader.u32();
    const std::uint32_t claimed_qualifying = reader.u32();
    const std::uint32_t negative_bitmap_bytes = reader.u32();
    const std::uint32_t claimed_negative = reader.u32();
    const std::uint32_t reserved1 = reader.u32();
    const std::uint64_t negative_certificate_identity = reader.u64();
    const std::uint64_t payload_digest = reader.u64();

    const std::uint64_t negative_storage_bytes =
        (static_cast<std::uint64_t>(negative_bitmap_bytes) + 3u) &
        ~UINT64_C(3);
    const std::uint64_t expected_bytes64 = detail::kHeaderBytes +
        negative_storage_bytes +
        static_cast<std::uint64_t>(proposal_count) *
            detail::kProposalBytes +
        static_cast<std::uint64_t>(span_count) * detail::kSpanBytes +
        static_cast<std::uint64_t>(bracket_count) * detail::kBracketBytes;
    if (!reader.ok() || magic != kMagic || version != kWireVersion ||
        header_bytes != detail::kHeaderBytes ||
        proposal_bytes != detail::kProposalBytes ||
        span_bytes != detail::kSpanBytes ||
        bracket_bytes != detail::kBracketBytes || reserved0 != 0u ||
        reserved1 != 0u || expected_bytes64 != total_bytes ||
        total_bytes != encoded_bytes ||
        payload_digest != detail::bytes_digest(
            bytes + detail::kHeaderBytes,
            encoded_bytes - detail::kHeaderBytes))
      return fallback(FailOpenReason::kMalformedPayload,
                      legacy_empty_row_result);

    const std::uint32_t authoritative_rows = detail::row_count(job);
    if (generation != job.work.generation ||
        client_round_id != job.client_round_id)
      return fallback(FailOpenReason::kStaleWork,
                      legacy_empty_row_result);
    const std::uint64_t expected_domain_identity =
        frontier_domain_identity(job, domain);
    if (domain_identity == 0u ||
        domain_identity != expected_domain_identity ||
        first_hazard_index != job.crt_geometry.hazard_index ||
        device_index != job.work.device_index || nonce != job.work.nonce ||
        rows != authoritative_rows ||
        scan_begin != job.crt_geometry.scan_begin ||
        scan_end != job.crt_geometry.scan_end)
      return fallback(FailOpenReason::kDomainIdentityMismatch,
                      legacy_empty_row_result);

    std::vector<FrontierProposal> proposals;
    std::vector<std::uint8_t> negative_bitmap;
    std::vector<FrontierCertifiedSpan> spans;
    std::vector<FrontierBracket> brackets;
    proposals.reserve(proposal_count);
    negative_bitmap.reserve(negative_bitmap_bytes);
    spans.reserve(span_count);
    brackets.reserve(bracket_count);
    for (std::uint32_t i = 0u; i < negative_bitmap_bytes; ++i)
      negative_bitmap.push_back(reader.u8());
    for (std::uint64_t i = negative_bitmap_bytes;
         i < negative_storage_bytes; ++i) {
      if (reader.u8() != 0u)
        return fallback(FailOpenReason::kMalformedPayload,
                        legacy_empty_row_result);
    }
    for (std::uint32_t i = 0u; i < proposal_count; ++i) {
      FrontierProposal proposal;
      proposal.row_ordinal = reader.u32();
      proposal.candidate_ordinal = reader.u32();
      proposal.candidate_offset = reader.u32();
      proposal.claimed_decision =
          static_cast<ExactCandidateDecision>(reader.u32());
      proposals.push_back(proposal);
    }
    for (std::uint32_t i = 0u; i < span_count; ++i) {
      FrontierCertifiedSpan span;
      span.row_ordinal = reader.u32();
      span.first_candidate_ordinal = reader.u32();
      span.candidate_count = reader.u32();
      const std::uint32_t reserved = reader.u32();
      span.certificate_identity = reader.u64();
      if (reserved != 0u)
        return fallback(FailOpenReason::kMalformedPayload,
                        legacy_empty_row_result);
      spans.push_back(span);
    }
    for (std::uint32_t i = 0u; i < bracket_count; ++i) {
      FrontierBracket bracket;
      bracket.row_ordinal = reader.u32();
      bracket.bracket_ordinal = reader.u32();
      bracket.left_offset = reader.u32();
      bracket.right_offset = reader.u32();
      bracket.left_anchor_proposal = reader.u32();
      bracket.right_anchor_proposal = reader.u32();
      bracket.claimed_decision =
          static_cast<ExactBracketDecision>(reader.u32());
      const std::uint32_t reserved = reader.u32();
      bracket.certificate_identity = reader.u64();
      if (reserved != 0u)
        return fallback(FailOpenReason::kMalformedPayload,
                        legacy_empty_row_result);
      brackets.push_back(bracket);
    }
    if (!reader.ok() || reader.cursor() != encoded_bytes)
      return fallback(FailOpenReason::kIncomplete,
                      legacy_empty_row_result);

    std::uint64_t authoritative_total = 0u;
    std::vector<std::vector<std::uint8_t>> accounted(authoritative_rows);
    for (std::uint32_t row = 0u; row < authoritative_rows; ++row) {
      const std::size_t candidates = domain.rows[row].candidate_offsets.size();
      authoritative_total += candidates;
      if (authoritative_total > UINT32_MAX)
        return fallback(FailOpenReason::kConservationMismatch,
                        legacy_empty_row_result);
      accounted[row].assign(candidates, 0u);
    }
    const std::uint32_t expected_bitmap_bytes =
        static_cast<std::uint32_t>((authoritative_total + 7u) / 8u);
    if (negative_bitmap.size() != expected_bitmap_bytes)
      return fallback(FailOpenReason::kIncomplete,
                      legacy_empty_row_result);
    if (!negative_bitmap.empty() && (authoritative_total & 7u) != 0u) {
      const std::uint8_t valid_mask = static_cast<std::uint8_t>(
          (UINT32_C(1) << (authoritative_total & 7u)) - 1u);
      if ((negative_bitmap.back() & ~valid_mask) != 0u)
        return fallback(FailOpenReason::kMalformedPayload,
                        legacy_empty_row_result);
    }
    std::uint32_t observed_negative = 0u;
    std::uint64_t flattened = 0u;
    for (std::uint32_t row = 0u; row < authoritative_rows; ++row) {
      for (std::uint32_t ordinal = 0u;
           ordinal < accounted[row].size(); ++ordinal, ++flattened) {
        if ((negative_bitmap[flattened >> 3u] &
             (UINT32_C(1) << (flattened & 7u))) != 0u) {
          accounted[row][ordinal] = 3u;
          ++observed_negative;
        }
      }
    }
    if (observed_negative != claimed_negative)
      return fallback(FailOpenReason::kConservationMismatch,
                      legacy_empty_row_result);
    if (!verifier.verify_tested_negative_bitmap(
            job, domain, negative_bitmap, claimed_negative,
            negative_certificate_identity))
      return fallback(FailOpenReason::kCertificateMismatch,
                      legacy_empty_row_result);

    std::vector<std::vector<std::uint32_t>> prime_proposals(
        authoritative_rows);
    std::uint32_t previous_row = 0u;
    std::uint32_t previous_candidate = 0u;
    bool have_previous = false;
    for (std::uint32_t i = 0u; i < proposals.size(); ++i) {
      const FrontierProposal& proposal = proposals[i];
      if (proposal.row_ordinal >= authoritative_rows)
        return fallback(FailOpenReason::kProposalOrderMismatch,
                        legacy_empty_row_result);
      const std::vector<std::uint32_t>& offsets =
          domain.rows[proposal.row_ordinal].candidate_offsets;
      if (proposal.candidate_ordinal >= offsets.size() ||
          proposal.candidate_offset != offsets[proposal.candidate_ordinal] ||
          proposal.claimed_decision != ExactCandidateDecision::kPrime ||
          (have_previous &&
           (proposal.row_ordinal < previous_row ||
            (proposal.row_ordinal == previous_row &&
             proposal.candidate_ordinal <= previous_candidate))))
        return fallback(FailOpenReason::kProposalOrderMismatch,
                        legacy_empty_row_result);
      if (accounted[proposal.row_ordinal][proposal.candidate_ordinal] != 0u)
        return fallback(FailOpenReason::kConservationMismatch,
                        legacy_empty_row_result);
      const ExactCandidateDecision exact =
          verifier.verify_candidate(job, domain, proposal);
      if (exact == ExactCandidateDecision::kUnknown)
        return fallback(FailOpenReason::kVerifierUnavailable,
                        legacy_empty_row_result);
      if (exact != proposal.claimed_decision)
        return fallback(FailOpenReason::kExactDecisionMismatch,
                        legacy_empty_row_result);
      accounted[proposal.row_ordinal][proposal.candidate_ordinal] = 1u;
      prime_proposals[proposal.row_ordinal].push_back(i);
      previous_row = proposal.row_ordinal;
      previous_candidate = proposal.candidate_ordinal;
      have_previous = true;
    }

    std::uint64_t certified_total = 0u;
    previous_row = 0u;
    previous_candidate = 0u;
    have_previous = false;
    for (const FrontierCertifiedSpan& span : spans) {
      if (span.row_ordinal >= authoritative_rows ||
          span.candidate_count == 0u ||
          (have_previous &&
           (span.row_ordinal < previous_row ||
            (span.row_ordinal == previous_row &&
             span.first_candidate_ordinal <= previous_candidate))))
        return fallback(FailOpenReason::kProposalOrderMismatch,
                        legacy_empty_row_result);
      const std::size_t candidates =
          domain.rows[span.row_ordinal].candidate_offsets.size();
      const std::uint64_t end =
          static_cast<std::uint64_t>(span.first_candidate_ordinal) +
          span.candidate_count;
      if (end > candidates)
        return fallback(FailOpenReason::kIncomplete,
                        legacy_empty_row_result);
      for (std::uint64_t ordinal = span.first_candidate_ordinal;
           ordinal < end; ++ordinal) {
        if (accounted[span.row_ordinal][ordinal] != 0u)
          return fallback(FailOpenReason::kConservationMismatch,
                          legacy_empty_row_result);
      }
      if (!verifier.verify_certified_span(job, domain, span))
        return fallback(FailOpenReason::kCertificateMismatch,
                        legacy_empty_row_result);
      for (std::uint64_t ordinal = span.first_candidate_ordinal;
           ordinal < end; ++ordinal)
        accounted[span.row_ordinal][ordinal] = 2u;
      certified_total += span.candidate_count;
      if (certified_total > UINT32_MAX)
        return fallback(FailOpenReason::kConservationMismatch,
                        legacy_empty_row_result);
      previous_row = span.row_ordinal;
      previous_candidate = static_cast<std::uint32_t>(end - 1u);
      have_previous = true;
    }

    for (std::uint32_t row = 0u; row < authoritative_rows; ++row) {
      if (std::find(accounted[row].begin(), accounted[row].end(), 0u) !=
          accounted[row].end())
        return fallback(FailOpenReason::kIncomplete,
                        legacy_empty_row_result);
    }
    if (claimed_total != authoritative_total ||
        claimed_total != proposals.size() + certified_total +
                             claimed_negative ||
        claimed_certified != certified_total)
      return fallback(FailOpenReason::kConservationMismatch,
                      legacy_empty_row_result);

    std::size_t bracket_cursor = 0u;
    std::uint32_t qualifying = 0u;
    for (std::uint32_t row = 0u; row < authoritative_rows; ++row) {
      const std::vector<std::uint32_t>& anchors = prime_proposals[row];
      for (std::uint32_t ordinal = 0u;
           ordinal <= anchors.size(); ++ordinal) {
        if (bracket_cursor >= brackets.size())
          return fallback(FailOpenReason::kIncomplete,
                          legacy_empty_row_result);
        const FrontierBracket& bracket = brackets[bracket_cursor];
        const std::uint32_t left_anchor =
            ordinal == 0u ? kBoundaryAnchorProposal : anchors[ordinal - 1u];
        const std::uint32_t right_anchor =
            ordinal == anchors.size() ? kBoundaryAnchorProposal
                                      : anchors[ordinal];
        const std::uint32_t left_offset =
            left_anchor == kBoundaryAnchorProposal
                ? job.crt_geometry.scan_begin
                : proposals[left_anchor].candidate_offset;
        const std::uint32_t right_offset =
            right_anchor == kBoundaryAnchorProposal
                ? job.crt_geometry.scan_end
                : proposals[right_anchor].candidate_offset;
        const bool boundary_bracket =
            left_anchor == kBoundaryAnchorProposal ||
            right_anchor == kBoundaryAnchorProposal;
        if (bracket.row_ordinal != row ||
            bracket.bracket_ordinal != ordinal ||
            bracket.left_offset != left_offset ||
            bracket.right_offset != right_offset ||
            bracket.left_offset >= bracket.right_offset ||
            bracket.left_anchor_proposal != left_anchor ||
            bracket.right_anchor_proposal != right_anchor ||
            (boundary_bracket
                 ? bracket.claimed_decision !=
                       ExactBracketDecision::kExhaustiveFallback
                 : (bracket.claimed_decision !=
                        ExactBracketDecision::kBelowTarget &&
                    bracket.claimed_decision !=
                        ExactBracketDecision::kQualifyingGap)))
          return fallback(FailOpenReason::kBracketMismatch,
                          legacy_empty_row_result);
        const ExactBracketDecision exact =
            verifier.verify_bracket(job, domain, bracket);
        if (exact == ExactBracketDecision::kUnknown)
          return fallback(FailOpenReason::kVerifierUnavailable,
                          legacy_empty_row_result);
        if (exact != bracket.claimed_decision)
          return fallback(FailOpenReason::kBracketMismatch,
                          legacy_empty_row_result);
        if (exact == ExactBracketDecision::kQualifyingGap) ++qualifying;
        ++bracket_cursor;
      }
    }
    if (bracket_cursor != brackets.size() ||
        claimed_qualifying != qualifying)
      return fallback(FailOpenReason::kBracketMismatch,
                      legacy_empty_row_result);

    FrontierHostOutcome outcome;
    outcome.accepted = true;
    outcome.reason = FailOpenReason::kNone;
    outcome.legacy_empty_row_result = nullptr;
    outcome.validated.domain_identity = domain_identity;
    outcome.validated.total_candidate_count = claimed_total;
    outcome.validated.tested_negative_count = claimed_negative;
    outcome.validated.explicitly_verified_count =
        static_cast<std::uint32_t>(proposals.size());
    outcome.validated.certificate_accounted_count = claimed_certified;
    outcome.validated.qualifying_bracket_count = qualifying;
    outcome.validated.proposals = std::move(proposals);
    outcome.validated.tested_negative_bitmap = std::move(negative_bitmap);
    outcome.validated.certified_spans = std::move(spans);
    outcome.validated.brackets = std::move(brackets);
    return outcome;
  } catch (...) {
    return fallback(FailOpenReason::kVerifierUnavailable,
                    legacy_empty_row_result);
  }
}

}  // namespace frontier_lane
}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

#endif
