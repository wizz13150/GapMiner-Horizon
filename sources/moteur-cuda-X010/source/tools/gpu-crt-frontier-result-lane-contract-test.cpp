#include "../src/gpu/plugin/v2/GpuCrtFrontierResultLane.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace {

namespace lane = gapminer::gpu::plugin::v2::frontier_lane;
using CandidateKey = std::pair<std::uint32_t, std::uint32_t>;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void initialize_words(gm_gpu_words_v2* words,
                      std::uint32_t value) {
  *words = gm_gpu_words_v2{};
  words->struct_size = sizeof(*words);
  words->abi_version = GM_GPU_ABI_V2;
  words->word_count = 1u;
  words->words_le[0] = value;
}

gm_gpu_job_v2 make_job() {
  gm_gpu_job_v2 job{};
  job.struct_size = sizeof(job);
  job.abi_version = GM_GPU_ABI_V2;
  job.work.struct_size = sizeof(job.work);
  job.work.abi_version = GM_GPU_ABI_V2;
  job.work.generation = UINT64_C(0x1020304050607080);
  job.work.device_index = 1u;
  job.work.mode = GM_GPU_MODE_CRT;
  job.work.shift = 512u;
  job.work.nonce = UINT32_C(0x2468ace0);
  job.work.exact_target = UINT64_C(22) << 48u;
  for (std::uint32_t i = 0u; i < GM_GPU_V2_HEADER_HASH_WORDS; ++i)
    job.work.header_hash_words_le[i] = UINT32_C(0x10203040) + i * 17u;
  job.client_round_id = UINT64_C(0x33445566778899aa);
  job.dispatch_flags = GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM |
      GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS |
      lane::kJobAcceptFlag;
  job.requested_candidate_budget = 4096u;
  initialize_words(&job.base, 1000u);
  initialize_words(&job.step, 210u);
  initialize_words(&job.canonical_adder, 77u);

  gm_gpu_crt_geometry_v2& geometry = job.crt_geometry;
  geometry.struct_size = sizeof(geometry);
  geometry.abi_version = GM_GPU_ABI_V2;
  geometry.generation = job.work.generation;
  geometry.device_index = job.work.device_index;
  geometry.nonce = job.work.nonce;
  geometry.geometry_flags = GM_GPU_CRT_GEOMETRY_ROW_BATCH |
      GM_GPU_CRT_GEOMETRY_ENCODE_ROW_COUNT(2u);
  geometry.hazard_index = 42u;
  geometry.client_round_id = job.client_round_id;
  geometry.scan_begin = 10u;
  geometry.scan_end = 100u;
  geometry.resume_cursor = 10u;
  geometry.candidate_budget = job.requested_candidate_budget;
  initialize_words(&geometry.start, 982u);
  initialize_words(&geometry.step, 210u);
  initialize_words(&geometry.crt_modulus, 210u);
  initialize_words(&geometry.crt_offset, 142u);
  job.search_target_q48 = UINT64_C(24) << 48u;
  return job;
}

lane::AuthoritativeFrontierDomain make_domain() {
  lane::AuthoritativeFrontierDomain domain;
  domain.rows.push_back({42u, {20u, 30u, 40u, 50u,
                               60u, 70u, 80u, 90u}});
  domain.rows.push_back({43u, {16u, 26u, 36u, 46u, 56u,
                               66u, 76u, 86u, 96u}});
  return domain;
}

std::uint64_t span_certificate(std::uint32_t row,
                               std::uint32_t first,
                               std::uint32_t count) {
  return UINT64_C(0xc311000000000000) ^
      (static_cast<std::uint64_t>(row) << 40u) ^
      (static_cast<std::uint64_t>(first) << 20u) ^ count;
}

std::uint64_t bracket_certificate(std::uint32_t row,
                                  std::uint32_t left,
                                  std::uint32_t right) {
  return UINT64_C(0xbacc000000000000) ^
      (static_cast<std::uint64_t>(row) << 48u) ^
      (static_cast<std::uint64_t>(left) << 24u) ^ right;
}

lane::ExactBracketDecision bracket_truth(std::uint32_t left,
                                         std::uint32_t right,
                                         std::uint32_t left_anchor,
                                         std::uint32_t right_anchor) {
  if (left_anchor == lane::kBoundaryAnchorProposal ||
      right_anchor == lane::kBoundaryAnchorProposal)
    return lane::ExactBracketDecision::kExhaustiveFallback;
  return right - left >= 30u
      ? lane::ExactBracketDecision::kQualifyingGap
      : lane::ExactBracketDecision::kBelowTarget;
}

std::vector<std::uint8_t> expected_negative_bitmap() {
  /* Flattened row-major: r0={0,1,5,7}, r1={0,4,8}. */
  std::vector<std::uint8_t> bitmap(3u, 0u);
  for (const std::uint32_t bit : {0u, 1u, 5u, 7u, 8u, 12u, 16u})
    bitmap[bit >> 3u] |= static_cast<std::uint8_t>(1u << (bit & 7u));
  return bitmap;
}

std::uint64_t negative_certificate(
    const std::vector<std::uint8_t>& bitmap) {
  std::uint64_t digest = UINT64_C(1469598103934665603);
  for (const std::uint8_t byte : bitmap) {
    digest ^= byte;
    digest *= UINT64_C(1099511628211);
  }
  return digest ^ UINT64_C(0xe813000000000000);
}

class Oracle final : public lane::ExactFrontierVerifier {
 public:
  Oracle() {
    candidates_[{0u, 2u}] = lane::ExactCandidateDecision::kPrime;
    candidates_[{0u, 6u}] = lane::ExactCandidateDecision::kPrime;
    candidates_[{1u, 1u}] = lane::ExactCandidateDecision::kPrime;
    candidates_[{1u, 7u}] = lane::ExactCandidateDecision::kPrime;
  }

  lane::ExactCandidateDecision verify_candidate(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const lane::FrontierProposal& proposal) const override {
    ++candidate_verifier_calls_;
    if (!candidate_verifier_available_)
      return lane::ExactCandidateDecision::kUnknown;
    if (force_first_pseudoprime_ && proposal.row_ordinal == 0u &&
        proposal.candidate_ordinal == 2u)
      return lane::ExactCandidateDecision::kComposite;
    const auto found = candidates_.find(
        {proposal.row_ordinal, proposal.candidate_ordinal});
    return found == candidates_.end()
        ? lane::ExactCandidateDecision::kUnknown : found->second;
  }

  bool verify_tested_negative_bitmap(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const std::vector<std::uint8_t>& bitmap,
      std::uint32_t count,
      std::uint64_t certificate_identity) const override {
    ++negative_replay_calls_;
    const std::vector<std::uint8_t> expected = expected_negative_bitmap();
    return negative_replay_available_ && count == 7u &&
        bitmap == expected &&
        certificate_identity == negative_certificate(expected);
  }

  bool verify_certified_span(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const lane::FrontierCertifiedSpan& span) const override {
    return certificates_available_ && span.certificate_identity ==
        span_certificate(span.row_ordinal,
                         span.first_candidate_ordinal,
                         span.candidate_count);
  }

  lane::ExactBracketDecision verify_bracket(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const lane::FrontierBracket& bracket) const override {
    if (!bracket_verifier_available_ ||
        bracket.certificate_identity !=
            bracket_certificate(bracket.row_ordinal,
                                bracket.left_offset,
                                bracket.right_offset))
      return lane::ExactBracketDecision::kUnknown;
    return bracket_truth(bracket.left_offset, bracket.right_offset,
                         bracket.left_anchor_proposal,
                         bracket.right_anchor_proposal);
  }

  bool candidate_verifier_available_ = true;
  bool negative_replay_available_ = true;
  bool certificates_available_ = true;
  bool bracket_verifier_available_ = true;
  bool force_first_pseudoprime_ = false;
  mutable std::uint32_t candidate_verifier_calls_ = 0u;
  mutable std::uint32_t negative_replay_calls_ = 0u;

 private:
  std::map<CandidateKey, lane::ExactCandidateDecision> candidates_;
};

lane::FrontierProducerPayload make_payload(
    const gm_gpu_job_v2& job,
    const lane::AuthoritativeFrontierDomain& domain) {
  lane::FrontierProducerPayload payload;
  payload.generation = job.work.generation;
  payload.client_round_id = job.client_round_id;
  payload.domain_identity = lane::frontier_domain_identity(job, domain);
  payload.first_hazard_index = job.crt_geometry.hazard_index;
  payload.device_index = job.work.device_index;
  payload.nonce = job.work.nonce;
  payload.row_count = 2u;
  payload.scan_begin = job.crt_geometry.scan_begin;
  payload.scan_end = job.crt_geometry.scan_end;
  payload.total_candidate_count = 17u;
  payload.tested_negative_count = 7u;
  payload.certified_candidate_count = 6u;
  payload.qualifying_bracket_count = 2u;
  payload.tested_negative_bitmap = expected_negative_bitmap();
  payload.negative_certificate_identity =
      negative_certificate(payload.tested_negative_bitmap);

  payload.proposals = {
      {0u, 2u, 40u, lane::ExactCandidateDecision::kPrime},
      {0u, 6u, 80u, lane::ExactCandidateDecision::kPrime},
      {1u, 1u, 26u, lane::ExactCandidateDecision::kPrime},
      {1u, 7u, 86u, lane::ExactCandidateDecision::kPrime}};

  const auto add_span = [&](std::uint32_t row,
                            std::uint32_t first,
                            std::uint32_t count) {
    payload.certified_spans.push_back(
        {row, first, count, span_certificate(row, first, count)});
  };
  add_span(0u, 3u, 2u);
  add_span(1u, 2u, 2u);
  add_span(1u, 5u, 2u);

  const auto add_bracket = [&](std::uint32_t row,
                               std::uint32_t ordinal,
                               std::uint32_t left,
                               std::uint32_t right,
                               std::uint32_t left_anchor,
                               std::uint32_t right_anchor) {
    payload.brackets.push_back(
        {row, ordinal, left, right, left_anchor, right_anchor,
         bracket_truth(left, right, left_anchor, right_anchor),
         bracket_certificate(row, left, right)});
  };
  add_bracket(0u, 0u, 10u, 40u,
              lane::kBoundaryAnchorProposal, 0u);
  add_bracket(0u, 1u, 40u, 80u, 0u, 1u);
  add_bracket(0u, 2u, 80u, 100u, 1u,
              lane::kBoundaryAnchorProposal);
  add_bracket(1u, 0u, 10u, 26u,
              lane::kBoundaryAnchorProposal, 2u);
  add_bracket(1u, 1u, 26u, 86u, 2u, 3u);
  add_bracket(1u, 2u, 86u, 100u, 3u,
              lane::kBoundaryAnchorProposal);
  return payload;
}

gm_gpu_result_v2 make_legacy_empty_row_result(
    const gm_gpu_job_v2& job) {
  gm_gpu_result_v2 result{};
  result.struct_size = sizeof(result);
  result.abi_version = GM_GPU_ABI_V2;
  result.work = job.work;
  result.client_round_id = job.client_round_id;
  result.hazard_index = job.crt_geometry.hazard_index;
  result.scan_begin = job.crt_geometry.scan_begin;
  result.tested_end = job.crt_geometry.scan_end;
  result.resume_cursor = job.crt_geometry.scan_end;
  result.result_kind = GM_GPU_RESULT_ROUND_COMPLETE;
  result.result_flags = GM_GPU_RESULT_FLAG_TERMINAL |
      GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS;
  result.blocker_count = 1u;
  std::uint32_t both_rows_empty = 3u;
  std::memcpy(reinterpret_cast<std::uint8_t*>(&result) +
                  GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET,
              &both_rows_empty, sizeof(both_rows_empty));
  return result;
}

gm_gpu_result_v2 encode(const gm_gpu_job_v2& job,
                        const lane::FrontierProducerPayload& payload) {
  lane::FrontierLaneOptions options;
  options.enabled = true;
  gm_gpu_result_v2 result{};
  require(lane::encode_frontier_result(options, job, payload, &result),
          "frontier producer encoding failed");
  return result;
}

void require_fallback(
    const lane::FrontierHostOutcome& outcome,
    lane::FailOpenReason expected,
    const gm_gpu_result_v2& legacy,
    const gm_gpu_result_v2& legacy_before) {
  require(!outcome.accepted, "adversarial lane was accepted");
  require(outcome.reason == expected, "wrong fail-open reason");
  require(outcome.legacy_empty_row_result == &legacy,
          "fallback did not preserve the exact legacy object");
  require(outcome.validated.proposals.empty() &&
              outcome.validated.tested_negative_bitmap.empty() &&
              outcome.validated.certified_spans.empty() &&
              outcome.validated.brackets.empty() &&
              outcome.validated.total_candidate_count == 0u &&
              outcome.validated.tested_negative_count == 0u,
          "failed lane partially published frontier state");
  require(std::memcmp(&legacy, &legacy_before, sizeof(legacy)) == 0,
          "failed lane mutated the legacy empty-row result");
}

}  // namespace

int main() {
  try {
    const gm_gpu_job_v2 job = make_job();
    const lane::AuthoritativeFrontierDomain domain = make_domain();
    const lane::FrontierProducerPayload payload = make_payload(job, domain);
    require(payload.domain_identity != 0u,
            "authoritative frontier identity is zero");
    const gm_gpu_result_v2 legacy = make_legacy_empty_row_result(job);
    const gm_gpu_result_v2 legacy_before = legacy;
    Oracle oracle;

    std::uint32_t gates = 0u;
    lane::FrontierLaneOptions enabled;
    enabled.enabled = true;

    gm_gpu_result_v2 disabled_destination;
    std::memset(&disabled_destination, 0xa5,
                sizeof(disabled_destination));
    const gm_gpu_result_v2 disabled_before = disabled_destination;
    lane::FrontierLaneOptions disabled;
    require(!lane::encode_frontier_result(
                disabled, job, payload, &disabled_destination),
            "default-off producer unexpectedly encoded");
    require(std::memcmp(&disabled_destination, &disabled_before,
                        sizeof(disabled_destination)) == 0,
            "default-off producer mutated output");
    const gm_gpu_result_v2 encoded = encode(job, payload);
    require_fallback(lane::validate_frontier_result_or_fallback(
                         disabled, job, domain, encoded, oracle, legacy),
                     lane::FailOpenReason::kDisabled,
                     legacy, legacy_before);
    ++gates;

    const lane::FrontierHostOutcome accepted =
        lane::validate_frontier_result_or_fallback(
            enabled, job, domain, encoded, oracle, legacy);
    require(accepted.accepted &&
                accepted.reason == lane::FailOpenReason::kNone &&
                accepted.legacy_empty_row_result == nullptr,
            "valid frontier lane rejected");
    require(accepted.validated.total_candidate_count == 17u &&
                accepted.validated.tested_negative_count == 7u &&
                accepted.validated.explicitly_verified_count == 4u &&
                accepted.validated.certificate_accounted_count == 6u &&
                accepted.validated.qualifying_bracket_count == 2u &&
                accepted.validated.brackets.size() == 6u,
            "accepted frontier conservation/counts mismatch");
    require(oracle.candidate_verifier_calls_ == 4u &&
                oracle.negative_replay_calls_ == 1u,
            "negative compaction regressed to one exact call per negative");
    require(std::memcmp(&legacy, &legacy_before, sizeof(legacy)) == 0,
            "accepted frontier lane mutated legacy state");
    ++gates;

    gm_gpu_job_v2 not_negotiated = job;
    not_negotiated.dispatch_flags &= ~lane::kJobAcceptFlag;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, not_negotiated, domain, encoded,
                         oracle, legacy),
                     lane::FailOpenReason::kNotNegotiated,
                     legacy, legacy_before);
    ++gates;

    gm_gpu_result_v2 stale_envelope = encoded;
    --stale_envelope.work.generation;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, stale_envelope,
                         oracle, legacy),
                     lane::FailOpenReason::kStaleWork,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload stale_payload = payload;
    --stale_payload.generation;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encode(job, stale_payload),
                         oracle, legacy),
                     lane::FailOpenReason::kStaleWork,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload wrong_domain = payload;
    wrong_domain.domain_identity ^= 1u;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encode(job, wrong_domain),
                         oracle, legacy),
                     lane::FailOpenReason::kDomainIdentityMismatch,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload reordered = payload;
    std::swap(reordered.proposals[0], reordered.proposals[1]);
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encode(job, reordered),
                         oracle, legacy),
                     lane::FailOpenReason::kProposalOrderMismatch,
                     legacy, legacy_before);
    ++gates;

    Oracle pseudoprime_oracle = oracle;
    pseudoprime_oracle.force_first_pseudoprime_ = true;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encoded,
                         pseudoprime_oracle, legacy),
                     lane::FailOpenReason::kExactDecisionMismatch,
                     legacy, legacy_before);
    ++gates;

    Oracle unavailable = oracle;
    unavailable.candidate_verifier_available_ = false;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encoded,
                         unavailable, legacy),
                     lane::FailOpenReason::kVerifierUnavailable,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload bad_certificate = payload;
    bad_certificate.certified_spans[2].certificate_identity ^= 1u;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain,
                         encode(job, bad_certificate), oracle, legacy),
                     lane::FailOpenReason::kCertificateMismatch,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload bad_negative_certificate = payload;
    bad_negative_certificate.negative_certificate_identity ^= 1u;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain,
                         encode(job, bad_negative_certificate),
                         oracle, legacy),
                     lane::FailOpenReason::kCertificateMismatch,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload overlap = payload;
    overlap.certified_spans[0].first_candidate_ordinal = 0u;
    overlap.certified_spans[0].certificate_identity =
        span_certificate(0u, 0u, 1u);
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encode(job, overlap),
                         oracle, legacy),
                     lane::FailOpenReason::kConservationMismatch,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload incomplete = payload;
    incomplete.certified_spans.pop_back();
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encode(job, incomplete),
                         oracle, legacy),
                     lane::FailOpenReason::kIncomplete,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload bad_anchor = payload;
    bad_anchor.brackets[1].right_anchor_proposal = 2u;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, encode(job, bad_anchor),
                         oracle, legacy),
                     lane::FailOpenReason::kBracketMismatch,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload bad_bracket_decision = payload;
    bad_bracket_decision.brackets[0].claimed_decision =
        lane::ExactBracketDecision::kBelowTarget;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain,
                         encode(job, bad_bracket_decision), oracle, legacy),
                     lane::FailOpenReason::kBracketMismatch,
                     legacy, legacy_before);
    ++gates;

    lane::FrontierProducerPayload wrong_conservation = payload;
    --wrong_conservation.certified_candidate_count;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain,
                         encode(job, wrong_conservation), oracle, legacy),
                     lane::FailOpenReason::kConservationMismatch,
                     legacy, legacy_before);
    ++gates;

    gm_gpu_result_v2 truncated = encoded;
    --truncated.blocker_count;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, truncated,
                         oracle, legacy),
                     lane::FailOpenReason::kMalformedPayload,
                     legacy, legacy_before);
    ++gates;

    gm_gpu_result_v2 corrupted = encoded;
    std::uint8_t* payload_bytes =
        reinterpret_cast<std::uint8_t*>(&corrupted) +
        GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET;
    payload_bytes[static_cast<std::size_t>(corrupted.blocker_count) * 4u - 1u]
        ^= 0x80u;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, corrupted,
                         oracle, legacy),
                     lane::FailOpenReason::kMalformedPayload,
                     legacy, legacy_before);
    ++gates;

    gm_gpu_result_v2 malformed_envelope = encoded;
    malformed_envelope.result_flags |=
        GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         enabled, job, domain, malformed_envelope,
                         oracle, legacy),
                     lane::FailOpenReason::kMalformedEnvelope,
                     legacy, legacy_before);
    ++gates;

    /* Real C4 payload economics: 2160 terminal bits plus sparse anchors. */
    lane::FrontierProducerPayload c4_shape = payload;
    c4_shape.tested_negative_bitmap.assign(270u, 0u);
    c4_shape.proposals.resize(14u);
    c4_shape.certified_spans.resize(32u);
    c4_shape.brackets.resize(16u);
    const gm_gpu_result_v2 c4_encoded = encode(job, c4_shape);
    const std::uint32_t c4_bytes = c4_encoded.blocker_count * 4u;
    require(c4_bytes <= GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES,
            "compact C4 frontier does not fit fixed ABI payload");
    ++gates;

    lane::FrontierProducerPayload over_capacity = c4_shape;
    over_capacity.brackets.resize(300u);
    gm_gpu_result_v2 capacity_destination;
    std::memset(&capacity_destination, 0x5a,
                sizeof(capacity_destination));
    const gm_gpu_result_v2 capacity_before = capacity_destination;
    require(!lane::encode_frontier_result(
                enabled, job, over_capacity, &capacity_destination),
            "oversized frontier silently truncated");
    require(std::memcmp(&capacity_destination, &capacity_before,
                        sizeof(capacity_destination)) == 0,
            "oversized frontier mutated destination");
    ++gates;

    std::cout << "status=PASS"
              << " gates=" << gates
              << " rows=" << accepted.validated.brackets.size() / 3u
              << " candidates="
              << accepted.validated.total_candidate_count
              << " tested_negative="
              << accepted.validated.tested_negative_count
              << " proposals="
              << accepted.validated.explicitly_verified_count
              << " certified="
              << accepted.validated.certificate_accounted_count
              << " brackets=" << accepted.validated.brackets.size()
              << " qualifying="
              << accepted.validated.qualifying_bracket_count
              << " c4_payload_bytes=" << c4_bytes
              << " exact_anchor_calls=4"
              << " negative_replay_calls=1"
              << " boundary_fallback=1"
              << " fallback_scope=whole_job"
              << " legacy_untouched=1"
              << " default_off=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "status=FAIL error=" << error.what() << '\n';
    return 1;
  }
}
