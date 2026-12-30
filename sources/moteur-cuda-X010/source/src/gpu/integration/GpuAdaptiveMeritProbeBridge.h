#pragma once

#include "m19_multi_net_scheduler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace gapminer {
namespace gpu {
namespace merit_probe {

constexpr std::uint32_t kProbeVectorAbiV1 = 1u;
constexpr std::uint32_t kMaximumProbeVectorEntriesV1 = 64u;
constexpr std::uint32_t kProbeVectorRequestStopAtFirstProbable = 1u << 0u;
constexpr std::uint32_t kProbeVectorResponseTerminal = 1u << 0u;
constexpr std::uint32_t kProbeVectorResponseStoppedOnProbable = 1u << 1u;
constexpr std::uint32_t kProbeVectorResponseUnavailable = 1u << 2u;

// A vector entry keeps the scheduler identity and the production CRT address
// together.  The backend must consume entries in sequence order and stop at
// the first base-2 positive.  No value in this contract means EMPTY.
struct ProbeVectorEntryV1 {
  std::uint64_t range_identity = 0u;
  std::uint64_t hazard_index = 0u;
  std::uint32_t sequence = 0u;
  std::uint32_t net_id = 0u;
  std::uint32_t global_index = 0u;
  std::uint32_t left_anchor_index = 0u;
  std::uint32_t right_anchor_index = 0u;
  std::uint32_t blocker_offset = 0u;
  std::uint32_t reserved0 = 0u;
  std::uint32_t reserved1 = 0u;
};

struct ProbeVectorRequestV1 {
  std::uint32_t struct_size = sizeof(ProbeVectorRequestV1);
  std::uint32_t abi_version = kProbeVectorAbiV1;
  std::uint64_t generation = 0u;
  std::uint64_t batch_id = 0u;
  std::uint64_t requested_merit_q48 = 0u;
  std::uint64_t request_digest = 0u;
  std::uint32_t request_flags = kProbeVectorRequestStopAtFirstProbable;
  std::uint32_t probe_count = 0u;
  std::uint32_t reserved0 = 0u;
  std::uint32_t reserved1 = 0u;
  ProbeVectorEntryV1 probes[kMaximumProbeVectorEntriesV1]{};
};

// The response is deliberately a compact prefix receipt.  All tested entries
// before the optional final positive are authenticated composite decisions.
// The exact verifier owns the positive and every repair decision.
struct ProbeVectorResponseV1 {
  std::uint32_t struct_size = sizeof(ProbeVectorResponseV1);
  std::uint32_t abi_version = kProbeVectorAbiV1;
  std::uint64_t generation = 0u;
  std::uint64_t batch_id = 0u;
  std::uint64_t requested_merit_q48 = 0u;
  std::uint64_t request_digest = 0u;
  std::uint32_t response_flags = 0u;
  std::uint32_t requested_count = 0u;
  std::uint32_t tested_count = 0u;
  std::uint32_t sieve_rejected_count = 0u;
  std::uint32_t base2_tests = 0u;
  std::uint32_t base2_positive = 0u;
  std::uint32_t backend_errors = 0u;
  std::uint32_t reserved0 = 0u;
  std::uint64_t reserved1 = 0u;
  std::uint64_t reserved2 = 0u;
};

static_assert(sizeof(ProbeVectorEntryV1) == 48u,
              "unexpected merit probe-vector entry layout");
static_assert(sizeof(ProbeVectorRequestV1) == 3128u,
              "unexpected merit probe-vector request layout");
static_assert(sizeof(ProbeVectorResponseV1) == 88u,
              "unexpected merit probe-vector response layout");
static_assert(std::is_standard_layout<ProbeVectorEntryV1>::value &&
                  std::is_trivially_copyable<ProbeVectorEntryV1>::value &&
                  std::is_standard_layout<ProbeVectorRequestV1>::value &&
                  std::is_trivially_copyable<ProbeVectorRequestV1>::value &&
                  std::is_standard_layout<ProbeVectorResponseV1>::value &&
                  std::is_trivially_copyable<ProbeVectorResponseV1>::value,
              "merit probe-vector ABI is not POD-compatible");
static_assert(offsetof(ProbeVectorRequestV1, probes) == 56u &&
                  offsetof(ProbeVectorResponseV1, response_flags) == 40u,
              "unexpected merit probe-vector field offset");

struct ProbePhysicalAddress {
  std::uint64_t range_identity = 0u;
  std::uint64_t hazard_index = 0u;
  std::uint32_t blocker_offset = 0u;
};

struct AdaptiveNetSpec {
  std::uint64_t range_identity = 0u;
  // Complete means every possible prime between the anchors is represented;
  // omitted coordinates must carry an independently sound composite proof.
  std::vector<std::uint32_t> survivor_indices;
  frontier_m19::verified_anchor left_anchor{};
  frontier_m19::verified_anchor right_anchor{};
  std::uint64_t certified_target_q48 = 0u;
  bool survivor_set_is_complete = false;
  bool left_anchor_is_exact_prime = false;
  bool right_anchor_is_exact_prime = false;
};

struct ExactProbeAnswer {
  bool available = false;
  bool is_prime = false;
  std::uint64_t generation = 0u;
  std::uint64_t batch_id = 0u;
  std::uint64_t requested_merit_q48 = 0u;
  std::uint64_t request_digest = 0u;
  std::uint64_t range_identity = 0u;
  std::uint64_t hazard_index = 0u;
  std::uint32_t sequence = 0u;
  std::uint32_t net_id = 0u;
  std::uint32_t global_index = 0u;
  std::uint32_t blocker_offset = 0u;
  std::uint32_t safe_close_below_even = 0u;
};

enum class MeritDispositionKind : std::uint32_t {
  merit_rejected = 1u,
  gaps_to_examine = 2u,
  full_exact_fallback = 3u,
};

struct MeritDisposition {
  MeritDispositionKind kind = MeritDispositionKind::full_exact_fallback;
  std::uint32_t net_id = 0u;
  std::uint64_t range_identity = 0u;
  std::uint32_t left_index = 0u;
  std::uint32_t right_index = 0u;
};

enum class BridgeCompletion : std::uint32_t {
  exact_complete = 1u,
  full_exact_fallback = 2u,
};

struct ProbeBridgeCounters {
  std::uint64_t vector_jobs_submitted = 0u;
  std::uint64_t vector_jobs_completed = 0u;
  std::uint64_t vector_jobs_invalid_or_unavailable = 0u;
  std::uint64_t vector_entries_requested = 0u;
  std::uint64_t vector_entries_discarded_untested = 0u;
  std::uint64_t vector_entries_without_valid_receipt = 0u;
  std::uint64_t prefilter_coordinates_tested = 0u;
  std::uint64_t sieve_rejected = 0u;
  std::uint64_t base2_tests = 0u;
  std::uint64_t base2_positive = 0u;
  std::uint64_t exact_verifier_calls = 0u;
  std::uint64_t exact_primes = 0u;
  std::uint64_t exact_composites = 0u;
  std::uint64_t exact_verifier_invalid_or_unavailable = 0u;
  std::uint64_t repair_vectors_attempted = 0u;
  std::uint64_t repaired_vectors = 0u;
  std::uint64_t repair_vectors_failed = 0u;
  std::uint64_t repair_exact_calls = 0u;
  std::uint64_t repaired_coordinates = 0u;
  std::uint64_t anchor_certificates_rejected = 0u;
  std::uint64_t full_exact_fallbacks = 0u;
  std::uint64_t scheduler_survivors = 0u;
  std::uint64_t scheduler_probes_committed = 0u;
  std::uint64_t scheduler_probes_aborted = 0u;
  std::uint64_t scheduler_probes_deleted_by_merit = 0u;
  std::uint64_t merit_rejected_intervals = 0u;
  std::uint64_t gaps_to_examine = 0u;
  std::uint64_t abi_request_bytes = 0u;
  std::uint64_t abi_response_bytes = 0u;
};

struct ProbeBridgeResult {
  BridgeCompletion completion = BridgeCompletion::full_exact_fallback;
  std::uint64_t requested_merit_q48 = 0u;
  std::vector<MeritDisposition> dispositions;
  ProbeBridgeCounters counters;
};

namespace detail {

inline void checked_add(std::uint64_t* value,
                        std::uint64_t delta,
                        const char* message) {
  if (delta > (std::numeric_limits<std::uint64_t>::max)() - *value)
    throw std::overflow_error(message);
  *value += delta;
}

inline void digest_u64(std::uint64_t* hash, std::uint64_t value) {
  constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
  for (std::uint32_t byte = 0u; byte < 8u; ++byte) {
    *hash ^= static_cast<std::uint8_t>(value >> (8u * byte));
    *hash *= kFnvPrime;
  }
}

inline bool same_scheduled_probe(const frontier_m19::routed_probe& routed,
                                 const ProbeVectorEntryV1& entry) {
  return routed.net_id == entry.net_id &&
         routed.probe.index == entry.global_index &&
         routed.probe.left_anchor == entry.left_anchor_index &&
         routed.probe.right_anchor == entry.right_anchor_index;
}

inline bool valid_exact_answer(const ExactProbeAnswer& answer,
                               const ProbeVectorRequestV1& request,
                               const ProbeVectorEntryV1& entry) {
  if (!answer.available || answer.generation != request.generation ||
      answer.batch_id != request.batch_id ||
      answer.requested_merit_q48 != request.requested_merit_q48 ||
      answer.request_digest != request.request_digest ||
      answer.range_identity != entry.range_identity ||
      answer.hazard_index != entry.hazard_index ||
      answer.sequence != entry.sequence || answer.net_id != entry.net_id ||
      answer.global_index != entry.global_index ||
      answer.blocker_offset != entry.blocker_offset)
    return false;
  if (answer.is_prime)
    return answer.safe_close_below_even >= 2u &&
           (answer.safe_close_below_even & 1u) == 0u;
  return answer.safe_close_below_even == 0u;
}

inline bool valid_response(const ProbeVectorRequestV1& request,
                           const ProbeVectorResponseV1& response) {
  constexpr std::uint32_t kAllowedFlags =
      kProbeVectorResponseTerminal |
      kProbeVectorResponseStoppedOnProbable |
      kProbeVectorResponseUnavailable;
  const std::uint64_t physically_accounted =
      static_cast<std::uint64_t>(response.sieve_rejected_count) +
      static_cast<std::uint64_t>(response.base2_tests);
  if (response.struct_size != sizeof(response) ||
      response.abi_version != kProbeVectorAbiV1 ||
      response.generation != request.generation ||
      response.batch_id != request.batch_id ||
      response.requested_merit_q48 != request.requested_merit_q48 ||
      response.request_digest != request.request_digest ||
      (response.response_flags & ~kAllowedFlags) != 0u ||
      (response.response_flags & kProbeVectorResponseTerminal) == 0u ||
      (response.response_flags & kProbeVectorResponseUnavailable) != 0u ||
      response.requested_count != request.probe_count ||
      response.tested_count == 0u ||
      response.tested_count > request.probe_count ||
      response.sieve_rejected_count > response.tested_count ||
      response.base2_tests > response.tested_count ||
      physically_accounted != response.tested_count ||
      response.base2_positive > response.base2_tests ||
      response.backend_errors != 0u || response.reserved0 != 0u ||
      response.reserved1 != 0u || response.reserved2 != 0u)
    return false;

  const bool stopped =
      (response.response_flags &
       kProbeVectorResponseStoppedOnProbable) != 0u;
  return stopped
             ? response.base2_positive == 1u
             : response.tested_count == request.probe_count &&
                   response.base2_positive == 0u;
}

inline bool counters_conserve(const ProbeBridgeCounters& counters) {
  return counters.vector_jobs_submitted ==
             counters.vector_jobs_completed +
                 counters.vector_jobs_invalid_or_unavailable &&
         counters.vector_entries_requested ==
             counters.prefilter_coordinates_tested +
                 counters.vector_entries_discarded_untested +
                 counters.vector_entries_without_valid_receipt &&
         counters.prefilter_coordinates_tested ==
             counters.sieve_rejected + counters.base2_tests &&
         counters.exact_verifier_calls ==
             counters.exact_primes + counters.exact_composites +
                 counters.exact_verifier_invalid_or_unavailable &&
         counters.exact_verifier_calls ==
             counters.base2_positive + counters.repair_exact_calls &&
         counters.repair_vectors_attempted ==
             counters.repaired_vectors + counters.repair_vectors_failed &&
         counters.prefilter_coordinates_tested +
                 counters.repaired_coordinates ==
             counters.scheduler_probes_committed +
                 counters.scheduler_probes_aborted;
}

}  // namespace detail

inline std::uint64_t probe_vector_request_digest(
    const ProbeVectorRequestV1& request) {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  detail::digest_u64(&hash, request.struct_size);
  detail::digest_u64(&hash, request.abi_version);
  detail::digest_u64(&hash, request.generation);
  detail::digest_u64(&hash, request.batch_id);
  detail::digest_u64(&hash, request.requested_merit_q48);
  detail::digest_u64(&hash, request.request_flags);
  detail::digest_u64(&hash, request.probe_count);
  detail::digest_u64(&hash, request.reserved0);
  detail::digest_u64(&hash, request.reserved1);
  for (std::uint32_t i = 0u; i < request.probe_count; ++i) {
    const ProbeVectorEntryV1& entry = request.probes[i];
    detail::digest_u64(&hash, entry.range_identity);
    detail::digest_u64(&hash, entry.hazard_index);
    detail::digest_u64(&hash, entry.sequence);
    detail::digest_u64(&hash, entry.net_id);
    detail::digest_u64(&hash, entry.global_index);
    detail::digest_u64(&hash, entry.left_anchor_index);
    detail::digest_u64(&hash, entry.right_anchor_index);
    detail::digest_u64(&hash, entry.blocker_offset);
    detail::digest_u64(&hash, entry.reserved0);
    detail::digest_u64(&hash, entry.reserved1);
  }
  return hash;
}

template <class CoordinateResolver,
          class VectorDispatcher,
          class ExactVerifier,
          class AnchorCertificateValidator>
ProbeBridgeResult run_adaptive_merit_probe_bridge(
    std::uint64_t generation,
    std::uint64_t requested_merit_q48,
    const std::vector<AdaptiveNetSpec>& specs,
    std::uint32_t maximum_entries_per_vector,
    CoordinateResolver coordinate_resolver,
    VectorDispatcher vector_dispatcher,
    ExactVerifier exact_verifier,
    AnchorCertificateValidator anchor_certificate_validator) {
  if (generation == 0u || requested_merit_q48 == 0u)
    throw std::invalid_argument("merit probe identity/target is zero");
  if (specs.empty())
    throw std::invalid_argument("merit probe bridge needs a net");
  if (maximum_entries_per_vector == 0u ||
      maximum_entries_per_vector > kMaximumProbeVectorEntriesV1)
    throw std::invalid_argument("merit probe-vector bound is invalid");

  ProbeBridgeResult result;
  result.requested_merit_q48 = requested_merit_q48;
  std::vector<frontier_m19::adaptive_prime_net> nets;
  std::vector<std::map<std::uint32_t, std::uint32_t>> exact_anchors;
  nets.reserve(specs.size());
  exact_anchors.resize(specs.size());
  std::set<std::uint64_t> range_identities;
  for (std::size_t i = 0u; i < specs.size(); ++i) {
    const AdaptiveNetSpec& spec = specs[i];
    bool anchors_validate = false;
    try {
      anchors_validate = anchor_certificate_validator(
                             static_cast<std::uint32_t>(i),
                             spec.range_identity, spec.left_anchor,
                             requested_merit_q48) &&
                         anchor_certificate_validator(
                             static_cast<std::uint32_t>(i),
                             spec.range_identity, spec.right_anchor,
                             requested_merit_q48);
    } catch (const std::exception&) {
      anchors_validate = false;
    } catch (...) {
      anchors_validate = false;
    }
    if (spec.certified_target_q48 != requested_merit_q48 ||
        !spec.survivor_set_is_complete ||
        !spec.left_anchor_is_exact_prime ||
        !spec.right_anchor_is_exact_prime || !anchors_validate) {
      if (!anchors_validate)
        ++result.counters.anchor_certificates_rejected;
      result.completion = BridgeCompletion::full_exact_fallback;
      result.counters.full_exact_fallbacks = 1u;
      result.dispositions.push_back(
          {MeritDispositionKind::full_exact_fallback,
           static_cast<std::uint32_t>(i), spec.range_identity,
           spec.left_anchor.index, spec.right_anchor.index});
      if (!detail::counters_conserve(result.counters))
        throw std::logic_error(
            "merit probe preflight counter conservation failed");
      return result;
    }
    if (spec.range_identity == 0u ||
        !range_identities.insert(spec.range_identity).second)
      throw std::invalid_argument("merit probe range identity is invalid");
    nets.emplace_back(spec.survivor_indices,
                      spec.left_anchor, spec.right_anchor);
    exact_anchors[i].emplace(spec.left_anchor.index,
                             spec.left_anchor.safe_close_below_even);
    exact_anchors[i].emplace(spec.right_anchor.index,
                             spec.right_anchor.safe_close_below_even);
  }

  frontier_m19::multi_net_scheduler scheduler(std::move(nets));
  std::uint64_t next_batch_id = 1u;

  const auto fail_open = [&]() {
    result.completion = BridgeCompletion::full_exact_fallback;
    result.dispositions.clear();
    result.dispositions.push_back(
        {MeritDispositionKind::full_exact_fallback, 0u, 0u, 0u, 0u});
    ++result.counters.full_exact_fallbacks;
    if (!detail::counters_conserve(result.counters))
      throw std::logic_error(
          "merit probe fallback counter conservation failed");
    return result;
  };

  while (!scheduler.complete()) {
    ProbeVectorRequestV1 request;
    request.generation = generation;
    request.batch_id = next_batch_id++;
    request.requested_merit_q48 = requested_merit_q48;
    frontier_m19::multi_net_scheduler planning = scheduler;
    for (std::uint32_t slot = 0u;
         slot < maximum_entries_per_vector && !planning.complete(); ++slot) {
      const std::vector<frontier_m19::routed_probe> ready =
          planning.schedule_ready(1u);
      if (ready.size() != 1u)
        throw std::logic_error("merit probe planner stalled");
      const frontier_m19::routed_probe& routed = ready.front();
      if (routed.net_id >= specs.size())
        throw std::logic_error("merit probe planner emitted a foreign net");
      const ProbePhysicalAddress address =
          coordinate_resolver(routed.net_id, routed.probe);
      const AdaptiveNetSpec& spec = specs[routed.net_id];
      if (address.range_identity != spec.range_identity)
        throw std::logic_error("merit probe physical range identity drift");
      ProbeVectorEntryV1& entry = request.probes[request.probe_count];
      entry.range_identity = address.range_identity;
      entry.hazard_index = address.hazard_index;
      entry.sequence = request.probe_count;
      entry.net_id = routed.net_id;
      entry.global_index = routed.probe.index;
      entry.left_anchor_index = routed.probe.left_anchor;
      entry.right_anchor_index = routed.probe.right_anchor;
      entry.blocker_offset = address.blocker_offset;
      ++request.probe_count;
      planning.apply_fermat_result(routed.probe.index, false);
    }
    if (request.probe_count == 0u)
      throw std::logic_error("merit probe bridge made no finite progress");
    request.request_digest = probe_vector_request_digest(request);

    ++result.counters.vector_jobs_submitted;
    detail::checked_add(&result.counters.vector_entries_requested,
                        request.probe_count,
                        "merit probe requested counter overflow");
    detail::checked_add(&result.counters.abi_request_bytes,
                        sizeof(request),
                        "merit probe request-byte counter overflow");

    ProbeVectorResponseV1 response;
    bool returned = false;
    try {
      response = vector_dispatcher(request);
      returned = true;
    } catch (const std::exception&) {
      returned = false;
    } catch (...) {
      returned = false;
    }
    if (returned)
      detail::checked_add(&result.counters.abi_response_bytes,
                          sizeof(response),
                          "merit probe response-byte counter overflow");

    const bool response_valid =
        returned && detail::valid_response(request, response);
    frontier_m19::multi_net_scheduler candidate = scheduler;
    auto candidate_anchors = exact_anchors;

    if (!response_valid) {
      ++result.counters.vector_jobs_invalid_or_unavailable;
      ++result.counters.repair_vectors_attempted;
      detail::checked_add(
          &result.counters.vector_entries_without_valid_receipt,
          request.probe_count,
          "merit probe unreceipted-entry counter overflow");
      bool repaired = true;
      std::uint64_t repaired_in_transaction = 0u;
      for (std::uint32_t i = 0u; i < request.probe_count; ++i) {
        const std::vector<frontier_m19::routed_probe> ready =
            candidate.schedule_ready(1u);
        if (ready.size() != 1u ||
            !detail::same_scheduled_probe(ready.front(), request.probes[i]))
          throw std::logic_error("merit probe repair route drift");
        ExactProbeAnswer answer;
        try {
          answer = exact_verifier(request, request.probes[i]);
        } catch (const std::exception&) {
          answer.available = false;
        } catch (...) {
          answer.available = false;
        }
        ++result.counters.exact_verifier_calls;
        ++result.counters.repair_exact_calls;
        if (!detail::valid_exact_answer(answer, request,
                                         request.probes[i])) {
          ++result.counters.exact_verifier_invalid_or_unavailable;
          repaired = false;
          break;
        }
        if (answer.is_prime)
          ++result.counters.exact_primes;
        else
          ++result.counters.exact_composites;
        if (answer.is_prime) {
          bool certificate_valid = false;
          try {
            certificate_valid = anchor_certificate_validator(
                request.probes[i].net_id,
                request.probes[i].range_identity,
                frontier_m19::verified_anchor{
                    request.probes[i].global_index,
                    answer.safe_close_below_even},
                requested_merit_q48);
          } catch (const std::exception&) {
            certificate_valid = false;
          } catch (...) {
            certificate_valid = false;
          }
          if (!certificate_valid) {
            ++result.counters.anchor_certificates_rejected;
            repaired = false;
            break;
          }
        }
        ++result.counters.repaired_coordinates;
        ++repaired_in_transaction;
        if (answer.is_prime) {
          candidate.apply_exact_result(
              request.probes[i].global_index, true,
              answer.safe_close_below_even);
          candidate_anchors[request.probes[i].net_id].emplace(
              request.probes[i].global_index,
              answer.safe_close_below_even);
          break;
        }
        candidate.apply_exact_result(request.probes[i].global_index, false);
      }
      if (!repaired) {
        ++result.counters.repair_vectors_failed;
        detail::checked_add(&result.counters.scheduler_probes_aborted,
                            repaired_in_transaction,
                            "merit probe aborted counter overflow");
        return fail_open();
      }
      ++result.counters.repaired_vectors;
      detail::checked_add(&result.counters.scheduler_probes_committed,
                          repaired_in_transaction,
                          "merit probe committed counter overflow");
    } else {
      ++result.counters.vector_jobs_completed;
      detail::checked_add(&result.counters.prefilter_coordinates_tested,
                          response.tested_count,
                          "merit probe tested counter overflow");
      detail::checked_add(&result.counters.sieve_rejected,
                          response.sieve_rejected_count,
                          "merit probe sieve counter overflow");
      detail::checked_add(&result.counters.base2_tests,
                          response.base2_tests,
                          "merit probe base2 counter overflow");
      detail::checked_add(&result.counters.base2_positive,
                          response.base2_positive,
                          "merit probe positive counter overflow");
      detail::checked_add(
          &result.counters.vector_entries_discarded_untested,
          static_cast<std::uint64_t>(request.probe_count) -
              response.tested_count,
          "merit probe discarded-entry counter overflow");
      const bool stopped =
          (response.response_flags &
           kProbeVectorResponseStoppedOnProbable) != 0u;
      for (std::uint32_t i = 0u; i < response.tested_count; ++i) {
        const std::vector<frontier_m19::routed_probe> ready =
            candidate.schedule_ready(1u);
        if (ready.size() != 1u ||
            !detail::same_scheduled_probe(ready.front(), request.probes[i]))
          throw std::logic_error("merit probe committed route drift");
        const bool probable = stopped && i + 1u == response.tested_count;
        if (!probable) {
          candidate.apply_fermat_result(
              request.probes[i].global_index, false);
          continue;
        }
        candidate.apply_fermat_result(
            request.probes[i].global_index, true);
        ExactProbeAnswer answer;
        try {
          answer = exact_verifier(request, request.probes[i]);
        } catch (const std::exception&) {
          answer.available = false;
        } catch (...) {
          answer.available = false;
        }
        ++result.counters.exact_verifier_calls;
        if (!detail::valid_exact_answer(answer, request,
                                         request.probes[i])) {
          ++result.counters.exact_verifier_invalid_or_unavailable;
          detail::checked_add(&result.counters.scheduler_probes_aborted,
                              response.tested_count,
                              "merit probe aborted counter overflow");
          return fail_open();
        }
        if (answer.is_prime)
          ++result.counters.exact_primes;
        else
          ++result.counters.exact_composites;
        if (answer.is_prime) {
          bool certificate_valid = false;
          try {
            certificate_valid = anchor_certificate_validator(
                request.probes[i].net_id,
                request.probes[i].range_identity,
                frontier_m19::verified_anchor{
                    request.probes[i].global_index,
                    answer.safe_close_below_even},
                requested_merit_q48);
          } catch (const std::exception&) {
            certificate_valid = false;
          } catch (...) {
            certificate_valid = false;
          }
          if (!certificate_valid) {
            ++result.counters.anchor_certificates_rejected;
            detail::checked_add(&result.counters.scheduler_probes_aborted,
                                response.tested_count,
                                "merit probe aborted counter overflow");
            return fail_open();
          }
        }
        if (answer.is_prime) {
          candidate.apply_exact_result(
              request.probes[i].global_index, true,
              answer.safe_close_below_even);
          candidate_anchors[request.probes[i].net_id].emplace(
              request.probes[i].global_index,
              answer.safe_close_below_even);
        } else {
          candidate.apply_exact_result(
              request.probes[i].global_index, false);
        }
      }
      detail::checked_add(&result.counters.scheduler_probes_committed,
                          response.tested_count,
                          "merit probe committed counter overflow");
    }

    scheduler = std::move(candidate);
    exact_anchors = std::move(candidate_anchors);
  }

  std::uint64_t scheduled_total = 0u;
  for (std::uint32_t net_id = 0u; net_id < specs.size(); ++net_id) {
    const frontier_m19::adaptive_prime_net& net = scheduler.net(net_id);
    detail::checked_add(&result.counters.scheduler_survivors,
                        net.stats().sieve_survivors,
                        "merit probe survivor counter overflow");
    detail::checked_add(&scheduled_total,
                        net.stats().fermat_tests_scheduled,
                        "merit probe scheduled counter overflow");
    detail::checked_add(
        &result.counters.scheduler_probes_deleted_by_merit,
        net.stats().fermat_tests_deleted_by_floor,
        "merit probe deleted counter overflow");
    std::set<std::pair<std::uint32_t, std::uint32_t>> exact_gaps;
    for (const frontier_m19::exact_gap& gap : net.exact_gaps())
      exact_gaps.emplace(gap.left_index, gap.right_index);

    const auto& anchors = exact_anchors[net_id];
    for (auto left = anchors.begin(), right = std::next(left);
         right != anchors.end(); ++left, ++right) {
      const std::uint64_t span =
          2u * static_cast<std::uint64_t>(right->first - left->first);
      const auto key = std::make_pair(left->first, right->first);
      if (span < left->second) {
        if (exact_gaps.count(key) != 0u)
          throw std::logic_error("merit-rejected interval leaked as a gap");
        result.dispositions.push_back(
            {MeritDispositionKind::merit_rejected, net_id,
             specs[net_id].range_identity, left->first, right->first});
        ++result.counters.merit_rejected_intervals;
      } else {
        if (exact_gaps.erase(key) != 1u)
          throw std::logic_error("gap-to-examine disposition was not exact");
        result.dispositions.push_back(
            {MeritDispositionKind::gaps_to_examine, net_id,
             specs[net_id].range_identity, left->first, right->first});
        ++result.counters.gaps_to_examine;
      }
    }
    if (!exact_gaps.empty())
      throw std::logic_error("scheduler gap lacked a bridge disposition");
  }

  std::uint64_t accounted_survivors =
      result.counters.scheduler_probes_committed;
  detail::checked_add(&accounted_survivors,
                      result.counters.scheduler_probes_deleted_by_merit,
                      "merit probe survivor-accounting overflow");
  if (!detail::counters_conserve(result.counters) ||
      result.counters.scheduler_probes_aborted != 0u ||
      scheduled_total != result.counters.scheduler_probes_committed ||
      result.counters.scheduler_survivors != accounted_survivors) {
    throw std::logic_error("merit probe bridge counter conservation failed");
  }
  result.completion = BridgeCompletion::exact_complete;
  return result;
}

}  // namespace merit_probe
}  // namespace gpu
}  // namespace gapminer
