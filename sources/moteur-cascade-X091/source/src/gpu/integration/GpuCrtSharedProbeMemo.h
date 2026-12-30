#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace gapminer {
namespace gpu {
namespace shared_probe_memo {

constexpr std::size_t kMaximumCandidateBytes = 96u;

// The exact candidate bytes are part of the key. A digest is audit telemetry,
// never identity authority.
struct ProbeKey {
  std::uint64_t generation = 0u;
  std::uint64_t work_identity = 0u;
  std::uint64_t crt_identity = 0u;
  std::uint64_t domain_identity = 0u;
  std::uint32_t predicate_id = 0u;
  std::uint32_t backend_id = 0u;
  std::uint32_t semantic_version = 0u;
  std::uint32_t value_size = 0u;
  std::array<std::uint8_t, kMaximumCandidateBytes> value{};
};

inline bool operator==(const ProbeKey& left, const ProbeKey& right) noexcept {
  return left.generation == right.generation &&
      left.work_identity == right.work_identity &&
      left.crt_identity == right.crt_identity &&
      left.domain_identity == right.domain_identity &&
      left.predicate_id == right.predicate_id &&
      left.backend_id == right.backend_id &&
      left.semantic_version == right.semantic_version &&
      left.value_size == right.value_size && left.value == right.value;
}

inline bool operator<(const ProbeKey& left, const ProbeKey& right) noexcept {
  return std::tie(left.generation, left.work_identity, left.crt_identity,
                  left.domain_identity, left.predicate_id, left.backend_id,
                  left.semantic_version, left.value_size, left.value) <
      std::tie(right.generation, right.work_identity, right.crt_identity,
               right.domain_identity, right.predicate_id, right.backend_id,
               right.semantic_version, right.value_size, right.value);
}

struct ProbeRequest {
  ProbeKey key{};
  std::uint64_t request_ordinal = 0u;
  std::uint64_t range_identity = 0u;
  std::uint32_t candidate_index = 0u;
};

enum class ProbeVerdict : std::uint8_t {
  authenticated_composite = 0u,
  provisional_positive = 1u,
};

struct ProbeAnswer {
  ProbeKey key{};
  ProbeVerdict verdict = ProbeVerdict::authenticated_composite;
  bool authenticated = false;
};

struct ProbeTerminal {
  ProbeKey key{};
  std::uint64_t request_ordinal = 0u;
  std::uint64_t range_identity = 0u;
  std::uint32_t candidate_index = 0u;
  ProbeVerdict verdict = ProbeVerdict::authenticated_composite;
};

inline bool operator==(const ProbeTerminal& left,
                       const ProbeTerminal& right) noexcept {
  return left.key == right.key &&
      left.request_ordinal == right.request_ordinal &&
      left.range_identity == right.range_identity &&
      left.candidate_index == right.candidate_index &&
      left.verdict == right.verdict;
}

struct MemoLimits {
  std::size_t maximum_requests = 4096u;
  std::size_t maximum_unique_probes = 4096u;
  std::size_t maximum_aliases_per_probe = 64u;
};

enum class MemoStatus : std::uint32_t {
  open = 0u,
  ready = 1u,
  committed = 2u,
  fallback = 3u,
};

enum class FallbackReason : std::uint32_t {
  none = 0u,
  invalid_request = 1u,
  capacity_overflow = 2u,
  duplicate_alias_identity = 3u,
  stale_transaction = 4u,
  malformed_answer = 5u,
  answer_key_mismatch = 6u,
  incomplete_answers = 7u,
  invalid_state = 8u,
};

struct MemoSummary {
  MemoStatus status = MemoStatus::open;
  FallbackReason fallback_reason = FallbackReason::none;
  std::uint64_t generation = 0u;
  std::uint64_t work_identity = 0u;
  std::size_t total_requests = 0u;
  std::size_t unique_probes = 0u;
  std::size_t aliases_saved = 0u;
  std::uint64_t request_digest = 0u;
  std::uint64_t terminal_digest = 0u;
};

namespace detail {

inline void digest_bytes(std::uint64_t* hash, const void* data,
                         std::size_t size) noexcept {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0u; i < size; ++i) {
    *hash ^= bytes[i];
    *hash *= UINT64_C(1099511628211);
  }
}

template <class Integer>
inline void digest_integer(std::uint64_t* hash, Integer value) noexcept {
  static_assert(std::is_integral<Integer>::value, "integer required");
  for (std::size_t i = 0u; i < sizeof(Integer); ++i) {
    const std::uint8_t byte = static_cast<std::uint8_t>(
        static_cast<typename std::make_unsigned<Integer>::type>(value) >>
        (8u * i));
    digest_bytes(hash, &byte, 1u);
  }
}

inline void digest_key(std::uint64_t* hash, const ProbeKey& key) noexcept {
  digest_integer(hash, key.generation);
  digest_integer(hash, key.work_identity);
  digest_integer(hash, key.crt_identity);
  digest_integer(hash, key.domain_identity);
  digest_integer(hash, key.predicate_id);
  digest_integer(hash, key.backend_id);
  digest_integer(hash, key.semantic_version);
  digest_integer(hash, key.value_size);
  digest_bytes(hash, key.value.data(), key.value_size);
}

inline bool valid_key(const ProbeKey& key) noexcept {
  if (key.generation == 0u || key.work_identity == 0u ||
      key.crt_identity == 0u || key.domain_identity == 0u ||
      key.predicate_id == 0u || key.backend_id == 0u ||
      key.semantic_version == 0u || key.value_size == 0u ||
      key.value_size > key.value.size()) {
    return false;
  }
  return std::all_of(key.value.begin() + key.value_size, key.value.end(),
                     [](std::uint8_t byte) { return byte == 0u; });
}

}  // namespace detail

inline std::uint64_t digest_terminals(
    const std::vector<ProbeTerminal>& terminals) noexcept {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  detail::digest_integer(&hash, terminals.size());
  for (const ProbeTerminal& terminal : terminals) {
    detail::digest_key(&hash, terminal.key);
    detail::digest_integer(&hash, terminal.request_ordinal);
    detail::digest_integer(&hash, terminal.range_identity);
    detail::digest_integer(&hash, terminal.candidate_index);
    detail::digest_integer(
        &hash, static_cast<std::uint8_t>(terminal.verdict));
  }
  return hash;
}

// Thread-safe transaction builder. Requests may arrive concurrently, but the
// explicit ordinal determines the published order. No terminal is observable
// until every unique answer has been authenticated and matched exactly.
class GpuCrtSharedProbeMemo final {
 public:
  explicit GpuCrtSharedProbeMemo(MemoLimits limits) : limits_(limits) {
    if (limits_.maximum_requests == 0u ||
        limits_.maximum_unique_probes == 0u ||
        limits_.maximum_aliases_per_probe == 0u) {
      status_ = MemoStatus::fallback;
      fallback_reason_ = FallbackReason::capacity_overflow;
    }
  }

  GpuCrtSharedProbeMemo(const GpuCrtSharedProbeMemo&) = delete;
  GpuCrtSharedProbeMemo& operator=(const GpuCrtSharedProbeMemo&) = delete;

  bool add_request(const ProbeRequest& request) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_ != MemoStatus::open)
      return fail_locked(FallbackReason::invalid_state);
    if (!detail::valid_key(request.key) || request.range_identity == 0u)
      return fail_locked(FallbackReason::invalid_request);
    if (pending_.size() >= limits_.maximum_requests)
      return fail_locked(FallbackReason::capacity_overflow);
    pending_.push_back(request);
    return true;
  }

  bool seal() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_ != MemoStatus::open || pending_.empty())
      return fail_locked(FallbackReason::invalid_state);
    ordered_ = pending_;
    std::sort(ordered_.begin(), ordered_.end(),
              [](const ProbeRequest& left, const ProbeRequest& right) {
                return left.request_ordinal < right.request_ordinal;
              });
    std::set<std::pair<std::uint64_t, std::uint32_t>> alias_identities;
    std::map<ProbeKey, std::size_t> key_to_unique;
    std::vector<std::size_t> alias_counts;
    request_to_unique_.clear();
    unique_probes_.clear();
    request_to_unique_.reserve(ordered_.size());
    for (std::size_t i = 0u; i < ordered_.size(); ++i) {
      if (i != 0u && ordered_[i - 1u].request_ordinal ==
                        ordered_[i].request_ordinal) {
        return fail_locked(FallbackReason::duplicate_alias_identity);
      }
      const auto alias = std::make_pair(ordered_[i].range_identity,
                                        ordered_[i].candidate_index);
      if (!alias_identities.insert(alias).second)
        return fail_locked(FallbackReason::duplicate_alias_identity);
      if (i == 0u) {
        generation_ = ordered_[i].key.generation;
        work_identity_ = ordered_[i].key.work_identity;
      } else if (ordered_[i].key.generation != generation_ ||
                 ordered_[i].key.work_identity != work_identity_) {
        return fail_locked(FallbackReason::invalid_request);
      }
      auto found = key_to_unique.find(ordered_[i].key);
      std::size_t unique_index = 0u;
      if (found == key_to_unique.end()) {
        if (unique_probes_.size() >= limits_.maximum_unique_probes)
          return fail_locked(FallbackReason::capacity_overflow);
        unique_index = unique_probes_.size();
        key_to_unique.emplace(ordered_[i].key, unique_index);
        unique_probes_.push_back(ordered_[i].key);
        alias_counts.push_back(1u);
      } else {
        unique_index = found->second;
        if (++alias_counts[unique_index] > limits_.maximum_aliases_per_probe)
          return fail_locked(FallbackReason::capacity_overflow);
      }
      request_to_unique_.push_back(unique_index);
    }
    request_digest_ = digest_requests_locked();
    status_ = MemoStatus::ready;
    return true;
  }

  std::vector<ProbeKey> unique_probes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_ != MemoStatus::ready && status_ != MemoStatus::committed)
      return {};
    return unique_probes_;
  }

  bool commit(std::uint64_t current_generation,
              std::uint64_t current_work_identity,
              const std::vector<ProbeAnswer>& answers) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_ != MemoStatus::ready)
      return fail_locked(FallbackReason::invalid_state);
    if (current_generation != generation_ ||
        current_work_identity != work_identity_) {
      return fail_locked(FallbackReason::stale_transaction);
    }
    if (answers.size() != unique_probes_.size())
      return fail_locked(FallbackReason::incomplete_answers);
    std::map<ProbeKey, ProbeVerdict> verdicts;
    for (const ProbeAnswer& answer : answers) {
      if (!answer.authenticated || !detail::valid_key(answer.key))
        return fail_locked(FallbackReason::malformed_answer);
      if (std::find(unique_probes_.begin(), unique_probes_.end(), answer.key) ==
          unique_probes_.end()) {
        return fail_locked(FallbackReason::answer_key_mismatch);
      }
      if (!verdicts.emplace(answer.key, answer.verdict).second)
        return fail_locked(FallbackReason::malformed_answer);
    }
    if (verdicts.size() != unique_probes_.size())
      return fail_locked(FallbackReason::incomplete_answers);

    std::vector<ProbeTerminal> candidate_terminals;
    candidate_terminals.reserve(ordered_.size());
    for (std::size_t i = 0u; i < ordered_.size(); ++i) {
      const ProbeRequest& request = ordered_[i];
      const auto verdict = verdicts.find(request.key);
      if (verdict == verdicts.end())
        return fail_locked(FallbackReason::incomplete_answers);
      candidate_terminals.push_back(
          {request.key, request.request_ordinal, request.range_identity,
           request.candidate_index, verdict->second});
    }
    terminals_.swap(candidate_terminals);
    terminal_digest_ = digest_terminals(terminals_);
    status_ = MemoStatus::committed;
    return true;
  }

  MemoSummary summary() const {
    std::lock_guard<std::mutex> lock(mutex_);
    MemoSummary output;
    output.status = status_;
    output.fallback_reason = fallback_reason_;
    output.generation = generation_;
    output.work_identity = work_identity_;
    output.total_requests = ordered_.empty() ? pending_.size() : ordered_.size();
    output.unique_probes = unique_probes_.size();
    output.aliases_saved = output.total_requests >= output.unique_probes
        ? output.total_requests - output.unique_probes
        : 0u;
    output.request_digest = request_digest_;
    output.terminal_digest = terminal_digest_;
    return output;
  }

  std::vector<ProbeTerminal> terminals() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_ == MemoStatus::committed ? terminals_
                                            : std::vector<ProbeTerminal>{};
  }

 private:
  bool fail_locked(FallbackReason reason) {
    status_ = MemoStatus::fallback;
    fallback_reason_ = reason;
    terminals_.clear();
    terminal_digest_ = 0u;
    return false;
  }

  std::uint64_t digest_requests_locked() const noexcept {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    detail::digest_integer(&hash, ordered_.size());
    for (const ProbeRequest& request : ordered_) {
      detail::digest_key(&hash, request.key);
      detail::digest_integer(&hash, request.request_ordinal);
      detail::digest_integer(&hash, request.range_identity);
      detail::digest_integer(&hash, request.candidate_index);
    }
    return hash;
  }

  mutable std::mutex mutex_;
  MemoLimits limits_{};
  MemoStatus status_ = MemoStatus::open;
  FallbackReason fallback_reason_ = FallbackReason::none;
  std::uint64_t generation_ = 0u;
  std::uint64_t work_identity_ = 0u;
  std::uint64_t request_digest_ = 0u;
  std::uint64_t terminal_digest_ = 0u;
  std::vector<ProbeRequest> pending_;
  std::vector<ProbeRequest> ordered_;
  std::vector<ProbeKey> unique_probes_;
  std::vector<std::size_t> request_to_unique_;
  std::vector<ProbeTerminal> terminals_;
};

}  // namespace shared_probe_memo
}  // namespace gpu
}  // namespace gapminer
