#include "../src/gpu/integration/GpuAdaptiveMeritProbeBridge.h"
#include "../src/gpu/plugin/v2/gapminer_gpu_executor_abi_v2.h"
#include "pari_exact_runtime.h"

#include <algorithm>
#include <array>
#include <bcrypt.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#pragma comment(lib, "bcrypt.lib")

namespace {

namespace bridge = gapminer::gpu::merit_probe;
using Key = std::pair<std::uint32_t, std::uint32_t>;

constexpr std::uint64_t kTargetQ48 = UINT64_C(19) << 48u;
constexpr char kGoldenReceiptSha256[] =
    "53A4CFB13C1CEF807A52547507209B350C31ECF550B86A6ED93AB78D271BFA5D";
constexpr char kPariRuntimeSha256[] =
    "0A225B56851FE2DB6FFEC4E4553C666548960409C21318DD8F45069C8BEBF606";

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::string sha256_file(const std::filesystem::path& path) {
  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  std::vector<UCHAR> object;
  std::vector<UCHAR> digest;
  const auto close = [&]() {
    if (hash != nullptr) {
      BCryptDestroyHash(hash);
      hash = nullptr;
    }
    if (algorithm != nullptr) {
      BCryptCloseAlgorithmProvider(algorithm, 0u);
      algorithm = nullptr;
    }
  };
  try {
    require(BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(
                &algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0u)),
            "cannot open SHA-256 provider");
    DWORD object_bytes = 0u;
    DWORD digest_bytes = 0u;
    DWORD copied = 0u;
    require(BCRYPT_SUCCESS(BCryptGetProperty(
                algorithm, BCRYPT_OBJECT_LENGTH,
                reinterpret_cast<PUCHAR>(&object_bytes),
                sizeof(object_bytes), &copied, 0u)) &&
                copied == sizeof(object_bytes),
            "cannot query SHA-256 object size");
    require(BCRYPT_SUCCESS(BCryptGetProperty(
                algorithm, BCRYPT_HASH_LENGTH,
                reinterpret_cast<PUCHAR>(&digest_bytes),
                sizeof(digest_bytes), &copied, 0u)) &&
                copied == sizeof(digest_bytes) && digest_bytes == 32u,
            "cannot query SHA-256 digest size");
    object.resize(object_bytes);
    digest.resize(digest_bytes);
    require(BCRYPT_SUCCESS(BCryptCreateHash(
                algorithm, &hash, object.data(),
                static_cast<ULONG>(object.size()), nullptr, 0u, 0u)),
            "cannot create SHA-256 state");

    std::ifstream input(path, std::ios::binary);
    require(static_cast<bool>(input), "cannot open SHA-256 input");
    std::array<char, 65536u> buffer{};
    while (input) {
      input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
      const std::streamsize bytes = input.gcount();
      if (bytes != 0)
        require(BCRYPT_SUCCESS(BCryptHashData(
                    hash, reinterpret_cast<PUCHAR>(buffer.data()),
                    static_cast<ULONG>(bytes), 0u)),
                "cannot update SHA-256 state");
    }
    require(input.eof(), "SHA-256 input read failed");
    require(BCRYPT_SUCCESS(BCryptFinishHash(
                hash, digest.data(), static_cast<ULONG>(digest.size()), 0u)),
            "cannot finish SHA-256");
    std::ostringstream encoded;
    encoded << std::uppercase << std::hex << std::setfill('0');
    for (UCHAR byte : digest)
      encoded << std::setw(2) << static_cast<unsigned int>(byte);
    close();
    return encoded.str();
  } catch (...) {
    close();
    throw;
  }
}

struct Truth {
  std::set<Key> exact_primes;
  std::set<Key> base2_probables;
  std::uint32_t discovered_prime_threshold = 80u;
};

std::vector<std::uint32_t> consecutive(std::uint32_t begin,
                                       std::uint32_t end) {
  std::vector<std::uint32_t> values;
  for (std::uint32_t value = begin; value < end; ++value)
    values.push_back(value);
  return values;
}

bridge::ProbePhysicalAddress resolve_coordinate(
    const std::vector<bridge::AdaptiveNetSpec>& specs,
    std::uint32_t net_id,
    const frontier_m19::scheduled_probe& probe) {
  require(net_id < specs.size(), "resolver received a foreign net");
  return {specs[net_id].range_identity,
          UINT64_C(9000) + net_id,
          probe.index};
}

bridge::ProbeVectorResponseV1 evaluate_vector(
    const bridge::ProbeVectorRequestV1& request,
    const Truth& truth) {
  require(request.struct_size == sizeof(request) &&
              request.abi_version == bridge::kProbeVectorAbiV1 &&
              request.request_flags ==
                  bridge::kProbeVectorRequestStopAtFirstProbable &&
              request.probe_count != 0u &&
              request.probe_count <=
                  bridge::kMaximumProbeVectorEntriesV1 &&
              request.request_digest ==
                  bridge::probe_vector_request_digest(request),
          "dispatcher received an invalid request");

  bridge::ProbeVectorResponseV1 response;
  response.generation = request.generation;
  response.batch_id = request.batch_id;
  response.requested_merit_q48 = request.requested_merit_q48;
  response.request_digest = request.request_digest;
  response.response_flags = bridge::kProbeVectorResponseTerminal;
  response.requested_count = request.probe_count;
  for (std::uint32_t i = 0u; i < request.probe_count; ++i) {
    const bridge::ProbeVectorEntryV1& entry = request.probes[i];
    require(entry.sequence == i && entry.reserved0 == 0u &&
                entry.reserved1 == 0u,
            "dispatcher request order/reserved field drift");
    ++response.tested_count;
    const Key key{entry.net_id, entry.global_index};
    const bool probable = truth.base2_probables.count(key) != 0u;
    const bool sieve_rejected = !probable && entry.global_index % 11u == 0u;
    if (sieve_rejected) {
      ++response.sieve_rejected_count;
    } else {
      ++response.base2_tests;
      if (probable) {
        ++response.base2_positive;
        response.response_flags |=
            bridge::kProbeVectorResponseStoppedOnProbable;
        break;
      }
    }
  }
  return response;
}

bridge::ExactProbeAnswer exact_answer(
    const bridge::ProbeVectorRequestV1& request,
    const bridge::ProbeVectorEntryV1& entry,
    const Truth& truth,
    bool available = true) {
  const bool prime =
      truth.exact_primes.count({entry.net_id, entry.global_index}) != 0u;
  bridge::ExactProbeAnswer answer;
  answer.available = available;
  answer.is_prime = prime;
  answer.generation = request.generation;
  answer.batch_id = request.batch_id;
  answer.requested_merit_q48 = request.requested_merit_q48;
  answer.request_digest = request.request_digest;
  answer.range_identity = entry.range_identity;
  answer.hazard_index = entry.hazard_index;
  answer.sequence = entry.sequence;
  answer.net_id = entry.net_id;
  answer.global_index = entry.global_index;
  answer.blocker_offset = entry.blocker_offset;
  answer.safe_close_below_even =
      prime ? truth.discovered_prime_threshold : 0u;
  return answer;
}

bool validate_anchor_certificate(
    const std::vector<bridge::AdaptiveNetSpec>& specs,
    const Truth& truth,
    std::uint32_t net_id,
    std::uint64_t range_identity,
    const frontier_m19::verified_anchor& anchor,
    std::uint64_t requested_merit_q48) {
  if (net_id >= specs.size() || requested_merit_q48 != kTargetQ48 ||
      range_identity != specs[net_id].range_identity ||
      anchor.safe_close_below_even != truth.discovered_prime_threshold)
    return false;
  if (anchor.index == specs[net_id].left_anchor.index ||
      anchor.index == specs[net_id].right_anchor.index)
    return true;
  return truth.exact_primes.count({net_id, anchor.index}) != 0u;
}

bool same_disposition(const bridge::MeritDisposition& left,
                      const bridge::MeritDisposition& right) {
  return left.kind == right.kind && left.net_id == right.net_id &&
         left.range_identity == right.range_identity &&
         left.left_index == right.left_index &&
         left.right_index == right.right_index;
}

struct ScalarReference {
  std::vector<bridge::MeritDisposition> dispositions;
  std::uint64_t probes = 0u;
};

ScalarReference scalar_reference(
    const std::vector<bridge::AdaptiveNetSpec>& specs,
    const Truth& truth) {
  std::vector<frontier_m19::adaptive_prime_net> nets;
  std::vector<std::map<std::uint32_t, std::uint32_t>> anchors(specs.size());
  for (std::size_t i = 0u; i < specs.size(); ++i) {
    nets.emplace_back(specs[i].survivor_indices,
                      specs[i].left_anchor, specs[i].right_anchor);
    anchors[i].emplace(specs[i].left_anchor.index,
                       specs[i].left_anchor.safe_close_below_even);
    anchors[i].emplace(specs[i].right_anchor.index,
                       specs[i].right_anchor.safe_close_below_even);
  }
  frontier_m19::multi_net_scheduler scheduler(std::move(nets));
  ScalarReference output;
  while (!scheduler.complete()) {
    const auto ready = scheduler.schedule_ready(1u);
    require(ready.size() == 1u, "scalar reference stalled");
    const auto& routed = ready.front();
    const Key key{routed.net_id, routed.probe.index};
    const bool probable = truth.base2_probables.count(key) != 0u;
    scheduler.apply_fermat_result(routed.probe.index, probable);
    ++output.probes;
    if (!probable) continue;
    const bool prime = truth.exact_primes.count(key) != 0u;
    scheduler.apply_exact_result(
        routed.probe.index, prime,
        prime ? truth.discovered_prime_threshold : 0u);
    if (prime)
      anchors[routed.net_id].emplace(
          routed.probe.index, truth.discovered_prime_threshold);
  }

  for (std::uint32_t net_id = 0u; net_id < specs.size(); ++net_id) {
    std::set<std::pair<std::uint32_t, std::uint32_t>> gaps;
    for (const auto& gap : scheduler.net(net_id).exact_gaps())
      gaps.emplace(gap.left_index, gap.right_index);
    const auto& net_anchors = anchors[net_id];
    for (auto left = net_anchors.begin(), right = std::next(left);
         right != net_anchors.end(); ++left, ++right) {
      const std::uint64_t span =
          2u * static_cast<std::uint64_t>(right->first - left->first);
      const bool rejected = span < left->second;
      const auto key = std::make_pair(left->first, right->first);
      require(rejected ? gaps.count(key) == 0u : gaps.erase(key) == 1u,
              "scalar disposition/scheduler mismatch");
      output.dispositions.push_back(
          {rejected ? bridge::MeritDispositionKind::merit_rejected
                    : bridge::MeritDispositionKind::gaps_to_examine,
           net_id, specs[net_id].range_identity,
           left->first, right->first});
    }
    require(gaps.empty(), "scalar scheduler left an unmatched gap");
  }
  return output;
}

void require_same_dispositions(
    const std::vector<bridge::MeritDisposition>& left,
    const std::vector<bridge::MeritDisposition>& right,
    const char* message) {
  require(left.size() == right.size(), message);
  for (std::size_t i = 0u; i < left.size(); ++i)
    require(same_disposition(left[i], right[i]), message);
}

void require_counter_conservation(
    const bridge::ProbeBridgeResult& result) {
  const auto& counters = result.counters;
  require(counters.vector_jobs_submitted ==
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
                  counters.repaired_vectors +
                      counters.repair_vectors_failed &&
              counters.scheduler_probes_committed +
                      counters.scheduler_probes_aborted ==
                  counters.prefilter_coordinates_tested +
                      counters.repaired_coordinates,
          "bridge counter conservation mismatch");
  if (result.completion == bridge::BridgeCompletion::exact_complete)
    require(counters.scheduler_probes_aborted == 0u &&
                counters.scheduler_survivors ==
                    counters.scheduler_probes_committed +
                        counters.scheduler_probes_deleted_by_merit,
            "exact bridge scheduler conservation mismatch");
}

void require_exact_gap_oracle(
    const std::vector<bridge::AdaptiveNetSpec>& specs,
    const Truth& truth,
    const bridge::ProbeBridgeResult& result) {
  std::set<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>>
      expected_gaps;
  for (std::uint32_t net_id = 0u; net_id < specs.size(); ++net_id) {
    std::map<std::uint32_t, std::uint32_t> exact;
    exact.emplace(specs[net_id].left_anchor.index,
                  specs[net_id].left_anchor.safe_close_below_even);
    exact.emplace(specs[net_id].right_anchor.index,
                  specs[net_id].right_anchor.safe_close_below_even);
    for (const Key& key : truth.exact_primes) {
      if (key.first == net_id)
        exact.emplace(key.second, truth.discovered_prime_threshold);
    }
    for (auto left = exact.begin(), right = std::next(left);
         right != exact.end(); ++left, ++right) {
      const std::uint64_t span =
          2u * static_cast<std::uint64_t>(right->first - left->first);
      if (span >= left->second)
        expected_gaps.emplace(net_id, left->first, right->first);
    }
  }

  std::set<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>>
      actual_gaps;
  std::vector<std::uint32_t> last_right(specs.size(), 0u);
  std::vector<bool> have_interval(specs.size(), false);
  for (const auto& disposition : result.dispositions) {
    require(disposition.net_id < specs.size() &&
                disposition.range_identity ==
                    specs[disposition.net_id].range_identity &&
                disposition.left_index < disposition.right_index,
            "bridge disposition identity/range is invalid");
    if (!have_interval[disposition.net_id]) {
      require(disposition.left_index ==
                  specs[disposition.net_id].left_anchor.index,
              "bridge disposition coverage lost its left boundary");
      have_interval[disposition.net_id] = true;
    } else {
      require(disposition.left_index == last_right[disposition.net_id],
              "bridge disposition coverage has a gap/overlap");
    }
    last_right[disposition.net_id] = disposition.right_index;
    if (disposition.kind == bridge::MeritDispositionKind::gaps_to_examine)
      actual_gaps.emplace(disposition.net_id,
                          disposition.left_index,
                          disposition.right_index);
    if (disposition.kind == bridge::MeritDispositionKind::merit_rejected) {
      std::map<std::uint32_t, std::uint32_t> exact;
      exact.emplace(specs[disposition.net_id].left_anchor.index,
                    specs[disposition.net_id]
                        .left_anchor.safe_close_below_even);
      exact.emplace(specs[disposition.net_id].right_anchor.index,
                    specs[disposition.net_id]
                        .right_anchor.safe_close_below_even);
      for (const Key& key : truth.exact_primes) {
        if (key.first == disposition.net_id)
          exact.emplace(key.second, truth.discovered_prime_threshold);
      }
      auto left = exact.find(disposition.left_index);
      const auto end = exact.find(disposition.right_index);
      require(left != exact.end() && end != exact.end() && left != end,
              "MERIT_REJECTED endpoints are not exact primes");
      for (auto right = std::next(left);; ++left, ++right) {
        require(right != exact.end() &&
                    2u * static_cast<std::uint64_t>(right->first -
                                                   left->first) <
                        left->second,
                "MERIT_REJECTED contains an exact target-reaching gap");
        if (right == end) break;
      }
    }
    require(disposition.kind !=
                bridge::MeritDispositionKind::full_exact_fallback,
            "successful bridge emitted fallback/EMPTY-like output");
  }
  for (std::uint32_t net_id = 0u; net_id < specs.size(); ++net_id)
    require(have_interval[net_id] &&
                last_right[net_id] == specs[net_id].right_anchor.index,
            "bridge disposition coverage lost its right boundary");
  require(actual_gaps == expected_gaps,
          "bridge gaps differ from exhaustive exact-prime oracle");
}

bridge::ProbeBridgeResult run_normal(
    const std::vector<bridge::AdaptiveNetSpec>& specs,
    const Truth& truth,
    std::uint32_t vector_bound) {
  return bridge::run_adaptive_merit_probe_bridge(
      7u, kTargetQ48, specs, vector_bound,
      [&](std::uint32_t net_id,
          const frontier_m19::scheduled_probe& probe) {
        return resolve_coordinate(specs, net_id, probe);
      },
      [&](const bridge::ProbeVectorRequestV1& request) {
        return evaluate_vector(request, truth);
      },
      [&](const bridge::ProbeVectorRequestV1& request,
          const bridge::ProbeVectorEntryV1& entry) {
        return exact_answer(request, entry, truth);
      },
      [&](std::uint32_t net_id,
          std::uint64_t range_identity,
          const frontier_m19::verified_anchor& anchor,
          std::uint64_t target) {
        return validate_anchor_certificate(
            specs, truth, net_id, range_identity, anchor, target);
      });
}

void test_nontrivial_differential() {
  std::vector<bridge::AdaptiveNetSpec> specs;
  specs.push_back({101u, consecutive(1u, 120u),
                   {0u, 40u}, {120u, 40u}, kTargetQ48,
                   true, true, true});
  specs.push_back({102u, consecutive(1001u, 1140u),
                   {1000u, 40u}, {1140u, 40u}, kTargetQ48,
                   true, true, true});
  Truth truth;
  truth.discovered_prime_threshold = 40u;
  truth.exact_primes = {{0u, 18u}, {0u, 61u}, {0u, 100u},
                        {1u, 1025u}, {1u, 1100u}};
  truth.base2_probables = truth.exact_primes;
  truth.base2_probables.insert({0u, 7u});
  truth.base2_probables.insert({0u, 52u});
  truth.base2_probables.insert({1u, 1010u});

  const ScalarReference scalar = scalar_reference(specs, truth);
  const bridge::ProbeBridgeResult batched = run_normal(specs, truth, 32u);
  require(batched.completion == bridge::BridgeCompletion::exact_complete,
          "nontrivial bridge did not complete exactly");
  require_same_dispositions(batched.dispositions, scalar.dispositions,
                            "nontrivial scalar/vector disposition mismatch");
  require_exact_gap_oracle(specs, truth, batched);
  require_counter_conservation(batched);
  require(batched.counters.merit_rejected_intervals != 0u &&
              batched.counters.gaps_to_examine != 0u,
          "explicit MERIT_REJECTED/GAPS_TO_EXAMINE split was not exercised");
}

struct CostResult {
  std::uint64_t scalar_jobs = 0u;
  std::uint64_t vector_jobs = 0u;
  std::uint64_t old_d2h_bytes = 0u;
  std::uint64_t vector_d2h_bytes = 0u;
};

CostResult test_401_job_cost_removal() {
  const std::vector<bridge::AdaptiveNetSpec> specs = {
      {201u, consecutive(1u, 402u),
       {0u, 80u}, {402u, 80u}, kTargetQ48,
       true, true, true}};
  const Truth truth;
  const ScalarReference scalar = scalar_reference(specs, truth);
  const bridge::ProbeBridgeResult batched = run_normal(specs, truth, 64u);
  require(scalar.probes == 401u,
          "cost fixture no longer models 401 scalar jobs");
  require(batched.completion == bridge::BridgeCompletion::exact_complete &&
              batched.counters.scheduler_probes_committed == 401u &&
              batched.counters.vector_jobs_submitted == 7u,
          "bounded resume vector did not collapse 401 jobs to seven");
  require_same_dispositions(batched.dispositions, scalar.dispositions,
                            "401-job fixture changed exact disposition");
  require_exact_gap_oracle(specs, truth, batched);
  require_counter_conservation(batched);
  const std::uint64_t old_d2h =
      scalar.probes * sizeof(gm_gpu_result_v2);
  require(old_d2h == UINT64_C(4215312),
          "pinned ABI no longer reproduces the 4.2MB scalar cost");
  require(batched.counters.abi_response_bytes ==
              7u * sizeof(bridge::ProbeVectorResponseV1) &&
              batched.counters.abi_response_bytes * 1000u < old_d2h,
          "probe-vector response did not remove the D2H cost");

  return {scalar.probes, batched.counters.vector_jobs_submitted,
          old_d2h, batched.counters.abi_response_bytes};
}

std::uint64_t json_unsigned(const std::string& line,
                            const std::string& field) {
  std::size_t cursor = line.find(field);
  if (cursor == std::string::npos)
    throw std::runtime_error("golden receipt field is missing");
  cursor += field.size();
  const std::size_t begin = cursor;
  while (cursor < line.size() && line[cursor] >= '0' &&
         line[cursor] <= '9')
    ++cursor;
  if (cursor == begin)
    throw std::runtime_error("golden receipt integer is empty");
  return std::stoull(line.substr(begin, cursor - begin));
}

std::string json_string(const std::string& line,
                         const std::string& field) {
  std::size_t cursor = line.find(field);
  if (cursor == std::string::npos)
    throw std::runtime_error("golden receipt string field is missing");
  cursor += field.size();
  const std::size_t end = line.find('"', cursor);
  if (end == std::string::npos || end == cursor)
    throw std::runtime_error("golden receipt string is empty");
  return line.substr(cursor, end - cursor);
}

std::uint32_t hex_bit_length(const std::string& value) {
  require(value.size() > 2u && value[0] == '0' &&
              (value[1] == 'x' || value[1] == 'X'),
          "golden integer is not hexadecimal");
  std::size_t first = 2u;
  while (first < value.size() && value[first] == '0') ++first;
  require(first != value.size(), "golden integer is zero");
  const char leading = value[first];
  std::uint32_t nibble = 0u;
  if (leading >= '0' && leading <= '9')
    nibble = static_cast<std::uint32_t>(leading - '0');
  else if (leading >= 'a' && leading <= 'f')
    nibble = static_cast<std::uint32_t>(leading - 'a') + 10u;
  else if (leading >= 'A' && leading <= 'F')
    nibble = static_cast<std::uint32_t>(leading - 'A') + 10u;
  else
    throw std::runtime_error("golden hexadecimal integer is malformed");
  std::uint32_t high_bits = 0u;
  for (std::uint32_t probe = nibble; probe != 0u; probe >>= 1u)
    ++high_bits;
  const std::uint64_t bits =
      4u * static_cast<std::uint64_t>(value.size() - first - 1u) +
      high_bits;
  require(bits <= (std::numeric_limits<std::uint32_t>::max)(),
          "golden integer bit length overflows");
  return static_cast<std::uint32_t>(bits);
}

void require_safe_q48_threshold(const std::string& prime_value,
                                std::uint32_t threshold) {
  const std::uint32_t conservative =
      frontier_m19::conservative_merit_q48_even_threshold_from_bits(
          hex_bit_length(prime_value), kTargetQ48);
  require(threshold <= conservative,
          "pinned prime threshold exceeds the independently safe Q48 bound");
}

struct GoldenSurvivor {
  std::uint32_t index = 0u;
  std::string value_hex;
  bool base2_probable = false;
};

struct GoldenReplayCost {
  std::uint64_t scalar_jobs = 0u;
  std::uint64_t vector_jobs = 0u;
  std::uint64_t scalar_d2h_bytes = 0u;
  std::uint64_t vector_d2h_bytes = 0u;
  std::uint64_t base2_positive = 0u;
  std::uint64_t pari_exactified = 0u;
};

GoldenReplayCost test_pinned_golden_replay(
    const std::filesystem::path& receipt_path,
    const std::filesystem::path& pari_path) {
  require(sha256_file(receipt_path) == kGoldenReceiptSha256,
          "pinned golden receipt SHA-256 mismatch");
  require(sha256_file(pari_path) == kPariRuntimeSha256,
          "pinned PARI runtime SHA-256 mismatch");
  std::ifstream input(receipt_path);
  if (!input) throw std::runtime_error("cannot open pinned golden receipt");
  std::vector<frontier_m19::verified_anchor> anchors;
  std::vector<std::string> anchor_values;
  std::vector<GoldenSurvivor> survivors;
  std::string line;
  while (std::getline(input, line)) {
    if (line.find("\"record\":\"anchor_identity\"") !=
            std::string::npos &&
        line.find("\"arm\":\"ON\"") != std::string::npos) {
      anchors.push_back(
          {static_cast<std::uint32_t>(json_unsigned(line, "\"index\":")),
           static_cast<std::uint32_t>(json_unsigned(
               line, "\"safe_close_below_even\":"))});
      anchor_values.push_back(json_string(line, "\"value_hex\":\""));
    } else if (line.find("\"record\":\"survivor_identity\"") !=
                   std::string::npos &&
               line.find("\"arm\":\"OFF\"") != std::string::npos) {
      survivors.push_back(
          {static_cast<std::uint32_t>(json_unsigned(line, "\"index\":")),
           json_string(line, "\"value_hex\":\""),
           line.find("\"base2_probable\":true") !=
               std::string::npos});
    }
  }
  require(anchors.size() == 9u && anchor_values.size() == anchors.size() &&
              survivors.size() == 3385u,
          "pinned golden receipt inventory drifted");
  require(std::is_sorted(
              anchors.begin(), anchors.end(),
              [](const auto& left, const auto& right) {
                return left.index < right.index;
              }) &&
              std::is_sorted(
                  survivors.begin(), survivors.end(),
                  [](const auto& left, const auto& right) {
                    return left.index < right.index;
                  }),
          "pinned golden receipt identities are unordered");
  const std::uint32_t safe_threshold =
      anchors.front().safe_close_below_even;
  for (const auto& anchor : anchors)
    require(anchor.safe_close_below_even == safe_threshold,
            "pinned golden anchor threshold drifted");

  std::vector<bridge::AdaptiveNetSpec> specs;
  specs.reserve(anchors.size() - 1u);
  for (std::size_t net = 1u; net < anchors.size(); ++net) {
    std::vector<std::uint32_t> owned;
    for (const GoldenSurvivor& survivor : survivors) {
      if (survivor.index > anchors[net - 1u].index &&
          survivor.index < anchors[net].index)
        owned.push_back(survivor.index);
    }
    specs.push_back({UINT64_C(1000) + net, std::move(owned),
                     anchors[net - 1u], anchors[net], kTargetQ48,
                     true, true, true});
  }

  Truth truth;
  truth.discovered_prime_threshold = safe_threshold;
  std::vector<Key> survivor_keys;
  survivor_keys.reserve(survivors.size());
  std::uint64_t probable_count = 0u;
  for (const GoldenSurvivor& survivor : survivors) {
    const auto boundary = std::upper_bound(
        anchors.begin(), anchors.end(), survivor.index,
        [](std::uint32_t index,
           const frontier_m19::verified_anchor& anchor) {
          return index < anchor.index;
        });
    require(boundary != anchors.begin() && boundary != anchors.end(),
            "golden survivor is outside anchor ownership");
    const std::uint32_t net_id = static_cast<std::uint32_t>(
        std::distance(anchors.begin(), boundary) - 1);
    const Key key{net_id, survivor.index};
    survivor_keys.push_back(key);
    if (survivor.base2_probable) {
      truth.base2_probables.insert(key);
      ++probable_count;
    }
  }
  require(probable_count == 322u,
          "pinned golden probable inventory drifted");

  frontier_pari::exact_runtime pari(pari_path);
  const std::uint32_t field_begin = anchors.front().index;
  const std::uint32_t field_end = anchors.back().index;
  const std::uint32_t field_count = field_end - field_begin + 1u;
  std::ostringstream expression;
  expression << "my(n0=" << anchor_values.front() << "-2*"
             << field_begin << ");[vector(" << field_count
             << ",i,isprime(n0+2*(" << field_begin
             << "-1+i))),[";
  bool first = true;
  for (std::size_t item = 0u; item < anchor_values.size(); ++item) {
    if (!first) expression << ',';
    first = false;
    expression << '(' << anchor_values[item] << "==n0+2*"
               << anchors[item].index << ')';
  }
  for (const GoldenSurvivor& survivor : survivors) {
    if (!first) expression << ',';
    first = false;
    expression << '(' << survivor.value_hex << "==n0+2*"
               << survivor.index << ')';
  }
  expression << "]]";
  const std::vector<std::uint64_t> exact =
      frontier_pari::exact_runtime::unsigned_integers(
          pari.evaluate(expression.str()));
  const std::size_t identity_begin = field_count;
  require(exact.size() == field_count + anchor_values.size() +
                              survivors.size(),
          "PARI golden verdict inventory mismatch");
  for (std::size_t i = identity_begin; i < exact.size(); ++i)
    require(exact[i] == 1u,
            "pinned value/index identity does not match the anchor base");
  for (std::size_t item = 0u; item < anchors.size(); ++item) {
    require(exact[anchors[item].index - field_begin] == 1u,
            "PARI rejected a pinned exact anchor");
    require_safe_q48_threshold(anchor_values[item], safe_threshold);
  }
  for (std::uint32_t offset = 0u; offset < field_count; ++offset) {
    const std::uint64_t verdict = exact[offset];
    require(verdict <= 1u, "PARI field verdict is not Boolean");
    if (verdict == 0u) continue;
    const std::uint32_t index = field_begin + offset;
    const auto anchor = std::lower_bound(
        anchors.begin(), anchors.end(), index,
        [](const frontier_m19::verified_anchor& candidate,
           std::uint32_t target) { return candidate.index < target; });
    if (anchor != anchors.end() && anchor->index == index) continue;
    const auto survivor = std::lower_bound(
        survivors.begin(), survivors.end(), index,
        [](const GoldenSurvivor& candidate, std::uint32_t target) {
          return candidate.index < target;
        });
    require(survivor != survivors.end() && survivor->index == index,
            "exhaustive PARI field found a prime omitted by the survivor set");
    require(survivor->base2_probable,
            "receipt contains a base-2 false-negative exact prime");
    const std::size_t item =
        static_cast<std::size_t>(std::distance(survivors.begin(), survivor));
    require_safe_q48_threshold(survivor->value_hex, safe_threshold);
    truth.exact_primes.insert(survivor_keys[item]);
  }
  const ScalarReference scalar = scalar_reference(specs, truth);
  const bridge::ProbeBridgeResult batched = run_normal(specs, truth, 64u);
  require(scalar.probes == 401u &&
              batched.completion == bridge::BridgeCompletion::exact_complete &&
              batched.counters.scheduler_probes_committed == scalar.probes &&
              batched.counters.base2_positive == 16u &&
              batched.counters.scheduler_probes_deleted_by_merit +
                      batched.counters.scheduler_probes_committed +
                      (anchors.size() - 2u) ==
                  survivors.size() &&
              batched.counters.gaps_to_examine == 1u,
          "pinned golden vector replay conservation drifted");
  require_same_dispositions(batched.dispositions, scalar.dispositions,
                            "pinned golden scalar/vector mismatch");
  require_exact_gap_oracle(specs, truth, batched);
  require_counter_conservation(batched);
  const std::uint64_t scalar_d2h =
      scalar.probes * sizeof(gm_gpu_result_v2);
  require(scalar_d2h == UINT64_C(4215312) &&
              batched.counters.abi_response_bytes ==
                  batched.counters.vector_jobs_submitted *
                      sizeof(bridge::ProbeVectorResponseV1),
          "pinned golden ABI byte projection drifted");
  return {scalar.probes, batched.counters.vector_jobs_submitted,
          scalar_d2h, batched.counters.abi_response_bytes,
          batched.counters.base2_positive, field_count};
}

void test_exact_repair() {
  const std::vector<bridge::AdaptiveNetSpec> specs = {
      {301u, consecutive(1u, 160u),
       {0u, 40u}, {160u, 40u}, kTargetQ48,
       true, true, true}};
  Truth truth;
  truth.discovered_prime_threshold = 40u;
  truth.exact_primes = {{0u, 18u}, {0u, 90u}};
  truth.base2_probables = truth.exact_primes;
  const bridge::ProbeBridgeResult baseline = run_normal(specs, truth, 32u);
  bool corrupt_first = true;
  const bridge::ProbeBridgeResult repaired =
      bridge::run_adaptive_merit_probe_bridge(
          8u, kTargetQ48, specs, 32u,
          [&](std::uint32_t net_id,
              const frontier_m19::scheduled_probe& probe) {
            return resolve_coordinate(specs, net_id, probe);
          },
          [&](const bridge::ProbeVectorRequestV1& request) {
            bridge::ProbeVectorResponseV1 response =
                evaluate_vector(request, truth);
            if (corrupt_first) {
              corrupt_first = false;
              response.request_digest ^= 1u;
            }
            return response;
          },
          [&](const bridge::ProbeVectorRequestV1& request,
              const bridge::ProbeVectorEntryV1& entry) {
            return exact_answer(request, entry, truth);
          },
          [&](std::uint32_t net_id,
              std::uint64_t range_identity,
              const frontier_m19::verified_anchor& anchor,
              std::uint64_t target) {
            return validate_anchor_certificate(
                specs, truth, net_id, range_identity, anchor, target);
          });
  require(repaired.completion == bridge::BridgeCompletion::exact_complete &&
              repaired.counters.vector_jobs_invalid_or_unavailable == 1u &&
              repaired.counters.vector_entries_without_valid_receipt != 0u &&
              repaired.counters.repair_vectors_attempted == 1u &&
              repaired.counters.repaired_vectors == 1u &&
              repaired.counters.repair_vectors_failed == 0u &&
              repaired.counters.repaired_coordinates != 0u,
          "malformed vector response was not repaired exactly");
  require_same_dispositions(repaired.dispositions, baseline.dispositions,
                            "exact repair changed dispositions");
  require_counter_conservation(repaired);
}

void test_wrapped_response_counter_repair() {
  const std::vector<bridge::AdaptiveNetSpec> specs = {
      {351u, consecutive(1u, 160u),
       {0u, 40u}, {160u, 40u}, kTargetQ48,
       true, true, true}};
  Truth truth;
  truth.discovered_prime_threshold = 40u;
  truth.exact_primes = {{0u, 18u}, {0u, 90u}};
  truth.base2_probables = truth.exact_primes;
  const bridge::ProbeBridgeResult baseline = run_normal(specs, truth, 32u);
  bool corrupt_first = true;
  const bridge::ProbeBridgeResult repaired =
      bridge::run_adaptive_merit_probe_bridge(
          81u, kTargetQ48, specs, 32u,
          [&](std::uint32_t net_id,
              const frontier_m19::scheduled_probe& probe) {
            return resolve_coordinate(specs, net_id, probe);
          },
          [&](const bridge::ProbeVectorRequestV1& request) {
            bridge::ProbeVectorResponseV1 response =
                evaluate_vector(request, truth);
            if (corrupt_first) {
              corrupt_first = false;
              response.response_flags =
                  bridge::kProbeVectorResponseTerminal;
              response.tested_count = 1u;
              response.sieve_rejected_count = UINT32_MAX;
              response.base2_tests = 2u;
              response.base2_positive = 0u;
            }
            return response;
          },
          [&](const bridge::ProbeVectorRequestV1& request,
              const bridge::ProbeVectorEntryV1& entry) {
            return exact_answer(request, entry, truth);
          },
          [&](std::uint32_t net_id,
              std::uint64_t range_identity,
              const frontier_m19::verified_anchor& anchor,
              std::uint64_t target) {
            return validate_anchor_certificate(
                specs, truth, net_id, range_identity, anchor, target);
          });
  require(repaired.completion == bridge::BridgeCompletion::exact_complete &&
              repaired.counters.vector_jobs_invalid_or_unavailable == 1u &&
              repaired.counters.repaired_vectors == 1u,
          "wrapped response counters escaped exact repair");
  require_same_dispositions(repaired.dispositions, baseline.dispositions,
                            "wrapped-counter repair changed dispositions");
  require_counter_conservation(repaired);
}

void test_full_fallback() {
  const std::vector<bridge::AdaptiveNetSpec> specs = {
      {401u, consecutive(1u, 80u),
       {0u, 40u}, {80u, 40u}, kTargetQ48,
       true, true, true}};
  Truth truth;
  truth.discovered_prime_threshold = 40u;
  const bridge::ProbeBridgeResult fallback =
      bridge::run_adaptive_merit_probe_bridge(
          9u, kTargetQ48, specs, 16u,
          [&](std::uint32_t net_id,
              const frontier_m19::scheduled_probe& probe) {
            return resolve_coordinate(specs, net_id, probe);
          },
          [&](const bridge::ProbeVectorRequestV1& request) {
            bridge::ProbeVectorResponseV1 response =
                evaluate_vector(request, truth);
            response.response_flags |= UINT32_C(0x80000000);
            return response;
          },
          [&](const bridge::ProbeVectorRequestV1& request,
              const bridge::ProbeVectorEntryV1& entry) {
            return exact_answer(request, entry, truth, false);
          },
          [&](std::uint32_t net_id,
              std::uint64_t range_identity,
              const frontier_m19::verified_anchor& anchor,
              std::uint64_t target) {
            return validate_anchor_certificate(
                specs, truth, net_id, range_identity, anchor, target);
          });
  require(fallback.completion ==
              bridge::BridgeCompletion::full_exact_fallback &&
              fallback.counters.full_exact_fallbacks == 1u &&
              fallback.counters.vector_jobs_invalid_or_unavailable == 1u &&
              fallback.counters.repair_vectors_attempted == 1u &&
              fallback.counters.repaired_vectors == 0u &&
              fallback.counters.repair_vectors_failed == 1u &&
              fallback.counters.exact_verifier_calls == 1u &&
              fallback.counters.exact_verifier_invalid_or_unavailable == 1u &&
              fallback.counters.vector_entries_without_valid_receipt ==
                  fallback.counters.vector_entries_requested &&
              fallback.dispositions.size() == 1u &&
              fallback.dispositions.front().kind ==
                  bridge::MeritDispositionKind::full_exact_fallback,
          "unrepairable response did not fail open exactly once");
  for (const auto& disposition : fallback.dispositions)
    require(disposition.kind != bridge::MeritDispositionKind::merit_rejected &&
                disposition.kind !=
                    bridge::MeritDispositionKind::gaps_to_examine,
            "full fallback published a partial merit decision");
  require_counter_conservation(fallback);

  const bridge::ProbeBridgeResult stale_exact_fallback =
      bridge::run_adaptive_merit_probe_bridge(
          91u, kTargetQ48, specs, 16u,
          [&](std::uint32_t net_id,
              const frontier_m19::scheduled_probe& probe) {
            return resolve_coordinate(specs, net_id, probe);
          },
          [&](const bridge::ProbeVectorRequestV1& request) {
            bridge::ProbeVectorResponseV1 response;
            response.generation = request.generation;
            response.batch_id = request.batch_id;
            response.requested_merit_q48 = request.requested_merit_q48;
            response.request_digest = request.request_digest;
            response.response_flags =
                bridge::kProbeVectorResponseTerminal |
                bridge::kProbeVectorResponseStoppedOnProbable;
            response.requested_count = request.probe_count;
            response.tested_count = 1u;
            response.base2_tests = 1u;
            response.base2_positive = 1u;
            return response;
          },
          [&](const bridge::ProbeVectorRequestV1& request,
              const bridge::ProbeVectorEntryV1& entry) {
            bridge::ExactProbeAnswer answer =
                exact_answer(request, entry, truth);
            ++answer.batch_id;
            return answer;
          },
          [&](std::uint32_t net_id,
              std::uint64_t range_identity,
              const frontier_m19::verified_anchor& anchor,
              std::uint64_t target) {
            return validate_anchor_certificate(
                specs, truth, net_id, range_identity, anchor, target);
          });
  require(stale_exact_fallback.completion ==
              bridge::BridgeCompletion::full_exact_fallback &&
              stale_exact_fallback.counters.vector_jobs_completed == 1u &&
              stale_exact_fallback.counters.base2_positive == 1u &&
              stale_exact_fallback.counters.exact_verifier_invalid_or_unavailable ==
                  1u &&
              stale_exact_fallback.counters.scheduler_probes_aborted == 1u &&
              stale_exact_fallback.counters.vector_entries_discarded_untested !=
                  0u,
          "stale exact identity did not fail open with a conserved suffix");
  require_counter_conservation(stale_exact_fallback);

  const bridge::ProbeBridgeResult certificate_fallback =
      bridge::run_adaptive_merit_probe_bridge(
          92u, kTargetQ48, specs, 16u,
          [&](std::uint32_t net_id,
              const frontier_m19::scheduled_probe& probe) {
            return resolve_coordinate(specs, net_id, probe);
          },
          [&](const bridge::ProbeVectorRequestV1& request) {
            bridge::ProbeVectorResponseV1 response;
            response.generation = request.generation;
            response.batch_id = request.batch_id;
            response.requested_merit_q48 = request.requested_merit_q48;
            response.request_digest = request.request_digest;
            response.response_flags =
                bridge::kProbeVectorResponseTerminal |
                bridge::kProbeVectorResponseStoppedOnProbable;
            response.requested_count = request.probe_count;
            response.tested_count = 1u;
            response.base2_tests = 1u;
            response.base2_positive = 1u;
            return response;
          },
          [&](const bridge::ProbeVectorRequestV1& request,
              const bridge::ProbeVectorEntryV1& entry) {
            bridge::ExactProbeAnswer answer =
                exact_answer(request, entry, truth);
            answer.is_prime = true;
            answer.safe_close_below_even = 40u;
            return answer;
          },
          [&](std::uint32_t,
              std::uint64_t range_identity,
              const frontier_m19::verified_anchor& anchor,
              std::uint64_t target) {
            return range_identity == specs.front().range_identity &&
                   target == kTargetQ48 &&
                   (anchor.index == specs.front().left_anchor.index ||
                    anchor.index == specs.front().right_anchor.index);
          });
  require(certificate_fallback.completion ==
              bridge::BridgeCompletion::full_exact_fallback &&
              certificate_fallback.counters.exact_primes == 1u &&
              certificate_fallback.counters.anchor_certificates_rejected ==
                  1u &&
              certificate_fallback.counters.scheduler_probes_aborted == 1u,
          "rejected prime certificate did not fail open conservatively");
  require_counter_conservation(certificate_fallback);

  auto unbound = specs;
  unbound.front().certified_target_q48 = kTargetQ48 - 1u;
  const bridge::ProbeBridgeResult target_fallback =
      bridge::run_adaptive_merit_probe_bridge(
          10u, kTargetQ48, unbound, 16u,
          [&](std::uint32_t net_id,
              const frontier_m19::scheduled_probe& probe) {
            return resolve_coordinate(unbound, net_id, probe);
          },
          [&](const bridge::ProbeVectorRequestV1&)
              -> bridge::ProbeVectorResponseV1 {
            throw std::runtime_error(
                "unbound target reached the vector dispatcher");
          },
          [&](const bridge::ProbeVectorRequestV1&,
              const bridge::ProbeVectorEntryV1&)
              -> bridge::ExactProbeAnswer {
            throw std::runtime_error(
                "unbound target reached the exact verifier");
          },
          [&](std::uint32_t net_id,
              std::uint64_t range_identity,
              const frontier_m19::verified_anchor& anchor,
              std::uint64_t target) {
            return validate_anchor_certificate(
                unbound, truth, net_id, range_identity, anchor, target);
          });
  require(target_fallback.completion ==
              bridge::BridgeCompletion::full_exact_fallback &&
              target_fallback.counters.vector_jobs_submitted == 0u,
          "target-unbound certificates did not fail open before dispatch");
  require_counter_conservation(target_fallback);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3,
            "usage: contract-test [golden-receipt.jsonl pari.dll]");
    test_nontrivial_differential();
    const CostResult cost = test_401_job_cost_removal();
    test_exact_repair();
    test_wrapped_response_counter_repair();
    test_full_fallback();
    const GoldenReplayCost golden =
        test_pinned_golden_replay(argv[1], argv[2]);
    std::cout << "gpu-adaptive-merit-probe-bridge-contract PASS"
              << " functional_scalar_jobs=" << cost.scalar_jobs
              << " functional_vector_jobs=" << cost.vector_jobs
              << " old_d2h_bytes=" << cost.old_d2h_bytes
              << " functional_vector_d2h_bytes="
              << cost.vector_d2h_bytes
              << " golden_replay=EXACT"
              << " golden_scalar_jobs=" << golden.scalar_jobs
              << " golden_vector_jobs=" << golden.vector_jobs
              << " golden_scalar_d2h_bytes=" << golden.scalar_d2h_bytes
              << " golden_vector_d2h_bytes=" << golden.vector_d2h_bytes
              << " golden_base2_positive=" << golden.base2_positive
              << " golden_pari_exactified=" << golden.pari_exactified
              << " dispositions=MERIT_REJECTED+GAPS_TO_EXAMINE"
              << " repair=EXACT fallback=FULL_EXACT"
              << " empty_overload=0\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "gpu-adaptive-merit-probe-bridge-contract FAIL: "
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
