// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only exact falsifier for a certificate-sparse persistent segment DAG.
// It reuses the sealed S512 geometry and factor-event implementation constants,
// but never enters the production miner.  A clear leaf is always unresolved.
#define main e03d_production_factor_event_screen_embedded_main
#include "e03d-production-factor-event-screen.cpp"
#undef main

#include <array>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace {

constexpr std::uint32_t kDagPrimeCount = 16000000u;
constexpr double kDagRuntimeBudgetSeconds = 55.0;
constexpr std::array<std::uint32_t, 2> kDagCheckpoints =
    {{1000000u, 16000000u}};

struct DagNodeKey {
  std::uint32_t span;
  std::uint32_t left;
  std::uint32_t right;

  bool operator==(const DagNodeKey& other) const {
    return span == other.span && left == other.left && right == other.right;
  }
};

struct DagNodeKeyHash {
  std::size_t operator()(const DagNodeKey& key) const {
    std::uint64_t value = key.span;
    value = value * UINT64_C(0x9e3779b185ebca87) + key.left;
    value = value * UINT64_C(0xc2b2ae3d27d4eb4f) + key.right;
    value ^= value >> 33u;
    return static_cast<std::size_t>(value);
  }
};

// Node 0 means an all-OPEN segment and node 1 an all-DISCHARGED segment.
// Only mixed segments consume nodes.  Hash-consing provides sharing between
// rows and between retained prime-count checkpoints.
class CertificateSegmentDag {
 public:
  static constexpr std::uint32_t kOpen = 0u;
  static constexpr std::uint32_t kDischarged = 1u;

  std::uint32_t discharge(std::uint32_t root, std::uint32_t rank,
                          std::uint32_t rank_count) {
    if (rank >= rank_count)
      throw std::runtime_error("DAG rank is out of range");
    return discharge_impl(root, 0u, rank_count, rank);
  }

  void ordered_open(std::uint32_t root, std::uint32_t rank_count,
                    std::vector<std::uint32_t>* output) const {
    ordered_open_impl(root, 0u, rank_count, output);
  }

  std::uint64_t internal_occurrences(std::uint32_t root,
                                     std::uint32_t rank_count) const {
    return internal_occurrences_impl(root, 0u, rank_count);
  }

  void reachable_internal(std::uint32_t root, std::uint32_t rank_count,
                          std::unordered_set<std::uint32_t>* output) const {
    reachable_internal_impl(root, 0u, rank_count, output);
  }

  std::size_t internal_nodes_created() const { return nodes_.size(); }

 private:
  struct Node {
    std::uint32_t span;
    std::uint32_t left;
    std::uint32_t right;
  };

  const Node& node(std::uint32_t id) const {
    if (id < 2u || static_cast<std::size_t>(id - 2u) >= nodes_.size())
      throw std::runtime_error("invalid DAG node id");
    return nodes_[id - 2u];
  }

  std::uint32_t intern(std::uint32_t span, std::uint32_t left,
                       std::uint32_t right) {
    if (left == right && (left == kOpen || left == kDischarged))
      return left;
    const DagNodeKey key = {span, left, right};
    const auto found = interner_.find(key);
    if (found != interner_.end())
      return found->second;
    if (nodes_.size() > UINT32_MAX - 2u)
      throw std::runtime_error("DAG node id overflow");
    const std::uint32_t id = static_cast<std::uint32_t>(nodes_.size()) + 2u;
    nodes_.push_back(Node{span, left, right});
    interner_.emplace(key, id);
    return id;
  }

  std::uint32_t discharge_impl(std::uint32_t id, std::uint32_t begin,
                               std::uint32_t end, std::uint32_t rank) {
    if (id == kDischarged)
      throw std::runtime_error("DAG leaf discharged twice");
    if (end - begin == 1u)
      return kDischarged;
    const std::uint32_t middle = begin + (end - begin) / 2u;
    std::uint32_t left = kOpen;
    std::uint32_t right = kOpen;
    if (id != kOpen) {
      const Node& current = node(id);
      if (current.span != end - begin)
        throw std::runtime_error("DAG segment span mismatch");
      left = current.left;
      right = current.right;
    }
    if (rank < middle)
      left = discharge_impl(left, begin, middle, rank);
    else
      right = discharge_impl(right, middle, end, rank);
    return intern(end - begin, left, right);
  }

  void ordered_open_impl(std::uint32_t id, std::uint32_t begin,
                         std::uint32_t end,
                         std::vector<std::uint32_t>* output) const {
    if (id == kOpen) {
      for (std::uint32_t rank = begin; rank < end; ++rank)
        output->push_back(rank);
      return;
    }
    if (id == kDischarged)
      return;
    const Node& current = node(id);
    if (current.span != end - begin)
      throw std::runtime_error("DAG traversal span mismatch");
    const std::uint32_t middle = begin + (end - begin) / 2u;
    ordered_open_impl(current.left, begin, middle, output);
    ordered_open_impl(current.right, middle, end, output);
  }

  std::uint64_t internal_occurrences_impl(std::uint32_t id,
                                          std::uint32_t begin,
                                          std::uint32_t end) const {
    if (id == kOpen || id == kDischarged)
      return 0u;
    const Node& current = node(id);
    if (current.span != end - begin)
      throw std::runtime_error("DAG occurrence span mismatch");
    const std::uint32_t middle = begin + (end - begin) / 2u;
    return 1u + internal_occurrences_impl(current.left, begin, middle) +
           internal_occurrences_impl(current.right, middle, end);
  }

  void reachable_internal_impl(
      std::uint32_t id, std::uint32_t begin, std::uint32_t end,
      std::unordered_set<std::uint32_t>* output) const {
    if (id == kOpen || id == kDischarged || !output->insert(id).second)
      return;
    const Node& current = node(id);
    if (current.span != end - begin)
      throw std::runtime_error("DAG reachability span mismatch");
    const std::uint32_t middle = begin + (end - begin) / 2u;
    reachable_internal_impl(current.left, begin, middle, output);
    reachable_internal_impl(current.right, middle, end, output);
  }

  std::vector<Node> nodes_;
  std::unordered_map<DagNodeKey, std::uint32_t, DagNodeKeyHash> interner_;
};

struct DirectFactorBitmap {
  explicit DirectFactorBitmap(std::size_t cell_count = 0u)
      : words((cell_count + 63u) / 64u, 0u),
        witnesses(cell_count, 0u) {}

  bool resolved(std::size_t cell) const {
    return (words[cell / 64u] &
            (UINT64_C(1) << static_cast<unsigned>(cell % 64u))) != 0u;
  }

  bool certify(std::size_t cell, std::uint32_t prime) {
    const std::uint64_t mask =
        UINT64_C(1) << static_cast<unsigned>(cell % 64u);
    std::uint64_t& word = words[cell / 64u];
    if ((word & mask) != 0u) {
      if (witnesses[cell] == 0u || witnesses[cell] > prime)
        throw std::runtime_error("direct witness order mismatch");
      return false;
    }
    word |= mask;
    witnesses[cell] = prime;
    return true;
  }

  std::vector<std::uint64_t> words;
  std::vector<std::uint32_t> witnesses;
};

struct DagProjectionStats {
  std::uint64_t factor_events = 0u;
  std::uint64_t duplicate_events = 0u;
  std::uint64_t certificates = 0u;
};

struct DagPhaseSnapshot {
  std::uint32_t prime_count = 0u;
  std::uint32_t last_prime = 0u;
  std::array<std::uint32_t, kRowCount> roots = {{0u}};
  DirectFactorBitmap direct;
  DagProjectionStats stats;
  std::size_t historical_internal_nodes = 0u;
  double elapsed_seconds = 0.0;
};

struct DagPhaseAnalysis {
  std::uint64_t covered = 0u;
  std::uint64_t unresolved = 0u;
  std::uint64_t residual_prp_positives = 0u;
  std::uint64_t sparse_internal_occurrences = 0u;
  std::uint64_t unique_internal_nodes = 0u;
  std::uint64_t unique_roots = 0u;
  std::uint64_t unique_certificate_primes = 0u;
  std::uint64_t ordered_unresolved_fnv64 = 0u;
  std::uint64_t direct_bitmap_fnv64 = 0u;
};

void dag_fnv_u32(std::uint64_t* hash, std::uint32_t value) {
  for (unsigned byte = 0u; byte < 4u; ++byte) {
    *hash ^= static_cast<unsigned char>(value & 0xffu);
    *hash *= UINT64_C(1099511628211);
    value >>= 8u;
  }
}

std::uint64_t dag_hash_u32(const std::vector<std::uint32_t>& values) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (const std::uint32_t value : values)
    dag_fnv_u32(&hash, value);
  return hash;
}

std::uint64_t dag_hash_words(const std::vector<std::uint64_t>& words) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::uint64_t word : words) {
    for (unsigned byte = 0u; byte < 8u; ++byte) {
      hash ^= static_cast<unsigned char>(word & 0xffu);
      hash *= UINT64_C(1099511628211);
      word >>= 8u;
    }
  }
  return hash;
}

void dag_require_budget(const std::chrono::steady_clock::time_point& begin) {
  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  if (seconds > kDagRuntimeBudgetSeconds)
    throw std::runtime_error("55-second internal runtime budget exhausted");
}

DagPhaseAnalysis analyze_dag_phase(
    const DagPhaseSnapshot& phase, const CertificateSegmentDag& dag,
    const std::vector<std::uint32_t>& ranks, mpz_t rows[kRowCount],
    const std::chrono::steady_clock::time_point& total_begin) {
  DagPhaseAnalysis result;
  std::vector<std::uint32_t> direct_open;
  std::vector<std::uint32_t> dag_open;
  std::unordered_set<std::uint32_t> unique_nodes;
  std::unordered_set<std::uint32_t> unique_roots;
  std::unordered_set<std::uint32_t> certificate_primes;

  for (std::uint32_t row = 0u; row < kRowCount; ++row) {
    unique_roots.insert(phase.roots[row]);
    result.sparse_internal_occurrences +=
        dag.internal_occurrences(phase.roots[row],
                                 static_cast<std::uint32_t>(ranks.size()));
    dag.reachable_internal(phase.roots[row],
                           static_cast<std::uint32_t>(ranks.size()),
                           &unique_nodes);
    std::vector<std::uint32_t> row_open;
    dag.ordered_open(phase.roots[row],
                     static_cast<std::uint32_t>(ranks.size()), &row_open);
    for (const std::uint32_t rank : row_open)
      dag_open.push_back(row * static_cast<std::uint32_t>(ranks.size()) + rank);

    for (std::uint32_t rank = 0u; rank < ranks.size(); ++rank) {
      const std::size_t cell =
          static_cast<std::size_t>(row) * ranks.size() + rank;
      if (!phase.direct.resolved(cell)) {
        if (phase.direct.witnesses[cell] != 0u)
          throw std::runtime_error("clear direct bit has a witness");
        direct_open.push_back(
            row * static_cast<std::uint32_t>(ranks.size()) + rank);
      } else {
        const std::uint32_t witness = phase.direct.witnesses[cell];
        if (witness == 0u)
          throw std::runtime_error("set direct bit lacks a witness");
        certificate_primes.insert(witness);
      }
    }
  }
  if (dag_open != direct_open)
    throw std::runtime_error("ordered DAG/direct unresolved sets differ");

  result.unresolved = direct_open.size();
  result.covered = phase.direct.witnesses.size() - result.unresolved;
  result.unique_internal_nodes = unique_nodes.size();
  result.unique_roots = unique_roots.size();
  result.unique_certificate_primes = certificate_primes.size();
  result.ordered_unresolved_fnv64 = dag_hash_u32(direct_open);
  result.direct_bitmap_fnv64 = dag_hash_words(phase.direct.words);

  mpz_t candidate;
  mpz_init(candidate);
  for (std::size_t index = 0u; index < direct_open.size(); ++index) {
    if ((index & 255u) == 0u)
      dag_require_budget(total_begin);
    const std::uint32_t coordinate = direct_open[index];
    const std::uint32_t row =
        coordinate / static_cast<std::uint32_t>(ranks.size());
    const std::uint32_t rank =
        coordinate % static_cast<std::uint32_t>(ranks.size());
    mpz_set(candidate, rows[row]);
    mpz_add_ui(candidate, candidate, ranks[rank]);
    result.residual_prp_positives +=
        euler_jacobi_base2(candidate) ? 1u : 0u;
  }
  mpz_clear(candidate);
  return result;
}

double dag_ratio(std::uint64_t numerator, std::uint64_t denominator) {
  return denominator == 0u
             ? 0.0
             : static_cast<double>(numerator) /
                   static_cast<double>(denominator);
}

}  // namespace

int main(int argc, char** argv) {
  const char* input = argument(argc, argv, "--input");
  if (input == NULL) {
    std::cerr << "usage: e03d-certificate-sparse-obligation-dag-falsifier "
                 "--input CRT\n";
    return 2;
  }

  const auto total_begin = std::chrono::steady_clock::now();
  try {
    ChineseSet crt(input);
    mpz_t expected_offset;
    mpz_init_set_str(expected_offset,
        "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260",
        10);
    if (mpz_cmp(crt.mpz_offset, expected_offset) != 0) {
      mpz_clear(expected_offset);
      throw std::runtime_error("official CRT offset mismatch");
    }
    mpz_clear(expected_offset);

    const std::vector<std::uint32_t> primes =
        generate_first_primes(kDagPrimeCount);
    dag_require_budget(total_begin);
    if (primes.size() != kDagPrimeCount || primes.front() != 2u ||
        primes[kCrtPrimeCount] != 379u || primes[999999u] != 15485863u ||
        primes.back() != 295075147u)
      throw std::runtime_error("1M/16M prime universe identity mismatch");

    const std::vector<std::uint32_t> ranks =
        authenticated_sparse_ranks(crt, primes);
    std::vector<int> rank_by_offset(kScanEnd, -1);
    for (std::size_t rank = 0u; rank < ranks.size(); ++rank)
      rank_by_offset[ranks[rank]] = static_cast<int>(rank);

    mpz_t primorial;
    mpz_t canonical_row;
    mpz_inits(primorial, canonical_row, NULL);
    set_decimal(primorial, kPrimorial, "primorial");
    set_decimal(canonical_row, kCanonicalRow, "canonical row");
    mpz_t rows[kRowCount];
    for (std::uint32_t row = 0u; row < kRowCount; ++row) {
      mpz_init_set(rows[row], canonical_row);
      mpz_addmul_ui(rows[row], primorial, row);
    }

    const std::size_t cell_count =
        static_cast<std::size_t>(kRowCount) * ranks.size();
    DirectFactorBitmap direct(cell_count);
    CertificateSegmentDag dag;
    std::array<std::uint32_t, kRowCount> roots = {{0u}};
    DagProjectionStats stats;
    std::vector<DagPhaseSnapshot> phases;
    std::size_t next_checkpoint = 0u;
    mpz_t certificate_candidate;
    mpz_init(certificate_candidate);

    for (std::uint32_t prime_index = kCrtPrimeCount;
         prime_index < primes.size(); ++prime_index) {
      if ((prime_index & 65535u) == 0u)
        dag_require_budget(total_begin);
      const std::uint32_t prime = primes[prime_index];
      const std::uint32_t step = static_cast<std::uint32_t>(
          mpz_fdiv_ui(primorial, prime));
      std::uint32_t row_residue = static_cast<std::uint32_t>(
          mpz_fdiv_ui(canonical_row, prime));
      for (std::uint32_t row = 0u; row < kRowCount; ++row) {
        const std::uint32_t target =
            row_residue == 0u ? 0u : prime - row_residue;
        for (std::uint32_t offset = target; offset < kScanEnd;) {
          if (offset >= kScanBegin) {
            const int rank = rank_by_offset[offset];
            if (rank >= 0) {
              ++stats.factor_events;
              const std::size_t cell =
                  static_cast<std::size_t>(row) * ranks.size() +
                  static_cast<std::size_t>(rank);
              if (direct.certify(cell, prime)) {
                mpz_set(certificate_candidate, rows[row]);
                mpz_add_ui(certificate_candidate, certificate_candidate,
                           offset);
                if (mpz_cmp_ui(certificate_candidate, prime) <= 0 ||
                    mpz_divisible_ui_p(certificate_candidate, prime) == 0)
                  throw std::runtime_error("invalid proper-factor certificate");
                roots[row] = dag.discharge(
                    roots[row], static_cast<std::uint32_t>(rank),
                    static_cast<std::uint32_t>(ranks.size()));
                ++stats.certificates;
              } else {
                ++stats.duplicate_events;
              }
            }
          }
          if (prime > kScanEnd - offset)
            break;
          offset += prime;
        }
        row_residue = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(row_residue) + step) % prime);
      }

      if (next_checkpoint < kDagCheckpoints.size() &&
          prime_index + 1u == kDagCheckpoints[next_checkpoint]) {
        DagPhaseSnapshot phase;
        phase.prime_count = prime_index + 1u;
        phase.last_prime = prime;
        phase.roots = roots;
        phase.direct = direct;
        phase.stats = stats;
        phase.historical_internal_nodes = dag.internal_nodes_created();
        phase.elapsed_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - total_begin).count();
        phases.push_back(std::move(phase));
        ++next_checkpoint;
      }
    }
    mpz_clear(certificate_candidate);
    if (phases.size() != kDagCheckpoints.size())
      throw std::runtime_error("missing prime-count checkpoint");

    std::vector<DagPhaseAnalysis> analyses;
    for (const DagPhaseSnapshot& phase : phases)
      analyses.push_back(analyze_dag_phase(
          phase, dag, ranks, rows, total_begin));

    if (analyses[0].covered != 3832u || analyses[0].unresolved != 2160u ||
        phases[0].stats.factor_events != 6173u ||
        phases[0].stats.duplicate_events != 2341u ||
        analyses[0].residual_prp_positives != 104u)
      throw std::runtime_error("authenticated one-million identity mismatch");

    const std::uint64_t full_internal_per_phase =
        static_cast<std::uint64_t>(kRowCount) * (ranks.size() - 1u);
    const std::uint64_t direct_bitmap_bytes = (cell_count + 7u) / 8u;
    std::size_t previous_historical = 0u;
    std::unordered_set<std::uint32_t> retained_unique_internal;
    std::uint64_t retained_sparse_occurrences = 0u;
    for (std::size_t phase_index = 0u; phase_index < phases.size();
         ++phase_index) {
      const DagPhaseSnapshot& phase = phases[phase_index];
      const DagPhaseAnalysis& analysis = analyses[phase_index];
      if (analysis.covered + analysis.unresolved != cell_count ||
          phase.stats.certificates != analysis.covered ||
          phase.stats.certificates + phase.stats.duplicate_events !=
              phase.stats.factor_events)
        throw std::runtime_error("phase certificate conservation mismatch");
      for (const std::uint32_t root : phase.roots) {
        dag.reachable_internal(root, static_cast<std::uint32_t>(ranks.size()),
                               &retained_unique_internal);
      }
      retained_sparse_occurrences += analysis.sparse_internal_occurrences;
      const std::uint64_t internal_created_in_phase =
          phase.historical_internal_nodes - previous_historical;
      previous_historical = phase.historical_internal_nodes;
      const std::uint64_t logical_dag_payload_bytes =
          analysis.unique_internal_nodes * 12u +
          static_cast<std::uint64_t>(kRowCount) * 4u +
          analysis.covered * 4u;

      std::cout << std::fixed << std::setprecision(12)
                << "phase=prime-" << phase.prime_count
                << " last_prime=" << phase.last_prime
                << " rows=" << kRowCount
                << " ranks_per_row=" << ranks.size()
                << " cells=" << cell_count
                << " covered=" << analysis.covered
                << " unresolved=" << analysis.unresolved
                << " residual_prp_count=" << analysis.unresolved
                << " residual_prp_positives="
                << analysis.residual_prp_positives
                << " factor_events=" << phase.stats.factor_events
                << " duplicate_events=" << phase.stats.duplicate_events
                << " proper_factor_certificates=" << phase.stats.certificates
                << " unique_certificate_primes="
                << analysis.unique_certificate_primes
                << " full_unshared_internal_nodes=" << full_internal_per_phase
                << " sparse_unshared_internal_occurrences="
                << analysis.sparse_internal_occurrences
                << " live_unique_internal_nodes="
                << analysis.unique_internal_nodes
                << " shared_internal_references="
                << analysis.sparse_internal_occurrences -
                       analysis.unique_internal_nodes
                << " unique_root_ids=" << analysis.unique_roots
                << " historical_internal_nodes="
                << phase.historical_internal_nodes
                << " internal_nodes_created_in_phase="
                << internal_created_in_phase
                << " sparse_collapse_ratio="
                << dag_ratio(full_internal_per_phase,
                             analysis.sparse_internal_occurrences)
                << " structural_share_ratio="
                << dag_ratio(analysis.sparse_internal_occurrences,
                             analysis.unique_internal_nodes)
                << " segment_node_compression_ratio="
                << dag_ratio(full_internal_per_phase,
                             analysis.unique_internal_nodes)
                << " direct_bitmap_bytes=" << direct_bitmap_bytes
                << " certificate_ledger_bytes=" << analysis.covered * 4u
                << " logical_dag_payload_bytes=" << logical_dag_payload_bytes
                << " logical_dag_to_bitmap_ratio="
                << dag_ratio(logical_dag_payload_bytes, direct_bitmap_bytes)
                << " ordered_unresolved_fnv64="
                << analysis.ordered_unresolved_fnv64
                << " direct_bitmap_fnv64=" << analysis.direct_bitmap_fnv64
                << " checkpoint_seconds=" << phase.elapsed_seconds
                << " ordered_direct_dag_equal=1 ordered_dropped=0"
                << " ordered_duplicated=0\n";
    }

    const std::uint64_t retained_full_internal =
        full_internal_per_phase * phases.size();
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_begin).count();
    if (total_seconds > 60.0)
      throw std::runtime_error("60-second runtime contract exceeded");

    std::cout << std::fixed << std::setprecision(12)
              << "status=EXACT_PASS_REPRESENTATION_MEASURED"
              << " checkpoints=1M,16M"
              << " retained_roots=" << phases.size() * kRowCount
              << " retained_full_unshared_internal_nodes="
              << retained_full_internal
              << " retained_sparse_internal_occurrences="
              << retained_sparse_occurrences
              << " retained_unique_internal_nodes="
              << retained_unique_internal.size()
              << " retained_structural_share_ratio="
              << dag_ratio(retained_sparse_occurrences,
                           retained_unique_internal.size())
              << " retained_segment_node_compression_ratio="
              << dag_ratio(retained_full_internal,
                           retained_unique_internal.size())
              << " total_historical_internal_nodes="
              << dag.internal_nodes_created()
              << " direct_bitmap_bytes_per_phase=" << direct_bitmap_bytes
              << " runtime_budget_seconds=60"
              << " total_seconds=" << total_seconds
              << " direct_dag_mismatches=0 clear_classifications=0\n";

    for (std::uint32_t row = 0u; row < kRowCount; ++row)
      mpz_clear(rows[row]);
    mpz_clears(canonical_row, primorial, NULL);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03d certificate-sparse obligation DAG falsifier failed: "
              << error.what() << '\n';
    return 1;
  }
}
