// Reuse the already sealed authenticated-domain construction in this one
// translation unit without changing its bytes.
#define main e03d_embedded_factor_event_screen_main
#include "e03d-production-factor-event-screen.cpp"
#undef main

#include <gmpxx.h>

#include <utility>

namespace {

struct UnresolvedDomain {
  std::vector<std::vector<mpz_class> > rows;
  std::uint64_t covered = 0u;
  std::uint64_t unresolved = 0u;
  std::uint64_t factor_events = 0u;
  std::uint64_t duplicate_events = 0u;
  double prime_seconds = 0.0;
  double projection_seconds = 0.0;
};

UnresolvedDomain build_unresolved_domain(const char* input) {
  UnresolvedDomain domain;
  ChineseSet crt(input);
  mpz_class expected_offset(
      "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260");
  if (mpz_cmp(crt.mpz_offset, expected_offset.get_mpz_t()) != 0)
    throw std::runtime_error("official CRT offset mismatch");

  const auto prime_begin = std::chrono::steady_clock::now();
  const std::vector<std::uint32_t> primes =
      generate_first_primes(kPrimeCount);
  domain.prime_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - prime_begin).count();
  if (primes.size() != kPrimeCount || primes.front() != 2u ||
      primes[kCrtPrimeCount] != 379u || primes.back() != 15485863u)
    throw std::runtime_error("prime universe mismatch");

  const std::vector<std::uint32_t> ranks =
      authenticated_sparse_ranks(crt, primes);
  std::vector<int> rank_by_offset(kScanEnd, -1);
  for (std::size_t rank = 0; rank < ranks.size(); ++rank)
    rank_by_offset[ranks[rank]] = static_cast<int>(rank);

  const mpz_class primorial(kPrimorial);
  const mpz_class canonical_row(kCanonicalRow);
  std::vector<mpz_class> row_values(kRowCount);
  for (std::uint32_t local = 0u; local < kRowCount; ++local)
    row_values[local] = canonical_row + primorial * local;

  const std::size_t cell_count =
      static_cast<std::size_t>(kRowCount) * ranks.size();
  std::vector<std::uint32_t> witnesses(cell_count, 0u);
  const auto project_begin = std::chrono::steady_clock::now();
  for (std::uint32_t prime_index = kCrtPrimeCount;
       prime_index < kPrimeCount; ++prime_index) {
    const std::uint32_t p = primes[prime_index];
    const std::uint32_t step = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial.get_mpz_t(), p));
    std::uint32_t row_residue = static_cast<std::uint32_t>(
        mpz_fdiv_ui(canonical_row.get_mpz_t(), p));
    for (std::uint32_t local = 0u; local < kRowCount; ++local) {
      const std::uint32_t target =
          row_residue == 0u ? 0u : p - row_residue;
      for (std::uint32_t offset = target; offset < kScanEnd;) {
        if (offset >= kScanBegin) {
          const int rank = rank_by_offset[offset];
          if (rank >= 0) {
            ++domain.factor_events;
            const mpz_class candidate = row_values[local] + offset;
            if (p <= 1u || candidate <= p ||
                mpz_divisible_ui_p(candidate.get_mpz_t(), p) == 0)
              throw std::runtime_error("invalid proper-factor event");
            const std::size_t cell =
                static_cast<std::size_t>(local) * ranks.size() +
                static_cast<std::size_t>(rank);
            if (witnesses[cell] == 0u)
              witnesses[cell] = p;
            else
              ++domain.duplicate_events;
          }
        }
        if (p > kScanEnd - offset)
          break;
        offset += p;
      }
      row_residue = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(row_residue) + step) % p);
    }
  }
  domain.projection_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - project_begin).count();

  domain.rows.resize(kRowCount);
  for (std::uint32_t local = 0u; local < kRowCount; ++local) {
    for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
      const std::size_t cell =
          static_cast<std::size_t>(local) * ranks.size() + rank;
      const mpz_class candidate = row_values[local] + ranks[rank];
      if (witnesses[cell] != 0u) {
        ++domain.covered;
        if (mpz_divisible_ui_p(candidate.get_mpz_t(),
                               witnesses[cell]) == 0)
          throw std::runtime_error("stored witness mismatch");
      } else {
        ++domain.unresolved;
        domain.rows[local].push_back(candidate);
      }
    }
  }
  if (domain.covered != 3832u || domain.unresolved != 2160u ||
      domain.factor_events != 6173u ||
      domain.covered + domain.unresolved != cell_count)
    throw std::runtime_error("unresolved-domain identity mismatch");
  return domain;
}

struct ProductTree {
  std::vector<std::vector<mpz_class> > levels;
  std::uint64_t multiplications = 0u;
};

ProductTree build_product_tree(const std::vector<mpz_class>& factors) {
  if (factors.empty())
    throw std::runtime_error("cannot build an empty product tree");
  ProductTree tree;
  tree.levels.push_back(factors);
  while (tree.levels.back().size() > 1u) {
    const std::vector<mpz_class>& level = tree.levels.back();
    std::vector<mpz_class> next;
    next.reserve((level.size() + 1u) / 2u);
    for (std::size_t i = 0; i < level.size(); i += 2u) {
      if (i + 1u < level.size()) {
        next.push_back(level[i] * level[i + 1u]);
        ++tree.multiplications;
      } else {
        next.push_back(level[i]);
      }
    }
    tree.levels.push_back(std::move(next));
  }
  return tree;
}

std::vector<mpz_class> remainder_tree_leaves(
    const ProductTree& tree, const mpz_class& root_residue,
    std::uint64_t* reductions) {
  std::vector<mpz_class> residues(1u, root_residue);
  for (std::size_t level_index = tree.levels.size() - 1u;
       level_index > 0u; --level_index) {
    const std::vector<mpz_class>& children =
        tree.levels[level_index - 1u];
    std::vector<mpz_class> next(children.size());
    for (std::size_t child = 0u; child < children.size(); ++child) {
      next[child] = residues[child / 2u] % children[child];
      ++*reductions;
    }
    residues.swap(next);
  }
  return residues;
}

struct TimedResidues {
  std::vector<mpz_class> values;
  double seconds = 0.0;
  std::uint64_t product_multiplications = 0u;
  std::uint64_t correction_powm = 0u;
  std::uint64_t shared_long_powm = 0u;
  std::uint64_t remainder_reductions = 0u;
  std::size_t max_product_bits = 0u;
  double product_seconds = 0.0;
  double long_powm_seconds = 0.0;
  double remainder_seconds = 0.0;
  double correction_seconds = 0.0;
};

TimedResidues scalar_residues(
    const std::vector<std::vector<mpz_class> >& rows) {
  TimedResidues result;
  const auto begin = std::chrono::steady_clock::now();
  const mpz_class two(2u);
  for (std::size_t row = 0; row < rows.size(); ++row) {
    for (std::size_t i = 0; i < rows[row].size(); ++i) {
      const mpz_class exponent = (rows[row][i] - 1u) / 2u;
      mpz_class residue;
      mpz_powm(residue.get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(),
               rows[row][i].get_mpz_t());
      result.values.push_back(std::move(residue));
    }
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  return result;
}

TimedResidues graph_residues(
    const std::vector<std::vector<mpz_class> >& rows) {
  TimedResidues result;
  const auto begin = std::chrono::steady_clock::now();
  const mpz_class two(2u);
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (rows[row].empty())
      continue;
    const mpz_class minimum = rows[row].front();
    if (mpz_even_p(minimum.get_mpz_t()) != 0)
      throw std::runtime_error("minimum modulus is not odd");
    const mpz_class common_exponent = (minimum - 1u) / 2u;
    const auto product_begin = std::chrono::steady_clock::now();
    const ProductTree product_tree = build_product_tree(rows[row]);
    result.product_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - product_begin).count();
    result.product_multiplications += product_tree.multiplications;
    const mpz_class& product = product_tree.levels.back().front();
    result.max_product_bits = std::max<std::size_t>(
        result.max_product_bits,
        mpz_sizeinbase(product.get_mpz_t(), 2));
    mpz_class shared;
    const auto powm_begin = std::chrono::steady_clock::now();
    mpz_powm(shared.get_mpz_t(), two.get_mpz_t(),
             common_exponent.get_mpz_t(), product.get_mpz_t());
    result.long_powm_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - powm_begin).count();
    ++result.shared_long_powm;

    const auto remainder_begin = std::chrono::steady_clock::now();
    const std::vector<mpz_class> common_residues = remainder_tree_leaves(
        product_tree, shared, &result.remainder_reductions);
    result.remainder_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - remainder_begin).count();
    if (common_residues.size() != rows[row].size())
      throw std::runtime_error("remainder tree shape mismatch");

    const auto correction_begin = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < rows[row].size(); ++i) {
      if (mpz_even_p(rows[row][i].get_mpz_t()) != 0 ||
          rows[row][i] < minimum)
        throw std::runtime_error("graph modulus parity/order mismatch");
      const mpz_class difference = rows[row][i] - minimum;
      if (mpz_even_p(difference.get_mpz_t()) == 0)
        throw std::runtime_error("graph exponent delta is not integral");
      const mpz_class delta_mpz = difference / 2u;
      if (delta_mpz < 0 || mpz_fits_ulong_p(delta_mpz.get_mpz_t()) == 0)
        throw std::runtime_error("short exponent delta out of range");
      const unsigned long delta = delta_mpz.get_ui();
      mpz_class correction;
      mpz_powm_ui(correction.get_mpz_t(), two.get_mpz_t(), delta,
                  rows[row][i].get_mpz_t());
      ++result.correction_powm;
      result.values.push_back(
          (common_residues[i] * correction) % rows[row][i]);
    }
    result.correction_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - correction_begin).count();
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  return result;
}

std::uint64_t decision_hash(
    const std::vector<std::vector<mpz_class> >& rows,
    const std::vector<mpz_class>& residues,
    std::uint64_t* positives) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  std::size_t index = 0u;
  *positives = 0u;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    for (std::size_t i = 0; i < rows[row].size(); ++i, ++index) {
      const unsigned long modulo_eight =
          mpz_fdiv_ui(rows[row][i].get_mpz_t(), 8u);
      bool positive = false;
      if (modulo_eight == 1u || modulo_eight == 7u) {
        positive = residues[index] == 1u;
      } else {
        positive = residues[index] == rows[row][i] - 1u;
      }
      *positives += positive ? 1u : 0u;
      hash ^= static_cast<std::uint64_t>(row);
      hash *= UINT64_C(1099511628211);
      hash ^= static_cast<std::uint64_t>(i);
      hash *= UINT64_C(1099511628211);
      hash ^= positive ? UINT64_C(1) : UINT64_C(0);
      hash *= UINT64_C(1099511628211);
    }
  }
  if (index != residues.size())
    throw std::runtime_error("decision hash shape mismatch");
  return hash;
}

void fnv_update_mpz(std::uint64_t* hash, const mpz_class& value) {
  const std::size_t bytes =
      (mpz_sizeinbase(value.get_mpz_t(), 2) + 7u) / 8u;
  std::vector<unsigned char> exported(bytes == 0u ? 1u : bytes, 0u);
  std::size_t written = 0u;
  mpz_export(exported.data(), &written, 1, 1, 1, 0, value.get_mpz_t());
  for (unsigned shift = 0u; shift < 8u; ++shift) {
    *hash ^= static_cast<std::uint64_t>((written >> (shift * 8u)) & 0xffu);
    *hash *= UINT64_C(1099511628211);
  }
  for (std::size_t i = 0u; i < written; ++i) {
    *hash ^= exported[i];
    *hash *= UINT64_C(1099511628211);
  }
}

std::uint64_t corpus_hash(
    const std::vector<std::vector<mpz_class> >& rows) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t row = 0u; row < rows.size(); ++row) {
    for (std::size_t i = 0u; i < rows[row].size(); ++i) {
      fnv_update_mpz(&hash, rows[row][i]);
    }
  }
  return hash;
}

std::uint64_t residue_hash(const std::vector<mpz_class>& residues) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t i = 0u; i < residues.size(); ++i)
    fnv_update_mpz(&hash, residues[i]);
  return hash;
}

void require_equal(const TimedResidues& left, const TimedResidues& right,
                   const char* label) {
  if (left.values.size() != right.values.size())
    throw std::runtime_error(std::string(label) + " size mismatch");
  for (std::size_t i = 0; i < left.values.size(); ++i) {
    if (left.values[i] != right.values[i])
      throw std::runtime_error(std::string(label) + " residue mismatch");
  }
}

}  // namespace

#ifndef E03D_SHARED_MULTIMODULUS_GRAPH_ENTRY
#define E03D_SHARED_MULTIMODULUS_GRAPH_ENTRY main
#endif

int E03D_SHARED_MULTIMODULUS_GRAPH_ENTRY(int argc, char** argv) {
  const char* input = argument(argc, argv, "--input");
  if (input == NULL) {
    std::cerr << "usage: e03d-shared-multimodulus-graph-screen --input CRT\n";
    return 2;
  }
  const auto total_begin = std::chrono::steady_clock::now();
  try {
    const UnresolvedDomain domain = build_unresolved_domain(input);

    const TimedResidues scalar_first = scalar_residues(domain.rows);
    const TimedResidues graph_first = graph_residues(domain.rows);
    const TimedResidues graph_second = graph_residues(domain.rows);
    const TimedResidues scalar_second = scalar_residues(domain.rows);
    require_equal(scalar_first, graph_first, "scalar/graph-first");
    require_equal(scalar_first, graph_second, "scalar/graph-second");
    require_equal(scalar_first, scalar_second, "scalar repeat");

    std::uint64_t positives = 0u;
    std::uint64_t graph_positives = 0u;
    const std::uint64_t scalar_hash =
        decision_hash(domain.rows, scalar_first.values, &positives);
    const std::uint64_t graph_hash =
        decision_hash(domain.rows, graph_first.values, &graph_positives);
    if (positives != 104u || graph_positives != positives ||
        graph_hash != scalar_hash)
      throw std::runtime_error("Euler-Jacobi decision identity mismatch");
    const std::uint64_t ordered_corpus_hash = corpus_hash(domain.rows);
    const std::uint64_t ordered_residue_hash =
        residue_hash(scalar_first.values);

    const double scalar_seconds =
        (scalar_first.seconds + scalar_second.seconds) / 2.0;
    const double graph_seconds =
        (graph_first.seconds + graph_second.seconds) / 2.0;
    const double layer_speedup = scalar_seconds / graph_seconds;
    const double common_seconds =
        domain.prime_seconds + domain.projection_seconds;
    const double host_total_speedup =
        (common_seconds + scalar_seconds) /
        (common_seconds + graph_seconds);
    const bool causal_pass = layer_speedup >= 33.0;
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_begin).count();

    std::cout << std::fixed << std::setprecision(12)
              << "status=" << (causal_pass ? "PASS_CAUSAL" : "REJECT_CAUSAL")
              << " unresolved=" << domain.unresolved
              << " covered=" << domain.covered
              << " scalar_seconds=" << scalar_seconds
              << " graph_seconds=" << graph_seconds
              << " residual_layer_speedup=" << layer_speedup
              << " common_prime_factor_seconds=" << common_seconds
              << " host_total_speedup=" << host_total_speedup
              << " decisions=" << scalar_first.values.size()
              << " positives=" << positives
              << " decision_fnv64=" << scalar_hash
              << " corpus_fnv64=" << ordered_corpus_hash
              << " residue_fnv64=" << ordered_residue_hash
              << " shared_long_powm=" << graph_first.shared_long_powm
              << " correction_powm=" << graph_first.correction_powm
              << " product_multiplications="
              << graph_first.product_multiplications
              << " remainder_reductions="
              << graph_first.remainder_reductions
              << " max_product_bits=" << graph_first.max_product_bits
              << " graph_product_seconds=" << graph_first.product_seconds
              << " graph_long_powm_seconds="
              << graph_first.long_powm_seconds
              << " graph_remainder_seconds="
              << graph_first.remainder_seconds
              << " graph_correction_seconds="
              << graph_first.correction_seconds
              << " factor_events=" << domain.factor_events
              << " duplicate_factor_events=" << domain.duplicate_events
              << " prime_seconds=" << domain.prime_seconds
              << " projection_seconds=" << domain.projection_seconds
              << " total_seconds=" << total_seconds
              << " residue_mismatches=0 omitted=0 duplicated=0"
              << " scalar_long_powm_in_graph=0 order=scalar-graph-graph-scalar\n";
    return causal_pass ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "E03d shared multi-modulus graph failed: "
              << error.what() << '\n';
    return 1;
  }
}
