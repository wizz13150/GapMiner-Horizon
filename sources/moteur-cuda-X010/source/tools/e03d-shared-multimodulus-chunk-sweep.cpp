// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only causal screen for the changed-axis version of the shared-exponent
// product-modulus graph: bound product width by chunking each row.
#define E03D_SHARED_MULTIMODULUS_GRAPH_ENTRY \
  e03d_shared_multimodulus_graph_embedded_main
#include "e03d-shared-multimodulus-graph-screen.cpp"
#undef E03D_SHARED_MULTIMODULUS_GRAPH_ENTRY

#include <array>
#include <limits>

namespace {

TimedResidues chunked_graph_residues(
    const std::vector<std::vector<mpz_class> >& rows,
    std::size_t chunk_size) {
  if (chunk_size == 0u)
    throw std::runtime_error("zero graph chunk size");
  TimedResidues result;
  const auto begin = std::chrono::steady_clock::now();
  const mpz_class two(2u);
  for (const std::vector<mpz_class>& row : rows) {
    for (std::size_t chunk_begin = 0u; chunk_begin < row.size();
         chunk_begin += chunk_size) {
      const std::size_t chunk_end =
          std::min(row.size(), chunk_begin + chunk_size);
      const std::vector<mpz_class> chunk(
          row.begin() + static_cast<std::ptrdiff_t>(chunk_begin),
          row.begin() + static_cast<std::ptrdiff_t>(chunk_end));
      const mpz_class minimum = chunk.front();
      const mpz_class common_exponent = (minimum - 1u) / 2u;

      const auto product_begin = std::chrono::steady_clock::now();
      const ProductTree product_tree = build_product_tree(chunk);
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
      const std::vector<mpz_class> common_residues =
          remainder_tree_leaves(product_tree, shared,
                                &result.remainder_reductions);
      result.remainder_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - remainder_begin).count();
      if (common_residues.size() != chunk.size())
        throw std::runtime_error("chunked remainder shape mismatch");

      const auto correction_begin = std::chrono::steady_clock::now();
      for (std::size_t i = 0u; i < chunk.size(); ++i) {
        const mpz_class difference = chunk[i] - minimum;
        if (difference < 0 || mpz_even_p(difference.get_mpz_t()) == 0)
          throw std::runtime_error("chunked exponent delta mismatch");
        const mpz_class delta_mpz = difference / 2u;
        if (mpz_fits_ulong_p(delta_mpz.get_mpz_t()) == 0)
          throw std::runtime_error("chunked exponent delta overflow");
        mpz_class correction(1u);
        if (delta_mpz != 0u) {
          mpz_powm_ui(correction.get_mpz_t(), two.get_mpz_t(),
                      delta_mpz.get_ui(), chunk[i].get_mpz_t());
          ++result.correction_powm;
        }
        result.values.push_back(
            (common_residues[i] * correction) % chunk[i]);
      }
      result.correction_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - correction_begin).count();
    }
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  const char* input = argument(argc, argv, "--input");
  if (input == NULL) {
    std::cerr << "usage: e03d-shared-multimodulus-chunk-sweep --input CRT\n";
    return 2;
  }
  try {
    const UnresolvedDomain domain = build_unresolved_domain(input);
    const TimedResidues scalar = scalar_residues(domain.rows);
    const std::array<std::size_t, 10u> chunk_sizes = {
        1u, 2u, 4u, 8u, 16u, 24u, 32u, 48u, 64u, 128u};
    double best_speedup = 0.0;
    std::size_t best_chunk = 0u;
    std::size_t best_product_bits = 0u;
    std::uint64_t sweep_digest = UINT64_C(1469598103934665603);
    std::cout << std::fixed << std::setprecision(9);
    for (const std::size_t chunk_size : chunk_sizes) {
      const TimedResidues candidate =
          chunked_graph_residues(domain.rows, chunk_size);
      require_equal(scalar, candidate, "scalar/chunked graph");
      const double speedup = scalar.seconds / candidate.seconds;
      if (speedup > best_speedup) {
        best_speedup = speedup;
        best_chunk = chunk_size;
        best_product_bits = candidate.max_product_bits;
      }
      sweep_digest ^= static_cast<std::uint64_t>(chunk_size);
      sweep_digest *= UINT64_C(1099511628211);
      sweep_digest ^= residue_hash(candidate.values);
      sweep_digest *= UINT64_C(1099511628211);
      std::cout << "CHUNK chunk=" << chunk_size
                << " seconds=" << candidate.seconds
                << " speedup_vs_scalar=" << speedup
                << " max_product_bits=" << candidate.max_product_bits
                << " shared_long_powm=" << candidate.shared_long_powm
                << " correction_powm=" << candidate.correction_powm
                << '\n';
    }
    std::cout << "E03D_SHARED_MULTIMODULUS_CHUNK_SWEEP status="
              << (best_speedup > 1.05 ? "LOCALLY_POSITIVE" : "REJECT_CAUSAL")
              << " unresolved=" << domain.unresolved
              << " scalar_seconds=" << scalar.seconds
              << " best_chunk=" << best_chunk
              << " best_speedup_vs_scalar=" << best_speedup
              << " best_max_product_bits=" << best_product_bits
              << " sweep_digest_fnv64=" << sweep_digest
              << " mismatches=0 exact_claim=1 cuda_claim=0"
              << " performance_layer=host_gmp_only miner_e2e_claim=0"
              << " promotion=0\n";
    return best_speedup > 1.05 ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "E03D_SHARED_MULTIMODULUS_CHUNK_SWEEP FAIL "
              << error.what() << '\n';
    return 1;
  }
}
