#ifndef GAPMINER_PRP_AVX512_FERMAT_H
#define GAPMINER_PRP_AVX512_FERMAT_H

#include <gmp.h>
#include <cstdint>

namespace gapcoin {
namespace prp {

static const unsigned AVX512_FERMAT_LANES = 8u;
static const unsigned AVX512_FERMAT_PAIRED_LANES = 16u;

/*
 * Compute the legacy GapMiner base-2 Fermat filter for eight independent
 * odd moduli. The returned mask has bit i set exactly when
 *
 *     2^(modulus[i] - 1) mod modulus[i] == 1.
 *
 * The function must only be called after avx512_ifma_runtime_supported().
 * It returns false for invalid inputs or unsupported sizes.
 */
bool avx512_fermat_batch8(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask);

/*
 * Euler-Jacobi base-2 filter. For every odd modulus n, this computes
 * 2^((n - 1) / 2) mod n and accepts the exact Jacobi sign dictated by
 * n mod 8. Every prime passes and this filter is stronger than Fermat.
 * Although the exponent value is halved, its binary length is only one bit
 * shorter, so this is an effectiveness option rather than an assumed 2x
 * speed optimization.
 */
bool avx512_euler_batch8(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask);

/*
 * Same exact operation emitted by Clang. Release builds may include both
 * compiler variants and select this implementation only for the 25-limb
 * geometry where controlled end-to-end measurements show a material gain.
 */
bool avx512_fermat_batch8_clang(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask);

bool avx512_euler_batch8_clang(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask);

bool avx512_fermat_batch8_clang_column(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask);

bool avx512_euler_batch8_clang_column(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask);

/* Optional Apache-2.0 Intel multi-buffer research kernel. */
bool avx512_fermat_batch8_intel_ams30(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask);

/*
 * Compute two independent eight-lane batches while interleaving their IFMA
 * dependency chains. The 16-bit mask uses bit i for modulus[i].
 */
bool avx512_fermat_batch16(
    const mpz_srcptr modulus[AVX512_FERMAT_PAIRED_LANES],
    std::uint16_t* probable_prime_mask);

bool avx512_fermat_batch16_clang(
    const mpz_srcptr modulus[AVX512_FERMAT_PAIRED_LANES],
    std::uint16_t* probable_prime_mask);

}  // namespace prp
}  // namespace gapcoin

#endif
