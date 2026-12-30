#ifndef GAPMINER_PRP_CPU_FEATURES_H
#define GAPMINER_PRP_CPU_FEATURES_H

#include <string>

namespace gapcoin {
namespace prp {

/*
 * True only when both the CPU and the operating system can execute the
 * AVX-512 IFMA kernel. The generic translation unit contains no AVX-512
 * instructions, so this check is safe on Intel and AMD fallback systems.
 */
bool avx512_ifma_runtime_supported();

/*
 * Stable processor identity used to scope persisted autotuning profiles.
 * On x86 this is derived from CPUID rather than operating-system
 * environment variables, which are commonly absent on Linux.
 */
std::string cpu_fingerprint();

}  // namespace prp
}  // namespace gapcoin

#endif
