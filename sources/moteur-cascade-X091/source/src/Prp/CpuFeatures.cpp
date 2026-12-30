#include "CpuFeatures.h"

#include <cstring>
#include <iomanip>
#include <sstream>

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace gapcoin {
namespace prp {

bool avx512_ifma_runtime_supported() {
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
  unsigned eax = 0;
  unsigned ebx = 0;
  unsigned ecx = 0;
  unsigned edx = 0;
  if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx))
    return false;
  const bool osxsave = (ecx & (1u << 27u)) != 0u;
  const bool avx = (ecx & (1u << 28u)) != 0u;
  if (!osxsave || !avx)
    return false;

  const unsigned long long xcr0 = _xgetbv(0u);
  const bool zmm_state_enabled = (xcr0 & 0xe6u) == 0xe6u;
  if (!zmm_state_enabled)
    return false;

  if (!__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx))
    return false;
  const bool avx512f = (ebx & (1u << 16u)) != 0u;
  const bool avx512dq = (ebx & (1u << 17u)) != 0u;
  const bool avx512ifma = (ebx & (1u << 21u)) != 0u;
  return avx512f && avx512dq && avx512ifma;
#else
  return false;
#endif
}

std::string cpu_fingerprint() {
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
  const unsigned maximum_leaf = __get_cpuid_max(0u, NULL);
  if (maximum_leaf == 0u)
    return "x86-cpuid-unavailable";

  unsigned eax = 0;
  unsigned ebx = 0;
  unsigned ecx = 0;
  unsigned edx = 0;
  __cpuid(0u, eax, ebx, ecx, edx);
  char vendor[13];
  std::memcpy(vendor, &ebx, sizeof(ebx));
  std::memcpy(vendor + 4, &edx, sizeof(edx));
  std::memcpy(vendor + 8, &ecx, sizeof(ecx));
  vendor[12] = '\0';

  unsigned signature = 0;
  unsigned feature_ecx = 0;
  unsigned feature_edx = 0;
  if (maximum_leaf >= 1u)
    __cpuid(1u, signature, ebx, feature_ecx, feature_edx);

  unsigned feature7_ebx = 0;
  unsigned feature7_ecx = 0;
  unsigned feature7_edx = 0;
  if (maximum_leaf >= 7u)
    __cpuid_count(
        7u, 0u, eax, feature7_ebx, feature7_ecx, feature7_edx);

  std::ostringstream out;
  out << vendor
      << "|sig=" << std::hex << std::setfill('0') << std::setw(8)
      << signature
      << "|f1c=" << std::setw(8) << feature_ecx
      << "|f1d=" << std::setw(8) << feature_edx
      << "|f7b=" << std::setw(8) << feature7_ebx
      << "|f7c=" << std::setw(8) << feature7_ecx
      << "|f7d=" << std::setw(8) << feature7_edx;
  return out.str();
#elif defined(__aarch64__)
  return "aarch64";
#elif defined(__arm__)
  return "arm";
#else
  return "non-x86-unknown";
#endif
}

}  // namespace prp
}  // namespace gapcoin
