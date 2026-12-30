#pragma once

#include <cstdint>

/*
 * CMake supplies these values from CMAKE_CUDA_ARCHITECTURES.  Keeping the
 * manifest in compile definitions makes device discovery describe the code
 * images that are actually embedded in this DLL instead of a hand-maintained
 * list that can silently drift from the build.
 */
#ifndef GAPMINER_CUDA_NATIVE_CC_LIST
#define GAPMINER_CUDA_NATIVE_CC_LIST ""
#endif

#ifndef GAPMINER_CUDA_PTX_MIN_CC
#define GAPMINER_CUDA_PTX_MIN_CC 0
#endif

namespace gapminer_cuda_architecture {

inline int compute_capability_number(int major, int minor) noexcept {
  if (major < 1 || major > 99 || minor < 0 || minor > 9)
    return -1;
  return major * 10 + minor;
}

inline bool native_list_contains(const char *native_csv,
                                 int requested_cc) noexcept {
  if (native_csv == nullptr || requested_cc < 0)
    return false;

  const char *cursor = native_csv;
  while (*cursor != '\0') {
    if (*cursor == ',') {
      ++cursor;
      continue;
    }

    int value = 0;
    bool has_digit = false;
    bool valid_token = true;
    while (*cursor != '\0' && *cursor != ',') {
      if (*cursor >= '0' && *cursor <= '9') {
        has_digit = true;
        if (value > 999) {
          valid_token = false;
        } else {
          value = value * 10 + (*cursor - '0');
        }
      } else {
        valid_token = false;
      }
      ++cursor;
    }

    if (valid_token && has_digit && value == requested_cc)
      return true;
  }
  return false;
}

inline bool supports_architecture(int major,
                                  int minor,
                                  const char *native_csv,
                                  int minimum_virtual_cc) noexcept {
  const int requested_cc =
      compute_capability_number(major, minor);
  if (requested_cc < 0)
    return false;

  if (native_list_contains(native_csv, requested_cc))
    return true;

  /*
   * PTX compiled for compute_XY may be JIT-compiled for a device with an
   * equal or newer compute capability.  Driver/PTX compatibility is checked
   * independently by the real kernel probe during context creation.
   */
  return minimum_virtual_cc > 0 &&
         requested_cc >= minimum_virtual_cc;
}

inline bool build_supports_architecture(int major,
                                        int minor) noexcept {
  return supports_architecture(
      major,
      minor,
      GAPMINER_CUDA_NATIVE_CC_LIST,
      GAPMINER_CUDA_PTX_MIN_CC);
}

}  // namespace gapminer_cuda_architecture
