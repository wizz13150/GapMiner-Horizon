#include "../CudaArchitecturePolicy.h"

#include <cstdlib>
#include <iostream>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

}  // namespace

int main() {
  using gapminer_cuda_architecture::native_list_contains;
  using gapminer_cuda_architecture::supports_architecture;

  require(native_list_contains("75,86,89,90", 75),
          "first native architecture was not recognized");
  require(native_list_contains("75,86,89,90", 89),
          "middle native architecture was not recognized");
  require(native_list_contains("75,86,89,90", 90),
          "last native architecture was not recognized");
  require(!native_list_contains("75,86,89,90", 80),
          "absent native architecture was accepted");
  require(!native_list_contains("86x,89", 86),
          "malformed native architecture token was accepted");
  require(native_list_contains("86x,89", 89),
          "valid token after malformed token was lost");

  require(supports_architecture(8, 6, "86", 0),
          "native sm_86 image was rejected");
  require(!supports_architecture(8, 9, "86", 0),
          "unlisted architecture was accepted without PTX");

  require(!supports_architecture(8, 0, "86", 86),
          "device older than the PTX target was accepted");
  require(supports_architecture(8, 6, "86", 86),
          "device equal to the PTX target was rejected");
  require(supports_architecture(8, 9, "86", 86),
          "newer device was not accepted through PTX");
  require(supports_architecture(12, 1, "", 75),
          "three-digit future compute capability was rejected");

  require(!supports_architecture(0, 0, "86", 75),
          "invalid major version was accepted");
  require(!supports_architecture(8, 10, "86", 75),
          "invalid minor version was accepted");

  std::cout << "PASS: CUDA architecture policy\n";
  return 0;
}
