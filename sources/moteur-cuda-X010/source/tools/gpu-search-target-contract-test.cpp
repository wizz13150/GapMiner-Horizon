#include "../src/gpu/plugin/v2/GpuJobAbiCompatibility.h"
#include "../src/gpu/plugin/v2/GpuJobBuilder.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using gapminer::gpu::GpuMiningMode;
using gapminer::gpu::GpuWork;
using gapminer::gpu::plugin::v2::GpuCrtJobRequest;
using gapminer::gpu::plugin::v2::GpuIndependentJobRequest;

constexpr std::uint64_t q48(unsigned merit) {
  return static_cast<std::uint64_t>(merit) << 48u;
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

GpuWork make_work(GpuMiningMode mode,
                  std::uint64_t search_target_q48) {
  GpuWork work;
  work.generation = 7u;
  work.device_index = 1u;
  work.mode = mode;
  work.shift = 32u;
  work.target = q48(22u);
  work.search_target_q48 = search_target_q48;
  work.nonce = 19u;
  work.header_hash_words_le = {
      UINT32_C(0x01234567), UINT32_C(0x89abcdef),
      UINT32_C(0x76543210), UINT32_C(0xfedcba98),
      UINT32_C(0x0badc0de), UINT32_C(0x13579bdf),
      UINT32_C(0x2468ace0), UINT32_C(0x80000001)};
  return work;
}

void check_normalization(const gm_gpu_job_v2 &template_job) {
  using namespace gapminer::gpu::plugin::v2;

  gm_gpu_job_v2 current = template_job;
  current.struct_size = sizeof(current);
  current.abi_version = GM_GPU_ABI_V2;
  current.work.exact_target = q48(22u);
  current.search_target_q48 = 0u;

  gm_gpu_job_v2 normalized{};
  require(normalize_gpu_job(&current, &normalized),
          "current job normalization failed");
  require(normalized.struct_size == sizeof(normalized),
          "normalized current job has wrong size");
  require(gpu_job_search_target_q48(normalized) == q48(22u),
          "zero search target did not inherit consensus target");

  current.search_target_q48 = q48(30u);
  require(normalize_gpu_job(&current, &normalized),
          "explicit target normalization failed");
  require(gpu_job_search_target_q48(normalized) == q48(30u),
          "explicit search target did not survive normalization");
  require(normalized.work.exact_target == q48(22u),
          "search target mutated consensus identity");

  current.search_target_q48 = q48(30u);
  current.struct_size = static_cast<std::uint32_t>(kLegacyGpuJobV2Size);
  alignas(gm_gpu_job_v2)
      std::array<unsigned char, kLegacyGpuJobV2Size> legacy_bytes{};
  std::memcpy(legacy_bytes.data(), &current, legacy_bytes.size());
  const auto *legacy =
      reinterpret_cast<const gm_gpu_job_v2 *>(legacy_bytes.data());
  require(normalize_gpu_job(legacy, &normalized),
          "legacy job normalization failed");
  require(normalized.search_target_q48 == 0u,
          "legacy job observed bytes beyond its prefix");
  require(gpu_job_search_target_q48(normalized) == q48(22u),
          "legacy job did not inherit consensus target");

  current.struct_size = sizeof(current);
  current.search_target_q48 = q48(30u);
  for (std::size_t size = kLegacyGpuJobV2Size + 1u;
       size < sizeof(gm_gpu_job_v2);
       ++size) {
    current.struct_size = static_cast<std::uint32_t>(size);
    require(!normalize_gpu_job(&current, &normalized),
            "partial ABI tail was accepted");
  }

  current.struct_size = sizeof(current) + 64u;
  require(normalize_gpu_job(&current, &normalized),
          "forward-compatible job was rejected");
  require(gpu_job_search_target_q48(normalized) == q48(30u),
          "forward-compatible prefix changed target");

  current.struct_size = sizeof(current);
  current.abi_version = GM_GPU_ABI_V2 + 1u;
  require(!normalize_gpu_job(&current, &normalized),
          "foreign ABI version was accepted");
}

void check_builders() {
  using namespace gapminer::gpu::plugin::v2;

  GpuIndependentJobRequest independent;
  independent.client_round_id = 1u;
  independent.candidate_budget = 32u;
  independent.canonical_adder = {2u};
  independent.window_stride = {64u};
  const gm_gpu_job_v2 independent_job =
      build_gpu_independent_job(
          make_work(GpuMiningMode::kGpu, q48(30u)), independent);
  require(independent_job.work.exact_target == q48(22u),
          "independent builder changed consensus target");
  require(independent_job.search_target_q48 == q48(30u),
          "independent builder dropped search target");
  check_normalization(independent_job);

  GpuCrtJobRequest crt;
  crt.client_round_id = 1u;
  crt.candidate_budget = 64u;
  crt.row_count = 1u;
  crt.round.generation = 7u;
  crt.round.device_index = 1u;
  crt.round.hazard_index = 0u;
  crt.round.scan_begin = 0u;
  crt.round.scan_end = 64u;
  crt.crt_modulus = {6u};
  crt.crt_offset = {0u};
  const gm_gpu_job_v2 crt_job =
      build_gpu_crt_job(
          make_work(GpuMiningMode::kGpuCrt, q48(30u)), crt);
  require(crt_job.work.exact_target == q48(22u),
          "CRT builder changed consensus target");
  require(crt_job.search_target_q48 == q48(30u),
          "CRT builder dropped search target");
  check_normalization(crt_job);

  const gm_gpu_job_v2 inherited_job =
      build_gpu_crt_job(
          make_work(GpuMiningMode::kGpuCrt, 0u), crt);
  require(inherited_job.search_target_q48 == 0u,
          "legacy/default builder did not preserve zero inheritance");
  require(gpu_job_search_target_q48(inherited_job) == q48(22u),
          "legacy/default builder inherited the wrong target");
}

}  // namespace

int main(int argc, char **argv) {
  try {
    double requested_seconds = 30.0;
    if (argc == 3 && std::string(argv[1]) == "--seconds")
      requested_seconds = std::stod(argv[2]);
    if (requested_seconds < 20.0 || requested_seconds > 55.0)
      throw std::invalid_argument("seconds must be in [20,55]");

    check_builders();
    const auto started = std::chrono::steady_clock::now();
    std::uint64_t iterations = 0u;
    gm_gpu_job_v2 job{};
    job.struct_size = sizeof(job);
    job.abi_version = GM_GPU_ABI_V2;
    job.work.exact_target = q48(22u);
    job.search_target_q48 = q48(30u);
    gm_gpu_job_v2 normalized{};
    do {
      require(gapminer::gpu::plugin::v2::normalize_gpu_job(
                  &job, &normalized),
              "repeated normalization failed");
      require(gapminer::gpu::plugin::v2::gpu_job_search_target_q48(
                  normalized) == q48(30u),
              "repeated normalization changed target");
      ++iterations;
    } while (std::chrono::duration<double>(
                 std::chrono::steady_clock::now() - started).count() <
             requested_seconds);
    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    std::cout << "GPU_SEARCH_TARGET_CONTRACT_JSON {\"status\":\"PASS\","
              << "\"wall_seconds\":" << wall << ','
              << "\"iterations\":" << iterations << ','
              << "\"legacy_size\":"
              << gapminer::gpu::plugin::v2::kLegacyGpuJobV2Size << ','
              << "\"current_size\":" << sizeof(gm_gpu_job_v2)
              << "}\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "GPU_SEARCH_TARGET_CONTRACT_FAIL "
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
