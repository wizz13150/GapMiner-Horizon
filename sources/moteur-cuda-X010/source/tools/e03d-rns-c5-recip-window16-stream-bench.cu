// SPDX-License-Identifier: GPL-3.0-or-later
// Exact sm_86 throughput harness for the already-derived C5 CUDA kernel.
#define main c5_host_gate_main
#include "e03d-rns-c5-recip-window16-stream.cu"
#undef main

#include <memory>
#include <sstream>

namespace {

void cuda_check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::ostringstream message;
    message << operation << ": " << cudaGetErrorString(status);
    throw std::runtime_error(message.str());
  }
}

template <typename T>
struct DeviceBuffer {
  T* pointer = nullptr;
  std::size_t count = 0u;

  explicit DeviceBuffer(std::size_t elements) : count(elements) {
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&pointer),
                          count * sizeof(T)),
               "cudaMalloc");
  }
  ~DeviceBuffer() {
    if (pointer != nullptr)
      cudaFree(pointer);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Event {
  cudaEvent_t value{};
  Event() { cuda_check(cudaEventCreate(&value), "cudaEventCreate"); }
  ~Event() {
    if (value != nullptr)
      cudaEventDestroy(value);
  }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

std::array<RnsValue, kTargets> expected_terminals(
    HostCommon* common, std::uint64_t* correction_count,
    std::uint32_t operation_limit) {
  build_windows(common);
  std::array<RnsValue, kTargets> state{};
  std::uint32_t position = 765u;
  for (std::size_t target = 0u; target < kTargets; ++target) {
    const std::uint32_t index = extract_bits_le(
        common->target[target].exponent.data(), position, kWindowBits);
    state[target] = common->target[target].window[index];
  }

  std::uint64_t operations = 0u;
  auto execute = [&](bool square) {
    std::array<RnsValue, kTargets> next{};
    for (std::size_t target = 0u; target < kTargets; ++target) {
      const std::uint32_t index = square
          ? 0u
          : extract_bits_le(common->target[target].exponent.data(),
                            position, kWindowBits);
      const RnsValue& right = square
          ? state[target]
          : common->target[target].window[index];
      next[target] = multiply_host(
          *common, common->target[target], state[target], right,
          Mapping::Streamed, correction_count);
    }
    state = next;
    ++operations;
  };

  for (std::size_t round = 0u;
       round < kWindowRounds && operations < operation_limit; ++round) {
    for (std::size_t square = 0u;
         square < kWindowBits && operations < operation_limit; ++square)
      execute(true);
    if (operations == operation_limit)
      break;
    position -= kWindowBits;
    execute(false);
  }
  require(operations == operation_limit,
          "C5 expected schedule mismatch");
  return state;
}

DeviceGroup make_group(const HostCommon& common) {
  DeviceGroup group{};
  std::copy(common.inverse_m_n.begin(), common.inverse_m_n.end(),
            group.inverse_m_n);
  group.inverse_m_redundant = common.inverse_m_redundant;
  for (std::size_t target = 0u; target < kTargets; ++target) {
    const HostTarget& source = common.target[target];
    DeviceTarget& destination = group.target[target];
    std::copy(source.neg_inverse_m.begin(), source.neg_inverse_m.end(),
              destination.neg_inverse_m);
    std::copy(source.modulus_n.begin(), source.modulus_n.end(),
              destination.modulus_n);
    destination.modulus_redundant = source.modulus_redundant;
    std::copy(source.exponent.begin(), source.exponent.end(),
              destination.exponent);
    for (std::size_t index = 0u; index < kWindowEntries; ++index) {
      std::copy(source.window[index].m.begin(), source.window[index].m.end(),
                destination.window_m[index]);
      std::copy(source.window[index].n.begin(), source.window[index].n.end(),
                destination.window_n[index]);
      destination.window_redundant[index] =
          source.window[index].redundant;
    }
    std::copy(source.expected_montgomery_m.begin(),
              source.expected_montgomery_m.end(),
              destination.expected_montgomery_m);
    destination.expected_pass = source.expected_pass ? 1u : 0u;
  }
  return group;
}

std::string uuid_string(const cudaUUID_t& uuid) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string raw;
  raw.reserve(32u);
  for (unsigned index = 0u; index < 16u; ++index) {
    const unsigned byte = static_cast<unsigned char>(uuid.bytes[index]);
    raw.push_back(digits[byte >> 4u]);
    raw.push_back(digits[byte & 15u]);
  }
  return "GPU-" + raw.substr(0u, 8u) + "-" + raw.substr(8u, 4u) + "-" +
      raw.substr(12u, 4u) + "-" + raw.substr(16u, 4u) + "-" +
      raw.substr(20u, 12u);
}

std::uint64_t parse_number(const char* text, const char* name,
                           std::uint64_t minimum,
                           std::uint64_t maximum) {
  char* end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value < minimum ||
      value > maximum) {
    std::ostringstream message;
    message << name << " outside [" << minimum << "," << maximum << "]";
    throw std::runtime_error(message.str());
  }
  return static_cast<std::uint64_t>(value);
}

const char* option(int argc, char** argv, const char* name) {
  for (int index = 1; index + 1 < argc; ++index) {
    if (std::string(argv[index]) == name)
      return argv[index + 1];
  }
  return nullptr;
}

void launch_grid(
    std::size_t group_count, const unsigned char* b_tiles,
    const std::uint64_t* weights, const std::uint16_t* moduli,
    const std::uint16_t* products, const std::uint32_t* reciprocals,
    std::uint16_t redundant_modulus, const DeviceGroup* groups,
    DeviceOutput* outputs, std::uint32_t operation_limit);

__global__ void c5_debug_grid_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* products,
    const std::uint32_t* reciprocals, std::uint16_t redundant_modulus,
    const DeviceGroup* groups, std::size_t group_count,
    DeviceOutput* outputs, std::uint32_t operation_limit) {
  if (threadIdx.x >= 32u || blockIdx.x >= group_count)
    return;
  const unsigned lane = threadIdx.x & 31u;
  const DeviceGroup& group = groups[blockIdx.x];
  DeviceOutput* output = outputs + blockIdx.x;
  __shared__ Shared16 shared;
  if (lane == 0u) {
    output->error_mask = 0u;
    output->corrections = 0u;
    output->operations = 0u;
  }
  __syncwarp();
  constexpr std::size_t main_cells = kTargets * kBaseWords;
  std::uint32_t position = 765u;
  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint32_t index = extract_bits_le(
        group.target[target].exponent, position, kWindowBits);
    shared.state_m[target][word] =
        group.target[target].window_m[index][word];
    shared.state_n[target][word] =
        group.target[target].window_n[index][word];
  }
  if (lane < kTargets) {
    const std::uint32_t index = extract_bits_le(
        group.target[lane].exponent, position, kWindowBits);
    shared.state_r[lane] = group.target[lane].window_redundant[index];
  }
  __syncwarp();

  std::uint32_t operations = 0u;
  for (std::size_t round = 0u;
       round < kWindowRounds && operations < operation_limit; ++round) {
    for (std::size_t square = 0u;
         square < kWindowBits && operations < operation_limit; ++square) {
      montgomery_step_device(
          true, b_tiles, weights, output_moduli, products, reciprocals,
          redundant_modulus, group, shared, output);
      ++operations;
    }
    if (operations == operation_limit)
      break;
    position -= kWindowBits;
    for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
      const std::size_t target = cell / kBaseWords;
      const std::size_t word = cell % kBaseWords;
      const std::uint32_t index = extract_bits_le(
          group.target[target].exponent, position, kWindowBits);
      shared.multiplier_m[target][word] =
          group.target[target].window_m[index][word];
      shared.multiplier_n[target][word] =
          group.target[target].window_n[index][word];
    }
    if (lane < kTargets) {
      const std::uint32_t index = extract_bits_le(
          group.target[lane].exponent, position, kWindowBits);
      shared.multiplier_r[lane] =
          group.target[lane].window_redundant[index];
    }
    __syncwarp();
    montgomery_step_device(
        false, b_tiles, weights, output_moduli, products, reciprocals,
        redundant_modulus, group, shared, output);
    ++operations;
  }

  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    output->final_m[target][word] = shared.state_m[target][word];
    output->final_n[target][word] = shared.state_n[target][word];
  }
  if (lane < kTargets) {
    output->final_redundant[lane] = shared.state_r[lane];
    output->decisions[lane] = 0u;
    if (operation_limit == kWindowOperations) {
      bool match = true;
      for (std::size_t word = 0u; word < kBaseWords; ++word) {
        match = match && shared.state_m[lane][word] ==
                             group.target[lane].expected_montgomery_m[word];
      }
      output->decisions[lane] = match ? 1u : 0u;
      if (output->decisions[lane] != group.target[lane].expected_pass)
        set_error(output, 8u);
    }
  }
}

void launch_grid(
    std::size_t group_count, const unsigned char* b_tiles,
    const std::uint64_t* weights, const std::uint16_t* moduli,
    const std::uint16_t* products, const std::uint32_t* reciprocals,
    std::uint16_t redundant_modulus, const DeviceGroup* groups,
    DeviceOutput* outputs, std::uint32_t operation_limit) {
  if (operation_limit != kWindowOperations) {
    c5_debug_grid_kernel<<<static_cast<unsigned>(group_count), 32u>>>(
        b_tiles, weights, moduli, products, reciprocals,
        redundant_modulus, groups, group_count, outputs, operation_limit);
    cuda_check(cudaGetLastError(), "C5 debug kernel launch");
    return;
  }
  rns_c5_recip_window16_stream_kernel<<<
      static_cast<unsigned>(group_count), 32u>>>(
      b_tiles, weights, moduli, products, reciprocals,
      redundant_modulus, groups, group_count, outputs);
  cuda_check(cudaGetLastError(), "C5 kernel launch");
}

void validate_outputs(
    const std::vector<DeviceOutput>& outputs,
    const HostCommon& common,
    const std::array<RnsValue, kTargets>& expected,
    std::uint64_t expected_corrections,
    std::uint32_t operation_limit) {
  for (std::size_t group_index = 0u; group_index < outputs.size();
       ++group_index) {
    const DeviceOutput& output = outputs[group_index];
    require(output.error_mask == 0u, "C5 device error mask");
    require(output.operations == kTargets * operation_limit,
            "C5 device operation conservation");
    for (std::size_t target = 0u; target < kTargets; ++target) {
      for (std::size_t word = 0u; word < kBaseWords; ++word) {
        if (output.final_m[target][word] != expected[target].m[word] ||
            output.final_n[target][word] != expected[target].n[word]) {
          std::ostringstream message;
          message << "C5 terminal residue mismatch group=" << group_index
                  << " target=" << target << " word=" << word
                  << " expected_m=" << expected[target].m[word]
                  << " observed_m=" << output.final_m[target][word]
                  << " expected_n=" << expected[target].n[word]
                  << " observed_n=" << output.final_n[target][word];
          if (operation_limit == 0u && word == 0u) {
            const std::uint32_t expected_index = extract_bits_le(
                common.target[target].exponent.data(), 765u, kWindowBits);
            message << " expected_window=" << expected_index
                    << " observed_window_matches=";
            bool any = false;
            for (std::size_t candidate = 0u; candidate < kTargets;
                 ++candidate) {
              for (std::size_t index = 0u; index < kWindowEntries; ++index) {
                if (common.target[candidate].window[index].m[0] ==
                        output.final_m[target][0] &&
                    common.target[candidate].window[index].n[0] ==
                        output.final_n[target][0]) {
                  message << candidate << ':' << index << ',';
                  any = true;
                }
              }
            }
            if (!any)
              message << "none";
          }
          throw std::runtime_error(message.str());
        }
      }
      require(output.final_redundant[target] == expected[target].redundant,
              "C5 terminal redundant mismatch");
      if (operation_limit == kWindowOperations) {
        require(output.decisions[target] ==
                    (common.target[target].expected_pass ? 1u : 0u),
                "C5 terminal decision mismatch");
      }
    }
    if (output.corrections != expected_corrections) {
      std::ostringstream message;
      message << "C5 correction conservation expected="
              << expected_corrections << " observed=" << output.corrections;
      throw std::runtime_error(message.str());
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* fixture_path = option(argc, argv, "--fixture");
  const char* target_ms_text = option(argc, argv, "--target-ms");
  const char* groups_text = option(argc, argv, "--groups");
  const char* operations_text = option(argc, argv, "--operations");
  if (argc != 9 || fixture_path == nullptr || target_ms_text == nullptr ||
      groups_text == nullptr || operations_text == nullptr) {
    std::cerr << "usage: e03d-rns-c5-recip-window16-stream-bench "
                 "--fixture FILE --target-ms 1000..10000 --groups 82..1024 "
                 "--operations 0..918\n";
    return 2;
  }

  try {
    const std::uint64_t target_ms = parse_number(
        target_ms_text, "--target-ms", 1000u, 10000u);
    const std::size_t group_count = static_cast<std::size_t>(parse_number(
        groups_text, "--groups", 82u, 1024u));
    const std::uint32_t operation_limit = static_cast<std::uint32_t>(
        parse_number(operations_text, "--operations", 0u,
                     kWindowOperations));
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count == 1, "C5 requires one visible CUDA device");
    cudaDeviceProp properties{};
    cuda_check(cudaGetDeviceProperties(&properties, 0),
               "cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "C5 requires sm_86");

    const std::vector<unsigned char> fixture = read_file(fixture_path);
    auto common = std::make_unique<HostCommon>(parse_fixture(fixture));
    std::uint64_t expected_corrections = 0u;
    const std::array<RnsValue, kTargets> expected =
        expected_terminals(common.get(), &expected_corrections,
                           operation_limit);
    const DeviceGroup one_group = make_group(*common);
    std::vector<DeviceGroup> host_groups(group_count, one_group);
    std::vector<DeviceOutput> host_outputs(group_count);

    DeviceBuffer<unsigned char> d_b(common->b_tiles.size());
    DeviceBuffer<std::uint64_t> d_weights(common->weights.size());
    DeviceBuffer<std::uint16_t> d_moduli(common->moduli.size());
    DeviceBuffer<std::uint16_t> d_products(common->products.size());
    DeviceBuffer<std::uint32_t> d_reciprocals(common->reciprocals.size());
    DeviceBuffer<DeviceGroup> d_groups(group_count);
    DeviceBuffer<DeviceOutput> d_outputs(group_count);
    cuda_check(cudaMemcpy(d_b.pointer, common->b_tiles.data(),
                          common->b_tiles.size(), cudaMemcpyHostToDevice),
               "copy C5 matrices");
    cuda_check(cudaMemcpy(d_weights.pointer, common->weights.data(),
                          common->weights.size() * sizeof(std::uint64_t),
                          cudaMemcpyHostToDevice),
               "copy C5 weights");
    cuda_check(cudaMemcpy(d_moduli.pointer, common->moduli.data(),
                          common->moduli.size() * sizeof(std::uint16_t),
                          cudaMemcpyHostToDevice),
               "copy C5 moduli");
    cuda_check(cudaMemcpy(d_products.pointer, common->products.data(),
                          common->products.size() * sizeof(std::uint16_t),
                          cudaMemcpyHostToDevice),
               "copy C5 products");
    cuda_check(cudaMemcpy(d_reciprocals.pointer, common->reciprocals.data(),
                          common->reciprocals.size() * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice),
               "copy C5 reciprocals");
    cuda_check(cudaMemcpy(d_groups.pointer, host_groups.data(),
                          host_groups.size() * sizeof(DeviceGroup),
                          cudaMemcpyHostToDevice),
               "copy C5 groups");

    Event start;
    Event stop;
    launch_grid(group_count, d_b.pointer, d_weights.pointer,
                d_moduli.pointer, d_products.pointer, d_reciprocals.pointer,
                common->redundant_modulus, d_groups.pointer,
                d_outputs.pointer, operation_limit);
    cuda_check(cudaDeviceSynchronize(), "C5 warm synchronize");
    cuda_check(cudaMemcpy(host_outputs.data(), d_outputs.pointer,
                          host_outputs.size() * sizeof(DeviceOutput),
                          cudaMemcpyDeviceToHost),
               "copy C5 warm outputs");
    validate_outputs(host_outputs, *common, expected, expected_corrections,
                     operation_limit);

    cuda_check(cudaEventRecord(start.value), "record C5 calibration start");
    launch_grid(group_count, d_b.pointer, d_weights.pointer,
                d_moduli.pointer, d_products.pointer, d_reciprocals.pointer,
                common->redundant_modulus, d_groups.pointer,
                d_outputs.pointer, operation_limit);
    cuda_check(cudaEventRecord(stop.value), "record C5 calibration stop");
    cuda_check(cudaEventSynchronize(stop.value),
               "synchronize C5 calibration");
    float calibration_ms = 0.0f;
    cuda_check(cudaEventElapsedTime(&calibration_ms, start.value, stop.value),
               "elapsed C5 calibration");
    require(calibration_ms > 0.0f, "C5 zero calibration time");
    std::uint64_t repeats = static_cast<std::uint64_t>(
        std::floor(static_cast<double>(target_ms) / calibration_ms));
    repeats = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(128u, repeats));

    cuda_check(cudaEventRecord(start.value), "record C5 measured start");
    for (std::uint64_t repeat = 0u; repeat < repeats; ++repeat) {
      launch_grid(group_count, d_b.pointer, d_weights.pointer,
                  d_moduli.pointer, d_products.pointer,
                  d_reciprocals.pointer, common->redundant_modulus,
                  d_groups.pointer, d_outputs.pointer, operation_limit);
    }
    cuda_check(cudaEventRecord(stop.value), "record C5 measured stop");
    cuda_check(cudaEventSynchronize(stop.value),
               "synchronize C5 measured");
    float measured_ms = 0.0f;
    cuda_check(cudaEventElapsedTime(&measured_ms, start.value, stop.value),
               "elapsed C5 measured");
    cuda_check(cudaMemcpy(host_outputs.data(), d_outputs.pointer,
                          host_outputs.size() * sizeof(DeviceOutput),
                          cudaMemcpyDeviceToHost),
               "copy C5 measured outputs");
    validate_outputs(host_outputs, *common, expected, expected_corrections,
                     operation_limit);

    cudaFuncAttributes attributes{};
    cuda_check(cudaFuncGetAttributes(
                   &attributes, rns_c5_recip_window16_stream_kernel),
               "attributes C5 kernel");
    const double seconds = measured_ms / 1000.0;
    const double fermat_per_second =
        static_cast<double>(group_count * kTargets * repeats) / seconds;
    const double montgomery_per_second =
        fermat_per_second * static_cast<double>(kWindowOperations);
    std::cout << std::fixed << std::setprecision(6)
              << "E03D_RNS_C5_CUDA status=EXACT_PASS"
              << " device=" << properties.name
              << " uuid=" << uuid_string(properties.uuid)
              << " groups=" << group_count
              << " targets_per_group=" << kTargets
              << " operations_per_target=" << kWindowOperations
              << " calibration_gpu_ms=" << calibration_ms
              << " repeats=" << repeats
              << " measured_gpu_ms=" << measured_ms
              << " full_fermat_per_second=" << fermat_per_second
              << " microseconds_per_full_fermat="
              << (1.0e6 / fermat_per_second)
              << " target_mont_per_second=" << montgomery_per_second
              << " corrections_per_group=" << expected_corrections
              << " generated="
              << group_count * kTargets * kWindowOperations * repeats
              << " terminal="
              << group_count * kTargets * kWindowOperations * repeats
              << " registers=" << attributes.numRegs
              << " shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes=" << attributes.localSizeBytes
              << " exact_claim=1 cuda_execution_claim=1"
              << " cgbn_comparison_claim=0 miner_e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_C5_CUDA FAIL " << error.what() << '\n';
    return 1;
  }
}
