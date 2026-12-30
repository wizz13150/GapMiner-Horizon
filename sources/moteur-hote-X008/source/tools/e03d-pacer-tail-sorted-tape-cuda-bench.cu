// SPDX-License-Identifier: GPL-3.0-or-later
// Closed CUDA gate for the exact 8192-row PACER sorted tail-word tape.

#define E03D_PACER_TAIL_SORTED_TAPE_NO_MAIN 1
#include "e03d-pacer-tail-sorted-tape.cu"
#undef E03D_PACER_TAIL_SORTED_TAPE_NO_MAIN

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <cstring>
#include <fstream>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace cuda_tape_gate {

struct BitwiseOr {
  __host__ __device__ std::uint32_t operator()(
      std::uint32_t left, std::uint32_t right) const {
    return left | right;
  }
};

__global__ void build_tail_slice_offsets(
    const std::uint32_t* keys,
    const std::uint32_t* bits,
    const std::uint32_t* unique_count,
    std::uint32_t maximum_items,
    std::uint32_t slice_words,
    std::uint32_t* slice_offsets,
    std::uint32_t* integrity_errors) {
  const std::uint32_t lane = threadIdx.x;
  const bool boundary_lane = lane <= sorted_tape::kTargetConsumers;
  const std::uint32_t count = *unique_count;
  if (count > maximum_items) {
    if (boundary_lane)
      slice_offsets[lane] = 0u;
    __syncthreads();
    if (lane == 0u)
      atomicAdd(integrity_errors, 1u);
    return;
  }
  if (boundary_lane) {
    const std::uint32_t threshold = lane * slice_words;
    std::uint32_t low = 0u;
    std::uint32_t high = count;
    while (low < high) {
      const std::uint32_t middle = low + (high - low) / 2u;
      if (keys[middle] < threshold)
        low = middle + 1u;
      else
        high = middle;
    }
    slice_offsets[lane] = low;
  }
  __syncthreads();
  if (lane != 0u)
    return;
  bool valid = slice_offsets[0] == 0u;
  for (std::uint32_t boundary = 0u;
       boundary <= sorted_tape::kTargetConsumers; ++boundary) {
    const std::uint32_t offset = slice_offsets[boundary];
    const std::uint32_t threshold = boundary * slice_words;
    valid = valid && offset <= count;
    if (boundary != 0u)
      valid = valid && slice_offsets[boundary - 1u] <= offset;
    if (offset != 0u)
      valid = valid && keys[offset - 1u] < threshold;
    if (offset < count)
      valid = valid && keys[offset] >= threshold;
  }
  const std::uint32_t valid_end =
      slice_offsets[sorted_tape::kTargetConsumers];
  valid = valid && valid_end <= count && count - valid_end <= 1u;
  if (valid_end < count) {
    valid = valid && keys[valid_end] == sorted_tape::kInvalidKey &&
            bits[valid_end] == 0u;
  }
  if (!valid)
    atomicAdd(integrity_errors, 1u);
}

__global__ void serve_reduced_tail_slice(
    const std::uint32_t* keys,
    const std::uint32_t* bits,
    const std::uint32_t* unique_count,
    const std::uint32_t* slice_offsets,
    std::uint32_t maximum_items,
    std::uint32_t slice,
    std::uint32_t slice_words,
    std::uint32_t* bitmap,
    std::uint32_t* integrity_errors) {
  const std::uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t count = *unique_count;
  if (count > maximum_items || slice >= sorted_tape::kTargetConsumers) {
    if (thread == 0u)
      atomicAdd(integrity_errors, 1u);
    return;
  }
  const std::uint32_t begin = slice_offsets[slice];
  const std::uint32_t end = slice_offsets[slice + 1u];
  if (begin > end || end > count) {
    if (thread == 0u)
      atomicAdd(integrity_errors, 1u);
    return;
  }
  const std::uint32_t slice_begin = slice * slice_words;
  const std::uint32_t stride = blockDim.x * gridDim.x;
  for (std::uint32_t index = begin + thread; index < end; index += stride) {
    const std::uint32_t key = keys[index];
    const std::uint32_t value = bits[index];
    if (key < slice_begin || key - slice_begin >= slice_words ||
        value == 0u) {
      atomicAdd(integrity_errors, 1u);
      continue;
    }
    /* ReduceByKey guarantees a unique owner for every destination word. */
    bitmap[key - slice_begin] |= value;
  }
}

/*
 * Changed-axis control: materialize the complete 8192-row negative bitmap in
 * one pass.  The output is persistent and consumed in 512-row slices, so the
 * producer pays each Euler classification once without a key stream or sort.
 */
__global__ void build_direct_atomic_macro_bitmap(
    const sparse_calendar::CalendarPrime* records,
    std::uint32_t record_count,
    const std::uint32_t* rank_by_relative_offset,
    std::uint32_t base_mod8,
    std::uint32_t step_mod8,
    std::uint32_t row_count,
    std::uint32_t bitmap_words,
    std::uint32_t* negative_bitmap,
    std::uint32_t* integrity_errors) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  const sparse_calendar::CalendarPrime record = records[index];
  std::uint64_t iterations = 0u;
  std::uint32_t maximum_depth = 0u;
  std::uint32_t row = 0u;
  std::uint32_t modulo = record.initial_modulo;
  while (row < row_count) {
    if (modulo <= sparse_calendar::kLimit) {
      const std::uint32_t offset = sparse_calendar::kLimit - modulo;
      if (offset >= kScanBegin) {
        const std::uint32_t rank =
            rank_by_relative_offset[offset - kScanBegin];
        if (rank != UINT32_MAX &&
            !sparse_calendar::event_compatible(
                record, row, offset, base_mod8, step_mod8,
                integrity_errors)) {
          atomicOr(negative_bitmap +
                       static_cast<std::size_t>(row) * bitmap_words +
                       rank / 32u,
                   1u << (rank & 31u));
        }
      }
      ++row;
      if (row >= row_count)
        break;
      modulo += record.step;
      if (modulo >= record.prime)
        modulo -= record.prime;
      continue;
    }
    const std::uint32_t jump = sparse_calendar::euclid_calendar_jump(
        record.prime, record.step, record.prime - modulo,
        record.prime - modulo + sparse_calendar::kLimit,
        &iterations, &maximum_depth);
    if (jump == 0u) {
      atomicOr(integrity_errors, 2u);
      return;
    }
    if (jump >= row_count - row)
      break;
    row += jump;
    modulo = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(record.step) * row +
         record.initial_modulo) % record.prime);
  }
}

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

struct DeviceAllocation {
  void* pointer = nullptr;
  ~DeviceAllocation() { cudaFree(pointer); }
};

struct EventHandle {
  cudaEvent_t value = nullptr;
  EventHandle() { check(cudaEventCreate(&value), "cudaEventCreate"); }
  ~EventHandle() {
    if (value != nullptr)
      cudaEventDestroy(value);
  }
};

float elapsed(cudaEvent_t begin, cudaEvent_t end) {
  float milliseconds = 0.0f;
  check(cudaEventElapsedTime(&milliseconds, begin, end),
        "cudaEventElapsedTime");
  return milliseconds;
}

bool driver_library_available() {
#if defined(_WIN32)
  HMODULE driver = LoadLibraryW(L"nvcuda.dll");
  if (driver == nullptr)
    return false;
  FreeLibrary(driver);
#endif
  return true;
}

template <typename T>
T* allocate(DeviceAllocation* allocation, std::size_t count,
            std::uint64_t* bytes) {
  const std::size_t allocation_bytes = count * sizeof(T);
  check(cudaMalloc(&allocation->pointer, allocation_bytes), "cudaMalloc");
  *bytes += allocation_bytes;
  return static_cast<T*>(allocation->pointer);
}

struct PrimeCacheLoad {
  std::vector<std::uint32_t> primes;
  std::uint32_t stored_count = 0u;
  std::uint64_t stored_checksum = 0u;
};

std::uint64_t checksum_primes(
    const std::vector<std::uint32_t>& primes) {
  std::uint64_t checksum = UINT64_C(1469598103934665603);
  for (const std::uint32_t prime : primes) {
    for (std::uint32_t byte = 0u; byte < 4u; ++byte) {
      checksum ^= static_cast<std::uint8_t>(prime >> (byte * 8u));
      checksum *= UINT64_C(1099511628211);
    }
  }
  return checksum;
}

PrimeCacheLoad load_prime_cache(
    const std::string& path, std::uint32_t required_count) {
  constexpr char magic[8] = {'G', 'A', 'P', 'P', 'R', 'M', '1', '\0'};
  constexpr std::uint32_t version = 1u;
  std::ifstream input(path, std::ios::in | std::ios::binary | std::ios::ate);
  if (!input)
    throw std::runtime_error("cannot open --prime-cache");
  const std::streamoff file_bytes = input.tellg();
  input.seekg(0, std::ios::beg);
  char stored_magic[8]{};
  std::uint32_t stored_version = 0u;
  PrimeCacheLoad loaded;
  input.read(stored_magic, sizeof(stored_magic));
  input.read(reinterpret_cast<char*>(&stored_version), sizeof(stored_version));
  input.read(reinterpret_cast<char*>(&loaded.stored_count),
             sizeof(loaded.stored_count));
  input.read(reinterpret_cast<char*>(&loaded.stored_checksum),
             sizeof(loaded.stored_checksum));
  if (!input || std::memcmp(stored_magic, magic, sizeof(magic)) != 0 ||
      stored_version != version || loaded.stored_count < required_count ||
      loaded.stored_count > 100000000u) {
    throw std::runtime_error("invalid prime-cache header or insufficient count");
  }
  const std::uint64_t expected_bytes = 24u +
      static_cast<std::uint64_t>(loaded.stored_count) * sizeof(std::uint32_t);
  if (file_bytes < 0 || static_cast<std::uint64_t>(file_bytes) != expected_bytes)
    throw std::runtime_error("prime-cache length mismatch");
  std::vector<std::uint32_t> stored(loaded.stored_count);
  input.read(reinterpret_cast<char*>(stored.data()),
             static_cast<std::streamsize>(stored.size() * sizeof(stored.front())));
  if (!input || stored.size() < 2u || stored[0] != 2u || stored[1] != 3u ||
      !std::is_sorted(stored.begin(), stored.end()) ||
      checksum_primes(stored) != loaded.stored_checksum) {
    throw std::runtime_error("prime-cache content/checksum mismatch");
  }
  stored.resize(required_count);
  loaded.primes = std::move(stored);
  return loaded;
}

}  // namespace cuda_tape_gate

int main(int argc, char** argv) {
  try {
    constexpr std::uint32_t rows = sorted_tape::kTargetRows;
    std::string prime_cache_path;
    bool run_full_gmp = true;
    for (int argument = 1; argument < argc; ++argument) {
      const std::string option = argv[argument];
      if (option == "--defer-gmp") {
        run_full_gmp = false;
      } else if (option == "--prime-cache" && argument + 1 < argc) {
        prime_cache_path = argv[++argument];
      } else {
        throw std::runtime_error(
            "usage: e03d-pacer-tail-sorted-tape-cuda-bench-csr-v1 "
            "[--prime-cache FILE] [--defer-gmp]");
      }
    }
    std::cerr << "CUDA_GATE_PHASE setup" << std::endl;
    const auto setup_started = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> primes;
    std::uint32_t cache_stored_count = 0u;
    std::uint64_t cache_checksum = 0u;
    if (prime_cache_path.empty()) {
      primes = first_primes(kPrimeCount);
    } else {
      cuda_tape_gate::PrimeCacheLoad loaded =
          cuda_tape_gate::load_prime_cache(prime_cache_path, kPrimeCount);
      primes = std::move(loaded.primes);
      cache_stored_count = loaded.stored_count;
      cache_checksum = loaded.stored_checksum;
    }
    const auto prime_loaded = std::chrono::steady_clock::now();
    std::cerr << "CUDA_GATE_PHASE primes_pass requested=" << primes.size()
              << " cache_stored=" << cache_stored_count
              << " cache_checksum=" << cache_checksum
              << " ms=" << std::chrono::duration<double, std::milli>(
                     prime_loaded - setup_started).count()
              << std::endl;
    std::vector<std::uint32_t> offsets;
    const std::vector<std::uint32_t> rank_map =
        sparse_calendar::make_rank_map(primes, &offsets);
    const auto rank_map_ready = std::chrono::steady_clock::now();
    std::cerr << "CUDA_GATE_PHASE rank_map_pass ms="
              << std::chrono::duration<double, std::milli>(
                     rank_map_ready - prime_loaded).count()
              << std::endl;
    mpz_t primorial;
    mpz_t row0;
    mpz_inits(primorial, row0, NULL);
    set10(primorial, kPrimorial);
    set10(row0, kCanonicalRow);
    mpz_submul_ui(row0, primorial, kCanonicalHazard);
    const std::uint32_t base_mod8 = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, 8u));
    const std::uint32_t step_mod8 = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial, 8u));
    const auto records = sparse_calendar::make_calendar(
        primes, row0, primorial,
        primes[sorted_tape::kProductionPrefixEnd]);
    const auto calendar_ready = std::chrono::steady_clock::now();
    std::cerr << "CUDA_GATE_PHASE calendar_pass records=" << records.size()
              << " ms=" << std::chrono::duration<double, std::milli>(
                     calendar_ready - rank_map_ready).count()
              << std::endl;

    std::cerr << "CUDA_GATE_PHASE sorted_host_begin records="
              << records.size() << " rows=" << rows << std::endl;
    const auto sorted_host_started = std::chrono::steady_clock::now();
    const sorted_tape::TapeProjection oracle =
        sorted_tape::project_sorted_tape(
            records, rank_map, base_mod8, step_mod8, rows);
    std::cerr << "CUDA_GATE_PHASE sorted_host_pass events="
              << oracle.factor_events << " ms="
              << std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - sorted_host_started).count()
              << std::endl;
    const auto dense_host_started = std::chrono::steady_clock::now();
    const sorted_tape::TapeProjection dense =
        sorted_tape::project_dense_control(
            records, rank_map, base_mod8, step_mod8, rows);
    std::cerr << "CUDA_GATE_PHASE dense_host_pass events="
              << dense.factor_events << " ms="
              << std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - dense_host_started).count()
              << std::endl;
    if (oracle.bitmap != dense.bitmap ||
        oracle.calendar_hits != dense.calendar_hits ||
        oracle.factor_events != dense.factor_events ||
        oracle.compatible_events != dense.compatible_events ||
        oracle.negative_events != dense.negative_events) {
      throw std::runtime_error("8192-row host dense oracle mismatch");
    }
    constexpr std::uint32_t host_slice_words =
        sorted_tape::kConsumerRows * sparse_calendar::kBitmapWords;
    std::array<std::uint32_t, sorted_tape::kTargetConsumers + 1u>
        host_slice_offsets{};
    for (std::uint32_t boundary = 0u;
         boundary <= sorted_tape::kTargetConsumers; ++boundary) {
      const std::uint32_t threshold = boundary * host_slice_words;
      host_slice_offsets[boundary] = static_cast<std::uint32_t>(
          std::lower_bound(
              oracle.reduced_events.begin(), oracle.reduced_events.end(),
              threshold,
              [](const sorted_tape::WordEvent& event,
                 std::uint32_t key) { return event.key < key; }) -
          oracle.reduced_events.begin());
    }
    std::vector<std::uint32_t> host_csr_bitmap(
        static_cast<std::size_t>(rows) * sparse_calendar::kBitmapWords, 0u);
    for (std::uint32_t slice = 0u;
         slice < sorted_tape::kTargetConsumers; ++slice) {
      const std::uint32_t begin = host_slice_offsets[slice];
      const std::uint32_t end = host_slice_offsets[slice + 1u];
      if (begin > end || end > oracle.reduced_events.size())
        throw std::runtime_error("host CSR boundary invariant failed");
      for (std::uint32_t index = begin; index < end; ++index) {
        const sorted_tape::WordEvent event = oracle.reduced_events[index];
        const std::uint32_t slice_begin = slice * host_slice_words;
        if (event.key < slice_begin ||
            event.key - slice_begin >= host_slice_words ||
            event.bits == 0u) {
          throw std::runtime_error("host CSR service invariant failed");
        }
        host_csr_bitmap[event.key] |= event.bits;
      }
    }
    if (host_slice_offsets.back() != oracle.reduced_events.size() ||
        host_csr_bitmap != oracle.bitmap) {
      throw std::runtime_error("host CSR bit-for-bit oracle mismatch");
    }
    std::cerr << "CUDA_GATE_PHASE csr_host_pass slices="
              << sorted_tape::kTargetConsumers << " offsets_bytes="
              << sizeof(host_slice_offsets) << " reduced_words="
              << oracle.reduced_events.size() << std::endl;
    sparse_calendar::GmpGate gmp;
    if (run_full_gmp) {
      for (std::uint32_t consumer = 0u;
           consumer < sorted_tape::kTargetConsumers; ++consumer) {
        const std::size_t bitmap_begin =
            static_cast<std::size_t>(consumer) * sparse_calendar::kRows *
            sparse_calendar::kBitmapWords;
        const std::size_t bitmap_end = bitmap_begin +
            static_cast<std::size_t>(sparse_calendar::kRows) *
                sparse_calendar::kBitmapWords;
        const std::size_t witness_begin =
            static_cast<std::size_t>(consumer) * sparse_calendar::kRows *
            kRanks;
        const std::size_t witness_end = witness_begin +
            static_cast<std::size_t>(sparse_calendar::kRows) * kRanks;
        sparse_calendar::HostProjection consumer_projection;
        consumer_projection.bitmap.assign(
            oracle.bitmap.begin() + bitmap_begin,
            oracle.bitmap.begin() + bitmap_end);
        consumer_projection.witness.assign(
            oracle.witness_all_rows.begin() + witness_begin,
            oracle.witness_all_rows.begin() + witness_end);
        mpz_t consumer_row0;
        mpz_init_set(consumer_row0, row0);
        mpz_addmul_ui(
            consumer_row0, primorial,
            static_cast<unsigned long>(consumer) * sparse_calendar::kRows);
        const sparse_calendar::GmpGate consumer_gmp =
            sparse_calendar::verify_gmp(
                consumer_projection, offsets, consumer_row0, primorial,
                primes[sorted_tape::kProductionPrefixEnd]);
        mpz_clear(consumer_row0);
        gmp.checked_negative_cells += consumer_gmp.checked_negative_cells;
        gmp.invalid_witnesses += consumer_gmp.invalid_witnesses;
        gmp.false_negatives += consumer_gmp.false_negatives;
        gmp.seconds += consumer_gmp.seconds;
      }
      std::cerr << "CUDA_GATE_PHASE gmp_all_8192_pass checked="
                << gmp.checked_negative_cells << " false_negatives="
                << gmp.false_negatives << " invalid_witnesses="
                << gmp.invalid_witnesses << std::endl;
    } else {
      std::cerr << "CUDA_GATE_PHASE gmp_all_8192_deferred" << std::endl;
    }
    mpz_clears(row0, primorial, NULL);
    if (run_full_gmp &&
        (gmp.false_negatives != 0u || gmp.invalid_witnesses != 0u))
      throw std::runtime_error("8192-row tape GMP gate failed");

    const std::uint32_t record_count =
        static_cast<std::uint32_t>(records.size());
    const std::uint32_t event_count =
        static_cast<std::uint32_t>(oracle.factor_events);
    const std::uint32_t word_count =
        rows * sparse_calendar::kBitmapWords;
    const std::uint64_t declared_persistent_bytes =
        static_cast<std::uint64_t>(records.size()) * sizeof(records.front()) +
        static_cast<std::uint64_t>(rank_map.size()) * sizeof(rank_map.front()) +
        2u * (static_cast<std::uint64_t>(record_count) + 1u) *
            sizeof(std::uint32_t) +
        6u * static_cast<std::uint64_t>(event_count) *
            sizeof(std::uint32_t) +
        static_cast<std::uint64_t>(word_count) * sizeof(std::uint32_t) +
        (static_cast<std::uint64_t>(sorted_tape::kTargetConsumers) + 3u) *
            sizeof(std::uint32_t);

    int device_count = 0;
    if (!cuda_tape_gate::driver_library_available()) {
      std::cout
          << "E03D_PACER_SORTED_TAPE_CUDA status=CUDA_DRIVER_UNAVAILABLE"
          << " device_count=0 host_exact=PASS rows=" << rows
          << " factor_events=" << oracle.factor_events
          << " compatible_events=" << oracle.compatible_events
          << " negative_events=" << oracle.negative_events
          << " reduced_words=" << oracle.reduced_events.size()
          << " false_negatives=" << gmp.false_negatives
          << " invalid_witnesses=" << gmp.invalid_witnesses
          << " persistent_bytes=" << declared_persistent_bytes
          << " temp_bytes=UNMEASURED peak_bytes_at_least="
          << declared_persistent_bytes
          << " gate_ms=UNMEASURED gate_pass=UNMEASURED"
          << " miner_e2e_claim=0\n";
      return 3;
    }
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
      std::cout
          << "E03D_PACER_SORTED_TAPE_CUDA status=CUDA_DEVICE_UNAVAILABLE"
          << " cuda_status=" << static_cast<int>(device_status)
          << " cuda_error=\"" << cudaGetErrorString(device_status) << "\""
          << " device_count=" << device_count
          << " host_exact=PASS rows=" << rows
          << " factor_events=" << oracle.factor_events
          << " compatible_events=" << oracle.compatible_events
          << " negative_events=" << oracle.negative_events
          << " reduced_words=" << oracle.reduced_events.size()
          << " false_negatives=" << gmp.false_negatives
          << " invalid_witnesses=" << gmp.invalid_witnesses
          << " gate_ms=UNMEASURED gate_pass=UNMEASURED"
          << " miner_e2e_claim=0\n";
      return 3;
    }
    cuda_tape_gate::check(cudaSetDevice(0), "cudaSetDevice");

    std::uint64_t persistent_bytes = 0u;
    cuda_tape_gate::DeviceAllocation records_allocation;
    cuda_tape_gate::DeviceAllocation rank_allocation;
    cuda_tape_gate::DeviceAllocation counts_allocation;
    cuda_tape_gate::DeviceAllocation offsets_allocation;
    cuda_tape_gate::DeviceAllocation keys_in_allocation;
    cuda_tape_gate::DeviceAllocation keys_out_allocation;
    cuda_tape_gate::DeviceAllocation bits_in_allocation;
    cuda_tape_gate::DeviceAllocation bits_out_allocation;
    cuda_tape_gate::DeviceAllocation unique_keys_allocation;
    cuda_tape_gate::DeviceAllocation unique_bits_allocation;
    cuda_tape_gate::DeviceAllocation unique_count_allocation;
    cuda_tape_gate::DeviceAllocation slice_offsets_allocation;
    cuda_tape_gate::DeviceAllocation bitmap_allocation;
    cuda_tape_gate::DeviceAllocation error_allocation;
    auto* device_records = cuda_tape_gate::allocate<
        sparse_calendar::CalendarPrime>(
            &records_allocation, records.size(), &persistent_bytes);
    auto* device_rank_map = cuda_tape_gate::allocate<std::uint32_t>(
        &rank_allocation, rank_map.size(), &persistent_bytes);
    auto* device_counts = cuda_tape_gate::allocate<std::uint32_t>(
        &counts_allocation, static_cast<std::size_t>(record_count) + 1u,
        &persistent_bytes);
    auto* device_offsets = cuda_tape_gate::allocate<std::uint32_t>(
        &offsets_allocation, static_cast<std::size_t>(record_count) + 1u,
        &persistent_bytes);
    auto* keys_in = cuda_tape_gate::allocate<std::uint32_t>(
        &keys_in_allocation, event_count, &persistent_bytes);
    auto* keys_out = cuda_tape_gate::allocate<std::uint32_t>(
        &keys_out_allocation, event_count, &persistent_bytes);
    auto* bits_in = cuda_tape_gate::allocate<std::uint32_t>(
        &bits_in_allocation, event_count, &persistent_bytes);
    auto* bits_out = cuda_tape_gate::allocate<std::uint32_t>(
        &bits_out_allocation, event_count, &persistent_bytes);
    auto* unique_keys = cuda_tape_gate::allocate<std::uint32_t>(
        &unique_keys_allocation, event_count, &persistent_bytes);
    auto* unique_bits = cuda_tape_gate::allocate<std::uint32_t>(
        &unique_bits_allocation, event_count, &persistent_bytes);
    auto* unique_count = cuda_tape_gate::allocate<std::uint32_t>(
        &unique_count_allocation, 1u, &persistent_bytes);
    auto* slice_offsets = cuda_tape_gate::allocate<std::uint32_t>(
        &slice_offsets_allocation,
        static_cast<std::size_t>(sorted_tape::kTargetConsumers) + 1u,
        &persistent_bytes);
    auto* device_bitmap = cuda_tape_gate::allocate<std::uint32_t>(
        &bitmap_allocation, word_count, &persistent_bytes);
    auto* integrity_errors = cuda_tape_gate::allocate<std::uint32_t>(
        &error_allocation, 1u, &persistent_bytes);
    cuda_tape_gate::check(cudaMemcpy(
        device_records, records.data(),
        records.size() * sizeof(records.front()), cudaMemcpyHostToDevice),
        "copy records");
    cuda_tape_gate::check(cudaMemcpy(
        device_rank_map, rank_map.data(),
        rank_map.size() * sizeof(rank_map.front()), cudaMemcpyHostToDevice),
        "copy rank map");

    std::size_t scan_temp_bytes = 0u;
    std::size_t sort_temp_bytes = 0u;
    std::size_t reduce_temp_bytes = 0u;
    cuda_tape_gate::check(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_temp_bytes, device_counts, device_offsets,
        static_cast<std::size_t>(record_count) + 1u), "scan query");
    cuda_tape_gate::check(cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes, keys_in, keys_out, bits_in, bits_out,
        event_count), "sort query");
    cuda_tape_gate::check(cub::DeviceReduce::ReduceByKey(
        nullptr, reduce_temp_bytes, keys_out, unique_keys, bits_out,
        unique_bits, unique_count, cuda_tape_gate::BitwiseOr{},
        event_count), "reduce query");
    const std::size_t temp_bytes = std::max(
        scan_temp_bytes, std::max(sort_temp_bytes, reduce_temp_bytes));
    cuda_tape_gate::DeviceAllocation temp_allocation;
    std::uint64_t temp_accounting = 0u;
    auto* temporary = cuda_tape_gate::allocate<std::uint8_t>(
        &temp_allocation, temp_bytes, &temp_accounting);

    cuda_tape_gate::EventHandle start;
    cuda_tape_gate::EventHandle after_count;
    cuda_tape_gate::EventHandle after_scan;
    cuda_tape_gate::EventHandle after_emit;
    cuda_tape_gate::EventHandle after_sort;
    cuda_tape_gate::EventHandle after_reduce;
    cuda_tape_gate::EventHandle after_index;
    cuda_tape_gate::EventHandle after_service;
    cuda_tape_gate::check(cudaMemset(
        device_counts, 0,
        (static_cast<std::size_t>(record_count) + 1u) *
            sizeof(std::uint32_t)), "clear counts");
    cuda_tape_gate::check(cudaMemset(
        integrity_errors, 0, sizeof(std::uint32_t)), "clear errors");
    cuda_tape_gate::check(cudaMemset(
        device_bitmap, 0,
        static_cast<std::size_t>(word_count) * sizeof(std::uint32_t)),
        "clear bitmap");
    cuda_tape_gate::check(cudaEventRecord(start.value), "record start");
    sorted_tape::count_tail_tape_rank_events<<<
        (record_count + 127u) / 128u, 128u>>>(
            device_records, record_count, device_rank_map, rows,
            device_counts, integrity_errors);
    cuda_tape_gate::check(cudaGetLastError(), "count launch");
    cuda_tape_gate::check(cudaEventRecord(after_count.value),
                          "record count");
    cuda_tape_gate::check(cub::DeviceScan::ExclusiveSum(
        temporary, scan_temp_bytes, device_counts, device_offsets,
        static_cast<std::size_t>(record_count) + 1u), "scan execute");
    cuda_tape_gate::check(cudaEventRecord(after_scan.value), "record scan");
    sorted_tape::emit_tail_tape_word_events<<<
        (record_count + 127u) / 128u, 128u>>>(
            device_records, record_count, device_rank_map, rows,
            base_mod8, step_mod8, device_offsets, keys_in, bits_in,
            integrity_errors);
    cuda_tape_gate::check(cudaGetLastError(), "emit launch");
    cuda_tape_gate::check(cudaEventRecord(after_emit.value), "record emit");
    cuda_tape_gate::check(cub::DeviceRadixSort::SortPairs(
        temporary, sort_temp_bytes, keys_in, keys_out, bits_in, bits_out,
        event_count), "sort execute");
    cuda_tape_gate::check(cudaEventRecord(after_sort.value), "record sort");
    cuda_tape_gate::check(cub::DeviceReduce::ReduceByKey(
        temporary, reduce_temp_bytes, keys_out, unique_keys, bits_out,
        unique_bits, unique_count, cuda_tape_gate::BitwiseOr{},
        event_count), "reduce execute");
    cuda_tape_gate::check(cudaEventRecord(after_reduce.value),
                          "record reduce");
    constexpr std::uint32_t slice_words =
        sorted_tape::kConsumerRows * sparse_calendar::kBitmapWords;
    cuda_tape_gate::build_tail_slice_offsets<<<1u, 32u>>>(
        unique_keys, unique_bits, unique_count, event_count, slice_words,
        slice_offsets, integrity_errors);
    cuda_tape_gate::check(cudaGetLastError(), "CSR index launch");
    cuda_tape_gate::check(cudaEventRecord(after_index.value),
                          "record CSR index");
    for (std::uint32_t slice = 0u;
         slice < sorted_tape::kTargetConsumers; ++slice) {
      cuda_tape_gate::serve_reduced_tail_slice<<<
          (slice_words + 255u) / 256u, 256u>>>(
              unique_keys, unique_bits, unique_count, slice_offsets,
              event_count, slice, slice_words,
              device_bitmap + static_cast<std::size_t>(slice) * slice_words,
              integrity_errors);
      cuda_tape_gate::check(cudaGetLastError(), "CSR service launch");
    }
    cuda_tape_gate::check(cudaEventRecord(after_service.value),
                          "record service");
    cuda_tape_gate::check(cudaEventSynchronize(after_service.value),
                          "pipeline synchronize");

    std::uint32_t scanned_event_count = 0u;
    std::uint32_t reduced_count = 0u;
    std::uint32_t errors = 0u;
    std::vector<std::uint32_t> gpu_bitmap(word_count, 0u);
    cuda_tape_gate::check(cudaMemcpy(
        &scanned_event_count, device_offsets + record_count,
        sizeof(scanned_event_count), cudaMemcpyDeviceToHost),
        "copy scanned count");
    cuda_tape_gate::check(cudaMemcpy(
        &reduced_count, unique_count, sizeof(reduced_count),
        cudaMemcpyDeviceToHost), "copy reduced count");
    cuda_tape_gate::check(cudaMemcpy(
        &errors, integrity_errors, sizeof(errors), cudaMemcpyDeviceToHost),
        "copy errors");
    cuda_tape_gate::check(cudaMemcpy(
        gpu_bitmap.data(), device_bitmap,
        gpu_bitmap.size() * sizeof(gpu_bitmap.front()),
        cudaMemcpyDeviceToHost), "copy bitmap");
    if (errors != 0u || scanned_event_count != event_count ||
        gpu_bitmap != oracle.bitmap) {
      throw std::runtime_error("CUDA sorted tape exact gate failed");
    }
    const std::uint32_t expected_reduced_count =
        static_cast<std::uint32_t>(oracle.reduced_events.size()) +
        (oracle.compatible_events != 0u ? 1u : 0u);
    if (reduced_count != expected_reduced_count)
      throw std::runtime_error("CUDA reduced count mismatch");

    cuda_tape_gate::check(cudaMemset(
        device_bitmap, 0,
        static_cast<std::size_t>(word_count) * sizeof(std::uint32_t)),
        "clear direct macro bitmap");
    cuda_tape_gate::check(cudaMemset(
        integrity_errors, 0, sizeof(std::uint32_t)),
        "clear direct macro errors");
    cuda_tape_gate::EventHandle direct_start;
    cuda_tape_gate::EventHandle direct_end;
    cuda_tape_gate::check(cudaEventRecord(direct_start.value),
                          "record direct macro start");
    cuda_tape_gate::build_direct_atomic_macro_bitmap<<<
        (record_count + 127u) / 128u, 128u>>>(
            device_records, record_count, device_rank_map, base_mod8,
            step_mod8, rows, sparse_calendar::kBitmapWords,
            device_bitmap, integrity_errors);
    cuda_tape_gate::check(cudaGetLastError(), "direct macro launch");
    cuda_tape_gate::check(cudaEventRecord(direct_end.value),
                          "record direct macro end");
    cuda_tape_gate::check(cudaEventSynchronize(direct_end.value),
                          "direct macro synchronize");
    std::uint32_t direct_errors = 0u;
    std::vector<std::uint32_t> direct_bitmap(word_count, 0u);
    cuda_tape_gate::check(cudaMemcpy(
        &direct_errors, integrity_errors, sizeof(direct_errors),
        cudaMemcpyDeviceToHost), "copy direct macro errors");
    cuda_tape_gate::check(cudaMemcpy(
        direct_bitmap.data(), device_bitmap,
        direct_bitmap.size() * sizeof(direct_bitmap.front()),
        cudaMemcpyDeviceToHost), "copy direct macro bitmap");
    if (direct_errors != 0u || direct_bitmap != oracle.bitmap)
      throw std::runtime_error("CUDA direct macro exact gate failed");
    const float direct_atomic_ms =
        cuda_tape_gate::elapsed(direct_start.value, direct_end.value);

    const float count_ms =
        cuda_tape_gate::elapsed(start.value, after_count.value);
    const float scan_ms =
        cuda_tape_gate::elapsed(after_count.value, after_scan.value);
    const float emit_ms =
        cuda_tape_gate::elapsed(after_scan.value, after_emit.value);
    const float sort_ms =
        cuda_tape_gate::elapsed(after_emit.value, after_sort.value);
    const float reduce_ms =
        cuda_tape_gate::elapsed(after_sort.value, after_reduce.value);
    const float index_ms =
        cuda_tape_gate::elapsed(after_reduce.value, after_index.value);
    const float service_ms =
        cuda_tape_gate::elapsed(after_index.value, after_service.value);
    const float total_ms =
        cuda_tape_gate::elapsed(start.value, after_service.value);
    std::cout << std::fixed << std::setprecision(6)
              << "E03D_PACER_SORTED_TAPE_CUDA status="
              << (run_full_gmp ? "EXACT_PASS" :
                  "GPU_MATCH_HOST_GMP_DEFERRED")
              << " device=0 rows=" << rows
              << " event_count=" << event_count
              << " reduced_words=" << oracle.reduced_events.size()
              << " count_ms=" << count_ms
              << " scan_ms=" << scan_ms
              << " emit_ms=" << emit_ms
              << " sort_ms=" << sort_ms
              << " reduce_ms=" << reduce_ms
              << " csr_index_ms=" << index_ms
              << " service_ms=" << service_ms
              << " total_ms=" << total_ms
              << " direct_atomic_ms=" << direct_atomic_ms
              << " direct_faster=" << (direct_atomic_ms < total_ms ? 1 : 0)
              << " gate_ms=449.350000 gate_pass="
              << (total_ms < 449.35f ? 1 : 0)
              << " persistent_bytes=" << persistent_bytes
              << " temp_bytes=" << temp_bytes
              << " peak_bytes=" << persistent_bytes + temp_bytes
              << " scan_temp_bytes=" << scan_temp_bytes
              << " sort_temp_bytes=" << sort_temp_bytes
              << " reduce_temp_bytes=" << reduce_temp_bytes
              << " gmp_verified=" << (run_full_gmp ? 1 : 0);
    if (run_full_gmp) {
      std::cout << " false_negatives=" << gmp.false_negatives
                << " invalid_witnesses=" << gmp.invalid_witnesses;
    } else {
      std::cout << " false_negatives=UNMEASURED"
                << " invalid_witnesses=UNMEASURED";
    }
    std::cout
              << " miner_e2e_claim=0\n";
    return total_ms < 449.35f ? 0 : 4;
  } catch (const std::exception& error) {
    std::cerr << "E03D_PACER_SORTED_TAPE_CUDA FAIL "
              << error.what() << '\n';
    return 1;
  }
}
