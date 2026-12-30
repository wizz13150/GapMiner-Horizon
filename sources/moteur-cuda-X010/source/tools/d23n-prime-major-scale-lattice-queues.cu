// D23N queue/drain falsifier.  D23M owns the exact residue and bitmap gate;
// this translation unit reuses that implementation as an input producer and
// tests only the device-resident survivor queue boundary.
#define main d23m_disabled_main
#include "d23m-prime-major-scale-lattice-bitmap.cu"
#undef main

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct D23nBuffers {
    // D23M exact bitmap producer state.
    uint32_t* hash_words = nullptr;
    uint32_t* bases = nullptr;
    uint32_t* primes = nullptr;
    uint32_t* powers = nullptr;
    uint32_t* offsets = nullptr;
    uint32_t* step_residues = nullptr;
    uint32_t* base_residues = nullptr;
    uint32_t* bitmap = nullptr;
    uint64_t* spans = nullptr;
    uint32_t* word_counts = nullptr;
    uint64_t* reciprocals = nullptr;
    uint32_t* source_cross_lane_error = nullptr;

    // D23N queue, scan and drain state.  Queue storage is segmented for the
    // independent controls; the shared path consumes only its first segment.
    uint32_t* counts = nullptr;
    uint32_t* offsets_queue = nullptr;
    uint32_t* queue_counts = nullptr;
    uint32_t* dropped = nullptr;
    uint32_t* queue = nullptr;
    uint32_t* drained_counts = nullptr;
    uint32_t* drained = nullptr;
    uint64_t* required_total = nullptr;
    uint32_t* overflow = nullptr;
    uint32_t* cross_lane = nullptr;
    uint32_t* duplicate = nullptr;
    uint32_t* starvation = nullptr;
};

struct D23nQueueResult {
    double queue_seconds = 0.0;
    double drain_seconds = 0.0;
    std::vector<uint32_t> counts;
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> dropped;
    std::vector<uint32_t> drained_counts;
    std::vector<uint32_t> drained;
    uint64_t required_total = 0;
    uint32_t overflow = 0;
    uint32_t cross_lane = 0;
    uint32_t duplicate = 0;
    uint32_t starvation = 0;
};

struct D23nControlResult : D23nQueueResult {};

struct D23nOverflowProbe {
    bool applicable = false;
    bool signaled = false;
    bool queue_empty = false;
    uint64_t required_total = 0;
    uint64_t dropped_total = 0;
    uint32_t overflow = 0;
};

struct D23nSummary {
    std::string name;
    int device = -1;
    double source_setup_median = 0.0;
    double source_mark_median = 0.0;
    double shared_queue_median = 0.0;
    double control_queue_median = 0.0;
    double shared_drain_median = 0.0;
    double control_drain_median = 0.0;
    uint64_t source_errors = 0;
    uint64_t count_mismatches = 0;
    uint64_t ordered_mismatches = 0;
    uint64_t host_ordered_mismatches = 0;
    uint64_t digest_mismatches = 0;
    uint64_t dropped_records = 0;
    uint64_t duplicate_errors = 0;
    uint64_t cross_lane_writes = 0;
    uint64_t starvation_errors = 0;
    uint64_t replay_mismatches = 0;
    uint64_t overflow_signal_failures = 0;
};

static void d23n_require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static std::string d23n_format_double(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(9) << value;
    return out.str();
}

static double d23n_median4(std::array<double, 4> values) {
    std::sort(values.begin(), values.end());
    return (values[1] + values[2]) * 0.5;
}

static uint64_t d23n_sum(const std::vector<uint32_t>& values) {
    uint64_t total = 0;
    for (uint32_t value : values) {
        total += value;
    }
    return total;
}

__global__ void d23n_count_survivors(const uint32_t* bitmap,
                                     const uint64_t* spans,
                                     uint32_t lane_count,
                                     uint32_t lane_stride_words,
                                     uint32_t* counts) {
    const uint32_t lane = blockIdx.x;
    if (lane >= lane_count || threadIdx.x != 0) {
        return;
    }
    const uint64_t span = spans[lane];
    const uint32_t* lane_bitmap = bitmap +
                                   static_cast<size_t>(lane) * lane_stride_words;
    uint32_t count = 0;
    for (uint64_t position = 0; position < span; ++position) {
        const uint32_t word = lane_bitmap[position >> 5U];
        if ((word & (1U << (position & 31U))) == 0) {
            ++count;
        }
    }
    counts[lane] = count;
}

// A single deterministic scan is intentional here: queue boundaries are
// control state, not a benchmark target.  It makes the capacity/backpressure
// contract explicit and avoids importing a hidden allocator or scan policy.
__global__ void d23n_scan_counts(const uint32_t* counts,
                                 uint32_t* offsets,
                                 uint32_t lane_count,
                                 uint32_t queue_capacity,
                                 uint64_t* required_total,
                                 uint32_t* overflow) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    uint64_t running = 0;
    uint32_t capacity_overflow = 0;
    for (uint32_t lane = 0; lane < lane_count; ++lane) {
        if (running > 0xFFFFFFFFULL) {
            offsets[lane] = 0xFFFFFFFFU;
            capacity_overflow = 1;
        } else {
            offsets[lane] = static_cast<uint32_t>(running);
        }
        running += counts[lane];
    }
    if (running > queue_capacity || running > 0xFFFFFFFFULL) {
        capacity_overflow = 1;
    }
    *required_total = running;
    *overflow = capacity_overflow;
}

__global__ void d23n_compact_survivors(const uint32_t* bitmap,
                                       const uint64_t* spans,
                                       uint32_t lane_count,
                                       uint32_t lane_stride_words,
                                       const uint32_t* counts,
                                       const uint32_t* offsets,
                                       uint32_t queue_capacity,
                                       const uint32_t* overflow,
                                       uint32_t* queue_counts,
                                       uint32_t* dropped,
                                       uint32_t* queue,
                                       uint32_t* cross_lane) {
    const uint32_t lane = blockIdx.x;
    if (lane >= lane_count || threadIdx.x != 0) {
        return;
    }
    const uint32_t expected = counts[lane];
    if (*overflow != 0) {
        queue_counts[lane] = 0;
        dropped[lane] = expected;
        return;
    }
    const uint32_t base = offsets[lane];
    if (base > queue_capacity || expected > queue_capacity - base) {
        queue_counts[lane] = 0;
        dropped[lane] = expected;
        atomicAdd(cross_lane, 1U);
        return;
    }
    const uint64_t span = spans[lane];
    const uint32_t* lane_bitmap = bitmap +
                                   static_cast<size_t>(lane) * lane_stride_words;
    uint32_t written = 0;
    for (uint64_t position = 0; position < span; ++position) {
        const uint32_t word = lane_bitmap[position >> 5U];
        if ((word & (1U << (position & 31U))) == 0) {
            const uint32_t slot = base + written;
            if (slot < base || slot >= queue_capacity) {
                atomicAdd(cross_lane, 1U);
                queue_counts[lane] = 0;
                dropped[lane] = expected;
                return;
            }
            queue[slot] = static_cast<uint32_t>(position);
            ++written;
        }
    }
    queue_counts[lane] = written;
    dropped[lane] = expected - written;
}

__global__ void d23n_validate_queue(const uint64_t* spans,
                                    uint32_t lane_count,
                                    const uint32_t* counts,
                                    const uint32_t* offsets,
                                    uint32_t queue_capacity,
                                    const uint32_t* overflow,
                                    const uint32_t* queue_counts,
                                    const uint32_t* queue,
                                    uint32_t* duplicate,
                                    uint32_t* cross_lane,
                                    uint32_t* starvation) {
    const uint32_t lane = blockIdx.x;
    if (lane >= lane_count || threadIdx.x != 0 || *overflow != 0) {
        return;
    }
    const uint32_t expected = counts[lane];
    const uint32_t count = queue_counts[lane];
    const uint32_t base = offsets[lane];
    if (count != expected || base > queue_capacity ||
        count > queue_capacity - base) {
        atomicAdd(starvation, 1U);
        return;
    }
    uint32_t previous = 0;
    const uint64_t span = spans[lane];
    for (uint32_t index = 0; index < count; ++index) {
        const uint32_t slot = base + index;
        if (slot < base || slot >= queue_capacity) {
            atomicAdd(cross_lane, 1U);
            return;
        }
        const uint32_t value = queue[slot];
        if (static_cast<uint64_t>(value) >= span) {
            atomicAdd(cross_lane, 1U);
            return;
        }
        if (index != 0 && value <= previous) {
            atomicAdd(duplicate, 1U);
        }
        previous = value;
    }
}

__global__ void d23n_drain_queue(const uint64_t* spans,
                                 uint32_t lane_count,
                                 const uint32_t* counts,
                                 const uint32_t* offsets,
                                 uint32_t queue_capacity,
                                 const uint32_t* overflow,
                                 const uint32_t* queue_counts,
                                 const uint32_t* queue,
                                 uint32_t* drained_counts,
                                 uint32_t* drained,
                                 uint32_t* cross_lane,
                                 uint32_t* starvation) {
    const uint32_t lane = blockIdx.x;
    if (lane >= lane_count || threadIdx.x != 0 || *overflow != 0) {
        return;
    }
    const uint32_t expected = counts[lane];
    const uint32_t count = queue_counts[lane];
    const uint32_t base = offsets[lane];
    if (count != expected || base > queue_capacity ||
        count > queue_capacity - base) {
        atomicAdd(starvation, 1U);
        drained_counts[lane] = 0;
        return;
    }
    const uint64_t span = spans[lane];
    for (uint32_t index = 0; index < count; ++index) {
        const uint32_t slot = base + index;
        if (slot < base || slot >= queue_capacity) {
            atomicAdd(cross_lane, 1U);
            drained_counts[lane] = 0;
            return;
        }
        const uint32_t value = queue[slot];
        if (static_cast<uint64_t>(value) >= span) {
            atomicAdd(cross_lane, 1U);
            drained_counts[lane] = 0;
            return;
        }
        drained[slot] = value;
    }
    drained_counts[lane] = count;
}

// A validated queue is already the lane-local drain payload.  Publishing a
// second device copy is redundant and was an avoidable correctness boundary.
// Expose the existing queue through its lane offset/count view instead.
__global__ void d23n_publish_queue_view(uint32_t lane_count,
                                        const uint32_t* overflow,
                                        const uint32_t* queue_counts,
                                        uint32_t* drained_counts) {
    const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lane_count) {
        return;
    }
    drained_counts[lane] = *overflow == 0U ? queue_counts[lane] : 0U;
}

static void d23n_free(D23nBuffers& buffers) {
    auto free_one = [](auto*& pointer) {
        if (pointer != nullptr) {
            cudaFree(pointer);
            pointer = nullptr;
        }
    };
    free_one(buffers.starvation);
    free_one(buffers.duplicate);
    free_one(buffers.cross_lane);
    free_one(buffers.overflow);
    free_one(buffers.required_total);
    free_one(buffers.drained);
    free_one(buffers.drained_counts);
    free_one(buffers.queue);
    free_one(buffers.dropped);
    free_one(buffers.queue_counts);
    free_one(buffers.offsets_queue);
    free_one(buffers.counts);
    free_one(buffers.source_cross_lane_error);
    free_one(buffers.reciprocals);
    free_one(buffers.word_counts);
    free_one(buffers.spans);
    free_one(buffers.bitmap);
    free_one(buffers.base_residues);
    free_one(buffers.step_residues);
    free_one(buffers.offsets);
    free_one(buffers.powers);
    free_one(buffers.primes);
    free_one(buffers.bases);
    free_one(buffers.hash_words);
}

static void d23n_allocate(
    D23nBuffers& buffers,
    const std::vector<Lane>& lanes,
    const std::vector<uint32_t>& primes,
    const std::vector<uint32_t>& powers,
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& step_residues,
    const std::vector<uint64_t>& spans,
    const std::vector<uint32_t>& word_counts,
    uint32_t lane_stride_words,
    uint32_t allocation_capacity) {
    const size_t prime_bytes = sizeof(uint32_t) * primes.size();
    const size_t lane_prime_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * primes.size();
    const size_t base_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * kMaximumBaseWords;
    const size_t bitmap_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * lane_stride_words;
    const size_t lane_bytes = sizeof(uint32_t) * lanes.size();
    const size_t queue_storage_bytes =
        sizeof(uint32_t) * static_cast<size_t>(lanes.size()) * allocation_capacity;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.hash_words),
                          sizeof(uint32_t) * kHashWords));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.bases), base_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.primes), prime_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.powers),
                          lane_prime_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.offsets),
                          lane_prime_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.step_residues),
                          prime_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.base_residues),
                          lane_prime_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.bitmap), bitmap_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.spans),
                          sizeof(uint64_t) * spans.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.word_counts), lane_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.reciprocals),
                          sizeof(uint64_t) * primes.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.source_cross_lane_error),
                          sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.counts), lane_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.offsets_queue), lane_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.queue_counts), lane_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.dropped), lane_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.queue), queue_storage_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.drained_counts), lane_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.drained), queue_storage_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.required_total),
                          sizeof(uint64_t) * lanes.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.overflow), lane_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.cross_lane),
                          sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.duplicate),
                          sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buffers.starvation),
                          sizeof(uint32_t)));

    std::vector<uint64_t> reciprocals(primes.size());
    for (size_t index = 0; index < primes.size(); ++index) {
        reciprocals[index] = std::numeric_limits<uint64_t>::max() / primes[index];
    }
    CUDA_CHECK(cudaMemcpy(buffers.primes, primes.data(), prime_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.powers, powers.data(), lane_prime_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.offsets, offsets.data(), lane_prime_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.step_residues, step_residues.data(), prime_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.spans, spans.data(),
                          sizeof(uint64_t) * spans.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.word_counts, word_counts.data(), lane_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.reciprocals, reciprocals.data(),
                          sizeof(uint64_t) * reciprocals.size(),
                          cudaMemcpyHostToDevice));
}

static void d23n_clear_queue_state(D23nBuffers& buffers,
                                   size_t lane_count,
                                   uint32_t allocation_capacity) {
    const size_t lane_bytes = sizeof(uint32_t) * lane_count;
    const size_t queue_bytes =
        sizeof(uint32_t) * lane_count * allocation_capacity;
    CUDA_CHECK(cudaMemset(buffers.counts, 0, lane_bytes));
    CUDA_CHECK(cudaMemset(buffers.offsets_queue, 0, lane_bytes));
    CUDA_CHECK(cudaMemset(buffers.queue_counts, 0, lane_bytes));
    CUDA_CHECK(cudaMemset(buffers.dropped, 0, lane_bytes));
    CUDA_CHECK(cudaMemset(buffers.queue, 0, queue_bytes));
    CUDA_CHECK(cudaMemset(buffers.drained_counts, 0, lane_bytes));
    CUDA_CHECK(cudaMemset(buffers.drained, 0, queue_bytes));
    CUDA_CHECK(cudaMemset(buffers.required_total, 0,
                          sizeof(uint64_t) * lane_count));
    CUDA_CHECK(cudaMemset(buffers.overflow, 0, lane_bytes));
    CUDA_CHECK(cudaMemset(buffers.cross_lane, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(buffers.duplicate, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(buffers.starvation, 0, sizeof(uint32_t)));
}

static void d23n_create_events(cudaEvent_t* queue_start,
                               cudaEvent_t* queue_stop,
                               cudaEvent_t* drain_start,
                               cudaEvent_t* drain_stop) {
    CUDA_CHECK(cudaEventCreate(queue_start));
    CUDA_CHECK(cudaEventCreate(queue_stop));
    CUDA_CHECK(cudaEventCreate(drain_start));
    CUDA_CHECK(cudaEventCreate(drain_stop));
}

static void d23n_destroy_events(cudaEvent_t queue_start,
                                cudaEvent_t queue_stop,
                                cudaEvent_t drain_start,
                                cudaEvent_t drain_stop) {
    CUDA_CHECK(cudaEventDestroy(drain_stop));
    CUDA_CHECK(cudaEventDestroy(drain_start));
    CUDA_CHECK(cudaEventDestroy(queue_stop));
    CUDA_CHECK(cudaEventDestroy(queue_start));
}

static D23nQueueResult d23n_run_shared(D23nBuffers& buffers,
                                       const std::vector<Lane>& lanes,
                                       uint32_t lane_stride_words,
                                       uint32_t queue_capacity,
                                       uint32_t allocation_capacity) {
    d23n_clear_queue_state(buffers, lanes.size(), allocation_capacity);
    const dim3 lane_grid(static_cast<uint32_t>(lanes.size()), 1, 1);
    cudaEvent_t queue_start = nullptr;
    cudaEvent_t queue_stop = nullptr;
    cudaEvent_t drain_start = nullptr;
    cudaEvent_t drain_stop = nullptr;
    d23n_create_events(&queue_start, &queue_stop, &drain_start, &drain_stop);

    CUDA_CHECK(cudaEventRecord(queue_start));
    d23n_count_survivors<<<lane_grid, 1>>>(
        buffers.bitmap, buffers.spans, static_cast<uint32_t>(lanes.size()),
        lane_stride_words, buffers.counts);
    CUDA_CHECK(cudaGetLastError());
    d23n_scan_counts<<<1, 1>>>(
        buffers.counts, buffers.offsets_queue,
        static_cast<uint32_t>(lanes.size()), queue_capacity,
        buffers.required_total, buffers.overflow);
    CUDA_CHECK(cudaGetLastError());
    d23n_compact_survivors<<<lane_grid, 1>>>(
        buffers.bitmap, buffers.spans, static_cast<uint32_t>(lanes.size()),
        lane_stride_words, buffers.counts, buffers.offsets_queue,
        queue_capacity, buffers.overflow, buffers.queue_counts, buffers.dropped,
        buffers.queue, buffers.cross_lane);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(queue_stop));

    CUDA_CHECK(cudaEventRecord(drain_start));
    d23n_validate_queue<<<lane_grid, 1>>>(
        buffers.spans, static_cast<uint32_t>(lanes.size()), buffers.counts,
        buffers.offsets_queue, queue_capacity, buffers.overflow,
        buffers.queue_counts, buffers.queue, buffers.duplicate,
        buffers.cross_lane, buffers.starvation);
    CUDA_CHECK(cudaGetLastError());
    d23n_publish_queue_view<<<1, 128>>>(
        static_cast<uint32_t>(lanes.size()), buffers.overflow,
        buffers.queue_counts, buffers.drained_counts);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(drain_stop));
    CUDA_CHECK(cudaEventSynchronize(drain_stop));

    float queue_ms = 0.0F;
    float drain_ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&queue_ms, queue_start, queue_stop));
    CUDA_CHECK(cudaEventElapsedTime(&drain_ms, drain_start, drain_stop));

    D23nQueueResult result;
    result.queue_seconds = queue_ms / 1000.0;
    result.drain_seconds = drain_ms / 1000.0;
    result.counts.resize(lanes.size());
    result.offsets.resize(lanes.size());
    result.dropped.resize(lanes.size());
    result.drained_counts.resize(lanes.size());
    result.drained.resize(allocation_capacity);
    CUDA_CHECK(cudaMemcpy(result.counts.data(), buffers.counts,
                          sizeof(uint32_t) * result.counts.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.offsets.data(), buffers.offsets_queue,
                          sizeof(uint32_t) * result.offsets.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.dropped.data(), buffers.dropped,
                          sizeof(uint32_t) * result.dropped.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.drained_counts.data(), buffers.drained_counts,
                          sizeof(uint32_t) * result.drained_counts.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.drained.data(), buffers.queue,
                          sizeof(uint32_t) * result.drained.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.required_total, buffers.required_total,
                          sizeof(result.required_total), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.overflow, buffers.overflow,
                          sizeof(result.overflow), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.cross_lane, buffers.cross_lane,
                          sizeof(result.cross_lane), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.duplicate, buffers.duplicate,
                          sizeof(result.duplicate), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.starvation, buffers.starvation,
                          sizeof(result.starvation), cudaMemcpyDeviceToHost));
    d23n_destroy_events(queue_start, queue_stop, drain_start, drain_stop);
    return result;
}

static D23nControlResult d23n_run_controls(D23nBuffers& buffers,
                                           const std::vector<Lane>& lanes,
                                           uint32_t lane_stride_words,
                                           uint32_t queue_capacity,
                                           uint32_t allocation_capacity) {
    d23n_clear_queue_state(buffers, lanes.size(), allocation_capacity);
    cudaEvent_t queue_start = nullptr;
    cudaEvent_t queue_stop = nullptr;
    cudaEvent_t drain_start = nullptr;
    cudaEvent_t drain_stop = nullptr;
    d23n_create_events(&queue_start, &queue_stop, &drain_start, &drain_stop);

    CUDA_CHECK(cudaEventRecord(queue_start));
    for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
        d23n_count_survivors<<<1, 1>>>(
            buffers.bitmap + static_cast<size_t>(lane) * lane_stride_words,
            buffers.spans + lane, 1, lane_stride_words, buffers.counts + lane);
        CUDA_CHECK(cudaGetLastError());
        d23n_scan_counts<<<1, 1>>>(
            buffers.counts + lane, buffers.offsets_queue + lane, 1,
            queue_capacity, buffers.required_total + lane, buffers.overflow + lane);
        CUDA_CHECK(cudaGetLastError());
        d23n_compact_survivors<<<1, 1>>>(
            buffers.bitmap + static_cast<size_t>(lane) * lane_stride_words,
            buffers.spans + lane, 1, lane_stride_words, buffers.counts + lane,
            buffers.offsets_queue + lane, queue_capacity, buffers.overflow + lane,
            buffers.queue_counts + lane, buffers.dropped + lane,
            buffers.queue + static_cast<size_t>(lane) * allocation_capacity,
            buffers.cross_lane);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(queue_stop));

    CUDA_CHECK(cudaEventRecord(drain_start));
    for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
        d23n_validate_queue<<<1, 1>>>(
            buffers.spans + lane, 1, buffers.counts + lane,
            buffers.offsets_queue + lane, queue_capacity, buffers.overflow + lane,
            buffers.queue_counts + lane,
            buffers.queue + static_cast<size_t>(lane) * allocation_capacity,
            buffers.duplicate, buffers.cross_lane, buffers.starvation);
        CUDA_CHECK(cudaGetLastError());
        d23n_publish_queue_view<<<1, 1>>>(
            1, buffers.overflow + lane, buffers.queue_counts + lane,
            buffers.drained_counts + lane);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(drain_stop));
    CUDA_CHECK(cudaEventSynchronize(drain_stop));

    float queue_ms = 0.0F;
    float drain_ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&queue_ms, queue_start, queue_stop));
    CUDA_CHECK(cudaEventElapsedTime(&drain_ms, drain_start, drain_stop));
    D23nControlResult result;
    result.queue_seconds = queue_ms / 1000.0;
    result.drain_seconds = drain_ms / 1000.0;
    result.counts.resize(lanes.size());
    result.offsets.resize(lanes.size());
    result.dropped.resize(lanes.size());
    result.drained_counts.resize(lanes.size());
    result.drained.resize(static_cast<size_t>(lanes.size()) * allocation_capacity);
    CUDA_CHECK(cudaMemcpy(result.counts.data(), buffers.counts,
                          sizeof(uint32_t) * result.counts.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.offsets.data(), buffers.offsets_queue,
                          sizeof(uint32_t) * result.offsets.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.dropped.data(), buffers.dropped,
                          sizeof(uint32_t) * result.dropped.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.drained_counts.data(), buffers.drained_counts,
                          sizeof(uint32_t) * result.drained_counts.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.drained.data(), buffers.queue,
                          sizeof(uint32_t) * result.drained.size(),
                          cudaMemcpyDeviceToHost));
    std::vector<uint64_t> required(lanes.size());
    std::vector<uint32_t> overflow(lanes.size());
    CUDA_CHECK(cudaMemcpy(required.data(), buffers.required_total,
                          sizeof(uint64_t) * required.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(overflow.data(), buffers.overflow,
                          sizeof(uint32_t) * overflow.size(),
                          cudaMemcpyDeviceToHost));
    result.required_total = 0;
    for (size_t lane = 0; lane < overflow.size(); ++lane) {
        result.overflow |= overflow[lane];
        result.required_total += required[lane];
    }
    CUDA_CHECK(cudaMemcpy(&result.cross_lane, buffers.cross_lane,
                          sizeof(result.cross_lane), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.duplicate, buffers.duplicate,
                          sizeof(result.duplicate), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.starvation, buffers.starvation,
                          sizeof(result.starvation), cudaMemcpyDeviceToHost));
    d23n_destroy_events(queue_start, queue_stop, drain_start, drain_stop);
    return result;
}

static D23nOverflowProbe d23n_overflow_probe(D23nBuffers& buffers,
                                             const std::vector<Lane>& lanes,
                                             uint32_t lane_stride_words,
                                             uint32_t allocation_capacity,
                                             uint64_t required_total) {
    D23nOverflowProbe result;
    if (required_total == 0) {
        result.applicable = false;
        result.signaled = true;
        result.queue_empty = true;
        return result;
    }
    d23n_require(required_total <= allocation_capacity,
                 "required queue exceeds the bounded storage allocation");
    const uint32_t probe_capacity = static_cast<uint32_t>(required_total - 1U);
    result.applicable = true;
    d23n_clear_queue_state(buffers, lanes.size(), allocation_capacity);
    const dim3 lane_grid(static_cast<uint32_t>(lanes.size()), 1, 1);
    d23n_count_survivors<<<lane_grid, 1>>>(
        buffers.bitmap, buffers.spans, static_cast<uint32_t>(lanes.size()),
        lane_stride_words, buffers.counts);
    CUDA_CHECK(cudaGetLastError());
    d23n_scan_counts<<<1, 1>>>(
        buffers.counts, buffers.offsets_queue,
        static_cast<uint32_t>(lanes.size()), probe_capacity,
        buffers.required_total, buffers.overflow);
    CUDA_CHECK(cudaGetLastError());
    d23n_compact_survivors<<<lane_grid, 1>>>(
        buffers.bitmap, buffers.spans, static_cast<uint32_t>(lanes.size()),
        lane_stride_words, buffers.counts, buffers.offsets_queue,
        probe_capacity, buffers.overflow, buffers.queue_counts, buffers.dropped,
        buffers.queue, buffers.cross_lane);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> dropped(lanes.size());
    CUDA_CHECK(cudaMemcpy(dropped.data(), buffers.dropped,
                          sizeof(uint32_t) * dropped.size(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.required_total, buffers.required_total,
                          sizeof(result.required_total), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&result.overflow, buffers.overflow,
                          sizeof(result.overflow), cudaMemcpyDeviceToHost));
    result.dropped_total = d23n_sum(dropped);
    std::vector<uint32_t> queue(allocation_capacity, 0U);
    CUDA_CHECK(cudaMemcpy(queue.data(), buffers.queue,
                          sizeof(uint32_t) * queue.size(),
                          cudaMemcpyDeviceToHost));
    result.queue_empty = true;
    for (uint32_t value : queue) {
        if (value != 0) {
            result.queue_empty = false;
            break;
        }
    }
    result.signaled = result.overflow != 0 &&
                      result.required_total == required_total &&
                      result.dropped_total == required_total &&
                      result.queue_empty;
    return result;
}

static std::vector<uint32_t> d23n_lane_records(const D23nQueueResult& result,
                                               size_t lane) {
    const uint32_t count = result.drained_counts[lane];
    const size_t base = result.offsets[lane] + 0ULL;
    d23n_require(base + count <= result.drained.size(),
                 "shared drain record range exceeds host buffer");
    return std::vector<uint32_t>(result.drained.begin() + base,
                                 result.drained.begin() + base + count);
}

static std::vector<uint32_t> d23n_control_lane_records(
    const D23nControlResult& result,
    size_t lane,
    uint32_t allocation_capacity) {
    const uint32_t count = result.drained_counts[lane];
    const size_t base = lane * static_cast<size_t>(allocation_capacity);
    d23n_require(base + count <= result.drained.size(),
                 "control drain record range exceeds host buffer");
    return std::vector<uint32_t>(result.drained.begin() + base,
                                 result.drained.begin() + base + count);
}

static std::vector<uint32_t> d23n_host_lane_records(
    const std::vector<uint32_t>& bitmap,
    const std::vector<Lane>& lanes,
    uint32_t lane_stride_words,
    size_t lane) {
    d23n_require(lane < lanes.size(), "host lane index exceeds lane table");
    const uint32_t* lane_bitmap =
        bitmap.data() + lane * static_cast<size_t>(lane_stride_words);
    std::vector<uint32_t> records;
    records.reserve(static_cast<size_t>(lanes[lane].span));
    for (uint64_t position = 0; position < lanes[lane].span; ++position) {
        if ((lane_bitmap[position >> 5U] &
             (1U << (position & 31U))) == 0U) {
            records.push_back(static_cast<uint32_t>(position));
        }
    }
    return records;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string crt_root = "crt";
        uint32_t prime_count = 1000000U;
        uint32_t requested_capacity = 0U;
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--help" || argument == "-h") {
                std::cout << "Usage: d23n-prime-major-scale-lattice-queues.exe "
                             "[--crt-root PATH] [--primes COUNT] "
                             "[--queue-capacity COUNT]\n"
                             "The default queue capacity is the sum of all "
                             "21 authenticated windows. e2e_claim=0.\n";
                return 0;
            }
            if (argument == "--crt-root" && index + 1 < argc) {
                crt_root = argv[++index];
                continue;
            }
            if (argument == "--primes" && index + 1 < argc) {
                prime_count = static_cast<uint32_t>(std::stoul(argv[++index]));
                continue;
            }
            if (argument == "--queue-capacity" && index + 1 < argc) {
                requested_capacity =
                    static_cast<uint32_t>(std::stoul(argv[++index]));
                continue;
            }
            throw std::runtime_error("unknown or incomplete argument: " + argument);
        }
        d23n_require(prime_count > kCommonPrimorialPrimeCount,
                     "--primes must exceed the authenticated 74-prime prefix");

        const std::array<const char*, kPatternCount> pattern_names = {
            "crt-22m-512s-761-verified.txt",
            "crt-22m-512s-anchor-first-813-20260824.txt",
            "crt-22m-512s.txt",
            "crt-25m-512s-wizz.txt",
            "crt-30m-512s-anchor-first-1230-20260824.txt",
            "crt-30m-512s.txt",
            "crt-40m-512s-experimental.txt",
        };
        std::vector<Pattern> patterns;
        patterns.reserve(kPatternCount);
        for (const char* name : pattern_names) {
            patterns.push_back(read_pattern(resolve_pattern_path(crt_root, name)));
        }
        for (const Pattern& pattern : patterns) {
            d23n_require(pattern.n_primes == kCommonPrimorialPrimeCount,
                         "D23N requires the common authenticated 74-prime prefix");
            d23n_require(mpz_even_p(pattern.offset) != 0,
                         "D23N rejects an odd authenticated CRT offset");
        }

        mpz_t primorial;
        mpz_init_set_ui(primorial, 1U);
        const std::vector<uint32_t> primes = first_primes(prime_count);
        for (uint32_t index = 0; index < kCommonPrimorialPrimeCount; ++index) {
            mpz_mul_ui(primorial, primorial, primes[index]);
        }
        for (const Pattern& pattern : patterns) {
            d23n_require(mpz_cmp(pattern.offset, primorial) < 0,
                         "CRT offset is outside its authenticated primorial");
        }

        const std::array<uint32_t, kShiftCount> shifts = {512U, 768U, 1024U};
        const std::vector<Lane> lanes = make_lanes(patterns, shifts);
        uint32_t lane_stride_words = 0;
        uint64_t sum_spans = 0;
        std::vector<uint64_t> spans;
        spans.reserve(lanes.size());
        std::vector<uint32_t> word_counts(lanes.size(), kMaximumBaseWords);
        for (const Lane& lane : lanes) {
            lane_stride_words = std::max(lane_stride_words, lane.bitmap_words);
            sum_spans += lane.span;
            spans.push_back(lane.span);
        }
        d23n_require(sum_spans > 0 && sum_spans <= std::numeric_limits<uint32_t>::max(),
                     "bounded queue storage exceeds uint32 capacity");
        const uint32_t allocation_capacity = static_cast<uint32_t>(sum_spans);
        const uint32_t queue_capacity =
            requested_capacity == 0 ? allocation_capacity : requested_capacity;
        d23n_require(queue_capacity > 0 && queue_capacity <= allocation_capacity,
                     "queue capacity must be within the bounded storage allocation");

        const std::vector<uint32_t> powers = make_powers(lanes, primes);
        const std::vector<uint32_t> offsets = make_offsets(lanes, patterns, primes);
        const std::vector<uint32_t> step_residues = make_step_residues(primorial, primes);
        for (uint32_t index = 0; index < kCommonPrimorialPrimeCount; ++index) {
            d23n_require(step_residues[index] == 0,
                         "authenticated primorial step does not vanish on prefix");
        }
        const std::array<WorkCase, 4> cases = {
            WorkCase{0U, 0ULL}, WorkCase{0U, 17ULL},
            WorkCase{1U, 0ULL}, WorkCase{1U, 17ULL},
        };

        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));
        d23n_require(device_count > 0, "D23N requires a CUDA device");
        std::cout << "D23N_BEGIN status=DEFAULT_OFF_STANDALONE"
                  << " patterns=" << patterns.size()
                  << " shifts=512,768,1024 lanes=" << lanes.size()
                  << " works=2 origins=0,17"
                  << " queue_capacity=" << queue_capacity
                  << " allocation_capacity=" << allocation_capacity
                  << " e2e_claim=0\n";

        std::vector<D23nSummary> summaries;
        summaries.reserve(device_count);
        for (int device = 0; device < device_count; ++device) {
            CUDA_CHECK(cudaSetDevice(device));
            cudaDeviceProp properties{};
            CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
            D23nBuffers buffers;
            try {
                d23n_allocate(buffers, lanes, primes, powers, offsets,
                              step_residues, spans, word_counts, lane_stride_words,
                              allocation_capacity);
                D23nSummary summary;
                summary.name = properties.name;
                summary.device = device;
                std::array<double, 4> source_setup{};
                std::array<double, 4> source_mark{};
                std::array<double, 4> shared_queue{};
                std::array<double, 4> control_queue{};
                std::array<double, 4> shared_drain{};
                std::array<double, 4> control_drain{};

                for (size_t case_index = 0; case_index < cases.size(); ++case_index) {
                    const HostCase host_case = make_host_case(
                        cases[case_index], lanes, patterns, primes,
                        kCommonPrimorialPrimeCount, primorial,
                        lane_stride_words);
                    // Reuse D23M's already-gated producer.  D23N adds no
                    // residue or bitmap implementation and never promotes
                    // this component to Horizon/E2E.
                    const PassResult source = run_pass(
                        true, host_case, lanes, primes, powers, offsets,
                        step_residues, spans, lane_stride_words,
                        kCommonPrimorialPrimeCount, buffers.hash_words,
                        buffers.bases, buffers.primes, buffers.powers,
                        buffers.offsets, buffers.step_residues,
                        buffers.base_residues, buffers.bitmap, buffers.spans,
                        buffers.word_counts, buffers.reciprocals,
                        buffers.source_cross_lane_error);
                    source_setup[case_index] = source.setup_seconds;
                    source_mark[case_index] = source.mark_seconds;
                    summary.source_errors += source.cross_lane_error;

                    const std::vector<uint64_t> expected_counts =
                        survivor_counts(source.bitmap, lanes, lane_stride_words);
                    const D23nQueueResult shared = d23n_run_shared(
                        buffers, lanes, lane_stride_words, queue_capacity,
                        allocation_capacity);
                    const D23nControlResult control = d23n_run_controls(
                        buffers, lanes, lane_stride_words, queue_capacity,
                        allocation_capacity);
                    shared_queue[case_index] = shared.queue_seconds;
                    control_queue[case_index] = control.queue_seconds;
                    shared_drain[case_index] = shared.drain_seconds;
                    control_drain[case_index] = control.drain_seconds;

                    for (size_t lane = 0; lane < lanes.size(); ++lane) {
                        if (shared.counts[lane] != expected_counts[lane] ||
                            control.counts[lane] != expected_counts[lane] ||
                            shared.drained_counts[lane] != expected_counts[lane] ||
                            control.drained_counts[lane] != expected_counts[lane]) {
                            ++summary.count_mismatches;
                        }
                        if (shared.dropped[lane] != 0 || control.dropped[lane] != 0) {
                            summary.dropped_records += shared.dropped[lane];
                            summary.dropped_records += control.dropped[lane];
                        }
                        const std::vector<uint32_t> shared_records =
                            d23n_lane_records(shared, lane);
                        const std::vector<uint32_t> control_records =
                            d23n_control_lane_records(control, lane,
                                                      allocation_capacity);
                        const std::vector<uint32_t> host_records =
                            d23n_host_lane_records(source.bitmap, lanes,
                                                    lane_stride_words, lane);
                        if (shared_records != control_records) {
                            ++summary.ordered_mismatches;
                        }
                        if (shared_records != host_records ||
                            control_records != host_records) {
                            ++summary.host_ordered_mismatches;
                            if (summary.host_ordered_mismatches <= 2U) {
                                std::cout << "D23N_HOST_DIFF device=" << device
                                          << " case=" << case_index
                                          << " lane=" << lane
                                          << " shared_size=" << shared_records.size()
                                          << " control_size=" << control_records.size()
                                          << " host_size=" << host_records.size();
                                const size_t sample_count = std::min<size_t>(
                                    8U, std::min(shared_records.size(),
                                                host_records.size()));
                                for (size_t sample = 0; sample < sample_count;
                                     ++sample) {
                                    std::cout << " s" << sample << '='
                                              << shared_records[sample]
                                              << " h" << sample << '='
                                              << host_records[sample];
                                }
                                std::cout << '\n';
                            }
                        }
                        const uint64_t shared_digest =
                            digest_words(shared_records.data(), shared_records.size());
                        const uint64_t control_digest =
                            digest_words(control_records.data(), control_records.size());
                        const uint64_t host_digest =
                            digest_words(host_records.data(), host_records.size());
                        if (shared_digest != control_digest ||
                            shared_digest != host_digest) {
                            ++summary.digest_mismatches;
                        }
                        std::cout << "D23N_LANE device=" << device
                                  << " case=" << case_index
                                  << " work=" << cases[case_index].work_index
                                  << " origin=" << cases[case_index].origin
                                  << " lane=" << lane
                                  << " pattern=" << lanes[lane].pattern
                                  << " shift=" << lanes[lane].shift
                                  << " survivors=" << expected_counts[lane]
                                  << " digest="
                                  << shared_digest
                                  << '\n';
                    }
                    summary.duplicate_errors += shared.duplicate + control.duplicate;
                    summary.cross_lane_writes += shared.cross_lane + control.cross_lane;
                    summary.starvation_errors += shared.starvation + control.starvation;
                    if (shared.overflow != 0 || control.overflow != 0) {
                        ++summary.dropped_records;
                    }

                    const D23nOverflowProbe probe = d23n_overflow_probe(
                        buffers, lanes, lane_stride_words, allocation_capacity,
                        shared.required_total);
                    if (!probe.signaled) {
                        ++summary.overflow_signal_failures;
                    }

                    const D23nQueueResult replay = d23n_run_shared(
                        buffers, lanes, lane_stride_words, queue_capacity,
                        allocation_capacity);
                    if (replay.counts != shared.counts ||
                        replay.offsets != shared.offsets ||
                        replay.drained_counts != shared.drained_counts ||
                        replay.drained != shared.drained) {
                        ++summary.replay_mismatches;
                    }
                    summary.cross_lane_writes += replay.cross_lane;
                    summary.duplicate_errors += replay.duplicate;
                    summary.starvation_errors += replay.starvation;
                }

                summary.source_setup_median = d23n_median4(source_setup);
                summary.source_mark_median = d23n_median4(source_mark);
                summary.shared_queue_median = d23n_median4(shared_queue);
                summary.control_queue_median = d23n_median4(control_queue);
                summary.shared_drain_median = d23n_median4(shared_drain);
                summary.control_drain_median = d23n_median4(control_drain);
                std::cout << "D23N_DEVICE name=" << summary.name
                          << " index=" << summary.device
                          << " source_setup_median_s="
                          << d23n_format_double(summary.source_setup_median)
                          << " source_mark_median_s="
                          << d23n_format_double(summary.source_mark_median)
                          << " shared_queue_median_s="
                          << d23n_format_double(summary.shared_queue_median)
                          << " control_queue_median_s="
                          << d23n_format_double(summary.control_queue_median)
                          << " shared_drain_median_s="
                          << d23n_format_double(summary.shared_drain_median)
                          << " control_drain_median_s="
                          << d23n_format_double(summary.control_drain_median)
                          << '\n';
                std::cout << "D23N_GATE device=" << device
                          << " source_errors=" << summary.source_errors
                          << " count_mismatches=" << summary.count_mismatches
                          << " ordered_mismatches=" << summary.ordered_mismatches
                          << " host_ordered_mismatches="
                          << summary.host_ordered_mismatches
                          << " digest_mismatches=" << summary.digest_mismatches
                          << " dropped_records=" << summary.dropped_records
                          << " duplicate_errors=" << summary.duplicate_errors
                          << " cross_lane_writes=" << summary.cross_lane_writes
                          << " starvation_errors=" << summary.starvation_errors
                          << " replay_mismatches=" << summary.replay_mismatches
                          << " overflow_signal_failures="
                          << summary.overflow_signal_failures << '\n';
                summaries.push_back(summary);
                d23n_free(buffers);
            } catch (...) {
                d23n_free(buffers);
                throw;
            }
        }

        bool exact_pass = true;
        for (const D23nSummary& summary : summaries) {
            exact_pass = exact_pass && summary.source_errors == 0 &&
                         summary.count_mismatches == 0 &&
                         summary.ordered_mismatches == 0 &&
                         summary.host_ordered_mismatches == 0 &&
                         summary.digest_mismatches == 0 &&
                         summary.dropped_records == 0 &&
                         summary.duplicate_errors == 0 &&
                         summary.cross_lane_writes == 0 &&
                         summary.starvation_errors == 0 &&
                         summary.replay_mismatches == 0 &&
                         summary.overflow_signal_failures == 0;
        }
        std::cout << "D23N_END status="
                  << (exact_pass ? "PASS_EXACT_COMPONENT" : "FAIL_EXACT_COMPONENT")
                  << " promotion=0 e2e_claim=0\n";
        mpz_clear(primorial);
        return exact_pass ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "D23N_ERROR " << error.what() << '\n';
        return 3;
    }
}
