// Included after <chrono>, inside the pipeline namespace. Host-only policy.
// A rendezvous budget belongs to an admitted cohort, not its producer's CUDA
// submission latency. Call while holding the cohort mutex, once per new round.
inline std::chrono::steady_clock::time_point mithril_ready_deadline(
    std::chrono::steady_clock::time_point admitted_at, uint32_t wait_us) {
  return admitted_at + std::chrono::microseconds(wait_us);
}
