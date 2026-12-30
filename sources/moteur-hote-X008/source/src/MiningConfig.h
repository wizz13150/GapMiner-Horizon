#ifndef __MINING_CONFIG_H__
#define __MINING_CONFIG_H__

#include <stdint.h>
#include <string>

class Opts;

enum class MiningMode {
  CPU,
  GPU,
};

const char *mining_mode_name(MiningMode mode);

/*
 * Effective mining configuration.
 *
 * Command-line values are never removed: each matching `*_override` flag
 * records that the user locked that dimension. Missing values are selected
 * automatically and remain eligible for calibration.
 */
struct MiningConfig {
  MiningMode requested_mode;
  MiningMode mode;

  uint16_t shift;
  uint64_t scientific_search_target_q48;
  uint64_t sieve_size;
  uint64_t sieve_primes;
  uint64_t crt_queue;
  uint32_t crt_batch_rows;
  uint32_t crt_event_threshold;
  bool crt_topk;
  bool crt_stateful_events;
  std::string fermat_backend;
  std::string prp_filter;
  unsigned threads;
  unsigned fermat_threads;
  std::string crt_file;
  std::string lowering;

  bool autotune;
  unsigned autotune_seconds;

  bool mode_override;
  bool scientific_search_target_override;
  bool lowering_override;
  bool threads_override;
  bool fermat_threads_override;
  bool sieve_size_override;
  bool sieve_primes_override;
  bool crt_file_override;
  bool crt_queue_override;
  bool crt_queue_policy_override;
  bool crt_events_override;
  bool crt_batch_rows_override;
  bool crt_event_threshold_override;
  bool fermat_backend_override;
  bool prp_filter_override;

  static MiningConfig resolve(Opts *opts, const std::string &program_path);

  bool uses_crt() const;
  bool uses_gpu() const;
  unsigned producer_threads() const;
  std::string summary() const;
};

#endif
