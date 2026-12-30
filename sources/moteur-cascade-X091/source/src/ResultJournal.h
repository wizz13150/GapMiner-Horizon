#ifndef GAPMINER_RESULT_JOURNAL_H
#define GAPMINER_RESULT_JOURNAL_H

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

#include "CrtGeometryIdentity.h"

class BlockHeader;
class PoW;

struct MiningTelemetrySnapshot {
  std::string source;
  int device_index = -1;
  double physical_prp_per_second = 0.0;
  double intervals_per_second = 0.0;
  double legacy_pps = 0.0;
  double elapsed_seconds = 0.0;
  std::uint64_t physical_prp_total = 0u;
  std::uint64_t intervals_total = 0u;
  std::uint64_t submitted = 0u;
  std::uint64_t accepted = 0u;
  std::uint64_t rejected = 0u;
  std::uint64_t stale = 0u;
  std::uint64_t errors = 0u;
};

struct MiningRunIdentity {
  std::string mode;
  std::uint16_t shift = 0u;
  CrtGeometryIdentity crt_geometry;
};

/*
 * Append-only, power-loss-resistant evidence for rare mathematical results.
 *
 * The journal is deliberately outside the mining decision path: it never
 * decides validity and a write failure never suppresses submission.  Every
 * event contains enough information to reconstruct the exact Gapcoin PoW.
 * The file is flushed and fsync/_commit is issued before record_pow returns.
 */
class ResultJournal {
 public:
  static ResultJournal &instance();

  /* Must be called once, before mining workers can publish journal events. */
  bool bind_run_identity(const MiningRunIdentity &identity);

  bool record_pow(const std::string &event,
                  PoW &pow,
                  const std::string &source,
                  int device_index = -1,
                  const std::string &detail = std::string());

  bool record_block(const std::string &event,
                    BlockHeader *header,
                    const std::string &source,
                    int device_index = -1,
                    const std::string &detail = std::string());

  bool record_telemetry(const MiningTelemetrySnapshot &telemetry);

  const std::string &path() const;
  bool enabled() const;

 private:
  ResultJournal();
  ResultJournal(const ResultJournal &) = delete;
  ResultJournal &operator=(const ResultJournal &) = delete;

  bool append_durable(const std::string &line);
  std::string bound_identity_json() const;

  std::string path_;
  std::string session_id_;
  std::atomic<std::uint64_t> sequence_;
  bool enabled_;
  bool run_identity_bound_;
  MiningRunIdentity run_identity_;
  mutable std::mutex mutex_;
};

#endif
