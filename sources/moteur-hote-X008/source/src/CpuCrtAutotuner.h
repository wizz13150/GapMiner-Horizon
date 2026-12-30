#ifndef __CPU_CRT_AUTOTUNER_H__
#define __CPU_CRT_AUTOTUNER_H__

#include <iosfwd>
#include <string>

#include "CpuCrtBenchmark.h"
#include "MiningConfig.h"

struct CpuCrtAutotuneReport {
  bool used_profile;
  unsigned samples;
  std::string profile_path;
  CpuCrtBenchmarkResult baseline;
  CpuCrtBenchmarkResult selected;

  double hazard_gain_percent() const;
  double pps_gain_percent() const;
  double fermat_tests_gain_percent() const;
  double intervals_gain_percent() const;
};

class CpuCrtAutotuner {
 public:
  /*
   * Tunes only dimensions that were not explicitly supplied by the user.
   * The effective configuration is updated in place.
   */
  static CpuCrtAutotuneReport tune(MiningConfig *config,
                                   const std::string &program_path,
                                   double target_merit,
                                   std::ostream &log);
};

#endif
