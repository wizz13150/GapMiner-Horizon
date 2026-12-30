/**
 * GapMiners main 
 *
 * Copyright (C)  2014  The Gapcoin developers  <info@gapcoin.org>
 * 
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
#ifndef __STDC_FORMAT_MACROS 
#define __STDC_FORMAT_MACROS 
#endif
#ifndef __STDC_LIMIT_MACROS  
#define __STDC_LIMIT_MACROS  
#endif
#include <pthread.h>
#include <unistd.h>
#include <stdlib.h>
#include <signal.h>
#include <string.h>
#include <iomanip>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <deque>
#include <cmath>
#include <limits>
#include <sstream>
#ifndef _WIN32
#include <codecvt>
#include <locale>
#endif
#include "BlockHeader.h"
#include "Miner.h"
#include "PoWCore/src/PoWUtils.h"
#include "Opts.h"
#include "Rpc.h"
#include "utils.h"
#include "Stratum.h"
#ifndef CPU_ONLY
#include "GPUFermat.h"
#endif
#include "BestChinese.h"
#include "ctr-evolution.h"
#include "MiningConfig.h"
#include "ConsoleDisplay.h"
#include "InteractiveConsolePanel.h"
#include "ResultJournal.h"
#include "GbtWorkBridge.h"
#ifdef GAPMINER_GPU_HOST
#include "gpu/integration/GpuMiningAdapter.h"
#endif

using namespace std;

/* indicates if program should continue running */
static bool running = true;

/* indicates that we are waiting for server */
static bool waiting = false;

/* async-signal-safe shutdown flags */
static volatile sig_atomic_t shutdown_requested = 0;
static volatile sig_atomic_t shutdown_count = 0;

namespace {

const MiningConfig *g_runtime_config = NULL;

std::string format_counter(std::uint64_t value) {
  std::string digits = std::to_string(value);
  for (std::ptrdiff_t index =
           static_cast<std::ptrdiff_t>(digits.size()) - 3;
       index > 0; index -= 3)
    digits.insert(static_cast<std::size_t>(index), 1u, ' ');
  return digits;
}

std::string format_elapsed(std::uint64_t seconds) {
  const std::uint64_t hours = seconds / 3600u;
  const std::uint64_t minutes = (seconds % 3600u) / 60u;
  const std::uint64_t remaining = seconds % 60u;
  std::ostringstream out;
  out << std::setfill('0') << std::setw(2) << hours << ':'
      << std::setw(2) << minutes << ':' << std::setw(2) << remaining;
  return out.str();
}

std::string format_rate(double value) {
  if (!std::isfinite(value) || value <= 0.0)
    return "0";
  if (value >= static_cast<double>((std::numeric_limits<std::uint64_t>::max)()))
    return ">18 446 744 073 709 551 615";
  return format_counter(static_cast<std::uint64_t>(value));
}

std::string format_compact_rate(double value) {
  if (!std::isfinite(value) || value <= 0.0)
    return "0";
  const char *suffix = "";
  double scaled = value;
  if (value >= 1000000000.0) {
    scaled = value / 1000000000.0;
    suffix = "G";
  } else if (value >= 1000000.0) {
    scaled = value / 1000000.0;
    suffix = "M";
  } else if (value >= 1000.0) {
    scaled = value / 1000.0;
    suffix = "k";
  }
  std::ostringstream out;
  if (suffix[0] == '\0')
    out << static_cast<std::uint64_t>(scaled);
  else
    out << std::fixed << std::setprecision(scaled < 100.0 ? 2 : 1)
        << scaled << suffix;
  return out.str();
}

std::string format_merit(std::uint64_t fixed_merit) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3)
      << static_cast<double>(fixed_merit) / TWO_POW48;
  return out.str();
}

void write_result_counts(
    const gapminer::console::SubmissionSnapshot &submission,
    std::uint64_t errors,
    bool compact,
    bool pool_mode) {
  if (compact) {
    std::cout << (pool_mode ? " | shares A" : " | blocks A");
    gapminer::console::set_tone(gapminer::console::Tone::kSuccess);
    std::cout << submission.accepted;
    gapminer::console::reset_tone();
    std::cout << "/R";
    if (submission.rejected != 0u)
      gapminer::console::set_tone(gapminer::console::Tone::kWarning);
    std::cout << submission.rejected;
    gapminer::console::reset_tone();
    std::cout << "/S";
    if (submission.stale != 0u)
      gapminer::console::set_tone(gapminer::console::Tone::kWarning);
    std::cout << submission.stale;
    gapminer::console::reset_tone();
    if (errors != 0u) {
      std::cout << "/E";
      gapminer::console::set_tone(gapminer::console::Tone::kError);
      std::cout << errors;
      gapminer::console::reset_tone();
    }
    if (pool_mode)
      std::cout << " | net blocks " << submission.network_blocks;
    return;
  }

  std::cout << (pool_mode ? "SHARES | Submitted " : "RESULT | Submitted ")
            << format_counter(submission.submitted)
            << " | Accepted ";
  gapminer::console::set_tone(gapminer::console::Tone::kSuccess);
  std::cout << format_counter(submission.accepted);
  gapminer::console::reset_tone();
  std::cout << " | Rejected ";
  if (submission.rejected != 0u)
    gapminer::console::set_tone(gapminer::console::Tone::kWarning);
  std::cout << format_counter(submission.rejected);
  gapminer::console::reset_tone();
  std::cout << " | Stale ";
  if (submission.stale != 0u)
    gapminer::console::set_tone(gapminer::console::Tone::kWarning);
  std::cout << format_counter(submission.stale);
  gapminer::console::reset_tone();
  std::cout << " | Errors ";
  if (errors != 0u)
    gapminer::console::set_tone(gapminer::console::Tone::kError);
  std::cout << format_counter(errors);
  gapminer::console::reset_tone();
  if (pool_mode)
    std::cout << " | Network blocks "
              << format_counter(submission.network_blocks);
  std::cout << std::endl;
}

void write_new_target(bool target_is_new) {
  if (!target_is_new)
    return;
  std::cout << " | ";
  gapminer::console::set_tone(gapminer::console::Tone::kWarning);
  std::cout << "NEW TARGET";
  gapminer::console::reset_tone();
}

struct CrtDisplaySnapshot {
  bool pool_mode;
  std::string pool_endpoint;
  bool pool_connected;
  bool pool_authorized;
  std::uint64_t pool_job_age_seconds;
  std::string pool_share_target;
  std::uint64_t pool_pending_shares;
  std::string mode;
  std::uint16_t shift;
  std::string network_target;
  std::string search_merit;
  std::uint64_t elapsed_seconds;
  std::uint64_t target_age_seconds;
  double prp_per_second;
  double prp_average;
  double intervals_per_second;
  double intervals_average;
  double legacy_pps;
  double legacy_pps_average;
  double block_chance_percent;
  bool has_block_chance;
  bool warming_up;
  bool new_target;
  std::uint64_t target_round;
  std::uint64_t errors;
  gapminer::console::SubmissionSnapshot submission;
};

void write_crt_common(const CrtDisplaySnapshot &display, bool detailed) {
  if (!detailed) {
    std::cout << get_time() << (display.pool_mode ? "POOL " : "SOLO ")
              << display.mode
              << " | S" << display.shift
              << " | target M" << display.network_target
              << (display.pool_mode
                      ? " | share M" + display.pool_share_target
                      : std::string())
              << " | search M" << display.search_merit
              << " | PRP " << format_compact_rate(display.prp_per_second)
              << "/s | intervals "
              << format_compact_rate(display.intervals_per_second)
              << "/s | legacy " << format_compact_rate(display.legacy_pps)
              << " PPS";
    write_result_counts(display.submission, display.errors, true,
                        display.pool_mode);
    if (display.pool_mode)
      std::cout << " | pool " << display.pool_endpoint
                << ' ' << (display.pool_connected ? "connected" : "offline")
                << '/' << (display.pool_authorized ? "authorized" : "waiting")
                << " job " << display.pool_job_age_seconds << 's';
    std::cout << " | " << format_elapsed(display.elapsed_seconds);
    write_new_target(display.new_target);
    std::cout << " | [I]";
    return;
  }

  std::ostringstream title;
  title << (display.pool_mode ? "POOL" : "SOLO") << " | " << display.mode
        << " | shift " << display.shift
        << " | target M" << display.network_target
        << " | search M" << display.search_merit
        << " | detailed | elapsed "
        << format_elapsed(display.elapsed_seconds) << " | [I] panel";
  gapminer::console::write_title(title.str());

  if (display.warming_up) {
    gapminer::console::set_tone(gapminer::console::Tone::kMuted);
    std::cout << "STATUS | Pipeline warming up; no completed interval yet"
              << std::endl;
    gapminer::console::reset_tone();
  }
  std::cout << "  REAL | PRP " << format_rate(display.prp_per_second)
            << "/s (average " << format_rate(display.prp_average)
            << "/s) | Intervals "
            << format_rate(display.intervals_per_second)
            << "/s (average " << format_rate(display.intervals_average)
            << "/s)" << std::endl;
  std::cout << " MODEL | Legacy PPS " << format_rate(display.legacy_pps)
            << " (average " << format_rate(display.legacy_pps_average)
            << ")" << std::endl;
  std::cout << "  WORK | Target M" << display.network_target
            << " | Round " << display.target_round
            << " | Target age " << display.target_age_seconds << "s";
  if (display.has_block_chance)
    std::cout << (display.pool_mode ? " | Share chance " : " | Run chance ")
              << std::fixed << std::setprecision(3)
              << display.block_chance_percent << "%";
  write_new_target(display.new_target);
  std::cout << std::endl;
  if (display.pool_mode) {
    std::cout << "  POOL | " << display.pool_endpoint
              << " | Connected " << (display.pool_connected ? "YES" : "NO")
              << " | Authorized "
              << (display.pool_authorized ? "YES" : "NO")
              << " | Job age " << display.pool_job_age_seconds << "s"
              << " | Share target M" << display.pool_share_target
              << " | Pending " << display.pool_pending_shares << std::endl;
  }
  write_result_counts(display.submission, display.errors, false,
                      display.pool_mode);
}

void write_crt_panel(
    gapminer::console::InteractivePanel *panel,
    const CrtDisplaySnapshot &display,
    const std::string &journal_path,
    const std::string &pipeline,
    const std::string &quality) {
  gapminer::console::PanelLiveView live;
  live.pool_mode = display.pool_mode;
  live.mode = display.mode;
  live.shift = std::to_string(display.shift);
  live.target = display.network_target;
  live.search_merit = display.search_merit;
  live.elapsed = format_elapsed(display.elapsed_seconds);
  live.prp_rate = format_rate(display.prp_per_second);
  live.interval_rate = format_rate(display.intervals_per_second);
  live.legacy_pps = format_rate(display.legacy_pps);
  live.pipeline = pipeline;
  live.quality = quality;
  live.pool_endpoint = display.pool_endpoint;
  live.pool_connected = display.pool_connected;
  live.pool_authorized = display.pool_authorized;
  live.pool_job_age_seconds = display.pool_job_age_seconds;
  live.pool_share_target = display.pool_share_target;
  live.pool_pending_shares = display.pool_pending_shares;
  live.submission = display.submission;
  live.share_history = gapminer::console::share_history_snapshot();
  live.errors = display.errors;
  panel->render(live, journal_path);
}

#ifdef GAPMINER_GPU_HOST
std::wstring gpu_plugin_path(const char *program_path) {
  std::string executable =
      program_path != NULL ? std::string(program_path) : std::string();
#if defined(__linux__)
  // Resolve the running host itself, also when invoked through PATH or a
  // symlink from another working directory. Never search for a plugin by name.
  char *self = realpath("/proc/self/exe", NULL);
  if (self != NULL) {
    executable = self;
    free(self);
  }
#endif
  const std::string::size_type slash = executable.find_last_of("\\/");
  const std::string directory = slash == std::string::npos
      ? std::string() : executable.substr(0u, slash + 1u);
#if defined(_WIN32)
  return std::wstring(directory.begin(), directory.end()) +
      L"gapminer-cuda.dll";
#else
  return std::wstring_convert<std::codecvt_utf8<wchar_t> >().from_bytes(directory) +
      L"gapminer-cuda.so";
#endif
}

bool valid_gpu_uuid(const std::string &value) {
  if (value.size() != 40u || value.compare(0u, 4u, "GPU-") != 0)
    return false;
  for (std::size_t index = 4u; index < value.size(); ++index) {
    const bool hyphen = index == 12u || index == 17u ||
                        index == 22u || index == 27u;
    const char character = value[index];
    const bool hexadecimal =
        (character >= '0' && character <= '9') ||
        (character >= 'a' && character <= 'f') ||
        (character >= 'A' && character <= 'F');
    if ((hyphen && character != '-') || (!hyphen && !hexadecimal))
      return false;
  }
  return true;
}

bool parse_gpu_ordinal(const std::string &value,
                          uint32_t *ordinal,
                          std::string *error) {
  if (ordinal == NULL || value.empty()) {
    if (error != NULL)
      *error = "GPU ordinal is empty";
    return false;
  }
  uint64_t parsed = 0u;
  for (std::size_t index = 0u; index < value.size(); ++index) {
    const char character = value[index];
    if (character < '0' || character > '9') {
      if (error != NULL)
        *error = "GPU ordinal must be an unsigned decimal integer";
      return false;
    }
    const uint32_t digit = static_cast<uint32_t>(character - '0');
    if (parsed >
        (static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - digit) /
            10u) {
      if (error != NULL)
        *error = "GPU ordinal is out of range";
      return false;
    }
    parsed = parsed * 10u + digit;
  }
  *ordinal = static_cast<uint32_t>(parsed);
  return true;
}

bool bind_cuda_visible_uuid(const std::string &uuid,
                               std::string *error) {
  if (!valid_gpu_uuid(uuid)) {
    if (error != NULL)
      *error = "GPU UUID must be a full NVIDIA UUID in GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx form";
    return false;
  }
  const char *existing = getenv("CUDA_VISIBLE_DEVICES");
  if (existing != NULL && existing[0] != '\0' && uuid != existing) {
    if (error != NULL)
      *error = "CUDA_VISIBLE_DEVICES is already bound to a different value";
    return false;
  }
#ifdef WINDOWS
  if (_putenv_s("CUDA_VISIBLE_DEVICES", uuid.c_str()) != 0) {
    if (error != NULL)
      *error = "could not bind CUDA_VISIBLE_DEVICES to requested UUID";
    return false;
  }
#else
  if (setenv("CUDA_VISIBLE_DEVICES", uuid.c_str(), 1) != 0) {
    if (error != NULL)
      *error = "could not bind CUDA_VISIBLE_DEVICES to requested UUID";
    return false;
  }
#endif
  return true;
}
#endif

} // namespace

/* the miner */
static Miner *miner;

#ifndef WINDOWS
/**
 * signal handler to exit program softly
 */
void soft_shutdown(int signum) {

  log_str("soft_shutdown", LOG_D);
  (void) signum;

  const sig_atomic_t count = ++shutdown_count;
  shutdown_requested = 1;
  running = false;
  waiting = true;

  if (count >= 3) {
    const char msg[] = "\nforced shutdown\n";
    write(STDERR_FILENO, msg, sizeof(msg) - 1);
    _exit(128 + signum);
  }
}

/* init signal handler */
void init_signal() {

  log_str("init_signal", LOG_D);

  /* set signal handler for soft shutdown */
  struct sigaction action;
  memset(&action, 0, sizeof(struct sigaction));

  action.sa_handler = soft_shutdown;
  sigaction(SIGINT,  &action, NULL);
  sigaction(SIGTERM, &action, NULL);
  sigaction(SIGALRM, &action, NULL);

  /* continue mining if terminal lost connection */
  action.sa_handler = SIG_IGN;
  sigaction(SIGHUP,  &action, NULL);
  sigaction(SIGPIPE, &action, NULL); 
  sigaction(SIGQUIT, &action, NULL);
}
#endif

/* periodically look if new work is available */
void *getwork_thread(void *arg) {

  log_str("getwork_thread started", LOG_D);
  Miner *miner = (Miner *) arg;
  Opts  *opts  = Opts::get_instance();

  if (opts->has_extra_vb()) {
    extra_verbose_log(get_time() + "Getwork thread started");
  }
  

  Rpc *rpc            = Rpc::get_instance();
  BlockHeader *header = rpc->getwork();

  while (header == NULL) {
    waiting = true;
    pthread_mutex_lock(&io_mutex);
    cout << get_time() << "waiting for server ..." << endl;
    pthread_mutex_unlock(&io_mutex);
    sleep(5);

    if (!running) return NULL;
    header = rpc->getwork();
    waiting = false;
  }

  pthread_mutex_lock(&io_mutex);
  cout.precision(7);
  cout << get_time() << "Got new target: ";
  cout << fixed << (((double) header->target) / TWO_POW48) << " @ ";
  cout << fixed << (((double) header->difficulty) / TWO_POW48) << endl;
  pthread_mutex_unlock(&io_mutex);

  bool longpoll = rpc->has_long_poll();

  if (!g_runtime_config)
    return NULL;
  const uint16_t shift = g_runtime_config->shift;
  header->shift  = shift;
  

  /* start mining */
  miner->start(header);

  /* 5 seconds default. Private GBT tests can shorten the stale-template window. */
  unsigned int sec = (opts->has_pull() ? atoll(opts->get_pull().c_str()) : 5);
  const char *private_pull = getenv("GAPMINER_PRIVATE_PULL_INTERVAL");
  if (GbtWorkBridge::enabled() && private_pull != NULL) {
    char *end = NULL;
    const unsigned long configured = strtoul(private_pull, &end, 10);
    if (end != private_pull && *end == '\0' && configured >= 1 &&
        configured <= 5)
      sec = static_cast<unsigned int>(configured);
  }
  time_t work_time = time(NULL);

  PoWUtils pow_utils;

  while (running) {
    if (!longpoll)
      sleep(sec);

    BlockHeader *new_header = rpc->getwork(longpoll);

    while (new_header == NULL) {
      waiting = true;

      pthread_mutex_lock(&io_mutex);
      cout << get_time() << "waiting for server ..." << endl;
      pthread_mutex_unlock(&io_mutex);

      sleep(sec);

      if (!running) return NULL;
      new_header = rpc->getwork();
      waiting = false;
    }
  
    new_header->shift = shift;

    const bool same_height = header->equal_block_height(new_header);
    const bool same_template = header->equal(new_header);

    if (!same_height ||
        time(NULL) >= work_time + 180) {

      miner->update_header(new_header);

      delete header;
      header = new_header;
      time(&work_time);

      if (!opts->has_quiet()) {
        pthread_mutex_lock(&io_mutex);
        cout.precision(7);
        cout << get_time() << "Got new target: ";
        cout << fixed << (((double) header->target) / TWO_POW48) << " @ ";
        cout << fixed << (((double) header->difficulty) / TWO_POW48) << endl;
        pthread_mutex_unlock(&io_mutex);
      }
    } else {
      delete new_header;
    }
  }

  log_str("getwork_thread stopped", LOG_D);
  return NULL;
}

int main(int argc, char *argv[]) {

  log_str("gapminer started", LOG_D);
  Opts *opts = Opts::get_instance(argc, argv);
  log_str("args parsed", LOG_D);

  if (opts->has_license()) {
    cout << "    GapMiner is a standalone Gapcoin (GAP) CPU rpc miner                 " << endl;
    cout << "                                                                         " << endl;
    cout << "    Copyright (C)  2014  The Gapcoin developers  <info@gapcoin.org>      " << endl;
    cout << "                                                                         " << endl;
    cout << "    This program is free software: you can redistribute it and/or modify " << endl;
    cout << "    it under the terms of the GNU General Public License as published by " << endl;
    cout << "    the Free Software Foundation, either version 3 of the License, or    " << endl;
    cout << "    (at your option) any later version.                                  " << endl;
    cout << "                                                                         " << endl;
    cout << "    This program is distributed in the hope that it will be useful,      " << endl;
    cout << "    but WITHOUT ANY WARRANTY; without even the implied warranty of       " << endl;
    cout << "    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the        " << endl;
    cout << "    GNU General Public License for more details.                         " << endl;
    cout << "                                                                         " << endl;
    cout << "    You should have received a copy of the GNU General Public License    " << endl;
    cout << "    along with this program.  If not, see <http://www.gnu.org/licenses/>." << endl;
    exit(EXIT_SUCCESS);
  }

#ifdef GAPMINER_GPU_HOST
  if (opts->has_gpu_probe()) {
    if (!opts->has_mode() || opts->get_mode() != "gpu") {
      cerr << "--gpu-probe requires --mode gpu" << endl;
      return EXIT_FAILURE;
    }
    if (!opts->has_gpu_uuid()) {
      cerr << "--gpu-probe requires --gpu-uuid GPU-... for single-device isolation" << endl;
      return EXIT_FAILURE;
    }
    uint32_t probe_ordinal = 0u;
    std::string error;
    if ((opts->has_gpu_dev() &&
         !parse_gpu_ordinal(opts->get_gpu_dev(), &probe_ordinal, &error)) ||
        probe_ordinal != 0u) {
      cerr << "--gpu-probe requires --gpu-dev 0 after UUID masking" << endl;
      return EXIT_FAILURE;
    }
    const std::string probe_uuid = opts->get_gpu_uuid();
    if (!bind_cuda_visible_uuid(probe_uuid, &error)) {
      cerr << "GPU probe isolation error: " << error << endl;
      return EXIT_FAILURE;
    }
    gapminer::gpu::integration::GpuProbeResult probe;
    if (!gapminer::gpu::integration::GpuMiningAdapter::probe(
            gpu_plugin_path(argv[0]), probe_uuid, &probe, &error)) {
      cerr << "GPU probe failed: " << error << endl;
      return EXIT_FAILURE;
    }
    cout << "GPU PROBE | UUID " << probe.device_uuid
         << " | Name " << probe.device_name
         << " | CUDA ordinal " << probe.cuda_ordinal
         << " | Plugin " << probe.plugin_name
         << " | Build " << probe.plugin_build
         << " | No RPC/template/job executed" << endl;
    return EXIT_SUCCESS;
  }
#endif

  const MiningConfig runtime_config = MiningConfig::resolve(opts, argv[0]);
  g_runtime_config = &runtime_config;

  MiningRunIdentity journal_run_identity;
  journal_run_identity.mode = runtime_config.uses_crt()
      ? (runtime_config.uses_gpu() ? "GPU_CRT" : "CPU_CRT")
      : (runtime_config.uses_gpu() ? "GPU" : "CPU");
  journal_run_identity.shift = runtime_config.shift;
  if (runtime_config.uses_crt())
    journal_run_identity.crt_geometry =
        load_crt_geometry_identity(runtime_config.crt_file);
  if (!ResultJournal::instance().bind_run_identity(journal_run_identity))
    cerr << "RESULT-JOURNAL ERROR: run identity was not durably bound" << endl;

#ifndef CPU_ONLY
  if (opts->has_benchmark() &&
      runtime_config.uses_gpu() && !runtime_config.uses_crt()) {
    unsigned dev_id = (opts->has_gpu_dev() ? atoi(opts->get_gpu_dev().c_str()) : 0);
    string platform = (opts->has_platform() ? string(opts->get_platform()) :
                      string("nvidia"));
    unsigned workItems = (opts->has_work_items() ? atoi(opts->get_work_items().c_str()) : 8192);

    // Debug: print parsed GPU/device/group options
    pthread_mutex_lock(&io_mutex);
    cout << get_time() << "DEBUG: has_gpu_dev=" << opts->has_gpu_dev();
    if (opts->has_gpu_dev()) cout << " gpu_dev=" << opts->get_gpu_dev();
    cout << " has_group_size=" << opts->has_group_size();
    if (opts->has_group_size()) cout << " group_size=" << opts->get_group_size();
    cout << endl;
    pthread_mutex_unlock(&io_mutex);

    if (opts->has_group_size()) {
      int gs = atoi(opts->get_group_size().c_str());
      if (gs > 0)
        GPUFermat::set_group_size(static_cast<unsigned>(gs));
    }

    GPUFermat *fermat = GPUFermat::get_instance(dev_id, platform.c_str(), workItems);
    fermat->benchmark();
    exit(EXIT_SUCCESS);
  }
#endif

#ifndef CPU_ONLY
  if (opts->use_cuda_comba())
    std::cout << "CUDA Comba: enabled" << std::endl;
#endif

  if (opts->has_calc_ctr() && 
      opts->has_ctr_primes() &&
      opts->has_ctr_merit() &&
      opts->has_ctr_file() &&
      !opts->has_ctr_evolution()) {

    sieve_t bits = 256;
    if (opts->has_ctr_bits())
      bits += atoi(opts->get_ctr_bits().c_str());

    sieve_t max_greedy = MAX_GREADY;

    if (opts->has_ctr_strength())
      max_greedy = atoi(opts->get_ctr_strength().c_str());

    BestChinese bc(atoi(opts->get_ctr_primes().c_str()),
                   atof(opts->get_ctr_merit().c_str()),
                   bits,
                   N_TEST,
                   max_greedy);

    bc.calc_best_residues(true);
    exit(EXIT_SUCCESS);
  }

  if (opts->has_calc_ctr() && 
      opts->has_ctr_primes() &&
      opts->has_ctr_merit() &&
      opts->has_ctr_file() &&
      opts->has_ctr_evolution() &&
      opts->has_ctr_n_ivs()) {
      
    sieve_t bits     = (opts->has_ctr_bits() ? 256 + atoi(opts->get_ctr_bits().c_str()) : 256);
    sieve_t n_primes = atoi(opts->get_ctr_primes().c_str());
    double  merit    = atof(opts->get_ctr_merit().c_str());
    sieve_t fixed_len = (opts->has_ctr_fixed() ? atoi(opts->get_ctr_fixed().c_str()) : 10);
    sieve_t n_ivs    = atoi(opts->get_ctr_n_ivs().c_str());
    double  range    = (opts->has_ctr_range() ? atof(opts->get_ctr_range().c_str()) : 0);
    sieve_t n_threads = (opts->has_threads() ? atoi(opts->get_threads().c_str()) : 1);

    start_chinese_evolution(n_primes, merit, fixed_len, n_ivs, n_threads, range, bits);
    exit(EXIT_SUCCESS);
  }


  if (opts->has_help()  ||
      !opts->has_host() ||
      !opts->has_port() ||
      !opts->has_user() ||
      !opts->has_pass()) {
    
    cout << opts->get_help();
    exit(EXIT_FAILURE);
  }

#ifndef CPU_ONLY
  if (opts->has_benchmark() &&
      runtime_config.uses_gpu() && !runtime_config.uses_crt()) {
    if (opts->has_shift()) {
      const uint64_t benchmark_shift =
          std::strtoull(opts->get_shift().c_str(), NULL, 10);
      if (benchmark_shift < 14ull || benchmark_shift > 1024ull) {
        cerr << "Shift out of range for gpu benchmark: "
             << benchmark_shift << " (expects [14, 1024])." << endl;
        exit(EXIT_FAILURE);
      }
    }
  }
#endif

#ifndef WINDOWS
  init_signal();
#endif



  const bool use_gpu_mode = runtime_config.uses_gpu();
  const bool use_gpu_crt_mode =
      use_gpu_mode && runtime_config.uses_crt();

  uint32_t selected_gpu_ordinal = 0u;
#ifdef GAPMINER_GPU_HOST
  if (use_gpu_mode) {
    std::string gpu_option_error;
    if (opts->has_gpu_dev() &&
        !parse_gpu_ordinal(opts->get_gpu_dev(),
                              &selected_gpu_ordinal,
                              &gpu_option_error)) {
      cerr << "GPU configuration error: " << gpu_option_error << endl;
      return EXIT_FAILURE;
    }
    if (opts->has_gpu_uuid()) {
      if (selected_gpu_ordinal != 0u) {
        cerr << "--gpu-dev must be 0 when --gpu-uuid masks CUDA visibility" << endl;
        return EXIT_FAILURE;
      }
      if (!bind_cuda_visible_uuid(opts->get_gpu_uuid(), &gpu_option_error)) {
        cerr << "GPU configuration error: " << gpu_option_error << endl;
        return EXIT_FAILURE;
      }
    }
  }
#endif

  /* 1 thread default */
  int n_threads = runtime_config.threads;

  /* default 25 sec timeout */
  int timeout = (opts->has_timeout() ? atoi(opts->get_timeout().c_str()) : 25);
  const uint16_t shift = runtime_config.shift;

  /* 10 seconds default */
  unsigned int sec = (opts->has_stats() ? atoll(opts->get_stats().c_str()) : 5);

  string host = opts->get_host();
  string port = opts->get_port();
  string user = opts->get_user();
  string pass = opts->get_pass();

  string http = (opts->get_host().find("http://") == 0) ? string("") : 
                                                          string("http://");

  if (!opts->has_stratum()) {
    Rpc::init_curl(user + string(":") + pass, 
                  http + host + string(":") + port, 
                  timeout);
  }

  uint64_t sieve_size = runtime_config.sieve_size;
  uint64_t primes = runtime_config.sieve_primes;

#ifndef CPU_ONLY
  if (use_gpu_mode && !use_gpu_crt_mode) {

    sieve_size = (opts->has_sievesize() ? 
                  atoll(opts->get_sievesize().c_str()) :
                  12000000); 
 
    primes     = (opts->has_primes() ? 
                 atoll(opts->get_primes().c_str()) :
                 3000000);

    unsigned dev_id = (opts->has_gpu_dev() ? atoi(opts->get_gpu_dev().c_str()) : 0);
    string platform =
        opts->has_platform() ? string(opts->get_platform()) : string("nvidia");
    unsigned workItems = (opts->has_work_items() ? atoi(opts->get_work_items().c_str()) : 8192);

    GPUFermat *fermat =
        GPUFermat::get_instance(dev_id, platform.c_str(), workItems);

    if (opts->has_extra_vb() || opts->has_dump_config()) {
      std::ostringstream cfg;
      cfg << get_time() << "Config: threads=" << n_threads
          << " stats=" << sec
          << " shift=" << shift
          << " sieve_size=" << sieve_size
          << " sieve_primes=" << primes
          << " rpc_mode=" << (opts->has_rpc_mode() ? opts->get_rpc_mode() : "auto")
          << " coinbase_script_override=" << (opts->has_coinbase_script_hex() ? "set" : "unset")
          << " mode=gpu"
          << " platform=" << platform
          << " gpu_dev=" << dev_id
          << " work_items=" << workItems
          << " num_gpu_tests=" << (opts->has_n_tests() ? opts->get_n_tests() : "")
          << " queue_size=" << (opts->has_queue_size() ? opts->get_queue_size() : "")
          << " cuda_comba=" << (opts->use_cuda_comba() ? "on" : "off")
          << " cuda_comba_soa=" << (opts->use_comba_soa() ? "on" : "off")
          << " cuda_sieve_proto=" << (opts->use_cuda_sieve_proto() ? "on" : "off")
          << " bitmap_pool_buffers=" << (opts->has_bitmap_pool_buffers() ? opts->get_bitmap_pool_buffers() : "")
          << " snapshot_pool_buffers=" << (opts->has_snapshot_pool_buffers() ? opts->get_snapshot_pool_buffers() : "")
          << " gpu_launch_divisor=" << (opts->has_gpu_launch_divisor() ? opts->get_gpu_launch_divisor() : "")
          << " gpu_launch_wait_ms=" << (opts->has_gpu_launch_wait_ms() ? opts->get_gpu_launch_wait_ms() : "")
          << " gpu_low_latency_launch=" << (opts->use_gpu_low_latency_launch() ? "on" : "off");
#ifdef USE_CUDA_BACKEND
      if (fermat) {
        cfg << " cuda_block=" << fermat->get_block_size()
            << " cuda_streams=" << fermat->get_stream_count()
            << " cuda_elements=" << fermat->get_elements_num();
    std::string at = fermat->get_autotune_choice();
    if (!at.empty())
      cfg << " autotune='" << at << "'";
      }
#endif
      if (opts->has_extra_vb()) {
        extra_verbose_log(cfg.str());
      } else {
        pthread_mutex_lock(&io_mutex);
        cout << cfg.str() << endl;
        pthread_mutex_unlock(&io_mutex);
      }
    }
  }
#endif

  if ((opts->has_extra_vb() || opts->has_dump_config()) && !use_gpu_mode) {
    std::ostringstream cfg;
    cfg << get_time() << "Config: threads=" << n_threads
        << " stats=" << sec
        << " shift=" << shift
        << " sieve_size=" << sieve_size
        << " sieve_primes=" << primes
      << " rpc_mode=" << (opts->has_rpc_mode() ? opts->get_rpc_mode() : "auto")
      << " coinbase_script_override=" << (opts->has_coinbase_script_hex() ? "set" : "unset")
        << " mode=cpu";
    if (opts->has_extra_vb()) {
      extra_verbose_log(cfg.str());
    } else {
      pthread_mutex_lock(&io_mutex);
      cout << cfg.str() << endl;
      pthread_mutex_unlock(&io_mutex);
    }
  }
 

  miner = new Miner(sieve_size,
                    primes,
                    n_threads,
                    runtime_config.uses_gpu(),
                    runtime_config.uses_crt(),
                    runtime_config.fermat_threads,
                    runtime_config.crt_file,
#ifdef GAPMINER_GPU_HOST
                    runtime_config.uses_gpu()
                        ? gpu_plugin_path(argv[0]) : std::wstring(),
                    selected_gpu_ordinal,
                    runtime_config.crt_batch_rows,
                    runtime_config.scientific_search_target_q48);
#else
                    std::wstring(),
                    0u,
                    32u,
                    runtime_config.scientific_search_target_q48);
#endif
  pthread_t thread;
  /* Monotone process-local mining session clock; target changes never reset it. */
  const std::chrono::steady_clock::time_point run_started =
      std::chrono::steady_clock::now();

  if (opts->has_stratum()) {
    Stratum::get_instance(&host, &port, &user, &pass, shift, miner);
  } else {
    pthread_create(&thread, NULL, getwork_thread, (void *) miner);
  }

  
  /* print status information while mining */
    struct RateSample {
      double pps;
      double tests;
      double gaps;
    };
    std::deque<RateSample> rate_samples;
    const size_t max_samples = std::max<size_t>(1u, (300u + sec - 1u) / sec);
    const size_t avg60_samples = std::max<size_t>(1u, (60u + sec - 1u) / sec);
    const size_t avg300_samples = max_samples;

#ifdef GAPMINER_GPU_HOST
    double gpu_last_base2_per_second = 0.0;
    double gpu_last_positive_per_second = 0.0;
    double gpu_last_ranges_per_second = 0.0;
    double gpu_last_positions_per_second = 0.0;
    double gpu_last_candidates_per_second = 0.0;
    uint64_t gpu_base_base2 = 0u;
    uint64_t gpu_base_positive = 0u;
    uint64_t gpu_base_ranges = 0u;
    time_t gpu_active_start_ts = 0;
    uint64_t gpu_display_base2 = 0u;
    uint64_t gpu_display_positive = 0u;
    uint64_t gpu_display_ranges = 0u;
    uint64_t gpu_display_positions = 0u;
    uint64_t gpu_display_candidates = 0u;
    time_t gpu_display_sample_ts = 0;
    uint64_t gpu_last_reported_errors = 0u;
#endif

  /* open CSV file for stats logging if requested */
  FILE *stats_csv_file = NULL;
  if (opts->has_stats_csv()) {
    stats_csv_file = fopen("stats.csv", "a");
    if (stats_csv_file) {
      /* check if file is empty to write header */
      fseek(stats_csv_file, 0, SEEK_END);
      if (ftell(stats_csv_file) == 0) {
        if (use_gpu_crt_mode) {
          fprintf(stats_csv_file,
                  "timestamp,base2_positive_last_s,base2_positive_run_avg_s,"
                  "base2_prp_last_s,base2_prp_run_avg_s,crt_ranges_last_s,"
                  "crt_ranges_run_avg_s,legacy_pps_last_s,"
                  "legacy_pps_run_avg_s,base2_prp_total,crt_ranges_total,"
                  "host_pow_attempts,target_eligible,screened_offsets,"
                  "materialized_plans,empty_rows_observed,"
                  "empty_rows_forwarded_to_pow,gpu_filter_starts,"
                  "gpu_filter_blockers,"
                  "gmp630_exact_batches,gmp630_raw_fallback_batches,"
                  "queue_depth,queue_peak,host_backlog,host_backlog_peak,"
                  "executor_busy_ns,idle_host_backpressure_ns,"
                  "idle_submission_gap_ns,worker_errors,hits_dispatched\n");
        } else {
          fprintf(stats_csv_file, "timestamp,pps,pps_avg,tests,tests_avg,gaps,gaps_avg,pps_avg60,tests_avg60,gaps_avg60,pps_avg300,tests_avg300,gaps_avg300\n");
        }
        fflush(stats_csv_file);
      }
    }
  }

  PoWUtils pow_utils;
  const bool detailed_display = opts->has_extra_vb();
  const std::string configured_search_merit =
      runtime_config.scientific_search_target_override
          ? format_merit(runtime_config.scientific_search_target_q48)
          : std::string();
  gapminer::console::InteractivePanel interactive_panel;
  const std::string result_journal_path = ResultJournal::instance().path();
  uint64_t last_target_difficulty = 0;
  uint64_t last_work_signature = 0;
  time_t target_start_ts = time(NULL);
  uint64_t target_round = 0;
  bool target_is_new = false;

  while (running) {
    sleep(sec);

    static bool shutdown_handled = false;
    if (shutdown_requested && !shutdown_handled) {
      shutdown_handled = true;
      pthread_mutex_lock(&io_mutex);
      if (shutdown_count <= 1)
        cout << get_time() << "shutdown.." << endl;
      else
        cout << get_time() << "I'm on it, just wait! (press again to kill)" << endl;
      pthread_mutex_unlock(&io_mutex);
      if (miner)
        miner->stop();
    }

    if (!opts->has_quiet() && !waiting) {
      pthread_mutex_lock(&io_mutex);
      /*
       * Key handling may clear/redraw the Win32 console.  Keep it inside the
       * same output critical section as every status block so a submission
       * message cannot race the screen-buffer API while [I] is toggled.
       */
      const bool panel_state_changed = interactive_panel.poll();
      if (panel_state_changed && !interactive_panel.active())
        interactive_panel.clear_display();
      const uint64_t target_difficulty = miner->get_target_difficulty();
      const uint64_t work_signature = miner->get_work_signature();
      const time_t now_ts = time(NULL);
      const uint64_t run_elapsed_seconds = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::seconds>(
              std::chrono::steady_clock::now() - run_started).count());
      target_is_new = false;
        if (target_difficulty > 0 &&
          (target_difficulty != last_target_difficulty ||
           (work_signature != 0 && work_signature != last_work_signature))) {
        last_target_difficulty = target_difficulty;
        last_work_signature = work_signature;
        target_start_ts = now_ts;
        target_round++;
        target_is_new = true;
      }
      const uint64_t target_age_sec = (target_difficulty > 0)
                                      ? static_cast<uint64_t>(now_ts - target_start_ts)
                                      : 0u;
      const bool pool_profile = opts->has_stratum();
      const StratumTelemetrySnapshot pool = pool_profile
          ? Stratum::telemetry_snapshot() : StratumTelemetrySnapshot();
      const uint64_t network_target_difficulty =
          pool_profile && pool.network_target_fixed > 0u
              ? pool.network_target_fixed : target_difficulty;
      const uint64_t share_target_difficulty =
          pool_profile && pool.share_target_fixed > 0u
              ? pool.share_target_fixed : target_difficulty;

      if (!use_gpu_mode && runtime_config.uses_crt() &&
          miner->get_crt_status() < 100.0) {
        cout << get_time() << "init CRT [" << miner->get_crt_status() << " %]" << endl;
      } else {
#if defined(WINDOWS) || defined(GAPMINER_GPU_HOST)
#ifdef GAPMINER_GPU_HOST
        if (use_gpu_crt_mode) {
          const gapminer::gpu::miner::GpuMiningEngineSnapshot gpu =
              miner->gpu_crt_snapshot();
          const gapminer::gpu::miner::GpuPhysicalDeviceMetrics &physical =
              gpu.physical_metrics.total;
          const gapminer::gpu::miner::GpuPhysicalCounterValues &total =
              physical.cumulative;
          const gapminer::gpu::miner::GpuPhysicalRates &rates =
              physical.rates;

          const bool display_counters_monotone =
              total.physical_base2_prp_tests >= gpu_display_base2 &&
              total.base2_positive >= gpu_display_positive &&
              total.crt_ranges_completed >= gpu_display_ranges &&
              total.sieve_positions_tested >= gpu_display_positions &&
              total.candidate_records_emitted >= gpu_display_candidates;
          if (gpu_display_sample_ts != 0 &&
              now_ts > gpu_display_sample_ts &&
              display_counters_monotone) {
            const double display_seconds =
                static_cast<double>(now_ts - gpu_display_sample_ts);
            gpu_last_base2_per_second =
                static_cast<double>(total.physical_base2_prp_tests -
                                    gpu_display_base2) / display_seconds;
            gpu_last_positive_per_second =
                static_cast<double>(total.base2_positive -
                                    gpu_display_positive) / display_seconds;
            gpu_last_ranges_per_second =
                static_cast<double>(total.crt_ranges_completed -
                                    gpu_display_ranges) / display_seconds;
            gpu_last_positions_per_second =
                static_cast<double>(total.sieve_positions_tested -
                                    gpu_display_positions) / display_seconds;
            gpu_last_candidates_per_second =
                static_cast<double>(total.candidate_records_emitted -
                                    gpu_display_candidates) / display_seconds;
          } else {
            gpu_last_base2_per_second =
                rates.physical_base2_prp_tests_per_second;
            gpu_last_positive_per_second = rates.base2_positive_per_second;
            gpu_last_ranges_per_second =
                rates.crt_ranges_completed_per_second;
            gpu_last_positions_per_second =
                rates.sieve_positions_tested_per_second;
            gpu_last_candidates_per_second =
                rates.candidate_records_emitted_per_second;
          }
          gpu_display_base2 = total.physical_base2_prp_tests;
          gpu_display_positive = total.base2_positive;
          gpu_display_ranges = total.crt_ranges_completed;
          gpu_display_positions = total.sieve_positions_tested;
          gpu_display_candidates = total.candidate_records_emitted;
          gpu_display_sample_ts = now_ts;

          if (gpu_active_start_ts == 0 &&
              (gpu_last_base2_per_second > 0.0 || total.jobs > 0u)) {
            gpu_active_start_ts = now_ts;
            gpu_base_base2 = total.physical_base2_prp_tests;
            gpu_base_positive = total.base2_positive;
            gpu_base_ranges = total.crt_ranges_completed;
          }
          const uint64_t active_seconds = gpu_active_start_ts == 0
              ? 0u : (std::max<uint64_t>)(
                    1u, static_cast<uint64_t>(now_ts - gpu_active_start_ts));
          double base2_average = active_seconds == 0u ? 0.0 :
              static_cast<double>(total.physical_base2_prp_tests -
                                  gpu_base_base2) / active_seconds;
          double positive_average = active_seconds == 0u ? 0.0 :
              static_cast<double>(total.base2_positive -
                                  gpu_base_positive) / active_seconds;
          double ranges_average = active_seconds == 0u ? 0.0 :
              static_cast<double>(total.crt_ranges_completed -
                                  gpu_base_ranges) / active_seconds;
          /* The first completed batch establishes the counter baseline. */
          if (base2_average == 0.0)
            base2_average = gpu_last_base2_per_second;
          if (positive_average == 0.0)
            positive_average = gpu_last_positive_per_second;
          if (ranges_average == 0.0)
            ranges_average = gpu_last_ranges_per_second;
          const double legacy_pps_per_interval =
              miner->gpu_crt_legacy_pps_per_interval();
          const double legacy_pps_last =
              gpu_last_ranges_per_second * legacy_pps_per_interval;
          const double legacy_pps_average =
              ranges_average * legacy_pps_per_interval;

          const gapminer::gpu::miner::GpuMinerDeviceState *device =
              gpu.devices.empty() ? NULL : &gpu.devices.front();
          const uint64_t elapsed = run_elapsed_seconds;
          CrtDisplaySnapshot display;
          display.pool_mode = pool_profile;
          display.pool_endpoint = pool_profile
              ? pool.server + ":" + pool.port : std::string();
          display.pool_connected = pool.connected;
          display.pool_authorized = pool.authorized;
          display.pool_job_age_seconds = pool.job_age_seconds;
          display.pool_share_target = format_merit(share_target_difficulty);
          display.pool_pending_shares = pool.pending_shares;
          display.mode = "GPU-CRT";
          display.shift = shift;
          display.network_target = format_merit(network_target_difficulty);
          display.search_merit = configured_search_merit.empty()
              ? display.network_target : configured_search_merit;
          display.elapsed_seconds = elapsed;
          display.target_age_seconds = target_age_sec;
          display.prp_per_second = gpu_last_base2_per_second;
          display.prp_average = base2_average;
          display.intervals_per_second = gpu_last_ranges_per_second;
          display.intervals_average = ranges_average;
          display.legacy_pps = legacy_pps_last;
          display.legacy_pps_average = legacy_pps_average;
          display.block_chance_percent = 0.0;
          display.has_block_chance = false;
          display.warming_up = total.jobs == 0u &&
              total.physical_base2_prp_tests == 0u;
          display.new_target = target_is_new;
          display.target_round = target_round;
           display.errors = total.backend_errors +
               (device == NULL ? 0u : device->worker_errors);
           if (display.errors > gpu_last_reported_errors) {
             cout << get_time()
                  << "GPU_CRT_FAIL errors=" << display.errors
                  << " jobs=" << total.jobs
                  << " backend_errors=" << total.backend_errors
                  << " worker_errors="
                  << (device == NULL ? 0u : device->worker_errors)
                  << " ranges=" << total.crt_ranges_completed
                  << " reason="
                  << (gpu.last_error.empty()
                          ? "unavailable"
                          : gpu.last_error)
                  << endl;
             gpu_last_reported_errors = display.errors;
           }
           display.submission = gapminer::console::submission_snapshot();
          MiningTelemetrySnapshot structured_telemetry;
          structured_telemetry.source = "gpu-crt";
          structured_telemetry.device_index = opts->has_gpu_dev()
              ? std::atoi(opts->get_gpu_dev().c_str()) : 0;
          structured_telemetry.physical_prp_per_second =
              gpu_last_base2_per_second;
          structured_telemetry.intervals_per_second =
              gpu_last_ranges_per_second;
          structured_telemetry.legacy_pps = legacy_pps_last;
          structured_telemetry.elapsed_seconds = run_elapsed_seconds;
          structured_telemetry.physical_prp_total =
              total.physical_base2_prp_tests;
          structured_telemetry.intervals_total = total.crt_ranges_completed;
          structured_telemetry.submitted = display.submission.submitted;
          structured_telemetry.accepted = display.submission.accepted;
          structured_telemetry.rejected = display.submission.rejected;
          structured_telemetry.stale = display.submission.stale;
          structured_telemetry.errors = display.errors;
          ResultJournal::instance().record_telemetry(structured_telemetry);
          std::ostringstream gpu_pipeline;
          gpu_pipeline << (device == NULL ? "GPU unavailable"
                                           : device->device.device_name)
                       << "; positions "
                       << format_rate(gpu_last_positions_per_second)
                       << "/s -> PRP "
                       << format_rate(gpu_last_base2_per_second)
                       << "/s -> PRP+ "
                       << format_rate(gpu_last_positive_per_second)
                       << "/s; queue "
                       << (device == NULL ? 0u
                                          : device->crt_executor_queue_depth)
                       << "/"
                       << (device == NULL ? 0u
                                          : device->crt_pipeline_capacity)
                       << ", host backlog "
                       << (device == NULL ? 0u
                                          : device->crt_host_backlog_batches);
          std::ostringstream gpu_quality;
          gpu_quality << "Host PoW "
                      << format_counter(gpu.physical_metrics.host_gate
                                            .host_pow_evaluation_attempts)
                      << (pool_profile ? "; share-target eligible "
                                       : "; network eligible ")
                      << format_counter(gpu.physical_metrics.host_gate
                                            .target_eligible_pow_pre_stale)
                      << "; exact hits dispatched "
                      << format_counter(device == NULL ? 0u
                                                       : device->hits_dispatched);
          if (interactive_panel.active()) {
            write_crt_panel(&interactive_panel, display, result_journal_path,
                            gpu_pipeline.str(), gpu_quality.str());
          } else {
            write_crt_common(display, detailed_display);
          }

          if (!interactive_panel.active() && detailed_display) {
            cout << "  FLOW | Positions "
                 << format_rate(gpu_last_positions_per_second)
                 << "/s -> PRP " << format_rate(gpu_last_base2_per_second)
                 << "/s -> PRP+ " << format_rate(gpu_last_positive_per_second)
                 << "/s -> candidates "
                 << format_rate(gpu_last_candidates_per_second)
                 << "/s" << endl;
            cout << "QUALITY | Host PoW "
                 << format_counter(
                      gpu.physical_metrics.host_gate.host_pow_evaluation_attempts)
                 << (pool_profile ? " | Share-target eligible "
                                  : " | Network eligible ")
                 << format_counter(
                      gpu.physical_metrics.host_gate
                          .target_eligible_pow_pre_stale)
                 << " | Hits dispatched "
                 << format_counter(device == NULL ? 0u
                                                  : device->hits_dispatched)
                 << endl;
            cout << "   CRT | Empty rows "
                 << format_counter(device == NULL ? 0u
                                                  : device->crt_empty_rows_observed)
                 << " | Forwarded to PoW "
                 << format_counter(
                      device == NULL ? 0u
                                     : device->crt_empty_rows_forwarded_to_pow)
                 << endl;
            cout << "  CUDA | Jobs " << format_counter(total.jobs)
                 << " | Completed intervals "
                 << format_counter(total.crt_ranges_completed)
                 << " | Result chunks "
                 << format_counter(total.result_chunks_emitted)
                 << endl;
            if (device != NULL) {
              cout << "DEVICE | " << device->device.device_name
                   << " | Queue " << device->crt_executor_queue_depth
                   << "/" << device->crt_pipeline_capacity
                   << " | Host backlog " << device->crt_host_backlog_batches
                   << " | Rounds " << format_counter(device->rounds_completed)
                   << endl;
            }
          }

          if (stats_csv_file) {
            fprintf(stats_csv_file,
                    "%ld,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,"
                    "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
                    "%llu,%llu,"
                    "%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu\n",
                    static_cast<long>(now_ts),
                    gpu_last_positive_per_second, positive_average,
                    gpu_last_base2_per_second, base2_average,
                    gpu_last_ranges_per_second, ranges_average,
                    legacy_pps_last, legacy_pps_average,
                    static_cast<unsigned long long>(
                        total.physical_base2_prp_tests),
                    static_cast<unsigned long long>(
                        total.crt_ranges_completed),
                    static_cast<unsigned long long>(
                        gpu.physical_metrics.host_gate
                            .host_pow_evaluation_attempts),
                    static_cast<unsigned long long>(
                        gpu.physical_metrics.host_gate
                            .target_eligible_pow_pre_stale),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_candidate_offsets_screened),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_candidate_plans_materialized),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_empty_rows_observed),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_empty_rows_forwarded_to_pow),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u : device->crt_gpu_filter_starts),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u : device->crt_gpu_filter_blockers),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_gmp630_exact_stream_batches),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_gmp630_raw_fallback_batches),
                    device == NULL ? 0u : device->crt_executor_queue_depth,
                    device == NULL ? 0u
                                   : device->crt_executor_queue_depth_peak,
                    device == NULL ? 0u : device->crt_host_backlog_batches,
                    device == NULL ? 0u
                                   : device->crt_host_backlog_batches_peak,
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_executor_busy_nanoseconds),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_executor_idle_host_backpressure_nanoseconds),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u
                                       : device->crt_executor_idle_submission_gap_nanoseconds),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u : device->worker_errors),
                    static_cast<unsigned long long>(
                        device == NULL ? 0u : device->hits_dispatched));
            fflush(stats_csv_file);
          }
        } else
#endif
        {
          const double legacy_pps = miner->primes_per_sec();
          const double legacy_pps_average = miner->avg_primes_per_sec();
          const double prp_per_second = miner->tests_per_second();
          const double prp_average = miner->avg_tests_per_second();
          const double intervals_per_second = miner->gaps_per_second();
          const double intervals_average = miner->avg_gaps_per_second();
          if (!use_gpu_mode && runtime_config.uses_crt()) {
            const double block_progress = miner->next_share_percent();
            const double block_prob =
                (1.0 - std::exp(-(block_progress / 100.0))) * 100.0;
            CrtDisplaySnapshot display;
            display.pool_mode = pool_profile;
            display.pool_endpoint = pool_profile
                ? pool.server + ":" + pool.port : std::string();
            display.pool_connected = pool.connected;
            display.pool_authorized = pool.authorized;
            display.pool_job_age_seconds = pool.job_age_seconds;
            display.pool_share_target = format_merit(share_target_difficulty);
            display.pool_pending_shares = pool.pending_shares;
            display.mode = "CPU-CRT";
            display.shift = shift;
            display.network_target = format_merit(network_target_difficulty);
            display.search_merit = configured_search_merit.empty()
                ? display.network_target : configured_search_merit;
            display.elapsed_seconds = run_elapsed_seconds;
            display.target_age_seconds = target_age_sec;
            display.prp_per_second = prp_per_second;
            display.prp_average = prp_average;
            display.intervals_per_second = intervals_per_second;
            display.intervals_average = intervals_average;
            display.legacy_pps = legacy_pps;
            display.legacy_pps_average = legacy_pps_average;
            display.block_chance_percent = block_prob;
            display.has_block_chance = true;
            display.warming_up = prp_per_second == 0.0 &&
                intervals_per_second == 0.0;
            display.new_target = target_is_new;
            display.target_round = target_round;
            display.errors = 0u;
            display.submission = gapminer::console::submission_snapshot();
            MiningTelemetrySnapshot structured_telemetry;
            structured_telemetry.source = "cpu-crt";
            structured_telemetry.physical_prp_per_second = prp_per_second;
            structured_telemetry.intervals_per_second = intervals_per_second;
            structured_telemetry.legacy_pps = legacy_pps;
            structured_telemetry.elapsed_seconds = run_elapsed_seconds;
            structured_telemetry.submitted = display.submission.submitted;
            structured_telemetry.accepted = display.submission.accepted;
            structured_telemetry.rejected = display.submission.rejected;
            structured_telemetry.stale = display.submission.stale;
            ResultJournal::instance().record_telemetry(structured_telemetry);
            std::ostringstream cpu_pipeline;
            cpu_pipeline << "Queue "
                         << format_counter(ChineseSieve::gaplist_size())
                         << "; PRP/interval " << fixed << setprecision(2)
                         << (intervals_per_second > 0.0
                                 ? prp_per_second / intervals_per_second
                                 : 0.0);
            std::ostringstream cpu_quality;
            cpu_quality << "Expected work " << fixed << setprecision(3)
                        << block_progress << "%; "
                        << (pool_profile ? "share chance " : "run chance ")
                        << block_prob
                        << "%; exact submissions "
                        << format_counter(display.submission.submitted);
            if (interactive_panel.active()) {
              write_crt_panel(&interactive_panel, display, result_journal_path,
                              cpu_pipeline.str(), cpu_quality.str());
            } else {
              write_crt_common(display, detailed_display);
            }
            if (!interactive_panel.active() && detailed_display) {
              cout << "  FLOW | Queue "
                   << format_counter(ChineseSieve::gaplist_size())
                   << " | Expected work " << fixed << setprecision(3)
                   << block_progress << "%" << endl;
              cout << (pool_profile
                           ? "QUALITY | Exact pool-share submissions "
                           : "QUALITY | Exact network submissions ")
                   << format_counter(display.submission.submitted)
                   << " | Observed run chance " << fixed << setprecision(3)
                   << block_prob << "%" << endl;
            }
          } else {
            cout << get_time() << (pool_profile ? "POOL CPU" : "SOLO CPU")
                 << " | S" << shift
                 << " | target M" << format_merit(network_target_difficulty);
            if (pool_profile)
              cout << " | share M" << format_merit(share_target_difficulty)
                   << " | " << (pool.connected ? "connected" : "offline")
                   << '/' << (pool.authorized ? "authorized" : "waiting")
                   << " job " << pool.job_age_seconds << 's';
            cout
                 << " | tests " << format_rate(prp_per_second) << "/s"
                 << " | gaps " << format_rate(intervals_per_second) << "/s"
                 << " | legacy " << format_rate(legacy_pps) << " PPS";
            write_result_counts(
                gapminer::console::submission_snapshot(), 0u, true,
                pool_profile);
            cout << " | " << format_elapsed(run_elapsed_seconds);
            write_new_target(target_is_new);
          }
        }
#else
        const double pps = miner->primes_per_sec();
        const double tests = miner->tests_per_second();
        const double gaps = miner->gaps_per_second();

        rate_samples.push_back({pps, tests, gaps});
        while (rate_samples.size() > max_samples)
          rate_samples.pop_front();

        auto compute_avg = [&](size_t window, double &pps_avg, double &tests_avg, double &gaps_avg) {
          const size_t count = std::min(window, rate_samples.size());
          if (count == 0) {
            pps_avg = tests_avg = gaps_avg = 0.0;
            return;
          }
          double pps_sum = 0.0;
          double tests_sum = 0.0;
          double gaps_sum = 0.0;
          for (size_t i = rate_samples.size() - count; i < rate_samples.size(); ++i) {
            pps_sum += rate_samples[i].pps;
            tests_sum += rate_samples[i].tests;
            gaps_sum += rate_samples[i].gaps;
          }
          pps_avg = pps_sum / static_cast<double>(count);
          tests_avg = tests_sum / static_cast<double>(count);
          gaps_avg = gaps_sum / static_cast<double>(count);
        };

        double pps_avg_60 = 0.0, tests_avg_60 = 0.0, gaps_avg_60 = 0.0;
        double pps_avg_300 = 0.0, tests_avg_300 = 0.0, gaps_avg_300 = 0.0;
        compute_avg(avg60_samples, pps_avg_60, tests_avg_60, gaps_avg_60);
        compute_avg(avg300_samples, pps_avg_300, tests_avg_300, gaps_avg_300);

        cout << get_time();
        cout << fixed << setprecision(2);
        cout << "pps: "      << pps;
        cout << " / "        << miner->avg_primes_per_sec();
        cout << "  tests/s " << tests;
        cout << " / "        << miner->avg_tests_per_second();
        cout << "  gaps/s " << gaps;
        cout << " / "        << miner->avg_gaps_per_second();
        cout << "  avg60s " << pps_avg_60 << "/" << tests_avg_60 << "/" << gaps_avg_60;
        cout << "  avg300s " << pps_avg_300 << "/" << tests_avg_300 << "/" << gaps_avg_300;
        double blocks_per_day = 0.0;
        if (target_difficulty > 0) {
          blocks_per_day =
              pow_utils.gaps_per_day(pps, target_difficulty);
          cout << "  blocks/day " << blocks_per_day;
        }
        cout.unsetf(ios::floatfield);
        cout << setprecision(6);
        if (!use_gpu_mode && runtime_config.uses_crt()) {
          const double block_progress = miner->next_share_percent();
          const double block_prob = (1.0 - std::exp(-(block_progress / 100.0))) * 100.0;
          cout << "  gaplist " << ChineseSieve::gaplist_size();
          cout << "  block [" << setprecision(3);
          cout << block_progress << " %]";
          cout << "  block_prob [" << setprecision(3) << block_prob << " %]";
        } else if (target_difficulty > 0 && blocks_per_day > 0.0) {
          const double expected_blocks = (blocks_per_day * (double) target_age_sec) / 86400.0;
          const double block_progress = expected_blocks * 100.0;
          const double block_prob = (1.0 - std::exp(-expected_blocks)) * 100.0;
          cout << "  block [" << setprecision(3);
          cout << block_progress << " %]";
          cout << "  block_prob [" << setprecision(3) << block_prob << " %]";
        }

        if (target_difficulty > 0) {
          cout << "  target_round " << target_round;
          cout << "  target_age " << target_age_sec << "s";
          if (target_is_new)
            cout << "  target NEW";
        }

        /* log to CSV if enabled */
        if (stats_csv_file) {
          time_t now = time(NULL);
          fprintf(stats_csv_file, "%ld,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                  now, pps, miner->avg_primes_per_sec(), tests, miner->avg_tests_per_second(),
                  gaps, miner->avg_gaps_per_second(), pps_avg_60, tests_avg_60, gaps_avg_60,
                  pps_avg_300, tests_avg_300, gaps_avg_300);
          fflush(stats_csv_file);
        }
#endif      
        cout << endl;
      }
      pthread_mutex_unlock(&io_mutex);
    }
  }

  Stratum::stop();

  if (!opts->has_stratum())
    pthread_join(thread, NULL);

  /* close CSV file */
  if (stats_csv_file) {
    fclose(stats_csv_file);
  }

  delete miner;

  return 0;
}
