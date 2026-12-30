/**
 * Implementation of a Gapcoin miner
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
#include <stdlib.h>
#include <sched.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include "Miner.h"
#include "BlockHeader.h"
#include "PoWCore/src/PoWUtils.h"
#include "PoWCore/src/PoW.h"
#include "PoWCore/src/PoWProcessor.h"
#include "ShareProcessor.h"
#include "PoWCore/src/Sieve.h"
#include "Opts.h"
#include "utils.h"
#ifndef CPU_ONLY
#include "HybridSieve.h"
#endif
#ifdef GAPMINER_GPU_HOST
#include "ChineseSet.h"
#endif

#ifdef GAPMINER_GPU_HOST
namespace {

gapminer::gpu::LittleEndianWords gpu_words(mpz_srcptr value) {
  gapminer::gpu::LittleEndianWords words(
      GM_GPU_V2_MAX_CANDIDATE_WORDS, 0u);
  size_t written = 0u;
  mpz_export(words.data(), &written, -1, sizeof(uint32_t), 0, 0, value);
  if (written == 0u)
    written = 1u;
  if (written > words.size())
    throw std::runtime_error("CRT integer exceeds the GPU ABI capacity");
  words.resize(written);
  return words;
}

gapminer::gpu::miner::GpuCrtGeometry gpu_crt_geometry(
    const std::string &path) {
  ChineseSet cset(path.c_str());
  gapminer::gpu::miner::GpuCrtGeometry geometry;
  geometry.modulus = gpu_words(cset.mpz_primorial);
  geometry.offset = gpu_words(cset.mpz_offset);
  if (cset.size > UINT32_MAX)
    throw std::runtime_error("CRT interval exceeds the GPU coordinate range");
  geometry.interval_size = static_cast<uint32_t>(cset.size);
  geometry.candidate_offsets.reserve(static_cast<size_t>(cset.n_candidates));
  for (sieve_t index = 0; index < cset.size; ++index) {
    if (is_prime(cset.sieve, index))
      geometry.candidate_offsets.push_back(static_cast<uint32_t>(index));
  }
  if (geometry.candidate_offsets.size() != cset.n_candidates)
    throw std::runtime_error("CRT candidate recount changed during GPU import");
  return geometry;
}

uint64_t gpu_work_signature(const BlockHeader *header) {
  uint64_t prev_hi = 0u;
  memcpy(&prev_hi, header->hash_prev_block, sizeof(prev_hi));
  return prev_hi ^ header->target ^ header->difficulty ^
         (static_cast<uint64_t>(header->time) << 32u);
}

}  // namespace
#endif

/* synchronization mutex */
pthread_mutex_t Miner::mutex = PTHREAD_MUTEX_INITIALIZER;

/* create a new miner */
Miner::Miner(uint64_t sieve_size, 
             uint64_t sieve_primes, 
             int n_threads,
             bool gpu_mode,
             bool crt_mode,
             unsigned crt_fermat_threads,
             const std::string &crt_file,
             const std::wstring &gpu_plugin_path,
             uint32_t gpu_ordinal,
             uint32_t gpu_crt_rows_per_batch,
             uint64_t scientific_search_target_q48) {

  log_str("creating Miner with " + itoa(n_threads) + " threads", LOG_D);
  this->sieve_size     = sieve_size;
  this->sieve_primes   = sieve_primes;
  this->n_threads      = n_threads;
  this->running        = false;
  this->is_started     = false;
  this->crt_file       = crt_file;
  this->scientific_search_target_q48 = scientific_search_target_q48;
#ifdef GAPMINER_GPU_HOST
  this->use_gpu_crt    = gpu_mode && crt_mode;
  this->gpu_crt_plugin_path = gpu_plugin_path;
  this->gpu_crt_target = 0u;
  this->gpu_crt_work_signature = 0u;
  this->gpu_crt_interval_size = 0u;
  this->gpu_crt_candidate_count = 0u;
  this->gpu_crt_average_candidates = 0.0;
  this->gpu_crt_active_shift = 0u;
#endif
  this->use_chinese    = crt_mode
#ifdef GAPMINER_GPU_HOST
                          && !this->use_gpu_crt
#endif
                          ;
  this->fermat_threads = 1;
  if (crt_fermat_threads != 0)
    this->fermat_threads = static_cast<int>(crt_fermat_threads);
#ifndef CPU_ONLY  
  this->use_gpu        = gpu_mode && !crt_mode;
#ifdef USE_CUDA_BACKEND
  if (this->use_gpu && n_threads > 1) {
    log_str("CUDA backend supports a single mining thread; forcing -t 1", LOG_W);
    n_threads = 1;
  }
#endif
#endif  

#ifdef GAPMINER_GPU_HOST
  if (this->use_gpu_crt) {
    /* GPU-CRT owns its worker threads and never allocates a CPU CRT queue. */
    n_threads = 0;
    this->n_threads = 0;
    ChineseSet model_geometry(this->crt_file.c_str());
    if (model_geometry.size > UINT32_MAX ||
        model_geometry.n_candidates > UINT32_MAX) {
      throw std::runtime_error(
          "CRT geometry exceeds the legacy PPS model coordinate range");
    }
    this->gpu_crt_interval_size =
        static_cast<uint32_t>(model_geometry.size);
    this->gpu_crt_candidate_count =
        static_cast<uint32_t>(model_geometry.n_candidates);
    this->gpu_crt_average_candidates = model_geometry.avg_candidates;
    gpu_crt_adapter.reset(new gapminer::gpu::integration::GpuMiningAdapter());
    gapminer::gpu::integration::GpuMiningAdapterOptions options;
    options.plugin_path = gpu_crt_plugin_path;
    options.cuda_ordinal = gpu_ordinal;
    options.use_crt = true;
    options.crt_rows_per_batch = gpu_crt_rows_per_batch;
    options.scientific_search_target_q48 = scientific_search_target_q48;
    options.crt_geometry = gpu_crt_geometry(this->crt_file);
    /*
     * Use the authenticated CUDA Euler-Jacobi stream as the CRT filter.
     * The complete host PoW::valid() gate remains mandatory before dispatch,
     * so no GPU filter result can submit an invalid block.
     */
    options.trust_authenticated_gpu_prp_filter = true;
    std::string error;
    if (!gpu_crt_adapter->start(options, &error)) {
      const std::string message = error.empty()
          ? "could not start the GPU-CRT engine" : error;
      throw std::runtime_error(
          message);
    }
  }
#endif

  threads      = (pthread_t *)   calloc(n_threads, sizeof(pthread_t));
  args         = (ThreadArgs **) calloc(n_threads, sizeof(ThreadArgs *));

#ifndef CPU_ONLY  
  if (use_gpu)
    this->n_threads = n_threads;
#endif    
}              

/* start processing */
void Miner::start(BlockHeader *header) {

  log_str("starting Miner", LOG_D);
  running = true;
  Opts *opts = Opts::get_instance();
  bool use_gpu = false;
#ifndef CPU_ONLY
  use_gpu = this->use_gpu;
  uint64_t n_tests    = (opts->has_n_tests() ? atoi(opts->get_n_tests().c_str()) : 32);
  uint64_t work_items = (opts->has_work_items() ? atoi(opts->get_work_items().c_str()) : 8192);
  uint64_t queue_size = (opts->has_queue_size() ? atoi(opts->get_queue_size().c_str()) : 16384);
#else
  (void) opts;
#endif
  const bool use_chinese = this->use_chinese;
  const int fermat_threads = this->fermat_threads;

  ShareProcessor *share_processor = ShareProcessor::get_processor();

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    std::string error;
    if (!gpu_crt_adapter->publish(header, share_processor, &error)) {
      running = false;
      const std::string message = error.empty()
          ? "GPU-CRT template publication failed" : error;
      log_str(message, LOG_E);
      return;
    }
    gpu_crt_target = header->target;
    gpu_crt_work_signature = gpu_work_signature(header);
    gpu_crt_active_shift = header->shift;
    is_started = true;
    return;
  }
#endif
  share_processor->update_header(header);

  if (use_chinese)
    memcpy(ChineseSieve::hash_prev_block, 
           header->hash_prev_block,
           SHA256_DIGEST_LENGTH);


  for (int i = 0; i < n_threads; i++) {

    args[i] = new ThreadArgs(i, 
                             n_threads, 
                             &running, 
                             header,
                             use_gpu,
                             use_chinese,
                             fermat_threads,
                             scientific_search_target_q48);
    
#ifndef CPU_ONLY
    if (use_gpu) {
      args[i]->hsieve = new HybridSieve((PoWProcessor *) share_processor, 
                                        sieve_primes, 
                                        sieve_size,
                                        work_items,
                                        n_tests,
                                        queue_size);

      memcpy(args[i]->hsieve->hash_prev_block, 
             header->hash_prev_block,
             SHA256_DIGEST_LENGTH);
             
    } else {
#endif
      if (use_chinese) {
        
        ChineseSet *cset = new ChineseSet(crt_file.c_str());
        args[i]->csieve = new ChineseSieve((PoWProcessor *) share_processor, 
                                           sieve_primes, 
                                           cset,
                                           header->shift,
                                           i >= fermat_threads);

      } else {
        args[i]->sieve = new Sieve((PoWProcessor *) share_processor, 
                                   sieve_primes, 
                                   sieve_size);
      }
#ifndef CPU_ONLY
    }
#endif
    
    pthread_create(&threads[i], NULL, miner, (void *) args[i]);

    if (Opts::get_instance()->has_extra_vb()) {
      extra_verbose_log(get_time() + "Worker " + itoa((uint64_t) i) + " started");
    }
  }

  is_started = true;
}

/* delete a miner */
Miner::~Miner() {
  log_str("deleting Miner", LOG_D);
  stop();
}

/* stops all threads and waits until they are finished */
void Miner::stop() {

  log_str("stopping Miner", LOG_D);
  if (running) {
    running = false;

#ifdef GAPMINER_GPU_HOST
    if (use_gpu_crt) {
      gpu_crt_adapter->stop();
      return;
    }
#endif
    
    for (int i = 0; i < n_threads; i++) {
      if (args[i] == NULL)
        continue;

#ifndef CPU_ONLY
      if (use_gpu && args[i]->hsieve)
        args[i]->hsieve->stop();
#endif

      if (use_chinese && args[i]->csieve)
        args[i]->csieve->stop();

      if (threads[i])
        pthread_join(threads[i], NULL);

      delete args[i]->header;

#ifndef CPU_ONLY
      if (use_gpu && args[i]->hsieve)
        delete args[i]->hsieve;
      else {
#endif
        if (use_chinese && args[i]->csieve)
          delete args[i]->csieve;
        else if (args[i]->sieve)
          delete args[i]->sieve;
#ifndef CPU_ONLY
      }
#endif
    }
  }
}

/* updates the BlockHeader for all threads */
bool Miner::update_header(BlockHeader *header) {
  
  if (!is_started) return false;
  log_str("updating BlockHeader", LOG_D);

  if (!running)
    return false;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    std::string error;
    if (!gpu_crt_adapter->publish(header, ShareProcessor::get_processor(),
                                  &error)) {
      const std::string message = error.empty()
          ? "GPU-CRT work update failed" : error;
      log_str(message, LOG_E);
      running = false;
      return false;
    }
    gpu_crt_target = header->target;
    gpu_crt_work_signature = gpu_work_signature(header);
    gpu_crt_active_shift = header->shift;
    return true;
  }
#endif

#ifndef CPU_ONLY
  /* restart sieve  with new header */
  for (int i = 0; use_gpu && i < n_threads; i++) {
      memcpy(args[i]->hsieve->hash_prev_block, 
             header->hash_prev_block,
             SHA256_DIGEST_LENGTH);

      args[i]->hsieve->stop();
  }
#endif

  /* restart sieve  with new header */
  if (use_chinese) {
    memcpy(ChineseSieve::hash_prev_block, 
           header->hash_prev_block,
           SHA256_DIGEST_LENGTH);
    ChineseSieve::reset();
  }

  pthread_mutex_lock(&mutex);
  for (int i = 0; i < n_threads; i++) {

    delete args[i]->header; 
    args[i]->header = header->clone();
    args[i]->header->nonce = i;
  }
  pthread_mutex_unlock(&mutex);

  /* update header of ShareProcessor */
  ShareProcessor::get_processor()->update_header(header);

  return true;
}


/* create a new ThreadArgs */
Miner::ThreadArgs::ThreadArgs(int id, 
                              int n_threads, 
                              bool *running, 
                              BlockHeader *header,
                              bool use_gpu_mode,
                              bool use_chinese_mode,
                              unsigned cpu_fermat_threads,
                              uint64_t scientific_search_target_q48) {

  this->id            = id;
  this->n_threads     = n_threads;
  this->running       = running;
  this->header        = header->clone();
  this->header->nonce = id;
  this->csieve = nullptr;
#ifndef CPU_ONLY
  this->hsieve = nullptr;
#endif
  this->sieve = nullptr;
  this->use_gpu = use_gpu_mode;
  this->use_chinese = use_chinese_mode;
  this->fermat_threads = cpu_fermat_threads;
  this->scientific_search_target_q48 = scientific_search_target_q48;
}

/* a single mining thread */
void *Miner::miner(void *args) {

#ifndef WINDOWS
  /* use idle CPU cycles for mining */
  struct sched_param param;
  param.sched_priority = sched_get_priority_min(SCHED_IDLE);
  sched_setscheduler(0, SCHED_IDLE, &param);
#endif

  
  ThreadArgs *targs = (ThreadArgs *) args;
  log_str("Miner thread " + itoa(targs->id) + " started", LOG_D);
  const int fermat_threads = static_cast<int>(targs->fermat_threads);

  if (targs->use_chinese && targs->id < fermat_threads) {
    targs->csieve->run_fermat();
    return NULL;
  }
    

  mpz_t mpz_hash;
  mpz_init(mpz_hash);
  uint8_t hash_prev_block[SHA256_DIGEST_LENGTH];

  while (*targs->running) {
    
    pthread_mutex_lock(&mutex);
    targs->header->get_hash(mpz_hash);
    memcpy(hash_prev_block,
           targs->header->hash_prev_block,
           SHA256_DIGEST_LENGTH);
    
    /* hash has to be in range (2^255, 2^256) */
    while (mpz_sizeinbase(mpz_hash, 2) != 256) {
      targs->header->nonce += targs->n_threads;
      targs->header->get_hash(mpz_hash);
    }

    pthread_mutex_unlock(&mutex);

    /* run the sieve */
    PoW pow(mpz_hash, 
            targs->header->shift, 
            NULL, 
            targs->header->target, 
            targs->header->nonce,
            targs->scientific_search_target_q48);

#ifndef CPU_ONLY
    if (targs->use_gpu)
      targs->hsieve->run_sieve(&pow, NULL, hash_prev_block);
    else {
#endif
      if (targs->use_chinese)
        targs->csieve->run_sieve(&pow, hash_prev_block);
      else        
        targs->sieve->run_sieve(&pow, NULL);
#ifndef CPU_ONLY
    }
#endif

    pthread_mutex_lock(&mutex);
    targs->header->nonce += targs->n_threads;
    pthread_mutex_unlock(&mutex);
  }
  
  mpz_clear(mpz_hash);

#ifndef CPU_ONLY
  if (targs->use_gpu)
    delete targs->hsieve;
  else {
#endif
    if (targs->use_chinese)
      delete targs->csieve;
    else
      delete targs->sieve;
#ifndef CPU_ONLY
  }
#endif

  log_str("Miner thread " + itoa(targs->id) + " stopped", LOG_D);
  return NULL;
}

/**
 * returns the average primes per seconds
 */
double Miner::avg_primes_per_sec() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    return gpu_crt_adapter->snapshot().physical_metrics.total.rates
        .base2_positive_per_second;
  }
#endif
  
  double apps = 0;
  for (int i = 0; i < n_threads; i++)
#ifndef CPU_ONLY
    if (use_gpu)
      apps += args[i]->hsieve->avg_primes_per_sec();
    else {
#endif
      if (use_chinese) 
        apps += args[i]->csieve->avg_primes_per_sec();
      else 
        apps  += args[i]->sieve->avg_primes_per_sec();
#ifndef CPU_ONLY
    }
#endif

  return apps;
}

/**
 * returns the primes per seconds
 */
double Miner::primes_per_sec() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    return gpu_crt_adapter->snapshot().physical_metrics.total.rates
        .base2_positive_per_second;
  }
#endif
  
  double pps = 0;
  for (int i = 0; i < n_threads; i++)
#ifndef CPU_ONLY
    if (use_gpu)
      pps += args[i]->hsieve->primes_per_sec();
    else {
#endif    
      if (use_chinese) 
        pps += args[i]->csieve->primes_per_sec();
      else 
        pps += args[i]->sieve->primes_per_sec();
#ifndef CPU_ONLY
    }
#endif

  return pps;
}

/**
 * returns the average primes per seconds
 */
double Miner::avg_gaps_per_second() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    return gpu_crt_adapter->snapshot().physical_metrics.total.rates
        .crt_ranges_completed_per_second;
  }
#endif
  
  double avg_gaps = 0;
  for (int i = 0; i < n_threads; i++)
#ifndef CPU_ONLY
    if (use_gpu)
      avg_gaps += args[i]->hsieve->avg_gaps_per_second();
    else {
#endif
      if (use_chinese) 
        avg_gaps += args[i]->csieve->avg_gaps_per_second();
      else 
        avg_gaps += args[i]->sieve->avg_gaps_per_second();
#ifndef CPU_ONLY
    }
#endif

  return avg_gaps;
}

/**
 * returns the primes per seconds
 */
double Miner::gaps_per_second() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    return gpu_crt_adapter->snapshot().physical_metrics.total.rates
        .crt_ranges_completed_per_second;
  }
#endif
  
  double gaps = 0;
  for (int i = 0; i < n_threads; i++)
#ifndef CPU_ONLY
    if (use_gpu)
      gaps += args[i]->hsieve->gaps_per_second();
    else {
#endif    
      if (use_chinese) 
        gaps += args[i]->csieve->gaps_per_second();
      else 
        gaps  += args[i]->sieve->gaps_per_second();
#ifndef CPU_ONLY
    }
#endif

  return gaps;
}

/**
 * returns the average primes per seconds
 */
double Miner::avg_tests_per_second() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    return gpu_crt_adapter->snapshot().physical_metrics.total.rates
        .physical_base2_prp_tests_per_second;
  }
#endif
  
  double avg_tests = 0;
  for (int i = 0; i < n_threads; i++)
#ifndef CPU_ONLY
    if (use_gpu)
      avg_tests += args[i]->hsieve->avg_tests_per_second();
    else {
#endif
      if (use_chinese) 
        avg_tests += args[i]->csieve->avg_tests_per_second();
      else 
        avg_tests += args[i]->sieve->avg_tests_per_second();
#ifndef CPU_ONLY
    }
#endif

  return avg_tests;
}

/**
 * returns the primes per seconds
 */
double Miner::tests_per_second() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt) {
    return gpu_crt_adapter->snapshot().physical_metrics.total.rates
        .physical_base2_prp_tests_per_second;
  }
#endif
  
  double tests = 0;
  for (int i = 0; i < n_threads; i++)
#ifndef CPU_ONLY
    if (use_gpu)
      tests += args[i]->hsieve->tests_per_second();
    else {
#endif    
      if (use_chinese) 
        tests += args[i]->csieve->tests_per_second();
       else 
        tests += args[i]->sieve->tests_per_second();
#ifndef CPU_ONLY
    }
#endif

  return tests;
}

#ifdef GAPMINER_GPU_HOST
gapminer::gpu::miner::GpuMiningEngineSnapshot
Miner::gpu_crt_snapshot() const {
  if (!use_gpu_crt || gpu_crt_adapter.get() == nullptr)
    return gapminer::gpu::miner::GpuMiningEngineSnapshot();
  return gpu_crt_adapter->snapshot();
}

double Miner::gpu_crt_legacy_pps_per_interval() const {
  if (!use_gpu_crt || gpu_crt_active_shift == 0u ||
      gpu_crt_interval_size == 0u || gpu_crt_candidate_count == 0u ||
      !(gpu_crt_average_candidates > 0.0)) {
    return 0.0;
  }

  /*
   * This is exactly the historical GapCandidate model:
   *   lambda * exp(log(P_empty) + lambda)
   * where P_empty is conditioned on the active CRT presieve geometry.
   * It is retained solely for official/community PPS comparability.
   */
  const double log_number =
      static_cast<double>(256u + gpu_crt_active_shift) * std::log(2.0);
  const double interval_merit =
      static_cast<double>(gpu_crt_interval_size) / log_number;
  const double q = -std::expm1(
      -interval_merit / gpu_crt_average_candidates);
  const double log_empty =
      static_cast<double>(gpu_crt_candidate_count) * std::log1p(-q);
  const double log_weight =
      std::log(interval_merit) + log_empty + interval_merit;
  if (log_weight >= std::log((std::numeric_limits<double>::max)()))
    return (std::numeric_limits<double>::max)();
  return std::exp(log_weight);
}
#endif

uint64_t Miner::get_target_difficulty() {
  if (!is_started)
    return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt)
    return gpu_crt_target;
#endif

  pthread_mutex_lock(&mutex);
  uint64_t target = 0;
  if (n_threads > 0 && args && args[0] && args[0]->header)
    target = args[0]->header->target;
  pthread_mutex_unlock(&mutex);

  return target;
}

uint64_t Miner::get_work_signature() {
  if (!is_started)
    return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt)
    return gpu_crt_work_signature;
#endif

  pthread_mutex_lock(&mutex);
  uint64_t signature = 0;
  if (n_threads > 0 && args && args[0] && args[0]->header) {
    BlockHeader *header = args[0]->header;
    uint64_t prev_hi = 0;
    memcpy(&prev_hi, header->hash_prev_block, sizeof(uint64_t));
    signature = prev_hi ^
                header->target ^
                header->difficulty ^
                (((uint64_t) header->time) << 32);
  }
  pthread_mutex_unlock(&mutex);

  return signature;
}

/**
 * returns the crt_status
 */
double Miner::get_crt_status() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt)
    return gpu_crt_adapter->running() ? 100.0 : 0.0;
#endif
  
  double status = 0;
  for (int i = 0; i < fermat_threads; i++)
    if (use_chinese) 
      status += args[i]->csieve->get_crt_status();

  return status / fermat_threads;
}


/**
 * returns the percent we have already calculated form the current share
 */
double Miner::next_share_percent() {
  
  if (!is_started) return 0;

#ifdef GAPMINER_GPU_HOST
  if (use_gpu_crt)
    return 0;
#endif

  if (use_chinese) 
    return ChineseSieve::next_share_percent();

  return 0;
}

/**
 * returns whether this is running
 */
bool Miner::started() { return is_started && running; }
