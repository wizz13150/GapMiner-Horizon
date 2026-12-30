/**
 * Implementation of a prime gap sieve based on the chinese remainder theorem
 *
 * Copyright (C)  2014  Jonny Frey  <j0nn9.fr39@gmail.com>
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
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <sched.h>
#include <time.h>
#include "PoWCore/src/PoWUtils.h"
#include "ChineseSieve.h"
#include "CombinedCrt/CombinedCrtSieve.h"
#include "CombinedCrt/PackedCandidateScan.h"
#include "Prp/Avx512Fermat.h"
#include "Prp/CpuFeatures.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <math.h>
#include <stdexcept>
#include <vector>
#include <openssl/sha.h>
#include "utils.h"
#include "Opts.h"

using namespace std;

/* best first: useful valid-gap hazard per expected Fermat test */
bool GapCandidatePriorityOrder::operator()(
    const GapCandidate *left, const GapCandidate *right) const {
  if (left == right)
    return false;
  if (ChineseSieve::legacy_candidate_order_is_enabled()) {
    if (left->n_candidates != right->n_candidates)
      return left->n_candidates < right->n_candidates;
    return std::less<const GapCandidate *>()(left, right);
  }
  const double left_priority =
      std::isfinite(left->priority)
          ? left->priority
          : -std::numeric_limits<double>::infinity();
  const double right_priority =
      std::isfinite(right->priority)
          ? right->priority
          : -std::numeric_limits<double>::infinity();
  if (left_priority != right_priority)
    return left_priority > right_priority;
  if (left->n_candidates != right->n_candidates)
    return left->n_candidates < right->n_candidates;
  if (left->valid_probability != right->valid_probability)
    return left->valid_probability > right->valid_probability;
  return std::less<const GapCandidate *>()(left, right);
}

/* stores the found gaps in the form n * primorial, n_candidates */
std::multiset<GapCandidate *, GapCandidatePriorityOrder>
    ChineseSieve::gaps;

/* syncronisation mutex */
pthread_mutex_t ChineseSieve::mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t ChineseSieve::gap_not_empty = PTHREAD_COND_INITIALIZER;
pthread_cond_t ChineseSieve::gap_not_full = PTHREAD_COND_INITIALIZER;
/*
 * Startup capacity only. The automatic CPU-CRT controller may replace it,
 * and --crt-queue remains an expert override. 4096 was measurably too small
 * at shift 512; 10000 is the conservative historical seed while the online
 * controller gathers enough work to tune it.
 */
uint64_t ChineseSieve::gap_queue_limit = 10000;
std::atomic<bool> ChineseSieve::topk_queue_enabled(false);
std::atomic<bool> ChineseSieve::legacy_candidate_order_enabled(false);
std::atomic<bool> ChineseSieve::combined_sieve_enabled(true);
std::atomic<bool> ChineseSieve::stateful_events_enabled(true);
std::atomic<uint32_t> ChineseSieve::combined_batch_rows(64u);
std::atomic<uint32_t>
    ChineseSieve::combined_event_threshold_multiplier(32u);
std::atomic<bool> ChineseSieve::two_stage_sieve_enabled(false);
std::atomic<uint32_t> ChineseSieve::two_stage_prefilter_primes(32768u);
std::atomic<uint32_t> ChineseSieve::two_stage_keep_percent(50u);
std::atomic<bool> ChineseSieve::compressed_cset_enabled(false);
std::atomic<bool> ChineseSieve::openssl_fermat_enabled(false);
std::atomic<bool> ChineseSieve::openssl_word_base_enabled(true);
/* Legacy Fermat remains the production default until the optional
   Euler-Jacobi path has completed end-to-end validation. */
std::atomic<bool> ChineseSieve::euler_jacobi_filter_enabled(false);
std::atomic<bool> ChineseSieve::avx512_ifma_fermat_enabled(false);
CrtQueueStats ChineseSieve::queue_stats = {};

/* weighted CRT work since the last share */
long double ChineseSieve::gaps_since_share = 0.0L;

/* cumulative per-interval hazard for benchmark/autotune scoring */
long double ChineseSieve::total_hazard = 0.0L;

/* sha256 hash of the previous block */
uint8_t ChineseSieve::hash_prev_block[SHA256_DIGEST_LENGTH];

/* reste the sieve */
void ChineseSieve::reset() {

  log_str("reset ChineseSieve", LOG_D);
  pthread_mutex_lock(&mutex);
  for (std::multiset<GapCandidate *, GapCandidatePriorityOrder>::iterator
           it = gaps.begin();
       it != gaps.end(); ++it)
    delete *it;
  gaps.clear();
  gaps_since_share = 0.0L;
  total_hazard = 0.0L;
  queue_stats = CrtQueueStats();
  pthread_cond_broadcast(&gap_not_full);
  pthread_cond_broadcast(&gap_not_empty);
  pthread_mutex_unlock(&mutex);
}

bool ChineseSieve::enqueue_gap(GapCandidate *gap) {
  return enqueue_gap_impl(gap, NULL, 0);
}

bool ChineseSieve::enqueue_packed_gap(
    GapCandidate *gap, const uint64_t *packed_composite,
    size_t packed_words) {
  assert(packed_composite != NULL);
  assert(packed_words > 0);
  return enqueue_gap_impl(
      gap, packed_composite, packed_words);
}

bool ChineseSieve::enqueue_gap_impl(
    GapCandidate *gap, const uint64_t *packed_composite,
    size_t packed_words) {
  pthread_mutex_lock(&mutex);
  ++queue_stats.generated;

  if (!topk_queue_enabled.load(std::memory_order_acquire)) {
    while (gaps.size() >= gap_queue_limit &&
           running.load(std::memory_order_acquire))
      pthread_cond_wait(&gap_not_full, &mutex);
  }

  if (!running.load(std::memory_order_acquire)) {
    pthread_mutex_unlock(&mutex);
    delete gap;
    return false;
  }

  if (topk_queue_enabled.load(std::memory_order_relaxed) &&
      gaps.size() >= gap_queue_limit) {
    std::multiset<GapCandidate *, GapCandidatePriorityOrder>::iterator
        worst = gaps.end();
    --worst;
    GapCandidatePriorityOrder better;
    if (better(gap, *worst)) {
      GapCandidate *evicted = *worst;
      gaps.erase(worst);
      delete evicted;
      ++queue_stats.replaced;
    } else {
      ++queue_stats.rejected;
      pthread_mutex_unlock(&mutex);
      delete gap;
      return true;
    }
  }

  if (packed_composite != NULL)
    gap->store_packed_composite(
        packed_composite, packed_words);
  gaps.insert(gap);
  ++queue_stats.admitted;
  queue_stats.peak_size =
      std::max<uint64_t>(queue_stats.peak_size, gaps.size());
  pthread_cond_signal(&gap_not_empty);
  pthread_mutex_unlock(&mutex);
  return true;
}

/* calculates the primorial reminders */
void ChineseSieve::calc_primorial_reminder() {

  log_str("calculate the primorial reminder", LOG_D);
  for (sieve_t i = cset->n_primes; i < n_primes; i++) 
    primorial_reminder[i] = mpz_tdiv_ui(cset->mpz_primorial, primes[i]);
}

/* calculates the primorial reminders */
void ChineseSieve::calc_start_reminder() {

  log_str("calculate the start reminder", LOG_D);
  for (sieve_t i = cset->n_primes; i < n_primes; i++) {
    start_reminder[i] = mpz_tdiv_ui(mpz_start, primes[i]);

    /* calculate the start */
    starts[i] = primes[i] - start_reminder[i];

    if (starts[i] == primes[i])
      starts[i] = 0;

    /* is start index divisible by two 
     * (this check works because mpz_start is divisible by two)
     */
    if ((starts[i] & 1) == 0)
      starts[i] += primes[i];
  }
}

/* calculates the primorial reminders */
void ChineseSieve::recalc_starts() {
  
  for (sieve_t i = cset->n_primes; i < n_primes; i++) {

    /* calculate (start + primorial) % prime */
    start_reminder[i] += primorial_reminder[i];

    /* start % prime */
    if (start_reminder[i] >= primes[i])
      start_reminder[i] -= primes[i];
      

    /* calculate the start */
    starts[i] = primes[i] - start_reminder[i];

    if (starts[i] == primes[i])
      starts[i] = 0;

    /* is start index divisible by two 
     * (this check works because mpz_start is divisible by two)
     */
    if ((starts[i] & 1) == 0)
      starts[i] += primes[i];
  }
}

/**
 * Base-2 probable-prime filter.
 *
 * For an odd prime p, Euler's criterion requires
 *
 *   2^((p - 1) / 2) == (2 / p) (mod p),
 *
 * where (2 / p) is +1 for p mod 8 in {1, 7}, and -1 for {3, 5}.
 * The exponent value is half the legacy Fermat exponent, but its binary
 * length is only one bit shorter. Passing Euler-Jacobi also implies passing
 * Fermat after squaring, so the filter is strictly stronger while retaining
 * every prime; performance must be selected by measurement.
 */
inline bool ChineseSieve::probable_prime_test(mpz_t mpz_p) {
  if (mpz_cmp_ui(mpz_p, 2u) == 0)
    return true;
  if (mpz_cmp_ui(mpz_p, 2u) < 0 ||
      (mpz_get_ui(mpz_p) & 1u) == 0u)
    return false;

  const bool use_euler_jacobi =
      euler_jacobi_filter_enabled.load(std::memory_order_relaxed);
  const unsigned long residue_mod_8 =
      mpz_get_ui(mpz_p) & 7u;
  const bool expect_positive =
      residue_mod_8 == 1u || residue_mod_8 == 7u;

  if (openssl_fermat_enabled.load(std::memory_order_relaxed)) {
    const size_t bytes =
        (mpz_sizeinbase(mpz_p, 2) + 7u) / 8u;
    if (bn_buffer.size() < bytes)
      bn_buffer.resize(bytes);
    size_t written = 0;
    mpz_export(bn_buffer.data(), &written, -1, 1, 0, 0, mpz_p);
    if (BN_lebin2bn(
            bn_buffer.data(), static_cast<int>(written), bn_p) != NULL &&
        BN_copy(bn_e, bn_p) != NULL &&
        BN_sub_word(bn_e, 1u) == 1) {
      if (use_euler_jacobi)
        BN_rshift1(bn_e, bn_e);
      const int ok =
          openssl_word_base_enabled.load(std::memory_order_relaxed)
              ? BN_mod_exp_mont_word(
                    bn_r, 2u, bn_e, bn_p, bn_context, NULL)
              : BN_mod_exp_mont(
                    bn_r, bn_two, bn_e, bn_p, bn_context, NULL);
      if (ok == 1) {
        if (!use_euler_jacobi || expect_positive)
          return BN_is_one(bn_r) == 1;
        return BN_add_word(bn_r, 1u) == 1 &&
               BN_cmp(bn_r, bn_p) == 0;
      }
    }
    /* A backend error must never turn a composite into a prime. */
  }
  mpz_sub_ui(mpz_e, mpz_p, 1);
  if (use_euler_jacobi)
    mpz_fdiv_q_2exp(mpz_e, mpz_e, 1u);

  mpz_powm(mpz_r, mpz_two, mpz_e, mpz_p);
  if (!use_euler_jacobi || expect_positive)
    return mpz_cmp_ui(mpz_r, 1u) == 0;
  mpz_add_ui(mpz_r, mpz_r, 1u);
  return mpz_cmp(mpz_r, mpz_p) == 0;
}

/* calculate the avg sieve candidates */
void ChineseSieve::calc_avg_prime_candidates() {
  candidate_survival_probability =
      prime_survival_probability();
  this->avg_prime_candidates = static_cast<double>(
      static_cast<long double>(sievesize) *
      candidate_survival_probability);
  this->crt_status = 100.0;
  log_str("avg_prime_candidates: " + itoa(this->avg_prime_candidates), LOG_D);
}

ChineseSieve::ChineseSieve(PoWProcessor *processor,
                           uint64_t n_primes, 
                           ChineseSet *cset,
                           uint16_t shift,
                           bool sieve_worker) :
                           Sieve(processor, 
                                 n_primes,
                                 cset->byte_size * 8,
                                 sieve_worker),
                           running(false),
                           processed_intervals(0),
                           primality_tests(0),
                           prime_free_intervals(0),
                           valid_gap_intervals(0),
                           telemetry_total_primes(0.0L),
                           telemetry_current_primes(0.0L),
                           telemetry_total_tests(0),
                           telemetry_current_tests(0),
                           telemetry_total_intervals(0),
                           telemetry_current_intervals(0),
                           telemetry_total_time_us(0),
                           telemetry_current_time_us(0),
                           bn_p(NULL),
                           bn_e(NULL),
                           bn_r(NULL),
                           bn_two(NULL),
                           bn_context(NULL) {


  this->n_primes             = n_primes;
  this->cset                 = cset;
  this->mining_shift         = shift;
  this->sieve_worker         = sieve_worker;
  this->primorial_reminder   =
      sieve_worker
          ? (sieve_t *) malloc(sizeof(sieve_t) * n_primes)
          : NULL;
  this->start_reminder       =
      sieve_worker
          ? (sieve_t *) malloc(sizeof(sieve_t) * n_primes)
          : NULL;
  this->sievesize            = cset->size;
  this->avg_prime_candidates = 0.0;
  this->candidate_survival_probability = 0.0L;
  this->crt_status           = 0.000001;
  pthread_mutex_init(&telemetry_mutex, NULL);

  mpz_init(this->mpz_e);
  mpz_init(this->mpz_r);
  mpz_init_set_ui64(this->mpz_two, 2);
  if (!sieve_worker) {
    bn_p = BN_new();
    bn_e = BN_new();
    bn_r = BN_new();
    bn_two = BN_new();
    bn_context = BN_CTX_new();
    if (bn_p == NULL || bn_e == NULL || bn_r == NULL ||
        bn_two == NULL || bn_context == NULL)
      throw std::bad_alloc();
    BN_set_word(bn_two, 2u);
    bn_buffer.resize(
        (static_cast<size_t>(shift) + 256u + 63u) / 8u);
  }
  if (sieve_worker)
    calc_primorial_reminder();
  calc_avg_prime_candidates();

  log_str("Creating ChineseSieve with" + itoa(cset->n_primes) + 
      " and a gap size of "  + itoa(cset->bit_size) + 
      " with " + itoa(cset->n_candidates) + " prime candidates", LOG_D);
}

/* check if we should stop sieving */
bool ChineseSieve::should_stop(uint8_t hash[SHA256_DIGEST_LENGTH]) {

  bool result = false;
  for (int i = 0; i < SHA256_DIGEST_LENGTH; i++) {
    if (hash_prev_block[i] != hash[i]) {
      result = true;
      break;
    }
  }

  if (result) stop();
  return result;
}

/** 
 * sieve for the given header hash 
 *
 * Sets the pow adder to a prime starting a gap greater than difficulty,
 * if found
 *
 * The Sieve works in two stages, first it checks every odd number
 * if it is divisible by one of the pre-calculated primes.
 * Then it uses the Fermat-test to test the remaining numbers.
 */
void ChineseSieve::run_sieve(PoW *pow, uint8_t hash[SHA256_DIGEST_LENGTH]) {
  run_sieve_bounded(pow, hash, std::numeric_limits<uint64_t>::max());
}

void ChineseSieve::run_sieve_bounded(
    PoW *pow, uint8_t hash[SHA256_DIGEST_LENGTH], uint64_t max_rows) {

  log_str("run_sieve with " + itoa(pow->get_target()) + " target and " +
      itoa(pow->get_shift()) + " shift", LOG_D);

  uint64_t time = PoWUtils::gettime_usec();
  this->running.store(true, std::memory_order_release);
  if (cset->bit_size >= pow->get_shift()) {
    cout << "shift to less expected at least " << cset->bit_size << endl;
    exit(EXIT_FAILURE);
  }

  /* calculate the start */
  pow->get_hash(mpz_start);
  mpz_mul_2exp(mpz_start, mpz_start, pow->get_shift());  // start << shift
  mpz_div(mpz_start, mpz_start, cset->mpz_primorial);    // start /= primorial
  mpz_add_ui(mpz_start, mpz_start, 1);                   // start += 1
  mpz_mul(mpz_start, mpz_start, cset->mpz_primorial);    // start *= primorial
  mpz_add(mpz_start, mpz_start, cset->mpz_offset);

  /* start haste to be divisible by two */ 
  if (mpz_get_ui64(mpz_start) & 1) 
    mpz_sub_ui(mpz_start, mpz_start, 1);


  /* calculate the end */
  mpz_t mpz_end, mpz_tmp;
  mpz_init(mpz_end);
  mpz_init_set_ui(mpz_tmp, 1);

  pow->get_hash(mpz_end);
  mpz_mul_2exp(mpz_end, mpz_end, pow->get_shift()); // hash << shift
  mpz_mul_2exp(mpz_tmp, mpz_tmp, pow->get_shift()); //    1 << shift
  mpz_add(mpz_end, mpz_end, mpz_tmp);               // hash += (1 << shift)
  mpz_sub(mpz_tmp, mpz_end, mpz_start);             // end - start
  mpz_div(mpz_tmp, mpz_tmp, cset->mpz_primorial);   // (end - start) / primorial

  uint64_t start = 0;
  /*
   * A deliberately smaller CRT primorial can expose more than 2^64 rows in
   * one nonce window.  The old implementation treated that useful search
   * space as a fatal "shift too high" error.  A producer cannot consume
   * UINT64_MAX rows before the work changes, so cap its local row horizon
   * while keeping every generated start strictly inside the PoW window.
   */
  uint64_t end =
      mpz_fits_uint64_p(mpz_tmp)
          ? mpz_get_ui64(mpz_tmp)
          : std::numeric_limits<uint64_t>::max();
  end = std::min<uint64_t>(end, max_rows);
  log_str("sieveing " + itoa(end) + "gaps", LOG_D);


  const uint64_t residue_setup_begin = PoWUtils::gettime_usec();
  calc_start_reminder();
  const uint64_t residue_setup_elapsed =
      PoWUtils::gettime_usec() - residue_setup_begin;
  pthread_mutex_lock(&mutex);
  queue_stats.start_residue_setup_us += residue_setup_elapsed;
  pthread_mutex_unlock(&mutex);

  sieve_t sievesize = bound(pow->target_size(mpz_start), 8);
  sievesize = (sievesize > cset->byte_size * 8) ? cset->size : sievesize;
  const double log_interval_start = mpz_log(mpz_start);
  const double interval_merit =
      static_cast<double>(sievesize) / log_interval_start;
  const double average_candidates =
      static_cast<double>(
          static_cast<long double>(sievesize) *
          candidate_survival_probability);
  const double target_merit =
      static_cast<double>(pow->get_search_target()) / TWO_POW48;
  log_str("init time: " + itoa(PoWUtils::gettime_usec() - time) + "us", LOG_D);
  log_str("sievesize: " + itoa(sievesize), LOG_D);


  if (combined_sieve_enabled.load(std::memory_order_acquire)) {
#if !defined(GAPMINER_FORCE_32BIT_SIEVE) && UINTPTR_MAX == UINT64_MAX
    const uint64_t combined_setup_begin = PoWUtils::gettime_usec();
    const uint32_t batch_capacity =
        combined_batch_rows.load(std::memory_order_acquire);
    vector<gapcoin::combined_crt::PrimeResidue> residues;
    residues.reserve(n_primes - cset->n_primes);
    for (sieve_t i = cset->n_primes; i < n_primes; ++i) {
      residues.push_back(
          {static_cast<uint32_t>(primes[i]),
           static_cast<uint32_t>(start_reminder[i]),
           static_cast<uint32_t>(primorial_reminder[i])});
    }
    const bool use_two_stage =
        two_stage_sieve_enabled.load(std::memory_order_acquire) &&
        residues.size() > 1;
    const bool use_compressed_cset =
        compressed_cset_enabled.load(std::memory_order_acquire) &&
        stateful_events_enabled.load(std::memory_order_acquire) &&
        !use_two_stage;
    vector<gapcoin::combined_crt::PrimeResidue> shallow_residues;
    vector<gapcoin::combined_crt::PrimeResidue> deep_residues;
    if (use_two_stage) {
      const uint64_t requested_total =
          two_stage_prefilter_primes.load(std::memory_order_acquire);
      const uint64_t requested_extra =
          requested_total > cset->n_primes
              ? requested_total - cset->n_primes
              : 1u;
      const size_t shallow_count =
          std::max<size_t>(
              1u, std::min<size_t>(
                      residues.size() - 1u,
                      static_cast<size_t>(requested_extra)));
      shallow_residues.assign(
          residues.begin(), residues.begin() + shallow_count);
      deep_residues.assign(
          residues.begin() + shallow_count, residues.end());
    } else {
      shallow_residues = residues;
    }

    const size_t presieve_words =
        static_cast<size_t>(cset->byte_size / sizeof(uint64_t));
    vector<uint64_t> packed_batch;
    std::unique_ptr<gapcoin::combined_crt::StatefulOddPackedSieve>
        stateful_kernel;
    std::unique_ptr<
        gapcoin::combined_crt::StatefulSelectedOddPackedSieve>
        deep_stateful_kernel;
    std::unique_ptr<
        gapcoin::combined_crt::StatefulCsetCompressedSieve>
        compressed_kernel;
    shared_ptr<vector<uint32_t> > compact_offsets;
    const uint64_t threshold64 =
        static_cast<uint64_t>(sievesize) *
        combined_event_threshold_multiplier.load(
            std::memory_order_acquire);
    const uint32_t event_threshold =
        static_cast<uint32_t>(
            std::min<uint64_t>(threshold64, UINT32_MAX));
    if (stateful_events_enabled.load(std::memory_order_acquire)) {
      if (use_compressed_cset) {
        compact_offsets.reset(new vector<uint32_t>());
        compact_offsets->reserve(cset->n_candidates);
        for (uint32_t offset = 1u; offset < sievesize; offset += 2u) {
          if (is_prime(cset->sieve, offset))
            compact_offsets->push_back(offset);
        }
        compressed_kernel.reset(
            new gapcoin::combined_crt::StatefulCsetCompressedSieve(
                static_cast<uint32_t>(sievesize), *compact_offsets,
                residues, event_threshold));
      } else {
        stateful_kernel.reset(
            new gapcoin::combined_crt::StatefulOddPackedSieve(
                static_cast<uint32_t>(sievesize), shallow_residues,
                event_threshold));
      }
      if (use_two_stage) {
        deep_stateful_kernel.reset(
            new gapcoin::combined_crt::StatefulSelectedOddPackedSieve(
                static_cast<uint32_t>(sievesize), deep_residues,
                event_threshold));
      }
    }
    const uint64_t combined_setup_elapsed =
        PoWUtils::gettime_usec() - combined_setup_begin;
    pthread_mutex_lock(&mutex);
    queue_stats.combined_kernel_setup_us += combined_setup_elapsed;
    pthread_mutex_unlock(&mutex);
    uint64_t cur_gap = start;
    shared_ptr<const GapCandidateStartContext> candidate_start_context(
        new GapCandidateStartContext(
            mpz_start, cset->mpz_primorial));
    while (cur_gap < end &&
           running.load(std::memory_order_acquire) &&
           !should_stop(hash)) {
      const uint32_t rows = static_cast<uint32_t>(
          std::min<uint64_t>(batch_capacity, end - cur_gap));
      if (compressed_kernel.get() != NULL) {
        compressed_kernel->mark_next(rows, &packed_batch);
      } else if (stateful_kernel.get() != NULL) {
        stateful_kernel->mark_next(
            rows,
            reinterpret_cast<const uint64_t *>(cset->sieve),
            presieve_words, &packed_batch);
      } else {
        gapcoin::combined_crt::hybrid_mark_odd_packed(
            rows, static_cast<uint32_t>(sievesize), shallow_residues,
            event_threshold,
            reinterpret_cast<const uint64_t *>(cset->sieve),
            presieve_words, &packed_batch);
      }

      const size_t words =
          use_compressed_cset
              ? (compact_offsets->size() + 63u) / 64u
              : (static_cast<size_t>(sievesize) + 63u) / 64u;
      uint32_t accepted_rows = 0;
      vector<uint32_t> selected_rows;
      vector<uint64_t> selected_batch;
      if (use_two_stage) {
        vector<std::pair<uint32_t, uint32_t> > ranking;
        ranking.reserve(rows);
        for (uint32_t row = 0; row < rows; ++row) {
          const uint64_t *row_sieve =
              packed_batch.data() + static_cast<size_t>(row) * words;
          ranking.push_back(std::make_pair(
              gapcoin::combined_crt::count_odd_candidates(
                  row_sieve, static_cast<uint32_t>(sievesize)),
              row));
        }
        const uint32_t keep_percent =
            two_stage_keep_percent.load(std::memory_order_acquire);
        const size_t keep_rows =
            std::max<size_t>(
                1u, (static_cast<size_t>(rows) * keep_percent + 99u) /
                        100u);
        if (keep_rows < ranking.size()) {
          std::nth_element(
              ranking.begin(), ranking.begin() + keep_rows,
              ranking.end());
          ranking.resize(keep_rows);
        }
        selected_rows.reserve(keep_rows);
        for (size_t i = 0; i < ranking.size(); ++i)
          selected_rows.push_back(ranking[i].second);
        std::sort(selected_rows.begin(), selected_rows.end());
        selected_batch.resize(keep_rows * words);
        for (size_t i = 0; i < selected_rows.size(); ++i) {
          const uint64_t *source =
              packed_batch.data() +
              static_cast<size_t>(selected_rows[i]) * words;
          std::copy(source, source + words,
                    selected_batch.begin() + i * words);
        }
        if (deep_stateful_kernel.get() != NULL) {
          deep_stateful_kernel->mark_next(
              rows, selected_rows, &selected_batch);
        } else {
          gapcoin::combined_crt::mark_selected_rows_odd_packed(
              static_cast<uint32_t>(sievesize), deep_residues,
              cur_gap, selected_rows, &selected_batch);
        }
        pthread_mutex_lock(&mutex);
        queue_stats.prefilter_rows += rows;
        queue_stats.deep_sieve_rows += selected_rows.size();
        pthread_mutex_unlock(&mutex);
      } else {
        selected_rows.resize(rows);
        for (uint32_t row = 0; row < rows; ++row)
          selected_rows[row] = row;
      }
      for (size_t selected = 0;
           selected < selected_rows.size(); ++selected) {
        if (!running.load(std::memory_order_acquire) ||
            should_stop(hash))
          break;
        const uint32_t row = selected_rows[selected];
        const uint64_t *row_sieve =
            use_two_stage
                ? selected_batch.data() + selected * words
                : packed_batch.data() + static_cast<size_t>(row) * words;
        const uint32_t candidate_count =
            use_compressed_cset
                ? gapcoin::combined_crt::count_compact_candidates(
                      row_sieve,
                      static_cast<uint32_t>(
                          compact_offsets->size()))
                : gapcoin::combined_crt::count_odd_candidates(
                      row_sieve, static_cast<uint32_t>(sievesize));

        GapCandidate *gap =
            new GapCandidate(
                             pow->get_nonce(), pow->get_target(),
                             candidate_start_context,
                             (cur_gap - start) + row,
                             candidate_count,
                             static_cast<uint32_t>(sievesize),
                             average_candidates, interval_merit,
                             target_merit);
        if (use_compressed_cset)
          gap->set_compact_offset_universe(compact_offsets);
        if (!enqueue_packed_gap(gap, row_sieve, words))
          break;

        ++accepted_rows;
      }

      if (use_two_stage) {
        mpz_addmul_ui(mpz_start, cset->mpz_primorial, rows);
        cur_gap += rows;
      } else {
        mpz_addmul_ui(
            mpz_start, cset->mpz_primorial, accepted_rows);
        cur_gap += accepted_rows;
      }
      if (stateful_kernel.get() == NULL) {
        const uint32_t advanced_rows =
            use_two_stage ? rows : accepted_rows;
        for (size_t i = 0; i < shallow_residues.size(); ++i) {
          shallow_residues[i].base_mod = static_cast<uint32_t>(
              (static_cast<uint64_t>(shallow_residues[i].base_mod) +
               static_cast<uint64_t>(advanced_rows) *
                   shallow_residues[i].step_mod) %
              shallow_residues[i].prime);
        }
      }
      if ((!use_two_stage && accepted_rows != rows) ||
          (use_two_stage && accepted_rows != selected_rows.size()))
        break;
    }
#else
    combined_sieve_enabled.store(false, std::memory_order_release);
#endif
  }

  if (!combined_sieve_enabled.load(std::memory_order_acquire)) {
    for (uint64_t cur_gap = start;
       cur_gap < end &&
       running.load(std::memory_order_acquire) &&
       !should_stop(hash);
       cur_gap++) {

   /* reinit the sieve, including the final partial machine word */
    const size_t sieve_copy_bytes =
        static_cast<size_t>(
            bound(sievesize, sizeof(sieve_t) * 8) / 8);
    memcpy(sieve, cset->sieve, sieve_copy_bytes);
 
    /* sieve all small primes (skip all primes within the set) */
    for (sieve_t i = cset->n_primes; i < n_primes; i++) {
 
      /**
       * sieve all odd multiplies of the current prime
       */
      for (sieve_t p = starts[i]; p < sievesize; p += primes2[i])
        set_composite(sieve, p);
    }

    /* collect the prime candidates */
    vector<uint32_t> candidates;
    for (uint32_t i = 1; i < sievesize; i += 2)
      if (is_prime(sieve, i))
        candidates.push_back(i);

    /* save the gap */
    GapCandidate *gap =
        new GapCandidate(pow->get_nonce(), pow->get_target(), mpz_start,
                         std::move(candidates),
                         static_cast<uint32_t>(sievesize),
                         average_candidates, interval_merit, target_merit);
    if (!enqueue_gap(gap))
      break;

    mpz_add(mpz_start, mpz_start, cset->mpz_primorial);

    /* recalculate the start for the given gap */
    recalc_starts();
  }
  }

  log_str("run_sieve finished", LOG_D);
}

/** 
 * runn the sieve with a list of gaps and store all found candidates
 */
void ChineseSieve::run_fermat() {
  if (avx512_ifma_fermat_enabled.load(
          std::memory_order_acquire)) {
    run_fermat_avx512();
    return;
  }

  if (avg_prime_candidates < 1.0)
    calc_avg_prime_candidates();
  
  log_str("run_fermat", LOG_D);
  running.store(true, std::memory_order_release);
  processed_intervals = 0;
  primality_tests = 0;
  prime_free_intervals = 0;
  valid_gap_intervals = 0;
  pthread_mutex_lock(&telemetry_mutex);
  telemetry_total_primes = 0.0L;
  telemetry_current_primes = 0.0L;
  telemetry_total_tests = 0;
  telemetry_current_tests = 0;
  telemetry_total_intervals = 0;
  telemetry_current_intervals = 0;
  telemetry_total_time_us = 0;
  telemetry_current_time_us = 0;
  pthread_mutex_unlock(&telemetry_mutex);
  mpz_t mpz_p, mpz_hash;
  mpz_init(mpz_p);
  mpz_init(mpz_hash);

  sieve_t shift = mining_shift;
  sieve_t interval =
      std::max<sieve_t>(1, (25L * 1000LL * 1000LL) / (shift * shift));
  sieve_t index = 0;
  uint64_t interval_tests = 0;
  uint64_t interval_intervals = 0;
  long double interval_equivalent_primes = 0.0L;
  uint64_t time = PoWUtils::gettime_usec();

  while (running.load(std::memory_order_acquire)) {
    index++;

    /* get the next best GapCandidate */
    pthread_mutex_lock(&mutex);

    while (gaps.empty() && running.load(std::memory_order_acquire))
      pthread_cond_wait(&gap_not_empty, &mutex);

    if (!running.load(std::memory_order_acquire)) {
      pthread_mutex_unlock(&mutex);
      break;
    }
    std::multiset<GapCandidate *, GapCandidatePriorityOrder>::iterator
        best = gaps.begin();
    GapCandidate *gap = *best;
    gaps.erase(best);
    ++queue_stats.popped;
    pthread_cond_signal(&gap_not_full);
    processed_intervals++;

    const double speed_factor = gap->equivalent_speed_factor;
    if (std::isfinite(gap->valid_probability) &&
        gap->valid_probability > 0.0) {
      gaps_since_share +=
          static_cast<long double>(gap->valid_probability);
      total_hazard +=
          static_cast<long double>(gap->valid_probability);
    }
    pthread_mutex_unlock(&mutex);

    if (std::isfinite(gap->interval_merit) &&
        gap->interval_merit > 0.0 &&
        std::isfinite(speed_factor) && speed_factor > 0.0) {
      interval_equivalent_primes +=
          static_cast<long double>(gap->interval_merit) *
          static_cast<long double>(speed_factor);
    }
    interval_intervals++;

    bool found_prime = false;
    uint64_t gap_tests = 0;

    gap->materialize_candidates();

    /* check all prime candidates for the current GapCandidate */
    for (unsigned i = 0; i < gap->n_candidates && !found_prime; i++) {
      mpz_add_ui(mpz_p, gap->mpz_gap_start, gap->candidates[i]);
      interval_tests++;
      gap_tests++;
      primality_tests++;

      if (probable_prime_test(mpz_p))
        found_prime = true;
    }

    if (!found_prime) {
      prime_free_intervals++;
      log_str("Found GapCandidate: " + itoa(gap_tests) + " / " + 
              itoa(gap->n_candidates) + " share [" +
              dtoa(next_share_percent()) + " %]", LOG_D);
      
      /* calculate the adder */
      mpz_previous_prime(mpz_p, gap->mpz_gap_start);
      const uint16_t shift = mpz_sizeinbase(mpz_p, 2) - 256;
      mpz_div_2exp(mpz_hash, mpz_p, shift);
      mpz_mod_2exp(mpz_p, mpz_p, shift);

      PoW pow(mpz_hash, shift, mpz_p, gap->target, gap->nonce);

      if (pow.valid()) {
        valid_gap_intervals++;
        if (pprocessor->process(&pow)) {
          log_str("ShareProcessor requestet reset", LOG_D);
          ChineseSieve::reset();
        }

        pthread_mutex_lock(&mutex);
        gaps_since_share = 0;
        pthread_mutex_unlock(&mutex);
      }

    } 

    if (index % interval == 0) {
      const uint64_t cur_time =
          std::max<uint64_t>(1, PoWUtils::gettime_usec() - time);
      record_telemetry_window(interval_equivalent_primes,
                              interval_tests,
                              interval_intervals,
                              cur_time);
      interval_tests = 0;
      interval_intervals = 0;
      interval_equivalent_primes = 0.0L;
      time = PoWUtils::gettime_usec();
    }

    delete gap;
  }

  if (interval_intervals > 0) {
    const uint64_t cur_time =
        std::max<uint64_t>(1, PoWUtils::gettime_usec() - time);
    record_telemetry_window(interval_equivalent_primes,
                            interval_tests,
                            interval_intervals,
                            cur_time);
  }

  mpz_clear(mpz_hash);
  mpz_clear(mpz_p);
}

void ChineseSieve::run_fermat_avx512() {
  if (avg_prime_candidates < 1.0)
    calc_avg_prime_candidates();

  log_str("run_fermat_avx512", LOG_D);
  running.store(true, std::memory_order_release);
  processed_intervals = 0;
  primality_tests = 0;
  prime_free_intervals = 0;
  valid_gap_intervals = 0;
  pthread_mutex_lock(&telemetry_mutex);
  telemetry_total_primes = 0.0L;
  telemetry_current_primes = 0.0L;
  telemetry_total_tests = 0;
  telemetry_current_tests = 0;
  telemetry_total_intervals = 0;
  telemetry_current_intervals = 0;
  telemetry_total_time_us = 0;
  telemetry_current_time_us = 0;
  pthread_mutex_unlock(&telemetry_mutex);

  struct Lane {
    GapCandidate *gap;
    size_t candidate_index;
    uint64_t gap_tests;
    bool value_ready;

    Lane()
        : gap(NULL), candidate_index(0u), gap_tests(0u),
          value_ready(false) {}
  };

  Lane lanes[gapcoin::prp::AVX512_FERMAT_LANES];
  mpz_t lane_values[gapcoin::prp::AVX512_FERMAT_LANES];
  mpz_srcptr lane_inputs[gapcoin::prp::AVX512_FERMAT_LANES];
  for (unsigned lane = 0;
       lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
    mpz_init(lane_values[lane]);
    lane_inputs[lane] = lane_values[lane];
  }
  mpz_t mpz_p, mpz_hash;
  mpz_init(mpz_p);
  mpz_init(mpz_hash);

  const sieve_t shift = mining_shift;
  const sieve_t telemetry_interval =
      std::max<sieve_t>(
          1, (25L * 1000LL * 1000LL) / (shift * shift));
  uint64_t interval_tests = 0;
  uint64_t interval_intervals = 0;
  long double interval_equivalent_primes = 0.0L;
  uint64_t completed_since_window = 0;
  uint64_t time = PoWUtils::gettime_usec();

  const auto pop_gap = [&](bool wait) -> GapCandidate * {
    pthread_mutex_lock(&mutex);
    while (wait && gaps.empty() &&
           running.load(std::memory_order_acquire))
      pthread_cond_wait(&gap_not_empty, &mutex);
    if (!running.load(std::memory_order_acquire) ||
        gaps.empty()) {
      pthread_mutex_unlock(&mutex);
      return NULL;
    }
    std::multiset<
        GapCandidate *, GapCandidatePriorityOrder>::iterator
        best = gaps.begin();
    GapCandidate *gap = *best;
    gaps.erase(best);
    ++queue_stats.popped;
    pthread_cond_signal(&gap_not_full);
    pthread_mutex_unlock(&mutex);
    gap->materialize_candidates();
    return gap;
  };

  const auto fill_lane = [&](unsigned lane, bool wait) -> bool {
    if (lanes[lane].gap != NULL)
      return true;
    lanes[lane].gap = pop_gap(wait);
    if (lanes[lane].gap == NULL)
      return false;
    lanes[lane].candidate_index = 0u;
    lanes[lane].gap_tests = 0u;
    lanes[lane].value_ready = false;
    return true;
  };

  const auto complete_lane =
      [&](unsigned lane, bool found_prime) {
    GapCandidate *gap = lanes[lane].gap;
    if (gap == NULL)
      return;

    processed_intervals++;
    interval_intervals++;
    completed_since_window++;
    if (std::isfinite(gap->interval_merit) &&
        gap->interval_merit > 0.0 &&
        std::isfinite(gap->equivalent_speed_factor) &&
        gap->equivalent_speed_factor > 0.0) {
      interval_equivalent_primes +=
          static_cast<long double>(gap->interval_merit) *
          static_cast<long double>(
              gap->equivalent_speed_factor);
    }
    if (std::isfinite(gap->valid_probability) &&
        gap->valid_probability > 0.0) {
      pthread_mutex_lock(&mutex);
      gaps_since_share +=
          static_cast<long double>(gap->valid_probability);
      total_hazard +=
          static_cast<long double>(gap->valid_probability);
      pthread_mutex_unlock(&mutex);
    }

    if (!found_prime) {
      prime_free_intervals++;
      log_str(
          "Found GapCandidate: " + itoa(lanes[lane].gap_tests) +
              " / " + itoa(gap->n_candidates) + " share [" +
              dtoa(next_share_percent()) + " %]",
          LOG_D);

      mpz_previous_prime(mpz_p, gap->mpz_gap_start);
      const uint16_t pow_shift =
          mpz_sizeinbase(mpz_p, 2) - 256;
      mpz_div_2exp(mpz_hash, mpz_p, pow_shift);
      mpz_mod_2exp(mpz_p, mpz_p, pow_shift);
      PoW pow(
          mpz_hash, pow_shift, mpz_p,
          gap->target, gap->nonce);

      if (pow.valid()) {
        valid_gap_intervals++;
        if (pprocessor->process(&pow)) {
          log_str(
              "ShareProcessor requestet reset", LOG_D);
          ChineseSieve::reset();
        }
        pthread_mutex_lock(&mutex);
        gaps_since_share = 0;
        pthread_mutex_unlock(&mutex);
      }
    }

    delete gap;
    lanes[lane].gap = NULL;
    lanes[lane].candidate_index = 0u;
    lanes[lane].gap_tests = 0u;
    lanes[lane].value_ready = false;
  };

  while (running.load(std::memory_order_acquire)) {
    unsigned active_lanes = 0u;
    for (unsigned lane = 0;
         lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
      const bool wait =
          active_lanes == 0u && lane == 0u;
      if (fill_lane(lane, wait))
        ++active_lanes;
    }
    if (!running.load(std::memory_order_acquire))
      break;
    if (active_lanes == 0u)
      continue;

    unsigned first_active = 0u;
    while (first_active <
               gapcoin::prp::AVX512_FERMAT_LANES &&
           lanes[first_active].gap == NULL)
      ++first_active;

    for (unsigned lane = 0;
         lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
      if (lanes[lane].gap != NULL) {
        GapCandidate *gap = lanes[lane].gap;
        if (!lanes[lane].value_ready) {
          mpz_add_ui(
              lane_values[lane], gap->mpz_gap_start,
              gap->candidates[lanes[lane].candidate_index]);
          lanes[lane].value_ready = true;
        }
      } else {
        mpz_set(
            lane_values[lane], lane_values[first_active]);
      }
    }

    std::uint8_t probable_prime_mask = 0u;
    bool batch_ok = false;
    const bool use_euler_jacobi =
        euler_jacobi_filter_enabled.load(
            std::memory_order_relaxed);
#if defined(GAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL)
    if (mining_shift <= 512u) {
      batch_ok = use_euler_jacobi
                     ? gapcoin::prp::
                           avx512_euler_batch8_clang_column(
                               lane_inputs,
                               &probable_prime_mask)
                     : gapcoin::prp::
                           avx512_fermat_batch8_clang_column(
                               lane_inputs,
                               &probable_prime_mask);
    }
#endif
#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
    if (!batch_ok) {
      batch_ok =
          use_euler_jacobi
              ? gapcoin::prp::avx512_euler_batch8_clang(
                    lane_inputs, &probable_prime_mask)
              : gapcoin::prp::avx512_fermat_batch8_clang(
                    lane_inputs, &probable_prime_mask);
    }
#endif
#if defined(GAPMINER_HAVE_INTEL_AMS30)
    if (!batch_ok && !use_euler_jacobi &&
        mining_shift > 768u)
      batch_ok =
          gapcoin::prp::avx512_fermat_batch8_intel_ams30(
              lane_inputs, &probable_prime_mask);
#endif
    if (!batch_ok) {
      batch_ok =
          use_euler_jacobi
              ? gapcoin::prp::avx512_euler_batch8(
                    lane_inputs, &probable_prime_mask)
              : gapcoin::prp::avx512_fermat_batch8(
                    lane_inputs, &probable_prime_mask);
    }
    if (!batch_ok) {
      probable_prime_mask = 0u;
      for (unsigned lane = 0;
           lane < gapcoin::prp::AVX512_FERMAT_LANES;
           ++lane) {
        if (lanes[lane].gap != NULL &&
            probable_prime_test(lane_values[lane]))
          probable_prime_mask |=
              static_cast<std::uint8_t>(1u << lane);
      }
    }

    for (unsigned lane = 0;
         lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
      if (lanes[lane].gap == NULL)
        continue;
      ++interval_tests;
      ++lanes[lane].gap_tests;
      ++primality_tests;
      const bool found_prime =
          (probable_prime_mask & (1u << lane)) != 0u;
      if (found_prime) {
        complete_lane(lane, true);
      } else {
        const uint32_t previous_offset =
            lanes[lane].gap->candidates[
                lanes[lane].candidate_index];
        ++lanes[lane].candidate_index;
        if (lanes[lane].candidate_index >=
            lanes[lane].gap->n_candidates) {
          complete_lane(lane, false);
        } else if (mining_shift <= 512u) {
          const uint32_t next_offset =
              lanes[lane].gap->candidates[
                  lanes[lane].candidate_index];
          if (next_offset >= previous_offset) {
            mpz_add_ui(
                lane_values[lane], lane_values[lane],
                next_offset - previous_offset);
          } else {
            /* Preserve correctness for malformed/external offset vectors. */
            lanes[lane].value_ready = false;
          }
        } else {
          lanes[lane].value_ready = false;
        }
      }
    }

    if (completed_since_window >= telemetry_interval) {
      const uint64_t cur_time =
          std::max<uint64_t>(
              1, PoWUtils::gettime_usec() - time);
      record_telemetry_window(
          interval_equivalent_primes,
          interval_tests,
          interval_intervals,
          cur_time);
      interval_tests = 0;
      interval_intervals = 0;
      interval_equivalent_primes = 0.0L;
      completed_since_window = 0;
      time = PoWUtils::gettime_usec();
    }
  }

  if (interval_intervals > 0) {
    const uint64_t cur_time =
        std::max<uint64_t>(
            1, PoWUtils::gettime_usec() - time);
    record_telemetry_window(
        interval_equivalent_primes,
        interval_tests,
        interval_intervals,
        cur_time);
  }

  for (unsigned lane = 0;
       lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
    delete lanes[lane].gap;
    mpz_clear(lane_values[lane]);
  }
  mpz_clear(mpz_hash);
  mpz_clear(mpz_p);
}

/* finds the prevoius prime for a given mpz value (if src is not a prime) */
void ChineseSieve::mpz_previous_prime(mpz_t mpz_dst, mpz_t mpz_src) {

#ifdef DEBUG_PREV_PRIME
  mpz_t mpz_check;
  mpz_init_set(mpz_check, mpz_src);

  if ((mpz_get_ui64(mpz_check) & 1) == 0)
    mpz_sub_ui(mpz_check, mpz_check, 1);

  while (!probable_prime_test(mpz_check))
    mpz_sub_ui(mpz_check, mpz_check, 2);
#endif
  
  const sieve_t sievesize = 1 << 14;
  sieve_t sieve[sievesize];
  mpz_t mpz_tmp;
  mpz_init(mpz_tmp);

  memset(sieve, 0, sievesize / 8);
  for (sieve_t i = 0; i < n_primes / 10; i++) {
    for (sieve_t p = mpz_tdiv_ui(mpz_src, primes[i]); 
         p < sievesize; 
         p += primes[i]) {
      
      set_composite(sieve, p);
    }
  }

  for (sieve_t p = 0; p < sievesize; p++) {
    if (is_prime(sieve, p)) {
      mpz_sub_ui(mpz_tmp, mpz_src, p);
      
      if (probable_prime_test(mpz_tmp)) {
        mpz_set(mpz_dst, mpz_tmp);
        mpz_clear(mpz_tmp);
#ifdef DEBUG_PREV_PRIME
        if (mpz_cmp(mpz_check, mpz_dst))
          cout << "mpz_previous_prime check [FAILED]" << endl;
        else
          cout << "mpz_previous_prime check [VALID]" << endl;
#endif
        return;
      }
    }
  }

  /* start again */
  mpz_sub_ui(mpz_tmp, mpz_src, sievesize);
  mpz_previous_prime(mpz_dst, mpz_tmp);
  mpz_clear(mpz_tmp);
}


ChineseSieve::~ChineseSieve() {
  
  free(primorial_reminder);
  free(start_reminder);
  mpz_clear(mpz_e);
  mpz_clear(mpz_r);
  mpz_clear(mpz_two);
  BN_free(bn_p);
  BN_free(bn_e);
  BN_free(bn_r);
  BN_free(bn_two);
  BN_CTX_free(bn_context);
  pthread_mutex_destroy(&telemetry_mutex);
}

/* stop the current running sieve */
void ChineseSieve::stop() {
  
  log_str("stopping ChineseSieve", LOG_D);
  running.store(false, std::memory_order_release);
  pthread_mutex_lock(&mutex);
  pthread_cond_broadcast(&gap_not_empty);
  pthread_cond_broadcast(&gap_not_full);
  pthread_mutex_unlock(&mutex);
}

/* get gap list count */
uint64_t ChineseSieve::gaplist_size() {
  pthread_mutex_lock(&mutex);
  const uint64_t size = gaps.size();
  pthread_mutex_unlock(&mutex);
  return size;
}

void ChineseSieve::set_gap_queue_limit(uint64_t limit) {
  const uint64_t bounded = std::max<uint64_t>(
      64, std::min<uint64_t>(limit, 1000000));
  pthread_mutex_lock(&mutex);
  gap_queue_limit = bounded;
  while (gaps.size() > gap_queue_limit) {
    std::multiset<GapCandidate *, GapCandidatePriorityOrder>::iterator
        worst = gaps.end();
    --worst;
    GapCandidate *evicted = *worst;
    gaps.erase(worst);
    delete evicted;
  }
  pthread_cond_broadcast(&gap_not_full);
  pthread_mutex_unlock(&mutex);
}

uint64_t ChineseSieve::get_gap_queue_limit() {
  pthread_mutex_lock(&mutex);
  const uint64_t limit = gap_queue_limit;
  pthread_mutex_unlock(&mutex);
  return limit;
}

void ChineseSieve::set_topk_queue_enabled(bool enabled) {
  topk_queue_enabled.store(enabled, std::memory_order_release);
  pthread_mutex_lock(&mutex);
  pthread_cond_broadcast(&gap_not_full);
  pthread_mutex_unlock(&mutex);
}

void ChineseSieve::set_legacy_candidate_order_enabled(bool enabled) {
  legacy_candidate_order_enabled.store(enabled, std::memory_order_release);
}

bool ChineseSieve::legacy_candidate_order_is_enabled() {
  return legacy_candidate_order_enabled.load(std::memory_order_acquire);
}

CrtQueueStats ChineseSieve::get_queue_stats() {
  pthread_mutex_lock(&mutex);
  const CrtQueueStats result = queue_stats;
  pthread_mutex_unlock(&mutex);
  return result;
}

void ChineseSieve::set_combined_sieve_enabled(bool enabled) {
  combined_sieve_enabled.store(enabled, std::memory_order_release);
}

void ChineseSieve::set_stateful_events_enabled(bool enabled) {
  stateful_events_enabled.store(enabled, std::memory_order_release);
}

void ChineseSieve::set_combined_batch_rows(uint32_t rows) {
  const uint32_t bounded = std::max<uint32_t>(
      8u, std::min<uint32_t>(rows, 1024u));
  combined_batch_rows.store(bounded, std::memory_order_release);
}

void ChineseSieve::set_combined_event_threshold_multiplier(
    uint32_t multiplier) {
  const uint32_t bounded = std::max<uint32_t>(
      1u, std::min<uint32_t>(multiplier, 1024u));
  combined_event_threshold_multiplier.store(
      bounded, std::memory_order_release);
}

void ChineseSieve::set_two_stage_sieve(
    bool enabled, uint32_t prefilter_primes,
    uint32_t keep_percent) {
  two_stage_prefilter_primes.store(
      std::max<uint32_t>(2u, prefilter_primes),
      std::memory_order_release);
  two_stage_keep_percent.store(
      std::max<uint32_t>(
          1u, std::min<uint32_t>(keep_percent, 100u)),
      std::memory_order_release);
  two_stage_sieve_enabled.store(enabled, std::memory_order_release);
}

void ChineseSieve::set_compressed_cset_enabled(bool enabled) {
  compressed_cset_enabled.store(enabled, std::memory_order_release);
}

void ChineseSieve::set_fermat_backend(
    const std::string &backend) {
  if (backend == "avx512-ifma") {
    if (!gapcoin::prp::avx512_ifma_runtime_supported())
      throw std::runtime_error(
          "AVX-512 IFMA is unavailable on this CPU/OS");
    avx512_ifma_fermat_enabled.store(
        true, std::memory_order_release);
    openssl_word_base_enabled.store(
        true, std::memory_order_release);
    openssl_fermat_enabled.store(
        true, std::memory_order_release);
  } else if (backend == "openssl")
    {
      avx512_ifma_fermat_enabled.store(
          false, std::memory_order_release);
      openssl_word_base_enabled.store(
          false, std::memory_order_release);
      openssl_fermat_enabled.store(true, std::memory_order_release);
    }
  else if (backend == "openssl-word")
    {
      avx512_ifma_fermat_enabled.store(
          false, std::memory_order_release);
      openssl_word_base_enabled.store(
          true, std::memory_order_release);
      openssl_fermat_enabled.store(true, std::memory_order_release);
    }
  else if (backend == "gmp") {
    avx512_ifma_fermat_enabled.store(
        false, std::memory_order_release);
    openssl_fermat_enabled.store(false, std::memory_order_release);
  } else
    throw std::runtime_error(
        "Fermat backend must be gmp, openssl, openssl-word, "
        "or avx512-ifma");
}

const char *ChineseSieve::fermat_backend_name() {
  if (avx512_ifma_fermat_enabled.load(
          std::memory_order_acquire))
    return "avx512-ifma";
  if (!openssl_fermat_enabled.load(std::memory_order_acquire))
    return "gmp";
  return openssl_word_base_enabled.load(std::memory_order_acquire)
             ? "openssl-word"
             : "openssl";
}

void ChineseSieve::set_prp_filter(const std::string &filter) {
  if (filter == "euler" || filter == "euler-jacobi") {
    euler_jacobi_filter_enabled.store(
        true, std::memory_order_release);
  } else if (filter == "fermat") {
    euler_jacobi_filter_enabled.store(
        false, std::memory_order_release);
  } else {
    throw std::runtime_error(
        "PRP filter must be euler or fermat");
  }
}

const char *ChineseSieve::prp_filter_name() {
  return euler_jacobi_filter_enabled.load(
             std::memory_order_acquire)
             ? "euler"
             : "fermat";
}

uint64_t ChineseSieve::get_processed_intervals() const {
  return processed_intervals;
}

uint64_t ChineseSieve::get_primality_tests() const {
  return primality_tests;
}

uint64_t ChineseSieve::get_prime_free_intervals() const {
  return prime_free_intervals;
}

uint64_t ChineseSieve::get_valid_gap_intervals() const {
  return valid_gap_intervals;
}

void ChineseSieve::record_telemetry_window(long double equivalent_primes,
                                           uint64_t candidate_tests,
                                           uint64_t intervals,
                                           uint64_t elapsed_us) {
  pthread_mutex_lock(&telemetry_mutex);
  telemetry_current_primes = equivalent_primes;
  telemetry_current_tests = candidate_tests;
  telemetry_current_intervals = intervals;
  telemetry_current_time_us = elapsed_us;
  telemetry_total_primes += equivalent_primes;
  telemetry_total_tests += candidate_tests;
  telemetry_total_intervals += intervals;
  telemetry_total_time_us += elapsed_us;
  pthread_mutex_unlock(&telemetry_mutex);
}

static double telemetry_rate(long double count, uint64_t elapsed_us) {
  if (elapsed_us == 0)
    return 0.0;
  const long double rate =
      count * 1000000.0L / static_cast<long double>(elapsed_us);
  if (!std::isfinite(rate) ||
      rate > static_cast<long double>(std::numeric_limits<double>::max()))
    return std::numeric_limits<double>::max();
  return static_cast<double>(rate);
}

double ChineseSieve::avg_primes_per_sec() {
  pthread_mutex_lock(&telemetry_mutex);
  const double rate =
      telemetry_rate(telemetry_total_primes, telemetry_total_time_us);
  pthread_mutex_unlock(&telemetry_mutex);
  return rate;
}

double ChineseSieve::primes_per_sec() {
  pthread_mutex_lock(&telemetry_mutex);
  const double rate =
      telemetry_rate(telemetry_current_primes, telemetry_current_time_us);
  pthread_mutex_unlock(&telemetry_mutex);
  return rate;
}

double ChineseSieve::avg_tests_per_second() {
  pthread_mutex_lock(&telemetry_mutex);
  const double rate = telemetry_rate(
      static_cast<long double>(telemetry_total_tests),
      telemetry_total_time_us);
  pthread_mutex_unlock(&telemetry_mutex);
  return rate;
}

double ChineseSieve::tests_per_second() {
  pthread_mutex_lock(&telemetry_mutex);
  const double rate = telemetry_rate(
      static_cast<long double>(telemetry_current_tests),
      telemetry_current_time_us);
  pthread_mutex_unlock(&telemetry_mutex);
  return rate;
}

double ChineseSieve::avg_gaps_per_second() {
  pthread_mutex_lock(&telemetry_mutex);
  const double rate = telemetry_rate(
      static_cast<long double>(telemetry_total_intervals),
      telemetry_total_time_us);
  pthread_mutex_unlock(&telemetry_mutex);
  return rate;
}

double ChineseSieve::gaps_per_second() {
  pthread_mutex_lock(&telemetry_mutex);
  const double rate = telemetry_rate(
      static_cast<long double>(telemetry_current_intervals),
      telemetry_current_time_us);
  pthread_mutex_unlock(&telemetry_mutex);
  return rate;
}

/* return the crt status */
double ChineseSieve::get_crt_status() {
  return crt_status;
}

/** returns the calulation percent of the next share */
double ChineseSieve::next_share_percent() {
  pthread_mutex_lock(&mutex);
  const long double hazard = gaps_since_share;
  pthread_mutex_unlock(&mutex);
  if (!std::isfinite(hazard) || hazard <= 0.0L)
    return hazard > 0.0L ? std::numeric_limits<double>::max() : 0.0;
  const long double percent = hazard * 100.0L;
  if (percent >
      static_cast<long double>(std::numeric_limits<double>::max()))
    return std::numeric_limits<double>::max();
  return static_cast<double>(percent);
}

double ChineseSieve::total_expected_work_percent() {
  pthread_mutex_lock(&mutex);
  const long double percent = total_hazard * 100.0L;
  pthread_mutex_unlock(&mutex);
  if (!std::isfinite(percent))
    return percent > 0.0L ? std::numeric_limits<double>::max() : 0.0;
  if (percent <= 0.0L)
    return 0.0;
  if (percent >
      static_cast<long double>(std::numeric_limits<double>::max()))
    return std::numeric_limits<double>::max();
  return static_cast<double>(percent);
}

double ChineseSieve::block_probability_percent() {
  pthread_mutex_lock(&mutex);
  const long double hazard = gaps_since_share;
  pthread_mutex_unlock(&mutex);
  if (!std::isfinite(hazard))
    return hazard > 0.0L ? 100.0 : 0.0;
  if (hazard <= 0.0L)
    return 0.0;
  return static_cast<double>(-expm1(-hazard) * 100.0L);
}
