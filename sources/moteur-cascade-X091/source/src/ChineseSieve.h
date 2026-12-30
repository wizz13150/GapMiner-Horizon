/**
 * Header file for a prime gap sieve based on the chinese remainder theorem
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
#ifndef GAPMINER_CHINESE_SIEVE_H
#define GAPMINER_CHINESE_SIEVE_H

#include <gmp.h>
#include <openssl/bn.h>
#include "ChineseSet.h"
#include "GapCandidate.h"
#include "PoWCore/src/PoW.h"
#include "PoWCore/src/Sieve.h"
#include "utils.h"
#include <atomic>
#include <set>
#include <string>
#include <vector>
#include <openssl/sha.h>

struct GapCandidatePriorityOrder {
    bool operator()(const GapCandidate *left,
                    const GapCandidate *right) const;
};

struct CrtQueueStats {
  uint64_t generated;
  uint64_t admitted;
  uint64_t replaced;
  uint64_t rejected;
  uint64_t popped;
  uint64_t peak_size;
  uint64_t prefilter_rows;
  uint64_t deep_sieve_rows;
  uint64_t start_residue_setup_us;
  uint64_t combined_kernel_setup_us;
};

class ChineseSieve : public Sieve {
  
  private :

    /* the ChineseSet used in these */
    ChineseSet *cset;

    /* configured mining shift, independent from raw command-line presence */
    uint16_t mining_shift;

    /* true only for workers that generate CRT candidate intervals */
    bool sieve_worker;

    /* the prime reminder based on the primorial */
    sieve_t *primorial_reminder;

    /* the reminders based on the start */
    sieve_t *start_reminder;

    /* the init status of the CRT in percent */
    double crt_status;

    /* indicates that the primes and starts where loaded */
    bool primes_loaded;

    /* calculates the primorial reminders */
    void calc_primorial_reminder();

    /* calculates the start reminders */
    void calc_start_reminder();

    /* recalc sarts */
    void recalc_starts();

    /* calculate the avg sieve candidates */
    void calc_avg_prime_candidates();

    /* the number of average candidates in the sieve */
    double avg_prime_candidates;

    /* best-first bounded candidate set shared by sieve/Fermat workers */
    static std::multiset<GapCandidate *, GapCandidatePriorityOrder> gaps;
    
    /* summed per-interval valid-gap hazard since the last share */
    static long double gaps_since_share;

    /* total hazard processed in the current benchmark/work epoch */
    static long double total_hazard;

    /* sync mutex */
    static pthread_mutex_t mutex;
    static pthread_cond_t gap_not_empty;
    static pthread_cond_t gap_not_full;
    static uint64_t gap_queue_limit;
    static std::atomic<bool> topk_queue_enabled;
    static std::atomic<bool> legacy_candidate_order_enabled;
    static std::atomic<bool> combined_sieve_enabled;
    static std::atomic<bool> stateful_events_enabled;
    static std::atomic<uint32_t> combined_batch_rows;
    static std::atomic<uint32_t> combined_event_threshold_multiplier;
    static std::atomic<bool> two_stage_sieve_enabled;
    static std::atomic<uint32_t> two_stage_prefilter_primes;
    static std::atomic<uint32_t> two_stage_keep_percent;
    static std::atomic<bool> compressed_cset_enabled;
    static std::atomic<bool> openssl_fermat_enabled;
    static std::atomic<bool> openssl_word_base_enabled;
    static std::atomic<bool> euler_jacobi_filter_enabled;
    static std::atomic<bool> avx512_ifma_fermat_enabled;
    static CrtQueueStats queue_stats;


    /*
     * Insert one generated candidate. In top-K mode, a full queue keeps
     * exploring and retains only the best candidates seen so far.
     * Returns false only when this producer has been stopped.
     */
    bool enqueue_gap(GapCandidate *gap);
    bool enqueue_packed_gap(GapCandidate *gap,
                            const uint64_t *packed_composite,
                            size_t packed_words);
    bool enqueue_gap_impl(GapCandidate *gap,
                          const uint64_t *packed_composite,
                          size_t packed_words);

    /* P(a random offset survives all configured sieve primes) */
    long double candidate_survival_probability;
    
    /* check if we should stop sieving */
    bool should_stop(uint8_t hash[SHA256_DIGEST_LENGTH]);

    /* indicates that the sieve should stop calculating */
    std::atomic<bool> running;

    /* exact benchmark/telemetry counters, written by the Fermat worker */
    uint64_t processed_intervals;
    uint64_t primality_tests;
    uint64_t prime_free_intervals;
    uint64_t valid_gap_intervals;

    /* non-cumulative, thread-safe mining-rate telemetry */
    mutable pthread_mutex_t telemetry_mutex;
    long double telemetry_total_primes;
    long double telemetry_current_primes;
    uint64_t telemetry_total_tests;
    uint64_t telemetry_current_tests;
    uint64_t telemetry_total_intervals;
    uint64_t telemetry_current_intervals;
    uint64_t telemetry_total_time_us;
    uint64_t telemetry_current_time_us;

    void record_telemetry_window(long double equivalent_primes,
                                 uint64_t candidate_tests,
                                 uint64_t intervals,
                                 uint64_t elapsed_us);

    /* finds the prevoius prime for a given mpz value (if src is not a prime) */
    void mpz_previous_prime(mpz_t mpz_dst, mpz_t mpz_src);

    /* primality testing */
    mpz_t mpz_e, mpz_r, mpz_two;
    BIGNUM *bn_p, *bn_e, *bn_r, *bn_two;
    BN_CTX *bn_context;
    std::vector<unsigned char> bn_buffer;

    /**
     * Configured base-2 probable-prime filter.
     *
     * Euler-Jacobi uses half the exponent of legacy Fermat and is a
     * strictly stronger necessary condition for primality.
     */
    inline bool probable_prime_test(mpz_t mpz_p);

    /* Eight-way exact base-2 Fermat scheduler for AVX-512 IFMA CPUs. */
    void run_fermat_avx512();


  public:

    /* reste the sieve */
    static void reset();

    /* get gap list count */
    static uint64_t gaplist_size();

    static void set_gap_queue_limit(uint64_t limit);
    static uint64_t get_gap_queue_limit();

    static void set_topk_queue_enabled(bool enabled);

    static void set_legacy_candidate_order_enabled(bool enabled);

    static bool legacy_candidate_order_is_enabled();

    static CrtQueueStats get_queue_stats();

    static void set_combined_sieve_enabled(bool enabled);

    static void set_stateful_events_enabled(bool enabled);

    static void set_combined_batch_rows(uint32_t rows);

    static void set_combined_event_threshold_multiplier(
        uint32_t multiplier);

    static void set_two_stage_sieve(bool enabled,
                                    uint32_t prefilter_primes,
                                    uint32_t keep_percent);

    static void set_compressed_cset_enabled(bool enabled);

    static void set_fermat_backend(const std::string &backend);
    static const char *fermat_backend_name();

    static void set_prp_filter(const std::string &filter);
    static const char *prp_filter_name();

    /* stop the current running sieve */
    void stop();

    /* return the crt status */
    double get_crt_status();

    /* sha256 hash of the previous block */
    static uint8_t hash_prev_block[SHA256_DIGEST_LENGTH];
    
    ChineseSieve(PoWProcessor *processor,
                 uint64_t n_primes, 
                 ChineseSet *set,
                 uint16_t shift,
                 bool sieve_worker = true);

    ~ChineseSieve();

    /**
     * scan all gaps form start * primorial to end * primorial 
     * where start = (hash << (log2(primorial) + x) / primorial + 1
     * and   end   ~= 2^x 
     */
    void run_sieve(PoW *pow, uint8_t hash[SHA256_DIGEST_LENGTH]);

    /**
     * Replay a finite prefix of one CRT nonce window.  This is the exact
     * production sieve path with an explicit row horizon for offline,
     * lossless benchmark/oracle work.  The ordinary mining entry point above
     * remains unbounded and behaviourally unchanged.
     */
    void run_sieve_bounded(PoW *pow,
                           uint8_t hash[SHA256_DIGEST_LENGTH],
                           uint64_t max_rows);

    /**
     * process the GapCandidates (allways most promising first)
     */
    void run_fermat();

    uint64_t get_processed_intervals() const;
    uint64_t get_primality_tests() const;
    uint64_t get_prime_free_intervals() const;
    uint64_t get_valid_gap_intervals() const;

    double avg_primes_per_sec();
    double primes_per_sec();
    double avg_tests_per_second();
    double tests_per_second();
    double avg_gaps_per_second();
    double gaps_per_second();

    /** returns the calulation percent of the next share */
    static double next_share_percent();

    /** total expected-work percent in the current epoch */
    static double total_expected_work_percent();

    /** returns the Poisson probability of at least one block */
    static double block_probability_percent();

};

#endif
