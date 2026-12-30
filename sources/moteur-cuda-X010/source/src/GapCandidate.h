/**
 * Header file for a prime gap candidate used in the ChineseSieve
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
#ifndef __GAP_CANDIDATE_H__
#define __GAP_CANDIDATE_H__

#include <gmp.h>
#include <cstddef>
#include <cstdint>
#include <inttypes.h>
#include <memory>
#include <vector>

using namespace std;

/*
 * A producer job generates starts on the affine CRT lattice
 *
 *     start(row) = base + row * primorial.
 *
 * Keeping one immutable copy per job lets queued candidates retain only
 * their row index. The full multiprecision start is materialized only when
 * a Fermat worker actually consumes the candidate.
 */
class GapCandidateStartContext {
  public:
    mpz_t base;
    mpz_t primorial;

    GapCandidateStartContext(const mpz_t base,
                             const mpz_t primorial);
    ~GapCandidateStartContext();

    void materialize(mpz_t destination, uint64_t row) const;

  private:
    GapCandidateStartContext(const GapCandidateStartContext&);
    GapCandidateStartContext& operator=(
        const GapCandidateStartContext&);
};

class GapCandidate {

  public: 

    /* the nonce of this */
    uint32_t nonce;

    /* the target */
    uint64_t target;
 
    /* the gap start */
    mpz_t mpz_gap_start;
 
    /* the number of prime candidates */
    uint32_t n_candidates;

    /* number of integer offsets covered by this candidate interval */
    uint32_t interval_size;

    /* L/log(N) for the interval that was actually sieved */
    double interval_merit;

    /* probability estimate that the sieved interval contains no prime */
    double empty_probability;

    /* probability estimate that the interval also satisfies the target */
    double valid_probability;

    /* work expressed relative to an unsieved interval of equal merit */
    double equivalent_speed_factor;

    /* expected Fermat tests before rejection or full exhaustion */
    double expected_fermat_tests;

    /* scheduler objective: useful hazard per expected Fermat test */
    double priority;

    /* the candidate offsets */
    vector<uint32_t> candidates;

    /*
     * Packed composite map retained only until a Fermat worker pops this
     * candidate. Top-K ordering needs the survivor count, not every offset.
     */
    vector<uint64_t> packed_composite;

    /* Immutable CRT-wheel offsets for a compressed packed bitmap. */
    shared_ptr<const vector<uint32_t> > compact_offset_universe;

    /* creat a new GapCandidate */
    GapCandidate(uint32_t nonce,
                 uint64_t target,
                 mpz_t mpz_gap_start, 
                 vector<uint32_t>&& candidates,
                 uint32_t interval_size,
                 double average_candidates,
                 double interval_merit,
                 double target_merit);

    GapCandidate(uint32_t nonce,
                 uint64_t target,
                 mpz_t mpz_gap_start,
                 uint32_t candidate_count,
                 uint32_t interval_size,
                 double average_candidates,
                 double interval_merit,
                 double target_merit);

    GapCandidate(
        uint32_t nonce,
        uint64_t target,
        const shared_ptr<const GapCandidateStartContext>& start_context,
        uint64_t start_row,
        uint32_t candidate_count,
        uint32_t interval_size,
        double average_candidates,
        double interval_merit,
        double target_merit);

    GapCandidate(uint32_t nonce,
                 uint64_t target,
                 mpz_t mpz_gap_start,
                 const uint64_t *packed_composite,
                 size_t packed_words,
                 uint32_t candidate_count,
                 uint32_t interval_size,
                 double average_candidates,
                 double interval_merit,
                 double target_merit);

    void store_packed_composite(const uint64_t *composite,
                                size_t packed_words);

    void set_compact_offset_universe(
        const shared_ptr<const vector<uint32_t> >& offsets);

    /* Materialize the exact CRT start only for consumed candidates. */
    void materialize_gap_start();

    /* Materialize offsets only for candidates actually selected by Fermat. */
    void materialize_candidates();

    ~GapCandidate();

  private:
    shared_ptr<const GapCandidateStartContext> start_context;
    uint64_t start_row;
    bool gap_start_materialized;

    void initialize_score(uint32_t candidate_count,
                          uint32_t interval_size,
                          double average_candidates,
                          double interval_merit,
                          double target_merit);
};

#endif
