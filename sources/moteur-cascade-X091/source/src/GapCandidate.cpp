/**
 * Implementation of a prime gap candidate used in the ChineseSieve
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
#include "GapCandidate.h"
#include "CombinedCrt/PackedCandidateScan.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <utility>

GapCandidateStartContext::GapCandidateStartContext(
    const mpz_t base, const mpz_t primorial) {
  mpz_init_set(this->base, base);
  mpz_init_set(this->primorial, primorial);
}

GapCandidateStartContext::~GapCandidateStartContext() {
  mpz_clear(primorial);
  mpz_clear(base);
}

void GapCandidateStartContext::materialize(
    mpz_t destination, uint64_t row) const {
  mpz_set(destination, base);
  if (row == 0u)
    return;

  if (row <= static_cast<uint64_t>(
                 std::numeric_limits<unsigned long>::max())) {
    mpz_addmul_ui(
        destination, primorial, static_cast<unsigned long>(row));
    return;
  }

  mpz_t row_multiplier;
  mpz_init(row_multiplier);
  mpz_import(row_multiplier, 1u, 1, sizeof(row), 0, 0, &row);
  mpz_addmul(destination, primorial, row_multiplier);
  mpz_clear(row_multiplier);
}

void GapCandidate::initialize_score(
    uint32_t candidate_count,
    uint32_t interval_size,
    double average_candidates,
    double interval_merit,
    double target_merit) {
  this->n_candidates = candidate_count;
  this->interval_size = interval_size;
  this->interval_merit = interval_merit;

  /*
   * Poisson model conditioned on surviving the same presieve:
   * q is chosen so an average interval has P(no prime) = exp(-lambda).
   * Each candidate carries its own lambda and Cbar; hazards from different
   * targets can therefore be summed without using the last observed merit.
   */
  const double safe_average = std::max(average_candidates, 1e-12);
  const double q = -std::expm1(-interval_merit / safe_average);
  const double log_empty =
      static_cast<double>(candidate_count) * std::log1p(-q);
  this->empty_probability = std::exp(log_empty);

  const double missing_merit =
      std::max(0.0, target_merit - interval_merit);
  this->valid_probability =
      this->empty_probability * std::exp(-missing_merit);

  const double log_speed = log_empty + interval_merit;
  if (log_speed >= std::log(std::numeric_limits<double>::max()))
    this->equivalent_speed_factor =
        std::numeric_limits<double>::max();
  else
    this->equivalent_speed_factor = std::exp(log_speed);

  if (q > 0.0)
    this->expected_fermat_tests =
        -std::expm1(log_empty) / q;
  else
    this->expected_fermat_tests = this->n_candidates;

  if (this->expected_fermat_tests > 0.0)
    this->priority =
        this->valid_probability / this->expected_fermat_tests;
  else
    this->priority = std::numeric_limits<double>::max();
}

/* Create a candidate whose offsets have already been materialized. */
GapCandidate::GapCandidate(uint32_t nonce,
                           uint64_t target,
                           mpz_t mpz_gap_start,
                           vector<uint32_t>&& candidates,
                           uint32_t interval_size,
                           double average_candidates,
                           double interval_merit,
                           double target_merit) {
  this->nonce = nonce;
  this->target = target;
  this->start_row = 0u;
  this->gap_start_materialized = true;
  this->candidates = std::move(candidates);
  initialize_score(
      static_cast<uint32_t>(this->candidates.size()),
      interval_size, average_candidates, interval_merit, target_merit);
  mpz_init_set(this->mpz_gap_start, mpz_gap_start);
}

/* Create a lightweight packed candidate for Top-K scheduling. */
GapCandidate::GapCandidate(uint32_t nonce,
                           uint64_t target,
                           mpz_t mpz_gap_start,
                           uint32_t candidate_count,
                           uint32_t interval_size,
                           double average_candidates,
                           double interval_merit,
                           double target_merit) {
  this->nonce = nonce;
  this->target = target;
  this->start_row = 0u;
  this->gap_start_materialized = true;
  initialize_score(
      candidate_count, interval_size, average_candidates,
      interval_merit, target_merit);
  mpz_init_set(this->mpz_gap_start, mpz_gap_start);
}

GapCandidate::GapCandidate(
    uint32_t nonce,
    uint64_t target,
    const shared_ptr<const GapCandidateStartContext>& start_context,
    uint64_t start_row,
    uint32_t candidate_count,
    uint32_t interval_size,
    double average_candidates,
    double interval_merit,
    double target_merit) {
  this->nonce = nonce;
  this->target = target;
  this->start_context = start_context;
  this->start_row = start_row;
  this->gap_start_materialized = false;
  initialize_score(
      candidate_count, interval_size, average_candidates,
      interval_merit, target_merit);
  mpz_init(this->mpz_gap_start);
}

GapCandidate::GapCandidate(uint32_t nonce,
                           uint64_t target,
                           mpz_t mpz_gap_start,
                           const uint64_t *packed_composite,
                           size_t packed_words,
                           uint32_t candidate_count,
                           uint32_t interval_size,
                           double average_candidates,
                           double interval_merit,
                           double target_merit) {
  this->nonce = nonce;
  this->target = target;
  this->start_row = 0u;
  this->gap_start_materialized = true;
  this->packed_composite.assign(
      packed_composite, packed_composite + packed_words);
  initialize_score(
      candidate_count, interval_size, average_candidates,
      interval_merit, target_merit);
  mpz_init_set(this->mpz_gap_start, mpz_gap_start);
}

void GapCandidate::store_packed_composite(
    const uint64_t *composite, size_t packed_words) {
  packed_composite.assign(composite, composite + packed_words);
}

void GapCandidate::set_compact_offset_universe(
    const shared_ptr<const vector<uint32_t> >& offsets) {
  compact_offset_universe = offsets;
}

void GapCandidate::materialize_gap_start() {
  if (gap_start_materialized)
    return;
  start_context->materialize(mpz_gap_start, start_row);
  start_context.reset();
  gap_start_materialized = true;
}

void GapCandidate::materialize_candidates() {
  materialize_gap_start();
  if (packed_composite.empty())
    return;
  candidates.reserve(n_candidates);
  if (compact_offset_universe.get() != NULL) {
    candidates.clear();
    for (size_t index = 0;
         index < compact_offset_universe->size(); ++index) {
      if ((packed_composite[index >> 6] &
           (UINT64_C(1) << (index & 63u))) == 0u)
        candidates.push_back((*compact_offset_universe)[index]);
    }
  } else {
    gapcoin::combined_crt::extract_odd_candidates(
        packed_composite.data(), interval_size, &candidates);
  }
  vector<uint64_t>().swap(packed_composite);
  compact_offset_universe.reset();
}

GapCandidate::~GapCandidate() {
  mpz_clear(mpz_gap_start);
}
