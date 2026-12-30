/**
 * Implementation of GapMiners pow processing functionality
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
#include <stdlib.h>
#include <stdio.h>
#include <inttypes.h>
#include <iomanip>
#include <vector>
#include "PoWCore/src/PoWProcessor.h"
#include "PoWCore/src/PoW.h"
#include "BlockHeader.h"
#include "ShareProcessor.h"
#include "Rpc.h"
#include "GbtWorkBridge.h"
#include "utils.h"
#include "Opts.h"
#include "Stratum.h"
#include "ResultJournal.h"
#include "ConsoleDisplay.h"

using namespace std;


/* synchronization mutexes */
pthread_mutex_t ShareProcessor::queue_mutex    = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t ShareProcessor::wait_mutex     = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t ShareProcessor::creation_mutex = PTHREAD_MUTEX_INITIALIZER;

/* indicates if this was initialized */
bool ShareProcessor::initialized = false;

/* indicates that the share thread is running */
bool ShareProcessor::running = true;

/* this will be a singleton */
ShareProcessor *ShareProcessor::only_instance = NULL;


/* return the only instance of this */
ShareProcessor *ShareProcessor::get_processor() {

  log_str("returning only instance", LOG_D);
  pthread_mutex_lock(&creation_mutex);
  if (!initialized) {
    initialized   = true;
    only_instance = new ShareProcessor();
  }
  pthread_mutex_unlock(&creation_mutex);

  return only_instance;
}

/* run clean up */
void ShareProcessor::cleanup() {

  log_str("cleanup", LOG_D);
  pthread_mutex_lock(&creation_mutex);
  if (initialized) {
    initialized = false;
    delete only_instance;
    only_instance = NULL;
  }
  pthread_mutex_unlock(&creation_mutex);
}

/**
 * Processes a given PoW
 */
bool ShareProcessor::process(PoW *pow) {
  
  log_str("processing pow with target: " + itoa(pow->get_target()) +
      " and nonce: " + itoa(pow->get_nonce()) + 
      " and difficulty: " + itoa(pow->difficulty()), LOG_D);

  /* stop sieve if we mine stales */
  bool stop_sieveing = true;

  if (header != NULL) {
    BlockHeader *cur = get_header_from(pow);
 
    /* is PoW for the current hash */
    if (cur != NULL) {
      ResultJournal::instance().record_pow(
          "queued_before_memory_enqueue", *pow, "share_processor");
      const double exact_merit =
          static_cast<double>(pow->merit()) / TWO_POW48;
      pthread_mutex_lock(&io_mutex);
      gapminer::console::set_tone(
          exact_merit >= 30.0 ? gapminer::console::Tone::kHighMerit
                              : gapminer::console::Tone::kAccent);
      cout << get_time() << "EXACT GAP | M" << fixed << setprecision(6)
           << exact_merit << " | length " << pow->gap_len()
           << " | shift " << pow->get_shift()
           << " | queued for submission" << endl;
      gapminer::console::reset_tone();
      pthread_mutex_unlock(&io_mutex);
      pthread_mutex_lock(&queue_mutex);
      shares.push(cur);
 
      if (!running) {
        running = true;
 
        /* wake up share thread */
        pthread_mutex_unlock(&wait_mutex);
      }
      pthread_mutex_unlock(&queue_mutex);
      
      stop_sieveing = false;
    } else {
      ResultJournal::instance().record_pow(
          "stale_before_queue", *pow, "share_processor");
      gapminer::console::record_stale();
      gapminer::console::record_share_history(
          gapminer::console::ShareOutcome::kStale,
          static_cast<double>(pow->difficulty()) / TWO_POW48);
      log_str("got stale pow", LOG_W);
    }
  }

  return stop_sieveing;
}

/* updates the current block header */
void ShareProcessor::update_header(BlockHeader *header) {
  log_str("updating BlockHeader", LOG_D);
  pthread_mutex_lock(&queue_mutex);
  
  /* discard now obsolete shares */
  while (!shares.empty()) {
    BlockHeader *cur = shares.front();
    shares.pop();
    ResultJournal::instance().record_block(
        "queue_discarded_template_change", cur, "share_processor");
    gapminer::console::record_stale();
    gapminer::console::record_share_history(
        gapminer::console::ShareOutcome::kStale,
        static_cast<double>(cur->get_pow().difficulty()) / TWO_POW48);
    delete cur;
  }

  if (header != NULL)
    delete this->header;

  this->header = header->clone();

  pthread_mutex_unlock(&queue_mutex);
}

/* private constructor to allow only one instance */
ShareProcessor::ShareProcessor() {
  log_str("creating", LOG_D);
  this->header = NULL;

  /* lock the shares thread */
  pthread_mutex_lock(&wait_mutex);
  
  pthread_create(&thread, NULL, share_processor, (void *) &shares);
}

/* private destructor */
ShareProcessor::~ShareProcessor() {
  log_str("deleting", LOG_D);
  pthread_mutex_lock(&queue_mutex);

  /* clear shares */
  while (!shares.empty()) {
    BlockHeader *cur = shares.front();
    shares.pop();
    ResultJournal::instance().record_block(
        "queue_discarded_shutdown", cur, "share_processor");
    delete cur;
  }

  pthread_mutex_unlock(&queue_mutex);

  pthread_join(thread, NULL);

  if (header != NULL)
    delete header;
}

/* thread which processes the share queue */
void *ShareProcessor::share_processor(void *args) {

  log_str("share_processor thread started", LOG_D);
  queue<BlockHeader *> *shares = (queue<BlockHeader *> *) args;
  BlockHeader *cur;
  Rpc *rpc = NULL;
  Stratum *stratum = NULL;
  bool has_stratum = Opts::get_instance()->has_stratum();
  std::string last_accepted_parent;

  if (has_stratum)
    stratum = Stratum::get_instance();
  else
    rpc = Rpc::get_instance();

  while (initialized) {
    
    /* get the next share to process */
    pthread_mutex_lock(&queue_mutex);

    /* break if nothing to do */
    if (shares->empty()) {
      running = false;
      pthread_mutex_unlock(&queue_mutex);

      /* wait till we get aroused */
      pthread_mutex_lock(&wait_mutex);
      continue;
    } else {

      cur = shares->front();
      shares->pop();
      pthread_mutex_unlock(&queue_mutex);
    }

    // A second block on a parent we just mined cannot extend that accepted
    // branch. Keep its scientific discovery journaled, but do not submit it
    // as another network block while the next template is being fetched.
    const std::string parent(
        reinterpret_cast<const char*>(cur->hash_prev_block), 32);
    if (!has_stratum && GbtWorkBridge::enabled() &&
        !last_accepted_parent.empty() && parent == last_accepted_parent) {
      ResultJournal::instance().record_block(
          "queue_discarded_after_accepted_parent", cur, "share_processor");
      gapminer::console::record_stale();
      gapminer::console::record_share_history(
          gapminer::console::ShareOutcome::kStale,
          static_cast<double>(cur->get_pow().difficulty()) / TWO_POW48);
      delete cur;
      continue;
    }


    /* send the share to server */
    if (has_stratum) {
      ResultJournal::instance().record_block(
          "pool_submission_started", cur, "stratum");
      gapminer::console::record_submitted();
      gapminer::console::record_share_history(
          gapminer::console::ShareOutcome::kSubmitted,
          static_cast<double>(cur->get_pow().difficulty()) / TWO_POW48);
      stratum->sendwork(cur);
      ResultJournal::instance().record_block(
          "pool_submission_delegated_pending_response", cur, "stratum");
    } else {

      /* submit share */
      ResultJournal::instance().record_block(
          "node_submission_started", cur, "rpc");
      gapminer::console::record_submitted();
      gapminer::console::record_share_history(
          gapminer::console::ShareOutcome::kSubmitted,
          static_cast<double>(cur->get_pow().difficulty()) / TWO_POW48);
      log_str("Submitting Share: " + itoa(cur->get_pow().difficulty()), LOG_D);
      bool accepted = rpc->sendwork(cur);
      const std::string rpc_result = GbtWorkBridge::enabled()
          ? GbtWorkBridge::last_submit_response() : std::string();
      const bool unknown = !accepted && GbtWorkBridge::enabled() &&
          (rpc_result == "inconclusive" ||
           rpc_result == "duplicate-inconclusive" ||
           rpc_result == "no_rpc_result" ||
           rpc_result == "missing_private_coinbase" ||
           rpc_result == "invalid_result");

      if (accepted) {
        if (GbtWorkBridge::enabled()) last_accepted_parent = parent;
        gapminer::console::record_accepted();
        gapminer::console::record_network_block();
      } else if (!unknown) {
        gapminer::console::record_rejected();
      }
      if (!unknown)
        gapminer::console::record_share_history(
            accepted ? gapminer::console::ShareOutcome::kAccepted
                     : gapminer::console::ShareOutcome::kRejected,
            static_cast<double>(cur->get_pow().difficulty()) / TWO_POW48);

      ResultJournal::instance().record_block(
          accepted ? "node_accepted_pending_canonical"
                   : unknown ? "node_submission_outcome_unknown"
                             : "node_rejected_or_stale",
          cur,
          "rpc");

      log_str("Found Share: " + itoa(cur->get_pow().difficulty()) +
              "  =>  " + (accepted ? "accepted" :
                            unknown ? "outcome unknown" : "rejected"), LOG_I);

      pthread_mutex_lock(&io_mutex);
      cout.precision(7);
      cout << get_time();
      cout << "Found Share: ";
      cout << fixed << (((double) cur->get_pow().difficulty()) 
                                        / TWO_POW48);
      cout << "  =>  ";
      gapminer::console::set_tone(
          accepted ? gapminer::console::Tone::kSuccess
                   : gapminer::console::Tone::kWarning);
      cout << (accepted ? "ACCEPTED" : unknown ? "UNKNOWN" : "REJECTED");
      gapminer::console::reset_tone();
      cout << endl;
      pthread_mutex_unlock(&io_mutex);
    }

    delete cur;
  }

  log_str("share_processor thread stopped", LOG_D);
  return NULL;
}

/**
 * test if share is for the current block
 * if true returns the adjusted Block,
 * else NULL
 */
BlockHeader *ShareProcessor::get_header_from(PoW *share) {

  log_str("getting header for pow with nonce: " + itoa(share->get_nonce()) +
          " and difficulty: " + itoa(share->difficulty()), LOG_D);
  pthread_mutex_lock(&queue_mutex);
  BlockHeader *cur = header->clone();
  pthread_mutex_unlock(&queue_mutex);

  cur->nonce = share->get_nonce(); 
  cur->shift = share->get_shift(); 
  share->get_adder(&cur->adder);

  mpz_t mpz_hhash, mpz_shash;
  mpz_init(mpz_hhash);
  mpz_init(mpz_shash);

  share->get_hash(mpz_shash);
  cur->get_hash(mpz_hhash);

  BlockHeader *ret = NULL;

  /* is share for the current hash */
  if (!mpz_cmp(mpz_shash, mpz_hhash))
    ret = cur;
  else {
    log_str("processed stale share", LOG_W);
    delete cur;
  }

  mpz_clear(mpz_shash);
  mpz_clear(mpz_hhash);

  return ret;
}
