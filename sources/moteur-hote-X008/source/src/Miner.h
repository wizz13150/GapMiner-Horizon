/**
 * Header file of a Gapcoin miner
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
#ifndef __MINER_H__
#define __MINER_H__
#include <memory>
#include <pthread.h>
#include <string>
#include "BlockHeader.h"
#include "PoWCore/src/Sieve.h"
#ifndef CPU_ONLY
#include "HybridSieve.h"
#endif
#include "ChineseSieve.h"
#ifdef GAPMINER_GPU_HOST
#include "gpu/integration/GpuMiningAdapter.h"
#endif


class Miner {

  public:

    /* create a new miner */
    Miner(uint64_t sieve_size, 
          uint64_t sieve_primes, 
          int n_threads,
          bool use_gpu_mode,
          bool use_crt_mode,
          unsigned crt_fermat_threads,
          const std::string &crt_file,
          const std::wstring &gpu_plugin_path,
          uint32_t gpu_ordinal,
          uint32_t gpu_crt_rows_per_batch,
          uint64_t scientific_search_target_q48);

    /* delete a miner */
    ~Miner();

    /* start processing */
    void start(BlockHeader *header);

    /* stops all threads and waits until they are finished */
    void stop();

    /* updates the BlockHeader for all threads */
    bool update_header(BlockHeader *header);

    /**
     * returns the average primes per seconds
     */
    double avg_primes_per_sec();

    /**
     * returns the primes per seconds
     */
    double primes_per_sec();

    /**
     * returns the prime gaps per second
     */
    double gaps_per_second();

    /**
     * returns average the prime gaps per second
     */
    double avg_gaps_per_second();

    /**
     * returns the prime tests per second
     */
    double tests_per_second();

    /**
     * returns average the prime tests per second
     */
    double avg_tests_per_second();

#ifdef GAPMINER_GPU_HOST
    /* Exact executor snapshot used by the shared CPU/GPU detailed display. */
    gapminer::gpu::miner::GpuMiningEngineSnapshot gpu_crt_snapshot() const;

    /*
     * Historical GapMiner model weight for one completed CRT interval.
     * This is deliberately separate from physical PRP/s and intervals/s.
     */
    double gpu_crt_legacy_pps_per_interval() const;
#endif

    /* returns the current target difficulty (0 if unavailable) */
    uint64_t get_target_difficulty();

    /* returns a signature for current work template (0 if unavailable) */
    uint64_t get_work_signature();

    /**
     * returns the percent we have already calculated form the current share
     */
    double next_share_percent();

    /**
     * returns whether this is running
     */
    bool started();

    /* return the crt status */
    double get_crt_status();

  private:
    
    /* number of fermat threads */
    int fermat_threads;

    /* sieve size */
    uint64_t sieve_size;

    /* sieve primes */
    uint64_t sieve_primes;

    /* number of threads */
    int n_threads;

    /* indicates if this should run */
    bool running;

    /* indicates if this is started */
    bool is_started;

    /* indicates if we should use Chinese Remainder theorem or not */
    bool use_chinese;

    /* Resolved CRT geometry.  This is never read back from CLI state. */
    std::string crt_file;

    /* Zero inherits each live network target; never used for validation. */
    uint64_t scientific_search_target_q48;

#ifdef GAPMINER_GPU_HOST
    /* GPU-CRT owns its own CUDA workers; no legacy CPU CRT worker is created. */
    bool use_gpu_crt;
    std::unique_ptr<gapminer::gpu::integration::GpuMiningAdapter> gpu_crt_adapter;
    std::wstring gpu_crt_plugin_path;
    uint64_t gpu_crt_target;
    uint64_t gpu_crt_work_signature;
    uint32_t gpu_crt_interval_size;
    uint32_t gpu_crt_candidate_count;
    double gpu_crt_average_candidates;
    uint16_t gpu_crt_active_shift;
#endif

#ifndef CPU_ONLY
    /* indicates if we should use gpu or not */
    bool use_gpu;
#endif    

    /* synchronization mutex */
    static pthread_mutex_t mutex;       

    /* the threads of this */
    pthread_t *threads;
    
    /* thread arguments */
    class ThreadArgs {
      
      public:

        /* id of this thread */
        int id;

        /* number of threads */
        int n_threads;

        /* indicates if this should run */
        bool *running;

        /* the Block header to mine for */
        BlockHeader *header;

        /* the ChineseSieve for this */
        ChineseSieve *csieve;

#ifndef CPU_ONLY
        /* the HybridSieve for this */
        HybridSieve *hsieve;
#endif        

        /* the Sieve for this */
        Sieve *sieve;

        bool use_gpu;
        bool use_chinese;
        unsigned fermat_threads;
        uint64_t scientific_search_target_q48;

        /* create a new ThreadArgs */
        ThreadArgs(int id, 
                   int n_threads,
                   bool *running, 
                   BlockHeader *header,
                   bool use_gpu_mode,
                   bool use_chinese_mode,
                   unsigned cpu_fermat_threads,
                   uint64_t scientific_search_target_q48);
    };

    /* the thread args of this */
    ThreadArgs **args;

    /* the actual miner thread */
    static void *miner(void *args);
};

#endif /* __MINER_H__ */
