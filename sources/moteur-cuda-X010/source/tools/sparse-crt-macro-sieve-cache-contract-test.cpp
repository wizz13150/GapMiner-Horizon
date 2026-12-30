#include "../src/gpu/cuda/SparseCrtMacroSieveCache.h"

#include <cstdlib>
#include <iostream>

namespace {
using gapminer_cuda_detail::SparseCrtMacroSieveAction;
using gapminer_cuda_detail::SparseCrtMacroSieveCache;
using gapminer_cuda_detail::SparseCrtMacroSieveKey;
using gapminer_cuda_detail::SparseCrtMacroSievePlan;

void require(bool value, const char *message) {
  if (!value) {
    std::cerr << "FAIL " << message << '\n';
    std::exit(1);
  }
}

SparseCrtMacroSieveKey key(uint64_t hazard_space = 8192u) {
  SparseCrtMacroSieveKey value;
  value.binding_epoch = 1u;
  value.hazard_space = hazard_space;
  value.consumer_rows = SparseCrtMacroSieveCache::kConsumerRows;
  value.window_size = 11127u;
  value.bitmap_words = 348u;
  value.sparse_bitmap_words = 24u;
  value.sparse_rank_count = 749u;
  value.dividing_prime_count = 74u;
  value.active_sieve_primes = 1000000u;
  value.combined_first_prime = 4096u;
  value.sieve_core_tag = 1u;
  return value;
}

void require_action(const SparseCrtMacroSievePlan &plan,
                    SparseCrtMacroSieveAction action,
                    uint32_t slice,
                    uint32_t rows,
                    const char *message) {
  require(plan.action == action && plan.slice == slice &&
              plan.marking_rows == rows,
          message);
}

void begin_and_commit(SparseCrtMacroSieveCache &cache,
                      uint64_t origin,
                      const SparseCrtMacroSieveKey &value) {
  require_action(cache.plan(true, false, origin, value),
                 SparseCrtMacroSieveAction::kProduce,
                 0u,
                 cache.producer_rows(),
                 "producer plan");
  require(!cache.valid(), "producer must not publish before commit");
  require(cache.producer_pending(), "producer token pending");
  require(cache.commit_producer(origin, value), "producer commit");
  require(!cache.producer_pending(), "producer token consumed");
  require(cache.valid(), "producer cache published");
}

void verify_geometry(uint32_t producer_rows) {
  SparseCrtMacroSieveCache cache;
  require(cache.configure_producer_rows(producer_rows),
          "supported producer geometry");
  require(cache.producer_rows() == producer_rows,
          "selected producer rows");
  require(cache.slice_count() ==
              producer_rows / SparseCrtMacroSieveCache::kConsumerRows,
          "derived slice count");

  const uint64_t origin = 17u;
  const SparseCrtMacroSieveKey exact = key(origin + producer_rows);
  begin_and_commit(cache, origin, exact);
  for (uint32_t slice = 1u; slice < cache.slice_count(); ++slice) {
    require_action(
        cache.plan(
            true,
            false,
            origin + static_cast<uint64_t>(slice) *
                         SparseCrtMacroSieveCache::kConsumerRows,
            exact),
        SparseCrtMacroSieveAction::kServe,
        slice,
        SparseCrtMacroSieveCache::kConsumerRows,
        "ordered exact slice");
  }
  require(!cache.valid(), "last slice consumes cache");

  SparseCrtMacroSieveCache short_tail;
  require(short_tail.configure_producer_rows(producer_rows),
          "short-tail geometry");
  require_action(short_tail.plan(
                     true, false, origin, key(origin + producer_rows - 1u)),
                 SparseCrtMacroSieveAction::kLegacy,
                 0u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "one-row-short tail fails open");
}

void verify_transaction_guards() {
  SparseCrtMacroSieveCache cache;
  require(cache.configure_producer_rows(128u), "guard geometry");

  require_action(cache.plan(false, false, 0u, key()),
                 SparseCrtMacroSieveAction::kLegacy,
                 0u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "feature defaults off at call site");

  begin_and_commit(cache, 0u, key());
  require_action(cache.plan(true, false, 64u, key()),
                 SparseCrtMacroSieveAction::kLegacy,
                 0u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "origin discontinuity fails open");
  require(!cache.valid(), "discontinuity invalidates");

  begin_and_commit(cache, 128u, key());
  require_action(cache.plan(true, true, 160u, key()),
                 SparseCrtMacroSieveAction::kLegacy,
                 0u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "cancel fails open");
  require(!cache.valid(), "cancel invalidates");

  begin_and_commit(cache, 256u, key());
  SparseCrtMacroSieveKey rebound = key();
  ++rebound.binding_epoch;
  require_action(cache.plan(true, false, 288u, rebound),
                 SparseCrtMacroSieveAction::kLegacy,
                 0u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "binding change fails open");
  require(!cache.valid(), "binding change invalidates");

  require_action(cache.plan(true, false, 0u, key()),
                 SparseCrtMacroSieveAction::kProduce,
                 0u,
                 128u,
                 "pending reconfiguration setup");
  require(cache.configure_producer_rows(256u),
          "runtime reconfiguration");
  require(!cache.producer_pending() && !cache.valid(),
          "reconfiguration invalidates transaction");
  require(!cache.commit_producer(0u, key()),
          "old producer token cannot cross geometry");

  begin_and_commit(cache, 0u, key());
  require(!cache.configure_producer_rows(96u),
          "unsupported geometry rejected");
  require(!cache.valid() && !cache.producer_pending(),
          "invalid geometry fails open");
  require(cache.producer_rows() == 256u,
          "invalid geometry is never installed");
}

void verify_pacer_prefix_key() {
  SparseCrtMacroSieveCache cache;
  require(cache.configure_producer_rows(512u),
          "PACER prefix producer geometry");
  SparseCrtMacroSieveKey prefix = key(4096u);
  prefix.window_size = 11318u;
  prefix.bitmap_words = 24u;
  prefix.sparse_bitmap_words = 24u;
  prefix.sparse_rank_count = 761u;
  prefix.dividing_prime_count = 74u;
  prefix.active_sieve_primes = 262144u;
  prefix.combined_first_prime = 4096u;
  prefix.sieve_core_tag = 4u;

  begin_and_commit(cache, 0u, prefix);
  require_action(cache.plan(true, false, 32u, prefix),
                 SparseCrtMacroSieveAction::kServe,
                 1u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "PACER prefix exact second slice");

  SparseCrtMacroSieveKey changed_prefix = prefix;
  changed_prefix.active_sieve_primes = 65536u;
  require_action(cache.plan(true, false, 64u, changed_prefix),
                 SparseCrtMacroSieveAction::kLegacy,
                 0u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "PACER prefix depth change fails open");
  require(!cache.valid(), "PACER prefix key mismatch invalidates");

  begin_and_commit(cache, 512u, prefix);
  SparseCrtMacroSieveKey changed_ranks = prefix;
  changed_ranks.sparse_rank_count = 760u;
  require_action(cache.plan(true, false, 544u, changed_ranks),
                 SparseCrtMacroSieveAction::kLegacy,
                 0u,
                 SparseCrtMacroSieveCache::kConsumerRows,
                 "PACER probe-domain change fails open");
  require(!cache.valid(), "PACER probe-domain mismatch invalidates");
}
}  // namespace

int main() {
  require(SparseCrtMacroSieveCache().producer_rows() == 1024u,
          "current default producer geometry");

  const uint32_t supported[] = {128u, 256u, 512u, 1024u, 2048u, 4096u};
  for (const uint32_t producer_rows : supported) {
    require(SparseCrtMacroSieveCache::supports_producer_rows(producer_rows),
            "supported row selector");
    verify_geometry(producer_rows);
  }

  const uint32_t unsupported[] = {0u, 32u, 96u, 129u, 8192u};
  for (const uint32_t producer_rows : unsupported) {
    require(!SparseCrtMacroSieveCache::supports_producer_rows(producer_rows),
            "unsupported row selector");
  }

  verify_transaction_guards();
  verify_pacer_prefix_key();
  std::cout << "PASS sparse CRT runtime macro geometry contract"
            << " default_rows="
            << SparseCrtMacroSieveCache::kDefaultProducerRows
            << " min_rows="
            << SparseCrtMacroSieveCache::kMinimumProducerRows
            << " max_rows="
            << SparseCrtMacroSieveCache::kMaximumProducerRows
            << '\n';
  return 0;
}
