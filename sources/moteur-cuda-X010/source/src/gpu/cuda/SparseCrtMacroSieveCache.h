#pragma once

#include <cstdint>

namespace gapminer_cuda_detail {

enum class SparseCrtMacroSieveAction : uint8_t {
  kLegacy = 0u,
  kProduce = 1u,
  kServe = 2u
};

struct SparseCrtMacroSieveKey {
  uint64_t binding_epoch = 0u;
  uint64_t hazard_space = 0u;
  uint32_t consumer_rows = 0u;
  uint32_t window_size = 0u;
  uint32_t bitmap_words = 0u;
  uint32_t sparse_bitmap_words = 0u;
  uint32_t sparse_rank_count = 0u;
  uint32_t dividing_prime_count = 0u;
  uint32_t active_sieve_primes = 0u;
  uint32_t combined_first_prime = 0u;
  uint32_t sieve_core_tag = 0u;
};

inline bool operator==(const SparseCrtMacroSieveKey &a,
                       const SparseCrtMacroSieveKey &b) {
  return a.binding_epoch == b.binding_epoch &&
      a.hazard_space == b.hazard_space &&
      a.consumer_rows == b.consumer_rows &&
      a.window_size == b.window_size &&
      a.bitmap_words == b.bitmap_words &&
      a.sparse_bitmap_words == b.sparse_bitmap_words &&
      a.sparse_rank_count == b.sparse_rank_count &&
      a.dividing_prime_count == b.dividing_prime_count &&
      a.active_sieve_primes == b.active_sieve_primes &&
      a.combined_first_prime == b.combined_first_prime &&
      a.sieve_core_tag == b.sieve_core_tag;
}

struct SparseCrtMacroSievePlan {
  SparseCrtMacroSieveAction action;
  uint32_t slice;
  uint32_t marking_rows;
};

class SparseCrtMacroSieveCache {
 public:
  static constexpr uint32_t kConsumerRows = 32u;
  static constexpr uint32_t kDefaultProducerRows = 1024u;
  static constexpr uint32_t kMinimumProducerRows = 128u;
  static constexpr uint32_t kMaximumProducerRows = 4096u;

  static bool supports_producer_rows(uint32_t producer_rows) {
    return producer_rows >= kMinimumProducerRows &&
        producer_rows <= kMaximumProducerRows &&
        (producer_rows & (producer_rows - 1u)) == 0u &&
        producer_rows % kConsumerRows == 0u;
  }

  /*
   * Configuration is process-local and immutable during a producer/consumer
   * transaction.  Reconfiguration always drops an in-flight or published
   * cache so a slice can never be interpreted with a different geometry.
   */
  bool configure_producer_rows(uint32_t producer_rows) {
    if (!supports_producer_rows(producer_rows)) {
      invalidate();
      return false;
    }
    if (producer_rows_ != producer_rows) {
      invalidate();
      producer_rows_ = producer_rows;
    }
    return true;
  }

  uint32_t producer_rows() const { return producer_rows_; }
  uint32_t slice_count() const {
    return producer_rows_ / kConsumerRows;
  }

  void invalidate() {
    valid_ = false;
    pending_ = false;
    producer_origin_ = 0u;
    pending_origin_ = 0u;
    next_slice_ = 0u;
    key_ = SparseCrtMacroSieveKey{};
    pending_key_ = SparseCrtMacroSieveKey{};
  }

  bool valid() const { return valid_; }
  bool producer_pending() const { return pending_; }

  SparseCrtMacroSievePlan plan(bool enabled,
                               bool cancelled,
                               uint64_t origin,
                               const SparseCrtMacroSieveKey &key) {
    if (!enabled || cancelled || !consumer_eligible(origin, key)) {
      invalidate();
      return legacy();
    }
    if (valid_) {
      const uint64_t expected_delta =
          static_cast<uint64_t>(next_slice_) * kConsumerRows;
      if (!(key_ == key) || next_slice_ >= slice_count() ||
          origin < producer_origin_ ||
          origin - producer_origin_ != expected_delta) {
        invalidate();
        return legacy();
      }
      const uint32_t slice = next_slice_++;
      if (next_slice_ == slice_count())
        invalidate();
      return SparseCrtMacroSievePlan{
          SparseCrtMacroSieveAction::kServe, slice, kConsumerRows};
    }

    // A second plan before commit is a broken caller transaction.  Route the
    // current batch through the exhaustive legacy path and discard the token.
    if (pending_) {
      invalidate();
      return legacy();
    }

    if (!producer_eligible(origin, key))
      return legacy();

    // The producer is deliberately not made visible here.  This exact token
    // is invalidated by cancel/rebind and must be consumed after success.
    pending_ = true;
    pending_key_ = key;
    pending_origin_ = origin;
    return SparseCrtMacroSievePlan{
        SparseCrtMacroSieveAction::kProduce, 0u, producer_rows_};
  }

  bool commit_producer(uint64_t origin,
                       const SparseCrtMacroSieveKey &key) {
    if (!pending_ || pending_origin_ != origin ||
        !(pending_key_ == key) || !producer_eligible(origin, key)) {
      invalidate();
      return false;
    }
    pending_ = false;
    pending_origin_ = 0u;
    pending_key_ = SparseCrtMacroSieveKey{};
    valid_ = true;
    key_ = key;
    producer_origin_ = origin;
    next_slice_ = 1u;
    return true;
  }

 private:
  static bool consumer_eligible(uint64_t origin,
                                const SparseCrtMacroSieveKey &key) {
    return key.binding_epoch != 0u &&
        key.consumer_rows == kConsumerRows &&
        key.sparse_bitmap_words != 0u &&
        key.sparse_rank_count != 0u &&
        key.hazard_space >= kConsumerRows &&
        origin <= key.hazard_space - kConsumerRows;
  }

  bool producer_eligible(uint64_t origin,
                         const SparseCrtMacroSieveKey &key) const {
    return consumer_eligible(origin, key) &&
        key.hazard_space >= producer_rows_ &&
        origin <= key.hazard_space - producer_rows_;
  }

  static SparseCrtMacroSievePlan legacy() {
    return SparseCrtMacroSievePlan{
        SparseCrtMacroSieveAction::kLegacy, 0u, kConsumerRows};
  }

  bool valid_ = false;
  bool pending_ = false;
  SparseCrtMacroSieveKey key_{};
  SparseCrtMacroSieveKey pending_key_{};
  uint64_t producer_origin_ = 0u;
  uint64_t pending_origin_ = 0u;
  uint32_t next_slice_ = 0u;
  uint32_t producer_rows_ = kDefaultProducerRows;
};

}  // namespace gapminer_cuda_detail
