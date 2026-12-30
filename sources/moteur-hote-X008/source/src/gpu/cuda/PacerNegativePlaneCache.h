#pragma once

#include <cstdint>

namespace gapminer_cuda_detail {

/*
 * A tail transaction owns a producer bitmap for one or more row consumers.
 * The cache is deliberately host-side state only; the bitmap is owned by the
 * CUDA pipeline.  A cache hit is valid only while every part of the exact
 * row/rank coordinate contract is unchanged.  512/4096 remains the default
 * PACER geometry, but live dense jobs are allowed to authenticate their
 * actual consumer extent (for example 2955 rows) without a dormant geometry
 * gate.
 */
enum class PacerNegativePlaneAction : uint8_t {
  kLegacy = 0u,
  kProduce = 1u,
  kServe = 2u
};

struct PacerNegativePlaneKey {
  uint64_t binding_epoch = 0u;
  uint64_t generation = 0u;
  uint64_t hazard_space = 0u;
  uint32_t consumer_rows = 0u;
  uint32_t producer_rows = 0u;
  uint32_t window_size = 0u;
  uint32_t bitmap_words = 0u;
  uint32_t rank_count = 0u;
  uint32_t first_record = 0u;
  uint32_t record_count = 0u;
  uint32_t base_mod8 = 0u;
  uint32_t step_mod8 = 0u;
};

inline bool operator==(const PacerNegativePlaneKey &left,
                       const PacerNegativePlaneKey &right) {
  return left.binding_epoch == right.binding_epoch &&
      left.generation == right.generation &&
      left.hazard_space == right.hazard_space &&
      left.consumer_rows == right.consumer_rows &&
      left.producer_rows == right.producer_rows &&
      left.window_size == right.window_size &&
      left.bitmap_words == right.bitmap_words &&
      left.rank_count == right.rank_count &&
      left.first_record == right.first_record &&
      left.record_count == right.record_count &&
      left.base_mod8 == right.base_mod8 &&
      left.step_mod8 == right.step_mod8;
}

struct PacerNegativePlanePlan {
  PacerNegativePlaneAction action = PacerNegativePlaneAction::kLegacy;
  uint32_t slice = 0u;
  uint32_t marking_rows = 0u;
};

class PacerNegativePlaneCache {
 public:
  static constexpr uint32_t kConsumerRows = 512u;
  static constexpr uint32_t kProducerRows = 4096u;

  PacerNegativePlaneCache() = default;

  bool configure(uint32_t consumer_rows, uint32_t producer_rows) {
    if (consumer_rows == 0u || producer_rows < consumer_rows ||
        producer_rows % consumer_rows != 0u) {
      invalidate();
      return false;
    }
    if (consumer_rows_ != consumer_rows || producer_rows_ != producer_rows) {
      invalidate();
      consumer_rows_ = consumer_rows;
      producer_rows_ = producer_rows;
    }
    return true;
  }

  uint32_t consumer_rows() const { return consumer_rows_; }
  uint32_t producer_rows() const { return producer_rows_; }
  uint32_t slice_count() const { return producer_rows_ / consumer_rows_; }

  void invalidate() {
    valid_ = false;
    pending_ = false;
    producer_origin_ = 0u;
    pending_origin_ = 0u;
    next_slice_ = 0u;
    key_ = PacerNegativePlaneKey{};
    pending_key_ = PacerNegativePlaneKey{};
  }

  bool valid() const { return valid_; }
  bool producer_pending() const { return pending_; }
  uint32_t next_slice() const { return next_slice_; }

  PacerNegativePlanePlan plan(bool enabled,
                              bool cancelled,
                              uint64_t origin,
                              const PacerNegativePlaneKey &key) {
    if (!enabled || cancelled || !eligible(key)) {
      invalidate();
      return legacy();
    }

    if (valid_) {
      const uint64_t expected_delta =
          static_cast<uint64_t>(next_slice_) * consumer_rows_;
      if (!(key_ == key) || next_slice_ >= slice_count() ||
          origin < producer_origin_ ||
          origin - producer_origin_ != expected_delta) {
        invalidate();
        return legacy();
      }
      const uint32_t slice = next_slice_++;
      if (next_slice_ == slice_count())
        invalidate();
      return PacerNegativePlanePlan{
          PacerNegativePlaneAction::kServe, slice, consumer_rows_};
    }

    if (pending_) {
      invalidate();
      return legacy();
    }

    if (key.hazard_space < producer_rows_ ||
        origin > key.hazard_space - producer_rows_)
      return legacy();

    pending_ = true;
    pending_origin_ = origin;
    pending_key_ = key;
    return PacerNegativePlanePlan{
        PacerNegativePlaneAction::kProduce, 0u, producer_rows_};
  }

  bool commit_producer(uint64_t origin,
                       const PacerNegativePlaneKey &key) {
    if (!pending_ || pending_origin_ != origin ||
        !(pending_key_ == key) || key.hazard_space < producer_rows_ ||
        origin > key.hazard_space - producer_rows_) {
      invalidate();
      return false;
    }
    pending_ = false;
    pending_origin_ = 0u;
    pending_key_ = PacerNegativePlaneKey{};
    valid_ = true;
    key_ = key;
    producer_origin_ = origin;
    next_slice_ = 1u;
    return true;
  }

 private:
  bool eligible(const PacerNegativePlaneKey &key) const {
    return key.binding_epoch != 0u && key.generation != 0u &&
        key.consumer_rows == consumer_rows_ &&
        key.producer_rows == producer_rows_ && key.window_size != 0u &&
        key.bitmap_words != 0u && key.rank_count != 0u &&
        key.record_count != 0u;
  }

  PacerNegativePlanePlan legacy() const {
    return PacerNegativePlanePlan{
        PacerNegativePlaneAction::kLegacy, 0u, consumer_rows_};
  }

  bool valid_ = false;
  bool pending_ = false;
  PacerNegativePlaneKey key_{};
  PacerNegativePlaneKey pending_key_{};
  uint64_t producer_origin_ = 0u;
  uint64_t pending_origin_ = 0u;
  uint32_t next_slice_ = 0u;
  uint32_t consumer_rows_ = kConsumerRows;
  uint32_t producer_rows_ = kProducerRows;
};

}  // namespace gapminer_cuda_detail
