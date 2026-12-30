/*
 * GapMiner GPU executor ABI v2.
 *
 * A fixed x64 C/POD boundary between the miner host and an optional CUDA
 * executor.  It is intentionally not ABI-compatible with the older opaque
 * v1 round-envelope experiment: v2 carries reviewed GPU work identity and
 * raw observations or an explicitly negotiated pinned-GMP630 PRP verdict,
 * but never a share, a primality proof, GMP state, or a consensus decision.
 *
 * The plugin entry point is:
 *
 *   gapminer_gpu_get_api_v2(GM_GPU_ABI_V2, &api)
 *
 * Every public structure begins with struct_size and abi_version.  Callers
 * must set both before passing a structure to the other side.  All reserved
 * fields and currently undefined work/geometry flags are zero in v2;
 * recipients must reject rather than ignore a non-zero value.
 */
#ifndef GAPMINER_GPU_ABI_V2_H
#define GAPMINER_GPU_ABI_V2_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  define GM_GPU_CALL __cdecl
#  define GM_GPU_EXPORT __declspec(dllexport)
#else
#  define GM_GPU_CALL
#  define GM_GPU_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GM_GPU_ABI_V2 UINT32_C(0x00020000)
#define GM_GPU_V2_WORD_ORDER_LE32 UINT32_C(1)

/*
 * Gapcoin encodes the source hash as eight LE32 words.  The current host
 * contract permits shifts through 1024 bits, so a reconstructed
 * (hash << shift) + adder fits in at most 8 + 1024/32 = 40 words.
 *
 * These maxima are ABI limits, not network limits.  A future larger
 * candidate representation requires ABI v3, rather than silent truncation.
 */
#define GM_GPU_V2_HEADER_HASH_WORDS UINT32_C(8)
#define GM_GPU_V2_MAX_SHIFT_BITS UINT32_C(1024)
#define GM_GPU_V2_MAX_ADDER_WORDS UINT32_C(32)
#define GM_GPU_V2_MAX_CANDIDATE_WORDS UINT32_C(40)
#define GM_GPU_V2_MAX_RECORDS_PER_RESULT UINT32_C(16)
/* Bounded so a host can fail closed before unbounded result buffering. */
#define GM_GPU_V2_MAX_CRT_SCAN_SPAN UINT32_C(1048576)
/*
 * geometry_flags has sixteen row-count bits.  Empty-row decisions fit up to
 * that representational limit in the existing fixed result payload.  Device
 * memory is a runtime scheduling concern, not an ABI truth.
 */
#define GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH UINT32_C(65535)
/* The legacy packed observation word has only eight local-row bits. */
#define GM_GPU_V2_MAX_COMPACT_CRT_ROWS_PER_BATCH UINT32_C(256)
/*
 * Fail-closed terminal decisions for one historical CRT row batch.  One bit
 * per row is stored in LE32 words at COMPACT_CRT_PAYLOAD_OFFSET.  A set bit
 * means the complete authenticated base-2 scan was EMPTY.  A clear bit means
 * NONEMPTY, so a zero-filled or truncated payload can never manufacture a
 * candidate-producing row.
 */
#define GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD UINT32_C(32)
#define GM_GPU_V2_MAX_CRT_ROW_DECISION_WORDS                         \
  ((GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH +                              \
    GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /                \
   GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD)
/* For at most 512 rows the historical frontier terminal bitmap lives in
 * blockers[16]. Larger batches use a zero-candidate terminal result and the
 * full compact payload beginning at candidates[]. The latter has room for
 * 2592 LE32 words, exceeding the 2048 needed by all 65535 encodable rows. */
#define GM_GPU_V2_MAX_CRT_FRONTIER_ROW_WORDS                       \
  GM_GPU_V2_MAX_CRT_ROW_DECISION_WORDS
#define GM_GPU_V2_MAX_CRT_FRONTIER_ROWS_PER_BATCH                  \
  GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH
/*
 * A negotiated compact CRT result reuses the otherwise mutually exclusive
 * candidate/blocker array storage without changing gm_gpu_result_v2.
 * Each LE32 word encodes one ordered row-batch observation:
 *
 *   bits  0..19: blocker_offset - result.scan_begin
 *   bits 20..27: hazard_index - result.hazard_index
 *   bits 28..31: zero (canonical reserved bits)
 *
 * MAX_CRT_SCAN_SPAN and MAX_CRT_ROWS_PER_BATCH make this representation
 * lossless.  The fixed 10,368-byte payload holds exactly 2,592 words.
 */
#define GM_GPU_V2_COMPACT_CRT_OFFSET_BITS UINT32_C(20)
#define GM_GPU_V2_COMPACT_CRT_OFFSET_MASK UINT32_C(0x000fffff)
#define GM_GPU_V2_COMPACT_CRT_ROW_SHIFT UINT32_C(20)
#define GM_GPU_V2_COMPACT_CRT_ROW_MASK UINT32_C(0x0ff00000)
#define GM_GPU_V2_COMPACT_CRT_RESERVED_MASK UINT32_C(0xf0000000)
#define GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET UINT32_C(144)
#define GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES UINT32_C(10368)
#define GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS UINT32_C(2592)
#define GM_GPU_V2_COMPACT_CRT_ENCODE(local_row, offset_delta)       \
  (((uint32_t)(local_row) << GM_GPU_V2_COMPACT_CRT_ROW_SHIFT) |    \
   (uint32_t)(offset_delta))
#define GM_GPU_V2_COMPACT_CRT_DECODE_ROW(word)                     \
  (((uint32_t)(word) & GM_GPU_V2_COMPACT_CRT_ROW_MASK) >>          \
   GM_GPU_V2_COMPACT_CRT_ROW_SHIFT)
#define GM_GPU_V2_COMPACT_CRT_DECODE_OFFSET_DELTA(word)            \
  ((uint32_t)(word) & GM_GPU_V2_COMPACT_CRT_OFFSET_MASK)

enum gm_gpu_status_v2 {
  GM_GPU_OK = 0,
  GM_GPU_E_INVALID_ARGUMENT = 1,
  GM_GPU_E_UNSUPPORTED = 2,
  GM_GPU_E_BUSY = 3,
  GM_GPU_E_STALE_GENERATION = 4,
  GM_GPU_E_NO_RESULT = 5,
  /* No loss-free result can be delivered; host must reject this round. */
  GM_GPU_E_OUTPUT_FULL = 6,
  GM_GPU_E_PROTOCOL = 7,
  GM_GPU_E_CANCELLED = 8,
  GM_GPU_E_INTERNAL = 9
};

enum gm_gpu_mode_v2 {
  GM_GPU_MODE_INDEPENDENT = 1,
  GM_GPU_MODE_CRT = 2
};

enum gm_gpu_capability_v2 {
  GM_GPU_CAP_DISCOVERY = UINT64_C(0x0000000000000001),
  GM_GPU_CAP_EXECUTOR = UINT64_C(0x0000000000000002),
  GM_GPU_CAP_GPU_CRT = UINT64_C(0x0000000000000004),
  GM_GPU_CAP_CANCELLATION = UINT64_C(0x0000000000000008),
  GM_GPU_CAP_COUNTERS = UINT64_C(0x0000000000000010),
  /* Test-only implementations must advertise this capability. */
  GM_GPU_CAP_SYNTHETIC_TEST = UINT64_C(0x0000000000000020),
  /*
   * Accepts consecutive CRT rows in one job and returns a complete,
   * authenticated blocker stream ordered by (hazard_index, offset).
   */
  GM_GPU_CAP_GPU_CRT_ROW_BATCH = UINT64_C(0x0000000000000040),
  /*
   * Accepts the opt-in GMP630_PRP job flag and can return blocker records
   * carrying the pinned GMP-6.3.0 CUDA predicate rather than raw base-2
   * observations.  Unknown/error batches must fall back to the raw stream.
   */
  GM_GPU_CAP_GPU_CRT_GMP630_PRP = UINT64_C(0x0000000000000080),
  /* Accepts the opt-in packed row/offset CRT observation stream. */
  GM_GPU_CAP_GPU_CRT_COMPACT_OBSERVATIONS =
      UINT64_C(0x0000000000000100),
  /* Accepts exact terminal EMPTY/NONEMPTY decisions for CRT row batches. */
  GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS =
      UINT64_C(0x0000000000000200),
  /* Accepts gm_gpu_job_v2::search_target_q48 as search policy. */
  GM_GPU_CAP_SEARCH_TARGET_Q48 = UINT64_C(0x0000000000000400),
  /*
   * Accepts an opt-in, complete CRT frontier-candidate stream.  Successful
   * chunks carry ordered candidate records; the terminal chunk additionally
   * carries the historical exact empty-row bitmap in blockers[] storage.
   */
  GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS =
      UINT64_C(0x0000000000000800),
  /*
   * Accepts an exact two-survivor ChineseSet as a certified endpoint-pair
   * row batch.  The executor tests the left endpoint first and may test the
   * right endpoint only after a positive left result.
   */
  GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS =
      UINT64_C(0x0000000000001000)
};

/*
 * ABI-compatible extension of geometry_flags.  The existing structure size
 * and every field offset remain unchanged.  When ROW_BATCH is absent the job
 * represents exactly one row, preserving the original v2 contract.  When it
 * is present, bits 8..23 contain one through MAX_CRT_ROWS_PER_BATCH
 * consecutive rows beginning at hazard_index.  A flagged one-row job is the
 * row-batch protocol (complete authenticated observation stream), distinct
 * from the unflagged legacy one-row protocol.  Bits outside the masks below
 * remain reserved and must be rejected.
 */
#define GM_GPU_CRT_GEOMETRY_ROW_BATCH UINT32_C(0x00000001)
#define GM_GPU_CRT_GEOMETRY_ROW_COUNT_SHIFT UINT32_C(8)
#define GM_GPU_CRT_GEOMETRY_ROW_COUNT_MASK UINT32_C(0x00ffff00)
#define GM_GPU_CRT_GEOMETRY_KNOWN_MASK                              \
  (GM_GPU_CRT_GEOMETRY_ROW_BATCH |                                 \
   GM_GPU_CRT_GEOMETRY_ROW_COUNT_MASK)
#define GM_GPU_CRT_GEOMETRY_ENCODE_ROW_COUNT(count)                \
  ((uint32_t)(count) << GM_GPU_CRT_GEOMETRY_ROW_COUNT_SHIFT)
#define GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(flags)                \
  (((uint32_t)(flags) & GM_GPU_CRT_GEOMETRY_ROW_COUNT_MASK) >>     \
   GM_GPU_CRT_GEOMETRY_ROW_COUNT_SHIFT)

enum gm_gpu_job_flag_v2 {
  /* The executor must report one complete negotiated result stream. */
  GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM = UINT32_C(0x00000001),
  /* The host may drop all observations from this job after cancellation. */
  GM_GPU_JOB_CANCELLABLE = UINT32_C(0x00000002),
  /*
   * Host accepts either a complete pinned-GMP630 probable-positive subset
   * marked on every successful result chunk, or a complete unmarked raw
   * base-2-positive fallback stream.  Partial filtering is forbidden.
   */
  GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS = UINT32_C(0x00000004),
  /* Host accepts packed row/offset observations in the fixed result payload. */
  GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS = UINT32_C(0x00000008),
  /* Host accepts one complete fail-closed EMPTY/NONEMPTY row bitmap. */
  GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS = UINT32_C(0x00000010),
  /*
   * Host accepts ordered exact CRT candidate records followed by one terminal
   * historical empty-row bitmap.  This format is mutually exclusive with the
   * blocker, compact, GMP630 and empty-row-only result formats.
   */
  GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES = UINT32_C(0x00000020),
  /*
   * Host has independently reconstructed exactly two CRT survivors in the
   * submitted half-open range.  They are scan_begin and scan_end-1.  Every
   * strict interior position has a proper CRT-factor witness.
   */
  GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS = UINT32_C(0x00000040)
};

enum gm_gpu_result_kind_v2 {
  GM_GPU_RESULT_NONE = 0,
  /* A non-terminal chunk of the job's negotiated blocker stream. */
  GM_GPU_RESULT_OBSERVATIONS = 1,
  /* The terminal chunk: the requested range/round is complete. */
  GM_GPU_RESULT_ROUND_COMPLETE = 2,
  GM_GPU_RESULT_CANCELLED = 3,
  GM_GPU_RESULT_STALE = 4,
  GM_GPU_RESULT_BACKEND_ERROR = 5
};

enum gm_gpu_result_flag_v2 {
  /*
   * This chunk filled the fixed arrays.  It is valid only with MORE and is
   * not permission to omit an observation; the executor must continue with
   * the next chunk.
   */
  GM_GPU_RESULT_FLAG_OUTPUT_FULL = UINT32_C(0x00000001),
  /* This output came from a fake/test executor and is never production work. */
  GM_GPU_RESULT_FLAG_TEST_ONLY = UINT32_C(0x00000002),
  /* The executor observed cancellation before completing the requested range. */
  GM_GPU_RESULT_FLAG_CANCELLED = UINT32_C(0x00000004),
  /* A later chunk for the same (generation, client_round_id) must follow. */
  GM_GPU_RESULT_FLAG_MORE = UINT32_C(0x00000008),
  /* No later chunk exists for the same (generation, client_round_id). */
  GM_GPU_RESULT_FLAG_TERMINAL = UINT32_C(0x00000010),
  /*
   * The complete CRT stream is the pinned GMP-6.3.0 probable-positive
   * subset.  This bit repeats on every successful chunk, including an empty
   * terminal chunk.  It is invalid on cancellation/stale/error controls.
   */
  GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED = UINT32_C(0x00000020),
  /* candidates[] + blockers[] contain packed LE32 CRT observations. */
  GM_GPU_RESULT_FLAG_COMPACT_CRT_OBSERVATIONS = UINT32_C(0x00000040),
  /* Fixed payload contains a complete fail-closed CRT empty-row bitmap. */
  GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS = UINT32_C(0x00000080),
  /*
   * candidates[] is the authenticated ordered CRT frontier stream.  On the
   * terminal chunk blocker_count LE32 words beginning at blockers[] are the
   * complete historical empty-row bitmap; MORE chunks have blocker_count=0.
   */
  GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES = UINT32_C(0x00000100),
  /*
   * Fixed payload contains a complete bitmap of rows whose left and right
   * certified endpoints both passed the authenticated base-2 predicate.
   */
  GM_GPU_RESULT_FLAG_CRT_CERTIFIED_ENDPOINT_PAIRS = UINT32_C(0x00000200)
};

typedef void *gm_gpu_context_handle_v2;

/*
 * Fixed LE32 little-endian integer storage.  word_count may be zero only for
 * a field explicitly documented as unused by the selected mode, and may
 * never exceed GM_GPU_V2_MAX_CANDIDATE_WORDS.  Fields representing an
 * adder impose the tighter GM_GPU_V2_MAX_ADDER_WORDS limit themselves.
 */
struct gm_gpu_words_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t word_count;
  uint32_t reserved0;
  uint32_t words_le[GM_GPU_V2_MAX_CANDIDATE_WORDS];
};

/*
 * Exact work identity.  header_hash_words_le belongs to nonce exactly as
 * supplied here; no executor may substitute a nonce or rehash a header.
 */
struct gm_gpu_work_id_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t generation;
  uint32_t device_index;
  uint32_t mode;
  uint32_t shift;
  uint32_t nonce;
  uint64_t exact_target;
  uint32_t header_hash_words_le[GM_GPU_V2_HEADER_HASH_WORDS];
  uint32_t work_flags;
  uint32_t reserved0;
};

/*
 * One explicit CRT hazard, or a bounded batch of consecutive hazards when
 * geometry_flags carries ROW_BATCH.  All vectors below are non-negative
 * LE32 integers.  Let H be work.header_hash_words_le interpreted as one
 * 256-bit integer and R = H * 2^work.shift.  For the historical Gapcoin CRT
 * lattice:
 *
 *   P   = crt_modulus, with P > 0 and P even
 *   O   = crt_offset, with 0 <= O < P and O normalized even
 *   B   = job.base = (floor(R / P) + 1) * P + O
 *   D   = job.step = step = P
 *   S_h = start = B + hazard_index * D
 *
 * S_h is the exact integer origin of this CRT row/hazard; it is not a
 * selected prime START.  scan_begin, scan_end and resume_cursor are absolute
 * integer offsets x from S_h, with scan_begin inclusive and scan_end
 * exclusive.  The integer at offset x is V(x) = S_h + x.  In particular x
 * is added directly: it is not multiplied by D/P, and O is not added again.
 * The host derives and verifies this geometry from authoritative work.  Every
 * row in a v2 CRT range has
 * 0 < scan_end-scan_begin <= MAX_CRT_SCAN_SPAN.  A row-batch result uses the
 * same scan range for each consecutive row; individual blocker records carry
 * their exact hazard_index.  `reserved0` remains zero.
 */
struct gm_gpu_crt_geometry_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t generation;
  uint32_t device_index;
  uint32_t nonce;
  uint32_t geometry_flags;
  uint32_t reserved0;
  uint64_t hazard_index;
  uint64_t client_round_id;
  uint32_t scan_begin;
  uint32_t scan_end;
  uint32_t resume_cursor;
  uint32_t candidate_budget;
  struct gm_gpu_words_v2 start;
  struct gm_gpu_words_v2 step;
  struct gm_gpu_words_v2 crt_modulus;
  struct gm_gpu_words_v2 crt_offset;
};

/*
 * Production executor input.  The same fixed representation supports
 * independent GPU candidate batches and one CRT hazard/round or one bounded
 * batch of consecutive CRT rows.  In
 * independent mode crt_geometry must be present but all of its data fields
 * (after its ABI header) must be zero.  In CRT mode it must match work.
 *
 * generation is a work epoch, not a job sequence: several rounds/hazards may
 * use one generation.  Within a context, client_round_id must be strictly
 * increasing and never reused for a given generation.  A lower generation is
 * stale; an equal generation is valid only with a newer client_round_id.
 * canonical_adder.word_count must not exceed MAX_ADDER_WORDS; base/step and
 * CRT integer vectors may use MAX_CANDIDATE_WORDS.
 *
 * In both modes, canonical_adder is the exact base adder A0 satisfying
 * job.base = R + A0, with 0 <= A0 < 2^work.shift.  It is not permission to
 * trust a returned adder.  In independent mode job.step is the positive
 * hazard/window stride D and the origin of hazard h is
 * job.base + h * job.step.  In CRT mode job.step is P and the stronger CRT
 * equations in gm_gpu_crt_geometry_v2 apply.
 */
struct gm_gpu_job_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  struct gm_gpu_work_id_v2 work;
  uint64_t client_round_id;
  uint32_t dispatch_flags;
  uint32_t requested_candidate_budget;
  struct gm_gpu_words_v2 base;
  struct gm_gpu_words_v2 step;
  struct gm_gpu_words_v2 canonical_adder;
  struct gm_gpu_crt_geometry_v2 crt_geometry;
  /*
   * Optional ABI-compatible tail extension.  Zero inherits
   * work.exact_target.  It never changes work/result consensus identity.
   * A legacy 1400-byte job is therefore exactly equivalent to this field
   * being zero.
   */
  uint64_t search_target_q48;
};

/*
 * A raw candidate observation.  candidate_index is the zero-based ordinal in
 * this job's emitted candidate stream; it must be unique and contiguous
 * across result chunks, but it is not part of the integer formula.  With
 * h = hazard_index and x = candidate_offset, the required values are:
 *
 *   candidate = job.base + h * job.step + x
 *   adder     = candidate - (H * 2^work.shift)
 *
 * In independent mode x is the local offset in hazard/window h and must be
 * less than the positive window stride job.step.  In CRT mode x uses the CRT
 * row coordinate defined above.  adder.word_count is at most MAX_ADDER_WORDS;
 * candidate.word_count is at most MAX_CANDIDATE_WORDS.  The host must
 * reconstruct both integers and require exact equality before its PRP and
 * PoW::valid() gates; the record is never itself a share/hit.
 */
struct gm_gpu_candidate_record_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t generation;
  uint32_t device_index;
  uint32_t mode;
  uint32_t shift;
  uint32_t nonce;
  uint64_t hazard_index;
  uint64_t client_round_id;
  uint32_t candidate_index;
  uint32_t candidate_offset;
  struct gm_gpu_words_v2 adder;
  struct gm_gpu_words_v2 candidate;
};

/*
 * A CRT row blocker observation.  In an unmarked result stream this is a
 * raw base-2-positive value.  In a negotiated GMP630-marked stream it has
 * passed the pinned GMP-6.3.0 PRP predicate.  blocker_offset is in the same
 * absolute S_h-relative coordinate as scan_begin/tested_end.  Therefore:
 *
 *   blocker = geometry.start + blocker_offset
 *           = job.base + hazard_index * job.step + blocker_offset
 *
 * The host must check scan_begin <= blocker_offset < tested_end <= scan_end,
 * reconstruct this integer, and require exact equality with blocker words
 * before the GMP gate.  Neither crt_offset nor step is applied a second time.
 * An accepted authenticated blocker rejects the selected START without
 * PoW::valid().  A GMP630 marker is a pinned probabilistic verdict, not a
 * primality proof or a consensus result.
 */
struct gm_gpu_blocker_record_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t generation;
  uint32_t device_index;
  uint32_t mode;
  uint32_t shift;
  uint32_t nonce;
  uint64_t hazard_index;
  uint64_t client_round_id;
  uint32_t blocker_offset;
  uint32_t scan_begin;
  uint32_t tested_end;
  uint32_t resume_cursor;
  struct gm_gpu_words_v2 blocker;
};

/*
 * Fixed-size result transport.  Every accepted job owns an ordered result
 * stream keyed by (work.generation, client_round_id).  chunk_sequence starts
 * at zero and increases by one.  Each chunk sets exactly one of MORE or
 * TERMINAL.  A MORE chunk has RESULT_OBSERVATIONS; the terminal chunk has
 * RESULT_ROUND_COMPLETE, RESULT_CANCELLED, RESULT_STALE or
 * RESULT_BACKEND_ERROR as appropriate.  CRT host code must not treat its
 * blocker stream as complete until it sees the matching TERMINAL chunk.  For
 * a CRT row batch, every chunk covers the complete common scan range and the
 * stream is strictly ordered by (hazard_index, blocker_offset).
 * A successful CRT stream may not change between raw and GMP630-marked mode
 * across chunks.  Unsupported geometry, classifier unknown/arithmetic error,
 * or differential mismatch requires a complete raw, unmarked whole-job
 * fallback; it must never produce a partially filtered stream.
 *
 * When COMPACT_CRT_OBSERVATIONS was negotiated by the job, candidate_count is
 * zero and blocker_count is the number of packed LE32 observations beginning
 * at byte offset COMPACT_CRT_PAYLOAD_OFFSET.  It may be as large as
 * MAX_COMPACT_CRT_OBSERVATIONS.  The compact marker repeats on every
 * successful chunk, including an empty terminal chunk.  Control results carry
 * neither compact payload nor compact marker.
 *
 * When CRT_EMPTY_ROW_DECISIONS was negotiated, the successful stream is one
 * terminal ROUND_COMPLETE result. candidate_count is zero; blocker_count is
 * exactly ceil(row_count/32); the first blocker_count LE32 words at the same
 * fixed payload offset form the row bitmap. Bit i=1 means row i was fully
 * evaluated and contained no authenticated base-2 probable-prime observation.
 * All unused high bits are zero. This is a screening decision, never PoW.
 *
 * When CRT_FRONTIER_CANDIDATES was negotiated, its marker repeats on every
 * successful chunk. candidates[] carries a contiguous, strictly ordered
 * stream of CRT candidate records. MORE chunks have blocker_count zero.  The
 * terminal ROUND_COMPLETE chunk has blocker_count exactly ceil(row_count/32).
 * For at most 512 rows those LE32 words begin at offsetof(gm_gpu_result_v2,
 * blockers), as before. For larger jobs all candidate records occupy MORE
 * chunks and the separate zero-candidate terminal stores its bitmap at
 * COMPACT_CRT_PAYLOAD_OFFSET. They are the complete exact-corrected empty-row
 * bitmap: a row containing only rejected base-2 pseudoprime observations is
 * EMPTY.  Any incomplete exact correction requires a whole-job legacy
 * fallback, never a raw base-2 bitmap.  The host buffers and validates the
 * entire stream before publishing any candidate.
 *
 * When CRT_CERTIFIED_ENDPOINT_PAIRS was negotiated, the successful stream is
 * one terminal ROUND_COMPLETE result. candidate_count is zero; blocker_count
 * is exactly ceil(row_count/32), stored at the ordinary compact-payload
 * offset. Bit i=1 means both certified endpoints of row i passed base two.
 * The left endpoint is tested for every row; the right endpoint is tested if
 * and only if the left passed. This is a screening result, never PoW.
 *
 * A real executor must split a larger stream across multiple results.  It
 * must return OUTPUT_FULL together with MORE when a fixed array is full;
 * neither flag permits silently discarding a candidate or blocker.
 */
struct gm_gpu_result_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  struct gm_gpu_work_id_v2 work;
  uint64_t client_round_id;
  uint64_t hazard_index;
  uint32_t chunk_sequence;
  uint32_t scan_begin;
  uint32_t tested_end;
  uint32_t resume_cursor;
  uint32_t result_kind;
  uint32_t result_flags;
  uint32_t candidate_count;
  uint32_t blocker_count;
  int32_t backend_status;
  uint32_t reserved0;
  struct gm_gpu_candidate_record_v2
      candidates[GM_GPU_V2_MAX_RECORDS_PER_RESULT];
  struct gm_gpu_blocker_record_v2
      blockers[GM_GPU_V2_MAX_RECORDS_PER_RESULT];
};

/*
 * Cumulative event counters only.  They carry neither estimated rates nor a
 * success probability.  A synthetic test plugin may populate them solely for
 * ABI tests and must advertise GM_GPU_CAP_SYNTHETIC_TEST.
 */
struct gm_gpu_counters_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t active_generation;
  uint64_t jobs_submitted;
  uint64_t jobs_cancelled;
  uint64_t crt_hazards_dispatched;
  uint64_t crt_ranges_completed;
  uint64_t sieve_positions_tested;
  uint64_t fermat_base2_tests;
  uint64_t fermat_base2_positive;
  uint64_t candidate_records_emitted;
  uint64_t blocker_records_emitted;
  uint64_t stale_results_observed;
  uint64_t stale_jobs_rejected;
  uint64_t output_full_events;
  uint64_t result_chunks_emitted;
  uint64_t terminal_results_emitted;
  uint64_t backend_errors;
};

struct gm_gpu_plugin_info_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t capabilities;
  uint32_t word_order;
  uint32_t reserved0;
  char plugin_name[64];
  char plugin_build[64];
  uint64_t reserved[4];
};

struct gm_gpu_device_info_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t device_index;
  uint32_t cuda_ordinal;
  uint32_t compute_major;
  uint32_t compute_minor;
  uint64_t capabilities;
  uint8_t device_uuid[16];
  char device_name[96];
  uint64_t reserved[4];
};

struct gm_gpu_context_create_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t device_index;
  uint32_t requested_mode;
  uint64_t required_capabilities;
  uint32_t maximum_inflight_jobs;
  uint32_t context_flags;
  uint64_t reserved[5];
};

struct gm_gpu_cancel_request_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t generation;
  uint32_t device_index;
  uint32_t cancel_flags;
  uint64_t cancellation_id;
  uint64_t reserved[3];
};

struct gm_gpu_context_state_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t is_idle;
  uint32_t result_ready;
  uint64_t active_generation;
  uint64_t cancelled_generation;
  uint32_t outstanding_jobs;
  uint32_t state_flags;
  uint64_t reserved[4];
};

typedef int32_t (GM_GPU_CALL *gm_gpu_get_plugin_info_fn_v2)(
    struct gm_gpu_plugin_info_v2 *out_info);
typedef int32_t (GM_GPU_CALL *gm_gpu_enumerate_devices_fn_v2)(
    uint32_t device_index,
    struct gm_gpu_device_info_v2 *out_info);
typedef int32_t (GM_GPU_CALL *gm_gpu_create_context_fn_v2)(
    const struct gm_gpu_context_create_v2 *request,
    gm_gpu_context_handle_v2 *out_context);
/*
 * Context lifetime is owned by the caller.  destroy_context must be
 * externally serialized against poll_result, cancel_generation,
 * get_counters, get_context_state, and copy_last_error on the same handle.
 * It may race submit_job only to receive E_BUSY; after destruction succeeds
 * the handle is invalid and no API call may retain or reuse it.
 */
typedef int32_t (GM_GPU_CALL *gm_gpu_destroy_context_fn_v2)(
    gm_gpu_context_handle_v2 context);
typedef int32_t (GM_GPU_CALL *gm_gpu_submit_job_fn_v2)(
    gm_gpu_context_handle_v2 context,
    const struct gm_gpu_job_v2 *job);
typedef int32_t (GM_GPU_CALL *gm_gpu_poll_result_fn_v2)(
    gm_gpu_context_handle_v2 context,
    struct gm_gpu_result_v2 *out_result);
typedef int32_t (GM_GPU_CALL *gm_gpu_cancel_generation_fn_v2)(
    gm_gpu_context_handle_v2 context,
    const struct gm_gpu_cancel_request_v2 *request);
typedef int32_t (GM_GPU_CALL *gm_gpu_get_counters_fn_v2)(
    gm_gpu_context_handle_v2 context,
    struct gm_gpu_counters_v2 *out_counters);
typedef int32_t (GM_GPU_CALL *gm_gpu_get_context_state_fn_v2)(
    gm_gpu_context_handle_v2 context,
    struct gm_gpu_context_state_v2 *out_state);
typedef int32_t (GM_GPU_CALL *gm_gpu_copy_last_error_fn_v2)(
    gm_gpu_context_handle_v2 context,
    char *destination,
    uint32_t destination_bytes,
    uint32_t *out_bytes);

struct gm_gpu_api_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t capabilities;
  gm_gpu_get_plugin_info_fn_v2 get_plugin_info;
  gm_gpu_enumerate_devices_fn_v2 enumerate_devices;
  gm_gpu_create_context_fn_v2 create_context;
  gm_gpu_destroy_context_fn_v2 destroy_context;
  gm_gpu_submit_job_fn_v2 submit_job;
  gm_gpu_poll_result_fn_v2 poll_result;
  gm_gpu_cancel_generation_fn_v2 cancel_generation;
  gm_gpu_get_counters_fn_v2 get_counters;
  gm_gpu_get_context_state_fn_v2 get_context_state;
  gm_gpu_copy_last_error_fn_v2 copy_last_error;
};

typedef int32_t (GM_GPU_CALL *gm_gpu_get_api_fn_v2)(
    uint32_t requested_abi_version,
    struct gm_gpu_api_v2 *out_api);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(void *) == 8,
              "GapMiner GPU ABI v2 requires x64");
static_assert(sizeof(gm_gpu_words_v2) == 176,
              "unexpected GPU words ABI layout");
static_assert(offsetof(gm_gpu_words_v2, words_le) == 16,
              "unexpected GPU word offset");
static_assert(sizeof(gm_gpu_work_id_v2) == 80,
              "unexpected GPU work identity ABI layout");
static_assert(offsetof(gm_gpu_work_id_v2, exact_target) == 32,
              "unexpected GPU target offset");
static_assert(offsetof(gm_gpu_work_id_v2, header_hash_words_le) == 40,
              "unexpected GPU header hash offset");
static_assert(sizeof(gm_gpu_crt_geometry_v2) == 768,
              "unexpected GPU CRT geometry ABI layout");
static_assert(offsetof(gm_gpu_job_v2, search_target_q48) == 1400,
              "unexpected GPU search-target offset");
static_assert(sizeof(gm_gpu_job_v2) == 1408,
              "unexpected GPU job ABI layout");
static_assert(sizeof(gm_gpu_candidate_record_v2) == 408,
              "unexpected GPU candidate ABI layout");
static_assert(sizeof(gm_gpu_blocker_record_v2) == 240,
              "unexpected GPU blocker ABI layout");
static_assert(sizeof(gm_gpu_result_v2) == 10512,
               "unexpected GPU result ABI layout");
static_assert(offsetof(gm_gpu_result_v2, candidates) ==
                  GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET,
              "unexpected compact CRT payload offset");
static_assert(offsetof(gm_gpu_result_v2, blockers) ==
                  offsetof(gm_gpu_result_v2, candidates) +
                      sizeof(((gm_gpu_result_v2 *)0)->candidates),
              "compact CRT payload arrays are not contiguous");
static_assert(sizeof(gm_gpu_result_v2) -
                      offsetof(gm_gpu_result_v2, candidates) ==
                  GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES,
              "unexpected compact CRT payload capacity");
static_assert(GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES %
                      sizeof(uint32_t) ==
                  0u &&
                  GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES /
                          sizeof(uint32_t) ==
                      GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS,
              "compact CRT payload word capacity is inconsistent");
static_assert(GM_GPU_V2_MAX_CRT_SCAN_SPAN - 1u ==
                      GM_GPU_V2_COMPACT_CRT_OFFSET_MASK &&
                  GM_GPU_V2_MAX_COMPACT_CRT_ROWS_PER_BATCH - 1u ==
                      (GM_GPU_V2_COMPACT_CRT_ROW_MASK >>
                       GM_GPU_V2_COMPACT_CRT_ROW_SHIFT),
              "compact CRT geometry does not fit its packed word");
static_assert(GM_GPU_V2_MAX_CRT_ROW_DECISION_WORDS <=
                      GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS,
              "CRT row-decision bitmap does not fit the result payload");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(void *) == 8,
               "GapMiner GPU ABI v2 requires x64");
_Static_assert(sizeof(struct gm_gpu_words_v2) == 176,
               "unexpected GPU words ABI layout");
_Static_assert(offsetof(struct gm_gpu_words_v2, words_le) == 16,
               "unexpected GPU word offset");
_Static_assert(sizeof(struct gm_gpu_work_id_v2) == 80,
               "unexpected GPU work identity ABI layout");
_Static_assert(sizeof(struct gm_gpu_crt_geometry_v2) == 768,
               "unexpected GPU CRT geometry ABI layout");
_Static_assert(offsetof(struct gm_gpu_job_v2, search_target_q48) == 1400,
               "unexpected GPU search-target offset");
_Static_assert(sizeof(struct gm_gpu_job_v2) == 1408,
               "unexpected GPU job ABI layout");
_Static_assert(sizeof(struct gm_gpu_candidate_record_v2) == 408,
               "unexpected GPU candidate ABI layout");
_Static_assert(sizeof(struct gm_gpu_blocker_record_v2) == 240,
               "unexpected GPU blocker ABI layout");
_Static_assert(sizeof(struct gm_gpu_result_v2) == 10512,
               "unexpected GPU result ABI layout");
_Static_assert(offsetof(struct gm_gpu_result_v2, candidates) ==
                   GM_GPU_V2_COMPACT_CRT_PAYLOAD_OFFSET,
               "unexpected compact CRT payload offset");
_Static_assert(offsetof(struct gm_gpu_result_v2, blockers) ==
                   offsetof(struct gm_gpu_result_v2, candidates) +
                       sizeof(((struct gm_gpu_result_v2 *)0)->candidates),
               "compact CRT payload arrays are not contiguous");
_Static_assert(sizeof(struct gm_gpu_result_v2) -
                       offsetof(struct gm_gpu_result_v2, candidates) ==
                   GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES,
               "unexpected compact CRT payload capacity");
_Static_assert(GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES %
                       sizeof(uint32_t) ==
                   0u &&
                   GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES /
                           sizeof(uint32_t) ==
                       GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS,
               "compact CRT payload word capacity is inconsistent");
_Static_assert(GM_GPU_V2_MAX_CRT_SCAN_SPAN - 1u ==
                        GM_GPU_V2_COMPACT_CRT_OFFSET_MASK &&
                    GM_GPU_V2_MAX_COMPACT_CRT_ROWS_PER_BATCH - 1u ==
                        (GM_GPU_V2_COMPACT_CRT_ROW_MASK >>
                         GM_GPU_V2_COMPACT_CRT_ROW_SHIFT),
                "compact CRT geometry does not fit its packed word");
_Static_assert(GM_GPU_V2_MAX_CRT_ROW_DECISION_WORDS <=
                        GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS,
                "CRT row-decision bitmap does not fit the result payload");
#endif

#endif /* GAPMINER_GPU_ABI_V2_H */
