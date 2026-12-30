# D23N minimum-merit bracket gate — ABI proposal

Status: `PROPOSED_DEFAULT_OFF`, local contract gate passed.  This file is a
proposal only; it is not included by a build target and it does not alter the
Horizon, mining, golden or remote paths.

## Narrow boundary

The producer would pass one already-ordered, already-verified D23N bracket at a
time.  The adapter would return exactly one terminal record for every input
record.  It may return `CERTIFIED_BELOW_TARGET` only when both endpoint proofs
are exact, the target identity matches, no arithmetic overflow or lane-border
hazard is asserted, and the existing E03a certificate returns its rejecting
decision.  Every other item is sent to the caller-owned exhaustive oracle.

The adapter does not derive endpoints, discover anchors, mutate queues, or
discard a lane.  A border item remains an item and is explicitly observable in
the fallback counters.

## Suggested C boundary (not integrated)

```c
#define GAPMINER_D23N_MERIT_GATE_DEFAULT_ENABLED 0

typedef struct {
  uint64_t work_id;
  uint32_t lane_id;
  uint64_t left_index;
  uint64_t right_index;
  uint64_t target_q48;
  uint64_t exact_target_size_floor;
  uint8_t left_exact_prime;
  uint8_t right_exact_prime;
  uint8_t endpoint_arithmetic_overflow;
  uint8_t crosses_lane_boundary;
  uint8_t source_queue_verified;
} gapminer_d23n_verified_bracket_v1;

typedef struct {
  uint8_t qualifies;
  uint64_t prp_checks;
} gapminer_d23n_oracle_observation_v1;

typedef gapminer_d23n_oracle_observation_v1 (*
    gapminer_d23n_exhaustive_oracle_v1)(
        const gapminer_d23n_verified_bracket_v1*);
```

The actual exported function should be selected only after a producer-side
ABI replay proves that `work_id`, lane order, endpoint proofs, boundary flags
and target identity are durable fields.  The callback must remain the complete
fallback authority; no production caller may replace it with a probabilistic
or estimated result.

## Promotion gates

1. Re-run the new local contract and retain the receipt's `prp_avoided` and
   `oracle_prp_checks` counters.
2. Bind a real D23N producer fixture to this shape and replay every lane item
   against an independent exhaustive control, including queue overflow and
   cross-border brackets.
3. Compare the complete terminal ledger and PRP accounting on identical work.
4. Only then consider a separately reviewed ABI implementation, still with
   the macro above set to zero by default.

The local result is a component correctness observation.  It is not an
end-to-end speed, energy, yield, Horizon or production claim.
