# Warp-Karatsuba 768-bit pre-build gate

Request: `R-20260823-028`  
Decision: **causal rejection; no CUDA construction**  
Boundary: isolated arithmetic microprobe only; no miner, stable source, WIZZ,
or runtime mutation.

## Preserved contract and proposed representation

The contract is an exact repeated square modulo each true 768-bit odd dynamic
modulus from the sealed 2,160-modulus C4 fixture, using the same six operands
per modulus and comparing canonical results bitwise with GMP and CGBN TPI8.
The proposed changed representation was:

- split the 768-bit Karatsuba square into `lo^2`, `hi^2`, and
  `(hi-lo)^2` over 384-bit halves;
- execute those three independent products concurrently inside a cooperative
  group;
- reconstruct the 1,536-bit square and perform exact dynamic reduction;
- retain four candidates per warp (TPI8-equivalent packing) where possible so
  a latency result cannot masquerade as throughput.

Measured facts supplied to this branch are CGBN TPI8 = `1.000x`, native scalar
CIOS = `0.357x`, and scalar Barrett-Domb/Karatsuba = `0.491x`, with the latter
using 152 registers versus CGBN's 42.

## Gate 1: splitting only the three half-products is impossible

The scalar Barrett-Domb source performs the following radix-2^32 products per
square:

| Stage | Product terms |
| --- | ---: |
| Three generic 12x12 Karatsuba half-products | 432 |
| Truncated high reciprocal product | 323 |
| Low quotient-modulus product | 323 |
| Total | 1,078 |

Even granting zero communication, zero reconstruction, and perfect simultaneous
execution of the three generic half-products, the critical product count is
`144 + 323 + 323 = 790`.  Applied to the measured `0.491x` lane, the absolute
arithmetic-only ceiling is:

```text
0.491 * 1078 / 790 = 0.670x CGBN
```

Even deleting the entire square for free leaves both reduction products and a
ceiling of:

```text
0.491 * 1078 / 646 = 0.819x CGBN
```

Therefore the requested three-way square split cannot reach `1.2x`; the first
compensating cost is dynamic reduction, not the Karatsuba half-products.

## Gate 2: distributing reduction too still has no 1.2x resource margin

I also bounded the materially different escape in which each candidate retains
eight lanes, each 384-bit square uses a two-lane subgroup, and the three pairs
run concurrently.  Exact reduction is then a cooperative wide Montgomery
reduction, avoiding the scalar Barrett products.

The checked CGBN source is:

- `third_party/cgbn/include/cgbn/core/core_mont_imad.cu`, `mont_mul`: 24 inner
  iterations, each with 13 multiply-family operations, three shuffles, and five
  explicit chain adds = 504 source-level issue operations before common
  load/store and tail work;
- the same file, `mont_reduce_wide`: 24 inner iterations, each with seven
  multiply-family operations, three shuffles, and four explicit adds = 336.

An exact symmetric 12-limb square has 78 unique products: 12 diagonal and 66
off-diagonal.  Under an intentionally favorable two-lane assignment, the
heavier lane has 39 products over 12 output coefficients and 33 off-diagonal
terms.  Before Karatsuba reconstruction it necessarily pays at least:

```text
39 wide multiply/adds
+ (39-12) overflow-preserving accumulator operations
+ 33 off-diagonal factor-of-two operations
+ 23 cross-lane radix carry handoffs
= 122 source-level issue operations
```

The three pairs execute concurrently, so this is the critical cost, not three
times the cost.  Adding exact wide reduction gives `122 + 336 = 458`.  This is
an intentionally optimistic lower bound: it grants a fused 64-bit multiply/add,
charges only one extra operation for each wider carry and off-diagonal doubling,
and charges no operand routing.  Yet CGBN's `504 / 1.2 = 420` issue-operation
budget is already exceeded.  The lower bound deliberately omits all
candidate-only costs: absolute-difference formation, three-product Karatsuba
reconstruction, product-to-TPI8 redistribution, shared/register staging,
synchronization, final correction, and any spills.

The resulting favorable proxy ceiling is `504 / 458 = 1.100x`, not `1.2x`.
Since the measured incumbent is already at 42 registers, the omitted state and
communication also have no credible occupancy route for recovering a further
23.3%.

This is a pre-build feasibility rejection, not a measured CUDA result.  The
bound is intentionally favorable to the proposal, and the conclusion is local:
it closes this exact subgroup-Karatsuba plus dynamic-reduction mapping on sm_86,
not every possible 768-bit modular-square representation.

## Reproduction

From the repository root:

```bat
py -3 tools\warp-karatsuba-768-feasibility\cost_bound.py
py -3 tools\barrett-domb-768-probe\math-preflight.py ^
  build\e03d-rns-full-corpus-v1\e03d-rns-full-corpus-fixture.bin --rounds 8
```

The second command independently rechecks the inherited exact quotient bound;
on the sealed fixture it reports `max_subtractions=2` and
`max_quotient_error=2`.  It does not change the performance rejection.

## Reopen trigger

Reopen only when at least one premise changes materially: a reduction that
removes one full 24x24 dynamic product without replacing it with an equivalent
carry/communication cost; a non-sm_86 execution primitive that makes the three
half-products and their carry normalization genuinely cheaper; or a different
final representation whose exact verifier preserves all C4 residues while the
measured complete arithmetic lane has a pre-build ceiling above `1.2x` with
nontrivial margin.
