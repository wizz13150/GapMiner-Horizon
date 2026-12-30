# 768-bit Barrett-Domb/Karatsuba square probe

This directory serves request `R-20260823-028` without changing miner runtime or
any stable source. The executable compares two implementations of the same
logical operation on the sealed 2,160-modulus C4 corpus:

1. one-thread-per-test, full-width-safe 12+12-limb subtractive-Karatsuba square
   followed by a host-precomputed, per-modulus Barrett-Domb reciprocal reduction;
2. the current CGBN 768-bit TPI8 Montgomery square.

There are six operands per true 768-bit odd dynamic modulus: zero, one,
`modulus-1`, `floor(modulus/2)`, and two deterministic pseudorandom residues.
Each timed test performs the requested repeated-square chain. Setup, reciprocal
construction, Montgomery conversion, and GMP verification are outside GPU
timing. Every final result from both lanes is converted to canonical form and
compared bitwise with GMP; any mismatch fails the process.

The performance gate is deliberately local: accept only when the custom median
is at least `1.2x` the CGBN TPI8 median. Even an acceptance is arithmetic-only,
not a miner or Horizon E2E claim.

## Staging and build on WIZZ

Create an isolated stage containing this directory as its root plus:

```text
cgbn/include/...
gmp/include/gmp.h
gmp/lib/gmp.lib
e03d-rns-full-corpus-fixture.bin
```

Run `build-wizz.cmd`. It produces the executable plus:

- `build-ptxas-stderr.txt`: ptxas register, stack-frame, spill-store and
  spill-load accounting;
- `build-resource-usage.txt`: cubin resource accounting;
- `build-sass.txt`: exact generated SASS for instruction-level inspection.

Then restrict visibility to exactly one GPU and run, for example:

```bat
set CUDA_VISIBLE_DEVICES=GPU-01234567-89ab-cdef-0123-456789abcdef
barrett_domb_768_square_bench.exe ^
  --fixture e03d-rns-full-corpus-fixture.bin ^
  --expected-fixture-sha256 3ae80b3f690234f9e3bb056243a09e6cb54c2bb652f9d3cf4e535e19a8557f5c ^
  --expected-uuid GPU-01234567-89ab-cdef-0123-456789abcdef ^
  --target-ms 1000 --rounds 8
```

The single result line reports exactness, per-lane tests/s, speedup, the 1.2x
decision, runtime registers/local memory, the maximum observed final subtraction
count, corpus identity, and an output digest. Use the ptxas log for explicit
spill load/store counts.

Before staging, the exact quotient/reduction construction can be checked without
a GPU (this does not replace the executable's GMP gate):

```bat
py -3 math-preflight.py e03d-rns-full-corpus-fixture.bin --rounds 8
```

## Algorithm boundary

For a full-width 768-bit modulus `S`, the host stores the low 768 bits of
`floor(2^1536/S)`; its implicit high bit is one. The device estimates the
quotient from the high half of the 1,536-bit square using the truncated-MSB
product rule documented by ICICLE v1.10.1, adds the implicit reciprocal term,
forms only the low 800 bits of `L*S`, and restores exactness by bounded modulus
subtraction. A device error is raised if the conservative 32-subtraction bound
or the quotient-width invariant is violated.

ICICLE's general Karatsuba multiply assumes an unset top operand bit. This probe
does not inherit that restriction: squaring makes the subtractive middle term
sign-independent, so the identity `lo^2 + hi^2 - (hi-lo)^2 = 2*lo*hi` is valid
for all 768 input bits.
