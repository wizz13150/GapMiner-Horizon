# Combined CRT sieve staging module

This is an isolated, GPL-3.0-or-later staging kernel; no existing miner file
or build rule is changed.  It targets the exact `ChineseSieve` relation:

`N(m, x) = base + m*K + x`, where `K = cset->mpz_primorial`,
`base = mpz_start` for the first interval, and `x` is the current sieve-bit
offset.  For every retained sieve prime `q` (`q` does not divide `K`), store
`base_mod = base mod q` and `step_mod = K mod q`.  The row residue is
`r_m = (base_mod + m*step_mod) mod q`; its composites are exactly
`x = -r_m (mod q)`.

`combined_mark` changes only traversal order from the official scalar code:
prime-major across a small batch of consecutive `m`.  It advances `r_m` by
one add/subtract, so it eliminates the per-interval remainder update for that
prime and exposes a cache-bounded batch to later SIMD/wheel work.  Its output
is deliberately bit-for-bit equivalent to `scalar_mark`.

Build the proof-of-equivalence independently:

```powershell
g++ -std=c++11 -O3 -Wall -Wextra CombinedCrtSieve.cpp ../../tools/combined-crt-test.cpp -o combined_crt_test.exe
.\combined_crt_test.exe
```

Integration gate: construct `PrimeResidue` from the existing
`primorial_reminder[i]` and `start_reminder[i]` after `calc_start_reminder()`;
use a conservative batch (initially 16--64 rows, sized from L2), copy the
pre-sieved `cset->sieve` rows, then run this kernel only for
`i >= cset->n_primes`.  Compare its candidate lists against the live scalar
path over thousands of real work units before replacing it.

`sparse_combined_mark` adds Seth Troisi's Euclidean modulo-search event
skipping for `q > width`: it emits only rows where
`r_m == 0 || r_m > q-width`. Its output is checked against both independent
paths across 5,000 deterministic randomized batches before it may enter the
live miner.

## Provenance / licensing

The reference repository `research/prime-gap` is Apache-2.0 (its
`LICENSE` and `combined_sieve.cpp` state Seth Troisi copyright 2020).  This
The traversal kernel is a clean-room implementation of the mathematical
residue identity. `ModuloEventSearch.cpp` is an attributed Apache-2.0
adaptation of Seth Troisi's Euclidean search. Apache-2.0 is compatible with
GPLv3, and its copyright and license notice remain in the source.
