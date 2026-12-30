#!/usr/bin/env python3
"""Pre-build cost gate for R-20260823-028's warp-Karatsuba proposal.

This is an arithmetic/source-operator bound, not a GPU benchmark.  It records
why no CUDA construction follows in this isolated branch.
"""

from math import ceil


REQUIRED_VS_CGBN = 1.20
MEASURED_SCALAR_BARRETT_VS_CGBN = 0.491

# Existing scalar Barrett-Domb source, radix 2^32.
GENERIC_HALF_PRODUCT_TERMS = 12 * 12
SYMMETRIC_HALF_SQUARE_TERMS = 12 * 13 // 2
THREE_GENERIC_HALF_PRODUCTS = 3 * GENERIC_HALF_PRODUCT_TERMS
TRUNCATED_HIGH_PRODUCT_TERMS = 323
TRUNCATED_LOW_PRODUCT_TERMS = 323
SCALAR_BARRETT_TERMS = (
    THREE_GENERIC_HALF_PRODUCTS
    + TRUNCATED_HIGH_PRODUCT_TERMS
    + TRUNCATED_LOW_PRODUCT_TERMS
)

# sm_86 CGBN TPI8 has 24 global radix-2^32 limbs and three local limbs/lane.
# core_mont_imad.cu mont_mul inner iteration:
#   a*b: 3 madlo + 3 madhi
#   q:   1 multiply
#   q*n: 3 madlo + 3 madhi
# plus 3 shuffles and 5 explicit chain adds.
CGBN_INNER_ITERATIONS = 8 * 3
CGBN_MUL_FAMILY_PER_INNER = 13
CGBN_SHUFFLE_PER_INNER = 3
CGBN_ADD_PER_INNER = 5
CGBN_FUSED_SOURCE_OPS = CGBN_INNER_ITERATIONS * (
    CGBN_MUL_FAMILY_PER_INNER
    + CGBN_SHUFFLE_PER_INNER
    + CGBN_ADD_PER_INNER
)

# core_mont_imad.cu mont_reduce_wide inner iteration:
#   q: 1 multiply; q*n: 3 madlo + 3 madhi; 3 shuffles; 4 adds.
WIDE_REDUCE_SOURCE_OPS = CGBN_INNER_ITERATIONS * (7 + 3 + 4)

# Most favorable same-packing square mapping: three independent half-squares,
# each spread over two lanes.  The three lane pairs execute concurrently.
HALF_SQUARE_TERMS_PER_LANE = ceil(SYMMETRIC_HALF_SQUARE_TERMS / 2)

# A favorable lower bound for one pair's exact Comba square:
# - one wide multiply per assigned unique product;
# - after the first product on each of 12 assigned output coefficients, each
#   remaining product needs at least one instruction to preserve overflow
#   beyond the fused 64-bit multiply/add result;
# - 33 off-diagonal products on the heavier lane need at least one instruction
#   to account for the factor of two;
# - the 24 radix digits require at least 23 cross-lane carry handoffs.
ASSIGNED_OUTPUT_COEFFICIENTS = 12
OFF_DIAGONAL_TERMS_HEAVY_LANE = 33
HALF_SQUARE_ACCUMULATION_ADDS = (
    HALF_SQUARE_TERMS_PER_LANE - ASSIGNED_OUTPUT_COEFFICIENTS
)
HALF_SQUARE_DOUBLING_ADDS = OFF_DIAGONAL_TERMS_HEAVY_LANE
HALF_SQUARE_CARRY_EXCHANGES = 23
HALF_SQUARE_SOURCE_OPS_LOWER_BOUND = (
    HALF_SQUARE_TERMS_PER_LANE
    + HALF_SQUARE_ACCUMULATION_ADDS
    + HALF_SQUARE_DOUBLING_ADDS
    + HALF_SQUARE_CARRY_EXCHANGES
)


def main() -> None:
    square_only_ideal_terms = (
        GENERIC_HALF_PRODUCT_TERMS
        + TRUNCATED_HIGH_PRODUCT_TERMS
        + TRUNCATED_LOW_PRODUCT_TERMS
    )
    square_only_ideal_vs_cgbn = (
        MEASURED_SCALAR_BARRETT_VS_CGBN
        * SCALAR_BARRETT_TERMS
        / square_only_ideal_terms
    )
    square_free_ideal_vs_cgbn = (
        MEASURED_SCALAR_BARRETT_VS_CGBN
        * SCALAR_BARRETT_TERMS
        / (TRUNCATED_HIGH_PRODUCT_TERMS + TRUNCATED_LOW_PRODUCT_TERMS)
    )
    full_cooperative_ops_lower_bound = (
        WIDE_REDUCE_SOURCE_OPS + HALF_SQUARE_SOURCE_OPS_LOWER_BOUND
    )
    full_cooperative_proxy_ceiling = (
        CGBN_FUSED_SOURCE_OPS / full_cooperative_ops_lower_bound
    )

    print(
        "WARP_KARATSUBA_768_FEASIBILITY"
        f" scalar_barrett_terms={SCALAR_BARRETT_TERMS}"
        f" square_only_ideal_vs_cgbn={square_only_ideal_vs_cgbn:.6f}"
        f" square_free_ideal_vs_cgbn={square_free_ideal_vs_cgbn:.6f}"
        f" cgbn_fused_source_ops={CGBN_FUSED_SOURCE_OPS}"
        f" wide_reduce_source_ops={WIDE_REDUCE_SOURCE_OPS}"
        f" half_square_source_ops_lower_bound={HALF_SQUARE_SOURCE_OPS_LOWER_BOUND}"
        f" full_cooperative_ops_lower_bound={full_cooperative_ops_lower_bound}"
        f" full_cooperative_proxy_ceiling={full_cooperative_proxy_ceiling:.6f}"
        f" required={REQUIRED_VS_CGBN:.6f}"
        " decision=REJECT_NO_CUDA_CONSTRUCTION"
    )

    assert square_only_ideal_vs_cgbn < REQUIRED_VS_CGBN
    assert square_free_ideal_vs_cgbn < REQUIRED_VS_CGBN
    assert full_cooperative_proxy_ceiling < REQUIRED_VS_CGBN


if __name__ == "__main__":
    main()
