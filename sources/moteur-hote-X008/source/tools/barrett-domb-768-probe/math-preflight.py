#!/usr/bin/env python3
"""Exact host preflight for the probe's Barrett-Domb quotient construction."""

import argparse
import hashlib


FIXTURE_BYTES = 2_355_242
FIXTURE_SHA256 = "3ae80b3f690234f9e3bb056243a09e6cb54c2bb652f9d3cf4e535e19a8557f5c"
TARGETS = 2_160
COMMON_BYTES = 18_122
TARGET_BYTES = 1_082
MODULUS_OFFSET = 16
WORD_BITS = 32
LIMBS = 24
WORD_BASE = 1 << WORD_BITS
LIMB_BASE = WORD_BASE**LIMBS


def splitmix64(state):
    mask = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & mask
    value = state
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return state, value ^ (value >> 31)


def limbs(value):
    return [(value >> (WORD_BITS * index)) & (WORD_BASE - 1)
            for index in range(LIMBS)]


def truncated_msb_product(a, b_words):
    """Mirror domb_multiply_msb_approx_24 as an exact integer expression."""
    a_words = limbs(a)
    kept = 0
    for i in range(LIMBS):
        for j in range(LIMBS):
            product = a_words[i] * b_words[j]
            diagonal = i + j
            if diagonal < LIMBS - 2:
                continue
            if diagonal == LIMBS - 2:
                kept += (product >> WORD_BITS) << (WORD_BITS * (LIMBS - 1))
            else:
                kept += product << (WORD_BITS * diagonal)
    return (kept // LIMB_BASE) % LIMB_BASE


def reduce_square(value, modulus, reciprocal_words):
    square = value * value
    square_high = square // LIMB_BASE
    quotient = (truncated_msb_product(square_high, reciprocal_words) +
                square_high)
    exact_quotient = square // modulus
    assert quotient <= exact_quotient < LIMB_BASE
    residue = (square - quotient * modulus) % (WORD_BASE ** (LIMBS + 1))
    subtractions = 0
    while residue >= modulus and subtractions < 32:
        residue -= modulus
        subtractions += 1
    assert residue < modulus
    return residue, subtractions, exact_quotient - quotient


def operands(modulus, target):
    values = [0, 1, modulus - 1, modulus // 2]
    state = 0xD0B2026082400000 ^ target
    for _ in range(2):
        random_value = 0
        for pair in range(12):
            state, word = splitmix64(state)
            random_value |= word << (64 * pair)
        values.append(random_value % modulus)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture")
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 32:
        raise SystemExit("--rounds must be in 1..32")
    fixture = open(args.fixture, "rb").read()
    assert len(fixture) == FIXTURE_BYTES
    assert hashlib.sha256(fixture).hexdigest() == FIXTURE_SHA256
    assert fixture[:8] == b"E03DRNC4"
    square_checks = 0
    maximum_subtractions = 0
    maximum_quotient_error = 0
    for target in range(TARGETS):
        offset = COMMON_BYTES + target * TARGET_BYTES + MODULUS_OFFSET
        modulus = int.from_bytes(fixture[offset:offset + 96], "little")
        assert modulus.bit_length() == 768 and modulus & 1
        reciprocal = WORD_BASE ** (2 * LIMBS) // modulus
        assert reciprocal.bit_length() == 769
        reciprocal_words = limbs(reciprocal - LIMB_BASE)
        for initial in operands(modulus, target):
            value = initial
            for _ in range(args.rounds):
                reduced, subtractions, quotient_error = reduce_square(
                    value, modulus, reciprocal_words)
                assert reduced == value * value % modulus
                value = reduced
                square_checks += 1
                maximum_subtractions = max(maximum_subtractions, subtractions)
                maximum_quotient_error = max(maximum_quotient_error,
                                             quotient_error)
    print("BARRETT_DOMB_768_MATH_PREFLIGHT status=PASS"
          f" request_id=R-20260823-028 dynamic_unique_moduli={TARGETS}"
          f" cases={TARGETS * 6} rounds={args.rounds}"
          f" square_checks={square_checks}"
          f" max_subtractions={maximum_subtractions}"
          f" max_quotient_error={maximum_quotient_error}")


if __name__ == "__main__":
    main()
