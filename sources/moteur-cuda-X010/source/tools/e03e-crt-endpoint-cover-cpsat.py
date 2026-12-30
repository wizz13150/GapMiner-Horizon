#!/usr/bin/env python3
"""Exact/optimizing endpoint-safe CRT cover via CP-SAT."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from ortools.sat.python import cp_model


def first_primes(count: int) -> list[int]:
    primes: list[int] = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % p for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def crt_offset(primes: list[int], residues: list[int]) -> int:
    """Translate endpoint-relative cover residues to ChineseSet offset."""
    offset = 0
    modulus = 1
    for prime, residue in zip(primes, residues):
        file_class = (residue + 1) % prime
        target = (-file_class) % prime
        multiplier = ((target - offset) * pow(modulus, -1, prime)) % prime
        offset += modulus * multiplier
        modulus *= prime
    return offset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gap", type=int, default=16384)
    parser.add_argument("--primes", type=int, default=74)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0xE03E2026)
    parser.add_argument("--hint-offset", type=int, default=0)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    if args.gap < 4 or args.gap % 2 or args.primes < 2:
        raise SystemExit("gap must be positive/even and at least two primes are required")

    primes = first_primes(args.primes)
    model = cp_model.CpModel()
    choices: list[dict[int, cp_model.IntVar]] = []
    for index, prime in enumerate(primes):
        forbidden = {0, args.gap % prime}
        row = {
            residue: model.new_bool_var(f"p{index}_r{residue}")
            for residue in range(prime)
            if residue not in forbidden
        }
        if not row:
            raise SystemExit(f"prime {prime} has no endpoint-safe residue")
        model.add_exactly_one(row.values())
        choices.append(row)

    forced = {(i, next(iter(row))) for i, row in enumerate(choices)
              if len(row) == 1}
    uncovered = []
    for position in range(1, args.gap):
        if any(position % primes[i] == residue
               for i, residue in forced):
            continue
        covering = [choices[i][position % prime]
                    for i, prime in enumerate(primes)
                    if position % prime in choices[i]]
        if args.exact:
            model.add(sum(covering) >= 1)
            continue
        miss = model.new_bool_var(f"u{position}")
        model.add(sum(covering) + miss >= 1)
        uncovered.append(miss)
    if not args.exact:
        model.minimize(sum(uncovered))

    if args.hint_offset:
        for prime, row in zip(primes, choices):
            selected = (-args.hint_offset - 1) % prime
            if selected in row:
                for residue, variable in row.items():
                    model.add_hint(variable, int(residue == selected))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = args.seconds
    solver.parameters.num_search_workers = min(64, max(1, args.workers))
    solver.parameters.random_seed = args.seed & 0x7FFFFFFF
    solver.parameters.log_search_progress = False
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(json.dumps({"status": solver.status_name(status),
                          "gap": args.gap, "primes": args.primes},
                         separators=(",", ":")))
        return 2

    residues = []
    for row in choices:
        selected = [residue for residue, variable in row.items()
                    if solver.boolean_value(variable)]
        if len(selected) != 1:
            raise RuntimeError("solver returned a non-functional residue assignment")
        residues.append(selected[0])
    survivors = [position for position in range(1, args.gap)
                 if not any(position % prime == residue
                            for prime, residue in zip(primes, residues))]
    offset = crt_offset(primes, residues)
    modulus = math.prod(primes)
    if offset % 2 or offset >= modulus:
        raise RuntimeError("translated ChineseSet offset is not normalized even")
    result = {
        "status": "EXACT_TWO_PRP" if not survivors else solver.status_name(status),
        "solver_status": solver.status_name(status),
        "gap": args.gap,
        "primes": args.primes,
        "primorial_bits": modulus.bit_length(),
        "interior_survivors": len(survivors),
        "best_bound": (0 if args.exact else
                       int(round(solver.best_objective_bound))),
        "wall_seconds": solver.wall_time,
        "crt_offset": str(offset),
        "residues": residues,
        "survivor_sample": survivors[:64],
    }
    print(json.dumps(result, separators=(",", ":")))
    return 0 if not survivors else 3


if __name__ == "__main__":
    sys.exit(main())
