#!/usr/bin/env python3
"""Check a work split over cores and the factorability of tile counts.

    python3 split_check.py --units 128 --cores 120 [--dims 1571 64]

--units  work units (tile-rows, tiles, heads) the op splits over cores
--cores  cores in the grid (read the device grid; never assume it)
--dims   tile counts of dimensions that are blocked (K of a matmul, ...)

Prints the busiest core's units and the utilisation (mean units per core
over the busiest core's). Fails when utilisation is below --min-util
(default 0.75): 128 units on 120 cores give 8 cores two units and run at
about half the device's rate. Fails when a blocked dimension's tile count
is a prime above 7: no block size above 1 divides it, so matmuls fall to
1x1 subblocks and in0_block_w 1. Pad such a dimension so it factors.
Exit 0 = pass, 1 = problems.
"""
import argparse
import math
import sys


def is_prime(n):
    if n < 2:
        return False
    return all(n % p for p in range(2, int(math.isqrt(n)) + 1))


def check(units, cores, dims=(), min_util=0.75):
    problems, lines = [], []
    used = min(units, cores)
    busiest = math.ceil(units / cores)
    util = units / (used * busiest) if units else 0.0
    lines.append(f'{units} units on {cores} cores: {used} cores used, busiest core {busiest} '
                 f'unit(s), utilisation {util:.0%}')
    if units < cores:
        lines.append(f'  {cores - units} cores idle; consider splitting each unit finer')
    if util < min_util:
        problems.append(f'utilisation {util:.0%} < {min_util:.0%}: split units finer or pick a '
                        'grid that divides them')
    for d in dims:
        if d > 7 and is_prime(d):
            problems.append(f'dimension of {d} tiles is prime: no block > 1 divides it; pad it '
                            f'(e.g. to {d + 1})')
    return problems, lines


def main(argv=None):
    p = argparse.ArgumentParser(description='work split check')
    p.add_argument('--units', type=int, required=True)
    p.add_argument('--cores', type=int, required=True)
    p.add_argument('--dims', type=int, nargs='*', default=[])
    p.add_argument('--min-util', type=float, default=0.75)
    a = p.parse_args(argv)
    problems, lines = check(a.units, a.cores, a.dims, a.min_util)
    print('\n'.join(lines))
    for x in problems:
        print('FAIL', x)
    print('PASS' if not problems else f'{len(problems)} problem(s)')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
