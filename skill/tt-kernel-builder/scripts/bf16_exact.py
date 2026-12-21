#!/usr/bin/env python3
"""List test constants that are exactly representable in BF16.

    python3 bf16_exact.py 0.5 0.3 1e-3 300

A constant that is exact in BF16 (0.5, 0.25, small integers) gives the same
bits whether the kernel multiplies in FP32 or the reference rounds the
operand to BF16 first, so a rounding-order defect cannot fail the test.
Integers are exact in BF16 only up to 256 (in magnitude). Use constants
such as 0.3 or 1/3 in at least one test per scalar input.
Exit 0 = no constant is BF16-exact, 1 = at least one is.
"""
import sys

import numpy as np


def is_bf16_exact(x):
    bits = np.asarray([x], np.float32).view(np.uint32)[0]
    return float(np.float32(x)) == float(x) and (bits & 0xFFFF) == 0


def check(values):
    return [v for v in values if is_bf16_exact(v)]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    vals = [float(a) for a in argv]
    exact = check(vals)
    for v in vals:
        print(f'{v!r:>14}  {"EXACT in BF16 (cannot expose rounding order)" if v in exact else "not exact"}')
    print('PASS' if not exact else f'{len(exact)} BF16-exact constant(s)')
    return 1 if exact else 0


if __name__ == '__main__':
    sys.exit(main())
