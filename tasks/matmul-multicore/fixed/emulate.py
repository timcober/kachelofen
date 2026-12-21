"""Host model of the kernel's arithmetic: the matrix unit (FPU) as the ISA
documentation describes it (tt-isa-documentation, WormholeB0/TensixTile/
TensixCoprocessor/MatrixUnitArithmetic.md, which also covers Blackhole).

matmul_tiles on one K tile is, per fidelity phase (HiFi4: phases 0-3, the
outer loop), one MVMUL per 16-wide K half (the inner loop), each rounded
into Dst. One MVMUL output datum is the sum of two lanes of eight products
each. A lane aligns its products to the largest exponent among them and
keeps 10 fractional bits (round to nearest, ties away from zero); the two
lane sums and the Dst value are aligned to a common exponent (lane sums
round ties towards +inf) and the result is rounded once to FP32 (ties away
from zero). Matmul maps in0 (a) to SrcB and in1 (b) to SrcA. The products
themselves are exact: with BF16 operands the four phases cover every
mantissa bit. So the error against float64 comes from the lane alignment,
not from FP32 accumulation: about 3e-4 relative at K = 256, not 1e-7.

Not yet confirmed bit-equal under the simulator; the phase and K-half
order follows llk_math_matmul.h (the MOP's inner loop is the fidelity
phase over the recorded MVMUL sequence of one tile).
"""
import numpy as np

TILE = 32
PHASES = (0, 1, 2, 3)        # HiFi4


def _fields(x):
    """Sign, exponent and 10-bit Src mantissa of BF16 values (as float32)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.int64)
    return u >> 31, (u >> 23) & 0xFF, (u >> 13) & 0x3FF


def _shift_round(x, n):
    """x / 2**n rounded to an integer, ties towards +inf (n >= 0)."""
    n = np.minimum(n, 62)
    half = np.where(n > 0, np.left_shift(np.int64(1), np.maximum(n - 1, 0)), 0)
    return np.where(n == 0, x, (x + half) >> n)


def _lane(a, b, phase):
    """One lane: eight products. a = SrcB operand fields (rows, 1, 8),
    b = SrcA operand fields (1, cols, 8). Returns (exp, fixed-point sum)."""
    sa, ea, ma = a
    sb, eb, mb = b
    zero = (ea == 0) | (eb == 0)
    es = np.where(zero, 0, ea + eb)
    mx = es.max(axis=-1, keepdims=True)
    srca_bits = ((mb >> 1) & 0x1F) if phase & 1 else (0x10 | (mb >> 6))
    srcb_bits = ((ma & 0xF) << 3) if phase & 2 else (0x40 | (ma >> 4))
    prod = np.where(zero, 0, srca_bits * srcb_bits)
    shift = mx - es
    aligned = np.where(shift >= 16, 0,
                       (((prod << 1) >> np.minimum(shift, 16)) + 1) >> 1)
    aligned = np.where(sa != sb, -aligned, aligned)
    total = aligned.sum(axis=-1)
    adjust = (5 if phase & 1 else 0) + (7 if phase & 2 else 0)
    exp = (mx[..., 0] - 127 - adjust) & 0x3FF
    under = (exp == 0) | (exp >= 512)
    return np.where(under, 0, exp), np.where(under, 0, total)


def _lane_pair(r0, r1, dst):
    """Dst (float32) + lane r0 + lane r1, rounded once to FP32 (32-bit Dst)."""
    (e0, s0), (e1, s1) = r0, r1
    du = np.ascontiguousarray(dst, np.float32).view(np.uint32).astype(np.int64)
    dexp = (du >> 23) & 0xFF
    dzero = dexp == 0
    dsign = np.where(dzero, 0, du >> 31)
    dman = np.where(dzero, 0, 0x800000 | (du & 0x7FFFFF))
    exp = np.maximum(np.maximum(e0, e1), dexp)
    acc = _shift_round(s0 << 13, np.minimum(exp - e0, 31))
    acc = acc + _shift_round(s1 << 13, np.minimum(exp - e1, 31))
    dterm = _shift_round(dman, np.minimum(exp - dexp, 31))
    acc = acc + np.where(dsign == 1, -dterm, dterm)
    sign = (acc < 0).astype(np.int64)
    mag = np.abs(acc)
    ok = (exp != 0) & (mag != 0)
    mag = np.where(ok, mag, 1)
    top = np.floor(np.log2(mag.astype(np.float64))).astype(np.int64)
    top = np.where(np.left_shift(np.int64(1), top) > mag, top - 1, top)
    top = np.where(np.left_shift(np.int64(1), top + 1) <= mag, top + 1, top)
    rexp = exp + top - 23
    norm = mag << (28 - top)
    rounded = (norm >> 5) + ((norm >> 4) & 1)
    over = (rounded >> 24) != 0
    rounded = np.where(over, rounded >> 1, rounded)
    rexp = np.where(over, rexp + 1, rexp)
    bits = (sign << 31) | (np.clip(rexp, 0, 255) << 23) | (rounded & 0x7FFFFF)
    bits = np.where(rexp >= 255, (sign << 31) | (255 << 23), bits)
    bits = np.where(ok & (rexp > 0), bits, 0)
    return bits.astype(np.uint32).view(np.float32)


def matmul_tile_k(dst, a_k, b_k, phases=PHASES):
    """dst += a_k @ b_k as one matmul_tiles call per output tile: a_k is
    (rows, 32), b_k is (32, cols), dst is (rows, cols) float32."""
    fa, fb = _fields(a_k), _fields(b_k)
    for phase in phases:
        for half in (0, 1):
            lanes = []
            for g in (0, 1):
                ks = slice(16 * half + 8 * g, 16 * half + 8 * g + 8)
                lanes.append(_lane(tuple(f[:, None, ks] for f in fa),
                                   tuple(f[ks].T[None] for f in fb), phase))
            dst = _lane_pair(lanes[0], lanes[1], dst)
    return dst


def emulate(a, b):
    """y = a @ b as the kernel computes it: every output tile starts from a
    zero Dst and takes the K tiles in order. Tiles are independent, so the
    work split over cores does not change any value."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    acc = np.zeros((a.shape[0], b.shape[1]), np.float32)
    for k in range(0, a.shape[1], TILE):
        acc = matmul_tile_k(acc, a[:, k:k + TILE], b[k:k + TILE])
    return {'y': acc}
