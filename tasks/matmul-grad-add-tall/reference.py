"""Frozen reference for matmul-grad-add-tall: float64 old + g^T @ x of the exact
BF16 inputs. The first tile row of `old` is the rounded negative product:
there y is only what is left of the rounding, which shows every other order
of rounding."""
import numpy as np

TILE = 32
# seed: (M, K, N) in tiles. Seed 3 has 144 output blocks of 4 x 4 tiles, more than
# a chip has cores, so that a core must work on a second block after its first.
# Seed 4 must be cut like the real shape (task.md): with 396 x 13 tiles per core it needs 2 x 2
# cores, the last ones with 4 rows or 11 columns, and no count of columns is a multiple of 4.
SHAPES = {2: (4, 24, 8), 3: (48, 12, 48), 4: (400, 8, 24)}
SHAPE, REAL = (8, 16, 4), (4748, 64, 128)
_products = {}                      # id of the inputs -> (inputs, product)


def bf16_rne(a):
    """float32 values rounded to the nearest BF16 (ties to even)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))


def product(g, x):
    return np.asarray(g, np.float64).T @ np.asarray(x, np.float64)


def _inputs(seed, shape):
    m, k, n = (TILE * t for t in shape)
    rng = np.random.default_rng(seed)
    g = bf16_rne(rng.standard_normal((k, m), dtype=np.float32))
    x = bf16_rne(rng.standard_normal((k, n), dtype=np.float32))
    old = bf16_rne(np.sqrt(k) * rng.standard_normal((m, n), dtype=np.float32))
    old[:TILE] = bf16_rne(-product(g[:, :TILE], x))
    return {'g': g, 'x': x, 'old': old}


def make_inputs(seed):
    return _inputs(seed, SHAPES.get(seed, SHAPE))


def make_speed_inputs(seed):
    return _inputs(seed, REAL)


def flop(g, x, old):
    return 2 * g.shape[0] * g.shape[1] * x.shape[1]


def reference(g, x, old):
    # the speed stage asks again for the same large inputs: keep their product
    key = (id(g), id(x))
    if key not in _products or _products[key][0] is not g or _products[key][1] is not x:
        _products[key] = (g, x, product(g, x))
        while len(_products) > 4:
            del _products[next(iter(_products))]
    return {'y': np.asarray(old, np.float64) + _products[key][2]}
