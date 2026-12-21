"""Frozen reference for rmsnorm-rows: float64, from the exact BF16 inputs.

y = x / sqrt(mean(x^2, axis=-1) + eps) * g
"""
import numpy as np

R, D = 256, 1024
EPS = 1e-6


def bf16_rne(a):
    """float32 values rounded to the nearest BF16 (ties to even)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    # Row scales from 2^-3 to 2^3; two rows at 2^-10, where mean(x^2) is
    # about eps, so that eps changes the result.
    scale = np.exp2(rng.uniform(-3.0, 3.0, size=(R, 1)))
    scale[rng.choice(R, size=2, replace=False)] = 2.0 ** -10
    x = rng.standard_normal((R, D)) * scale
    g = 1.0 + 0.25 * rng.standard_normal((1, D))
    return {'x': bf16_rne(x.astype(np.float32)), 'g': bf16_rne(g.astype(np.float32))}


def reference(x, g):
    x = np.asarray(x, np.float64)
    g = np.asarray(g, np.float64)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return {'y': x / np.sqrt(ms + EPS) * g}
