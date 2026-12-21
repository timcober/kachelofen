"""Frozen reference for sigmoid-gate: float64, from the exact BF16 inputs."""
import numpy as np

B, T = 8, 16


def bf16_rne(a):
    """float32 values rounded to the nearest BF16 (ties to even)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((B, T, 32, 32), dtype=np.float32)
    g = 2.0 * rng.standard_normal((B, T, 32, 32), dtype=np.float32)
    return {'x': bf16_rne(x), 'g': bf16_rne(g)}


def reference(x, g):
    x = np.asarray(x, np.float64)
    g = np.asarray(g, np.float64)
    return {'y': x / (1.0 + np.exp(-g))}
