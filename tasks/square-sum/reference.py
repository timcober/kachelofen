"""Frozen reference for square-sum: float64, from the exact BF16 inputs."""
import numpy as np

B, T = 64, 16


def bf16_rne(a):
    """float32 values rounded to the nearest BF16 (ties to even)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    return {'x': bf16_rne(rng.standard_normal((B, T, 32, 32), dtype=np.float32))}


def reference(x):
    x = np.asarray(x, np.float64)
    return {'y': (x * x).sum(axis=1, keepdims=True)}
