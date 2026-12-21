"""Frozen reference for matmul-multicore: float64 product of the exact BF16
inputs."""
import numpy as np

M, K, N = 320, 256, 384


def bf16_rne(a):
    """float32 values rounded to the nearest BF16 (ties to even)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    return {'a': bf16_rne(rng.standard_normal((M, K), dtype=np.float32)),
            'b': bf16_rne(rng.standard_normal((K, N), dtype=np.float32))}


def reference(a, b):
    return {'y': np.asarray(a, np.float64) @ np.asarray(b, np.float64)}
