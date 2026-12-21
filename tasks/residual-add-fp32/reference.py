"""Frozen reference for residual-add-fp32: float64 sum of the FP32 inputs."""
import numpy as np

B, T = 16, 12


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    return {'a': rng.standard_normal((B, T, 32, 32), dtype=np.float32),
            'b': rng.standard_normal((B, T, 32, 32), dtype=np.float32)}


def reference(a, b):
    return {'y': np.asarray(a, np.float64) + np.asarray(b, np.float64)}
