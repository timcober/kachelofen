"""Frozen reference for running-sum-fp32: float64 sum over dim 1."""
import numpy as np

B, T = 32, 33


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    return {'x': rng.standard_normal((B, T, 32, 32), dtype=np.float32)}


def reference(x):
    return {'y': np.asarray(x, np.float64).sum(axis=1, keepdims=True)}
