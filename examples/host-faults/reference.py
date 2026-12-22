"""One explicit column of synthetic host padding."""
import numpy as np


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    return {'x': rng.integers(1, 128, size=(64, 64)).astype(np.float32) / 128}


def reference(x):
    y = np.pad(x[:, :63], ((0, 0), (0, 1)))
    return {'y': y, 'z': -y}
