"""Host model of the kernel: FP32 sigmoid of the exact BF16 g, FP32 product."""
import numpy as np


def emulate(x, g):
    x = np.asarray(x, np.float32)
    g = np.asarray(g, np.float32)
    s = (np.float32(1.0) / (np.float32(1.0) + np.exp(-g))).astype(np.float32)
    return {'y': (x * s).astype(np.float32)}
