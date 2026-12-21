"""Host model of the kernel: each BF16 value squared in FP32 (exact)."""
import numpy as np


def emulate(x):
    x = np.asarray(x, np.float32)
    return {'y': (x * x).astype(np.float32)}
