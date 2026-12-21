"""Host model of the kernel: per batch row, an FP32 running sum in order.

acc = x[0]; for t = 1..T-1: acc = fp32(acc + x[t]).
"""
import numpy as np


def emulate(x):
    x = np.asarray(x, np.float32)
    acc = x[:, 0:1].copy()
    for t in range(1, x.shape[1]):
        acc = (acc + x[:, t:t + 1]).astype(np.float32)
    return {'y': acc}
