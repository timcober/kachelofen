"""Host model of the candidate in the kernel's order and precision.

Per batch row: acc = 0 (FP32); for each tile t in order:
acc = fp32(acc + fp32(g * g)), g the exact BF16 value (exact in FP32).
"""
import numpy as np


def emulate(x):
    x = np.asarray(x, np.float32)
    acc = np.zeros((x.shape[0], 1) + x.shape[2:], np.float32)
    for t in range(x.shape[1]):
        g = x[:, t:t + 1]
        acc = (acc + (g * g).astype(np.float32)).astype(np.float32)
    return {'y': acc}
