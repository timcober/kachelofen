"""Host model of the kernel: per output tile, Dst accumulates the K tiles'
products in FP32, in K order. BF16 x BF16 products are exact in FP32, so
each tile product is a float64 product rounded once to FP32.

acc = 0; for k = 0..Kt-1: acc = fp32(acc + fp32(a[:, k] @ b[k, :])).
"""
import numpy as np

TILE = 32


def emulate(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    acc = np.zeros((a.shape[0], b.shape[1]), np.float32)
    for k in range(0, a.shape[1], TILE):
        part = a[:, k:k + TILE].astype(np.float64) @ b[k:k + TILE].astype(np.float64)
        acc = (acc + part.astype(np.float32)).astype(np.float32)
    return {'y': acc}
