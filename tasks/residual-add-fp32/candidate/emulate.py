"""Host model of the kernel: one FP32 add per element."""
import numpy as np


def emulate(a, b):
    return {'y': (np.asarray(a, np.float32) + np.asarray(b, np.float32)).astype(np.float32)}
