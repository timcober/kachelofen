"""Host model of the kernel's order of rounding. The product is the float64
product rounded to FP32: the small errors of the FP32 sum are left out, so
the model shows which roundings happen, not every last bit."""
import numpy as np


def pack_bf16(v):
    """The packer, FP32 to BF16: nearest, ties away from zero."""
    u = np.ascontiguousarray(v, np.float32).view(np.uint32).astype(np.uint64)
    r = (u >> 16) + ((u >> 15) & 1)
    r = np.where((r >> 7) & 0xFF == 0, 0, r)
    return (r << 16).astype(np.uint32).view(np.float32).reshape(np.shape(v))


def product(g, x):
    return (np.asarray(g, np.float64).T @ np.asarray(x, np.float64)).astype(np.float32)


def emulate(g, x, old):
    """The sum runs in FP32 Dst and is rounded once."""
    return {'y': pack_bf16(np.asarray(old, np.float64) + product(g, x))}
