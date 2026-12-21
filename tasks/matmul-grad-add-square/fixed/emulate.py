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


def fpu_add(a, b):
    """a + b on the FPU: each operand is aligned to the larger exponent and
    keeps 10 fractional bits (ties away); the packer rounds the sum."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    top = np.maximum(*(np.where(v == 0, -200, np.frexp(v)[1]) for v in (a, b)))
    unit = np.ldexp(1.0, top - 11)

    def align(v):
        return np.sign(v) * np.floor(np.abs(v) / unit + 0.5) * unit
    return pack_bf16(align(a) + align(b))


def product(g, x):
    return (np.asarray(g, np.float64).T @ np.asarray(x, np.float64)).astype(np.float32)


def emulate(g, x, old):
    """Two roundings: the product to BF16, then the sum to BF16."""
    return {'y': fpu_add(old, pack_bf16(product(g, x)))}
