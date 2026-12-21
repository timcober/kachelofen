"""Host emulation helpers for Tenstorrent kernels (numpy only).

Copy this file next to your kernel and extend it. The emulation should
follow the kernel's order of operations and round where the hardware
rounds (see references/numerics.md). Items marked "observed" were measured
on devices; confirm them at your tt-metal version with a tie case.
"""
import numpy as np

F32 = np.float32
TILE = 32


# ---------------------------------------------------------------- formats

def bf16_rne(x):
    """FP32 -> BF16, round to nearest, ties to even; returned as float32.

    Host conversion and SFPU typecast round this way (typecast: observed).
    NaN payloads are not preserved exactly; do not feed NaN through here.
    """
    bits = np.asarray(x, F32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(F32)


def bf16_round_away(x):
    """FP32 -> BF16, round to nearest, ties away from zero (observed for the
    packer in an eltwise add of two BF16 tensors)."""
    bits = np.asarray(x, F32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x8000) & 0xFFFF0000
    return rounded.astype(np.uint32).view(F32)


def bf16_truncate(x):
    """FP32 -> BF16 by truncation (drop the low 16 bits)."""
    bits = np.asarray(x, F32).view(np.uint32)
    return (bits & np.uint32(0xFFFF0000)).view(F32)


def tf32(x):
    """FP32 -> 19-bit SrcA/SrcB value: keep 10 mantissa bits, truncated.

    An FP32 CB unpacked to SrcA/SrcB (not to Dst) is read like this.
    Check truncation vs rounding at your version with one device case.
    """
    bits = np.asarray(x, F32).view(np.uint32)
    return (bits & np.uint32(0xFFFFE000)).view(F32)


def fidelity_operand(x, mantissa_bits):
    """Keep the hidden bit and the top `mantissa_bits` explicit mantissa
    bits of an FP32 value, truncating the rest. A crude model of one
    matrix-unit pass (LoFi: 4 bits of SrcA, 6 of SrcB). Use it to bound the
    bias of a fidelity, then replace it by an exact model of the
    multiplier if bit equality matters."""
    keep = np.uint32((0xFFFFFFFF << (23 - mantissa_bits)) & 0xFFFFFFFF)
    return (np.asarray(x, F32).view(np.uint32) & keep).view(F32)


def f32_bits(value):
    """uint32 bit pattern of a float32 scalar, for runtime args."""
    return int(np.asarray(value, F32).reshape(1).view(np.uint32)[0])


# ---------------------------------------------------------------- tiles

def pad_to_tiles(x, value=0.0):
    """Pad the last two dims to multiples of 32 (zeros for sums/matmuls,
    -inf for max/softmax)."""
    x = np.asarray(x)
    h, w = x.shape[-2:]
    ph, pw = (-h) % TILE, (-w) % TILE
    pad = [(0, 0)] * (x.ndim - 2) + [(0, ph), (0, pw)]
    return np.pad(x, pad, constant_values=value)


def tiles_of(x):
    """Tile list of a tiled 2-D (or batched) array in TILE_LAYOUT page
    order: row-major over tiles of the last two dims, outer dims outermost.
    Returns an array of shape (n_tiles, 32, 32)."""
    x = np.asarray(x)
    h, w = x.shape[-2:]
    assert h % TILE == 0 and w % TILE == 0, 'pad first'
    lead = x.reshape(-1, h // TILE, TILE, w // TILE, TILE)
    return lead.transpose(0, 1, 3, 2, 4).reshape(-1, TILE, TILE)


def split_contiguous(n_units, n_cores):
    """[(core_index, start, count)]: contiguous runs, counts differ by <= 1,
    larger counts first (like ttnn.split_work_to_cores's group 1)."""
    used = min(n_cores, n_units)
    base, extra = divmod(n_units, used)
    runs, start = [], 0
    for i in range(used):
        count = base + (1 if i < extra else 0)
        runs.append((i, start, count))
        start += count
    return runs


# ---------------------------------------------------------------- accumulation

def accumulate(values, dtype=F32, store=None):
    """Sequential sum in `dtype`, in the given order (the kernel's order).

    `store` rounds after each addition (e.g. bf16_rne for a BF16 Dst).
    """
    acc = np.zeros_like(np.asarray(values[0], dtype))
    for v in values:
        acc = (acc + np.asarray(v, dtype)).astype(dtype)
        if store is not None:
            acc = store(acc)
    return acc


def blocked_matmul(a, b, k_block=32, operand=None, acc_store=None):
    """C = A @ B with K split in blocks, partial products in FP32, summed
    block by block in the kernel's order. `operand` maps inputs before the
    product (e.g. tf32 or a fidelity model); `acc_store` rounds the running
    sum (e.g. bf16_rne for a 16-bit Dst)."""
    a, b = np.asarray(a, F32), np.asarray(b, F32)
    if operand is not None:
        a, b = operand(a), operand(b)
    k = a.shape[-1]
    acc = np.zeros(a.shape[:-1] + b.shape[-1:], F32)
    for s in range(0, k, k_block):
        part = (a[..., s:s + k_block].astype(np.float64)
                @ b[s:s + k_block].astype(np.float64)).astype(F32)
        acc = (acc + part).astype(F32)
        if acc_store is not None:
            acc = acc_store(acc)
    return acc


if __name__ == '__main__':
    x = np.array([1.0, 1.00390625, 1.01171875, -1.00390625], F32)
    # 1 + 2^-8 is a BF16 tie: RNE -> 1.0, away -> 1.0078125
    print('rne  ', bf16_rne(x))
    print('away ', bf16_round_away(x))
    print('tf32 ', tf32(np.array([1 + 2**-11, 1 + 2**-10], F32)))
    print('split', split_contiguous(10, 4))
