"""Host model of the rmsnorm-rows kernel, in its order and precision.

Per tile-row of x (32 rows, Wt = D / 32 tiles):
1. reader: g's tile t arrives with only row 0 valid; the reader copies
   row 0 of faces 0 and 1 to every row of all four faces (`replicate_row0`);
2. square on the SFPU in FP32 Dst: x is BF16, so x * x is exact in FP32;
   packed to an FP32 CB;
3. row sum as matmul(squares, ones) on the FPU, accumulated in FP32 Dst.
   The squares are read through SrcB, which holds TF32: each square is
   truncated to 10 mantissa bits. Inside the matrix unit each group of
   eight products is aligned to the group's largest exponent and kept to
   10 fractional bits (round to nearest, ties away from zero); the group
   sums of one 16-wide inner face are then added to the FP32 Dst value
   (numerics reference, section 2). The ones tile is exact in TF32;
4. SFPU in FP32: mean = sum * (1/D) (exact, D a power of two here),
   v = mean + fp32(eps), inv = rsqrt(v), modelled as the correctly rounded
   FP32 value;
5. SFPU in FP32: y = (x * inv) * g, both products rounded to FP32.
"""
import numpy as np

F32 = np.float32
EPS = 1e-6
TILE, FACE = 32, 16


def tf32(a):
    """FP32 -> SrcA/SrcB value: keep 10 mantissa bits, truncate the rest."""
    bits = np.ascontiguousarray(a, F32).view(np.uint32)
    return (bits & np.uint32(0xFFFFE000)).view(F32)


def to_faces(tile):
    """32x32 tile -> its 1024 values in TILE_LAYOUT order (4 faces of
    16x16, row-major inside a face; faces 0 1 on top, 2 3 below)."""
    t = np.asarray(tile)
    return t.reshape(2, FACE, 2, FACE).transpose(0, 2, 1, 3).reshape(-1)


def from_faces(flat):
    return np.asarray(flat).reshape(2, 2, FACE, FACE).transpose(0, 2, 1, 3).reshape(TILE, TILE)


def replicate_row0(flat):
    """The reader's in-place copy, on the 1024 values of one tile in face
    order: row 0 of face (f & 1) to rows r of face f, r from 1 (faces 0, 1)
    or from 0 (faces 2, 3). Mirrors the loop in kernel.READER."""
    t = np.array(flat).reshape(4, FACE, FACE)
    for f in range(4):
        src = t[f & 1, 0].copy()
        for r in range(1 if f < 2 else 0, FACE):
            t[f, r] = src
    return t.reshape(-1)


def expand_g(g):
    """g (1, D), padded to (32, D) as in TILE layout, after the reader's
    replication: (32, D). The padding is NaN here: the replication must
    overwrite every padding value, whatever the device holds there."""
    g = np.asarray(g, F32).reshape(1, -1)
    d = g.shape[1]
    pad = np.full((TILE, d), np.nan, F32)
    pad[0] = g[0]
    out = np.empty_like(pad)
    for t in range(d // TILE):
        tile = pad[:, t * TILE:(t + 1) * TILE]
        out[:, t * TILE:(t + 1) * TILE] = from_faces(replicate_row0(to_faces(tile)))
    return out


def group_sums(p):
    """Sum each group of 8 products along the last axis the way the matrix
    unit does: aligned to the group's largest exponent, 10 fractional bits,
    round to nearest with ties away from zero. p: (..., 8n) float32."""
    p = np.asarray(p, np.float64)
    g = p.reshape(p.shape[:-1] + (-1, 8))
    m = np.max(np.abs(g), axis=-1, keepdims=True)
    e = np.floor(np.log2(np.where(m > 0, m, 1.0)))
    q = np.exp2(e - 10)
    r = np.sign(g) * np.floor(np.abs(g) / q + 0.5) * q
    return np.where(m > 0, r, 0.0).sum(axis=-1)


def row_sums(sq):
    """matmul(squares, ones) over the row's tiles in kernel order: tile
    t = 0..Wt-1, inner faces 0 then 1; FP32 Dst rounding after each face.
    sq: (rows, D) float32 squares. Returns (rows,) float32."""
    s = group_sums(tf32(sq))                       # (rows, D / 8)
    per_face = s.reshape(s.shape[0], -1, 2).sum(axis=-1)   # (rows, D / 16)
    acc = np.zeros(sq.shape[0], F32)
    for k in range(per_face.shape[1]):
        acc = (acc.astype(np.float64) + per_face[:, k]).astype(F32)
    return acc


def emulate(x, g):
    x = np.asarray(x, F32)
    rows, d = x.shape
    gf = expand_g(g)                                # (32, D)
    sq = (x * x).astype(F32)                        # exact for BF16 x
    total = row_sums(sq)
    mean = (total * F32(1.0 / d)).astype(F32)
    v = (mean + F32(EPS)).astype(F32)
    inv = (1.0 / np.sqrt(v.astype(np.float64))).astype(F32)
    y = (x * inv[:, None]).astype(F32)
    y = (y * gf[np.arange(rows) % TILE]).astype(F32)
    return {'y': y}
