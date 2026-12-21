"""Frozen reference for embedding-grad-inplace: float64 held + the token rows
of `de`, each added to the table row of its id. The ids are made so that each
likely mistake shows: ids that repeat inside and between groups of 32 tokens,
the first and the last row of the table, a tile row with one token, tile rows
without a token, and one id whose three rows (x, b, -b) lose a part of x in
FP32 only if they are added in the order of the tokens. One more id has b and
-b in group 0 and x in group 1: a part of x is lost if group 1 comes first.
`held` has -0 in many places: an add of +0 turns it into +0, so a needless
write shows."""
import numpy as np

TILE = 32
# seed: (table rows, width, tokens), the first two in tiles
SHAPES = {2: (10, 4, 64), 3: (64, 8, 256)}
SHAPE, REAL = (10, 4, 96), (4748, 128, 2048)
_held = {}


def bf16_rne(a):
    """float32 values rounded to the nearest BF16 (ties to even)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))


def token_ids(rng, rows, tokens):
    """Tile row 1 gets one token, 2 and 5 none; token 4 to 6: the id of the
    order test; 7, 8 and 40: one id, twice in group 0 and once in group 1; 9, 10
    and 41: the id of the test of the group order."""
    free = np.setdiff1d(np.arange(rows), [1, 2, 5])
    ids = rng.choice(free, tokens) * TILE + rng.integers(0, TILE, tokens)
    order, twice, groups = 3 * TILE + 17, 4 * TILE + 9, 6 * TILE + 3
    ids[np.isin(ids, [order, twice, groups])] += 1
    ids[0], ids[1], ids[2] = rows * TILE - 1, 0, TILE + 5
    ids[4:7] = order
    ids[[7, 8, 40]] = twice
    ids[[9, 10, 41]] = groups
    return ids.astype(np.uint32)


def _rows(rng, rows, width, zeros=0.0):
    a = bf16_rne(rng.standard_normal((rows, width), dtype=np.float32))
    if zeros:
        a[rng.random(a.shape) < zeros] = -0.0
    return a


def make_inputs(seed):
    rows, wide, tokens = SHAPES.get(seed, SHAPE)
    rng = np.random.default_rng(seed)
    ids = token_ids(rng, rows, tokens)
    de = _rows(rng, tokens, wide * TILE)
    de[5] *= 2.0 ** 16
    de[6] = -de[5]
    de[9] *= 2.0 ** 16
    de[10] = -de[9]
    held = _rows(rng, rows * TILE, wide * TILE, 1 / 16)
    return {'ids': ids.reshape(1, 1, 1, -1), 'de': de[None, None], 'held': held[None, None]}


def _speed(seed, ids):
    rows, wide, tokens = REAL
    if not _held:  # 2.5 GB on the host: one table for all seeds, a block repeated
        block = _rows(np.random.default_rng(0), 101 * TILE, wide * TILE, 1 / 16)
        _held[0] = np.tile(block, (rows // 101 + 1, 1))[None, None, :rows * TILE]
    return {'ids': ids.astype(np.uint32).reshape(1, 1, 1, -1),
            'de': _rows(np.random.default_rng(seed), tokens, wide * TILE)[None, None], 'held': _held[0]}


def make_speed_inputs(seed):
    """Synthetic workload with fixed locality across gradient seeds."""
    rng = np.random.default_rng(42)
    rows, _, tokens = REAL
    active = rng.choice(rows, 300, replace=False)
    # Reserve one hot ID in every group. Cycle through the other rows
    # without repeating a row within a group, then fill with repeats.
    groups = tokens // TILE
    per_group, extra = divmod(1158 - groups, groups)
    ids = np.empty((groups, TILE), dtype=np.uint32)
    start = 0
    for i, group in enumerate(ids):
        count = per_group + (i < extra)
        selected = active[1 + np.arange(start, start + count) % (len(active) - 1)]
        group[0] = active[0] * TILE
        group[1:count + 1] = selected * TILE + rng.integers(TILE, size=count)
        group[count + 1:] = rng.choice(group[:count + 1], TILE - count - 1)
        rng.shuffle(group)
        start += count
    return _speed(seed, ids.ravel())


def make_zipf_inputs(seed):
    """A harder case: ids by a Zipf law over a shuffled table. About a
    thousand tile rows touched."""
    rows, _, tokens = REAL
    p = 1 / np.arange(1, rows * TILE + 1)
    ids = np.random.default_rng(seed).choice(len(p), tokens, p=p / p.sum())
    return _speed(seed, np.random.default_rng(1).permutation(rows * TILE)[ids])


REPORT_SPEED = {'zipf': make_zipf_inputs}  # timed and checked, the speed is not gated


def reference(ids, de, held):
    y = np.array(held, np.float64)
    np.add.at(y[0, 0], np.ravel(ids).astype(np.int64), np.asarray(de, np.float64)[0, 0])
    return {'y': y}


def keep(ids, de, held):
    """The elements that the kernel must not write: every tile row without a token."""
    mask = np.ones(np.shape(held), bool)
    for r in np.unique(np.ravel(ids).astype(np.int64) // TILE):
        mask[0, 0, r * TILE:(r + 1) * TILE] = False
    return {'y': mask}
