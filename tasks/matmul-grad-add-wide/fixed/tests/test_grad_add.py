"""Host tests of the fused 2D gradient-add matmul (no device)."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402


def data(m, k, n, seed=0):
    r = np.random.default_rng(seed)
    return tuple(emulate.pack_bf16(s * r.standard_normal(shape, dtype=np.float32))
                 for s, shape in ((1, (k, m)), (1, (k, n)), (np.sqrt(k), (m, n))))


def test_error_against_float64():
    g, x, old = data(64, 256, 64)
    want = old.astype(np.float64) + g.astype(np.float64).T @ x.astype(np.float64)
    y = emulate.emulate(g, x, old)['y']
    assert np.linalg.norm(y - want) / np.linalg.norm(want) < 5e-3


def test_the_product_is_rounded_before_the_add():
    # 1 + 2^-8 is a tie: it goes to 1 + 2^-7 first, and then 2^-8 more is a tie again
    g, x, old = (np.zeros((32, 32), np.float32) for _ in range(3))
    g[0, 0], x[0, 0], g[1, 0], x[1, 0], old[0, 0] = 1, 1, 1, 2.0 ** -8, 2.0 ** -8
    assert emulate.emulate(g, x, old)['y'][0, 0] == 1 + 2 * 2.0 ** -7
    assert emulate.pack_bf16(np.float32(1 + 2 * 2.0 ** -8)) == 1 + 2.0 ** -7   # one rounding


def test_one_rounding_gives_other_bits():
    g, x, old = data(64, 256, 64)
    once = emulate.pack_bf16(old.astype(np.float64) + emulate.product(g, x))
    share = np.mean(once != emulate.emulate(g, x, old)['y'])
    assert 0.2 < share < 0.4


def body(name):
    src = kernel.COMPUTE
    start = src.index(f'void {name}(')
    return src[start:src.index('\n}\n', start)]


def test_old_meets_only_the_rounded_product():
    main = body('kernel_main')
    # never loaded into Dst with the products: the main loop only drops the unused tiles of a narrow part
    assert re.findall(r'.*\bold\b.*', main) == [' ' * 24 + f'cb_{do}_front(old, rest);' for do in ('wait', 'pop')]
    assert re.search(r'pack_four\(dw, 0\);\s*\} else', main) and main.count('add_old(w);') == 1
    assert 'add_tiles(old, dw, n, n, n)' in body('add_old')
    assert re.search(r'if \(last\) \{\s*load_to_dst\(sum\);', main)


def test_the_small_uneven_shape_is_cut_like_the_real_one():
    assert kernel.cut(24, 64) == {(0, 0): (0, 13, 0, 32), (0, 1): (13, 11, 0, 32),
                                  (1, 0): (0, 13, 32, 32), (1, 1): (13, 11, 32, 32)}
    assert {(rows, cols) for _, rows, _, cols in kernel.cut(128, 384).values()} == {(13, 32), (11, 32)}
    assert (kernel.parts(13), kernel.parts(11)) == ([7, 6], [7, 4])


@pytest.mark.parametrize('shape', [(4, 8), (8, 4), (48, 48), (24, 64), (128, 384)])
def test_every_output_tile_is_made_once(shape):
    tiles = [(m, n) for m0, rows, n0, cols in kernel.cut(*shape).values()
             for m in range(m0, m0 + rows) for n in range(n0, n0 + cols)]
    assert len(tiles) == len(set(tiles)) == shape[0] * shape[1]


def test_buffers_fit_and_move_whole_blocks():
    size = kernel.buffers(64)
    assert sum(tiles * (4 if fp32 else 2) for fp32, tiles in size.values()) == 1352   # KiB, of 1,400
    block = kernel.BLOCK * kernel.WIDTH
    assert size[kernel.CB_SUM] == (True, block) and size[kernel.CB_GT][1] % block == size[kernel.CB_G][1] % block == 0
    # also a narrow part (6 or 4 rows) is pushed as a whole block
    assert kernel.WRITER.count('cb_push_back(tt::CBIndex::c_5, b * W)') == 1
    assert kernel.WRITER.count('cb_push_back(tt::CBIndex::c_2, b * W)') == 1
    assert 'skip_rest(gt, rest)' in kernel.COMPUTE and 'skip_rest(sum, rest)' in kernel.COMPUTE and 'skip_rest(out, rest)' in kernel.COMPUTE
