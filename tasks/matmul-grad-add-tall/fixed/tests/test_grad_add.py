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
    # never loaded into Dst with the products: the main loop only drops the unused tiles of a narrow part
    assert re.findall(r'.*\bold\b.*', body('kernel_main')) == [' ' * 16 + f'cb_{do}_front(old, rest);' for do in ('wait', 'pop')]
    assert not re.search(r'\bold\b', body('add_step') + body('last_step'))
    assert 'load_to_dst(sum);' in body('last_step') and 'pack_four(dw);' in body('last_step')
    assert 'add_tiles(old, dw, m, m, m)' in body('add_old')


def test_each_step_of_the_sum_is_one_k_tile():
    """in0_block_w 1 fixes the bits: a product of more K tiles in Dst would be another order of rounding."""
    for name in ('add_step', 'last_step'):
        assert re.findall(r'matmul_block\((.*)\);', body(name)) == ['gt, x, at * b, x_at + n, 0, 0, 1, b, 1']
        assert body(name).count('tile_regs_acquire') == 1 and body(name).count('for (uint32_t k') == 0


def test_the_small_uneven_shape_is_cut_like_the_real_one():
    assert kernel.cut(400, 24) == {(0, 0): (0, 396, 0, 13), (0, 1): (0, 396, 13, 11),
                                   (1, 0): (396, 4, 0, 13), (1, 1): (396, 4, 13, 11)}
    assert {(rows, cols) for _, rows, _, cols in kernel.cut(4748, 128).values()} == {(396, 13), (396, 11), (392, 13), (392, 11)}
    assert (kernel.parts(13), kernel.parts(11)) == ([7, 6], [7, 4])


@pytest.mark.parametrize('shape', [(8, 4), (4, 8), (48, 48), (400, 24), (4748, 128)])
def test_every_output_tile_is_made_once(shape):
    tiles = [(m, n) for m0, rows, n0, cols in kernel.cut(*shape).values()
             for m in range(m0, m0 + rows) for n in range(n0, n0 + cols)]
    assert len(tiles) == len(set(tiles)) == shape[0] * shape[1]


def test_buffers_fit():
    size = kernel.buffers(64)
    assert sum(tiles * (4 if fp32 else 2) for fp32, tiles in size.values()) == 1272   # KiB, of 1,400
    assert size[kernel.CB_SUM] == (True, kernel.BLOCK * kernel.WIDTH)                 # one output block: a push returns to its front
