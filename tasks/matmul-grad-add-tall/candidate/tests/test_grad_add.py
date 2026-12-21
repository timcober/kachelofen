"""Host tests of the corrected gradient-add matmul (no device)."""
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
    assert not re.search(r'\bold\b', main)      # never loaded into Dst with the products
    assert re.search(r'pack_row\(dw, 0\);\s*add_old\(\);', main)
    assert 'add_tiles(old, dw, n, n, n)' in body('add_old')
    assert re.search(r'if \(left == 0\) \{\s*load_to_dst\(sum\);', main)


@pytest.mark.parametrize('blocks', [1, 2, 109, 110, 111, 3072])
def test_split_gives_every_block_to_one_core(blocks):
    runs = kernel.split_runs(11, 10, blocks)
    assert [b for _, s, c in runs for b in range(s, s + c)] == list(range(blocks))
    assert len({core for core, _, _ in runs}) == len(runs) <= 110
