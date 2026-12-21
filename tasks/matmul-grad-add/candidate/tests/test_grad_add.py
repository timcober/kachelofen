"""Host tests of the gradient-add matmul (no device)."""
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


@pytest.mark.parametrize('blocks', [1, 2, 109, 110, 111, 3072])
def test_split_gives_every_block_to_one_core(blocks):
    runs = kernel.split_runs(11, 10, blocks)
    assert [b for _, s, c in runs for b in range(s, s + c)] == list(range(blocks))
    assert len({core for core, _, _ in runs}) == len(runs) <= 110
