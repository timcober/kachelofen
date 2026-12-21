"""Host tests of the sigmoid-gate solution (no device)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402


def data(seed=0, shape=(2, 3, 32, 32)):
    r = np.random.default_rng(seed)
    return (r.standard_normal(shape, dtype=np.float32),
            4.0 * r.standard_normal(shape, dtype=np.float32))


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_emulation_matches_float64():
    x, g = data()
    y = emulate.emulate(x, g)['y']
    ref = x.astype(np.float64) / (1.0 + np.exp(-g.astype(np.float64)))
    assert y.dtype == np.float32 and y.shape == x.shape
    assert rel(y, ref) < 1e-6


def test_emulation_catches_a_missing_sigmoid():
    x, g = data()
    ref = x.astype(np.float64) / (1.0 + np.exp(-g.astype(np.float64)))
    assert rel((x * g).astype(np.float32), ref) > 1e-1


@pytest.mark.parametrize('tiles', [1, 7, 110, 128, 1000])
def test_runs_cover_every_tile_once(tiles):
    runs = kernel.split_runs(11, 10, tiles)
    pages = [s + i for _, s, n in runs for i in range(n)]
    assert pages == list(range(tiles))
    assert len({c for c, _, _ in runs}) == len(runs)


def test_reader_block_divides_the_input_cb():
    assert kernel.IN_PAGES % kernel.BLOCK == 0
