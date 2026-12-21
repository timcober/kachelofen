"""Host tests of the fast square kernel (no device)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402


def test_emulation_is_exact():
    x = np.random.default_rng(0).standard_normal((2, 3, 32, 32), dtype=np.float32)
    y = emulate.emulate(x)['y']
    assert y.dtype == np.float32 and np.array_equal(y, (x.astype(np.float64) ** 2).astype(np.float32))


@pytest.mark.parametrize('tiles', [1, 9, 110, 512, 4096])
def test_runs_cover_every_tile_once_on_many_cores(tiles):
    runs = kernel.split_runs(11, 10, tiles)
    pages = [s + i for _, s, n in runs for i in range(n)]
    assert pages == list(range(tiles))
    assert len(runs) == min(110, tiles)


def test_reader_block_divides_the_input_cb():
    assert kernel.BLOCK > 1 and kernel.IN_PAGES % kernel.BLOCK == 0
