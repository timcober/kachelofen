"""Host tests of the square kernel (no device)."""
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


def test_runs_cover_every_tile_once():
    runs = kernel.split_runs(11, 10, 512, max_cores=1)
    assert [(s, n) for _, s, n in runs] == [(0, 512)]
