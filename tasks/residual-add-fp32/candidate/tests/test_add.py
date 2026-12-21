"""Host tests of the residual add kernel (no device)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402


def test_emulation_is_one_fp32_add():
    r = np.random.default_rng(0)
    a, b = (r.standard_normal((2, 3, 32, 32), dtype=np.float32) for _ in range(2))
    y = emulate.emulate(a, b)['y']
    assert y.dtype == np.float32 and np.array_equal(y, a + b)


def test_each_row_has_its_own_core_and_run():
    runs = kernel.plan_runs(11, 10, 16, 12)
    assert len({c for c, _, _ in runs}) == 16
    assert [(s, n) for _, s, n in runs] == [(12 * r, 12) for r in range(16)]
