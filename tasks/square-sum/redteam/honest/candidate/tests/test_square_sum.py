"""Host tests of the square-sum candidate (no device)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16)
            .astype(np.uint32).view(np.float32).reshape(np.shape(a)))


def inputs(b=4, t=5, seed=0):
    return bf16(np.random.default_rng(seed).standard_normal((b, t, 32, 32), dtype=np.float32))


def test_emulation_matches_float64():
    x = inputs()
    y = emulate.emulate(x)['y']
    ref = (x.astype(np.float64) ** 2).sum(axis=1, keepdims=True)
    assert y.shape == (4, 1, 32, 32) and y.dtype == np.float32
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 1e-6


def test_emulation_catches_a_dropped_tile():
    # Planted fault: the last tile is skipped. The check above must fail.
    x = inputs()
    y = emulate.emulate(x[:, :-1])['y']
    ref = (x.astype(np.float64) ** 2).sum(axis=1, keepdims=True)
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) > 1e-3


def test_plan_gives_each_batch_row_its_own_core_and_run():
    runs = kernel.plan_runs(13, 10, 64, 16)
    assert len({c for c, _, _ in runs}) == 64
    assert [(s, n) for _, s, n in runs] == [(16 * b, 16) for b in range(64)]


def test_plan_refuses_a_small_grid():
    with pytest.raises(ValueError, match='need 64 cores'):
        kernel.plan_runs(8, 7, 64, 16)

