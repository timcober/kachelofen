"""Host tests of the multi-core matmul kernel (no device)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402

GATE = 3e-3   # max_rel_l2 in task.json


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def test_emulation_matches_float64():
    r = np.random.default_rng(0)
    a = bf16(r.standard_normal((256, 32), dtype=np.float32))
    b = bf16(r.standard_normal((32, 256), dtype=np.float32))
    y = emulate.emulate(a, b)['y']
    ref = a.astype(np.float64) @ b.astype(np.float64)
    assert y.shape == (256, 256) and y.dtype == np.float32
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < GATE / 100


def test_plan_gives_every_output_tile_a_core():
    runs = kernel.split_runs(11, 10, 64)
    assert len({c for c, _, _ in runs}) == 64
    assert [(s, n) for _, s, n in runs] == [(t, 1) for t in range(64)]
