"""Host tests of the running-sum kernel (no device)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402


def test_emulation_matches_float64():
    x = np.random.default_rng(0).standard_normal((4, 33, 32, 32), dtype=np.float32)
    y = emulate.emulate(x)['y']
    ref = x.astype(np.float64).sum(axis=1, keepdims=True)
    assert y.shape == (4, 1, 32, 32) and y.dtype == np.float32
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 1e-6
