import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from emulate import emulate  # noqa: E402


def test_output_shapes():
    values = emulate(np.ones((64, 64), np.float32))
    assert set(values) == {'y', 'z'}
    assert all(v.shape == (64, 64) for v in values.values())
