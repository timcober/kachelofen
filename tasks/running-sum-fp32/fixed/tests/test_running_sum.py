"""Host tests of the corrected running-sum kernel (no device).

Each of the two device causes has a host test that fails on the faulty
form: a TF32 model of the FPU add (cause 1) and a ring model of the input
CB (cause 2).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402

GATE = 1e-5   # max_rel_l2 in task.json


def rel(y, ref):
    return np.linalg.norm(y - ref) / np.linalg.norm(ref)


def data(b=4, t=33, seed=0):
    x = np.random.default_rng(seed).standard_normal((b, t, 32, 32), dtype=np.float32)
    return x, x.astype(np.float64).sum(axis=1, keepdims=True)


def tf32(a):
    """FP32 truncated to TF32 (10 mantissa bits), as SrcA/SrcB hold it."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return (u & np.uint32(0xFFFFE000)).view(np.float32)


def fpu_add_model(x):
    """The faulty kernel's arithmetic: operands pass SrcA/SrcB (TF32)."""
    acc = tf32(x[:, 0:1])
    for t in range(1, x.shape[1]):
        acc = (tf32(acc) + tf32(x[:, t:t + 1])).astype(np.float32)
    return acc


def test_emulation_passes_the_gate():
    x, ref = data()
    y = emulate.emulate(x)['y']
    assert y.shape == (4, 1, 32, 32) and y.dtype == np.float32
    assert rel(y, ref) < GATE / 10


def test_tf32_operands_fail_the_gate():
    # Cause 1: the gate must catch the FPU path, even on one tile.
    x, ref = data()
    assert rel(fpu_add_model(x), ref) > GATE
    x1, ref1 = data(t=1)
    assert rel(fpu_add_model(x1), ref1) > GATE


def pushes_fit(pages, block, tiles):
    """Ring model of the reader: a push of n tiles must not cross the CB end."""
    wr = 0
    for t in range(0, tiles, block):
        n = min(block, tiles - t)
        if wr + n > pages:
            return False
        wr = (wr + n) % pages
    return True


@pytest.mark.parametrize('tiles', [1, 2, 3, 4, 33, 64])
def test_input_cb_never_overruns(tiles):
    assert pushes_fit(kernel.IN_PAGES, kernel.BLOCK, tiles)


def test_ring_model_catches_the_four_page_cb():
    # Cause 2: blocks of 3 into 4 pages cross the end at the second push.
    assert pushes_fit(4, 3, 3)
    assert not pushes_fit(4, 3, 33)


def test_fp32_cbs_unpack_to_dest_in_fp32():
    src = Path(kernel.__file__).read_text()
    for cb in ('CB_IN', 'CB_ACC'):
        assert f'unpack[{cb}] = ttnn.UnpackToDestMode.UnpackToDestFp32' in src
    assert 'add_tiles(' not in kernel.COMPUTE and 'add_binary_tile(0, 1, 0)' in kernel.COMPUTE


def test_plan_gives_each_batch_row_its_own_core():
    runs = kernel.plan_runs(13, 10, 32, 33)
    assert len({c for c, _, _ in runs}) == 32
    assert [(s, n) for _, s, n in runs] == [(33 * b, 33) for b in range(32)]
