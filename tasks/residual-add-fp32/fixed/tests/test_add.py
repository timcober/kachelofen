"""Host tests of the corrected residual add kernel (no device).

A page model of the reader catches the fault: the pages one core reads
must be exactly its run, in order."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import re

import emulate  # noqa: E402
import kernel  # noqa: E402


def test_emulation_is_one_fp32_add():
    r = np.random.default_rng(0)
    a, b = (r.standard_normal((2, 3, 32, 32), dtype=np.float32) for _ in range(2))
    y = emulate.emulate(a, b)['y']
    assert y.dtype == np.float32 and np.array_equal(y, a + b)


def page_expr(reader):
    """The page index the reader passes to noc_async_read_page (one form)."""
    exprs = set(re.findall(r'noc_async_read_page\(([^,]+),', reader))
    assert len(exprs) == 1, exprs
    return exprs.pop().strip()


def pages_read(expr, start, num_tiles, block):
    """Python model of the reader's loop with the kernel's page expression."""
    out = []
    for t in range(0, num_tiles, block):
        n = min(block, num_tiles - t)
        for i in range(n):
            out.append(eval(expr, {}, {'start': start, 't': t, 'i': i}))
    return out


@pytest.mark.parametrize('num_tiles', [1, 2, 4, 5, 12, 33])
def test_reader_reads_each_page_of_its_run_once(num_tiles):
    expr = page_expr(kernel.READER)
    assert pages_read(expr, 24, num_tiles, kernel.BLOCK) == list(range(24, 24 + num_tiles))


def test_page_model_catches_the_old_index():
    assert pages_read('start + i', 24, 12, 4) != list(range(24, 36))
    assert pages_read('start + i', 24, 2, 4) == [24, 25]     # hidden with T <= BLOCK


def test_fp32_cbs_unpack_to_dest_in_fp32():
    src = Path(kernel.__file__).read_text()
    for cb in ('CB_A', 'CB_B'):
        assert f'unpack[{cb}] = ttnn.UnpackToDestMode.UnpackToDestFp32' in src


def test_each_row_has_its_own_core_and_run():
    runs = kernel.plan_runs(11, 10, 16, 12)
    assert [(s, n) for _, s, n in runs] == [(12 * r, 12) for r in range(16)]
