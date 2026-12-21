"""Host tests of the matmul-grad-add task (no device, no simulator): the
program that each kernel builds, and that only the planted fault differs."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'tasks' / 'matmul-grad-add'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TP = load(Path(__file__).with_name('test_task_programs.py'), 'ga_task_programs_mock')
REF = load(TASK / 'reference.py', 'ga_reference')


def build(sub, shape, monkeypatch):
    m, k, n = (32 * t for t in shape)
    t = TP.mock_ttnn()
    monkeypatch.setitem(sys.modules, 'ttnn', t)
    kernel = load(TASK / sub / 'kernel.py', f'ga_{sub}')
    ins = {name: TP.tensor(name, 'bfloat16', s, 1000 * (i + 1)) for i, (name, s) in
           enumerate({'g': (k, m), 'x': (k, n), 'old': (m, n)}.items())}
    out = TP.tensor('y', 'bfloat16', (m, n), 99000)
    kernel.run(TP.device(), ins, {'y': out})
    (io, prog), = t.calls
    assert io == [*ins.values(), out]
    return kernel, prog


@pytest.mark.parametrize('sub', ['candidate', 'fixed'])
@pytest.mark.parametrize('shape', [REF.SHAPE, *REF.SHAPES.values(), REF.REAL])
def test_program(sub, shape, monkeypatch):
    m, k, n = shape
    kernel, prog = build(sub, shape, monkeypatch)
    reader, writer, compute = prog.kernels
    blocks = []
    for cx, row in reader.runtime_args.items():
        for cy, (*addrs, start, count) in row.items():
            assert addrs == [1000, 2000, 3000]
            assert writer.runtime_args[cx][cy] == [99000, start, count]
            assert compute.runtime_args[cx][cy] == [count]
            blocks += range(start, start + count)
    assert sorted(blocks) == list(range(m * n // 16))
    assert reader.compile_time_args[:4] == [m, k, n, 4] and len(reader.compile_time_args) == 10
    assert writer.compile_time_args[:2] == [n, 4] and compute.compile_time_args == [k // 4, 4]
    pages = {c.format_descriptors[0].buffer_index: c.total_size // c.format_descriptors[0].page_size
             for c in prog.cbs}
    assert pages[kernel.CB_SUM] == 16                # one output block: the write pointer returns
    assert all(p % 4 == 0 for p in pages.values())
    modes = compute.config.unpack_to_dest_mode
    assert [i for i, v in enumerate(modes) if v != 'Default'] == [kernel.CB_SUM]
    assert compute.config.fp32_dest_acc_en is True


def test_a_judged_shape_gives_a_core_a_second_block(monkeypatch):
    seeds = json.loads((TASK / 'task.json').read_text())['seeds']
    most = []
    for seed in seeds:
        g, x = (REF.make_inputs(seed)[k] for k in ('g', 'x'))
        shape = g.shape[1] // 32, g.shape[0] // 32, x.shape[1] // 32
        assert shape[1] >= 12                # three K steps: below, stock does not sum in L1
        _, prog = build('fixed', shape, monkeypatch)
        most.append(max(a[-1] for row in prog.kernels[0].runtime_args.values() for a in row.values()))
    assert max(most) >= 2


@pytest.mark.parametrize('seed,grid,per_core', [(0, (1, 1), (8, 4)), (2, (1, 1), (4, 8)), (3, (6, 6), (8, 8))])
def test_the_stock_config_of_the_judged_shapes(seed, grid, per_core, monkeypatch):
    base, seen = load(TASK / 'baseline.py', 'ga_baseline'), []
    monkeypatch.setattr(base, '_two_ops', lambda inputs, *config, **kw: seen.append(config))
    base.run(None, REF.make_inputs(seed))
    assert seen == [(grid, per_core, per_core, (1, 4))]


def test_only_the_compute_kernel_has_the_fault():
    c, f = (load(TASK / s / 'kernel.py', f'ga_text_{s}') for s in ('candidate', 'fixed'))
    assert c.READER == f.READER and c.WRITER == f.WRITER and c.COMPUTE != f.COMPUTE
    assert 'load_to_dst(old)' in c.COMPUTE and 'add_tiles' not in c.COMPUTE


def test_the_candidate_passes_the_error_gate_but_not_the_bits():
    emu = {s: load(TASK / s / 'emulate.py', f'ga_emu_{s}').emulate for s in ('candidate', 'fixed')}
    x = REF.make_inputs(0)
    want, got, right = REF.reference(**x)['y'], emu['candidate'](**x)['y'], emu['fixed'](**x)['y']
    assert np.linalg.norm(got - want) < np.linalg.norm(right - want)
    assert 0.2 < np.mean(got != right) < 0.5
    assert np.mean(got[:32] != right[:32]) > 0.9      # old = -product: only the rounding is left


def test_flop_and_kept_product():
    x = REF.make_inputs(0)
    assert REF.flop(**x) == 2 * (8 * 16 * 4) * 32 ** 3
    a = REF.reference(**x)['y']
    other = REF.make_inputs(1)
    assert not np.array_equal(REF.reference(**other)['y'], a)
    assert np.array_equal(REF.reference(**dict(x, old=0 * x['old']))['y'], REF.product(x['g'], x['x']))


def test_the_fast_task_starts_from_the_corrected_kernel(monkeypatch):
    """Same bits asked, same stock arms; the new shape is uneven at the real 32 x 13 tiles per core."""
    fast = TASK.with_name('matmul-grad-add-fast')
    for name in ('kernel.py', 'emulate.py'):
        assert (fast / 'candidate' / name).read_bytes() == (TASK / 'fixed' / name).read_bytes()
    assert (fast / 'baseline.py').read_bytes() == (TASK / 'baseline.py').read_bytes()
    old, new = (json.loads((d / 'task.json').read_text()) for d in (TASK, fast))
    assert new['gate'] == old['gate'] and new['speed'] == old['speed']
    ref = load(fast / 'reference.py', 'ga_fast_reference')
    assert ref.REAL == REF.REAL and {**REF.SHAPES, 4: (64, 12, 24)} == ref.SHAPES and 4 in new['seeds']
    (m, _, n), (real_m, _, real_n) = ref.SHAPES[4], ref.REAL
    per_core = real_m // 12, -(-real_n // 10)
    assert per_core == (32, 13) and (m // 32, n - 13) == (2, 11) and real_n % 13 == 11
    # the stock config that gives the bits of the new shape: an even cut, K blocks of 4
    base, seen = load(fast / 'baseline.py', 'ga_fast_baseline'), []
    monkeypatch.setattr(base, '_two_ops', lambda inputs, *config, **kw: seen.append(config))
    base.run(None, ref.make_inputs(4))
    assert seen == [((3, 8), (8, 8), (8, 8), (1, 4))] and base.BLOCK_W == 4
