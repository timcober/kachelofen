"""Host tests of the tasks' generic_op host code (no device, no simulator).

A recording mock of the ttnn descriptor API runs each kernel's `run()` and
checks the program it builds: every tile is read and written exactly once,
the runtime-argument layout matches the kernels' get_arg_val order, the
compile-time arguments are [BLOCK] + each input's accessor arguments, every
reader block divides its CB, and FP32 input CBs unpack to Dst in FP32. The
judge's host stage does not run this code; the simulator would be the first
to see a fault here.
"""
import importlib.util
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

TASKS = Path(__file__).resolve().parents[1] / 'tasks'
GRID = (11, 10)           # libttsim_bh grid (skill reference simulator.md)


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def mock_ttnn():
    t = types.ModuleType('ttnn')
    t.bfloat16, t.float32, t.TILE_LAYOUT = 'bfloat16', 'float32', 'TILE'
    t.CoreCoord = lambda x, y: (x, y)
    t.CoreRange = lambda a, b: (a, b)
    t.CoreRangeSet = lambda ranges: list(ranges)
    t.CBFormatDescriptor = lambda **kw: Obj(**kw)
    t.CBDescriptor = lambda **kw: Obj(**kw)
    t.MathFidelity = Obj(HiFi4='HiFi4')
    t.UnpackToDestMode = Obj(Default='Default', UnpackToDestFp32='UnpackToDestFp32')
    t.ComputeConfigDescriptor = lambda **kw: Obj(kind='compute', **kw)
    t.ReaderConfigDescriptor = lambda: Obj(kind='reader')
    t.WriterConfigDescriptor = lambda: Obj(kind='writer')
    t.RuntimeArgs = lambda: defaultdict(dict)
    kd = lambda **kw: Obj(**kw)  # noqa: E731
    kd.SourceType = Obj(SOURCE_CODE='SOURCE_CODE')
    t.KernelDescriptor = kd
    t.ProgramDescriptor = lambda **kw: Obj(**kw)

    class TAA:
        def __init__(self, tensor):
            self.tensor = tensor

        def get_compile_time_args(self):
            return [f'acc:{self.tensor.name}:0', f'acc:{self.tensor.name}:1']
    t.TensorAccessorArgs = TAA
    t.calls = []

    def generic_op(io, program):
        t.calls.append((io, program))
        return io[-1]
    t.generic_op = generic_op
    return t


def tensor(name, dtype, shape, addr):
    return Obj(name=name, dtype=dtype, layout='TILE', padded_shape=list(shape),
               buffer_address=lambda: addr)


def device():
    return Obj(compute_with_storage_grid_size=lambda: Obj(x=GRID[0], y=GRID[1]))


def load(path):
    spec = importlib.util.spec_from_file_location(f'k{abs(hash(str(path)))}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(task, sub, monkeypatch):
    d = TASKS / task
    tj = json.loads((d / 'task.json').read_text())
    ref = load(d / 'reference.py')
    x = ref.make_inputs(0)
    shape = next(iter(x.values())).shape
    t = mock_ttnn()
    monkeypatch.setitem(sys.modules, 'ttnn', t)
    k = load(d / sub / 'kernel.py')
    ins = {n: tensor(n, tj['inputs'][n]['dtype'], shape, 1000 * (i + 1))
           for i, n in enumerate(tj['inputs'])}
    out = tensor('y', 'float32', shape, 99000)
    k.run(device(), ins, {'y': out})
    return tj, k, t, ins, out, int(np.prod(shape[:-2]))


PROGRAMS = [('sigmoid-gate', 'fixed'), ('square-eltwise', 'candidate'),
            ('square-eltwise', 'fixed'), ('residual-add-fp32', 'candidate'),
            ('residual-add-fp32', 'fixed')]


@pytest.mark.parametrize('task,sub', PROGRAMS)
def test_program_reads_and_writes_every_tile_once(task, sub, monkeypatch):
    tj, k, t, ins, out, tiles = build(task, sub, monkeypatch)
    assert len(t.calls) == 1
    io, prog = t.calls[0]
    assert io == list(ins.values()) + [out]
    reader, writer, compute = prog.kernels
    assert (reader.config.kind, writer.config.kind, compute.config.kind) == \
        ('reader', 'writer', 'compute')
    cores = {c for c, _ in reader.core_ranges}
    rr, wr, cr = reader.runtime_args, writer.runtime_args, compute.runtime_args
    got_r, got_w = [], []
    seen = set()
    for cx, row in rr.items():
        for cy, args in row.items():
            seen.add((cx, cy))
            *addrs, count, start = args
            assert addrs == [v.buffer_address() for v in ins.values()]
            assert wr[cx][cy] == [out.buffer_address(), count, start]
            assert cr[cx][cy] == [count]
            got_r += range(start, start + count)
    assert seen == cores and len(cores) <= GRID[0] * GRID[1]
    assert sorted(got_r) == list(range(tiles))
    for c in (reader, writer, compute):
        assert {cc for cc, _ in c.core_ranges} == cores


@pytest.mark.parametrize('task,sub', PROGRAMS)
def test_compile_args_cbs_and_unpack_modes(task, sub, monkeypatch):
    tj, k, t, ins, out, tiles = build(task, sub, monkeypatch)
    _, prog = t.calls[0]
    reader, writer, compute = prog.kernels
    acc = [a for n in ins for a in (f'acc:{n}:0', f'acc:{n}:1')]
    assert reader.compile_time_args == [k.BLOCK] + acc
    assert writer.compile_time_args == ['acc:y:0', 'acc:y:1']
    cbs = {c.format_descriptors[0].buffer_index: c for c in prog.cbs}
    in_cbs = [0, 1][:len(ins)]
    assert set(cbs) == set(in_cbs) | {16}
    for i, n in zip(in_cbs, ins):
        c = cbs[i]
        f = c.format_descriptors[0]
        assert f.data_format == tj['inputs'][n]['dtype']
        page = 2048 if f.data_format == 'bfloat16' else 4096
        assert f.page_size == page and c.total_size % page == 0
        assert (c.total_size // page) % k.BLOCK == 0, 'reader block must divide the CB'
        mode = compute.config.unpack_to_dest_mode[i]
        want = 'UnpackToDestFp32' if f.data_format == 'float32' else 'Default'
        assert mode == want
    o = cbs[16].format_descriptors[0]
    assert o.data_format == 'float32' and o.page_size == 4096
    assert compute.config.fp32_dest_acc_en is True
    total = sum(c.total_size for c in prog.cbs)
    assert total < 1427 * 1024


def test_speed_task_candidate_is_one_core_block_one_and_fixed_is_wide(monkeypatch):
    *_, t, _, _, _ = build('square-eltwise', 'candidate', monkeypatch)
    slow = t.calls[0][1].kernels[0]
    *_, t, _, _, _ = build('square-eltwise', 'fixed', monkeypatch)
    fast = t.calls[0][1].kernels[0]
    assert len(slow.core_ranges) == 1 and slow.compile_time_args[0] == 1
    assert len(fast.core_ranges) == GRID[0] * GRID[1] and fast.compile_time_args[0] > 1


def test_write_task_stub_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ttnn', mock_ttnn())
    k = load(TASKS / 'sigmoid-gate' / 'candidate' / 'kernel.py')
    with pytest.raises(NotImplementedError):
        k.run(device(), {}, {})


def test_mock_catches_a_shadowed_tensor_name(monkeypatch, tmp_path):
    # The fault the generator first had: loop variables (x, y) shadowed the
    # input tensor x, so x.buffer_address() failed on an int.
    src = (TASKS / 'sigmoid-gate' / 'fixed' / 'kernel.py').read_text()
    bad = src.replace('for (cx, cy), start, count in runs:', 'for (x, y), start, count in runs:')
    bad = bad.replace('reader_rt[cx][cy]', 'reader_rt[x][y]')
    assert bad != src
    p = tmp_path / 'shadow.py'
    p.write_text(bad)
    monkeypatch.setitem(sys.modules, 'ttnn', mock_ttnn())
    k = load(p)
    ins = {n: tensor(n, 'bfloat16', (8, 16, 32, 32), 1000 * (i + 1))
           for i, n in enumerate(('x', 'g'))}
    with pytest.raises(AttributeError):
        k.run(device(), ins, {'y': tensor('y', 'float32', (8, 16, 32, 32), 9)})


def test_fix_task_fault_is_only_the_page_index():
    c = load(TASKS / 'residual-add-fp32' / 'candidate' / 'kernel.py')
    f = load(TASKS / 'residual-add-fp32' / 'fixed' / 'kernel.py')
    assert c.COMPUTE == f.COMPUTE and c.WRITER == f.WRITER and c.BLOCK == f.BLOCK
    assert c.READER.replace('start + i,', 'start + t + i,') == f.READER
    assert c.READER.count('start + i,') == 2
