"""The fused 2D matmul of matmul-grad-add-tall/fixed on the host: its program, and its real C++ text on tests/hostmodel
(threads for the RISCs, exact integer data). This shows the data flow and the buffer rules, no bits and no time of a chip."""
import importlib.util
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK, MODEL, T = ROOT / 'tasks' / 'matmul-grad-add-tall', ROOT / 'tests' / 'hostmodel', 16


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TP = load(Path(__file__).with_name('test_task_programs.py'), 'gat_task_programs_mock')
REF = load(TASK / 'reference.py', 'gat_reference')
K = load(TASK / 'fixed' / 'kernel.py', 'gat_kernel')
SHAPES = [REF.SHAPE, *REF.SHAPES.values()]
WIDE = 796, 8, 35                      # 3 x 3 cores: two receivers in each direction; the last core has 4 rows, 9 columns
FAST = load(ROOT / 'tasks' / 'matmul-grad-add-fast' / 'fixed' / 'kernel.py', 'gat_fast')


def build(shape, monkeypatch, grid=(12, 10), in_place=False):
    """The program for (M, K, N) tiles, from the kernel's own run(). A core (x, y) has NoC address (x + 1, y + 2)."""
    m, k, n = (32 * t for t in shape)
    t = TP.mock_ttnn()
    t.SemaphoreDescriptor = lambda **kw: TP.Obj(**kw)
    monkeypatch.setitem(sys.modules, 'ttnn', t)
    device = TP.Obj(compute_with_storage_grid_size=lambda: TP.Obj(x=grid[0], y=grid[1]),
                    worker_core_from_logical_core=lambda c: TP.Obj(x=c[0] + 1, y=c[1] + 2))
    ins = {name: TP.tensor(name, 'bfloat16', s, 1000 * (i + 1)) for i, (name, s) in
           enumerate({'g': (k, m), 'x': (k, n), 'old': (m, n)}.items())}
    K.run(device, ins, {'y': ins['old'] if in_place else TP.tensor('y', 'bfloat16', (m, n), 4000)})
    (_, prog), = t.calls
    return prog


# ------------------------------------------------------------ the cut

def test_the_uneven_shape_is_cut_like_the_real_one():
    assert K.cut(400, 24) == {(0, 0): (0, 396, 0, 13), (0, 1): (0, 396, 13, 11), (1, 0): (396, 4, 0, 13), (1, 1): (396, 4, 13, 11)}
    real = K.cut(REF.REAL[0], REF.REAL[2])
    assert (len(real), max(real)) == (120, (11, 9))
    assert Counter((rows, cols) for _, rows, _, cols in real.values()) == {(396, 13): 99, (396, 11): 11, (392, 13): 9, (392, 11): 1}
    assert (K.parts(13), K.parts(11)) == ([7, 6], [7, 4])


def test_the_multicast_is_that_of_the_fast_kernel():
    assert K.MCAST == FAST.MCAST


@pytest.mark.parametrize('shape', [*SHAPES, REF.REAL])
def test_every_output_tile_is_made_once(shape):
    m, _, n = shape
    made = Counter((r, c) for r0, rows, c0, cols in K.cut(m, n).values() for r in range(r0, r0 + rows) for c in range(c0, c0 + cols))
    assert len(made) == m * n and set(made.values()) == {1}


# ------------------------------------------------------------ the program

def test_buffers_at_the_real_shape(monkeypatch):
    prog = build(REF.REAL, monkeypatch)
    kib = {c.format_descriptors[0].buffer_index: c.total_size / 1024 for c in prog.cbs}
    assert kib == {K.CB_X: 896, K.CB_G: 64, K.CB_GT: 32, K.CB_SUM: 112, K.CB_DW: 56, K.CB_OLD: 56, K.CB_OUT: 56}
    assert sum(kib.values()) == 1272 < 1400
    modes = prog.kernels[2].config.unpack_to_dest_mode
    assert [i for i, m in enumerate(modes) if m == 'UnpackToDestFp32'] == [K.CB_SUM]
    assert [(s.id, s.initial_value) for s in prog.semaphores] == [(i, 0) for i in range(4)]


def test_it_refuses_what_it_cannot_do(monkeypatch):
    with pytest.raises(AssertionError, match='cores'):
        build(REF.REAL, monkeypatch, grid=(11, 10))      # the simulator's grid
    with pytest.raises(AssertionError, match='fewer parts of x'):
        build((8, 8, 16), monkeypatch)                   # 13 + 3 columns: two parts on one core, one on the other


# ------------------------------------------------------------ the kernels' C++ text

@pytest.fixture(scope='module')
def model(tmp_path_factory):
    """run(prog, shape, data, seed, edit) -> (the printed lines, y). Compiles each variant once."""
    if not shutil.which('g++'):
        pytest.skip('no g++')
    root, made = tmp_path_factory.mktemp('hostmodel'), {}
    flags = ['g++', '-std=c++20', '-O2', '-fpermissive', '-w', '-pthread', f'-I{MODEL}']

    def sh(*cmd):
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]

    sh(*flags, '-c', MODEL / 'model.cpp', '-o', root / 'model.o')

    def compiled(prog, edit):
        key = tuple((k.kernel_source, str(k.compile_time_args)) for k in prog.kernels) + (edit,)
        if key not in made:
            d = root / str(len(made))
            d.mkdir()
            objects = []
            for name, kern in zip(('reader', 'writer', 'compute'), prog.kernels):
                text = kern.kernel_source
                if edit and edit[0] == name:
                    assert text.count(edit[1]) == 1, edit[1]
                    text = text.replace(edit[1], edit[2])
                (d / f'{name}.cpp').write_text(text)
                args = ','.join('0' if isinstance(a, str) else str(a) for a in kern.compile_time_args)
                sh(*flags, f'-DKERNEL_CT_ARGS={args}', f'-Dkernel_main={name}_main', '-c', d / f'{name}.cpp', '-o', d / f'{name}.o')
                objects.append(d / f'{name}.o')
            sh(*flags, root / 'model.o', *objects, '-o', d / 'run')
            made[key] = d / 'run'
        return made[key]

    def run(prog, data, seed=0, edit=None):
        exe = compiled(prog, edit)
        lines = [str(len(prog.cbs))]
        for c in prog.cbs:
            page = c.format_descriptors[0].page_size
            lines.append(f'{c.format_descriptors[0].buffer_index} {page} {c.total_size // page}')
        lines.append(str(len(data)))
        for addr, a in data.items():
            tiles(a).tofile(exe.parent / f'{addr}.bin')
            lines.append(f'{addr} {a.size // T ** 2} {exe.parent / f"{addr}.bin"}')
        cores = [(x, y) for x, col in prog.kernels[0].runtime_args.items() for y in col]
        lines.append(str(len(cores)))
        for x, y in cores:
            lines.append(f'{x + 1} {y + 2}')
            for kern in prog.kernels:
                args = kern.runtime_args[x][y]
                lines.append(' '.join(map(str, [len(args), *args])))
        (exe.parent / 'spec').write_text('\n'.join(lines) + '\n')
        p = subprocess.run([exe, exe.parent / 'spec', exe.parent / 'out', str(seed)], capture_output=True, text=True, timeout=300)
        out = np.fromfile(exe.parent / 'out', np.float32) if p.returncode == 0 else None
        return p.stdout.splitlines(), out
    return run


def tiles(a):
    h, w = (s // T for s in a.shape)
    return np.ascontiguousarray(a.reshape(h, T, w, T).swapaxes(1, 2), np.float32)


def numbers(shape, in_place=False):
    m, k, n = (T * t for t in shape)
    r = np.random.default_rng(1)
    g, x, old = (r.integers(-9, 10, s).astype(np.float32) for s in ((k, m), (k, n), (m, n)))
    data = {1000: g, 2000: x, 3000: old}
    return data if in_place else {**data, 4000: np.full((m, n), 7e7, np.float32)}, tiles(old + g.T @ x).ravel()


@pytest.mark.parametrize('seed', [0, 1, 2])
@pytest.mark.parametrize('shape', [*SHAPES, WIDE])
def test_the_kernels_make_the_right_numbers(shape, seed, model, monkeypatch):
    m, k, n = shape
    data, want = numbers(shape)
    said, y = model(build(shape, monkeypatch), data, seed)
    assert said[-1] == 'ok', said
    assert np.array_equal(y, want)
    num_parts = len(K.parts(min(13, n)))
    assert said[:-1] == [f'tensor 1000 reads {num_parts * m * k} writes 0 most 0', f'tensor 2000 reads {k * n} writes 0 most 0',
                         f'tensor 3000 reads {m * n} writes 0 most 0', f'tensor 4000 reads 0 writes {m * n} most 1']


def test_the_result_can_go_into_the_old_gradient(model, monkeypatch):
    shape = REF.SHAPES[4]
    data, want = numbers(shape, in_place=True)
    said, y = model(build(shape, monkeypatch, in_place=True), data)
    assert said[-1] == 'ok' and np.array_equal(y, want)


@pytest.mark.parametrize('edit,why', [
    (('writer', 'cb_push_back(tt::CBIndex::c_2, b * W);', 'cb_push_back(tt::CBIndex::c_2, b * w);'), None),
    (('compute', 'cb_pop_front(sum, rest);', ''), 'deadlock'),
    (('compute', 'gt, x, at * b, x_at + n, 0, 0, 1, b, 1);\n        tile_regs_commit', 'gt, x, 0, x_at + n, 0, 0, 1, b, 1);\n        tile_regs_commit'), None),
    (('compute', 'add_step(k, x_at + k * W, w)', 'add_step(k, x_at + k * w, w)'), None),
    (('compute', 'pack_tile<true>(m, sum, n * b + m)', 'pack_tile<true>(m, sum, m * W + n)'), None),
    (('compute', 'cb_pop_front(x, b * W);', ''), 'deadlock'),
    (('compute', 'give_back ? 0 : k0 * W', 'k0 * W'), None),
    (('writer', 'block + (k - k0) * W * bytes', 'block + (k - k0) * w * bytes'), None),
    (('writer', '((b - 1) * W + w) * bytes', 'b * w * bytes'), None),
    (('reader', 'noc_async_read_barrier();', ''), 'before the read barrier'),
    (('writer', 'noc_async_write_barrier();\n            cb_pop_front', 'cb_pop_front'), None),
    (('writer', ': get_noc_multicast_addr(x1, y1, x0, y0, addr)', ': get_noc_multicast_addr(x0, y0, x1, y1, addr)'), 'wrong order'),
    (('reader', 'noc_semaphore_wait(ready, others);', ''), None),
    (('compute', 'k0 == 0 ? 0 : 1', '1'), None),
    (('compute', 'k0 == 0 ? 0 : 1', '0'), None),
    (('compute', 'pack_reconfig_l1_acc(1);', ''), None),
])
def test_planted_faults_are_seen(edit, why, model, monkeypatch):
    data, want = numbers(WIDE)
    said, y = model(build(WIDE, monkeypatch), data, 0, edit)
    assert y is None or not np.array_equal(y, want)
    assert why is None or why in said[-1], said
