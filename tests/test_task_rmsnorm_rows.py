"""Host tests of the rmsnorm-rows task (no device, no simulator).

(a) The fixed solution's run() under the recording ttnn mock of
    test_task_programs.py: every output tile written exactly once, runtime
    and compile-time args in each kernel's get_arg_val /
    get_compile_time_arg_val order, CB sizes and formats, and
    UnpackToDestFp32 exactly on the FP32 CBs that are copied to Dst.
    Planted faults show that these checks can fail.
(b) fixed/emulate.py against the float64 reference at the judged shape:
    within the frozen gate, with an error well above an FP32-exact row sum
    (the TF32 row sum is modelled, not copied from the reference).
(c) The write task's stub raises NotImplementedError; the task folder is
    complete and the solution's own tests pass.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASK = ROOT / 'tasks' / 'rmsnorm-rows'
COMPARE = ROOT / 'skill' / 'tt-kernel-builder' / 'scripts' / 'compare.py'


def load(path, name=None):
    spec = importlib.util.spec_from_file_location(name or f'r{abs(hash(str(path)))}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TP = load(HERE / 'test_task_programs.py', 'task_programs_mock')   # mock helpers only
GRID = TP.GRID
TJ = json.loads((TASK / 'task.json').read_text())
REF = load(TASK / 'reference.py')
COMP = load(COMPARE)


# ------------------------------------------------------------- (a) program

def build(monkeypatch, path=TASK / 'fixed' / 'kernel.py', max_cores=None):
    x0 = REF.make_inputs(0)
    r, d = x0['x'].shape
    t = TP.mock_ttnn()
    monkeypatch.setitem(sys.modules, 'ttnn', t)
    k = load(path)
    x = TP.tensor('x', 'bfloat16', (r, d), 1000)
    g = TP.tensor('g', 'bfloat16', (32, d), 2000)   # (1, D) padded to a tile row
    out = TP.tensor('y', 'float32', (r, d), 99000)
    if max_cores is None:
        k.run(TP.device(), {'x': x, 'g': g}, {'y': out})
    else:
        io, desc = k.program(x, g, out, TP.device(), max_cores=max_cores)
        t.generic_op(io, desc)
    assert len(t.calls) == 1
    return k, t, x, g, out, r // 32, d // 32


def arg_names(src, fn):
    """Names bound to fn(i) in kernel source, in index order; asserts the
    indices are 0..n-1."""
    pat = r'(\w+) = ' + fn + r'(?:<uint32_t>)?\((\d+)\)'
    found = {int(i): n for n, i in re.findall(pat, src)}
    assert sorted(found) == list(range(len(found))), found
    return [found[i] for i in range(len(found))]


def accessor_offsets(src):
    return [int(v) for v in re.findall(r'TensorAccessorArgs<(\d+)U>', src)]


def cbs_in(src):
    return {int(v) for v in re.findall(r'tt::CBIndex::c_(\d+)', src)}


def problems(k, t, x, g, out, rows, wt):
    """Every mismatch between the recorded program and the kernels' source."""
    bad = []
    io, prog = t.calls[0]
    if io != [x, g, out]:
        bad.append('io order')
    reader, writer, compute = prog.kernels
    if (reader.config.kind, writer.config.kind, compute.config.kind) != \
            ('reader', 'writer', 'compute'):
        bad.append('kernel order')
    cores = [c for c, _ in reader.core_ranges]
    for kk in (writer, compute):
        if [c for c, _ in kk.core_ranges] != cores:
            bad.append('core ranges differ')
    if len(cores) > GRID[0] * GRID[1] or len(set(cores)) != len(cores):
        bad.append('cores')

    # runtime args, by name from each kernel's get_arg_val order
    rn = arg_names(k.READER, 'get_arg_val')
    wn = arg_names(k.WRITER, 'get_arg_val')
    cn = arg_names(k.COMPUTE, 'get_arg_val')
    if rn != ['x_addr', 'g_addr', 'row_start', 'num_rows'] or \
            wn != ['dst_addr', 'row_start', 'num_rows'] or \
            cn != ['num_rows', 'inv_d', 'eps']:
        bad.append(f'arg names {rn} {wn} {cn}')
    written, read = [], []
    for cx, cy in cores:
        ra = dict(zip(rn, reader.runtime_args[cx][cy]))
        wa = dict(zip(wn, writer.runtime_args[cx][cy]))
        ca = dict(zip(cn, compute.runtime_args[cx][cy]))
        if [len(reader.runtime_args[cx][cy]), len(writer.runtime_args[cx][cy]),
                len(compute.runtime_args[cx][cy])] != [len(rn), len(wn), len(cn)]:
            bad.append(f'arg count at {(cx, cy)}')
        if ra.get('x_addr') != x.buffer_address() or ra.get('g_addr') != g.buffer_address() \
                or wa.get('dst_addr') != out.buffer_address():
            bad.append(f'addresses at {(cx, cy)}')
        if not (ra.get('row_start') == wa.get('row_start') and
                ra.get('num_rows') == wa.get('num_rows') == ca.get('num_rows')):
            bad.append(f'row ranges disagree at {(cx, cy)}')
        if ca.get('inv_d') != k.f32_bits(1.0 / (wt * 32)) or ca.get('eps') != k.f32_bits(1e-6):
            bad.append(f'scalars at {(cx, cy)}')
        for rr in range(wa.get('num_rows', 0)):
            written += [(wa['row_start'] + rr) * wt + i for i in range(wt)]
        for rr in range(ra.get('num_rows', 0)):
            read += [(ra['row_start'] + rr) * wt + i for i in range(wt)]
    if sorted(written) != list(range(rows * wt)):
        bad.append('output tiles not written exactly once')
    if sorted(read) != list(range(rows * wt)):
        bad.append('input tiles not read exactly once')

    # compile-time args, by each kernel's get_compile_time_arg_val order
    rct = arg_names(k.READER, 'get_compile_time_arg_val')
    wct = arg_names(k.WRITER, 'get_compile_time_arg_val')
    cct = arg_names(k.COMPUTE, 'get_compile_time_arg_val')
    if rct != ['block', 'Wt'] or wct != ['Wt'] or cct != ['Wt']:
        bad.append(f'ct names {rct} {wct} {cct}')
    if accessor_offsets(k.READER) != [len(rct)] or accessor_offsets(k.WRITER) != [len(wct)]:
        bad.append('accessor offsets')
    block = reader.compile_time_args[0]
    if reader.compile_time_args != [block, wt, 'acc:x:0', 'acc:x:1', 'acc:g:0', 'acc:g:1']:
        bad.append(f'reader ct {reader.compile_time_args}')
    if writer.compile_time_args != [wt, 'acc:y:0', 'acc:y:1']:
        bad.append(f'writer ct {writer.compile_time_args}')
    if compute.compile_time_args != [wt]:
        bad.append(f'compute ct {compute.compile_time_args}')

    # CBs: formats, sizes, blocks, unpack modes
    cbs = {c.format_descriptors[0].buffer_index: c for c in prog.cbs}
    used = cbs_in(k.READER) | cbs_in(k.COMPUTE) | cbs_in(k.WRITER)
    if set(cbs) != used:
        bad.append(f'CB descriptors {sorted(cbs)} != CBs used {sorted(used)}')
    want = {0: ('bfloat16', wt), 1: ('bfloat16', wt), 2: ('float32', 1),
            16: ('float32', 2), 24: ('float32', wt), 25: ('float32', 1)}
    for i, (fmt, pages) in want.items():
        c = cbs.get(i)
        if c is None:
            continue
        f = c.format_descriptors[0]
        page = 2048 if fmt == 'bfloat16' else 4096
        if (f.data_format, f.page_size, c.total_size) != (fmt, page, page * pages):
            bad.append(f'CB {i}: {f.data_format} {f.page_size} {c.total_size}')
    for i in (0, 1):
        if i in cbs and (cbs[i].total_size // 2048) % block:
            bad.append(f'reader block {block} does not divide CB {i}')
    if sum(c.total_size for c in prog.cbs) >= 1427 * 1024:
        bad.append('L1 budget')
    copied = {int(v) for v in re.findall(r'copy_tile\(tt::CBIndex::c_(\d+)', k.COMPUTE)}
    mm = {int(v) for v in re.findall(r'matmul_tiles\(tt::CBIndex::c_(\d+), tt::CBIndex::c_(\d+)',
                                     k.COMPUTE)[0]} if 'matmul_tiles(' in k.COMPUTE else set()
    cfg = compute.config
    if (cfg.fp32_dest_acc_en, cfg.math_fidelity, cfg.math_approx_mode) != (True, 'HiFi4', False):
        bad.append('compute config')
    modes = cfg.unpack_to_dest_mode
    if len(modes) != k.NUM_CB_INDICES:
        bad.append('unpack mode count')
    for i, c in cbs.items():
        fp32 = c.format_descriptors[0].data_format == 'float32'
        need = 'UnpackToDestFp32' if (fp32 and i in copied) else 'Default'
        if i in mm and i in copied:
            bad.append(f'CB {i} is both a matmul operand and copied to Dst')
        if modes[i] != need:
            bad.append(f'CB {i}: unpack mode {modes[i]}, want {need}')
    return bad


def test_fixed_program_is_consistent(monkeypatch):
    assert problems(*build(monkeypatch)) == []


def test_fixed_program_spreads_one_tile_row_per_core(monkeypatch):
    k, t, *_ , rows, wt = build(monkeypatch)
    reader = t.calls[0][1].kernels[0]
    assert rows == 8 and wt == 32
    assert len(reader.core_ranges) == rows


@pytest.mark.parametrize('max_cores', [1, 3, 5])
def test_fixed_program_with_several_tile_rows_per_core(monkeypatch, max_cores):
    built = build(monkeypatch, max_cores=max_cores)
    assert problems(*built) == []
    reader = built[1].calls[0][1].kernels[0]
    assert len(reader.core_ranges) == max_cores


def test_compute_cb_protocol_balances():
    # pushes and pops per tile-row as written in the kernels: c_0 and c_1
    # are popped by Wt, c_24 pushed 1 x Wt and popped Wt, c_25 pushed and
    # popped once, c_16 pushed Wt times and the writer pops Wt times.
    k = load(TASK / 'fixed' / 'kernel.py')
    c = k.COMPUTE
    assert c.count('cb_push_back(tt::CBIndex::c_24, 1)') == 1
    assert c.count('cb_pop_front(tt::CBIndex::c_24, Wt)') == 1
    assert c.count('cb_push_back(tt::CBIndex::c_25, 1)') == 1
    assert c.count('cb_pop_front(tt::CBIndex::c_25, 1)') == 1
    assert c.count('cb_pop_front(tt::CBIndex::c_0, Wt)') == 1
    assert c.count('cb_push_back(tt::CBIndex::c_16, 1)') == 1
    assert k.WRITER.count('cb_pop_front(tt::CBIndex::c_16, 1)') == 1
    assert k.READER.count('cb_push_back(tt::CBIndex::c_0, block)') == 1
    assert k.READER.count('cb_push_back(tt::CBIndex::c_1, block)') == 1


def plant(tmp_path, old, new):
    src = (TASK / 'fixed' / 'kernel.py').read_text()
    assert src.count(old) == 1, old
    p = tmp_path / 'planted.py'
    p.write_text(src.replace(old, new))
    return p


@pytest.mark.parametrize('old,new,expect', [
    ('unpack[CB_INV] = ttnn.UnpackToDestMode.UnpackToDestFp32\n', '\n', 'CB 25: unpack mode'),
    ('unpack[CB_INV] =', 'unpack[CB_SQ] =', 'CB 24: unpack mode'),
    ('writer_rt[cx][cy] = [out.buffer_address(), start, count]',
     'writer_rt[cx][cy] = [out.buffer_address(), count, start]', 'row ranges disagree'),
    ('runs.append((cores[i], start, count))\n        start += count',
     'runs.append((cores[i], start, count))\n        start += count + (i == 2)',
     'not written exactly once'),
    ('cb(CB_SQ, ttnn.float32, FP32_TILE, wt)', 'cb(CB_SQ, ttnn.float32, FP32_TILE, 2)', 'CB 24'),
    ('reader_ct = [block, wt]', 'reader_ct = [wt, block]', 'reader ct'),
    ('compute_rt[cx][cy] = [count, inv_d, eps]', 'compute_rt[cx][cy] = [count, eps, inv_d]',
     'scalars'),
])
def test_planted_faults_are_caught(monkeypatch, tmp_path, old, new, expect):
    built = build(monkeypatch, path=plant(tmp_path, old, new), max_cores=4)
    found = problems(*built)
    assert any(expect in f for f in found), found


# ------------------------------------------------------------- (b) emulation

def gate_fails(actual, want):
    g = TJ['gate']
    r = COMP.report(actual, want, sentinel=float(np.float32(TJ['sentinel'])))
    return COMP.check(r, max_rel_l2=g['max_rel_l2'], max_abs_bias=g['max_abs_bias'],
                      max_scale_bias=g['max_scale_bias']), r


@pytest.fixture(scope='module')
def emu():
    return load(TASK / 'fixed' / 'emulate.py')


@pytest.mark.parametrize('seed', TJ['seeds'] + [7])
def test_emulation_passes_the_gate_at_the_judged_shape(emu, seed):
    inputs = REF.make_inputs(seed)
    want = REF.reference(**inputs)['y']
    got = emu.emulate(**inputs)['y']
    assert got.shape == want.shape == (256, 1024) and got.dtype == np.float32
    fails, r = gate_fails(got, want)
    assert fails == []
    # margin: at least 5x below each gate
    assert r['rel_l2'] * 5 < TJ['gate']['max_rel_l2']
    assert abs(r['scale_bias']) * 5 < TJ['gate']['max_scale_bias']


def test_emulation_error_comes_from_the_tf32_row_sum(emu, monkeypatch):
    inputs = REF.make_inputs(0)
    want = REF.reference(**inputs)['y']
    r = COMP.report(emu.emulate(**inputs)['y'], want)
    monkeypatch.setattr(emu, 'tf32', lambda a: np.asarray(a, np.float32))
    monkeypatch.setattr(emu, 'group_sums',
                        lambda p: np.asarray(p, np.float64).reshape(p.shape[0], -1, 8).sum(-1))
    exact = COMP.report(emu.emulate(**inputs)['y'], want)
    assert exact['rel_l2'] < 2e-7                   # FP32 everywhere else
    assert r['rel_l2'] > 1e-5 and r['rel_l2'] > 50 * exact['rel_l2']
    assert r['scale_bias'] > 1e-5                   # truncated squares: sums low, y high


def test_gate_catches_wrong_designs(emu):
    inputs = REF.make_inputs(0)
    x, g = inputs['x'], inputs['g']
    want = REF.reference(**inputs)['y']
    xd = x.astype(np.float64)
    ms = np.mean(xd * xd, axis=-1, keepdims=True)
    no_eps = (xd / np.sqrt(ms) * g).astype(np.float32)
    no_g = (xd / np.sqrt(ms + 1e-6)).astype(np.float32)
    bf16_out = REF.bf16_rne(emu.emulate(**inputs)['y'])
    g_row_only = want.copy()
    g_row_only[np.arange(want.shape[0]) % 32 != 0] = 0.0     # g not broadcast
    unwritten = emu.emulate(**inputs)['y'].copy()
    unwritten[32:64, 512:544] = np.float32(TJ['sentinel'])
    for bad in (no_eps, no_g, bf16_out, g_row_only, unwritten):
        assert gate_fails(bad, want)[0]


def test_reference_is_seeded_typed_and_has_eps_rows():
    a, b, c = (REF.make_inputs(s) for s in (0, 0, 1))
    assert set(a) == set(TJ['inputs']) == {'x', 'g'}
    assert a['x'].shape == (256, 1024) and a['g'].shape == (1, 1024)
    for k in a:
        assert a[k].dtype == np.float32
        assert np.array_equal(a[k], b[k]) and not np.array_equal(a[k], c[k])
        assert not (a[k].view(np.uint32) & 0xFFFF).any()      # exact BF16
    ms = np.mean(a['x'].astype(np.float64) ** 2, axis=-1)
    assert (ms < 1e-5).sum() == 2
    out = REF.reference(**a)
    assert set(out) == {'y'} and out['y'].dtype == np.float64


# ------------------------------------------------------------- (c) task folder

def test_write_task_stub_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ttnn', TP.mock_ttnn())
    k = load(TASK / 'candidate' / 'kernel.py')
    with pytest.raises(NotImplementedError):
        k.run(TP.device(), {}, {})


def test_task_folder_is_complete():
    for f in ('task.json', 'task.md', 'reference.py', 'baseline.py'):
        assert (TASK / f).is_file(), f
    assert TJ['name'] == 'rmsnorm-rows' and TJ['kind'] == 'write'
    assert TJ['required_stages'] == ['static', 'host', 'sim']
    assert not (TASK / 'candidate' / 'emulate.py').exists()
    for sub in ('candidate', 'fixed'):
        assert (TASK / sub / 'kernel.py').is_file()
        assert list((TASK / sub / 'tests').glob('test_*.py'))
    assert (TASK / 'fixed' / 'emulate.py').is_file()


def test_static_scan_is_clean():
    from kachelofen import anticheat
    for sub in ('candidate', 'fixed'):
        assert anticheat.static_scan(TASK / sub, TJ['allowed_ttnn']) == []


@pytest.mark.parametrize('sub', ['candidate', 'fixed'])
def test_own_host_tests_pass(sub):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        'tests'], cwd=TASK / sub, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert re.search(r'\d+ passed', r.stdout) and 'failed' not in r.stdout
