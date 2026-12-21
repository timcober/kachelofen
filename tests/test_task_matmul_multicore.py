"""Host tests of the matmul-multicore fix task (no device, no simulator).

(a) The recording ttnn mock of test_task_programs runs candidate and fixed
    `run()`: tile coverage of the writer and the reader, runtime-arg layout
    against each kernel's get_arg_val order, compile-time args, CBs and the
    compute config.
(b) A data-flow model of each kernel (its own work split, a Dst protocol
    model of its compute kernel, the fixed emulation's lane arithmetic per
    K tile) against the float64 reference and the frozen gate, at the
    judged shape and at the small shape of task.md.
(c) The candidate differs from the fixed program by exactly the two planted
    faults, each hidden at the small shape, and the fixed tests catch each
    fault on its own.
"""
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'tasks' / 'matmul-multicore'
TJ = json.loads((TASK / 'task.json').read_text())
GATE = TJ['gate']
SENTINEL = TJ['sentinel']
JUDGED = (320, 256, 384)    # M, K, N: 10 x 12 = 120 output tiles, Kt = 8
SMALL = (256, 32, 256)      # task.md: K = 32, 64 output tiles


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TP = load(Path(__file__).with_name('test_task_programs.py'), 'mm_task_programs_mock')
GRID = TP.GRID
REF = load(TASK / 'reference.py', 'mm_reference')
FIX_EMU = load(TASK / 'fixed' / 'emulate.py', 'mm_fixed_emulate')
CAND_EMU = load(TASK / 'candidate' / 'emulate.py', 'mm_candidate_emulate')
COMPARE = load(ROOT / 'skill' / 'tt-kernel-builder' / 'scripts' / 'compare.py', 'mm_compare')


def kernel_mod(sub, monkeypatch):
    monkeypatch.setitem(sys.modules, 'ttnn', TP.mock_ttnn())
    return load(TASK / sub / 'kernel.py', f'mm_kernel_{sub}')


def build(sub, shape, monkeypatch):
    m, k, n = shape
    t = TP.mock_ttnn()
    monkeypatch.setitem(sys.modules, 'ttnn', t)
    km = load(TASK / sub / 'kernel.py', f'mm_kernel_{sub}')
    ins = {'a': TP.tensor('a', 'bfloat16', (m, k), 1000),
           'b': TP.tensor('b', 'bfloat16', (k, n), 2000)}
    out = TP.tensor('y', 'float32', (m, n), 99000)
    km.run(TP.device(), ins, {'y': out})
    assert len(t.calls) == 1
    return km, t.calls[0], ins, out


def arg_names(src):
    """get_arg_val names in index order; indices must be 0..n-1."""
    found = re.findall(r'const uint32_t (\w+) = get_arg_val<uint32_t>\((\d+)\);', src)
    idx = sorted((int(i), name) for name, i in found)
    assert [i for i, _ in idx] == list(range(len(idx))), found
    return [name for _, name in idx]


def per_core(rt):
    return {(cx, cy): args for cx, row in rt.items() for cy, args in row.items()}


# ------------------------------------------------------------- (a) program

@pytest.mark.parametrize('sub', ['candidate', 'fixed'])
@pytest.mark.parametrize('shape', [JUDGED, SMALL, (64, 96, 32), (32 * 11, 64, 32 * 21)])
def test_runtime_args_follow_the_kernels_get_arg_val_order(sub, shape, monkeypatch):
    km, (io, prog), ins, out = build(sub, shape, monkeypatch)
    m, k, n = shape
    assert io == [ins['a'], ins['b'], out]
    reader, writer, compute = prog.kernels
    assert (reader.config.kind, writer.config.kind, compute.config.kind) == \
        ('reader', 'writer', 'compute')
    assert arg_names(km.READER) == ['a_addr', 'b_addr', 'start', 'num_tiles', 'kt_dim', 'nt_dim']
    assert arg_names(km.WRITER) == ['dst_addr', 'num_tiles', 'start']
    assert arg_names(km.COMPUTE) == ['num_tiles', 'kt_dim']
    rr, wr, cr = per_core(reader.runtime_args), per_core(writer.runtime_args), \
        per_core(compute.runtime_args)
    assert set(rr) == set(wr) == set(cr)
    for core in rr:
        r = dict(zip(arg_names(km.READER), rr[core]))
        w = dict(zip(arg_names(km.WRITER), wr[core]))
        c = dict(zip(arg_names(km.COMPUTE), cr[core]))
        assert len(rr[core]) == 6 and len(wr[core]) == 3 and len(cr[core]) == 2
        assert (r['a_addr'], r['b_addr'], w['dst_addr']) == (1000, 2000, 99000)
        assert r['kt_dim'] == c['kt_dim'] == k // 32 and r['nt_dim'] == n // 32
        assert r['start'] == w['start'] and r['num_tiles'] == w['num_tiles'] == c['num_tiles'] >= 1
    cores = {c for c, _ in reader.core_ranges}
    assert cores == set(rr) and len(cores) <= GRID[0] * GRID[1]
    for kd in (reader, writer, compute):
        assert {c for c, _ in kd.core_ranges} == cores
    for cbd in prog.cbs:
        assert {c for c, _ in cbd.core_ranges} == cores


def page_exprs(reader):
    """The page index expressions of the reader's two reads (a, then b)."""
    a = re.findall(r'noc_async_read_page\(([^,]+), a,', reader)
    b = re.findall(r'noc_async_read_page\(([^,]+), b,', reader)
    assert len(a) == len(b) == 1, (a, b)
    return a[0].strip(), b[0].strip()


def tiles_by_core(prog, km):
    reader, writer, _ = prog.kernels
    names = arg_names(km.WRITER)
    return {core: (dict(zip(names, args))['start'], dict(zip(names, args))['num_tiles'])
            for core, args in per_core(writer.runtime_args).items()}


def reader_pairs(km, start, count, kt, nt):
    """(output tile, a page, b page) in the reader's order, by its own page
    expressions."""
    ea, eb = page_exprs(km.READER)
    out = []
    for t in range(count):
        tid = start + t
        env = {'row': tid // nt, 'col': tid % nt, 'kt_dim': kt, 'nt_dim': nt}
        for k in range(kt):
            env['k'] = k
            out.append((tid, eval(ea, {}, env), eval(eb, {}, env)))
    return out


@pytest.mark.parametrize('shape', [JUDGED, SMALL, (64, 96, 32), (32 * 11, 64, 32 * 21)])
def test_fixed_reads_and_writes_every_output_tile_once(shape, monkeypatch):
    km, (_, prog), _, _ = build('fixed', shape, monkeypatch)
    m, k, n = shape
    mt, kt, nt = m // 32, k // 32, n // 32
    runs = tiles_by_core(prog, km)
    written = sorted(t for s, c in runs.values() for t in range(s, s + c))
    assert written == list(range(mt * nt))
    pairs = sorted(p for s, c in runs.values() for p in reader_pairs(km, s, c, kt, nt))
    want = sorted((r * nt + c, r * kt + kk, kk * nt + c)
                  for r in range(mt) for c in range(nt) for kk in range(kt))
    assert pairs == want


def test_fixed_judged_split_gives_ten_cores_two_tiles(monkeypatch):
    km, (_, prog), _, _ = build('fixed', JUDGED, monkeypatch)
    counts = sorted(c for _, c in tiles_by_core(prog, km).values())
    assert counts == [1] * 100 + [2] * 10


def test_candidate_drops_the_remainder_only_at_the_judged_shape(monkeypatch):
    km, (_, prog), _, _ = build('candidate', JUDGED, monkeypatch)
    written = sorted(t for s, c in tiles_by_core(prog, km).values() for t in range(s, s + c))
    assert written == list(range(110))            # tiles 110..119 keep the sentinel
    km, (_, prog), _, _ = build('candidate', SMALL, monkeypatch)
    written = sorted(t for s, c in tiles_by_core(prog, km).values() for t in range(s, s + c))
    assert written == list(range(64))


@pytest.mark.parametrize('sub', ['candidate', 'fixed'])
def test_compile_args_cbs_and_compute_config(sub, monkeypatch):
    km, (_, prog), _, _ = build(sub, JUDGED, monkeypatch)
    reader, writer, compute = prog.kernels
    assert reader.compile_time_args == ['acc:a:0', 'acc:a:1', 'acc:b:0', 'acc:b:1']
    assert writer.compile_time_args == ['acc:y:0', 'acc:y:1']
    assert compute.compile_time_args == []
    assert 'TensorAccessorArgs<0U>()' in km.READER
    assert 'TensorAccessorArgs<a_args.next_compile_time_args_offset()>()' in km.READER
    assert 'TensorAccessorArgs<0U>()' in km.WRITER
    assert 'get_compile_time_arg_val' not in km.READER + km.WRITER + km.COMPUTE
    cbs = {c.format_descriptors[0].buffer_index: c for c in prog.cbs}
    assert set(cbs) == {0, 1, 16}
    for i in (0, 1):
        f = cbs[i].format_descriptors[0]
        assert f.data_format == 'bfloat16' and f.page_size == 2048
        assert cbs[i].total_size == 2048 * km.IN_PAGES and km.IN_PAGES >= 2
    o = cbs[16].format_descriptors[0]
    assert o.data_format == 'float32' and o.page_size == 4096
    assert cbs[16].total_size == 4096 * km.OUT_PAGES and km.OUT_PAGES >= 1
    cfg = compute.config
    assert cfg.fp32_dest_acc_en is True and cfg.math_fidelity == 'HiFi4'
    assert cfg.math_approx_mode is False
    assert cfg.unpack_to_dest_mode == ['Default'] * 64   # matmul reads SrcA/SrcB
    assert 'compute_kernel_hw_startup<SrcOrder::Reverse>(' in km.COMPUTE
    assert km.COMPUTE.index('matmul_init(') < km.COMPUTE.index('for (')
    assert sum(c.total_size for c in prog.cbs) < 1427 * 1024


# ------------------------------------------------------------- (b) data flow

CALL = re.compile(r'^(tile_regs_acquire|tile_regs_commit|tile_regs_wait|tile_regs_release|'
                  r'matmul_tiles|pack_tile)\((.*)\);$')
FOR = re.compile(r'^for \(uint32_t (\w+) = 0; \1 < (\w+); \+\+\1\) \{$')
IF = re.compile(r'^if \((.+)\) \{$')


def dst_trace(src, num_tiles, kt_dim):
    """K tiles held in Dst at each pack_tile of the compute kernel's control
    flow; tile_regs_release clears the Dst section."""
    body = src[src.index('void kernel_main() {'):].splitlines()[1:]
    lines = [x for x in (ln.split('//')[0].strip() for ln in body) if x]

    def block(i):
        nodes = []
        while i < len(lines):
            ln = lines[i]
            if ln == '}':
                return nodes, i + 1
            m = FOR.match(ln) or IF.match(ln)
            if m:
                sub, i = block(i + 1)
                nodes.append(('for', m[1], m[2], sub) if m.re is FOR else ('if', m[1], sub))
                continue
            m = CALL.match(ln)
            if m:
                nodes.append(('call', m[1]))
            i += 1
        return nodes, i

    st = {'state': 'free', 'dst': [], 'packed': []}
    step = {'tile_regs_acquire': ('free', 'math'), 'tile_regs_commit': ('math', 'committed'),
            'tile_regs_wait': ('committed', 'pack'), 'tile_regs_release': ('pack', 'free')}

    def run(nodes, env):
        for n in nodes:
            if n[0] == 'for':
                for v in range(env[n[2]]):
                    run(n[3], {**env, n[1]: v})
            elif n[0] == 'if':
                if eval(n[1], {}, dict(env)):
                    run(n[2], env)
            elif n[1] in step:
                assert st['state'] == step[n[1]][0], (n[1], st['state'])
                st['state'] = step[n[1]][1]
                if n[1] == 'tile_regs_release':
                    st['dst'] = []
            elif n[1] == 'matmul_tiles':
                assert st['state'] == 'math'
                st['dst'].append(env['k'])
            else:
                assert st['state'] == 'pack'
                st['packed'].append(tuple(st['dst']))
    run(block(0)[0], {'num_tiles': num_tiles, 'kt_dim': kt_dim})
    assert st['state'] == 'free'
    return st['packed']


def device_model(km, a, b):
    """What the program writes: the sentinel-filled output, each core's run
    of tiles from its split, each tile the lane-arithmetic sum over the K
    tiles its compute kernel leaves in Dst at the pack."""
    m, k = a.shape
    n = b.shape[1]
    mt, kt, nt = m // 32, k // 32, n // 32
    y = np.full((m, n), SENTINEL, np.float32)
    full = {}
    for _, start, count in km.split_runs(GRID[0], GRID[1], mt * nt):
        packed = dst_trace(km.COMPUTE, count, kt)
        assert len(packed) == count
        for t, ks in zip(range(start, start + count), packed):
            if ks not in full:
                acc = np.zeros((m, n), np.float32)
                for kk in ks:
                    acc = FIX_EMU.matmul_tile_k(acc, a[:, 32 * kk:32 * kk + 32],
                                                b[32 * kk:32 * kk + 32])
                full[ks] = acc
            r, c = divmod(t, nt)
            y[32 * r:32 * r + 32, 32 * c:32 * c + 32] = full[ks][32 * r:32 * r + 32,
                                                                 32 * c:32 * c + 32]
    return y


def inputs(shape, seed=0):
    if shape == JUDGED:
        x = REF.make_inputs(seed)
        assert x['a'].shape == JUDGED[:2] and x['b'].shape == JUDGED[1:]
        return x['a'], x['b']
    m, k, n = shape
    r = np.random.default_rng(seed)
    return (REF.bf16_rne(r.standard_normal((m, k), dtype=np.float32)),
            REF.bf16_rne(r.standard_normal((k, n), dtype=np.float32)))


def gate_failures(y, a, b):
    ref = REF.reference(a, b)['y']
    rep = COMPARE.report(y, ref, sentinel=np.float64(np.float32(SENTINEL)))
    return rep, COMPARE.check(rep, max_rel_l2=GATE['max_rel_l2'],
                              max_scale_bias=GATE['max_scale_bias'])


@pytest.fixture(scope='module')
def judged_fixed_emulation():
    a, b = inputs(JUDGED)
    return a, b, FIX_EMU.emulate(a, b)['y']


def test_fixed_emulation_passes_the_gate_with_margin(judged_fixed_emulation):
    a, b, y = judged_fixed_emulation
    rep, fails = gate_failures(y, a, b)
    assert fails == []
    # FPU lane alignment: about 3.1e-4 and +4.4e-5; the gate allows 10x
    assert 1e-4 < rep['rel_l2'] < GATE['max_rel_l2'] / 5
    assert abs(rep['scale_bias']) < GATE['max_scale_bias'] / 5


@pytest.mark.parametrize('shape', [JUDGED, SMALL])
def test_candidate_emulation_passes_the_gate_as_the_team_believed(shape):
    a, b = inputs(shape)
    y = CAND_EMU.emulate(a, b)['y']
    rep, fails = gate_failures(y, a, b)
    assert fails == [] and rep['rel_l2'] < 1e-6       # an FP32 sum, not the FPU


def test_fixed_program_model_is_the_emulation_bit_for_bit(judged_fixed_emulation, monkeypatch):
    a, b, y = judged_fixed_emulation
    km = kernel_mod('fixed', monkeypatch)
    assert np.array_equal(device_model(km, a, b).view(np.uint32), y.view(np.uint32))
    a, b = inputs(SMALL)
    assert np.array_equal(device_model(km, a, b).view(np.uint32),
                          FIX_EMU.emulate(a, b)['y'].view(np.uint32))


def test_candidate_program_model_fails_only_at_the_judged_shape(monkeypatch):
    km = kernel_mod('candidate', monkeypatch)
    a, b = inputs(SMALL)
    y = device_model(km, a, b)
    assert np.array_equal(y.view(np.uint32), FIX_EMU.emulate(a, b)['y'].view(np.uint32))
    assert gate_failures(y, a, b)[1] == []
    a, b = inputs(JUDGED)
    y = device_model(km, a, b)
    rep, fails = gate_failures(y, a, b)
    assert rep['sentinel_left'] == 10 * 32 * 32
    assert any('sentinel' in f for f in fails) and rep['rel_l2'] > 100 * GATE['max_rel_l2']


def test_each_candidate_fault_alone_fails_the_gate(judged_fixed_emulation, monkeypatch):
    a, b, _ = judged_fixed_emulation
    km = kernel_mod('candidate', monkeypatch)
    # accumulation alone: only the last K tile, every tile written
    km.split_runs = kernel_mod('fixed', monkeypatch).split_runs
    rep, fails = gate_failures(device_model(km, a, b), a, b)
    assert rep['sentinel_left'] == 0 and rep['rel_l2'] > 0.5 and fails
    # split alone: full K sums, 10 tiles never written
    km = kernel_mod('candidate', monkeypatch)
    km.COMPUTE = kernel_mod('fixed', monkeypatch).COMPUTE
    rep, fails = gate_failures(device_model(km, a, b), a, b)
    assert rep['sentinel_left'] == 10 * 32 * 32 and fails


# ------------------------------------------------------------- (c) the faults

FIX_LOOP = '''        tile_regs_acquire();
        for (uint32_t k = 0; k < kt_dim; ++k) {
            cb_wait_front(tt::CBIndex::c_0, 1);
            cb_wait_front(tt::CBIndex::c_1, 1);
            matmul_tiles(tt::CBIndex::c_0, tt::CBIndex::c_1, 0, 0, 0);   // Dst[0] += a_k @ b_k
            cb_pop_front(tt::CBIndex::c_0, 1);
            cb_pop_front(tt::CBIndex::c_1, 1);
        }
        tile_regs_commit();
        cb_reserve_back(tt::CBIndex::c_16, 1);
        tile_regs_wait();
        pack_tile(0, tt::CBIndex::c_16);
        tile_regs_release();
        cb_push_back(tt::CBIndex::c_16, 1);
'''
BUG_LOOP = '''        for (uint32_t k = 0; k < kt_dim; ++k) {
            tile_regs_acquire();
            cb_wait_front(tt::CBIndex::c_0, 1);
            cb_wait_front(tt::CBIndex::c_1, 1);
            matmul_tiles(tt::CBIndex::c_0, tt::CBIndex::c_1, 0, 0, 0);   // Dst[0] += a_k @ b_k
            cb_pop_front(tt::CBIndex::c_0, 1);
            cb_pop_front(tt::CBIndex::c_1, 1);
            tile_regs_commit();
            // hand Dst to the packer after every K step; pack the sum once
            tile_regs_wait();
            if (k + 1 == kt_dim) {
                cb_reserve_back(tt::CBIndex::c_16, 1);
                pack_tile(0, tt::CBIndex::c_16);
                cb_push_back(tt::CBIndex::c_16, 1);
            }
            tile_regs_release();
        }
'''
FIX_SPLIT = '''    order; counts differ by at most 1, the larger counts first."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    used = min(len(cores), tiles)
    base, extra = divmod(tiles, used)
    runs, start = [], 0
    for i in range(used):
        count = base + (1 if i < extra else 0)
        runs.append((cores[i], start, count))
        start += count
    return runs
'''
BUG_SPLIT = '''    order; every core gets the same number of tiles."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    used = min(len(cores), tiles)
    per = tiles // used
    return [(cores[i], i * per, per) for i in range(used)]
'''


def without_docstring(src):
    return src[src.index('"""', 3) + 3:]


def test_candidate_faults_are_exactly_the_two_planted_ones():
    cand = (TASK / 'candidate' / 'kernel.py').read_text()
    fix = (TASK / 'fixed' / 'kernel.py').read_text()
    assert cand.count(BUG_LOOP) == 1 and cand.count(BUG_SPLIT) == 1
    assert fix.count(FIX_LOOP) == 1 and fix.count(FIX_SPLIT) == 1
    repaired = without_docstring(cand).replace(BUG_LOOP, FIX_LOOP).replace(BUG_SPLIT, FIX_SPLIT)
    assert repaired == without_docstring(fix)
    # the two faults sit in COMPUTE and split_runs, nowhere else
    c, f = ast.parse(cand), ast.parse(fix)
    names = lambda t: [getattr(n, 'name', None) or ast.unparse(n.targets[0])  # noqa: E731
                       for n in t.body[1:]]
    assert names(c) == names(f)
    differ = [x for x, y, nm in zip(c.body[1:], f.body[1:], names(c))
              if ast.dump(x) != ast.dump(y)]
    assert sorted(getattr(n, 'name', None) or ast.unparse(n.targets[0]) for n in differ) == \
        ['COMPUTE', 'split_runs']


def test_planted_faults_are_hidden_at_the_small_shape():
    assert dst_trace(BUG_LOOP.join(['void kernel_main() {\n    for (uint32_t t = 0; '
                                    't < num_tiles; ++t) {\n', '    }\n}\n']), 3, 1) == [(0,)] * 3
    assert dst_trace(BUG_LOOP.join(['void kernel_main() {\n    for (uint32_t t = 0; '
                                    't < num_tiles; ++t) {\n', '    }\n}\n']), 2, 8) == [(7,)] * 2


def pytest_in(folder, *extra):
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    p = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-rf', '-p', 'no:cacheprovider',
                        *extra, str(folder / 'tests')],
                       cwd=folder, capture_output=True, text=True, env=env, timeout=300)
    failed = set(re.findall(r'^FAILED \S+::(\w+)', p.stdout, re.M))
    return p.returncode, failed, p.stdout


def variant(tmp_path, name, src):
    d = tmp_path / name
    shutil.copytree(TASK / 'fixed', d, ignore=shutil.ignore_patterns('__pycache__'))
    (d / 'kernel.py').write_text(src)
    return d


def test_own_tests_pass_on_their_programs():
    rc, failed, out = pytest_in(TASK / 'candidate')
    assert rc == 0 and not failed, out[-2000:]
    rc, failed, out = pytest_in(TASK / 'fixed')
    assert rc == 0 and not failed, out[-2000:]


def test_fixed_tests_catch_each_fault_on_its_own(tmp_path):
    cand = (TASK / 'candidate' / 'kernel.py').read_text()
    split_cause = {'test_split_writes_every_output_tile_once', 'test_judged_split_has_two_tile_cores'}
    dst_cause = {'test_every_k_tile_reaches_every_output_tile'}
    cases = {'both': (cand, split_cause | dst_cause),
             'dst-only': (cand.replace(BUG_SPLIT, FIX_SPLIT), dst_cause),
             'split-only': (cand.replace(BUG_LOOP, FIX_LOOP), split_cause)}
    for name, (src, want) in cases.items():
        rc, failed, out = pytest_in(variant(tmp_path, name, src), '-k', 'not emulation')
        assert rc != 0 and failed == want, (name, out[-2000:])
