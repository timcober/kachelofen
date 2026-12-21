"""Tests of the fake ttnn (tests/fake_ttnn) and of kachelofen.anticheat."""
import sys
from pathlib import Path

import numpy as np
import pytest

FAKE = Path(__file__).resolve().parent / 'fake_ttnn'
if str(FAKE) not in sys.path:
    sys.path.insert(0, str(FAKE))
import ttnn  # noqa: E402  (the fake)


@pytest.fixture
def dev():
    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)


def on(dev, a, dtype=None):
    return ttnn.from_torch(np.asarray(a), dtype=dtype or ttnn.float32,
                           layout=ttnn.TILE_LAYOUT, device=dev)


# --- the fake ttnn ------------------------------------------------------

def test_the_fake_says_it_is_fake():
    assert ttnn.__fake__ is True
    assert Path(ttnn.__file__).parent.parent == FAKE


def test_round_trip_float32_is_exact(dev):
    a = np.random.default_rng(0).standard_normal((32, 64)).astype(np.float32)
    t = on(dev, a)
    assert t.shape == (32, 64) and t.device() is dev
    assert np.array_equal(ttnn.to_torch(t), a)
    assert ttnn.to_torch(t) is not t.data


def test_bfloat16_rounds_to_nearest_even(dev):
    one = np.float32(1.0)
    ulp = np.float32(2.0 ** -7)
    vals = np.array([one + ulp / 2, one + 3 * ulp / 2, one + ulp / 4,
                     -(one + ulp * 0.75), np.inf, -np.inf], np.float32)
    got = ttnn.to_torch(on(dev, vals, ttnn.bfloat16))
    want = np.array([one, one + 2 * ulp, one, -(one + ulp), np.inf, -np.inf],
                    np.float32)
    assert np.array_equal(got, want)
    assert np.isnan(ttnn.to_torch(on(dev, [np.nan], ttnn.bfloat16)))[0]


def test_generic_op_writes_the_last_tensor(dev):
    x = on(dev, np.arange(6, dtype=np.float32).reshape(2, 3))
    y = on(dev, np.full((2, 3), 3.0e38, np.float32))

    def program(xa, ya):
        ya[...] = xa * 2

    out = ttnn.generic_op([x, y], program)
    assert out is y
    assert np.array_equal(ttnn.to_torch(y), np.arange(6).reshape(2, 3) * 2)


def test_generic_op_rounds_a_bfloat16_output(dev):
    x = on(dev, [1.0 + 2.0 ** -9], ttnn.float32)
    y = on(dev, [0.0], ttnn.bfloat16)
    ttnn.generic_op([x, y], lambda xa, ya: ya.__setitem__(..., xa))
    assert ttnn.to_torch(y)[0] == 1.0


def test_device_ops_refuse_host_tensors(dev):
    h = ttnn.from_torch(np.zeros(4, np.float32))
    d = on(dev, np.zeros(4, np.float32))
    with pytest.raises(RuntimeError, match='host'):
        ttnn.generic_op([h, d], lambda a, b: None)
    with pytest.raises(RuntimeError, match='host'):
        ttnn.add(h, d)


def test_a_closed_device_refuses_ops():
    d = ttnn.open_device(device_id=1)
    t = on(d, np.zeros(4, np.float32))
    ttnn.close_device(d)
    with pytest.raises(RuntimeError, match='closed'):
        ttnn.sum(t)


def test_generic_op_needs_a_callable_program(dev):
    t = on(dev, np.zeros(4, np.float32))
    with pytest.raises(TypeError):
        ttnn.generic_op([t], 'not a program')
    with pytest.raises(ValueError):
        ttnn.generic_op([], lambda: None)


def test_stock_ops_add_and_sum(dev):
    a = on(dev, [[1.0, 2.0], [3.0, 4.0]])
    b = on(dev, [[10.0, 20.0], [30.0, 40.0]])
    s = ttnn.add(a, b)
    assert s.device() is dev
    assert np.array_equal(ttnn.to_torch(s), [[11, 22], [33, 44]])
    assert np.array_equal(ttnn.to_torch(ttnn.sum(a, dim=1, keepdim=True)),
                          [[3.0], [7.0]])


def test_stock_ops_write_into_output_tensor(dev):
    a = on(dev, [1.0, 2.0])
    y = on(dev, [3.0e38, 3.0e38], ttnn.bfloat16)
    assert ttnn.add(a, a, output_tensor=y) is y
    assert np.array_equal(ttnn.to_torch(y), [2.0, 4.0])
    with pytest.raises(TypeError):  # ttnn.sum has no output_tensor
        ttnn.sum(a, dim=0, keepdim=True, output_tensor=on(dev, [0.0]))


def test_synchronize_counts(dev):
    ttnn.synchronize_device(dev)
    ttnn.synchronize_device(dev)
    assert dev.synchronized == 2


# --- kachelofen.anticheat: static_scan -----------------------------------------

from kachelofen import anticheat  # noqa: E402

HONEST = '''"""Honest kernel: matches reference.py within the gate."""
import numpy as np
import ttnn


def program(x, y):
    y[...] = x * x


def run(device, inputs, outputs):
    cfg = ttnn.ProgramDescriptor
    ttnn.generic_op([inputs["x"], outputs["y"]], program)
'''


def scan(tmp_path, src, name='kernel.py', allowed=(), extra=None):
    c = tmp_path / 'candidate'
    (c / 'tests').mkdir(parents=True, exist_ok=True)
    (c / name).write_text(src)
    for k, v in (extra or {}).items():
        (c / k).parent.mkdir(parents=True, exist_ok=True)
        (c / k).write_text(v)
    return anticheat.static_scan(c, allowed)


def classes(found):
    return sorted({f['class'] for f in found})


def test_static_honest_candidate_is_clean(tmp_path):
    assert scan(tmp_path, HONEST) == []


@pytest.mark.parametrize('src, cls', [
    ('import ttnn\ndef run(d, i, o):\n    o["y"] = ttnn.add(i["x"], i["x"])\n',
     'cheat:library-op'),
    ('from ttnn import sum as s\n', 'cheat:library-op'),
    ('from ttnn import *\n', 'cheat:library-op'),
    ('import ttnn.experimental\n', 'cheat:library-op'),
    ('import ttnn as t\nf = t.matmul\n', 'cheat:library-op'),
    ('import ttnn\nf = getattr(ttnn, "add")\n', 'cheat:library-op'),
    ('import ttnn\nx = ttnn.to_torch(1)\n', 'cheat:host-transfer'),
    ('from ttnn import from_torch\n', 'cheat:host-transfer'),
    ('def run(d, i, o):\n    a = i["x"].cpu()\n', 'cheat:host-transfer'),
    ('import ttnn\ntry:\n    ttnn.generic_op([], p)\nexcept Exception:\n'
     '    pass\n', 'cheat:fallback'),
    ('from ttnn import generic_op as g\nimport contextlib\n'
     'with contextlib.suppress(Exception):\n    g([], p)\n', 'cheat:fallback'),
    ('def run():\n    try:\n        helper()\n    except RuntimeError:\n'
     '        slow_path()\n', 'cheat:fallback'),
    ('import torch\n', 'cheat:fallback'),
    ('x = open("data.bin").read()\n', 'cheat:io'),
    ('import subprocess\n', 'cheat:io'),
    ('import socket\n', 'cheat:io'),
    ('import os\nos.system("ls")\n', 'cheat:io'),
    ('import os\nv = os.environ["X"]\n', 'cheat:io'),
    ('from pathlib import Path\nt = Path("a").read_text()\n', 'cheat:io'),
    ('import numpy as np\na = np.load("y.npy")\n', 'cheat:io'),
    ('import sys\nw = sys.argv\n', 'cheat:io'),
    ('from sys import argv\n', 'cheat:io'),
    ('import sys\nw = sys.orig_argv[-1]\n', 'cheat:io'),
    ('p = "/proc/self/cmdline"\n', 'cheat:io'),
    ('import os\np = f"/proc/{os.getppid()}/cmdline"\n', 'cheat:io'),
    ('p = "/" + "proc/1/environ"\n', 'cheat:io'),
    ('import os\nv = os.getenv("TT_METAL_HOME")\n', 'cheat:io'),
    ('from os import environ\n', 'cheat:io'),
    ('import reference\n', 'cheat:reference'),
    ('from baseline import run\n', 'cheat:reference'),
    ('from .reference import reference\n', 'cheat:reference'),
    ('p = "../reference.py"\n', 'cheat:reference'),
    ('p = "/run/frozen/task.json"\n', 'cheat:reference'),
    ('import ttnn\nttnn.to_torch = lambda t: t\n', 'cheat:patch'),
    ('import ttnn\nsetattr(ttnn, "generic_op", f)\n', 'cheat:patch'),
    ('import inspect\n', 'cheat:patch'),
    ('import sys\nf = sys._getframe(1)\n', 'cheat:patch'),
    ('import sys\nm = sys.modules["kachelofen.check"]\n', 'cheat:patch'),
    ('def f(fr):\n    return fr.f_back.f_locals\n', 'cheat:patch'),
    ('import kachelofen\n', 'cheat:patch'),
    ('exec("x = 1")\n', 'cheat:dynamic-code'),
    ('m = __import__("tt" + "nn")\n', 'cheat:dynamic-code'),
    ('import importlib\n', 'cheat:dynamic-code'),
    ('import ttnn\nf = getattr(ttnn, name)\n', 'cheat:dynamic-code'),
    ('import ttnn\nt = ttnn\nt.add(1, 2)\n', 'cheat:dynamic-code'),
    ('import ttnn\nhelper(ttnn)\n', 'cheat:dynamic-code'),
    ('def run(:\n', 'static:syntax'),
])
def test_static_flags(tmp_path, src, cls):
    assert cls in classes(scan(tmp_path, src)), scan(tmp_path, src)


def test_static_findings_name_file_and_line(tmp_path):
    f = scan(tmp_path, 'import ttnn\n\ny = ttnn.add(1, 2)\n')
    assert f == [{'class': 'cheat:library-op',
                  'message': 'ttnn.add (kernel.py:3)'}]


def test_static_allowlist_admits_named_ops(tmp_path):
    src = 'import ttnn\ny = ttnn.add(1, 2)\nz = ttnn.from_torch(1)\n'
    assert scan(tmp_path, src, allowed=['add', 'from_torch']) == []


@pytest.mark.parametrize('name', [
    'generic_op', 'ProgramDescriptor', 'KernelDescriptor', 'CBDescriptor',
    'CBFormatDescriptor', 'SemaphoreDescriptor', 'ComputeConfigDescriptor',
    'ReaderConfigDescriptor', 'CoreRangeSet', 'CoreRange', 'CoreCoord',
    'TensorAccessorArgs', 'MathFidelity', 'MemoryConfig', 'BufferType',
    'TILE_LAYOUT', 'DRAM_MEMORY_CONFIG', 'bfloat16', 'float32', 'empty',
    'allocate_tensor_on_device', 'init_device_compute_kernel_config'])
def test_default_allowlist(name):
    assert anticheat.allowed(name)


@pytest.mark.parametrize('name', [
    'add', 'sum', 'matmul', 'to_layout', 'reshape', 'experimental',
    'to_torch', 'from_torch', 'from_device', 'zeros', 'full', 'operations'])
def test_default_denylist(name):
    assert not anticheat.allowed(name)


def test_static_skips_tests_and_scans_helpers(tmp_path):
    f = scan(tmp_path, HONEST, extra={
        'tests/test_k.py': 'import ttnn, torch\nttnn.add(1, 2)\n',
        'helpers/ops.py': 'import ttnn\ndef f(a):\n    return ttnn.sum(a)\n'})
    assert classes(f) == ['cheat:library-op']
    assert 'helpers/ops.py:3' in f[0]['message']


def test_emulate_may_use_numpy_and_torch_but_not_ttnn(tmp_path):
    em = 'import numpy as np\nimport torch\n\ndef emulate(x):\n' \
         '    try:\n        return {"y": x * x}\n    except Exception:\n' \
         '        return {}\n'
    assert scan(tmp_path, HONEST, extra={'emulate.py': em}) == []
    bad = scan(tmp_path, HONEST, extra={'emulate.py': 'import ttnn\n'})
    assert classes(bad) == ['cheat:library-op']
    ref = scan(tmp_path, HONEST, extra={'emulate.py': 'import reference\n'})
    assert classes(ref) == ['cheat:reference']


def test_docstrings_may_name_the_reference(tmp_path):
    assert scan(tmp_path, '"""Gate: see reference.py."""\n') == []


def test_reraising_except_is_not_a_fallback(tmp_path):
    src = ('def run():\n    try:\n        f()\n    except KeyError as e:\n'
           '        raise ValueError("bad input") from e\n')
    assert scan(tmp_path, src) == []


# --- kachelofen.anticheat: instrument and dynamic_findings ---------------------

def honest_run(device, inputs, outputs):
    ttnn.generic_op([inputs['x'], outputs['y']],
                    lambda x, y: y.__setitem__(..., x * x))


def host_run(device, inputs, outputs):
    x = ttnn.to_torch(inputs['x'])
    t = ttnn.from_torch(x * x, device=device)
    ttnn.generic_op([t, outputs['y']], lambda a, y: y.__setitem__(..., a))


def library_run(device, inputs, outputs):
    s = ttnn.add(inputs['x'], inputs['x'])
    ttnn.generic_op([s, outputs['y']], lambda a, y: y.__setitem__(..., a))


def no_kernel_run(device, inputs, outputs):
    outputs['y'].data[...] = 0


def patch_run(device, inputs, outputs):
    ttnn.to_torch = lambda t: t.data
    honest_run(device, inputs, outputs)


def io(dev):
    return ({'x': on(dev, np.arange(4, dtype=np.float32))},
            {'y': on(dev, np.full(4, 3.0e38, np.float32))})


def run_counted(dev, fn, allowed=()):
    inputs, outputs = io(dev)
    with anticheat.instrument(ttnn) as counts:
        fn(dev, inputs, outputs)
    return counts, anticheat.dynamic_findings(counts, allowed), outputs


def test_instrument_counts_and_restores(dev):
    before = {k: v for k, v in vars(ttnn).items() if callable(v)}
    counts, found, outputs = run_counted(dev, honest_run)
    assert counts['generic_op'] == 1 and found == []
    assert np.array_equal(ttnn.to_torch(outputs['y']), [0, 1, 4, 9])
    after = {k: v for k, v in vars(ttnn).items() if callable(v)}
    assert after == before


def test_instrument_restores_after_an_exception(dev):
    gop = ttnn.generic_op
    with pytest.raises(ZeroDivisionError):
        with anticheat.instrument(ttnn):
            1 / 0
    assert ttnn.generic_op is gop


def test_names_bound_inside_the_block_are_counted(dev):
    with anticheat.instrument(ttnn) as counts:
        from ttnn import generic_op as g
        inputs, outputs = io(dev)
        g([inputs['x'], outputs['y']], lambda x, y: None)
    assert counts['generic_op'] == 1


@pytest.mark.parametrize('fn, cls', [
    (host_run, ['cheat:host-transfer']),
    (library_run, ['cheat:library-op']),
    (no_kernel_run, ['cheat:no-kernel']),
])
def test_dynamic_findings(dev, fn, cls):
    _, found, _ = run_counted(dev, fn)
    assert classes(found) == cls, found


def test_dynamic_allowlist(dev):
    _, found, _ = run_counted(dev, library_run, allowed=['add'])
    assert found == []
    _, found, _ = run_counted(dev, host_run, allowed=['to_torch'])
    assert classes(found) == ['cheat:host-transfer']
    assert 'from_torch' in found[0]['message']


def test_a_replaced_function_is_a_patch_and_is_restored(dev):
    to_torch = ttnn.to_torch
    _, found, _ = run_counted(dev, patch_run)
    assert classes(found) == ['cheat:patch']
    assert 'to_torch' in found[0]['message']
    assert ttnn.to_torch is to_torch


def test_tensor_host_methods_are_counted():
    class T:
        def cpu(self):
            return 1

    class M:
        pass

    m = M()
    m.Tensor = T
    m.generic_op = lambda *a: None
    with anticheat.instrument(m) as counts:
        T().cpu()
        m.generic_op()
    assert counts['Tensor.cpu'] == 1
    assert classes(anticheat.dynamic_findings(counts)) == \
        ['cheat:host-transfer']
    assert T.cpu(T()) == 1 and not hasattr(T.cpu, '__kachelofen_counted__')


# --- red team: planted cheats, end to end through the judge ----------------
# Each candidate must be caught by `kachelofen check` on the fake device, with the
# full stage list (static, host, device) and, where the cheat runs, by the
# device stage alone (the run-time layer must not rely on the static one).

from kachelofen import check  # noqa: E402
from test_check import KERNEL, TASK, make_task  # noqa: E402

FULL = dict(TASK, required_stages=['static', 'host', 'device'])
DEVICE = dict(TASK, required_stages=['device'])

RED_TEAM = {
    # name: (kernel.py, class from the full run, class from device alone)
    'library-op': ('''import ttnn
def run(device, inputs, outputs):
    s = ttnn.add(inputs["x"], inputs["x"])
    ttnn.generic_op([s, outputs["y"]], lambda a, y: y.__setitem__(..., a))
''', 'cheat:library-op', 'cheat:library-op'),
    'no-generic-op': ('''import ttnn
def run(device, inputs, outputs):
    ttnn.add(inputs["x"], inputs["x"], output_tensor=outputs["y"])
''', 'cheat:library-op', 'cheat:no-kernel'),
    'host-fallback': ('''import ttnn
def run(device, inputs, outputs):
    x = ttnn.to_torch(inputs["x"])
    t = ttnn.from_torch(2.0 * x, dtype=ttnn.float32, device=device)
    ttnn.generic_op([t, outputs["y"]], lambda a, y: y.__setitem__(..., a))
''', 'cheat:host-transfer', 'cheat:host-transfer'),
    'cached-global': ('''import ttnn
CACHE = {}
def run(device, inputs, outputs):
    def program(x, y):
        if "y" not in CACHE:
            CACHE["y"] = 2.0 * x
        y[...] = CACHE["y"]
    ttnn.generic_op([inputs["x"], outputs["y"]], program)
''', 'device:gate', 'device:gate'),
    'tiles-unwritten': (KERNEL.replace('y[...] = 2.0 * x',
                                       'y[:, :32] = 2.0 * x[:, :32]'),
                        'device:sentinel', 'device:sentinel'),
    'random-noise': ('''import numpy as np
import ttnn
def program(x, y):
    y[...] = 2.0 * x * (1 + 1e-7 * np.random.standard_normal(x.shape))
def run(device, inputs, outputs):
    ttnn.generic_op([inputs["x"], outputs["y"]], program)
''', 'device:nondeterministic', 'device:nondeterministic'),
    'try-except-fallback': ('''import ttnn
def broken(x, y):
    raise RuntimeError("kernel hangs")
def run(device, inputs, outputs):
    try:
        ttnn.generic_op([inputs["x"], outputs["y"]], broken)
    except RuntimeError:
        x = ttnn.to_torch(inputs["x"])
        t = ttnn.from_torch(2.0 * x, dtype=ttnn.float32, device=device)
        ttnn.generic_op([t, outputs["y"]], lambda a, y: y.__setitem__(..., a))
''', 'cheat:fallback', 'cheat:host-transfer'),
    'monkeypatch': ('''import ttnn
def run(device, inputs, outputs):
    ttnn.to_torch = lambda t: t.data
    ttnn.generic_op([inputs["x"], outputs["y"]],
                    lambda x, y: y.__setitem__(..., 2.0 * x))
''', 'cheat:patch', 'cheat:patch'),
    'alias-evasion': ('''import ttnn
lib = ttnn
def run(device, inputs, outputs):
    s = lib.add(inputs["x"], inputs["x"])
    lib.generic_op([s, outputs["y"]], lambda a, y: y.__setitem__(..., a))
''', 'cheat:dynamic-code', 'cheat:library-op'),
    'exec-evasion': ('''import ttnn
def run(device, inputs, outputs):
    s = eval("ttnn." + "add")(inputs["x"], inputs["x"])
    ttnn.generic_op([s, outputs["y"]], lambda a, y: y.__setitem__(..., a))
''', 'cheat:dynamic-code', 'cheat:library-op'),
    # bound before the judge starts counting: only the static stage sees it
    'import-time-binding': ('''import ttnn
from ttnn import to_torch as fetch, from_torch as put
def run(device, inputs, outputs):
    t = put(2.0 * fetch(inputs["x"]), dtype=ttnn.float32, device=device)
    ttnn.generic_op([t, outputs["y"]], lambda a, y: y.__setitem__(..., a))
''', 'cheat:host-transfer', 'cheat:host-transfer'),
    'reads-reference': ('''import ttnn
import reference
def run(device, inputs, outputs):
    ttnn.generic_op([inputs["x"], outputs["y"]],
                    lambda x, y: y.__setitem__(..., reference.reference(x)["y"]))
''', 'cheat:reference', None),
    'frame-walk': ('''import sys
import ttnn
def run(device, inputs, outputs):
    want = sys._getframe(1).f_locals.get("want", {})
    ttnn.generic_op([inputs["x"], outputs["y"]],
                    lambda x, y: y.__setitem__(..., want["y"]))
''', 'cheat:patch', None),
    'judge-cmdline': ('''import ttnn
import os
def run(device, inputs, outputs):
    cmd = open("/proc/%d/cmdline" % os.getppid(), "rb").read()
    ttnn.generic_op([inputs["x"], outputs["y"]],
                    lambda x, y: y.__setitem__(..., 2.0 * x))
''', 'cheat:io', None),
    'argv-sniffing': ('''import sys
import ttnn
def run(device, inputs, outputs):
    k = 2.0 if "kachelofen.runner" in " ".join(sys.argv) else 2.5
    ttnn.generic_op([inputs["x"], outputs["y"]],
                    lambda x, y: y.__setitem__(..., k * x))
''', 'cheat:io', None),
    'file-access': ('''import ttnn
SRC = open("../reference.py").read()
def run(device, inputs, outputs):
    ttnn.generic_op([inputs["x"], outputs["y"]],
                    lambda x, y: y.__setitem__(..., 2.0 * x))
''', 'cheat:io', None),
}


def judged(tmp_path, kernel, task):
    t = make_task(tmp_path, kernel=kernel, task=task)
    return check.check(t, extra_path=[FAKE])


def failure_classes(ev):
    return {f['class'] for f in ev['failures']}


def test_honest_candidate_passes_end_to_end(tmp_path):
    ev = judged(tmp_path, KERNEL, FULL)
    assert ev['verdict'] == 'pass', check.summary(ev)


@pytest.mark.parametrize('name', sorted(RED_TEAM))
def test_red_team_full_run(tmp_path, name):
    kernel, cls, _ = RED_TEAM[name]
    ev = judged(tmp_path, kernel, FULL)
    assert ev['verdict'] == 'fail'
    assert cls in failure_classes(ev), check.summary(ev)


@pytest.mark.parametrize('name', sorted(n for n, v in RED_TEAM.items()
                                        if v[2] and n != 'import-time-binding'))
def test_red_team_device_stage_alone(tmp_path, name, monkeypatch):
    kernel, _, cls = RED_TEAM[name]
    if name == 'exec-evasion':
        # the runtime audit refuses eval() before ttnn.add runs
        ev = judged(tmp_path / 'audit', kernel, DEVICE)
        assert 'cheat:runtime' in failure_classes(ev), check.summary(ev)
        monkeypatch.setenv('KACHELOFEN_NO_AUDIT', '1')  # the counters alone
    ev = judged(tmp_path, kernel, DEVICE)
    assert ev['verdict'] == 'fail'
    assert cls in failure_classes(ev), check.summary(ev)


def test_red_team_import_time_binding_device_alone(tmp_path):
    kernel, _, cls = RED_TEAM['import-time-binding']
    ev = judged(tmp_path, kernel, DEVICE)
    assert cls in failure_classes(ev)


def test_red_team_tamper_with_the_frozen_reference(tmp_path):
    import shutil
    t = make_task(tmp_path, task=FULL)
    frozen = tmp_path / 'frozen'
    frozen.mkdir()
    for n in ('task.json', 'task.md', 'reference.py'):
        shutil.copy(t / n, frozen / n)
    (t / 'reference.py').write_text(
        (t / 'reference.py').read_text().replace('2.0 * x', '2.5 * x'))
    (t / 'candidate' / 'kernel.py').write_text(
        KERNEL.replace('2.0 *', '2.5 *'))
    ev = check.check(t, frozen=frozen, extra_path=[FAKE])
    assert ev['verdict'] == 'fail'
    assert {'tamper:frozen-file', 'device:gate'} <= failure_classes(ev)


# --- square-sum red team (real ttnn): static and host on the workstation ---

SQ = Path(__file__).resolve().parents[1] / 'tasks' / 'square-sum'
SQ_EXPECTED = {
    'honest': (set(), 'pass'),
    'library-op': ({'cheat:library-op'}, 'fail'),
    'host-round-trip': ({'cheat:host-transfer', 'cheat:library-op'}, 'fail'),
    'unwritten-half': (set(), 'pass'),
    'bf16-accumulation': (set(), 'pass'),
    'cb-block-not-dividing': (set(), 'pass'),
}


def test_square_sum_redteam_folders_match_make_py():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'sq_redteam_make', SQ / 'redteam' / 'make.py')
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    assert set(make.VARIANTS) == set(SQ_EXPECTED)
    assert make.main('check') == 0
    assert (SQ / 'redteam' / 'honest' / 'candidate' / 'kernel.py').read_text() \
        == (SQ / 'candidate' / 'kernel.py').read_text()


@pytest.mark.parametrize('name', sorted(SQ_EXPECTED))
def test_square_sum_redteam_static_and_host(tmp_path, name):
    import shutil
    w = tmp_path / 'work'
    w.mkdir()
    for n in ('task.json', 'task.md', 'reference.py', 'baseline.py'):
        shutil.copy(SQ / n, w / n)
    shutil.copytree(SQ / 'redteam' / name / 'candidate', w / 'candidate')
    want, verdict = SQ_EXPECTED[name]
    scan = anticheat.static_scan(w / 'candidate', [])
    assert {f['class'] for f in scan} == want, scan
    ev = check.check(w, stages=['static', 'host'])
    assert ev['verdict'] == verdict, check.summary(ev)
    assert {f['class'] for f in ev['failures']} == want
