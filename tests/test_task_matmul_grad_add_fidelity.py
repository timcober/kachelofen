"""The math fidelity of the four fused gradient-add matmuls (fast, wide, tall, square): program()'s default is HiFi4 and builds
the same program as before the argument existed; another fidelity changes the compute kernel's fidelity and nothing else."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORMS = ('fast', 'wide', 'tall', 'square')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TP = load(Path(__file__).with_name('test_task_programs.py'), 'gaf_task_programs_mock')


def plain(value):
    """A program descriptor of the mock as nested lists and dicts, so that two programs compare by value."""
    if isinstance(value, TP.Obj):
        return {k: plain(v) for k, v in sorted(value.__dict__.items()) if not callable(v)}
    if isinstance(value, dict):
        return {k: plain(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def build(form, monkeypatch, **kw):
    """(the program from run(), the program from program(**kw)) at the task's small shape."""
    task = ROOT / 'tasks' / f'matmul-grad-add-{form}'
    ref = load(task / 'reference.py', f'gaf_{form}_reference')
    m, k, n = (32 * t for t in ref.SHAPE)
    t = TP.mock_ttnn()
    t.MathFidelity = TP.Obj(HiFi4='HiFi4', HiFi3='HiFi3', HiFi2='HiFi2', LoFi='LoFi')
    t.SemaphoreDescriptor = lambda **args: TP.Obj(**args)
    monkeypatch.setitem(sys.modules, 'ttnn', t)
    kernel = load(task / 'fixed' / 'kernel.py', f'gaf_{form}_kernel')
    device = TP.Obj(compute_with_storage_grid_size=lambda: TP.Obj(x=12, y=10),
                    worker_core_from_logical_core=lambda c: TP.Obj(x=c[0] + 1, y=c[1] + 2))
    ins = {name: TP.tensor(name, 'bfloat16', s, 1000 * (i + 1)) for i, (name, s) in
           enumerate({'g': (k, m), 'x': (k, n), 'old': (m, n)}.items())}
    out = TP.tensor('y', 'bfloat16', (m, n), 4000)
    kernel.run(device, ins, {'y': out})
    (_, judged), = t.calls
    _, asked = kernel.program(ins['g'], ins['x'], ins['old'], out, device, **kw)
    return plain(judged), plain(asked)


@pytest.mark.parametrize('form', FORMS)
def test_the_default_is_hifi4(form, monkeypatch):
    judged, asked = build(form, monkeypatch)
    assert judged == asked
    assert build(form, monkeypatch, fidelity='HiFi4') == (judged, judged)
    compute = [k for k in judged['kernels'] if k['config'].get('kind') == 'compute']
    assert [k['config']['math_fidelity'] for k in compute] == ['HiFi4']


@pytest.mark.parametrize('form', FORMS)
def test_hifi3_changes_only_the_fidelity(form, monkeypatch):
    judged, asked = build(form, monkeypatch, fidelity='HiFi3')
    assert judged != asked
    for kernel in asked['kernels']:
        if kernel['config'].get('kind') == 'compute':
            assert kernel['config']['math_fidelity'] == 'HiFi3'
            kernel['config']['math_fidelity'] = 'HiFi4'
    assert asked == judged


@pytest.mark.parametrize('form', FORMS)
def test_an_unknown_fidelity_is_refused(form, monkeypatch):
    with pytest.raises(AttributeError):
        build(form, monkeypatch, fidelity='HiFi5')
