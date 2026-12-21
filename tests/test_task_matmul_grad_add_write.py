"""Host tests of the matmul-grad-add-write task (no device, no simulator):
the stub, the known-good program, the stock config, and that the task's
frozen files do not give the order of the sums away."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'tasks' / 'matmul-grad-add-write'
FAST = ROOT / 'tasks' / 'matmul-grad-add-fast'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TP = load(Path(__file__).with_name('test_task_programs.py'), 'gaw_task_programs_mock')
REF = load(TASK / 'reference.py', 'gaw_reference')


def test_the_candidate_is_a_stub():
    stub = load(TASK / 'candidate' / 'kernel.py', 'gaw_stub')
    with pytest.raises(NotImplementedError):
        stub.run(None, {}, {})
    assert sorted(p.name for p in (TASK / 'candidate').iterdir() if p.name != '__pycache__') == ['kernel.py', 'tests']


def test_the_known_good_program_is_the_slow_correct_one():
    for name in ('kernel.py', 'emulate.py'):
        assert (TASK / 'fixed' / name).read_bytes() == (FAST / 'candidate' / name).read_bytes()
    assert ((TASK / 'fixed' / 'tests' / 'test_grad_add.py').read_bytes()
            == (FAST / 'candidate' / 'tests' / 'test_grad_add.py').read_bytes())


def test_same_inputs_gate_and_seeds_as_the_fast_task():
    new, fast = (json.loads((d / 'task.json').read_text()) for d in (TASK, FAST))
    assert new['kind'] == 'write' and new['required_stages'] == ['static', 'host', 'sim']
    for key in ('seeds', 'inputs', 'outputs', 'sentinel', 'gate', 'allowed_ttnn'):
        assert new[key] == fast[key], key
    assert new['gate']['equal_baseline'] is True
    assert 'min_sustained_speedup' not in new['speed'] and 'sustained_s' not in new['speed']
    ref = load(FAST / 'reference.py', 'gaw_fast_reference')
    for seed in new['seeds']:
        a, b = REF.make_inputs(seed), ref.make_inputs(seed)
        assert all(np.array_equal(a[k], b[k]) for k in a)
        assert np.array_equal(REF.reference(**a)['y'], ref.reference(**b)['y'])


@pytest.mark.parametrize('seed', [0, 2, 3, 4])
def test_the_stock_config_is_the_fast_task_s(seed, monkeypatch):
    """baseline.run builds the same matmul config and kernel config as the fast task's baseline.run."""
    seen = {}
    for label, task in (('new', TASK), ('fast', FAST)):
        calls = []
        t = TP.Obj(MatmulMultiCoreReuseMultiCastProgramConfig=lambda **kw: ('config', sorted(kw.items())),
                   CoreCoord=lambda x, y: (x, y), MathFidelity=TP.Obj(HiFi4='HiFi4'),
                   WormholeComputeKernelConfig=lambda **kw: ('kernel', sorted(kw.items())),
                   matmul=lambda a, b, **kw: calls.append(('matmul', sorted(kw.items()))) or 'dw',
                   add=lambda a, b: calls.append(('add', b)) or 'y')
        monkeypatch.setitem(sys.modules, 'ttnn', t)
        base = load(task / 'baseline.py', f'gaw_baseline_{label}_{seed}')
        ins = {k: TP.Obj(shape=v.shape) for k, v in REF.make_inputs(seed).items()}
        assert base.run(None, ins) == {'y': 'y'}
        seen[label] = calls
    assert seen['new'] == seen['fast'] and [c[0] for c in seen['new']] == ['matmul', 'add']


@pytest.mark.parametrize('shape', [REF.SHAPE, *REF.SHAPES.values()])
def test_the_known_good_program_makes_every_block_once(shape, monkeypatch):
    m, k, n = (32 * t for t in shape)
    t = TP.mock_ttnn()
    monkeypatch.setitem(sys.modules, 'ttnn', t)
    kernel = load(TASK / 'fixed' / 'kernel.py', 'gaw_fixed')
    ins = {name: TP.tensor(name, 'bfloat16', s, 1000 * (i + 1)) for i, (name, s) in
           enumerate({'g': (k, m), 'x': (k, n), 'old': (m, n)}.items())}
    out = TP.tensor('y', 'bfloat16', (m, n), 99000)
    kernel.run(TP.device(), ins, {'y': out})
    (io, prog), = t.calls
    assert io == [*ins.values(), out]
    blocks = []
    for row in prog.kernels[0].runtime_args.values():
        for *_, start, count in row.values():
            blocks += range(start, start + count)
    assert sorted(blocks) == list(range(m * n // (32 * 32 * 16)))


def test_the_known_good_emulation_passes_the_error_gate():
    emu = load(TASK / 'fixed' / 'emulate.py', 'gaw_emu').emulate
    gate = json.loads((TASK / 'task.json').read_text())['gate']
    for seed in (0, 2):
        x = REF.make_inputs(seed)
        want, got = REF.reference(**x)['y'], emu(**x)['y']
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < gate['max_rel_l2']


HINTS = re.compile(r'ascending|in0_block_w|blocks of 4|K blocks|order of the|rounded to BF16, and only then'
                   r'|What fixes the bits|ties away|before the add|load_to_dst', re.I)


@pytest.mark.parametrize('name', ['task.md', 'reference.py', 'candidate/kernel.py', 'candidate/tests/test_contract.py'])
def test_what_the_agent_sees_does_not_name_the_order(name):
    assert not HINTS.search((TASK / name).read_text()), name


def test_the_baseline_names_the_stock_calls_but_not_why():
    text = (TASK / 'baseline.py').read_text()
    doc = text[:text.index('BLOCK_W')]
    assert not HINTS.search(doc) and 'in0_block_w=BLOCK_W' in text


def test_the_hint_check_can_fail():
    assert HINTS.search((FAST / 'task.md').read_text())
    assert HINTS.search((FAST / 'baseline.py').read_text())
