"""Opt-in host checks use explicit reference padding and widened words."""
import json

import numpy as np
import pytest

from kachelofen import check


def fixture(root, spec, expression, dtype='float32'):
    (root / 'candidate/tests').mkdir(parents=True)
    task = dict(name='extent', seeds=[0], input_variants=[], required_stages=['host'],
                inputs={'x': {'dtype': 'float32'}}, gate={'max_abs': 0.1},
                outputs={'y': dict(dtype=dtype, host_compare=spec)})
    (root / 'task.json').write_text(json.dumps(task))
    (root / 'reference.py').write_text('''import numpy as np
def make_inputs(seed):
    return {'x': np.array([[0., -0., 1., 0.]])}
def reference(x):
    return {'y': x}
''')
    (root / 'candidate/emulate.py').write_text(
        f"import numpy as np\ndef emulate(x):\n    return {{'y': {expression}}}\n")
    (root / 'candidate/tests/test_values.py').write_text(
        "from emulate import emulate\nimport numpy as np\n"
        "def test_y(): assert emulate(np.ones((1, 4)))['y'].ndim == 2\n")
    (root / 'candidate/tests/conftest.py').write_text(
        "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parents[1]))\n")
    return check.check(root)


@pytest.mark.parametrize('dtype,bits', [('float32', 'float32'), ('bfloat16', 'bf16-widened')])
def test_both_zero_signs(tmp_path, dtype, bits):
    ev = fixture(tmp_path, {'bits': bits}, 'np.array([[-0., 0., 1., 0.]])', dtype)
    assert ev['verdict'] == 'fail'
    assert {f['class'] for f in ev['failures']} == {'host:bits'}
    m = ev['stages'][0]['metrics']['emulation']['y/0']
    assert m['signed_zeros'] == m['different_words'] == 2
    assert m['first_difference'] == [0, 0]


def test_widened_bf16_rejects_extra_precision(tmp_path):
    ev = fixture(tmp_path, {'bits': 'bf16-widened'}, 'x + [[0, 0, 0.001, 0]]', 'bfloat16')
    assert ev['failures'][0]['class'] == 'host:bits'


@pytest.mark.parametrize('scope,expression,verdict', [
    ('logical', 'x + [[0, 0, 0, 7]]', 'pass'),
    ('padded', 'x + [[0, 0, 0, 7]]', 'fail'),
    ('padded', 'x[:, :3]', 'incomplete'),
    ('padded', 'x', 'pass'),
    ('logical', 'x.reshape(2, 2)', 'fail'),
])
def test_extent(tmp_path, scope, expression, verdict):
    ev = fixture(tmp_path, dict(scope=scope, logical_shape=[1, 3]), expression)
    assert ev['verdict'] == verdict, check.summary(ev)
    if verdict == 'pass':
        m = ev['stages'][0]['metrics']['emulation']['y/0']
        assert m['checked_shape'] == [1, 3 if scope == 'logical' else 4]
        assert m['padded_shape'] == [1, 4]
    if verdict == 'incomplete':
        assert ev['verification'] == 'UNVERIFIED'
        assert 'host:padding-unavailable' in check.summary(ev)


def test_incompatible_representation(tmp_path):
    ev = fixture(tmp_path, {'bits': 'bf16-widened'}, 'x')
    assert ev['failures'][0]['class'] == 'host:contract'


def test_missing_emulator_cannot_skip_requested_checks(tmp_path):
    fixture(tmp_path, {'bits': 'float32'}, 'x')
    (tmp_path / 'candidate/emulate.py').unlink()
    (tmp_path / 'candidate/tests/test_values.py').write_text('def test_setup(): pass\n')
    ev = check.check(tmp_path, stages=['host', 'descriptor'])
    assert ev['verdict'] == 'incomplete'
    assert ev['stages'][1]['status'] == 'not-run'


def test_bad_contract_is_linted(tmp_path):
    from kachelofen import tasklint
    fixture(tmp_path, {'bits': 'bf16-widened'}, 'x')
    assert any('bits must match' in p for p in tasklint.lint(tmp_path))
