"""Task lint and input variants: each check fails on a planted bad task."""
import json
from pathlib import Path

import pytest

from kachelofen import stages, tasklint

ROOT = Path(__file__).resolve().parents[1]
TASK = {"name": "t", "seeds": [0, 1], "inputs": {"x": {"dtype": "bfloat16"},
                                                 "g": {"dtype": "bfloat16"}},
        "outputs": {"y": {"dtype": "float32"}}, "gate": {"max_rel_l2": 1e-6}}
GOOD = '''import numpy as np
def make_inputs(seed):
    r = np.random.default_rng(seed)
    return {"x": r.integers(-64, 64, (32, 32)).astype(np.float64),
            "g": r.integers(1, 8, (32, 32)).astype(np.float64)}
def reference(x, g):
    return {"y": x * g}
'''


def make(tmp_path, ref=GOOD, **task):
    (tmp_path / 'task.json').write_text(json.dumps(dict(TASK, **task)))
    (tmp_path / 'reference.py').write_text(ref)
    return tmp_path


SPEED_NEEDLE = 'speed task without make_speed_inputs'


@pytest.mark.parametrize('task', sorted(p.name for p in (ROOT / 'tasks').iterdir()))
def test_every_repo_task_passes_the_lint(task):
    assert tasklint.lint(ROOT / 'tasks' / task) == []


SPEED_BASELINE = 'def run(device, inputs):\n    return {}\n'
TWO_SHAPES = GOOD.replace('(32, 32)', '(32, 32 * (1 + (seed > 1)))')  # seed 2: 32 x 64


@pytest.mark.parametrize('ref, baseline, bad', [
    (TWO_SHAPES, True, True),     # timed cases of two shapes
    (TWO_SHAPES, False, False),   # no baseline: no speed stage
    (GOOD, True, False),          # one shape: the seven repo tasks
    (TWO_SHAPES + 'def make_speed_inputs(seed):\n    return make_inputs(0)\n', True, False),
])
def test_lint_catches_a_speed_task_with_shapes_but_no_make_speed_inputs(tmp_path, ref,
                                                                         baseline, bad):
    d = make(tmp_path, ref, seeds=[0, 1, 2])
    if baseline:
        (d / 'baseline.py').write_text(SPEED_BASELINE)
    problems = [m for m in tasklint.lint(d) if SPEED_NEEDLE in m]
    assert bool(problems) == bad, problems


def test_speed_shapes_ignore_host_inputs():
    runs = [('a', {'x': [[1.0]], 'ids': [1, 2]}), ('b', {'x': [[2.0]], 'ids': [1, 2, 3]})]
    assert tasklint.speed_shape_problems(runs, host={'ids'}) == []
    assert tasklint.speed_shape_problems(runs)


def test_good_task_passes(tmp_path):
    assert tasklint.lint(make(tmp_path)) == []


@pytest.mark.parametrize('ref, needle', [
    (GOOD.replace('"y": x * g', '"y": 0 * x + 3.0'), 'constant'),
    (GOOD.replace('"y": x * g', '"y": x * g * np.inf'), 'not finite'),
    (GOOD.replace('"y": x * g', '"y": x * g + 0 * x + (g > 99)'), None),  # control: still fine
    (GOOD.replace('"y": x * g', '"y": x + 1e-9 * g'), 'input g: outputs barely depend'),
    (GOOD.replace('default_rng(seed)', 'default_rng(7)'), 'barely changes between seeds'),
])
def test_lint_catches_a_planted_weak_task(tmp_path, ref, needle):
    problems = tasklint.lint(make(tmp_path, ref))
    if needle is None:
        assert problems == []
    else:
        assert any(needle in m for m in problems), problems


def test_lint_refuses_a_variant_that_is_not_a_power_of_two(tmp_path):
    problems = tasklint.lint(make(tmp_path, input_variants=[3.0]))
    assert any('not ±2^k' in m for m in problems), problems


def test_lint_catches_a_variant_that_overflows(tmp_path):
    # seeds fit float32 (up to 2^126); x16 does not, so the device would get inf
    big = GOOD.replace('r.integers(-64, 64, (32, 32))', '(2.0**120 * r.integers(-64, 64, (32, 32)))')
    assert tasklint.lint(make(tmp_path, big, input_variants=[]))  == []
    problems = tasklint.lint(make(tmp_path, big, input_variants=[16.0]))
    assert any('input x not exact in bfloat16' in m for m in problems), problems


def test_cases_list_seeds_then_variants_of_the_first_seed():
    class Ref:
        @staticmethod
        def make_inputs(seed):
            import numpy as np
            return {'x': np.full(2, float(seed + 1))}
    labels = [(l, x['x'][0]) for l, x in stages.cases(Ref, {'seeds': [4, 5]})]
    assert labels == [('seed 4', 5.0), ('seed 5', 6.0), ('seed 4, inputs x-1', -5.0),
                      ('seed 4, inputs x4', 20.0), ('seed 4, inputs x0.0078125', 5 / 128)]
    assert stages.cases(Ref, {'seeds': [4], 'input_variants': []})[-1][0] == 'seed 4'


def test_cli_lint_exit_code(tmp_path, capsys):
    from kachelofen.__main__ import main
    assert main(['lint', str(make(tmp_path))]) == 0
    bad = make(tmp_path / 'b' if (tmp_path / 'b').mkdir() is None else None,
               GOOD.replace('"y": x * g', '"y": 0 * x + 3.0'))
    assert main(['lint', str(bad)]) == 1
    assert 'constant' in capsys.readouterr().out


AA = {'speed': {'min_speedup': 0.0, 'sustained_s': 1.5}, 'candidate_is_stock': True}


@pytest.mark.parametrize('name, task, bad', [
    ('x-ctl-right', AA, False),                                       # the A/A control
    ('x', AA, True),                                                  # not a right control
    ('x-ctl-wrong', AA, True),
    ('x-ctl-right', dict(AA, candidate_is_stock=False), True),        # not declared stock
    ('x-ctl-right', {'speed': {'sustained_s': 1.5}}, True),
    ('x-ctl-right', dict(AA, speed=dict(AA['speed'], min_sustained_speedup=1.0)), True),
    ('x', {'speed': {'sustained_s': 1.5, 'min_sustained_speedup': 1.0}}, False),  # kernel task
    ('x', {'speed': {'min_speedup': 0.0}}, False),                    # no time under load
])
def test_only_a_stock_right_control_drops_the_gate_under_load(name, task, bad):
    assert bool(tasklint.aa_control_problems(name, task)) == bad
