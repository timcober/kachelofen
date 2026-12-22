"""Task lint: refuse tasks that cannot tell a right kernel from a wrong one.

After METR's and robust-kbench's task filters and KernelBench-Verified's
input variants. A task fails the lint when:

- a reference output is not finite, or is (nearly) constant: a kernel that
  writes a constant would pass;
- the output barely changes between two seeds: a kernel that replays one
  stored answer would pass;
- the output barely changes when one input is swapped for another seed's:
  a kernel that ignores that input would pass;
- an input variant (stages.DEFAULT_VARIANTS or task.json "input_variants")
  is not a power of two, or makes an input inexact in its dtype or not
  finite: the judge would refuse the inputs at run time.

- an in-place output starts with an input that does not exist or has another
  dtype, its old data already pass the error gate (a kernel that does nothing
  would pass), `keep()` names elements that the reference changes, or the
  task asks for a time under load (repeated calls would add up);
- a speed task (it has baseline.py) has no make_speed_inputs and its cases
  differ in shape: the timed cases would compile inside the window.

The lint reads only task.json and reference.py; it never runs a kernel.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

from kachelofen import stages

MIN_CHANGE = 1e-3   # relative L2 change an input or seed must cause
MIN_SPREAD = 1e-6   # std / max|y| below this counts as constant


def _load(path):
    spec = importlib.util.spec_from_file_location(f'lint_ref_{abs(hash(str(path)))}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    with np.errstate(invalid='ignore', over='ignore'):
        n = np.linalg.norm(b)
        return np.linalg.norm(a - b) / n if n > 0 else np.linalg.norm(a - b)


def lint(task_dir):
    """Return a list of problems (strings); empty means the task passes."""
    task_dir = Path(task_dir)
    task = json.loads((task_dir / 'task.json').read_text())
    ref = _load(task_dir / 'reference.py')
    problems = []
    seeds = list(task['seeds'])
    s0 = seeds[0]
    s1 = seeds[1] if len(seeds) > 1 else s0 + 1
    x0, x1 = ref.make_inputs(s0), ref.make_inputs(s1)
    y0, y1 = ref.reference(**x0), ref.reference(**x1)
    for k in task['outputs']:
        output = task['outputs'][k]
        if 'host_compare' in output:
            from . import host_compare
            try:
                host_compare.extent(output, y0[k])
            except ValueError as exc:
                problems.append(f'{k}: {exc}')
        y = np.asarray(y0[k], np.float64)
        if not np.isfinite(y).all():
            problems.append(f'{k}: reference output not finite (seed {s0})')
            continue
        top = np.abs(y).max()
        if top == 0 or y.std() / top < MIN_SPREAD:
            problems.append(f'{k}: reference output is constant (seed {s0}); '
                            'a kernel writing a constant would pass')
        if _rel(y1[k], y) < MIN_CHANGE:
            problems.append(f'{k}: output barely changes between seeds {s0} and {s1}; '
                            'a kernel replaying one answer would pass')
    for name in task['inputs']:
        swapped = dict(x0, **{name: x1[name]})
        try:
            ys = ref.reference(**swapped)
        except Exception as e:  # shapes may differ between seeds
            problems.append(f'input {name}: swap test failed: {e}')
            continue
        if all(_rel(ys[k], y0[k]) < MIN_CHANGE for k in task['outputs']):
            problems.append(f'input {name}: outputs barely depend on it; '
                            'a kernel ignoring it would pass')
    for k, start in stages.inplace_outputs(task).items():
        if task['inputs'].get(start, {}).get('dtype') != task['outputs'][k]['dtype']:
            problems.append(f'{k}: in place of {start}, which is no input of the same dtype')
            continue
        y, old = np.asarray(y0[k], np.float64), np.asarray(x0[start], np.float64)
        if _rel(old, y) <= 2 * (task['gate'].get('max_rel_l2') or 0):
            problems.append(f'{k}: the old data nearly pass the error gate; '
                            'a kernel that does nothing would pass')
        if hasattr(ref, 'keep'):
            mask = np.asarray(ref.keep(**x0)[k], bool)
            if not mask.any() or not np.array_equal(y[mask], old[mask]):
                problems.append(f'{k}: keep() names nothing, or elements that the reference changes')
        if task.get('speed', {}).get('sustained_s') or 'min_sustained_speedup' in task.get('speed', {}):
            problems.append(f'{k}: no time under load for an in-place output')
    try:
        runs = stages.cases(ref, task)
    except ValueError as e:
        return problems + [str(e)]
    problems += aa_control_problems(task_dir.name, task)
    if (task_dir / 'baseline.py').is_file() and not hasattr(ref, 'make_speed_inputs'):
        problems += speed_shape_problems(runs, stages.host_inputs(task))
    for label, x in runs[len(seeds):]:
        for name, v in x.items():
            dtype = task['inputs'][name]['dtype']
            v64 = np.asarray(v, np.float64)
            if not np.isfinite(v64).all():
                problems.append(f'{label}: input {name} not finite')
            elif dtype in stages.EXACT and not np.array_equal(stages.EXACT[dtype](v), v64):
                problems.append(f'{label}: input {name} not exact in {dtype}')
        y = ref.reference(**x)
        for k in task['outputs']:
            if not np.isfinite(np.asarray(y[k], np.float64)).all():
                problems.append(f'{label}: reference output {k} not finite')
    return problems


def aa_control_problems(name, task):
    """The time under load without its gate is allowed for one case only: a
    right control whose candidate is the stock program (an A/A test; stock
    against stock cannot be faster than the noise). Such a task is named
    *-ctl-right and says "candidate_is_stock": true. The card's reader judges
    its printed speed-up against a band around 1 fixed before the run."""
    sp, stock = task.get('speed', {}), task.get('candidate_is_stock') is True
    gated = 'min_sustained_speedup' in sp
    if sp.get('sustained_s') and not gated and not (stock and name.endswith('-ctl-right')):
        return ['time under load without min_sustained_speedup: only a right control '
                '(*-ctl-right) with "candidate_is_stock": true may drop the gate']
    if stock and gated:
        return ['candidate_is_stock with min_sustained_speedup: stock against stock '
                'cannot pass that gate; drop it and read the speed-up in a band around 1']
    if stock and not name.endswith('-ctl-right'):
        return ['candidate_is_stock outside a right control (*-ctl-right)']
    return []


def speed_shape_problems(runs, host=()):
    """A speed task without make_speed_inputs times its correctness cases. If
    they differ in shape, a new shape compiles inside the timed window, and the
    arms compare unlike inputs: make_speed_inputs must give one timed shape."""
    shapes = {tuple(sorted((k, np.shape(v)) for k, v in x.items() if k not in host))
              for _, x in runs}
    if len(shapes) < 2:
        return []
    return [f'speed task without make_speed_inputs: its {len(runs)} cases have {len(shapes)} '
            'input shapes; add reference.make_speed_inputs(seed) with the timed shape']


def main(paths):
    bad = 0
    for p in paths:
        problems = lint(p)
        print(f"{p}: {'ok' if not problems else f'{len(problems)} problem(s)'}")
        for m in problems:
            print(f'  {m}')
        bad += bool(problems)
    return 1 if bad else 0
