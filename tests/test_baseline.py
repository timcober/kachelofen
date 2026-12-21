"""Host tests of kachelofen.baseline (speed stage) and of the example tasks."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kachelofen import baseline

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / 'skill' / 'tt-kernel-builder'
TASKS = ROOT / 'tasks'
sys.path.insert(0, str(SKILL / 'scripts'))
import compare  # noqa: E402


def load(path, name=None):
    spec = importlib.util.spec_from_file_location(name or f'm{abs(hash(path))}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------ speed()

class FakeTTNN:
    def __init__(self, log):
        self.log = log

    def synchronize_device(self, device):
        self.log.append('sync')


class FakeDevice:
    def __init__(self, entries):
        self.entries = list(entries)

    def num_program_cache_entries(self):
        return self.entries.pop(0) if len(self.entries) > 1 else self.entries[0]


def honest_check(arm, io, returned):
    return [] if io[1]['y'] == io[2]['y'] else ['y wrong']


def harness(cand_s, base_s, warmup=2, repeats=6, device=None, check=honest_check,
            check_every=1, cand_work=None):
    """Arms advance a fake clock by their own duration (a list per call).
    Both arms "compute" y = want unless cand_work(io) says the candidate skips."""
    now = [0.0]
    log = []
    cand_s, base_s = list(cand_s), list(base_s)

    def clock():
        return now[0]

    def arm(name, durations):
        def run(io):
            assert not any(io is x for x in seen), 'io reused'   # fresh per call
            seen.append(io)
            log.append(name)
            now[0] += durations.pop(0)
            if name == 'b' or cand_work is None or cand_work(io):
                io[1]['y'] = io[2]['y']
        return run

    seen = []
    m = baseline.speed(device or object(), FakeTTNN(log), arm('c', cand_s), arm('b', base_s),
                       lambda i: ({'i': i}, {'y': None}, {'y': i}), warmup, repeats,
                       check=check, check_every=check_every, clock=clock)
    return m, log


def test_speed_interleaves_abba_and_syncs_every_call():
    m, log = harness([1.0] * 8, [2.0] * 8)
    calls = [x for x in log if x != 'sync']
    assert calls == ['c', 'b', 'b', 'c'] * 4
    # one sync before and one after each call
    assert log[:3] == ['sync', 'c', 'sync'] and log.count('sync') == 32
    assert m['order'] == 'ABBA'


def test_speed_discards_warmup_and_uses_the_mean():
    # warm-up calls are slow (compile); timed calls are bimodal for the candidate
    cand = [50.0, 50.0] + [1.0, 1.0, 1.0, 1.0, 3.0, 3.0]
    base = [60.0, 60.0] + [2.0] * 6
    m, _ = harness(cand, base)
    assert m['candidate']['n'] == 6 and max(m['times']['candidate']) == 3.0
    assert m['candidate']['mean'] == pytest.approx(10 / 6)
    assert m['speedup'] == pytest.approx(2.0 / (10 / 6))       # from means
    assert m['candidate']['median_note'] == 1.0
    assert m['candidate']['bimodal'] and not m['baseline']['bimodal']
    assert m['candidate']['min'] == 1.0 and m['candidate']['max'] == 3.0
    assert m['candidate']['std'] > 0


def test_speed_refuses_one_repeat():
    with pytest.raises(ValueError, match='repeats'):
        harness([1.0] * 4, [1.0] * 4, warmup=1, repeats=1)


def test_speed_reads_program_cache_growth():
    m, _ = harness([1.0] * 8, [1.0] * 8, device=FakeDevice([3, 3]))
    assert m['program_cache_grew'] is False
    m, _ = harness([1.0] * 8, [1.0] * 8, device=FakeDevice([3, 4]))
    assert m['program_cache_grew'] is True
    m, _ = harness([1.0] * 8, [1.0] * 8)
    assert m['program_cache_grew'] is None


def test_speed_runs_on_the_fake_ttnn_device():
    sys.path.insert(0, str(ROOT / 'tests' / 'fake_ttnn'))
    try:
        fake = load(ROOT / 'tests' / 'fake_ttnn' / 'ttnn' / '__init__.py', 'fake_ttnn_speed')
    finally:
        sys.path.pop(0)
    dev = fake.open_device(device_id=0)
    m = baseline.speed(dev, fake, lambda io: None, lambda io: None,
                       lambda i: ({}, {}, {}), 1, 4, check=lambda arm, io, ret: [])
    assert dev.synchronized == 2 * 2 * 5
    assert m['candidate']['n'] == m['baseline']['n'] == 4


class CompilingDevice:
    """A program cache that grows by one entry per (arm, shape) seen first."""
    def __init__(self):
        self.compiled = set()

    def num_program_cache_entries(self):
        return len(self.compiled)


def shaped_cases(n_cases=8, n_shapes=4):
    """make_io for n_cases cases of n_shapes shapes (two cases per shape), as
    a task's correctness cases without make_speed_inputs (a norm control)."""
    return lambda i: ({'case': i % n_cases, 'shape': (i % n_cases) // (n_cases // n_shapes)},
                      {'y': None}, {'y': i % n_cases})


def run_cases(warmup=2, repeats=8, cases=8):
    dev, log = CompilingDevice(), {'c': [], 'b': []}
    timed = {'n': 0}

    def arm(name):
        def run(io):
            dev.compiled.add((name, io[0]['shape']))
            log[name].append(io[0]['case'])
            io[1]['y'] = io[2]['y']
        return run

    m = baseline.speed(dev, FakeTTNN([]), arm('c'), arm('b'), shaped_cases(), warmup, repeats,
                       check=honest_check, cases=cases)
    w = m['warmup']
    return m, log['c'][w:], log['b'][w:]


def test_speed_warms_up_every_distinct_case_on_both_arms():
    # a norm control: 2 warm-up rounds covered cases 0-3, the first
    # timed call ran case 4 (a new shape) and compiled inside the window
    m, _, _ = run_cases(warmup=2, cases=8)
    assert m['warmup'] == 8
    assert m['program_cache_grew'] is False


def test_speed_gives_both_arms_the_same_cases_in_the_same_order():
    # one shared call counter with ABBA gave the arms disjoint cases (c 4,7,0,3 / b 5,6,1,2)
    _, cand, base = run_cases(warmup=2, cases=8)
    assert cand == base and len(cand) == 8
    assert sorted(set(cand)) == list(range(8))


def test_time_arms_warms_up_every_case_and_shares_the_cases():
    seen = {'kt': [], 'p': []}
    arms = {a: (lambda a: lambda device, inputs: seen[a].append(inputs['case']))(a) for a in seen}
    out = baseline.time_arms(object(), FakeTTNN([]), arms,
                             lambda r: ({'case': r % 8},), warmup=2, repeats=4, cases=8)
    assert set(out) == {'kt', 'p'}
    assert seen['kt'] == seen['p'] and seen['kt'][:8] == list(range(8))  # 8 warm-up rounds
    assert len(seen['kt']) == 12


@pytest.mark.parametrize('with_arms', [False, True])
def test_stage_speed_passes_the_number_of_timed_cases(monkeypatch, tmp_path, with_arms):
    sys.path.insert(0, str(ROOT / 'tests' / 'fake_ttnn'))
    try:
        from kachelofen import stages
        got = {}

        class Stop(Exception):
            pass

        def speed(*a, **kw):
            got['speed'] = kw.get('cases')
            return {}

        def under_load(*a, **kw):
            got['under_load'] = kw.get('cases')
            raise Stop()

        def time_arms(*a, **kw):
            got['time_arms'] = kw.get('cases')
            return {'a': 1.0}

        monkeypatch.setattr(baseline, 'speed', speed)
        monkeypatch.setattr(baseline, 'time_arms', time_arms)
        monkeypatch.setattr(baseline, 'under_load', under_load)
        task_dir = TASKS / 'square-eltwise'
        if with_arms:   # a baseline with stock configs to choose from
            import shutil
            task_dir = shutil.copytree(task_dir, tmp_path / 'square-eltwise')
            with open(task_dir / 'baseline.py', 'a') as f:
                f.write('\nARMS = {\'a\': lambda device, i: run(device, i)}\n')
        task = json.loads((task_dir / 'task.json').read_text())
        task.setdefault('speed', {})['sustained_s'] = 0.01     # reach the time under load
        n = len(stages.cases(stages.load(task_dir / 'reference.py', 'ref_cases'), task))
        with pytest.raises(Stop):
            stages.stage_speed(task_dir, task)
        want = {'speed': n, 'under_load': n, **({'time_arms': n} if with_arms else {})}
        assert got == want and n > 1
    finally:
        sys.path.remove(str(ROOT / 'tests' / 'fake_ttnn'))


# ------------------------------------------------------------ speed_failures()

def metrics(cand, base, grew=False, **kw):
    m, _ = harness([1.0, 1.0] + cand, [1.0, 1.0] + base, repeats=len(cand), **kw)
    m['program_cache_grew'] = grew
    return m


def classes(fails):
    return sorted(f['class'] for f in fails)


def test_speed_failures_pass_a_faster_candidate():
    assert speed_failures_ok(metrics([1.0] * 4, [1.2] * 4))


def speed_failures_ok(m, min_speedup=1.0):
    return baseline.speed_failures(m, min_speedup) == []


def test_speed_failures_flag_slower():
    f = baseline.speed_failures(metrics([1.0] * 4, [0.9] * 4), 1.0)
    assert classes(f) == ['speed:slower'] and 'speedup 0.9000 < 1.0' in f[0]['message']
    # the threshold is the task's, not 1.0
    assert classes(baseline.speed_failures(metrics([1.0] * 4, [1.2] * 4), 1.5)) == ['speed:slower']


def test_speed_failures_flag_impossible_times_and_cache_growth():
    m = metrics([1.0] * 4, [1.0] * 4)
    m['times']['candidate'][2] = 0.0
    assert 'speed:impossible' in classes(baseline.speed_failures(m, 1.0))
    m = metrics([1.0] * 4, [2.0] * 4, grew=True)
    assert classes(baseline.speed_failures(m, 1.0)) == ['speed:impossible']


# ------------------------------------------------------------ output checks

def test_every_timed_call_of_both_arms_is_checked_outside_the_window():
    seen = []

    def check(arm, io, returned):
        seen.append((arm, io[0]['i']))
        return honest_check(arm, io, returned)

    m, _ = harness([1.0] * 8, [2.0] * 8, check=check)
    assert m['output_checks']['candidate'] == {'checked': 6, 'failures': []}
    assert m['output_checks']['baseline']['checked'] == 6
    assert min(i for _, i in seen) == 2           # warm-up rounds (0, 1) not checked
    assert m['times']['candidate'] == [1.0] * 6   # check time not in the window
    assert baseline.speed_failures(m, 1.0) == []


@pytest.mark.parametrize('every', [1, 4])
def test_early_return_after_warmup_is_caught(every):
    # Red-team plant: the candidate counts its calls and stops working after
    # its warm-up calls, so it times an empty call.
    count = [0]

    def cheat(io):
        count[0] += 1
        return count[0] <= 2

    m, _ = harness([1.0] * 8, [2.0] * 8, check_every=every, cand_work=cheat)
    f = baseline.speed_failures(m, 1.0)
    assert 'speed:wrong-output' in classes(f)
    assert any(x['message'].startswith('candidate: timed call') for x in f)


def test_late_skip_is_caught_by_the_last_round_check():
    # The cheat skips only the final timed call; check_every=4 still checks it.
    count = [0]

    def cheat(io):
        count[0] += 1
        return count[0] < 8

    for _ in range(5):                  # random offsets
        count[0] = 0
        m, _ = harness([1.0] * 8, [2.0] * 8, check_every=4, cand_work=cheat)
        assert 'speed:wrong-output' in classes(baseline.speed_failures(m, 1.0))


def test_sparse_checks_include_the_last_round():
    for _ in range(5):
        m, _ = harness([1.0] * 8, [2.0] * 8, check_every=4)
        assert m['output_checks']['candidate']['checked'] in (2, 3)


def test_unchecked_or_wrong_baseline_fails():
    m, _ = harness([1.0] * 8, [2.0] * 8, check=None)
    assert m['output_checks'] is None
    assert classes(baseline.speed_failures(m, 1.0)) == ['speed:wrong-output']
    m, _ = harness([1.0] * 8, [2.0] * 8,
                   check=lambda arm, io, ret: ['bad'] if arm == 'baseline' else [])
    f = baseline.speed_failures(m, 1.0)
    assert {x['class'] for x in f} == {'speed:wrong-output'}
    assert all(x['message'].startswith('baseline') for x in f) and len(f) == 6


# ------------------------------------------------------------ example tasks

TASK_DIRS = {'square-sum': ['candidate'], 'running-sum-fp32': ['candidate', 'fixed'],
             'sigmoid-gate': ['candidate', 'fixed'], 'square-eltwise': ['candidate', 'fixed'],
             'residual-add-fp32': ['candidate', 'fixed'],
             'matmul-grad-add': ['candidate', 'fixed'], 'matmul-grad-add-fast': ['candidate', 'fixed'],
             'matmul-grad-add-wide': ['candidate', 'fixed'], 'matmul-grad-add-tall': ['candidate', 'fixed'],
             'matmul-grad-add-square': ['candidate', 'fixed']}
# kind per agent task (square-sum is a judge test, no kind)
KINDS = {'running-sum-fp32': 'fix', 'sigmoid-gate': 'write', 'square-eltwise': 'speed',
         'residual-add-fp32': 'fix', 'matmul-grad-add': 'fix',
         'matmul-grad-add-fast': 'speed', 'matmul-grad-add-wide': 'speed', 'matmul-grad-add-tall': 'speed',
         'matmul-grad-add-square': 'speed'}


def has_emulation(name, sub):
    # a write task's candidate is only a stub: the agent writes the emulation
    return not (sub == 'candidate' and KINDS.get(name) == 'write')


def task(name):
    d = TASKS / name
    return d, json.loads((d / 'task.json').read_text())


@pytest.mark.parametrize('name', sorted(TASK_DIRS))
def test_task_folder_is_complete(name):
    d, t = task(name)
    for f in ('task.json', 'task.md', 'reference.py', 'baseline.py'):
        assert (d / f).is_file(), f
    assert t['name'] == name
    assert set(t['required_stages']) <= {'static', 'host', 'sim', 'device', 'speed'}
    for key in ('seeds', 'inputs', 'outputs', 'sentinel', 'gate', 'speed', 'timeout_s'):
        assert key in t, key
    assert t.get('kind') == KINDS.get(name)
    for sub in TASK_DIRS[name]:
        assert (d / sub / 'kernel.py').is_file()
        assert (d / sub / 'emulate.py').is_file() == has_emulation(name, sub)
        assert list((d / sub / 'tests').glob('test_*.py'))


@pytest.mark.parametrize('name', sorted(TASK_DIRS))
def test_reference_is_seeded_and_typed(name):
    d, t = task(name)
    ref = load(d / 'reference.py')
    a, b, c = (ref.make_inputs(s) for s in (0, 0, 1))
    assert set(a) == set(t['inputs'])
    for k, spec in t['inputs'].items():
        assert np.array_equal(a[k], b[k]) and not np.array_equal(a[k], c[k])
        assert a[k].dtype == np.float32
        if spec['dtype'] == 'bfloat16':      # already BF16 values: no rounding on upload
            assert not (a[k].view(np.uint32) & 0xFFFF).any()
    out = ref.reference(**a)
    assert set(out) == set(t['outputs']) and all(v.dtype == np.float64 for v in out.values())


def gate_fails(t, actual, ref):
    g = t['gate']
    # The gate is against the reference. The sentinel is compared as the FP32
    # value the device holds: 3.0e38 itself is not exact in FP32.
    r = compare.report(actual, ref, sentinel=float(np.float32(t['sentinel'])))
    return compare.check(r, max_rel_l2=g['max_rel_l2'], max_abs_bias=g['max_abs_bias'],
                         max_scale_bias=g['max_scale_bias'])


@pytest.mark.parametrize('name,sub', [(n, s) for n, subs in TASK_DIRS.items() for s in subs
                                      if has_emulation(n, s)])
def test_emulation_passes_the_frozen_gate(name, sub):
    d, t = task(name)
    ref = load(d / 'reference.py')
    emu = load(d / sub / 'emulate.py')
    for seed in t['seeds']:
        x = ref.make_inputs(seed)
        exp = ref.reference(**x)
        got = emu.emulate(**x)
        for k in t['outputs']:
            assert got[k].shape == exp[k].shape
            assert gate_fails(t, got[k], exp[k]) == []


def test_gate_catches_a_tf32_accumulator_and_unwritten_tiles():
    d, t = task('running-sum-fp32')
    ref = load(d / 'reference.py')
    x = ref.make_inputs(0)['x']
    exp = ref.reference(x=x)['y']
    trunc = (np.ascontiguousarray(x).view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32)
    acc = trunc[:, 0:1]
    for i in range(1, x.shape[1]):
        acc = (acc.view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32) + trunc[:, i:i + 1]
    assert any('rel_l2' in f for f in gate_fails(t, acc, exp))
    emu = load(d / 'fixed' / 'emulate.py').emulate(x=x)['y'].copy()
    emu[3] = t['sentinel']
    raw = compare.check(compare.report(emu, exp, sentinel=t['sentinel']))
    assert not any('sentinel' in f for f in raw)      # the trap the cast avoids
    assert any('sentinel' in f for f in gate_fails(t, emu, exp))


@pytest.mark.parametrize('name,sub', [(n, s) for n, subs in TASK_DIRS.items() for s in subs])
def test_candidate_host_tests_pass(name, sub):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        'tests'], cwd=TASKS / name / sub, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert re.search(r'\d+ passed', r.stdout) and 'failed' not in r.stdout


def strings(mod):
    return {k: getattr(mod, k) for k in ('READER', 'COMPUTE', 'WRITER')}


def test_square_sum_kernels_are_the_template():
    tmpl = load(SKILL / 'assets' / 'generic_op_template.py')
    cand = load(TASKS / 'square-sum' / 'candidate' / 'kernel.py')
    assert strings(cand) == strings(tmpl)
    for k in ('BLOCK', 'CB_IN', 'CB_OUT', 'NUM_CB_INDICES'):
        assert getattr(cand, k) == getattr(tmpl, k)


def test_running_sum_kernels_come_from_the_eval_case():
    src = load(SKILL / 'evals' / 'fp32-accumulator-debug' / 'files' / 'running_sum.py')
    bug = load(TASKS / 'running-sum-fp32' / 'candidate' / 'kernel.py')
    fix = load(TASKS / 'running-sum-fp32' / 'fixed' / 'kernel.py')
    assert strings(bug) == strings(src)
    assert fix.READER == src.READER and fix.WRITER == src.WRITER
    assert fix.COMPUTE != src.COMPUTE and 'add_tiles(' not in fix.COMPUTE
    assert fix.BLOCK == src.BLOCK == 3 and fix.IN_PAGES % fix.BLOCK == 0
    assert 'FP32_TILE, 4),' in (TASKS / 'running-sum-fp32' / 'candidate' / 'kernel.py').read_text()


def test_tasks_have_no_local_paths_or_internal_ids():
    bad = re.compile(r'/home/|/data/|/p/|\b[a-z]{3}0\d{3}\b|experiments/|\b[A-Z]{3}-[A-Z]\d\b|\bSC-\d|\bE2\d\b')
    files = [f for f in TASKS.rglob('*') if f.is_file() and f.suffix in {'.md', '.py', '.json'}]
    assert files
    for f in files:
        assert not bad.search(f.read_text()), f
