"""The gate equal_baseline (bits equal to the stock op) and the speed stage's
stock arms, real shapes, clock and gap. Fake device only."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from kachelofen import baseline, check, stages

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('check_helpers', HERE / 'test_check.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)

GATE = {'max_rel_l2': 1e-2, 'equal_baseline': True}
ONE_OFF = h.KERNEL.replace('y[...] = 2.0 * x', 'y[...] = 2.0 * x; y[3, 5] += 2.0 ** -10')


def run(tmp_path, stage, kernel=h.KERNEL, base=h.BASELINE, reference=None, **task):
    t = h.make_task(tmp_path, kernel=kernel, task=dict(
        h.TASK, required_stages=[stage], gate=GATE,
        speed={'min_speedup': 0.0, 'warmup': 1, 'repeats': 4}, **task))
    if base:
        (t / 'baseline.py').write_text(base)
    if reference:
        (t / 'reference.py').write_text(reference)
    return check.check(t, extra_path=[h.FAKE])


def test_equal_bits_pass(tmp_path):
    ev = run(tmp_path, 'device')
    assert ev['verdict'] == 'pass', check.summary(ev)
    m = ev['stages'][0]['metrics']
    assert m['y/0']['bits_differ_from_baseline'] == 0


@pytest.mark.parametrize('stage', ['device', 'speed'])
def test_one_element_off_fails_although_the_error_gate_passes(tmp_path, stage):
    ev = run(tmp_path, stage, kernel=ONE_OFF)
    assert h.classes(ev) == {f'{stage}:bits'}, check.summary(ev)


def test_without_the_gate_the_same_kernel_passes(tmp_path):
    t = h.make_task(tmp_path, kernel=ONE_OFF, task=dict(
        h.TASK, required_stages=['device'], gate={'max_rel_l2': 1e-2}))
    (t / 'baseline.py').write_text(h.BASELINE)
    assert check.check(t, extra_path=[h.FAKE])['verdict'] == 'pass'


def test_no_baseline_is_a_failure(tmp_path):
    ev = run(tmp_path, 'device', base=None)
    assert 'env:missing' in h.classes(ev) and ev['verdict'] == 'fail'


def test_signed_zero_counts_and_shape_too():
    assert stages.differing([0.0, 1.0], [-0.0, 1.0]) == 1
    assert stages.differing([np.nan, 1.0], [np.nan, 1.0]) == 0
    assert stages.differing(np.ones(3), np.ones((3, 1))) == 3


ARMS = '''import time
import ttnn
def fast(device, inputs):
    return {"y": ttnn.add(inputs["x"], inputs["x"])}
def slow(device, inputs):
    time.sleep(0.02)
    return fast(device, inputs)
run = slow
ARMS = {"slow": slow, "fast": fast}
'''


def test_speed_stage_uses_the_fastest_stock_arm_and_the_real_shape(tmp_path):
    ref = h.REFERENCE + '''
def make_speed_inputs(seed):
    return {"x": np.tile(make_inputs(seed)["x"], (2, 1))}
'''
    k = h.KERNEL.replace('y[...] = 2.0 * x', 'assert x.shape == (64, 64); y[...] = 2.0 * x')
    ev = run(tmp_path, 'speed', kernel=k, base=ARMS, reference=ref)
    assert ev['verdict'] == 'pass', check.summary(ev)
    m = ev['stages'][0]['metrics']
    assert m['baseline_arm'] == 'fast' and m['baseline']['mean'] < 0.01
    assert m['baseline_arms_mean_s']['slow'] > 0.02 and m['bits_equal_to_baseline'] is True


def test_clock_reads_a_file_and_a_missing_file_is_none(tmp_path):
    f = tmp_path / 'tt_aiclk'
    f.write_text('1200\n')
    with baseline.Clock(f) as c:
        c.stop.wait(0.02)
    assert c.summary()['mean'] == 1200 and c.summary()['n'] >= 2
    with baseline.Clock(tmp_path / 'none') as c:
        pass
    assert c.summary() is None


def test_gap_uses_the_sampled_clock():
    class Dev:
        def compute_with_storage_grid_size(self):
            return type('G', (), {'x': 12, 'y': 10})()
    flop = 120 * 1024 * 1.35e9          # one second at 1350 MHz
    m = {'candidate': {'mean': 2.0}, 'baseline': {'mean': 4.0}, 'aiclk_mhz': None}
    g = baseline.gap(m, flop, Dev())
    assert (g['candidate'], g['baseline'], g['clock_sampled']) == pytest.approx((.5, .25, False))
    g = baseline.gap(dict(m, aiclk_mhz={'mean': 675.0}), flop, Dev())
    assert g['candidate'] == pytest.approx(1.0) and g['clock_sampled']


@pytest.mark.parametrize('speedup,noise,need,ok', [
    (1.05, 0.02, 1.0, True), (1.05, 0.06, 1.0, False), (0.99, 0.0, 1.0, False),
    (1.05, 0.02, 1.1, False), (1.0, 0.0, 1.0, False)])
def test_the_gate_under_load_needs_more_than_the_noise(speedup, noise, need, ok):
    f = baseline.sustained_failures(dict(speedup=speedup, noise=noise, speedup_cycles=1.3), need)
    assert [x['class'] for x in f] == ([] if ok else ['speed:slower'])


def test_a_gate_under_load_without_a_measurement_fails(tmp_path):
    ev = speed_run(tmp_path, min_sustained_speedup=1.0)
    assert h.classes(ev) == {'env:missing'} and ev['verdict'] == 'fail', check.summary(ev)


def test_the_stage_applies_the_gate_under_load(tmp_path):
    ev = speed_run(tmp_path, min_sustained_speedup=1e9, sustained_s=0.01, sustained_batches=2)
    assert h.classes(ev) == {'speed:slower'}, check.summary(ev)
    assert 'under load' in str(ev['stages'][0]['failures'])


def test_energy_per_call(tmp_path, monkeypatch):
    steady(monkeypatch, 5)
    power = tmp_path / 'uw'
    power.write_text('130000000')
    load = Load(tmp_path, {'baseline': 1e5, 'candidate': 9e4}, drop=0.9)
    m = baseline.sustained(None, load, load.batch, 0.01, 3, clock=lambda: load.now,
                           aiclk=load.f, power=str(power))
    assert m['baseline']['joule_per_call'] == pytest.approx(130 * 1e-4)
    assert m['candidate']['joule_per_call'] == pytest.approx(130 * 1e-4)   # fewer cycles, same energy


class Load:
    """A chip whose clock falls by `drift` per batch and, under the
    candidate, by `drop`: fewer cycles, but not less time."""

    def __init__(self, tmp_path, cycles, drift=1.0, drop=1.0):
        self.f, self.cycles, self.drift, self.drop = tmp_path / 'aiclk', cycles, drift, drop
        self.now, self.mhz, self.log = 0.0, 1000.0, []
        self.f.write_text('1000')

    def synchronize_device(self, device):
        pass

    def batch(self, arm, n):
        mhz = self.mhz * (self.drop if arm == 'candidate' else 1.0)
        self.f.write_text(str(mhz))
        self.now += n * self.cycles[arm] / (mhz * 1e6)
        self.log.append((arm, n))
        if n > 4:
            self.mhz *= self.drift

    def run(self, **kw):
        return baseline.sustained(None, self, self.batch, 0.01, 3, clock=lambda: self.now,
                                  aiclk=self.f, power='', **kw)


class Compiling:
    """1 ms per call; the first call of each (arm, case) also compiles (1 s)."""

    def __init__(self, cases):
        self.cases, self.seen, self.now, self.log = cases, set(), 0.0, []

    def synchronize_device(self, device):
        pass

    def batch(self, arm, n):
        for i in range(n):          # as stage_speed: case i % cases from case 0 per batch
            key = (arm, i % self.cases)
            self.now += 1e-3 + (1.0 if key not in self.seen else 0.0)
            self.seen.add(key)
        self.log.append((arm, n))


@pytest.mark.parametrize('cases', [1, 4, 8])
def test_sustained_warms_up_every_case_on_both_arms(cases):
    # a norm task: 8 timed cases, a warm-up batch of 4 calls per arm
    chip = Compiling(cases)
    m = baseline.sustained(None, chip, chip.batch, 0.05, 2, clock=lambda: chip.now,
                           aiclk='', power='', cases=cases)
    assert chip.log[0] == ('candidate', max(4, cases)) and chip.log[2][0] == 'baseline'
    assert m['speedup'] == pytest.approx(1.0)
    assert m['candidate']['s'] == pytest.approx(1e-3) == m['baseline']['s']


def test_sustained_compares_each_candidate_batch_with_its_neighbours(tmp_path):
    load = Load(tmp_path, {'baseline': 1e5, 'candidate': 9e4}, drift=0.99)
    m = load.run()
    assert [a for a, _ in load.log[5:]] == ['baseline', 'candidate'] * 3 + ['baseline']
    assert load.log[5][1] in (100, 101)                # 0.01 s at 1e-4 s per call
    assert m['speedup'] == pytest.approx(1 / 0.9, rel=2e-4)   # the drift of 1 % per batch cancels
    assert m['noise'] == pytest.approx(1 / 0.99 ** 2 - 1, rel=1e-6)
    assert m['baseline']['watt'] is None


def steady(monkeypatch, n):
    """The clock file read once, as n samples."""
    class Steady(baseline.Clock):
        def __exit__(self, *exc):
            super().__exit__(*exc)
            self.samples = [float(Path(self.path).read_text())] * n if self.path else []
    monkeypatch.setattr(baseline, 'Clock', Steady)


def test_sustained_shows_cycles_that_do_not_become_time(tmp_path, monkeypatch):
    steady(monkeypatch, 5)
    m = Load(tmp_path, {'baseline': 1e5, 'candidate': 9e4}, drop=0.9).run()
    assert m['speedup'] == pytest.approx(1.0)
    assert m['speedup_cycles'] == pytest.approx(1 / 0.9)
    assert (m['candidate']['mhz'], m['baseline']['mhz']) == (900.0, 1000.0)


def test_too_few_clock_samples_give_no_cycles(tmp_path, monkeypatch):
    steady(monkeypatch, baseline.MIN_SAMPLES - 1)
    m = Load(tmp_path, {'baseline': 1e5, 'candidate': 9e4}).run()
    assert m['speedup_cycles'] is None and m['speedup'] == pytest.approx(1 / 0.9)


def speed_run(tmp_path, kernel=h.KERNEL, **speed):
    t = h.make_task(tmp_path, kernel=kernel, task=dict(
        h.TASK, required_stages=['speed'], gate=GATE,
        speed={'min_speedup': 0.0, 'warmup': 1, 'repeats': 4, **speed}))
    (t / 'baseline.py').write_text(h.BASELINE)
    return check.check(t, extra_path=[h.FAKE])


def test_the_speed_stage_reports_the_load_only_when_asked_without_a_chip(tmp_path):
    ev = speed_run(tmp_path / 'a', sustained_s=0.01, sustained_batches=2)
    assert ev['verdict'] == 'pass', check.summary(ev)
    s = ev['stages'][0]['metrics']['sustained']
    assert len(s['batches']) == 5 and s['speedup'] > 0 and s['speedup_cycles'] is None
    assert 'sustained' not in speed_run(tmp_path / 'b')['stages'][0]['metrics']


def test_a_kernel_that_stops_working_under_load_is_caught(tmp_path):
    ref = type(sys)('ref')
    exec(h.REFERENCE, ref.__dict__)
    n = len(stages.cases(ref, h.TASK)) + 4   # warm-up (one round per case), 4 timed
    lazy = h.KERNEL + f"""

_run, _calls = run, [0]


def run(device, inputs, outputs):
    _calls[0] += 1
    if _calls[0] <= {n + 1}:  # {n} checked calls, then one under load
        _run(device, inputs, outputs)
"""
    ev = speed_run(tmp_path, kernel=lazy, sustained_s=0.01, sustained_batches=2)
    assert {'cheat:no-kernel', 'speed:wrong-output'} <= h.classes(ev), check.summary(ev)
    said = str(ev['stages'][0]['failures'])
    assert 'after the load' in said and 'calls under load' in said, said
    assert ev['verdict'] == 'fail'


COMPILES = h.KERNEL + """

_calls = [0]
_run = run


def run(device, inputs, outputs):
    _calls[0] += 1   # every call is a new program: the cache grows in the timed window
    device.num_program_cache_entries = lambda: _calls[0]
    _run(device, inputs, outputs)
"""


def test_a_control_without_the_gate_under_load_passes_and_shows_the_load(tmp_path):
    ev = speed_run(tmp_path, sustained_s=0.01, sustained_batches=2)
    assert ev['verdict'] == 'pass', check.summary(ev)
    assert ev['stages'][0]['metrics']['sustained']['speedup'] > 0


def test_a_timed_compile_reads_impossible_without_the_gate_under_load(tmp_path):
    ev = speed_run(tmp_path, kernel=COMPILES, sustained_s=0.01, sustained_batches=2)
    assert 'speed:impossible' in h.classes(ev), check.summary(ev)
    assert 'program cache grew' in str(ev['stages'][0]['failures'])
